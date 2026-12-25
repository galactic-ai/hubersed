"""Measure four spectral indices of the baseline outliers and of 3,000 unflagged galaxies.

QUESTION: input of diagrams.py, the raw Halpha EW, HdeltaA, wide D4000 and Dn4000 of each galaxy.
METHOD: DESI DR1 spectra from SPARCL. The spender dataset masks the sky lines, which often hide Halpha.
INPUTS: baseline_tags.tsv, outliers.tsv, sample.npz, FastSpecFit v4.0, SPARCL.
SEED: 0, for the 3,000 unflagged galaxies.
COMMAND: ``uv run --with sparclclient python experiments/2026-12-23_outlier_analysis/diagram_indices.py``.
RESULT: table diagram_indices.ecsv, one row per galaxy.
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.table import Table, join, vstack
from desiutil.dust import dust_transmission
from sparcl.client import SparclClient
from sparcl.exceptions import UnknownSparcl
from specutils.utils.wcs_utils import air_to_vac

from hubersed.paths import PATHS

R = PATHS["RESULTS"]
OUT = R / "2026-12-23_outlier_analysis"
# Bands in air. HdA and Dn4000 as in FSPS allindices.dat, the others from Corcho-Caballero+23a
BANDS = {
    "hd": (4083.5, 4122.25), "hd_b": (4041.6, 4079.75), "hd_r": (4128.5, 4161.0),
    "ha": (6550, 6575), "ha_b": (6470, 6530), "ha_r": (6600, 6660),
    "blue": (3850, 3950), "red_narrow": (4000, 4100), "red_wide": (4050, 4250),
}  # fmt: skip
EDGES = {k: air_to_vac(np.array(v) * u.AA).value for k, v in BANDS.items()}
NAMES = [f"{e}{q}" for q in ("ew_raw", "hda", "d4000", "dn4000") for e in ("", "e_")]


def indices(wave, flux, ivar, z, ebv):
    """Raw Halpha EW, HdeltaA, D4000 and Dn4000, each with its error. Positive Halpha is emission."""
    trans, rest = dust_transmission(wave, ebv), wave / (1 + z)
    mean, err = {}, {}
    for k, (lo, hi) in EDGES.items():
        at = (rest > lo) & (rest < hi)
        good = at & (ivar > 0)
        enough = lo * (1 + z) > wave[0] and hi * (1 + z) < wave[-1] and good.sum() > 0.9 * at.sum()
        mean[k] = (flux / trans)[good].mean() if enough else np.nan
        err[k] = (
            np.sqrt((1 / ivar[good] / trans[good] ** 2).sum()) / good.sum() if enough else np.nan
        )
    out = []
    for line, sign in (("ha", 1), ("hd", -1)):
        mid = [np.mean(BANDS[k]) for k in (f"{line}_b", line, f"{line}_r")]
        share = (mid[1] - mid[0]) / (mid[2] - mid[0])
        cont = (1 - share) * mean[f"{line}_b"] + share * mean[f"{line}_r"]
        e_cont = np.hypot((1 - share) * err[f"{line}_b"], share * err[f"{line}_r"])
        width, ratio = np.ptp(BANDS[line]), mean[line] / cont
        out += [sign * width * (ratio - 1), width * np.hypot(err[line], ratio * e_cont) / abs(cont)]
    # Corcho-Caballero+23a average f_lambda, Kauffmann+03 f_nu
    for red, nu in (("red_wide", 1), ("red_narrow", (4050 / 3900) ** 2)):
        ratio = mean[red] / mean["blue"]
        out += [nu * ratio, nu * np.hypot(err[red], ratio * err["blue"]) / abs(mean["blue"])]
    return out


# %% The galaxies, with redshift and Milky Way dust
tags = Table.read(OUT / "baseline_tags.tsv", format="ascii.tab")[
    "target_id", "kind", "class", "page"
]
flagged = Table.read(R / "2026-12-14_ubersed_mocks" / "outliers.tsv", format="ascii.tab")
sample = np.load(R / "2026-12-12_factorized_outlier_flows" / "sample.npz")["target_id"]
rest = np.random.default_rng(0).choice(
    np.setdiff1d(sample, flagged["target_id"]), 3000, replace=False
)
rest = Table({"target_id": rest})
rest["kind"], rest["class"], rest["page"] = "unflagged", "", 0
t = vstack([tags, rest])
with fits.open(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits") as h:
    m = h["METADATA"].data
    keep = np.isin(m["TARGETID"], t["target_id"])
    cat = Table({n: m[c][keep] for n, c in (("target_id", "TARGETID"), ("z", "Z"), ("ebv", "EBV"))})
t = join(t, cat, "target_id")
assert len(t) == len(tags) + 3000

# %% Spectra of SV3 bright from SPARCL, 100 at a time, and their indices
client = SparclClient()
known = {i: (z, ebv) for i, z, ebv in t["target_id", "z", "ebv"].iterrows()}


def batch(ids, tries=5):
    """Target ids and indices of up to 100 galaxies. SPARCL cannot search on the survey."""
    want = {"targetid": ids, "data_release": ["DESI-DR1"]}
    fields = ["targetid", "survey", "program", "flux", "ivar", "wavelength"]
    try:
        found = client.find(outfields=["sparcl_id"], constraints=want, limit=1000).ids
        got = client.retrieve(uuid_list=found, include=fields, dataset_list=["DESI-DR1"], limit=500)
    except UnknownSparcl:  # the server refuses connections when it is busy
        if tries == 1:
            raise
        time.sleep(20)
        return batch(ids, tries - 1)
    out = []
    for r in got.records:
        if (r.survey, r.program) == ("sv3", "bright"):
            spectrum = (np.array(a) for a in (r.wavelength, r.flux, r.ivar))
            out.append((r.targetid, *indices(*spectrum, *known[r.targetid])))
    return out


if __name__ == "__main__":
    ids = t["target_id"].tolist()[: int(sys.argv[1]) if len(sys.argv) > 1 else None]
    with ThreadPoolExecutor(3) as pool:
        rows = sum(pool.map(batch, [ids[i : i + 100] for i in range(0, len(ids), 100)]), [])
    t = join(t, Table(rows=rows, names=["target_id", *NAMES]), "target_id")
    print(len(ids), "asked,", len(t), "measured")
    t.write(OUT / "diagram_indices.ecsv", overwrite=True)
