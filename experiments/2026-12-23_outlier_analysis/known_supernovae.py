"""Known DESI DR1 supernovae in our sample, with exact dates and their baseline outlier scores.

QUESTION: does the baseline search flag the supernovae of Zhuang et al. 2026 (arXiv:2609.09661)?
INPUTS: zhuang2026_table.txt (tab2.txt of the arXiv source), sample.npz, scores.npz of the baseline,
    FastSpecFit v4.0, exposure nights from the DR1 redrock files, DESI DR1 spectra from SPARCL.
COMMAND: ``uv run --with sparclclient python experiments/2026-12-23_outlier_analysis/known_supernovae.py``.
RESULT: 14 galaxies are in our sample, 9 with their spectrum. None of the 9 is an outlier, and in 5 of
    them the supernova is near or past peak on every night. One more is an outlier, with our spectrum
    28 days before theirs and bluer, so probably the same supernova when younger.
Assumptions: a match is a position within 1 arcsec. Their spectrum is ours if the last exposure
    night of the SV3 bright coadd is theirs. Ages on other nights follow from their age and z.
FIGURES: known_supernovae.pdf, one panel per galaxy. Table known_supernovae.tsv.
"""

import time
from pathlib import Path
from urllib.error import HTTPError

import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.utils.data import download_file
from matplotlib.backends.backend_pdf import PdfPages
from scipy.signal import medfilt
from sparcl.client import SparclClient

from hubersed.detect.outlier_flows import two_stage
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

OUT = PATHS["RESULTS"] / "2026-12-23_outlier_analysis"
DR1 = "https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/healpix"

# %% Their galaxies in our sample
names = ["tns", "target_id", "z_tns", "z", "ra", "dec", "date_tns", "date", "type", "age"]
text = Path(__file__).with_name("zhuang2026_table.txt").read_text().splitlines()[22:]
sn = Table.read(text, format="ascii.no_header", names=names)
assert len(sn) == 264
sample = np.load(PATHS["RESULTS"] / "2026-12-12_factorized_outlier_flows" / "sample.npz")
sample = sample["target_id"]
with fits.open(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits") as h:
    m = h["METADATA"].data[np.isin(h["METADATA"].data["TARGETID"], sample)]
near, sep, _ = SkyCoord(sn["ra"], sn["dec"], unit="deg").match_to_catalog_sky(
    SkyCoord(m["RA"], m["DEC"], unit="deg")
)
sn["id"], sn["pixel"] = m["TARGETID"][near], m["HEALPIX"][near]
sn = sn[sep.arcsec < 1]


# %% Exposure nights of the SV3 and main bright coadds
def nights(targetid, pixel, survey):
    """Return the nights in the bright coadd of one galaxy, waiting when the server is busy."""
    url = f"{DR1}/{survey}/bright/{pixel // 100}/{pixel}/redrock-{survey}-bright-{pixel}.fits"
    for wait in (5, 10, 20, 40, 0):
        try:
            with fits.open(download_file(url, cache=True, show_progress=False)) as h:
                e = h["EXP_FIBERMAP"].data
            return sorted({int(n) for n in e["NIGHT"][e["TARGETID"] == targetid]})
        except HTTPError as error:
            if error.code == 404:
                return []
            time.sleep(wait)
    raise RuntimeError(url)


day = lambda n: Time(f"{str(n)[:4]}-{str(n)[4:6]}-{str(n)[6:]}").mjd  # noqa: E731
found = {(r["id"], s): nights(r["id"], r["pixel"], s) for r in sn for s in ("sv3", "main")}
sn["sv3"] = [" ".join(map(str, found[i, "sv3"])) for i in sn["id"]]
sn["main"] = [" ".join(map(str, found[i, "main"])) for i in sn["id"]]
sn["ages_sv3"] = [
    " ".join(
        f"{r['age'] - (day(r['date']) - day(n)) / (1 + r['z']):.0f}" for n in found[r["id"], "sv3"]
    )
    for r in sn
]
sn["ours"] = [r["date"] == max(found[r["id"], "sv3"]) for r in sn]

# %% Baseline scores, as the share of calibration mocks and of DESI that score higher
s = dict(np.load(PATHS["RESULTS"] / "2026-12-13_both_pairs_outlier_list" / "scores.npz"))
flagged = np.concatenate(list(two_stage(s, sample).values()))
sn["outlier"] = np.isin(sn["id"], flagged)
row, at = np.isin(s["desi_tid"], sample), [np.flatnonzero(s["desi_tid"] == i)[0] for i in sn["id"]]
for name, pair in (("continuum", ("cont10", "cont15")), ("lines", ("10", "15"))):
    desi = sum(s[f"desi_{x}"].mean(0) for x in pair)
    sn[f"top_{name}"] = [np.round(100 * (desi[row] >= desi[k]).mean(), 1) for k in at]
sn.sort(["ours", "id"], reverse=True)
sn.write(OUT / "known_supernovae.tsv", format="ascii.tab", overwrite=True)
show = [
    "id",
    "type",
    "date",
    "age",
    "ours",
    "sv3",
    "ages_sv3",
    "outlier",
    "top_continuum",
    "top_lines",
]
sn[show].pprint_all()

# %% SV3 spectra of the ones that are ours and of the outlier, with the later main spectrum where there is one
client, best = SparclClient(), sn[sn["ours"] | sn["outlier"]]
want = {"targetid": best["id"].tolist(), "data_release": ["DESI-DR1"]}
found_ids = client.find(outfields=["sparcl_id"], constraints=want, limit=100).ids
fields = ["targetid", "survey", "program", "flux", "ivar", "wavelength"]
got = client.retrieve(uuid_list=found_ids, include=fields, dataset_list=["DESI-DR1"], limit=100)
spectra = {(r.targetid, r.survey): r for r in got.records if r.program == "bright"}
use_apj_style()
with PdfPages(OUT / "known_supernovae.pdf") as pdf:
    for k in range(0, len(best), 3):
        fig, axes = plt.subplots(3, 1, figsize=(11, 10), layout="constrained")
        for ax, r in zip(axes, best[k : k + 3], strict=False):
            for survey, color in (("main", "C1"), ("sv3", "k")):
                if (r["id"], survey) not in spectra:
                    continue
                x = spectra[r["id"], survey]
                flux = medfilt(np.where(np.array(x.ivar) > 0, x.flux, 0), 25)
                rest = np.array(x.wavelength) / (1 + r["z"])
                ax.plot(rest, flux, color=color, lw=0.8, label=f"{survey} {r[survey]}")
            ax.set(xlim=(3300, 8000), ylim=(0, 1.3 * np.percentile(flux, 99)))
            ax.legend(fontsize=9, loc="lower right", ncol=2)
            title = f"{r['id']}, {r['type']}, age on the SV3 nights {r['ages_sv3']} d, z = {r['z']}"
            ax.set_title(title, fontsize=11)
            ax.tick_params(labelsize=9)
        for ax in axes[len(best[k : k + 3]) :]:
            ax.set_axis_off()
        fig.supxlabel(r"rest wavelength [\AA]", fontsize=11)
        pdf.savefig(fig)
        plt.close(fig)
