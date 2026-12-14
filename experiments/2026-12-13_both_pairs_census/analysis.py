"""DR1 coadd spectrum and Legacy DR9 cutout of every outlier, for blind visual tags.

QUESTION: what do the outliers look like, spectrum and image?
HYPOTHESIS: none registered; a visual look.
INPUTS: rules.tsv here (rules.py), data/datasets/desi_sv3_bright_v1, data/fastspecfit_v4.0,
cutouts cached by earlier galleries.
SEED: none.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_census/analysis.py``.
RESULT: 2026-12-14. 3,899 figures, as figures.tsv.
FIGURES: results/2026-12-13_both_pairs_census/<NNNN>_<TARGETID>.png, NNNN in TARGETID order.
"""

import io
import time
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
from astropy.table import Table, join
from scipy.signal import medfilt

from hubersed.io.desi import DESI_WAV, load_by_targetid
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

RES = PATHS["RESULTS"]
OUT = RES / Path(__file__).resolve().parent.name
CACHES = [
    RES / c / "cutouts"
    for c in ("2026-10-31_logp_vs_colour", "2026-11-01_gallery92", "2026-11-13_gallery105",
              "2026-11-24_outlier_census", "2026-11-25_v2_outlier_census")
]  # fmt: skip
CUT = (
    "https://www.legacysurvey.org/viewer/cutout.jpg?ra={}&dec={}&layer=ls-dr9&pixscale=0.262"
    "&size=96"
)


def cutout(t, ra, dec):
    """Return the jpg bytes of the cutout of target ``t``, downloading it if not cached."""
    for p in [c / f"{t}.jpg" for c in CACHES] + [OUT / "cutouts" / f"{t}.jpg"]:
        if p.exists():
            return p.read_bytes()
    data = urllib.request.urlopen(CUT.format(ra, dec), timeout=60).read()
    (OUT / "cutouts" / f"{t}.jpg").write_bytes(data)
    time.sleep(0.5)
    return data


d = Table.read(OUT / "rules.tsv", format="ascii.tab")["target_id",]
d.sort("target_id")
d["nn"] = [f"{k:04d}" for k in range(1, len(d) + 1)]
meta = Table.read(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits",
                  hdu="METADATA")["TARGETID", "RA", "DEC"]  # fmt: skip
d = join(d, meta, keys_left="target_id", keys_right="TARGETID")
d.sort("target_id")
d["nn", "target_id"].write(OUT / "figures.tsv", format="ascii.tab", overwrite=True)
(OUT / "cutouts").mkdir(parents=True, exist_ok=True)
use_apj_style()
for k, row in enumerate(d, 1):
    t = int(row["target_id"])
    flux, ivar, z, tid = load_by_targetid(t)
    assert tid == t, (tid, t)
    good = ivar > 0
    rest = DESI_WAV[good] / (1 + z)
    fig, (ax, ins) = plt.subplots(
        1, 2, figsize=(18, 4.6), gridspec_kw={"width_ratios": [5, 1], "wspace": 0.03}
    )
    ax.plot(rest, flux[good], color="0.6", lw=0.5)
    ax.plot(rest, medfilt(flux[good], 9), color="k", lw=0.6)
    ax.set_title(f"{k}/{len(d)}   {t}   z {z:.3f}", fontsize=12)
    ax.set_xlabel(r"rest wavelength [\AA]", fontsize=11)
    ax.set_ylabel(r"$f_\lambda$ [$10^{-17}$ erg s$^{-1}$ cm$^{-2}$ \AA$^{-1}$]", fontsize=11)
    ins.imshow(plt.imread(io.BytesIO(cutout(t, row["RA"], row["DEC"])), format="jpg"))
    ins.set_xticks([])
    ins.set_yticks([])
    fig.savefig(OUT / f"{row['nn']}_{t}.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
print(f"wrote {len(d)} figures to {OUT}")
