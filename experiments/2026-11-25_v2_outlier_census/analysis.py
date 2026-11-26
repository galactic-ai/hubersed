"""DR1 coadd spectrum and Legacy DR9 cutout of each of the 185 v2 outliers.

As experiments/2026-11-24_outlier_census/analysis.py, whose cutout function is reused; the census
cutouts are one more cache.
QUESTION: what does each of the 185 look like, spectrum and image, for the visual tags?
HYPOTHESIS: none registered; a visual look.
INPUTS: results/2026-11-25_v2_outlier_census/sample.tsv (sample.py), data/datasets/desi_sv3_bright_v1,
data/fastspecfit_v4.0/fastspec-iron-sv3-bright.fits, the cutouts of the census and its caches.
SEED: none.
COMMAND: ``uv run python experiments/2026-11-25_v2_outlier_census/analysis.py``.
RESULT: figures only.
FIGURES: results/2026-11-25_v2_outlier_census/<NNN>_<TARGETID>.png, NNN the row of sample.tsv.
"""

# %%
import importlib.util
import io
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from astropy.io import fits
from scipy.signal import medfilt

from hubersed.io.desi import DESI_WAV, load_by_targetid
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

HERE = Path(__file__).resolve().parent
OUT = PATHS["RESULTS"] / HERE.name
N_MEDIAN = 9


def census_module():
    """Load the census analysis.py, with its cutouts as one more cache and this folder as output."""
    path = HERE.parent / "2026-11-24_outlier_census" / "analysis.py"
    spec = importlib.util.spec_from_file_location("census_analysis", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.CACHES = [*mod.CACHES, mod.OUT / "cutouts"]
    mod.OUT = OUT
    return mod


def main():
    """Write one spectrum-and-cutout figure per target."""
    census = census_module()
    tids = [int(t) for t in pd.read_csv(OUT / "sample.tsv", sep="\t")["target_id"]]
    with fits.open(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits") as h:
        md = h["METADATA"].data
        pos = {int(t): (float(r), float(d)) for t, r, d in zip(md["TARGETID"], md["RA"], md["DEC"],
                                                               strict=True)}  # fmt: skip
    (OUT / "cutouts").mkdir(parents=True, exist_ok=True)
    use_apj_style()
    for k, t in enumerate(tids, 1):
        flux, ivar, z, tid = load_by_targetid(t)
        assert tid == t, (tid, t)
        good = ivar > 0
        rest = DESI_WAV[good] / (1 + z)
        fig, (ax, ins) = plt.subplots(
            1, 2, figsize=(18, 4.6), gridspec_kw={"width_ratios": [5, 1], "wspace": 0.03}
        )
        ax.plot(rest, flux[good], color="0.6", lw=0.5)
        ax.plot(rest, medfilt(flux[good], N_MEDIAN), color="k", lw=0.6)
        ax.set_title(f"{k}/{len(tids)}   {t}   z {z:.3f}", fontsize=12)
        ax.set_xlabel(r"rest wavelength [\AA]", fontsize=11)
        ax.set_ylabel(r"$f_\lambda$ [$10^{-17}$ erg s$^{-1}$ cm$^{-2}$ \AA$^{-1}$]", fontsize=11)
        ins.imshow(plt.imread(io.BytesIO(census.cutout(t, *pos[t])), format="jpg"), origin="upper")
        ins.set_xticks([])
        ins.set_yticks([])
        fig.savefig(OUT / f"{k:03d}_{t}.png", dpi=100, bbox_inches="tight")
        plt.close(fig)
    print(f"wrote {len(tids)} figures to {OUT}")


if __name__ == "__main__":
    main()
