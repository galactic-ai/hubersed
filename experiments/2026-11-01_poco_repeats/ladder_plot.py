"""Model ladder of one poco_repeats target, with its SV3 recoadd, recoadd fit and chi of the four paper steps.

As 2026-10-08_continuum_outlier/spectrum_ladder_recoadd.py for 39627757533007793, with pocoMC
max-likelihood models in place of the nautilus and MAP ones, and ticks at the absorption features
that quiescent-galaxy papers mark most often. Steps that have not been run are left out.
COMMAND: ``uv run --no-sync python experiments/2026-11-01_poco_repeats/ladder_plot.py --tid <TARGETID>``.
OUTPUT: results/2026-11-01_poco_repeats/<TARGETID>/ladder.png.
"""

# %%
import argparse
import io

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from PIL import Image
from spender.data.desi import DESI

from hubersed.paths import PATHS
from hubersed.plotting.spectra import ABSORPTION_LINES, LADDER_COLOURS, add_cutout, ladder_figure

RES = PATHS["RESULTS"] / "2026-11-01_poco_repeats"
CUTOUTS = RES / "cutouts"
VAC = PATHS["DATA"] / "fastspec-iron-sv3-bright.fits"
CUT_PX, PIXSCALE = 96, 0.262  # cutout size in px and arcsec per px
FIBRE_DIAM = 1.5  # arcsec, read by 2026-11-14_poco_psb_sfh


def steps(tid):
    """Return (label, file, colour) of each step, in ladder order."""
    d = RES / str(tid)
    # paper steps 1-4; the degraded C3K HR fits and the median-LSF prediction are left out;
    # colours follow the roles of the case-1 ladder, which has the second one
    miles, _, rmatrix, afe, recoadd = LADDER_COLOURS
    return (
        ("1 MILES", d / "miles" / f"{tid}_miles_maxl.npz", miles),
        ("2 C3K ER + R matrix", d / "afe0" / f"{tid}_afe0_maxl.npz", rmatrix),
        ("3 C3K ER + R matrix + afe", d / f"{tid}_poco_maxl.npz", afe),
        ("4 as 3, recoadd", d / "recoadd" / f"{tid}_recoadd_maxl.npz", recoadd),
    )


def radec(tid):
    """Return the RA and Dec of ``tid`` in degrees from the VAC METADATA."""
    meta = Table.read(VAC, hdu="METADATA")
    (i,) = np.flatnonzero(np.asarray(meta["TARGETID"], np.int64) == tid)
    return float(meta["RA"][i]), float(meta["DEC"][i])


def cutout(tid):
    """Return the DR10 cutout of ``tid``, fetched once with spender and then read from the cache."""
    path = CUTOUTS / f"{tid}.jpg"
    if not path.exists():
        ra, dec = radec(tid)
        CUTOUTS.mkdir(parents=True, exist_ok=True)
        path.write_bytes(DESI.get_image(ra=ra, dec=dec, size=CUT_PX, pixscale=PIXSCALE,
                                        bands="griz"))  # fmt: skip
    return Image.open(io.BytesIO(path.read_bytes()))


def main(tid):
    """Draw the ladder of ``tid``."""
    ladder = []
    for label, path, colour in steps(tid):
        if not path.exists():
            print(f"{label:36s} not run yet")
            continue
        d = np.load(path)
        step = {k: d[k] for k in ("wave", "flux", "unc")}
        step |= {"z": float(d["z"]), "model": d["sp_best"], "mask": d["good"]}
        ladder.append(step | {"color": colour, "label": label})
    fig, ax = ladder_figure(ladder, ABSORPTION_LINES)
    add_cutout(ax[0], cutout(tid))
    for step, a in zip(ladder, ax[1:], strict=True):
        chi2 = np.nansum(a.lines[0].get_ydata() ** 2)
        n = step["mask"].sum()
        print(f"{step['label']:36s} chi2 {chi2:8.1f} on {n} px, chi2/N {chi2 / n:.3f}")
    fig.savefig(RES / str(tid) / "ladder.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tid", type=int, required=True)
    main(ap.parse_args().tid)
