"""Model ladder of one poco_repeats target, with its SV3 recoadd, recoadd fit and chi of six models.

As 2026-10-08_continuum_outlier/spectrum_ladder_recoadd.py for 39627757533007793, with pocoMC
max-likelihood models in place of the nautilus and MAP ones, and ticks at the absorption features
that quiescent-galaxy papers mark most often.
COMMAND: ``uv run --no-sync python experiments/2026-11-01_poco_repeats/ladder_plot.py --tid <TARGETID>``.
OUTPUT: results/2026-11-01_poco_repeats/<TARGETID>/ladder.png.
"""

# %%
import argparse
import io

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from matplotlib.patches import Circle
from PIL import Image
from scipy.signal import medfilt
from spender.data.desi import DESI

from hubersed.conversion import to_flambda
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style
from hubersed.sps.utils import _airtovac, load_lines

RES = PATHS["RESULTS"] / "2026-11-01_poco_repeats"
CUTOUTS = RES / "cutouts"
VAC = PATHS["DATA"] / "fastspec-iron-sv3-bright.fits"
CUT_PX, PIXSCALE = 96, 0.262  # cutout size in px and arcsec per px
FIBRE_DIAM = 1.5  # arcsec, DESI fibre on the sky
N_MEDIAN = 9
FS = 16  # every label, tick label and legend entry
# Features marked most often on quiescent spectra (Kriek+09, Gallazzi+14, Belli+17, Belli+19,
# Straatman+18, Carnall+22), as black ticks above the spectrum, as Carnall+22 Fig. 2. Rest vacuum
# wavelengths from the hubersed absorption line list (air converted to vacuum). Fe5270 and Fe5335,
# not in that list, are the centres of their Lick feature bands in FSPS allindices.dat, taken as air.
_AB = {str(r["longname"]): float(r["wave_vac"]) for r in load_lines()["absorption"]}
TICKS = {  # label: tick wavelengths
    "Ca II H+K": (_AB["K (Ca II 3933)"], _AB["H (Ca II 3968)"]),
    r"H$\delta$": (_AB["Balmer \u03b4"],),
    r"H$\gamma$": (_AB["Balmer \u03b3"],),
    r"H$\beta$": (_AB["Balmer \u03b2"],),
    "Mg b": (_AB["Mg I 5175"],),
    "Fe5270, 5335": (
        float(_airtovac(0.5 * (5245.650 + 5285.650))),
        float(_airtovac(0.5 * (5312.125 + 5352.125))),
    ),
    "Na D": (_AB["D2 (Na I 5889)"], _AB["D1 (Na I 5895)"]),
    r"H$\alpha$": (_AB["Balmer \u03b1"],),
}


def steps(tid):
    """Return (label, file, colour) of each step, in ladder order."""
    d = RES / str(tid)
    return (
        ("MILES", d / "miles" / f"{tid}_miles_maxl.npz", "#b2182b"),
        ("C3K HR (degraded)", d / "c3k_hr" / f"{tid}_c3k_hr_maxl.npz", "#2166ac"),
        ("C3K HR + afe (degraded)", d / "c3k_hr_afe" / f"{tid}_c3k_hr_afe_maxl.npz", "#e66101"),
        ("C3K ER + afe", d / "median_lsf" / f"{tid}_median_lsf_pred.npz", "#1b7837"),
        ("C3K ER + afe + R matrix, DR1 coadd", d / f"{tid}_poco_maxl.npz", "#762a83"),
        ("C3K ER + afe + R matrix, recoadd", d / "recoadd" / f"{tid}_recoadd_maxl.npz", "#1b9e77"),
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


def flam(d, x):
    """Return maggies on the file's wavelength grid in 1e-17 erg/s/cm^2/A, NaN off its fit."""
    f = to_flambda(d["wave"] * u.AA, np.asarray(x, float) * u.mgy).value
    return np.where(d["good"], f, np.nan)


def main(tid):
    """Draw the ladder of ``tid``."""
    st = steps(tid)
    top = st[-1] if st[-1][1].exists() else st[-2]
    rc = np.load(top[1])
    z = float(rc["z"])
    print(f"z = {z:.5f}")
    rest = rc["wave"] / (1 + z)
    data = flam(rc, rc["flux"])
    med = np.full(data.size, np.nan)
    med[rc["good"]] = medfilt(data[rc["good"]], N_MEDIAN)
    chis, lo, hi = [], np.inf, -np.inf
    for label, path, _ in st:
        if not path.exists():
            chis.append(None)
            print(f"{label:36s} not run yet")
            continue
        d = np.load(path)
        assert np.allclose(d["wave"], rc["wave"]), f"{path.name} is on another grid"
        assert abs(float(d["z"]) - z) < 1e-6, f"{path.name} has another redshift"
        with np.errstate(divide="ignore", invalid="ignore"):
            chi = np.where(d["good"], (d["flux"] - d["sp_best"]) / d["unc"], np.nan)
        chis.append(chi)
        r = d["wave"][d["good"]] / (1 + z)
        lo, hi = min(lo, r.min()), max(hi, r.max())
        g = np.isfinite(chi)
        print(f"{label:36s} chi2 {np.sum(chi[g] ** 2):8.1f} on {g.sum()} px, "
              f"chi2/N {np.mean(chi[g] ** 2):.3f}")  # fmt: skip

    use_apj_style()
    fig, ax = plt.subplots(1 + len(st), 1, figsize=(14, 4 + 1.6 * len(st)), sharex=True,
                           gridspec_kw={"height_ratios": [3] + [1] * len(st), "hspace": 0.06})  # fmt: skip
    ax[0].plot(rest, data, color="0.6", lw=0.6, label="DESI Spectrum")
    ax[0].plot(rest, med, color="k", lw=0.5, label="Median Filter")
    ax[0].plot(rest, flam(rc, rc["sp_best"]), color=top[2], lw=0.9, label="Model Fit")
    ax[0].set_ylim(bottom=0)
    ax[0].set_ylabel(r"$f_\lambda$ [$10^{-17}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$]", fontsize=FS)
    ax[0].legend(frameon=False, fontsize=FS, loc="lower center", bbox_to_anchor=(0.5, 1.27), ncol=3)
    for a, (label, _, colour), chi in zip(ax[1:], st, chis, strict=True):
        if chi is None:
            label = f"{label} (not run yet)"
        else:
            a.plot(rest, chi, color=colour, lw=0.5)
        for h in (-2, 2):
            a.axhline(h, color="0.3", ls="--", lw=1)
        a.axhline(0, color="0.3", lw=0.6)
        a.set_ylim(-5, 5)
        a.set_yticks([-4, -2, 0, 2, 4])
        a.set_ylabel(r"$\chi$", fontsize=FS)
        a.text(0.01, 0.93, label, transform=a.transAxes, ha="left", va="top", fontsize=FS,
               bbox=dict(facecolor="white", edgecolor=colour, boxstyle="round,pad=0.25"))  # fmt: skip
    ax[-1].set_xlim(lo, hi)
    trans = ax[0].get_xaxis_transform()
    for n, ws in TICKS.items():
        m = float(np.mean(ws))
        for w in ws:
            ax[0].axvline(w, ymin=0.95, ymax=1.0, color="k", lw=1.2)
        if lo < m < hi:
            ax[0].text(m, 1.01, n, transform=trans, rotation=90, fontsize=FS, ha="center",
                       va="bottom")  # fmt: skip
    ins = ax[0].inset_axes([0.885, 0.58, 0.11, 0.34])  # below the line ticks
    img = cutout(tid)
    ins.imshow(img, origin="upper")
    c = ((img.width - 1) / 2, (img.height - 1) / 2)
    ins.add_patch(Circle(c, 0.5 * FIBRE_DIAM / PIXSCALE, fill=False, ec="lime", lw=1.0))
    ins.set_axis_off()
    ax[-1].set_xlabel(r"rest wavelength [$\AA$]", fontsize=FS)
    for a in ax:
        a.tick_params(labelsize=FS)
    path = RES / str(tid) / "ladder.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tid", type=int, required=True)
    main(ap.parse_args().tid)
