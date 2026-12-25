"""Pages for the blind look at the 296 baseline outliers in the small classes of baseline_analysis.py.

INPUTS: classes.ecsv, FastSpecFit METADATA, the DESI spectra and Legacy Surveys cutouts.
SEED: 1, for the page order, so that the order does not show the class.
COMMAND: ``uv run python experiments/2026-12-23_outlier_analysis/look_pages.py``.
FIGURES: look/NNN.png. Red marks are lines at the catalogue redshift, blue marks are star lines at z = 0,
circles are the fibre fluxes of the image scaled to the spectrum in r. look_key.ecsv has the TARGETIDs.
"""

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table, join
from scipy.signal import medfilt

from hubersed.conversion import DESI_FLAM
from hubersed.io.cutouts import fetch_cutout
from hubersed.io.desi import load_spectrum
from hubersed.paths import PATHS
from hubersed.plotting.spectra import ABSORPTION_LINES, EMISSION_LINES

OUT = PATHS["RESULTS"] / "2026-12-23_outlier_analysis"
(OUT / "look").mkdir(exist_ok=True)
BANDS = {"G": 4770, "R": 6430, "Z": 9170}
GALAXY = np.concatenate([*EMISSION_LINES.values(), *ABSORPTION_LINES.values()])
STAR = np.concatenate([*ABSORPTION_LINES.values(), (4305.6, 8500.4, 8544.4, 8664.5)])

# %% The galaxies, in random order
t = Table.read(OUT / "classes.ecsv")
small = ~np.isin(t["class"], ["star-forming", "weak or no lines"]) & ~np.ma.getmaskarray(
    t["baseline"]
)
meta = Table.read(
    PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits", hdu="METADATA"
)
t = join(
    t["TARGETID", "class"][small],
    meta[["TARGETID", "RA", "DEC", "Z", *(f"FIBERTOTFLUX_{b}" for b in BANDS)]],
)
t = t[np.random.default_rng(1).permutation(len(t))]
t["look"] = np.arange(1, len(t) + 1)
t["look", "TARGETID", "class", "Z"].write(OUT / "look_key.ecsv", overwrite=True)

# %% One page each, the whole spectrum above and five zooms below, not corrected for Milky Way dust
for row in t:
    jpg = OUT / "cutouts" / f"{row['TARGETID']}.jpg"
    fetch_cutout(jpg, row["RA"], row["DEC"])
    s = load_spectrum(row["TARGETID"])
    good, zp1 = ~s.mask, 1 + row["Z"]
    wave, flux = s.spectral_axis.value[good], s.flux.value[good]
    smooth = medfilt(flux, 9)
    fig = plt.figure(figsize=(15, 8), layout="constrained")
    grid = fig.add_gridspec(2, 5, height_ratios=(1.2, 1))
    top = fig.add_subplot(grid[0, :4])
    image = [(row[f"FIBERTOTFLUX_{b}"] * 3.631 * u.uJy).to_value(DESI_FLAM, u.spectral_density(w * u.AA)) for b, w in BANDS.items()]  # fmt: skip
    scale = np.median(flux[np.abs(wave - BANDS["R"]) < 500]) / image[1]
    top.plot(
        np.array(list(BANDS.values())) / zp1,
        np.array(image) * scale,
        "o",
        ms=12,
        mfc="none",
        mec="C1",
        mew=2,
    )
    low, high = np.percentile(smooth, [0.5, 99.5])
    top.set(xlim=wave[[0, -1]] / zp1, ylim=(min(0, low), high + 0.25 * (high - min(0, low))))
    top.set_title(f"page {row['look']}, z = {row['Z']:.4f}, x axis in rest wavelength [A]")
    zooms = {"blue end, observed 3600-4400": np.array([3600, 4400]) / zp1, "[OII] and the 4000 A break": (3650, 4150), "Hbeta and [OIII]": (4820, 5060), "Halpha, [NII] and [SII]": (6450, 6780)}  # fmt: skip
    zooms |= {"Mg II": (2700, 2900)} if row["Z"] > 0.35 else {"Na D": (5800, 5980)}
    axes = [top, *(fig.add_subplot(grid[1, i]) for i in range(5))]
    for ax, (name, window) in zip(axes[1:], zooms.items(), strict=True):
        ax.set(title=name, xlim=window)
        inside = (wave / zp1 > window[0]) & (wave / zp1 < window[1])
        if inside.any():
            low, high = (
                np.percentile(flux[inside], [1, 99])
                if "blue" in name
                else (flux[inside].min(), flux[inside].max())
            )
            ax.set_ylim(min(low, 0) if "blue" in name else low, high)
    gaps = np.flatnonzero(np.diff(wave) > 3) + 1
    x, y, m = (np.insert(a, gaps, np.nan) for a in (wave / zp1, flux, smooth))
    for ax in axes:
        ax.plot(x, y, color="0.65", lw=0.6)
        ax.plot(x, m, color="k", lw=0.9 if ax is top else 0.6)
        ax.axhline(0, color="0.5", lw=0.6)
        ax.vlines(GALAXY, 0.94, 1, color="r", lw=1, transform=ax.get_xaxis_transform())
        ax.vlines(STAR / zp1, 0, 0.06, color="b", lw=1, transform=ax.get_xaxis_transform())
    ax = fig.add_subplot(grid[0, 4])
    ax.imshow(plt.imread(jpg))
    ax.add_patch(plt.Circle((47.5, 47.5), 0.75 / 0.262, fill=False, ec="lime"))
    ax.set_title("25 arcsec, fibre in green")
    ax.axis("off")
    fig.savefig(OUT / "look" / f"{row['look']:03d}.png", dpi=80)
    plt.close(fig)
