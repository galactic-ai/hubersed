"""Colour of the case-2 spectrum against its fibre photometry and the other galaxies on its petal.

QUESTION: is the spectrum of 39633332836764152 bluer than the imaging, and does its petal share the offset?
HYPOTHESIS: none registered.
INPUTS: FastSpecFit v4.0 SV3 bright, the DR1 coadd and our recoadd, BASS g and r, the QA file of tile 314.
SEED: none.
COMMAND: ``uv run --no-sync python experiments/2026-11-25_case2_caveats/analysis.py``.
RESULT: 2026-12-20. The spectrum is 0.369 mag bluer in g - r, reached by 0.39% of 260,143 galaxies, and
holds 2.37 (g) and 1.69 (r) times the fibre flux (99.2th and 92.8th percentiles). It is the bluest of 59
on its petal (median of the others -0.018). The fibre has the low effective time flag (bit 15, 168 s).
SDSS has no spectrum within 3 arcsec.
Assumptions: Tractor gives one colour per source, so a colour gradient in the fibre would not show.
FIGURES: none. Table in results/2026-11-25_case2_caveats/colours.ecsv.
"""

# %%
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astroquery.sdss import SDSS
from sedpy.observate import Filter

from hubersed.io.desi import load_spectrum
from hubersed.paths import PATHS

TID = 39633332836764152
TILE = "314"
DATA, RESULTS = PATHS["DATA"], PATHS["RESULTS"]
OUT = RESULTS / Path(__file__).resolve().parent.name
RECOADD = (
    RESULTS / "2026-11-01_poco_repeats" / str(TID) / "recoadd" / "resolution_matrix_rows_ivar.npz"
)

# %% flux in the spectrum over the fibre flux, for every SV3 bright galaxy
with fits.open(DATA / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits") as hdus:
    meta, phot = hdus["METADATA"].data, hdus["SPECPHOT"].data
    galaxies = Table({k: meta[k] for k in ("TARGETID", "RA", "DEC", "TILEID_LIST")})
    for b in "GR":
        # FIBERFLUX is corrected for Milky Way dust and FLUX_SYNTH is not
        galaxies[f"fibre_{b}"] = meta[f"FIBERFLUX_{b}"] * meta[f"MW_TRANSMISSION_{b}"]
        galaxies[f"spectrum_{b}"] = phot[f"FLUX_SYNTH_{b}"]
fluxes = np.array([galaxies[f"{k}_{b}"] for k in ("fibre", "spectrum") for b in "GR"])
galaxies = galaxies[np.all(np.isfinite(fluxes) & (fluxes > 0), axis=0)]
for b in "GR":
    galaxies[b] = galaxies[f"spectrum_{b}"] / galaxies[f"fibre_{b}"]
galaxies["d_gr"] = -2.5 * np.log10(galaxies["G"] / galaxies["R"])
(target,) = galaxies[galaxies["TARGETID"] == TID]

# %% galaxies observed only on this tile, by petal
(path,) = (DATA / "iron_tileqa" / TILE).glob(f"tile-qa-{TILE}-*.fits")
fibres = Table.read(path, hdu="FIBERQA")
(fibre,) = fibres[fibres["TARGETID"] == TID]
petal = np.isin(galaxies["TARGETID"], fibres["TARGETID"][fibres["PETAL_LOC"] == fibre["PETAL_LOC"]])
tile = np.char.strip(galaxies["TILEID_LIST"].astype(str)) == TILE
others = galaxies["TARGETID"] != TID

table = Table(names=("sample", "n", "g_ratio", "r_ratio", "d_gr"), dtype=("U24", int, *"fff"))
for name, sel in {
    "this galaxy": ~others,
    "others on its petal": tile & petal & others,
    "other petals of the tile": tile & ~petal,
    "all SV3 bright": np.ones(len(galaxies), bool),
}.items():
    table.add_row((name, sel.sum(), *(np.median(galaxies[k][sel]) for k in ("G", "R", "d_gr"))))

# %% our own synthetic photometry of the DR1 coadd and the recoadd
dr1, recoadd = load_spectrum(TID), np.load(RECOADD)
wave = dr1.spectral_axis.value
curves = [
    Table.read(DATA / "filters" / "speclite_v1.0.0" / f"BASS-{b}.ecsv", format="ascii.ecsv")
    for b in "gr"
]
for name, flux, ivar in (
    ("DR1 coadd", dr1.flux.value, dr1.uncertainty.array),
    ("recoadd", recoadd["flux"], recoadd["ivar"]),
):
    good = ivar > 0
    flux = np.interp(wave, wave[good], flux[good]) * 1e-17
    g, r = (
        10 ** (-0.4 * (Filter(data=(c["wavelength"], c["response"])).ab_mag(wave, flux) - 22.5))
        for c in curves
    )
    g, r = g / target["fibre_G"], r / target["fibre_R"]
    table.add_row((name, 1, g, r, -2.5 * np.log10(g / r)))
table.round(3)
table.pprint_all()
OUT.mkdir(parents=True, exist_ok=True)
table.write(OUT / "colours.ecsv", overwrite=True)

bluer = np.mean(galaxies["d_gr"] <= target["d_gr"])
percentiles = [100 * np.mean(galaxies[b] < target[b]) for b in "GR"]
print(f"as blue {bluer:.2%}, percentile in g and r {np.round(percentiles, 1)}")
print(
    f"petal {fibre['PETAL_LOC']}, rank {1 + np.sum(galaxies['d_gr'][tile & petal] < target['d_gr'])}"
)
print(f"QAFIBERSTATUS {fibre['QAFIBERSTATUS']}, EFFTIME_SPEC {fibre['EFFTIME_SPEC']:.0f} s")
position = SkyCoord(target["RA"], target["DEC"], unit="deg")
print("SDSS:", SDSS.query_region(position, radius=3 * u.arcsec, spectro=True, data_release=17))
