"""Find the light of a red star at z = 0 in the outlier spectra, from the molecular bands.

QUESTION: which outliers have an M star in the fibre that the line test of tag_checks.py misses?
INPUTS: classes.ecsv, sample.npz, DESI spectra, zpix-sv3-bright.fits, M star spectra from SPARCL.
SEED: 0, for the stars and the 1,500 unflagged galaxies of the control.
COMMAND: ``uv run --with sparclclient python experiments/2026-12-23_outlier_analysis/red_star.py``.
RESULT: 17 outliers have a red star, 7 of them new, against 0 of 1,500 unflagged galaxies. A star with
    20% of the light at 7,700-8,400 A is found in 50% of the tests, one with 30% in 91%.
Assumptions: a galaxy is the median spectrum of its class times a quartic. A star counts when it is
    above 5 sigma and beats the same star at 34 other redshifts by more than 3 sigma.
Table red_star.ecsv.
"""

from multiprocessing import get_context

import numpy as np
from astropy.io import fits
from astropy.table import Table
from sparcl.client import SparclClient

from hubersed.io.desi import load_spectrum
from hubersed.paths import PATHS

R = PATHS["RESULTS"]
OUT = R / "2026-12-23_outlier_analysis"
EDGES = np.arange(6000, 9400, 8.0)  # observed bins in Angstrom
WAVE = EDGES[:-1] + 4
REST = np.arange(3600, 9300, 5.0)
X = (WAVE - 7700) / 1700
SHIFTS = np.r_[0, np.linspace(-0.06, 0.06, 41)[np.r_[:17, 24:41]]]
LINES = [4364, 4862.7, 4960.3, 5008.2, 5877.2, 6302, 6365.5, 6549.9, 6564.6, 6585.3, 6718.3,
         6732.7, 7137.8, 7321.9, 7332.2, 9071]  # fmt: skip
RED = (WAVE > 7700) & (WAVE < 8400)


def star_templates(rng):
    """Return the median DESI spectra of four groups of M stars, by TiO strength, at all shifts."""
    with fits.open(PATHS["DATA"] / "desi_dr1" / "zpix-sv3-bright.fits", memmap=True) as h:
        d = h[1].data
        keep = (d["SPECTYPE"] == "STAR") & (d["ZWARN"] == 0) & (d["FIBERFLUX_R"] > 25)
        keep &= np.char.startswith(np.asarray(d["SUBTYPE"]).astype(str), "M")
        ids = rng.choice(d["TARGETID"][keep], 200, replace=False).tolist()
    client = SparclClient()
    want = {"targetid": ids, "data_release": ["DESI-DR1"]}
    found = client.find(outfields=["sparcl_id"], constraints=want, limit=1000).ids
    stars = client.retrieve(found, include=["wavelength", "flux"], dataset_list=["DESI-DR1"])
    wave = np.array(stars.records[0].wavelength)
    flux = np.array([r.flux / np.median(r.flux) for r in stars.records if np.median(r.flux) > 0])
    band = [np.median(flux[:, (wave > a) & (wave < b)], 1) for a, b in ((7128, 7137), (7044, 7048))]
    groups = np.array_split(np.argsort(band[0] / band[1]), 4)
    smooth = [np.convolve(np.median(flux[g], 0), np.ones(10) / 10, "same") for g in groups]
    return np.array([[np.interp(WAVE / (1 + s), wave, t) for t in smooth] for s in SHIFTS])


def read(tid):
    """Return the binned flux and weight of one spectrum, its redshift and its rest-frame flux."""
    s = load_spectrum(int(tid))
    good, wave, z = ~s.mask, s.spectral_axis.value, float(s.redshift.value)
    weight = np.where(good, s.uncertainty.array, 0)
    flux = np.interp(wave, wave[good], s.flux.value[good])
    norm = np.median(flux[good & (wave > 6500) & (wave < 7300)])
    total = np.histogram(wave, EDGES, weights=weight)[0]
    binned = np.histogram(wave, EDGES, weights=weight * flux)[0] / np.where(total > 0, total, 1)
    box = np.ones(15) / 15
    rest = [np.interp(REST, wave / (1 + z), np.convolve(a, box, "same"), np.nan, np.nan) for a in (flux, good)]  # fmt: skip
    return binned / norm, total * norm**2, z, np.where(rest[1] > 0.5, rest[0] / norm, np.nan)


def fit(flux, weight, z, galaxy, stars):
    """Return the significance of the best star, its margin over the shifted stars and its share."""
    ok = weight > 0
    ok &= ~np.any(np.abs(WAVE[:, None] / (1 + z) - LINES) < 14, axis=1)
    root = np.sqrt(weight[ok])
    base = np.interp(WAVE / (1 + z), REST, galaxy) * X ** np.arange(5)[:, None]
    q, _ = np.linalg.qr((base[:, ok] * root).T)
    data, star = flux[ok] * root, stars[..., ok] * root
    data, star = data - q @ (q.T @ data), star - (star @ q) @ q.T
    norm = np.sqrt((star**2).sum(-1))
    sigma = star @ data / norm / np.sqrt(data @ data / (ok.sum() - 5))
    k = sigma[0].argmax()
    share = (star[0, k] @ data) / norm[0, k] ** 2 * stars[0, k, RED].mean()
    return sigma[0, k], sigma[0, k] - sigma[1:].max(), share / flux[RED & (weight > 0)].mean()


def medians(spectra, quiet):
    """Return the median rest-frame spectrum of the star-forming and of the quiescent galaxies."""
    rest = np.array([s[3] for s in spectra])
    both = [np.nanmedian(rest[k], 0) for k in (~quiet, quiet)]
    return [np.where(np.isfinite(g), g, 1) for g in both]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    stars = star_templates(rng)
    classes = Table.read(OUT / "classes.ecsv")
    ids, quiet = classes["TARGETID"], classes["class"] == "weak or no lines"
    sample = np.load(R / "2026-12-12_factorized_outlier_flows" / "sample.npz")["target_id"]
    control = rng.choice(sample[~np.isin(sample, ids)], 1500, replace=False)
    with fits.open(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits") as h:
        width = dict(
            zip(h["METADATA"].data["TARGETID"], h["FASTSPEC"].data["HALPHA_EW"], strict=True)
        )
    with get_context("fork").Pool(8) as pool:
        spectra = pool.map(read, [*ids, *control], chunksize=25)
    parts = {"outliers": (spectra[: len(ids)], np.array(quiet))}
    parts["control"] = (spectra[len(ids) :], np.array([width[i] < 3 for i in control]))
    for name, (group, q) in parts.items():
        galaxy = medians(group, q)
        result = np.array(
            [fit(*s[:3], galaxy[int(k)], stars) for s, k in zip(group, q, strict=True)]
        )
        hit = (result[:, 0] > 5) & (result[:, 1] > 3)
        print(name, len(group), "spectra,", hit.sum(), "with a red star")
        if name == "outliers":
            table = Table(result.round(2), names=["sigma", "margin", "share"])
            table.add_column(ids, index=0, name="target_id")
            table.write(OUT / "red_star.ecsv", overwrite=True)
            table[hit].pprint_all()
    for share in (0.1, 0.2, 0.3):  # add a star to unflagged galaxies
        found = []
        for i, (s, k) in enumerate(zip(group[:300], q[:300], strict=True)):
            star = stars[0, i % 4] / stars[0, i % 4, RED].mean()
            level = np.median(s[0][RED & (s[1] > 0)]) * share / (1 - share)
            sigma, margin, _ = fit(s[0] + level * star, *s[1:3], galaxy[int(k)], stars)
            found.append(sigma > 5 and margin > 3)
        print(
            f"a star with {share:.0%} of the light at 7,700-8,400 A is found in {np.mean(found):.0%}"
        )
