"""Is starlight from a nearby star in the fibre of a continuum case (256, 086)?

QUESTION: do the DESI spectra of 256 (39633332836764152) and 086 (39627836721463943) show stellar
absorption lines at z = 0 (a), and which Gaia DR3 stars lie within 30 arcsec, and how much light could
their PSF wings put in a 1.5 arcsec fibre (b)?
HYPOTHESIS: none registered. A star that supplies the blue excess of analysis.py (about half the g
flux) would leave z = 0 lines deeper than the null.
INPUTS: the SV3 DR1 coadd (load_spectrum); main bright spectra in
results/2026-11-01_repeats92/sparcl_spectra.npz; the hubersed absorption line list (air converted to
vacuum); Gaia DR3 from VizieR (I/355/gaiadr3) via astroquery; FastSpecFit v4.0 SV3 bright METADATA for the fibre fluxes.
SEED: none (fixed velocity grid for the null).
COMMAND: ``uv run --no-sync python experiments/2026-11-25_case2_caveats/stars.py --tid <TID>``.
RESULT: 2026-11-25. (a) No z = 0 stellar absorption: stack depth +0.098 +- 0.051 (256 SV3, +2.0 null
sd), +0.145 +- 0.053 (086 SV3, +3.0) and -0.043 +- 0.053 (086 main, -0.7); a star giving half the g light
would leave negative depths. (b) No bright star near either: 256's nearest other source is G 19.29 at
9.9 arcsec (parallax/err 0.8), 086's nearest star G 14.38 at 22.6 arcsec (parallax/err 14.2); Moffat
fibre fractions of 1e-6 or less give far below 0.01 nmgy, against a g excess of about 2.5 nmgy. The
Gaia source at 0.0 arcsec is each galaxy itself.
Assumptions: Moffat beta 3.5 with the GFA seeing as FWHM (no measured wing); Gaia G stands in for g;
the running median keeps lines narrower than about 100 pixels.
FIGURES: results/2026-11-25_case2_caveats/<TID>/ stars.txt, z0_stack.png, gaia.csv.
"""

# %%
import argparse

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from scipy.ndimage import median_filter

from hubersed.io.desi import load_spectrum
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style
from hubersed.sps.utils import load_lines

OUT = PATHS["RESULTS"] / "2026-11-25_case2_caveats"
VAC = PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits"
SPARCL = PATHS["RESULTS"] / "2026-11-01_repeats92" / "sparcl_spectra.npz"
C_KMS = 299792.458
# z = 0 stellar lines for the stack, by long name in the hubersed absorption list; Na D is kept apart,
# since the 5890 A sky line sits on it
STACK = ("K (Ca II 3933)", "H (Ca II 3968)", "G (Ca I 4307)", "Balmer γ", "Balmer β",
         "Mg I 5175", "Balmer α")  # fmt: skip
NAD = ("D2 (Na I 5889)", "D1 (Na I 5895)")
HALF = 4.0  # A, half-width of each line window
MEDIAN_PIX = 101  # running median that sets the local continuum
NULL_KMS = np.concatenate([np.arange(-20000, -1999, 250), np.arange(2000, 20001, 250)])
GAIA_RADIUS = 30.0  # arcsec
FIBRE_R = 0.75  # arcsec
MOFFAT_BETA = 3.5  # assumed PSF wing shape, not measured
NMGY_G0 = 22.5  # AB zero point of nanomaggies


def spectra(tid):
    """Return the DESI spectra of ``tid``: SV3 DR1 and any main bright spectrum (SPARCL)."""
    s = load_spectrum(tid)
    out = {"SV3 DR1": (np.asarray(s.spectral_axis.value, float), np.asarray(s.flux.value, float),
                       np.asarray(s.uncertainty.array, float))}  # fmt: skip
    sc = np.load(SPARCL)
    for j in np.flatnonzero((sc["targetid"] == tid) & (sc["survey"] == "main")):
        out[f"main {sc['program'][j]}"] = (
            np.asarray(sc["wavelength"], float), np.asarray(sc["flux"][j], float),
            np.asarray(sc["ivar"][j], float) * (np.asarray(sc["mask"][j]) == 0),
        )  # fmt: skip
    return out


def residual(wave, flux, ivar):
    """Return flux over its running median minus 1, and the inverse variance of that ratio."""
    good = ivar > 0
    f = np.where(good, flux, np.interp(wave, wave[good], flux[good]))
    cont = median_filter(f, MEDIAN_PIX, mode="nearest")
    return f / cont - 1, np.where(good, ivar * cont**2, 0.0)


def depth(wave, res, w, centres):
    """Return the inverse-variance mean residual inside +-HALF of ``centres`` and its 1 sigma."""
    sel = np.zeros(wave.size, bool)
    for c in centres:
        sel |= np.abs(wave - c) < HALF
    sel &= w > 0
    return float(np.sum(res[sel] * w[sel]) / np.sum(w[sel])), float(1 / np.sqrt(np.sum(w[sel])))


def moffat_fraction(sep, fwhm, beta=MOFFAT_BETA):
    """Return the fraction of a point source's light inside the fibre at separation ``sep``.

    Moffat profile of the given FWHM, integrated over a FIBRE_R disc by a fine grid.
    """
    alpha = fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1))
    g = np.linspace(-FIBRE_R, FIBRE_R, 201)
    xx, yy = np.meshgrid(g, g)
    inside = xx**2 + yy**2 <= FIBRE_R**2
    r2 = (xx + sep) ** 2 + yy**2
    prof = (beta - 1) / (np.pi * alpha**2) * (1 + r2 / alpha**2) ** (-beta)
    return float(np.sum(prof[inside]) * (g[1] - g[0]) ** 2)


def main(tid, seeing):
    """Run the z = 0 stack and the Gaia query for ``tid`` and write stars.txt."""
    out = OUT / str(tid)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    ab = {str(r["longname"]): float(r["wave_vac"]) for r in load_lines()["absorption"]}
    stack = [ab[n] for n in STACK]
    nad = [ab[n] for n in NAD]
    with fits.open(VAC, memmap=True) as h:
        m = h["METADATA"].data
        i = int(np.flatnonzero(m["TARGETID"] == tid)[0])
        ra, dec, z = float(m["RA"][i]), float(m["DEC"][i]), float(m["Z"][i])
        fibg = float(m["FIBERFLUX_G"][i])
    say(f"# {tid}, z = {z:.5f}")
    say(f"## (a) z = 0 stellar lines: residual over a {MEDIAN_PIX}-pixel running median, mean inside "
        f"+-{HALF:.0f} A; null from the same lines shifted by 2000-20000 km/s")  # fmt: skip
    say(
        "stack lines (vacuum): "
        + ", ".join(f"{n} {w:.1f}" for n, w in zip(STACK, stack, strict=True))
    )
    use_apj_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, (wave, flux, ivar) in spectra(tid).items():
        res, w = residual(wave, flux, ivar)
        d0, e0 = depth(wave, res, w, stack)
        null = np.array([depth(wave, res, w, [c * (1 + v / C_KMS) for c in stack])[0]
                         for v in NULL_KMS])  # fmt: skip
        mu, sd = float(np.mean(null)), float(np.std(null))
        dn, en = depth(wave, res, w, nad)
        nulln = np.array([depth(wave, res, w, [c * (1 + v / C_KMS) for c in nad])[0]
                          for v in NULL_KMS])  # fmt: skip
        say(f"{name}: stack depth {d0:+.4f} +- {e0:.4f} (noise); null mean {mu:+.4f}, sd {sd:.4f}; "
            f"(depth - null mean) / null sd = {(d0 - mu) / sd:+.1f}")  # fmt: skip
        say(f"{name}: Na D depth {dn:+.4f} +- {en:.4f}; null mean {np.mean(nulln):+.4f}, sd "
            f"{np.std(nulln):.4f} (the 5890 A sky line overlaps)")  # fmt: skip
        vel = np.linspace(-1500, 1500, 121)
        prof = []
        for c in stack:
            vv = (wave / c - 1) * C_KMS
            sel = (np.abs(vv) < 1600) & (w > 0)
            prof.append(np.interp(vel, vv[sel], res[sel], left=np.nan, right=np.nan))
        axes[0].plot(vel, np.nanmean(prof, axis=0), lw=1.0, label=name)
        axes[1].hist(null, bins=20, histtype="step", label=f"{name} null")
        axes[1].axvline(d0, ls="--", lw=1.0)
    axes[0].axvline(0, color="0.5", lw=0.6)
    axes[0].set_xlabel("velocity from z = 0 line [km/s]", fontsize=12)
    axes[0].set_ylabel("mean residual", fontsize=12)
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set_xlabel("stack depth (null and observed, dashed)", fontsize=12)
    axes[1].legend(frameon=False, fontsize=9)
    fig.savefig(out / "z0_stack.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    say()

    say(f"## (b) Gaia DR3 within {GAIA_RADIUS:.0f} arcsec; fibre light from each star's PSF wings "
        f"(Moffat beta {MOFFAT_BETA}, assumed; FWHM {seeing:.2f} arcsec)")  # fmt: skip
    from astroquery.vizier import Vizier

    # Gaia DR3 from the Harvard VizieR mirror (I/355/gaiadr3); the ESA archive was down for DR4
    viz = Vizier(columns=["Source", "RA_ICRS", "DE_ICRS", "Gmag", "BP-RP", "Plx", "RPlx"],
                 row_limit=-1, vizier_server="vizier.cfa.harvard.edu")  # CDS gave 404  # fmt: skip
    pos = SkyCoord(ra, dec, unit="deg")
    res = viz.query_region(pos, radius=GAIA_RADIUS * u.arcsec, catalog="I/355/gaiadr3")
    t = res[0] if len(res) else None
    if t is None:
        say("no Gaia DR3 source within the radius")
    else:
        t["sep_arcsec"] = SkyCoord(t["RA_ICRS"], t["DE_ICRS"], unit="deg").separation(pos).arcsec
        t.sort("sep_arcsec")
        t.write(out / "gaia.csv", format="csv", overwrite=True)
    say(f"fibre g flux of the galaxy (FIBERFLUX_G): {fibg:.3f} nmgy")
    for row in [] if t is None else t:
        frac = moffat_fraction(float(row["sep_arcsec"]), seeing)
        g_nmgy = 10 ** (-0.4 * (float(row["Gmag"]) - NMGY_G0))
        say(f"Gaia DR3 {row['Source']}: sep {row['sep_arcsec']:5.1f} arcsec, G {row['Gmag']:5.2f}, "
            f"BP-RP {row['BP-RP']:5.2f}, parallax/err {row['RPlx']:6.1f}; fibre fraction {frac:.2e}, "
            f"so about {frac * g_nmgy:.4f} nmgy (Gaia G as a stand-in for g)")  # fmt: skip

    (out / "stars.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {out / 'stars.txt'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tid", type=int, required=True)
    ap.add_argument("--seeing", type=float, required=True, help="PSF FWHM in arcsec (GFA seeing)")
    a = ap.parse_args()
    main(a.tid, a.seeing)
