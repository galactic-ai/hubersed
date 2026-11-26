"""What do the Legacy Surveys DR9 photometry and images say about the fibre colour of a continuum case?

QUESTION: the DESI spectra of 086 (39627836721463943) and 256 (39633332836764152) are about 0.3 mag
bluer in g - r than the Tractor FIBERFLUX (analysis.py). Does the Tractor model match the images in
the fibre aperture, or does the image residual hold extra blue light there?
HYPOTHESIS: none registered. If the model misses blue light, apflux_resid in g is positive in the inner
apertures and the image g - r there is bluer than the model g - r.
INPUTS: FastSpecFit v4.0 SV3 bright METADATA (RA, Dec, LS_ID, PHOTSYS, fluxes); DR9 Tractor rows within
10 arcsec from the Legacy Surveys viewer (layer ls-dr9-north or ls-dr9-south, cat.fits); the SV3 DR1
spectrum synthetic g - r of analysis.py.
SEED: none.
COMMAND: ``uv run --no-sync python experiments/2026-11-25_case2_caveats/photometry.py --tid <TID>``.
RESULT: 2026-11-25. The Tractor models match the images: residual over image in the 0.75 arcsec aperture
is +5.5% (g) and +1.1% (r) for 086 and -0.2%, -0.8% for 256. Both are single-colour Sersic models (086
n = 6.00, the upper limit, r_e 1.07 arcsec; 256 n = 5.39, r_e 1.03), so FIBERFLUX has the total colour
by construction. 086's inner apertures are 0.05-0.07 mag bluer than its model (g PSF 1.78 arcsec), a
small blue core at most; the images hold nothing like the spectra's g excess. FastSpecFit FIBERFLUX is
Milky-Way corrected (Tractor 2.001 / 0.904 = 2.213 for 086) and FLUX_SYNTH is not, so d_gr carries
-E(g-r)_MW: 0.037 mag for 086, 0.007 for 256. WISE W1 - W2 is 0.16 and 0.15 (Vega). Imaging 2014-2017,
DESI 2021.
Assumptions: aperture colours mix the band PSFs (g and r PSFs differ by up to 0.4 arcsec); a blue core
absorbed into the high-n Sersic cusp would not show in the residual.
FIGURES: results/2026-11-25_case2_caveats/<TID>/ photometry.txt, tractor.fits.
"""

# %%
import argparse
import urllib.request

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-11-25_case2_caveats"
VAC = PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits"
VIEWER = "https://www.legacysurvey.org/viewer/{layer}/cat.fits?ralo={ralo}&rahi={rahi}&declo={declo}&dechi={dechi}"
AP_RADII = (0.5, 0.75, 1.0, 1.5, 2.0, 3.5, 5.0, 7.0)  # arcsec, DR9 apflux apertures
BOX = 10.0  # arcsec half-size of the catalogue box


def gr(fg, fr):
    """Return g - r in mag, or NaN if a flux is not positive."""
    return float(-2.5 * np.log10(fg / fr)) if fg > 0 and fr > 0 else float("nan")


def main(tid):
    """Fetch the Tractor rows near ``tid`` and write photometry.txt."""
    out = OUT / str(tid)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    with fits.open(VAC, memmap=True) as h:
        m = h["METADATA"].data
        i = int(np.flatnonzero(m["TARGETID"] == tid)[0])
        ra, dec = float(m["RA"][i]), float(m["DEC"][i])
        ls_id, photsys = int(m["LS_ID"][i]), str(m["PHOTSYS"][i]).strip()
    release, brickid, objid = ls_id >> 40, (ls_id >> 16) & 0xFFFFFF, ls_id & 0xFFFF
    layer = {"N": "ls-dr9-north", "S": "ls-dr9-south"}[photsys]
    path = out / "tractor.fits"
    if not path.exists():
        d_ra = BOX / 3600 / np.cos(np.radians(dec))
        url = VIEWER.format(layer=layer, ralo=ra - d_ra, rahi=ra + d_ra, declo=dec - BOX / 3600,
                            dechi=dec + BOX / 3600)  # fmt: skip
        with urllib.request.urlopen(url, timeout=60) as r:
            path.write_bytes(r.read())
    with fits.open(path) as h:
        t = h[1].data
    k = np.flatnonzero(
        (t["release"] == release) & (t["brickid"] == brickid) & (t["objid"] == objid)
    )
    assert len(k) == 1, f"target not found in {layer} rows ({len(t)} rows)"
    s = t[k[0]]
    say(
        f"# {tid}: LS_ID release {release}, brickid {brickid} ({s['brickname']}), objid {objid}; {layer}"
    )
    say("## Tractor model of the target")
    say(f"type {s['type']}, shape_r {s['shape_r']:.2f} arcsec, sersic {s['sersic']:.2f}, "
        f"maskbits {s['maskbits']}, fitbits {s['fitbits']}")  # fmt: skip
    for b in ("g", "r", "z"):
        say(f"{b}: nobs {s[f'nobs_{b}']}, psfsize {s[f'psfsize_{b}']:.2f} arcsec, rchisq "
            f"{s[f'rchisq_{b}']:.2f}, fracflux {s[f'fracflux_{b}']:.3f}, fracmasked "
            f"{s[f'fracmasked_{b}']:.3f}, fracin {s[f'fracin_{b}']:.3f}")  # fmt: skip
    say(f"flux g, r = {s['flux_g']:.3f}, {s['flux_r']:.3f}; fiberflux g, r = {s['fiberflux_g']:.3f}, "
        f"{s['fiberflux_r']:.3f}; model g - r {gr(s['flux_g'], s['flux_r']):.3f}")  # fmt: skip
    say()
    say(
        "## apertures on the co-added images (image), the residual (resid) and image - resid (model)"
    )
    say("radius  image g, r   model g, r   resid/image g, r   image g-r  model g-r")
    for j, rad in enumerate(AP_RADII[:6]):
        ig, ir = float(s["apflux_g"][j]), float(s["apflux_r"][j])
        rg, rr = float(s["apflux_resid_g"][j]), float(s["apflux_resid_r"][j])
        say(
            f'{rad:4.2f}"  {ig:6.3f} {ir:6.3f}   {ig - rg:6.3f} {ir - rr:6.3f}   '
            f"{rg / ig:+.3f} {rr / ir:+.3f}        {gr(ig, ir):.3f}      {gr(ig - rg, ir - rr):.3f}"
        )
    say()
    say(f"## other Tractor sources within {BOX:.0f} arcsec")
    pos = SkyCoord(ra, dec, unit="deg")
    sep = SkyCoord(t["ra"], t["dec"], unit="deg").separation(pos).arcsec
    for j in np.argsort(sep):
        if j == k[0]:
            continue
        say(f"{t['type'][j]:>4s} sep {sep[j]:5.1f} arcsec, flux g, r = {t['flux_g'][j]:7.3f}, "
            f"{t['flux_r'][j]:7.3f}, g - r {gr(t['flux_g'][j], t['flux_r'][j]):.2f}, shape_r "
            f"{t['shape_r'][j]:.2f}")  # fmt: skip
    (out / "photometry.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote {out / 'photometry.txt'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tid", type=int, required=True)
    main(ap.parse_args().tid)
