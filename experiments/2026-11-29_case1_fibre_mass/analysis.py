"""Flux scale, cosmology and IMF behind the case-1 spectrum mass against the catalogue total masses.

QUESTION: why is the surviving log M of 39627770174637084 from the DESI spectrum alone (8.50-8.58)
above the CIGALE v1.2 (8.34) and FastSpecFit v4.0 (8.48) masses, which are for the whole galaxy?
HYPOTHESIS: none registered. DESI calibrates spectra as point sources, so the spectrum holds more
light than the 1.5 arcsec fibre, but it should still hold less than the total.
INPUTS: SV3 DR1 coadd (load_spectrum) and recoadd npz, speclite g, r, z, zpix-sv3-bright (LS DR9 fluxes,
PSF_TO_FIBER_SPECFLUX), FastSpecFit v4.0 and v3.0, CIGALE v1.2, logmass_surv of paper steps 1, 3, 4, 5
(11-07 corner_summary.txt), the sample medians of 11-25 case2_caveats caveats.txt.
SEED: none.
COMMAND: ``uv run --no-sync python experiments/2026-11-29_case1_fibre_mass/analysis.py``.
RESULT: 2026-11-29. The spectrum holds 1.29 (r) to 1.37 (g) times the fibre light and 0.51 of the total,
so ours scales to a total of 8.81-8.89 (Planck18), 8.73-8.83 on WMAP7 and Chabrier, 0.39-0.49 dex
above CIGALE.
Assumptions: constant M/L; FastSpecFit v4.0 masses at h = 1 as its ABSMAG (8.82, else 8.48); IMF factors.
FIGURES: none. Tables in results/2026-11-29_case1_fibre_mass/fibre_mass.txt.
"""

# %%
import importlib.util
import re
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.cosmology import WMAP7, WMAP9, Planck18
from astropy.io import fits

from hubersed.io.desi import load_spectrum
from hubersed.paths import PATHS

TID = 39627770174637084
HERE = Path(__file__).resolve().parent
OUT = PATHS["RESULTS"] / HERE.name
DATA = PATHS["DATA"]
FSF4 = DATA / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits"
FSF3 = DATA / "fastspecfit_v3.0" / "fastspec-iron-sv3-bright.fits"
ZPIX = DATA / "desi_dr1" / "zpix-sv3-bright.fits"
CIGALE = DATA / "cigale_dr1" / "IronPhysProp_v1.2.fits"
RECOADD = (  # the recoadd of the 11-07 ladder fit.py (RECOADD_NPZ), used by paper step 5
    PATHS["RESULTS"]
    / "2026-10-09_nautilus_c3k_er_broadline"
    / str(TID)
    / "resolution_matrix_rows_ivar.npz"
)
LADDER = PATHS["RESULTS"] / "2026-11-07_emline_ladder_39627770174637084" / "corner_summary.txt"
SAMPLE = PATHS["RESULTS"] / "2026-11-25_case2_caveats" / "39633332836764152" / "caveats.txt"
Z_BAND = {"N": "MzLS-z", "S": "decam2014-z"}
COVER = 0.99  # least fraction of a band's photon weight the spectrum must cover
BANDS = ("G", "R", "Z")

# DESI pipeline paper, arXiv:2209.14482, fluxcalibration.tex (TeX source line numbers)
DESI_QUOTES = (
    ("fluxcalibration.tex:4", "The default calibration that is applied to all spectra provides an "
     "estimate of the total flux for point sources. It is however only a lower limit on the total "
     "flux for extended sources."),
    ("fluxcalibration.tex:32", "The latter is not applied to the spectral fluxes but saved in the "
     "FIBERMAP table in the column PSF_TO_FIBER_SPECFLUX"),
)  # fmt: skip
# Kroupa to Chabrier mass factors as the papers state them (TeX source line numbers)
IMF_QUOTES = (
    ("arXiv:1005.0006 fmr4.tex:279-281", 1.06, "a correction factor of 1.06 to scale the masses "
     "down from a Kroupa01 to a Chabrier03 initial mass function"),
    ("arXiv:1610.00712 gswlc_v3.11.tex:747-748", 10**0.025, "adjusted from Kroupa to Chabrier IMF "
     "by applying -0.025 dex offset"),
    ("arXiv:2409.19066 VACPaperI.tex:784", 1.1, "M_Kroupa = 1.1 M_Chabrier"),
)  # fmt: skip
CIGALE_COSMO = ("arXiv:2409.19066 VACPaperI.tex:289", "we assume WMAP7 cosmology, with "
                "Omega_m = 0.272 and H_0 = 70.4")  # fmt: skip


def load(name, path):
    """Load the file at ``path`` as module ``name``."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dex(x):
    """Return log10 of a ratio."""
    return float(np.log10(x))


def coverage(wave, ivar, name, case2):
    """Return the fraction of a band's photon weight (R / lambda) inside the good-pixel range."""
    bw, br = case2.band(name)
    good = wave[ivar > 0]
    inside = (bw >= good.min()) & (bw <= good.max())
    return float(np.trapezoid(br / bw * inside, bw) / np.trapezoid(br / bw, bw))


lines = []


def say(s=""):
    """Print a line and keep it for the output file."""
    print(s)
    lines.append(s)


case2 = load("case2_caveats_1125", HERE.parent / "2026-11-25_case2_caveats" / "analysis.py")

# %% 1. Legacy Surveys DR9 photometry, observed frame (zpix carries the targeting values)
with fits.open(ZPIX, memmap=True) as h:
    zc, ef = h["ZCATALOG"].data, h["EXP_FIBERMAP"].data
    (i,) = np.flatnonzero(zc["TARGETID"] == TID)
    zp = {k: zc[k][i] for k in zc.columns.names}
    k_exp = np.flatnonzero(ef["TARGETID"] == TID)
    exp_psf = [(int(ef["EXPID"][k]), float(ef["PSF_TO_FIBER_SPECFLUX"][k])) for k in k_exp]
photsys = str(zp["PHOTSYS"]).strip()
phot = {
    f"{p}_{b}": float(zp[f"{p}_{b}"]) for p in ("FIBERFLUX", "FIBERTOTFLUX", "FLUX") for b in BANDS
}
v4 = case2.vac_rows(["TARGETID"], [])["TARGETID"].astype(np.int64)
(j4,) = np.flatnonzero(v4 == TID)
cols = list(phot) + [f"MW_TRANSMISSION_{b}" for b in BANDS] + ["Z", "EBV"]
spec_cols = [f"FLUX_SYNTH_{b}" for b in BANDS] + ["LOGMSTAR", "ABSMAG01_SDSS_R"]
f4 = {k: float(x[0]) for k, x in case2.vac_rows(cols, spec_cols, rows=[j4]).items()}
with fits.open(FSF4, memmap=True) as h:
    fs = h["FASTSPEC"].data
    apercorr = {k: float(fs[k][j4]) for k in ("APERCORR", "APERCORR_G", "APERCORR_R", "APERCORR_Z")}
with fits.open(FSF3, memmap=True) as h:
    m3, s3 = h["METADATA"].data, h["SPECPHOT"].data
    (j3,) = np.flatnonzero(m3["TARGETID"] == TID)
    raw3 = {k: float(m3[k][j3]) for k in ("FIBERFLUX_R", "FIBERTOTFLUX_R", "FLUX_R")}
z = f4["Z"]
say(f"# {TID}, z = {z:.5f}, PHOTSYS {photsys}, MORPHTYPE {str(zp['MORPHTYPE']).strip()}, "
    f"SHAPE_R {float(zp['SHAPE_R']):.2f} arcsec, SERSIC {float(zp['SERSIC']):.2f}, "
    f"EBV {float(zp['EBV']):.4f}")  # fmt: skip
say("## 1. flux scale of the spectrum against the LS DR9 photometry (nanomaggies, observed frame)")
say("LS DR9 (zpix-sv3-bright): " + "; ".join(
    f"{b} fibre {phot['FIBERFLUX_' + b]:.3f}, fibretot {phot['FIBERTOTFLUX_' + b]:.3f}, total "
    f"{phot['FLUX_' + b]:.3f}" for b in BANDS))  # fmt: skip
worst = max(abs(f4[k] / phot[k] - 1) for k in phot)
say(f"FastSpecFit v4.0 METADATA x MW_TRANSMISSION matches zpix to {worst:.1e} (largest relative "
    "difference), so v4.0 stores these fluxes corrected for Milky Way extinction")  # fmt: skip
say(f"FastSpecFit v3.0 METADATA as stored: FIBERFLUX_R {raw3['FIBERFLUX_R']:.3f}, FIBERTOTFLUX_R "
    f"{raw3['FIBERTOTFLUX_R']:.3f}, FLUX_R {raw3['FLUX_R']:.3f} (MW_TRANSMISSION_R "
    f"{f4['MW_TRANSMISSION_R']:.4f})")  # fmt: skip
say("total / fibre light: " + ", ".join(
    f"{b} {phot['FLUX_' + b] / phot['FIBERFLUX_' + b]:.3f}" for b in BANDS)
    + f"; fibretot / fibre r {phot['FIBERTOTFLUX_R'] / phot['FIBERFLUX_R']:.4f}")  # fmt: skip

s = load_spectrum(TID)
spectra = {"SV3 DR1 coadd": dict(wave=np.asarray(s.spectral_axis.value, float),
                                 flux=np.asarray(s.flux.value, float),
                                 ivar=np.asarray(s.uncertainty.array, float))}  # fmt: skip
with np.load(RECOADD) as d:
    spectra["SV3 recoadd"] = {k: np.asarray(d[k], float) for k in ("wave", "flux", "ivar")}
names = dict(zip(("G", "R"), case2.BANDS[photsys], strict=True))
synth = {}
for label, d in spectra.items():
    synth[label] = {
        b: case2.synth_nmgy(d["wave"], d["flux"], d["ivar"], n) for b, n in names.items()
    }
    cov = coverage(d["wave"], d["ivar"], Z_BAND[photsys], case2)
    say(f"{label} synthetic ({names['G']}, {names['R']}): "
        + "; ".join(f"{b} {synth[label][b]:.3f} (/fibre {synth[label][b] / phot['FIBERFLUX_' + b]:.3f}, "
                    f"/fibretot {synth[label][b] / phot['FIBERTOTFLUX_' + b]:.3f}, /total "
                    f"{synth[label][b] / phot['FLUX_' + b]:.3f})" for b in names)
        + f"; {Z_BAND[photsys]} not synthesised, the spectrum covers {cov:.3f} of its weight"
        + (" (below the 0.99 cut)" if cov < COVER else ""))  # fmt: skip
say("FastSpecFit v4.0 FLUX_SYNTH (from the spectrum, not MW corrected): " + "; ".join(
    f"{b} {f4['FLUX_SYNTH_' + b]:.3f} (/fibre {f4['FLUX_SYNTH_' + b] / phot['FIBERFLUX_' + b]:.3f}, "
    f"/total {f4['FLUX_SYNTH_' + b] / phot['FLUX_' + b]:.3f})" for b in BANDS))  # fmt: skip
say("FastSpecFit v4.0 FASTSPEC " + ", ".join(f"{k} {v:.3f}" for k, v in apercorr.items())
    + "; total / FLUX_SYNTH for comparison: " + ", ".join(
    f"{b} {phot['FLUX_' + b] / f4['FLUX_SYNTH_' + b]:.3f}" for b in BANDS))  # fmt: skip
text = SAMPLE.read_text()
n_gal = re.search(r"^(\d+) galaxies; d_gr median", text, re.M).group(1)
med = {b: float(re.search(rf"FLUX_SYNTH_{b} / FIBERFLUX_{b}: median ([\d.]+)", text).group(1))
       for b in ("G", "R")}  # fmt: skip
say(f"sample (11-25 case2_caveats, {n_gal} SV3 bright galaxies, FastSpecFit FLUX_SYNTH over "
    f"observed FIBERFLUX): median g {med['G']:.2f}, r {med['R']:.2f}; this target g "
    f"{f4['FLUX_SYNTH_G'] / phot['FIBERFLUX_G']:.2f}, r "
    f"{f4['FLUX_SYNTH_R'] / phot['FIBERFLUX_R']:.2f}")  # fmt: skip
say()

# %% 2. DESI flux calibration: point-source spectra, and the pipeline's fibre-flux factor
say("## 2. DESI flux calibration (arXiv:2209.14482)")
for ref, q in DESI_QUOTES:
    say(f'{ref}: "{q}"')
psf = float(zp["MEAN_PSF_TO_FIBER_SPECFLUX"])
say(
    "PSF_TO_FIBER_SPECFLUX per exposure: "
    + ", ".join(f"EXPID {e} {p:.4f}" for e, p in exp_psf)
    + f"; coadd MEAN_PSF_TO_FIBER_SPECFLUX {psf:.4f} (COADD_NUMEXP {int(zp['COADD_NUMEXP'])})"
)
say(f"so the pipeline expects spectrum / fibre = 1 / {psf:.4f} = {1 / psf:.3f} ({-dex(psf):+.3f} "
    "dex), against the measured ratios of section 1")  # fmt: skip
say()

# %% 3. mass offsets for a constant M/L, our ladder masses scaled to the fibre and to the total
say("## 3. mass offsets, constant M/L (r band; g band in brackets)")
head, *rows = LADDER.read_text().splitlines()
labels = [c.strip() for c in head.split("|")[1:]]
labels[-1] = labels[-1].split("(")[0].strip()
(row,) = [r for r in rows if r.startswith("logmass_surv")]
m_surv = [float(c.split()[0]) for c in row.split("|")[1:]]
off = {}
for label, sy in synth.items():
    off[label] = {b: (dex(sy[b] / phot["FIBERFLUX_" + b]), dex(phot["FLUX_" + b] / sy[b]))
                  for b in names}  # fmt: skip
    say(f"{label}: log(spectrum / fibre) {off[label]['R'][0]:+.3f} [{off[label]['G'][0]:+.3f}], "
        f"log(total / spectrum) {off[label]['R'][1]:+.3f} [{off[label]['G'][1]:+.3f}]")  # fmt: skip
tot_fib = {b: dex(phot["FLUX_" + b] / phot["FIBERFLUX_" + b]) for b in names}
say(f"log(total / fibre) {tot_fib['R']:+.3f} [{tot_fib['G']:+.3f}]; pipeline log(spectrum / fibre) "
    f"{-dex(psf):+.3f}")  # fmt: skip
say(
    "step (input)                                  log M spectrum  log M fibre  log M total (r [g])"
)
m_tot = {}
for lab, m in zip(labels, m_surv, strict=True):
    key = "SV3 recoadd" if "recoadd" in lab else "SV3 DR1 coadd"
    o = off[key]
    m_tot[lab] = m + o["R"][1]
    say(
        f"{lab[:44]:44s}  {m:14.3f}  {m - o['R'][0]:11.3f}  {m + o['R'][1]:.3f} [{m + o['G'][1]:.3f}]"
    )
say()

# %% 4. cosmology and IMF at the target redshift
say(f"## 4. cosmology and IMF at z = {z:.5f} (mass scales as D_L^2 at fixed flux)")
dl = {c.name: c.luminosity_distance(z).to_value(u.Mpc) for c in (WMAP9, WMAP7, Planck18)}
say("D_L [Mpc]: " + ", ".join(f"{k} {v:.2f}" for k, v in dl.items()))
# corner_summary.txt carries Planck18 masses (planck18_mass_shift in the 11-07 analysis.py)
d_w7, d_p18 = 2 * dex(dl["WMAP7"] / dl["Planck18"]), 0.0
d_h = -2 * dex(Planck18.h)
say(f"ours (Planck18) on WMAP7: {d_w7:+.4f} dex; on Planck18: {d_p18:+.4f} dex; a mass at h = 1 "
    f"to physical with Planck18 h = {Planck18.h:.4f}: {d_h:+.4f} dex")  # fmt: skip
say(f'CIGALE cosmology, {CIGALE_COSMO[0]}: "{CIGALE_COSMO[1]}"')
with fits.open(FSF4, memmap=True) as h:
    t4, l4, a4 = (
        np.asarray(h["SPECPHOT"].data[k]) for k in ("TARGETID", "LOGMSTAR", "ABSMAG01_SDSS_R")
    )
with fits.open(FSF3, memmap=True) as h:
    t3, l3, a3 = (
        np.asarray(h["SPECPHOT"].data[k]) for k in ("TARGETID", "LOGMSTAR", "ABSMAG01_SDSS_R")
    )
_, i4, i3 = np.intersect1d(t4, t3, return_indices=True)
okm = np.isfinite(l4[i4]) & np.isfinite(l3[i3]) & (l4[i4] > 0) & (l3[i3] > 0)
oka = np.isfinite(a4[i4]) & np.isfinite(a3[i3]) & (a4[i4] != 0) & (a3[i3] != 0)
dm, da = (l4[i4] - l3[i3])[okm], (a4[i4] - a3[i3])[oka]
say(f"FastSpecFit v4.0 - v3.0, {i4.size} shared targets: LOGMSTAR median {np.median(dm):+.3f} "
    f"({okm.sum()}), ABSMAG01_SDSS_R median {np.median(da):+.3f} mag ({oka.sum()}); this target "
    f"{f4['LOGMSTAR'] - float(s3['LOGMSTAR'][j3]):+.3f} dex, "
    f"{f4['ABSMAG01_SDSS_R'] - float(s3['ABSMAG01_SDSS_R'][j3]):+.3f} mag. A change from h = 1 to "
    f"physical distances would give {d_h:+.3f} dex and {-2.5 * d_h:+.3f} mag")  # fmt: skip
with fits.open(CIGALE, memmap=True) as h:
    c = h[1].data
    k = np.flatnonzero(c["TARGETID"] == TID)
    (k,) = [r for r in k if (c["SURVEY"][r].strip(), c["PROGRAM"][r].strip()) == ("sv3", "bright")]
    m_cig, e_cig, cig_r = float(c["LOGM"][k]), float(c["LOGM_ERR"][k]), float(c["FLUX_R"][k])
m_fsf = f4["LOGMSTAR"]
say(f"CIGALE v1.2 sv3 bright LOGM {m_cig:.3f} +- {e_cig:.3f} (its FLUX_R {cig_r:.3f}); FastSpecFit "
    f"v4.0 LOGMSTAR {m_fsf:.3f}, or {m_fsf + d_h:.3f} if it is at h = 1")  # fmt: skip
for ref, fac, q in IMF_QUOTES:
    say(f'IMF, {ref}: "{q}" -> Kroupa to Chabrier {-dex(fac):+.3f} dex')
imf = [-dex(f) for _, f, _ in IMF_QUOTES]
lo, hi = min(imf), max(imf)
say()

# %% summary: our total-scaled masses on each catalogue's cosmology and IMF
say("## summary: ours scaled to the total r light, on each catalogue's cosmology and Chabrier")
for lab, m in m_tot.items():
    cg = (m + d_w7 + lo, m + d_w7 + hi)
    fp = (m + d_p18 + lo, m + d_p18 + hi)
    say(f"{lab[:44]:44s} total {m:.3f}; CIGALE frame {cg[0]:.3f} to {cg[1]:.3f} (CIGALE "
        f"{m_cig:.3f}); FastSpecFit frame {fp[0]:.3f} to {fp[1]:.3f} (FastSpecFit {m_fsf:.3f} "
        f"or {m_fsf + d_h:.3f})")  # fmt: skip
say()
say("Assumptions: M/L the same inside and outside the fibre (Tractor gives one colour per source, so the "
    "fibre and total colours agree by construction); paper steps 1, 3 and 4 fit the DR1 coadd and step 5 "
    "the recoadd; FastSpecFit's h convention for v3.0 is that of its ABSMAG (2026-11-01 fsf_h_check), "
    "and the mass uses the same distance; Planck18 stands in for FastSpecFit's cosmology; the IMF "
    "factors are empirical conversions for other population models, not FSPS; CIGALE v1.2 keeps the "
    "cosmology of its EDR paper; surviving or formed CIGALE mass is not stated; our fits do not "
    "correct for Milky Way extinction.")  # fmt: skip
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "fibre_mass.txt").write_text("\n".join(lines) + "\n")
print(f"wrote {OUT / 'fibre_mass.txt'}")
