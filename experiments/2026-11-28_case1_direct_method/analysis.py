"""Direct-method gas-phase O/H of the emission-line case study, compared with the Cue fits.

QUESTION: Does a T_e-based 12+log(O/H) for TARGETID 39627770174637084 agree with Cue's gas_logz of
    step 5 (+0.02) or of steps 1-4 (-0.75)?
HYPOTHESIS: The direct value lies within 0.2 dex of step 5 (8.73 on Cue's gas-phase scale) and more
    than 0.5 dex above steps 1-4 (7.96).
INPUTS: FastSpecFit Iron VAC v4.0 fastspec-iron-sv3-bright.fits, FASTSPEC row of the target, and
    PyNeb's default atomic data at the version in uv.lock.
SEED: 20261128, for 1000 Monte Carlo draws of the line fluxes.
COMMAND: uv run --no-sync python experiments/2026-11-28_case1_direct_method/analysis.py
RESULT: Hypothesis fails. Five T(O++) routes and two dust curves give 12+log(O/H) = 8.28 to 8.46,
    0.27 to 0.45 dex below step 5 (8.73) and 0.32 to 0.50 dex above steps 1-4 (7.96). T(S++) is
    8470 K, T(O+) 9520 K, n_e 270 cm-3, E(B-V) 0.09 (CCM89). Step 5 needs T(O++) of 6720 K, which
    [OIII] 4363 allows (1.3 sigma) but which lies outside the 16-84% range of every route.
    Assumptions: one-zone fibre spectrum without DIG or t^2, T-T relations from H II regions, PyNeb
    default atomic data, and Cue's gas-phase zero point 8.71 taken from its paper.
FIGURES: none. Table direct_method.txt in results/2026-11-28_case1_direct_method/.
"""

# %%
import numpy as np
import pyneb as pn
from astropy.io import fits

from hubersed.paths import PATHS

TARGETID = 39627770174637084
VAC = PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits"
OUT = PATHS["RESULTS"] / "2026-11-28_case1_direct_method"
SEED = 20261128
NDRAW = 1000
N_ITER = 4

# Rest air wavelengths in Angstrom. They are used only for the dust correction.
WAVE = {
    "HALPHA": 6562.8,
    "HBETA": 4861.3,
    "HGAMMA": 4340.5,
    "OII_3726": 3726.0,
    "OII_3729": 3728.8,
    "OII_7320": 7320.0,
    "OII_7330": 7330.2,
    "OIII_4363": 4363.2,
    "OIII_4959": 4958.9,
    "OIII_5007": 5006.8,
    "SIII_6312": 6312.1,
    "SIII_9069": 9068.6,
    "SIII_9532": 9530.6,
    "SII_6716": 6716.4,
    "SII_6731": 6730.8,
}
# FastSpecFit fixes the amplitude ratio inside these pairs, so each pair gets one error draw.
TIED = [("OIII_4959", "OIII_5007"), ("OII_7320", "OII_7330")]
# PyNeb law name and R_V. Calzetti et al. (2000, astro-ph/9911459) eq. 5 gives R'_V = 4.05.
CURVES = {"CCM89 R_V=3.1": ("CCM89", 3.1), "Calzetti00 R'_V=4.05": ("Cal00", 4.05)}

# T(O++) in 1e4 K from the measured temperature in 1e4 K. G92 is Garnett (1992AJ....103.1330G)
# eqs. 2 and 3, inverted. C16 is Croxall et al. (arXiv:1605.01612) eq. 5, inverted, with
# T(O+) taken as T(N+). R21 is Rogers et al. (arXiv:2105.03437) eq. 5, and for O+ their
# T[NII]-T[OII] fit in Sec. 3.2.4 followed by their eq. 7.
ROUTES = {
    "S++ G92": ("t_s3", lambda t: (t - 0.17) / 0.83),
    "S++ R21": ("t_s3", lambda t: 0.63 * t + 0.36),
    "O+ G92": ("t_o2", lambda t: (t - 0.3) / 0.7),
    "O+ C16": ("t_o2", lambda t: (t - 0.257) / 0.714),
    "O+ R21": ("t_o2", lambda t: 1.3 * (0.45 * t + 0.36) - 0.2),
}
# Intrinsic scatter of T[OIII] about Rogers et al. eq. 5, in K.
SIGMA_INT_R21 = 800.0

# Cue scales elements with log(O/H)_sun = -3.07 and depletes O by log D_O = -0.22
# (arXiv:2405.04598, Sec. 2), so the gas-phase 12+log(O/H) is 8.71 + gas_logz.
CUE_ZERO = 12.0 - 3.07 - 0.22
CUE = {"step 5": (0.02, 0.004, 0.040), "steps 1-4": (-0.75, np.nan, np.nan)}

pn.log_.level = 1
DIAGS = pn.Diagnostics()
H1 = pn.RecAtom("H", 1)
O2 = pn.Atom("O", 2)
O3 = pn.Atom("O", 3)
S3 = pn.Atom("S", 3)
S3_RATIO = float(S3.getEmissivity(1e4, 100.0, wave=9531) / S3.getEmissivity(1e4, 100.0, wave=9069))


# %%
def read_row():
    """Return the fluxes and their 1 sigma errors for the target, in 1e-17 erg/s/cm2.

    Returns
    -------
    flux, err : dict of str to float
        Gaussian-integrated flux and error of each line in ``WAVE``.
    z : float
        Redshift from the METADATA table.
    """
    with fits.open(VAC, memmap=True) as h:
        d, md = h["FASTSPEC"].data, h["METADATA"].data
        (i,) = np.flatnonzero(np.asarray(d["TARGETID"]) == TARGETID)
        assert md["TARGETID"][i] == TARGETID
        flux = {k: float(d[f"{k}_FLUX"][i]) for k in WAVE}
        err = {k: float(1.0 / np.sqrt(d[f"{k}_FLUX_IVAR"][i])) for k in WAVE}
        return flux, err, float(md["Z"][i])


def draw(flux, err, rng, n):
    """Draw ``n`` flux sets with Gaussian errors, one shared draw per tied pair."""
    eps = {k: rng.standard_normal(n) for k in WAVE}
    for a, b in TIED:
        eps[b] = eps[a]
    return {k: flux[k] + err[k] * eps[k] for k in WAVE}


def summary(x):
    """Return the median and the 16th and 84th percentiles of ``x`` as a string."""
    p16, p50, p84 = np.nanpercentile(x, [16, 50, 84])
    return f"{p50:.3f} [{p16:.3f}, {p84:.3f}]"


def summary_k(x):
    """Return the median and the 16th and 84th percentiles of a temperature or density."""
    p16, p50, p84 = np.nanpercentile(x, [16, 50, 84])
    return f"{p50:.0f} [{p16:.0f}, {p84:.0f}]"


def deredden(f, ebv, xl):
    """Return the fluxes ``f`` corrected with E(B-V) ``ebv`` and curve ``xl``."""
    return {k: v * 10 ** (0.4 * ebv * xl(WAVE[k])) for k, v in f.items()}


def case_b(tem, den, wave):
    """Return the Case B ratio of the H I line at ``wave`` to Hbeta from PyNeb."""
    num = H1.getEmissivity(tem, den, wave=wave, product=False)
    return num / H1.getEmissivity(tem, den, wave=4861, product=False)


def ebv_from(ratio, intrinsic, w1, xl):
    """Return E(B-V) from an observed and an intrinsic ratio of line ``w1`` to Hbeta."""
    return 2.5 * np.log10(ratio / intrinsic) / (xl(WAVE["HBETA"]) - xl(w1))


def s3_value(i, mode):
    """Return [SIII] 6312 over the 9069 flux, with 9069 rebuilt from 9532 if asked."""
    if mode == "9069":
        return i["SIII_6312"] / i["SIII_9069"]
    if mode == "9532":
        return i["SIII_6312"] * S3_RATIO / i["SIII_9532"]
    return i["SIII_6312"] * (1.0 + S3_RATIO) / (i["SIII_9069"] + i["SIII_9532"])


def cross(diag_tem, value_tem, value_den, diag_den="[SII] 6731/6716"):
    """Return T and n_e from PyNeb's getCrossTemDen."""
    return DIAGS.getCrossTemDen(diag_tem, diag_den, value_tem, value_den)


def o2_ratio(i, rec=0.0):
    """Return [OII] (3726+3729)/(7320+7330), with ``rec`` removed from the auroral pair."""
    return (i["OII_3726"] + i["OII_3729"]) / (i["OII_7320"] + i["OII_7330"] - rec)


def conditions(f, xl, s3_mode):
    """Iterate E(B-V) with T(S++) and n_e, then get T(O+).

    Parameters
    ----------
    f : dict of str to np.ndarray
        Observed flux draws.
    xl : callable
        A_lambda / E(B-V) of the dust curve.
    s3_mode : str
        Which [SIII] nebular line sets T(S++).

    Returns
    -------
    dict
        E(B-V), dereddened fluxes, T and n_e from both crosses, and the Case B ratio used.
    """
    ebv = np.zeros_like(f["HBETA"])
    for _ in range(N_ITER):
        i = deredden(f, ebv, xl)
        sii = i["SII_6731"] / i["SII_6716"]
        t_s3, ne_s3 = cross("[SIII] 6312/9069", s3_value(i, s3_mode), sii)
        ha_hb = case_b(t_s3, ne_s3, 6563)
        ebv_new = ebv_from(f["HALPHA"] / f["HBETA"], ha_hb, WAVE["HALPHA"], xl)
        step = np.nanmax(np.abs(ebv_new - ebv))
        ebv = ebv_new
    i = deredden(f, ebv, xl)
    sii = i["SII_6731"] / i["SII_6716"]
    t_s3, ne_s3 = cross("[SIII] 6312/9069", s3_value(i, s3_mode), sii)
    t_o2, ne_o2 = cross("[OII] 3727+/7325+b", o2_ratio(i), sii)
    return dict(
        ebv=ebv, i=i, sii=sii, t_s3=t_s3, ne_s3=ne_s3, t_o2=t_o2, ne=ne_o2, ha_hb=ha_hb, step=step
    )


def ionic(i, t_o2, t_o3, ne):
    """Return O+/H+ and O++/H+ from the dereddened fluxes ``i``."""
    hb = i["HBETA"]
    op = O2.getIonAbundance(
        100 * (i["OII_3726"] + i["OII_3729"]) / hb, t_o2, ne, to_eval="L(3726)+L(3729)"
    )
    opp = O3.getIonAbundance(
        100 * (i["OIII_4959"] + i["OIII_5007"]) / hb, t_o3, ne, to_eval="L(4959)+L(5007)"
    )
    return op, opp


def t_o3_route(c, route, t_o2=None):
    """Return T(O++) in K for ``route``, using ``t_o2`` in K if given."""
    key, rel = ROUTES[route]
    t = c[key] if (key == "t_s3" or t_o2 is None) else t_o2
    return 1e4 * rel(t / 1e4)


def recombination(c, route, n_iter=3):
    """Return 12+log(O/H) after removing the O++ recombination part of [OII] 7320+7330.

    The part is 9.36 t^0.44 (O++/H+) I(Hbeta), from Liu et al. (2000MNRAS.312..585L) eq. 2.
    """
    i, rec = c["i"], 0.0
    for _ in range(n_iter):
        t_o2, ne = cross("[OII] 3727+/7325+b", o2_ratio(i, rec), c["sii"])
        t_o3 = t_o3_route(c, route, t_o2)
        op, opp = ionic(i, t_o2, t_o3, ne)
        rec = 9.36 * (t_o3 / 1e4) ** 0.44 * opp * i["HBETA"]
    frac = rec / (i["OII_7320"] + i["OII_7330"])
    return 12 + np.log10(op + opp), frac


def t_4363(i, f4363, ne):
    """Return T(O++) from a dereddened [OIII] 4363 flux over 4959+5007."""
    r = f4363 / (i["OIII_4959"] + i["OIII_5007"])
    return O3.getTemDen(r, den=ne, to_eval="L(4363)/(L(4959)+L(5007))")


# %%
OUT.mkdir(parents=True, exist_ok=True)
flux, err, z = read_row()
rng = np.random.default_rng(SEED)
f = draw(flux, err, rng, NDRAW)
eps_int = rng.standard_normal(NDRAW)
lines = [
    f"TARGETID {TARGETID}, z = {z:.5f}, {NDRAW} draws, seed {SEED}",
    f"PyNeb {pn.__version__}, atomic data set {pn.atomicData.defaultDict}",
]
for ion in ("H1", "O2", "O3", "S2", "S3"):
    lines.append(f"  {ion}: {[s for s in pn.atomicData.getDataFile(ion) if s]}")
lines.append("Fluxes in 1e-17 erg/s/cm2 (FastSpecFit Gaussian fluxes, S/N)")
for k in WAVE:
    lines.append(f"  {k:10s} {flux[k]:9.2f} +- {err[k]:6.2f}  S/N {flux[k] / err[k]:6.1f}")

# Rogers et al. (2021) Sec. 3 use 9069 alone when 9532/9069 is below the theoretical value.
r_obs = flux["SIII_9532"] / flux["SIII_9069"]
r_err = r_obs * np.hypot(err["SIII_9532"] / flux["SIII_9532"], err["SIII_9069"] / flux["SIII_9069"])
s3_mode = (
    "9069" if r_obs + 2 * r_err < S3_RATIO else ("9532" if r_obs - 2 * r_err > S3_RATIO else "sum")
)
lines += [
    f"[SIII] 9532/9069 observed {r_obs:.3f} +- {r_err:.3f}, PyNeb {S3_RATIO:.3f} at 1e4 K, 100 cm-3."
    f" T(S++) uses {s3_mode}.",
    "",
]

# %%
res = {}
for name, (law, r_v) in CURVES.items():
    rc = pn.RedCorr(law=law, R_V=r_v)
    xl = lambda w, rc=rc: float(rc.X(w))  # noqa: E731
    c = conditions(f, xl, s3_mode)
    i = c["i"]
    hg_hb = case_b(c["t_s3"], c["ne_s3"], 4340)
    ebv_hg = ebv_from(f["HGAMMA"] / f["HBETA"], hg_hb, WAVE["HGAMMA"], xl)
    corr_4363 = 10 ** (0.4 * c["ebv"] * xl(WAVE["OIII_4363"]))
    t_up = {
        "measured flux": t_4363(i, flux["OIII_4363"] * corr_4363, c["ne"]),
        "3 sigma": t_4363(i, 3 * err["OIII_4363"] * corr_4363, c["ne"]),
        "flux + 3 sigma": t_4363(
            i, (flux["OIII_4363"] + 3 * err["OIII_4363"]) * corr_4363, c["ne"]
        ),
    }
    lines += [
        f"== {name}",
        f"E(B-V) from Halpha/Hbeta   {summary(c['ebv'])}  (last iteration step {c['step']:.1e})",
        f"Case B Halpha/Hbeta used   {summary(c['ha_hb'])}",
        f"E(B-V) from Hgamma/Hbeta   {summary(ebv_hg)}",
        f"n_e [SII] with T(O+)       {summary_k(c['ne'])} cm-3",
        f"n_e [SII] with T(S++)      {summary_k(c['ne_s3'])} cm-3",
        f"T(O+)  [OII] 3727/7325     {summary_k(c['t_o2'])} K",
        f"T(S++) [SIII] 6312/{s3_mode}    {summary_k(c['t_s3'])} K",
    ]
    for k, v in t_up.items():
        lines.append(f"T(O++) from 4363, {k:24s} {summary_k(v)} K")
    res[name] = {}
    for route in ROUTES:
        t_o3 = t_o3_route(c, route)
        op, opp = ionic(i, c["t_o2"], t_o3, c["ne"])
        oh = 12 + np.log10(op + opp)
        res[name][route] = oh
        lines.append(
            f"{route:8s} T(O++) {summary_k(t_o3)} K  12+log(O+/H+) {summary(12 + np.log10(op))}"
            f"  12+log(O++/H+) {summary(12 + np.log10(opp))}  12+log(O/H) {summary(oh)}"
            f"  minus Cue step 5 {summary(oh - CUE_ZERO - CUE['step 5'][0])}  failed {np.isnan(oh).sum()}"
        )
    if law != "CCM89":
        lines.append("")
        continue

    # Checks on the baseline curve only.
    lines.append("Checks with CCM89")
    t_o3 = t_o3_route(c, "S++ R21") + SIGMA_INT_R21 * eps_int
    op, opp = ionic(i, c["t_o2"], t_o3, c["ne"])
    lines.append(
        f"S++ R21 with 800 K intrinsic scatter       12+log(O/H) {summary(12 + np.log10(op + opp))}"
    )
    t_low = 1e4 * (0.68 * c["t_s3"] / 1e4 + 0.28)
    op, opp = ionic(i, t_low, t_o3_route(c, "S++ R21"), c["ne"])
    lines.append(
        f"S++ R21 with O+ at T(N+) from R21 eq. 3    T(O+) {summary_k(t_low)} K  12+log(O+/H+) "
        f"{summary(12 + np.log10(op))}  12+log(O/H) {summary(12 + np.log10(op + opp))}"
    )
    for route in ROUTES:
        oh, frac = recombination(c, route)
        lines.append(
            f"{route:8s} with Liu+00 recombination in 7320+7330  part {summary(frac)}  12+log(O/H) {summary(oh)}"
        )
    _, ne_o2 = cross(
        "[OII] 3727+/7325+b", o2_ratio(i), i["OII_3726"] / i["OII_3729"], "[OII] 3726/3729"
    )
    lines.append(f"n_e [OII] 3726/3729 with T(O+)             {summary_k(ne_o2)} cm-3")
    for mode in ("9532", "sum"):
        t, _ = cross("[SIII] 6312/9069", s3_value(i, mode), c["sii"])
        lines.append(f"T(S++) with {mode:4s}                           {summary_k(t)} K")

    # T(O++) that gives Cue step 5 at the median O+/H+, and the 4363 flux it implies.
    op_med = np.nanmedian(ionic(i, c["t_o2"], c["t_s3"], c["ne"])[0])
    ne_med = np.nanmedian(c["ne"])
    o3_sum = np.nanmedian(i["OIII_4959"] + i["OIII_5007"])
    grid = np.arange(5000.0, 12001.0, 10.0)
    opp_grid = O3.getIonAbundance(
        np.full(grid.size, 100 * o3_sum / np.nanmedian(i["HBETA"])),
        grid,
        np.full(grid.size, ne_med),
        to_eval="L(4959)+L(5007)",
    )
    need = 10 ** (CUE_ZERO + CUE["step 5"][0] - 12) - op_med
    t_need = np.interp(np.log10(need), np.log10(opp_grid)[::-1], grid[::-1])
    e4363, e4959, e5007 = (O3.getEmissivity(t_need, ne_med, wave=w) for w in (4363, 4959, 5007))
    f_pred = e4363 / (e4959 + e5007) * o3_sum / np.nanmedian(corr_4363)
    lines += [
        f"T(O++) giving Cue step 5 at median 12+log(O+/H+) {12 + np.log10(op_med):.3f}: {t_need:.0f} K."
        f" Its 4363 flux {f_pred:.2f} is {(flux['OIII_4363'] - f_pred) / err['OIII_4363']:.1f} sigma"
        f" below the measured {flux['OIII_4363']:.2f}.",
        "",
    ]

# %%
lines.append(
    "Cue gas_logz on the gas-phase scale 12+log(O/H) = 8.71 + gas_logz (total O/H is 0.22 higher)"
)
for k, (v, lo, hi) in CUE.items():
    band = "" if np.isnan(lo) else f" [{CUE_ZERO + lo:.3f}, {CUE_ZERO + hi:.3f}]"
    lines.append(f"  {k:10s} {CUE_ZERO + v:.3f}{band}")
lines += [
    "",
    "Assumptions that could change the result",
    "- One-zone fibre spectrum treated as one H II region; no DIG, no T fluctuations (t^2 = 0).",
    "- T-T relations come from individual H II regions (models or CHAOS), not galaxy spectra; their",
    "  coefficient errors are not propagated.",
    "- T(O+) from [OII] 7320,7330/3727 is sensitive to dust, recombination and the r/z camera overlap.",
    "- FastSpecFit fluxes come from its stellar continuum subtraction (Balmer absorption) and are",
    "  corrected for Galactic extinction; 3726 and 3729 errors drawn as independent.",
    "- [SIII] 9532 left out after the 9532/9069 test; telluric losses on 9069 not corrected.",
    "- PyNeb default atomic data; Cue's gas-phase zero point 8.71 from its paper, not from cuejax.",
]
(OUT / "direct_method.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
