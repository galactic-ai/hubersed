"""Line spread and integrated line fluxes of 39627770174637084 in ladder steps 3 and 4.

QUESTION: are the step 3 to 4 shifts (gas sigma 27.0 to 32.3 km/s, sigma_star 27 to 35 km/s, log U
-2.76 to -2.45, log nH 1.82 to 1.42) the expected correction from the DR1 R over the median LSF?
HYPOTHESIS: none registered.
INPUTS: resolution_matrix.npz of results/2026-10-09_nautilus_c3k_er_broadline/39627770174637084/;
predict.npz of steps 3 and 4 in results/2026-11-07_emline_ladder_39627770174637084/.
SEED: none.
COMMAND: ``uv run --no-sync python experiments/2026-11-28_case1_rmatrix_check/analysis.py``.
RESULT: at Hb, [OIII], Ha, [NII] the R row core matches the LSF (|dq| <= 5 km/s), the R column is
11-14 km/s sharper (gas 29-31 km/s kept-width estimate), column sums 0.83-0.89. Step 4 ratios are
closer for [OIII]/Hb, Ha/Hb, [OII]/Hb, equal for [NII]/Ha, further for [NeIII]/[OII].
Assumptions: row or column kernel, the +-2 pixel core, windows and sidebands (end of the txt).
FIGURES: none. Tables in results/2026-11-28_case1_rmatrix_check/rmatrix_check.txt.
"""

# %%
import astropy.units as u
import numpy as np
from prospect.observation.resolution import banded_to_csr, uniform_step
from scipy.optimize import curve_fit

from hubersed.conversion import to_flambda
from hubersed.fitting.map_fits import LSF
from hubersed.io.desi import load_resolution_npz, load_spectrum
from hubersed.paths import PATHS
from hubersed.sps.lsf import C_KMS, LSF_CALIBRATION, desi_resolution
from hubersed.sps.parameter_file import WAVE_OBS

TID = 39627770174637084
LADDER = PATHS["RESULTS"] / "2026-11-07_emline_ladder_39627770174637084"
STEMS = {3: "step3_dr1_median_cue_neff1024", 4: "step4_dr1_rmatrix_cue_neff1024"}  # as in fit.py
DR1_NPZ = (
    PATHS["RESULTS"] / "2026-10-09_nautilus_c3k_er_broadline" / str(TID) / "resolution_matrix.npz"
)
OUT = PATHS["RESULTS"] / "2026-11-28_case1_rmatrix_check"
# Rest vacuum wavelengths in A, those of WINDOWS in the ladder analysis.py. [OII] is the midpoint.
LINES = {
    "[OII]": 0.5 * (3727.118 + 3730.1188),
    "[NeIII]3869": 3869.9172,
    "Hbeta": 4862.7629,
    "[OIII]5007": 5008.3137,
    "Halpha": 6564.7229,
    "[NII]6584": 6585.3687,
}
NII6548 = 6549.9587  # rest vacuum A, $SPS_HOME/data/emlines_info.dat
CAMERAS = {"B": (3600.0, 5800.0), "R": (5760.0, 7620.0)}  # observed A
CORE = 2  # the core Gaussian is fit to the R values within this many pixels of the centre
HALF = 500.0  # km/s half width of the line windows
HALF_HA = 300.0  # km/s half width of the Halpha and [NII] windows
SIDE = (600.0, 1200.0)  # km/s sideband range on each side
RATIOS = {
    "log [OIII]5007/Hb": ("[OIII]5007", "Hbeta"),
    "log [NII]6584/Ha": ("[NII]6584", "Halpha"),
    "log Ha/Hb": ("Halpha", "Hbeta"),
    "log [OII]/Hb": ("[OII]", "Hbeta"),
    "log [NeIII]/[OII]": ("[NeIII]3869", "[OII]"),
}

OUT.mkdir(parents=True, exist_ok=True)
z = float(load_spectrum(TID).redshift.value)
text = [f"TARGETID {TID}, z = {z:.6f}", ""]


def say(line=""):
    """Print a line and keep it for the text file."""
    print(line)
    text.append(line)


def quad(a, b):
    """Return sign(a^2 - b^2) sqrt(|a^2 - b^2|)."""
    d = np.asarray(a) ** 2 - np.asarray(b) ** 2
    return np.sign(d) * np.sqrt(np.abs(d))


# %% inputs of check 1
r = load_resolution_npz(DR1_NPZ)
wave = r["wave"]
assert np.allclose(wave, WAVE_OBS, rtol=0, atol=1e-3), "R grid differs from WAVE_OBS"
dpix = uniform_step(wave)
data = r["res"]
c = data.shape[0] // 2
offs = np.arange(-c, c + 1)  # pixel offset d of each band entry
n = wave.size
# Rows hold R[i, i + d] = data[c - d, i + d] and columns R[j + d, j] = data[c + d, j], the storage
# of banded_to_csr. R @ model gives the data, so row i is the kernel of data pixel i.
rows = np.zeros((n, offs.size))
for k, d in enumerate(offs):
    i = np.arange(max(0, -d), min(n, n - d))
    rows[i, k] = data[c - d, i + d]
cols = data.T.copy()  # cols[j, k] = R[j + offs[k], j]
csr = banded_to_csr(data)
for lam in LINES.values():
    i = int(np.argmin(np.abs(wave - lam * (1 + z))))
    assert np.allclose(rows[i], csr[i, i - c : i + c + 1].toarray().ravel())
    assert np.allclose(cols[i], csr[i - c : i + c + 1, i].toarray().ravel())

cal = np.load(LSF_CALIBRATION)
assert np.allclose(LSF, C_KMS / (2.355 * desi_resolution(WAVE_OBS)))
lsf_vs_cal = np.max(np.abs(LSF - np.interp(WAVE_OBS, cal["wave"], cal["sigma_median_kms"])))


def second_moment_kms(w, lam):
    """Return the second-moment sigma in km/s of kernels sampled at the pixel offsets.

    Parameters
    ----------
    w : np.ndarray
        Kernel values, shape (..., len(offs)). Negative values are kept.
    lam : np.ndarray
        Wavelength of each kernel in A.

    Returns
    -------
    np.ndarray
        Sigma about the kernel centroid in km/s.
    """
    x = offs * dpix
    s = w.sum(-1)
    mu = (w * x).sum(-1) / s
    var = (w * (x - mu[..., None]) ** 2).sum(-1) / s
    return np.sqrt(var) / lam * C_KMS


def gauss(x, a, mu, s):
    """Return a Gaussian of peak ``a``, centre ``mu`` and sigma ``s``."""
    return a * np.exp(-0.5 * ((x - mu) / s) ** 2)


def core_kms(w, lam):
    """Return the sigma in km/s of a Gaussian fit to the kernel within CORE pixels of the centre.

    Parameters
    ----------
    w : np.ndarray
        Kernel values at the pixel offsets.
    lam : float
        Wavelength of the kernel in A.

    Returns
    -------
    float
        The fitted sigma in km/s. Peak, centre and sigma are free, the fit is unweighted.
    """
    sel = np.abs(offs) <= CORE
    p, _ = curve_fit(gauss, offs[sel] * dpix, w[sel], p0=(w[c], 0.0, dpix))
    return abs(p[2]) / lam * C_KMS


# %% check 1, line-spread widths
p3 = dict(np.load(LADDER / STEMS[3] / "predict.npz", allow_pickle=True))
p4 = dict(np.load(LADDER / STEMS[4] / "predict.npz", allow_pickle=True))
labels = list(p3["labels"])
gas3 = float(p3["theta_ml"][labels.index("eline_sigma")])
gas4 = float(p4["theta_ml"][labels.index("eline_sigma")])
say("CHECK 1. Line spread at each line, sigma in km/s.")
say("LSF is map_fits.LSF = C_KMS / (2.355 desi_resolution(WAVE_OBS)), the sigma step 3 passes to")
say(f"build_obs. It equals the calibration median sigma to {lsf_vs_cal:.1e} km/s.")
say(
    "R2 and Rcore are the second moment and the core Gaussian sigma of the R row of the line pixel."
)
say("C2 and Csum are the second moment and the sum of the R column of that pixel, the image of a")
say(
    "delta line there. dq = sign sqrt(|W^2 - LSF^2|) for each width W, negative where W is sharper."
)
say(
    "gas4 is sqrt(gas3^2 + LSF^2 - W^2), the step-4 gas sigma that keeps the step-3 total width, with"
)
say(f"gas3 = {gas3:.2f} km/s (step 3 ML). Step 4 ML gas sigma is {gas4:.2f} km/s.")
head = (
    f"{'line':12s} {'lam_obs':>8s} {'LSF':>5s} {'R2':>5s} {'Rcore':>5s} {'C2':>5s} {'dqR2':>6s} "
    f"{'dqcore':>6s} {'dqC2':>6s} {'Csum':>6s} {'gas4R2':>6s} {'gas4core':>8s} {'gas4C2':>6s}"
)
say(head)
for name, rest in LINES.items():
    lam = rest * (1 + z)
    i = int(np.argmin(np.abs(wave - lam)))
    s3 = float(np.interp(lam, WAVE_OBS, LSF))  # as prospect takes the LSF at a line
    width = {
        "R2": float(second_moment_kms(rows[i], wave[i])),
        "core": core_kms(rows[i], wave[i]),
        "C2": float(second_moment_kms(cols[i], wave[i])),
    }
    dq = " ".join(f"{quad(v, s3):6.1f}" for v in width.values())
    g4 = [np.sqrt(gas3**2 + s3**2 - v**2) for v in width.values()]
    say(
        f"{name:12s} {lam:8.2f} {s3:5.1f} "
        + " ".join(f"{v:5.1f}" for v in width.values())
        + f" {dq} {cols[i].sum():6.3f} {g4[0]:6.1f} {g4[1]:8.1f} {g4[2]:6.1f}"
    )

assert np.array_equal(p3["mask"], p4["mask"]), "steps 3 and 4 fit different pixels"
good = p4["mask"]
say("")
say("Medians over the fitted pixels of each camera range (observed A).")
say(f"{'camera':12s} {'n_pix':>8s} {'LSF':>5s} {'R2':>5s} {'Rcore':>5s} {'C2':>5s} {'dqR2':>6s} "
    f"{'dqcore':>6s} {'dqC2':>6s} {'Csum':>6s}")  # fmt: skip
for cam, (lo, hi) in CAMERAS.items():
    sel = np.flatnonzero(good & (wave >= lo) & (wave <= hi))
    s3 = LSF[sel]
    width = {
        "R2": second_moment_kms(rows[sel], wave[sel]),
        "core": np.array([core_kms(rows[i], wave[i]) for i in sel]),
        "C2": second_moment_kms(cols[sel], wave[sel]),
    }
    say(
        f"{cam:12s} {sel.size:8d} {np.median(s3):5.1f} "
        + " ".join(f"{np.median(v):5.1f}" for v in width.values())
        + " "
        + " ".join(f"{np.median(quad(v, s3)):6.1f}" for v in width.values())
        + f" {np.median(cols[sel].sum(1)):6.3f}"
    )

# %% check 2, integrated line fluxes
for k in ("flux", "unc"):
    assert np.array_equal(p3[k][good], p4[k][good]), f"steps 3 and 4 differ in {k}"
assert np.allclose(p3["wave"], p4["wave"], rtol=0, atol=1e-3)
w4 = np.asarray(p4["wave"], np.float64)
assert np.allclose(w4, wave, rtol=0, atol=1e-3)


def flam(maggies):
    """Return maggies as f_lambda in 1e-17 erg/s/cm^2/A, through conversion.to_flambda."""
    return to_flambda(w4 * u.AA, np.asarray(maggies, np.float64) * u.mgy).value


obs = flam(p4["flux"])
unc = np.where(good, flam(np.where(good, p4["unc"], 0.0)), np.inf)
specs = {
    "data": obs,
    "s3 ML": flam(p3["spec_ml"]),
    "s4 ML": flam(p4["spec_ml"]),
    "s3 p50": flam(p3["spec_p50"]),
    "s4 p50": flam(p4["spec_p50"]),
}


def velocity(rest):
    """Return the velocity in km/s of each pixel about a line of rest wavelength ``rest``."""
    return C_KMS * (w4 / (rest * (1 + z)) - 1)


def flux_weights(rest, half, blue, red):
    """Return the weights w with line flux w @ f for continuum-subtracted f_lambda.

    Parameters
    ----------
    rest : float
        Rest wavelength of the line in A.
    half : float
        Half width of the window in km/s.
    blue, red : float
        Rest wavelengths that the blue and red sidebands are measured from.

    Returns
    -------
    w : np.ndarray
        Zero off the fitted pixels of the window and sidebands. The continuum is a straight line
        fit by ordinary least squares to the sidebands, so w is linear in f.
    n_win, n_used : int
        Pixels in the window, and those of them that are fitted.
    """
    inwin = np.abs(velocity(rest)) <= half
    win = good & inwin
    vb, vr = velocity(blue), velocity(red)
    side = good & (((vb >= -SIDE[1]) & (vb <= -SIDE[0])) | ((vr >= SIDE[0]) & (vr <= SIDE[1])))
    lc = rest * (1 + z)
    pinv = np.linalg.pinv(np.column_stack([np.ones(side.sum()), w4[side] - lc]))
    a_win = np.column_stack([np.ones(win.sum()), w4[win] - lc]).sum(axis=0)
    w = np.zeros(w4.size)
    w[win] = dpix
    w[side] -= dpix * (a_win @ pinv)
    return w, int(inwin.sum()), int(win.sum())


weights, counts = {}, {}
for name, rest in LINES.items():
    if name in ("Halpha", "[NII]6584"):  # one continuum under [NII]6548, Halpha and [NII]6584
        weights[name], *counts[name] = flux_weights(rest, HALF_HA, NII6548, LINES["[NII]6584"])
    else:
        weights[name], *counts[name] = flux_weights(rest, HALF, rest, rest)
var = np.where(good, unc, 0.0) ** 2
flux = {k: {name: float(weights[name] @ np.where(good, s, 0.0)) for name in LINES} for k, s in
        specs.items()}  # fmt: skip
cov = {(a, b): float(np.sum(weights[a] * weights[b] * var)) for a in LINES for b in LINES}

say("")
say("CHECK 2. Integrated line fluxes in 1e-17 erg/s/cm^2, continuum-subtracted f_lambda.")
say(f"Windows +-{HALF:.0f} km/s, Halpha and [NII]6584 +-{HALF_HA:.0f} km/s. Sidebands")
say(
    f"{SIDE[0]:.0f}-{SIDE[1]:.0f} km/s each side, for Halpha and [NII]6584 below [NII]6548 and above"
)
say("[NII]6584. Only fitted pixels, the same for data and models. s3, s4 are steps 3, 4.")
say(f"{'line':12s} {'n_used/n':>8s} {'data':>9s} {'err':>6s} {'s3 ML':>9s} {'s4 ML':>9s} "
    f"{'s3 p50':>9s} {'s4 p50':>9s}")  # fmt: skip
for name in LINES:
    nw, nu = counts[name]
    say(
        f"{name:12s} {f'{nu}/{nw}':>8s} {flux['data'][name]:9.2f} {np.sqrt(cov[name, name]):6.2f} "
        + " ".join(f"{flux[k][name]:9.2f}" for k in ("s3 ML", "s4 ML", "s3 p50", "s4 p50"))
    )


def log_ratio(f, a, b):
    """Return log10 of f[a] / f[b]."""
    return np.log10(f[a] / f[b])


say("")
say("Line ratios. err is the data error of the log ratio, with the covariance of shared sidebands.")
say("d = model - data in dex. closer is the step whose |d| is smaller (ML, then p50).")
say(f"{'ratio':18s} {'data':>7s} {'err':>6s} {'s3 ML':>7s} {'s4 ML':>7s} {'d3 ML':>7s} "
    f"{'d4 ML':>7s} {'d3 p50':>7s} {'d4 p50':>7s} {'closer':>9s}")  # fmt: skip
for label, (a, b) in RATIOS.items():
    fd = flux["data"]
    err = np.sqrt(cov[a, a] / fd[a] ** 2 + cov[b, b] / fd[b] ** 2 - 2 * cov[a, b] / (fd[a] * fd[b]))
    err /= np.log(10)
    rd = log_ratio(fd, a, b)
    rm = {k: log_ratio(flux[k], a, b) for k in specs if k != "data"}
    d = {k: rm[k] - rd for k in rm}
    closer_ml = "s4" if abs(d["s4 ML"]) < abs(d["s3 ML"]) else "s3"
    closer_p50 = "s4" if abs(d["s4 p50"]) < abs(d["s3 p50"]) else "s3"
    say(
        f"{label:18s} {rd:7.3f} {err:6.3f} {rm['s3 ML']:7.3f} {rm['s4 ML']:7.3f} "
        f"{d['s3 ML']:+7.3f} {d['s4 ML']:+7.3f} {d['s3 p50']:+7.3f} {d['s4 p50']:+7.3f} "
        f"{closer_ml + ', ' + closer_p50:>9s}"
    )

# %% assumptions
say("")
say("Assumptions that could change the result.")
say("1. Row i of R is the kernel of data pixel i (R @ model, rows sum to 1, as in prospect's")
say("   resolution module). The image of a delta line is the column, so C2 and Csum are shown too.")
say(f"2. Second moment uses all {offs.size} diagonals with negative wings kept. The core fit uses")
say(f"   +-{CORE} pixels, unweighted. They weight wings and core differently.")
say("3. R is taken at the pixel nearest each line, not as R' on the fine grid that step 4 applies.")
say("4. Fluxes depend on the windows and sidebands. Straight-line continua leave stellar Balmer")
say("   absorption in the H fluxes, and weak lines inside a window (e.g. [SIII]3722 in [OII]) are")
say("   included, in the data and the models alike. Broad wings beyond the windows are left out,")
say("   and broad flux inside them is in the data only, since steps 3 and 4 have no broad lines.")
say("5. Data errors assume independent pixels. p50 is the per-pixel median of 100 draws.")
say("6. gas4 assumes the fit keeps the total line width and that one kernel width describes R.")
say("7. Csum is for a delta line at one pixel. A resolved line spreads over a few columns.")

(OUT / "rmatrix_check.txt").write_text("\n".join(text) + "\n")
print(f"wrote {OUT / 'rmatrix_check.txt'}")
