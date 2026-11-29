"""Line flux through R' and the column sums of the single-exposure R of 39627770174637084.

QUESTION: does a narrow line lose 11-17% of its flux through R' as the fits apply it, and is the
column-sum dip of R at bright lines made by the coadd weights or present in single exposures?
HYPOTHESIS: none registered.
INPUTS: resolution_matrix.npz, resolution_matrix_rows.npz (exposure R, ivar, flux) and
resolution_matrix_rows_ivar.npz of results/2026-10-09_nautilus_c3k_er_broadline/<TARGETID>/;
extract.npz (exposure masks) of results/2026-11-05_exposures_39627770174637084/.
SEED: none.
COMMAND: ``uv run --no-sync python experiments/2026-11-28_case1_rmatrix_columns/analysis.py``.
RESULT: through R' Hb, [OIII], Ha, [NII] keep 0.83-0.91 at 10 km/s, 0.90-0.97 at 60 km/s; continuum
0.996-1.007, Gaussian control 0.992-1.002. Both exposures have the dip; all coadd weights keep it.
FIGURES: none. Tables in results/2026-11-28_case1_rmatrix_columns/columns.txt.
"""

# %%
import os
from pathlib import Path

import numpy as np
from prospect.observation import ResolutionMatrixSpectrum
from prospect.observation.resolution import FINE_STEP, LIGHTSPEED, line_profile, uniform_step

from hubersed.fitting.map_fits import LSF
from hubersed.io.desi import load_resolution_npz, load_spectrum
from hubersed.paths import PATHS
from hubersed.sps.lsf import C_KMS
from hubersed.sps.parameter_file import WAVE_OBS

TID = 39627770174637084
BROAD = PATHS["RESULTS"] / "2026-10-09_nautilus_c3k_er_broadline" / str(TID)
DR1_NPZ = BROAD / "resolution_matrix.npz"
RECOADD_NPZ = BROAD / "resolution_matrix_rows_ivar.npz"  # the R of ladder steps 6 and 8
ROWS_NPZ = BROAD / "resolution_matrix_rows.npz"  # coadd_rows.py, holds the exposure R
EXTRACT_NPZ = PATHS["RESULTS"] / "2026-11-05_exposures_39627770174637084" / "extract.npz"
OUT = PATHS["RESULTS"] / "2026-11-28_case1_rmatrix_columns"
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
REST_MIN, REST_MAX = 3320.0, 9000.0  # rest A fitted by the ladder (its fit.py)
WIDTHS = (10.0, 30.0, 60.0)  # intrinsic line sigma in km/s
SHIFTS = (-0.5, -0.25, 0.0, 0.25, 0.5)  # line centre shifts in data pixels
EDGE = 10  # continuum controls keep this many pixels from the fitted ends and camera overlaps
ARM_OF = {"[OII]": "b", "[NeIII]3869": "b", "Hbeta": "b", "[OIII]5007": "b", "Halpha": "r",
          "[NII]6584": "r"}  # fmt: skip
STRONG = ("Hbeta", "[OIII]5007", "Halpha")
HALF, HALF_HA = 500.0, 300.0  # km/s half widths of the line windows, as 2026-11-28_rmatrix_check
SIDE = (600.0, 1200.0)  # km/s sideband range on each side
PEAK = 2  # the peak pixel is the coadd flux maximum within this many pixels of the line

OUT.mkdir(parents=True, exist_ok=True)
z = float(load_spectrum(TID).redshift.value)
text = [f"TARGETID {TID}, z = {z:.6f}", ""]


def say(line=""):
    """Print a line and keep it for the text file."""
    print(line)
    text.append(line)


# %% Test A inputs, R' of each matrix built by the fork as the step 4 and 6 fits build it
dr1 = load_resolution_npz(DR1_NPZ)
rec = load_resolution_npz(RECOADD_NPZ)
wave = dr1["wave"]
assert np.allclose(wave, WAVE_OBS, rtol=0, atol=1e-3), "R grid differs from WAVE_OBS"
assert np.allclose(rec["wave"], wave, rtol=0, atol=1e-6), "recoadd grid differs from DR1"
dpix = uniform_step(wave)
n = wave.size
ndiag = dr1["res"].shape[0]
c = ndiag // 2


def gaussian_banded(sigma_kms):
    """Return a banded R whose rows are Gaussians of ``sigma_kms`` sampled at the pixel offsets.

    Parameters
    ----------
    sigma_kms : np.ndarray
        Sigma of each row in km/s.

    Returns
    -------
    np.ndarray
        Shape (ndiag, n), with R[j - offset_k, j] = data[k, j]. Each row sums to one.
    """
    offs = np.arange(-c, c + 1)
    s = sigma_kms * wave / C_KMS
    rows = np.exp(-0.5 * (offs[None, :] * dpix / s[:, None]) ** 2)
    inside = (np.arange(n)[:, None] + offs[None, :] >= 0) & (np.arange(n)[:, None] + offs < n)
    rows = np.where(inside, rows, 0.0)
    rows /= rows.sum(1, keepdims=True)
    data = np.zeros((ndiag, n))
    for k, d in enumerate(offs):
        i = np.arange(max(0, -d), min(n, n - d))
        data[c - d, i + d] = rows[i, k]
    return data


def rprime_of(res):
    """Return R' and its fine grid from ResolutionMatrixSpectrum.resampled."""
    obs = ResolutionMatrixSpectrum(
        wavelength=wave,
        resolution_matrix=res,
        flux=np.zeros(n),
        uncertainty=np.ones(n),
        mask=np.ones(n, dtype=bool),
    )
    rp, fine, _ = obs.resampled()
    return rp, fine


gauss = gaussian_banded(LSF)
MATRICES = {"DR1 R": dr1["res"], "recoadd R": rec["res"], "Gaussian LSF R": gauss}
rprime = {k: rprime_of(v) for k, v in MATRICES.items()}
fine = rprime["DR1 R"][1]
assert all(np.array_equal(f, fine) for _, f in rprime.values())
step = uniform_step(fine)
colsum = {k: v.sum(0) for k, v in MATRICES.items()}  # column sums, valid away from the ends


def line_flam(mu, sigma):
    """Return the fork's line_profile at ``mu`` as f_lambda on the fine grid, with unit flux."""
    sl, g = line_profile(fine, mu, sigma)
    m = np.zeros(fine.size)
    m[sl] = g * LIGHTSPEED / fine[sl] ** 2
    return m, sl, g


def transmitted(rp, mu, sigma):
    """Return the flux through R' of a unit-flux line, summed over the data pixels.

    Parameters
    ----------
    rp : scipy.sparse.csr_matrix
        R' of shape (n, fine.size).
    mu, sigma : float
        Observed centre in A and intrinsic sigma in km/s.

    Returns
    -------
    t_flam, t_fnu : float
        Output over input flux, for the line in f_lambda and in f_nu as the fits apply R'.
    """
    m, sl, g = line_flam(mu, sigma)
    t_flam = (rp @ m).sum() * dpix / (m.sum() * step)
    g_nu = np.zeros(fine.size)
    g_nu[sl] = g  # per Hz, its sum over frequency on the fine grid is one
    t_fnu = np.sum((rp @ g_nu) * LIGHTSPEED * dpix / wave**2)
    return t_flam, t_fnu


def sampled_gaussian(mu, sigma):
    """Return the summed flux of a unit Gaussian of sigma hypot(sigma, LSF) at the pixel centres.

    This is the step 3 line before prospect's renormalisation, which makes it one exactly.
    """
    s_tot = np.hypot(sigma, np.interp(mu, WAVE_OBS, LSF)) * mu / C_KMS
    g = np.exp(-0.5 * ((wave - mu) / s_tot) ** 2) / (s_tot * np.sqrt(2 * np.pi))
    return g.sum() * dpix


# %% Test A positions, the lines and one continuum control per 1000 A of rest wavelength
rest = wave / (1 + z)
fitted = (rest >= REST_MIN) & (rest < REST_MAX) & (dr1["ivar"] > 0)
idx = np.flatnonzero(fitted)
allowed = np.zeros(n, dtype=bool)
allowed[idx[EDGE] : idx[-EDGE] + 1] = True
arm_waves = {b: np.load(DR1_NPZ)[f"{b}_wave"] for b in "brz"}
for lo, hi in ((arm_waves["r"][0], arm_waves["b"][-1]), (arm_waves["z"][0], arm_waves["r"][-1])):
    allowed &= (wave < lo - EDGE * dpix) | (wave > hi + EDGE * dpix)
with open(Path(os.environ["SPS_HOME"]) / "data" / "emlines_info.dat") as f:
    fsps_lines = np.array([float(row.split(",")[0]) for row in f if row.strip()])
positions = {name: lam * (1 + z) for name, lam in LINES.items()}
for k in range(6):
    lo, hi = REST_MIN + 1000 * k, min(REST_MIN + 1000 * (k + 1), REST_MAX)
    cand = np.flatnonzero(fitted & allowed & (rest >= lo) & (rest < hi))
    dist = np.abs(np.subtract.outer(rest[cand], fsps_lines)).min(1)
    i = cand[np.argmax(dist)]
    positions[f"cont {rest[i]:.0f}"] = wave[i]

# %% Test A, transmitted flux
say("TEST A. Flux through R' of a unit-flux Gaussian line, sum over the data pixels times")
say(f"{dpix:.2f} A over the input flux. R' is ResolutionMatrixSpectrum.resampled() of the fork")
say(f"(cubic spline of each row onto the {FINE_STEP} A fine grid, times fine step / pixel step),")
say("the R' the step 4 to 8 fits apply. Lines are the fork's line_profile, turned to f_lambda.")
say("Columns are the centre shift in data pixels from the observed line wavelength. off is the")
say("offset of the unshifted centre from the nearest pixel centre in pixels, Csum the column sum")
say("of R at that pixel. Continuum controls ('cont <rest A>') are the fitted pixel in each 1000 A")
say(f"rest bin from {REST_MIN:.0f} A farthest from any line of $SPS_HOME/data/emlines_info.dat,")
say(f"at least {EDGE} pixels from the fitted ends and the camera overlaps.")
say("Gaussian LSF R is a banded R with rows Gaussian of sigma map_fits.LSF (step 3), row sums 1.")
fnu_diff = 0.0
for label, (rp, _) in rprime.items():
    say("")
    say(f"{label}")
    say(f"{'position':12s} {'lam_obs':>8s} {'sig':>3s} {'off':>5s} {'Csum':>6s} "
        + " ".join(f"{s:+6.2f}" for s in SHIFTS))  # fmt: skip
    for name, lam in positions.items():
        i0 = int(np.argmin(np.abs(wave - lam)))
        for sig in WIDTHS:
            row = []
            for s in SHIFTS:
                t, t_nu = transmitted(rp, lam + s * dpix, sig)
                fnu_diff = max(fnu_diff, abs(t - t_nu))
                row.append(t)
            say(
                f"{name:12s} {lam:8.2f} {sig:3.0f} {(lam - wave[i0]) / dpix:+5.2f} "
                f"{colsum[label][i0]:6.3f} " + " ".join(f"{t:6.3f}" for t in row)
            )
samp = [sampled_gaussian(lam + s * dpix, sig) for lam in positions.values() for sig in WIDTHS
        for s in SHIFTS]  # fmt: skip
say("")
say("Step 3 form (Gaussian of sigma hypot(sig, LSF) sampled at the pixel centres, before the")
say(f"renormalisation in SpecModel.get_eline_gaussians): flux {min(samp):.6f} to {max(samp):.6f}")
say(f"over all positions, widths and shifts. f_nu minus f_lambda transmission: max {fnu_diff:.1e}.")

# %% Test B inputs, the exposures of the SV3 coadd
rows_npz = np.load(ROWS_NPZ)
ext = np.load(EXTRACT_NPZ)
dr1_raw = np.load(DR1_NPZ)
rec_raw = np.load(RECOADD_NPZ)
expids = [int(e) for e in ext["sv3_EXPID"]]
exps = {}
for b in "brz":
    e = {
        "wave": rows_npz[f"{b}_wave"],
        "res": rows_npz[f"{b}_exp_res"],
        "ivar": rows_npz[f"{b}_exp_ivar"],
        "flux": rows_npz[f"{b}_exp_flux"],
        "mask": np.asarray(ext[f"sv3_{b.upper()}_mask"]),
    }
    assert np.allclose(e["wave"], ext[f"{b.upper()}_wave"], rtol=0, atol=1e-6)
    assert np.allclose(e["flux"], ext[f"sv3_{b.upper()}_flux"]), f"{b} exposure order differs"
    assert np.allclose(e["ivar"], ext[f"sv3_{b.upper()}_ivar"]), f"{b} exposure order differs"
    exps[b] = e


def row_weighted(res, ivar, mask):
    """Return the coadd R with row-pixel ivar weights, the rule of desispec PR 2377.

    Parameters
    ----------
    res : np.ndarray
        Exposure matrices, shape (nexp, ndiag, n), with R[j - offset_k, j] = res[e, k, j].
    ivar, mask : np.ndarray
        Exposure ivar and mask, shape (nexp, n).

    Returns
    -------
    np.ndarray
        Element (k, j) is the sum over exposures of w[e, i] res[e, k, j], with i = j + k - ndiag//2
        the row of the element and w the masked ivar over its sum.
    """
    good = ivar * (mask == 0)
    tiv = good.sum(0)
    bad = tiv == 0
    good[:, bad] = ivar[:, bad]
    tiv[bad] = good[:, bad].sum(0)
    w = good / (tiv + (tiv == 0))
    nd, nn = res.shape[1:]
    ii = (np.arange(nn)[None, :] + np.arange(-(nd // 2), nd // 2 + 1)[:, None]) % nn
    return (w[:, ii] * res).sum(0)


def column_weighted(res, ivar):
    """Return the coadd R with column-pixel ivar weights, the DR1 (iron) rule."""
    tiv = ivar.sum(0)
    out = (ivar[:, None, :] * res).sum(0)
    out[:, tiv > 0] /= tiv[tiv > 0]
    return out


coadds = {}
for b, e in exps.items():
    coadds[b] = {
        "(a) row ivar": row_weighted(e["res"], e["ivar"], e["mask"]),
        "(b) equal": e["res"].mean(0),
        "(c) column ivar": column_weighted(e["res"], e["ivar"]),
        "DR1 file": dr1_raw[f"{b}_res"],
        "recoadd file": rec_raw[f"{b}_res"],
    }
    d_rows = np.max(np.abs(coadds[b]["(a) row ivar"] - rows_npz[f"{b}_res"]))
    d_dr1 = np.max(np.abs(coadds[b]["(c) column ivar"] - dr1_raw[f"{b}_res"]))
    assert d_rows < 1e-6 and d_dr1 < 1e-6, (b, d_rows, d_dr1)


def arm_pixel(b, name):
    """Return the arm pixel nearest the observed wavelength of line ``name``."""
    return int(np.argmin(np.abs(exps[b]["wave"] - LINES[name] * (1 + z))))


def arm_median_pixels(b, good):
    """Return the fitted, unmasked pixels of arm ``b`` at least ndiag//2 from its ends."""
    w = exps[b]["wave"]
    r = w / (1 + z)
    sel = good & (r >= REST_MIN) & (r < REST_MAX)
    sel[: c + 1] = False
    sel[-c - 1 :] = False
    return sel


# %% Test B, column sums of single exposures and of the rebuilt coadds
say("")
say("TEST B. Column sums of R at the line pixels (nearest pixel to the observed wavelength) and")
say("the median over the fitted unmasked pixels of each camera. Exposure R, flux and ivar are")
say("those of the iron spectra file (in resolution_matrix_rows.npz), masks from extract.npz.")
say(f"{'exposure':10s} {'cam':3s} " + " ".join(f"{k:>11s}" for k in LINES) + f" {'median':>7s}")
for x, eid in enumerate(expids):
    for b, e in exps.items():
        cs = e["res"][x].sum(0)
        vals = [f"{cs[arm_pixel(b, k)]:11.3f}" if ARM_OF[k] == b else f"{'':11s}" for k in LINES]
        good = (e["ivar"][x] > 0) & (e["mask"][x] == 0)
        say(
            f"{eid:<10d} {b:3s} "
            + " ".join(vals)
            + f" {np.median(cs[arm_median_pixels(b, good)]):7.3f}"
        )

say("")
say("Coadd R rebuilt from the two exposures. (a) row-pixel ivar weights (PR 2377), which")
say("reproduce resolution_matrix_rows.npz to <1e-6; (b) equal weights; (c) column-pixel ivar")
say("weights (iron), which reproduce resolution_matrix.npz (DR1) to <1e-6. Weights use the iron")
say("exposure ivar. 'recoadd file' is resolution_matrix_rows_ivar.npz, row weights with the")
say("recomputed ivar that is not kept per exposure. Median over the fitted pixels of the coadd.")
say(f"{'coadd':15s} {'cam':3s} " + " ".join(f"{k:>11s}" for k in LINES) + f" {'median':>7s}")
for label in coadds["b"]:
    for b in exps:
        cs = coadds[b][label].sum(0)
        vals = [f"{cs[arm_pixel(b, k)]:11.3f}" if ARM_OF[k] == b else f"{'':11s}" for k in LINES]
        good = dr1_raw[f"{b}_ivar"] > 0
        say(
            f"{label:15s} {b:3s} "
            + " ".join(vals)
            + f" {np.median(cs[arm_median_pixels(b, good)]):7.3f}"
        )


# %% Test B, ivar at the line peaks and integrated line fluxes per exposure
def velocity(b, rest_lam):
    """Return the velocity in km/s of each arm pixel about a line of rest wavelength ``rest_lam``."""
    return C_KMS * (exps[b]["wave"] / (rest_lam * (1 + z)) - 1)


def windows(b, name):
    """Return the window and sideband pixels of line ``name`` on arm ``b``, as the rmatrix check."""
    rest_lam = LINES[name]
    if name in ("Halpha", "[NII]6584"):
        half, blue, red = HALF_HA, NII6548, LINES["[NII]6584"]
    else:
        half, blue, red = HALF, rest_lam, rest_lam
    win = np.abs(velocity(b, rest_lam)) <= half
    vb, vr = velocity(b, blue), velocity(b, red)
    side = ((vb >= -SIDE[1]) & (vb <= -SIDE[0])) | ((vr >= SIDE[0]) & (vr <= SIDE[1]))
    return win, side


def line_flux(b, name, flux, ivar, good):
    """Return the continuum-subtracted line flux and its error in 1e-17 erg/s/cm^2.

    The continuum is a straight line fit by ordinary least squares to the good sideband pixels.
    """
    win, side = windows(b, name)
    win, side = win & good, side & good
    w = exps[b]["wave"]
    lc = LINES[name] * (1 + z)
    pinv = np.linalg.pinv(np.column_stack([np.ones(side.sum()), w[side] - lc]))
    a_win = np.column_stack([np.ones(win.sum()), w[win] - lc]).sum(axis=0)
    wt = np.zeros(w.size)
    wt[win] = dpix
    wt[side] -= dpix * (a_win @ pinv)
    var = np.where(good, 1.0 / np.where(good, ivar, 1.0), 0.0)
    return float(wt @ np.where(good, flux, 0.0)), float(np.sqrt(np.sum(wt**2 * var)))


say("")
say("Inverse variance at the line peak pixel over the median ivar of the sidebands (the line-flux")
say(f"sidebands below). The peak pixel is the DR1 coadd flux maximum within +-{PEAK} pixels.")
say("Line fluxes in 1e-17 erg/s/cm^2, windows and sidebands as 2026-11-28_case1_rmatrix_check")
say(f"(+-{HALF:.0f} km/s, Halpha +-{HALF_HA:.0f} km/s), per arm. ratio is exposure over DR1 coadd.")
say(f"{'line':11s} {'spectrum':10s} {'peak A':>8s} {'iv_pk/iv_cont':>13s} {'flux':>9s} {'err':>6s} "
    f"{'ratio':>6s} {'Csum':>6s}")  # fmt: skip
for name in STRONG:
    b = ARM_OF[name]
    i0 = arm_pixel(b, name)
    cf, civ = dr1_raw[f"{b}_flux"], dr1_raw[f"{b}_ivar"]
    pk = i0 - PEAK + int(np.argmax(cf[i0 - PEAK : i0 + PEAK + 1]))
    _, side = windows(b, name)
    cgood = (civ > 0) & (dr1_raw[f"{b}_mask"] == 0)
    fc, ec = line_flux(b, name, cf, civ, cgood)
    specs = [(str(eid), exps[b]["flux"][x], exps[b]["ivar"][x],
              (exps[b]["ivar"][x] > 0) & (exps[b]["mask"][x] == 0), exps[b]["res"][x])
             for x, eid in enumerate(expids)]  # fmt: skip
    specs.append(("DR1 coadd", cf, civ, cgood, dr1_raw[f"{b}_res"]))
    for label, fl, iv, good, res in specs:
        ratio_iv = iv[pk] / np.median(iv[side & good])
        fx, ex = line_flux(b, name, fl, iv, good)
        say(f"{name:11s} {label:10s} {exps[b]['wave'][pk]:8.2f} {ratio_iv:13.3f} {fx:9.2f} {ex:6.2f} "
            f"{fx / fc:6.3f} {res.sum(0)[pk]:6.3f}")  # fmt: skip
say("Csum here is the column sum at the peak pixel of that spectrum's R.")

# %% assumptions
say("")
say("The main-survey exposure 122425 is not in the SV3 coadd and its R is not on this machine,")
say("so it is left out of test B.")
say("")
say("Assumptions that could change the result.")
say("1. R' is the fork's resampled() of the merged R, applied to the line alone. The fits apply it")
say("   to f_nu (difference above) and add continuum, which R' passes at its row sums.")
say("2. Transmission sums all data pixels. A masked pixel near a line drops its flux from the data")
say("   and the model alike. No pixel near these lines is masked in the fits (rmatrix_check).")
say("3. Column sums are at the one nearest or peak pixel. Neighbouring columns differ.")
say("4. Exposure R and ivar are the iron spectra file values. The recoadd R used the recomputed")
say("   ivar, which is not kept per exposure, so (a) matches resolution_matrix_rows.npz instead.")
say("5. Two exposures of similar depth. Ivar and equal weights can only differ much when the")
say("   exposures differ much, so a coadd of many unequal exposures is not tested here.")
say("6. This tests what R says a line loses, not whether R is right. If the extraction's R")
say("   columns are wrong at bright lines, the data line flux is unbiased and R' biases the model.")
say("7. Line fluxes use straight-line continua and fixed windows. Exposure flux calibrations")
say("   differ by 1-2% (coadd_rows.txt), which enters the exposure over coadd ratios.")
say("8. Continuum controls depend on the FSPS line list and the 1000 A bins.")
oii_off = 0.5 * (3730.1188 - 3727.118) * (1 + z) / dpix
say(f"9. [OII] is the doublet midpoint, {oii_off:.2f} pixels from each line, so its row is not the")
say("   loss of either line. The Gaussian control's deviations from 1 follow its own Csum.")

(OUT / "columns.txt").write_text("\n".join(text) + "\n")
print(f"wrote {OUT / 'columns.txt'}")
