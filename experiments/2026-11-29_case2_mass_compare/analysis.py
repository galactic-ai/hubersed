"""Whether the Li+26 catalogue mass is a fibre or a total mass, and the case-2 mass against it.

QUESTION: is the Li+26 VAC mass M the spectrum (fibre) mass or the aperture-corrected total, and how
does the case-2 (39633332836764152) mass compare with it on the same footing?
HYPOTHESIS: registered before the run. Over SV3 bright, log M_Li - LOGMSTAR (FastSpecFit, total) has
slope near -1 against Li+26's aperture factor log f if M is a fibre mass and near 0 if it is total;
a slope within 0.3 of either counts as that case, anything else as unresolved.
INPUTS: Li+26 BGS_catalog.fits (FIT_RES M, ZCAT), FastSpecFit v4.0 SV3 bright (LOGMSTAR, METADATA
fluxes), derived.py posterior draws of paper steps 1-3 (2026-11-01_poco_repeats).
SEED: none.
COMMAND: ``uv run --no-sync python experiments/2026-11-29_case2_mass_compare/analysis.py``.
RESULT: 2026-11-29. Slope -0.81 over 252659 galaxies (-0.49 to -0.86 by redshift), so Li+26 M is a
fibre (spectrum) mass. On its cosmology and Chabrier, our surviving mass is 11.06-11.08 against 11.00.
FIGURES: none. Tables in results/2026-11-29_case2_mass_compare/mass_compare.txt.
Assumptions: FastSpecFit masses are total; Li+26 f is the mean of the g and r total over fibre flux
ratios (draft.tex:609-617); whether Li+26 M is surviving or formed mass is not stated.
"""

# %%
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.cosmology import WMAP9, FlatLambdaCDM
from astropy.io import fits

from hubersed.paths import PATHS

TID = 39633332836764152
HERE = Path(__file__).resolve().parent
OUT = PATHS["RESULTS"] / HERE.name
LI26 = PATHS["DATA"] / "LI26_VAC" / "BGS_catalog.fits"
FSF4 = PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits"
DRAWS = PATHS["RESULTS"] / "2026-11-01_poco_repeats" / str(TID) / "derived"
RUNS = {"miles": "1 MILES", "dr1": "2 C3K ER + afe + R matrix", "recoadd": "3 as 2, recoadd"}
# Li+26 cosmology and IMF, arXiv:2607.19162 draft.tex:237-239
LI_COSMO = FlatLambdaCDM(H0=70, Om0=0.3)
# Kroupa to Chabrier, as quoted in 2026-11-29_case1_fibre_mass (fmr4.tex:279-281, gswlc_v3.11.tex
# :747-748, VACPaperI.tex:784)
KROUPA_TO_CHABRIER = (-0.025, -0.041)  # dex
TOL = 0.3  # slope tolerance of the registered hypothesis
Z_BINS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6)
F_BINS = np.arange(0.0, 1.21, 0.1)  # log f

OUT.mkdir(parents=True, exist_ok=True)
lines = []


def say(text):
    """Print ``text`` and keep it for the output file."""
    print(text)
    lines.append(text)


def slope(x, y):
    """Return the least-squares slope and intercept of ``y`` against ``x``."""
    b, a = np.polyfit(x, y, 1)
    return float(b), float(a)


# %% 1. match Li+26 to FastSpecFit over SV3 bright
with fits.open(LI26, memmap=True) as h:
    zc, fr = h["ZCAT"].data, h["FIT_RES"].data
    sel = (np.char.strip(zc["SURVEY"]) == "sv3") & (np.char.strip(zc["PROGRAM"]) == "bright")
    li_tid = np.asarray(zc["TARGETID"][sel], np.int64)
    li_m = np.asarray(fr["M"][sel], float)
    li_m = li_m.reshape(len(li_tid), -1)[:, 0]  # one value per row, stored as a length-1 array
with fits.open(FSF4, memmap=True) as h:
    sp, md = h["SPECPHOT"].data, h["METADATA"].data
    fs_tid = np.asarray(sp["TARGETID"], np.int64)
    fs_m = np.asarray(sp["LOGMSTAR"], float)
    fs_z = np.asarray(md["Z"], float)
    flux = {k: np.asarray(md[k], float) for k in ("FLUX_G", "FLUX_R", "FIBERFLUX_G", "FIBERFLUX_R")}
say(f"Li+26 SV3 bright rows {len(li_tid)} ({len(np.unique(li_tid))} unique TARGETID); "
    f"FastSpecFit v4.0 SV3 bright rows {len(fs_tid)}")  # fmt: skip
uniq, first = np.unique(li_tid, return_index=True)
common, i_li, i_fs = np.intersect1d(uniq, fs_tid, return_indices=True)
i_li = first[i_li]
with np.errstate(divide="ignore", invalid="ignore"):
    f_g = flux["FLUX_G"][i_fs] / flux["FIBERFLUX_G"][i_fs]
    f_r = flux["FLUX_R"][i_fs] / flux["FIBERFLUX_R"][i_fs]
    log_f = np.log10(0.5 * (f_g + f_r))  # Li+26 aperture factor, draft.tex:609-617
    d = np.log10(li_m[i_li]) - fs_m[i_fs]
z = fs_z[i_fs]
ok = (
    np.isfinite(log_f)
    & np.isfinite(d)
    & (fs_m[i_fs] > 0)
    & (li_m[i_li] > 0)
    & (f_g > 0)
    & (f_r > 0)
)
say(f"matched {len(common)}; finite masses and fluxes {ok.sum()}")

# %% 2. the registered test: slope of log M_Li - LOGMSTAR against log f
b, a = slope(log_f[ok], d[ok])
say("\n## 1. log M_Li - LOGMSTAR against log f (Li+26 aperture factor)")
say(f"all: slope {b:+.3f}, intercept {a:+.3f}, median offset {np.median(d[ok]):+.3f} dex, "
    f"median log f {np.median(log_f[ok]):.3f}")  # fmt: skip
for lo, hi in zip(Z_BINS[:-1], Z_BINS[1:], strict=True):
    m = ok & (z >= lo) & (z < hi)
    if m.sum() > 100:
        bz, az = slope(log_f[m], d[m])
        say(f"z {lo:.1f}-{hi:.1f}: n {m.sum():6d}, slope {bz:+.3f}, median log f "
            f"{np.median(log_f[m]):.3f}, median offset {np.median(d[m]):+.3f}")  # fmt: skip
say("binned medians (log f bin: n, median offset)")
for lo, hi in zip(F_BINS[:-1], F_BINS[1:], strict=True):
    m = ok & (log_f >= lo) & (log_f < hi)
    if m.sum() > 50:
        say(f"  {lo:.1f}-{hi:.1f}: {m.sum():6d}, {np.median(d[m]):+.3f}")
if abs(b + 1) < TOL:
    kind = "fibre"
elif abs(b) < TOL:
    kind = "total"
else:
    kind = "unresolved"
say(f"verdict (|slope + 1| or |slope| < {TOL}): Li+26 M is {kind}")

# %% 3. case 2 on Li+26's footing
k = int(np.flatnonzero(common == TID)[0]) if TID in common else None
assert k is not None, "case-2 target not in the matched sample"
zt = float(fs_z[i_fs][k])
f_t = float(10 ** log_f[k])
dl = 2 * np.log10((LI_COSMO.luminosity_distance(zt) / WMAP9.luminosity_distance(zt)).to(u.one))
li_t = float(np.log10(li_m[i_li][k]))
say(f"\n## 2. {TID}, z {zt:.5f}")
say(f"Li+26 log M {li_t:.3f}; its aperture factor f {f_t:.3f} (log {np.log10(f_t):+.3f}; g "
    f"{f_g[k]:.3f}, r {f_r[k]:.3f}); FastSpecFit LOGMSTAR {fs_m[i_fs][k]:.3f}")  # fmt: skip
say(f"ours (WMAP9, Kroupa) to Li+26 cosmology {dl:+.4f} dex, to Chabrier {KROUPA_TO_CHABRIER[0]:+.3f} "
    f"to {KROUPA_TO_CHABRIER[1]:+.3f} dex")  # fmt: skip
add = np.log10(f_t) if kind == "total" else 0.0
say(f"comparison as {kind} mass (ours {'plus log f' if kind == 'total' else 'unscaled'}):")
for run, label in RUNS.items():
    dr = np.load(DRAWS / f"draws_{run}.npz")
    fm = np.load(DRAWS / f"fsps_{run}.npz")
    surv = dr["post_logmass_formed"] + np.log10(fm["post_mfrac"])
    formed = dr["post_logmass_formed"]
    for name, v in (("surviving", surv), ("formed", formed)):
        q = np.percentile(v, [16, 50, 84])
        lo, hi = (q[1] + dl + add + c for c in KROUPA_TO_CHABRIER)
        say(f"  {label:28s} {name:9s} {q[1]:.3f} (-{q[1] - q[0]:.3f} +{q[2] - q[1]:.3f}) -> "
            f"{hi:.3f} to {lo:.3f}; minus Li+26 {hi - li_t:+.3f} to {lo - li_t:+.3f}")  # fmt: skip

(OUT / "mass_compare.txt").write_text("\n".join(lines) + "\n")
print(f"wrote {OUT / 'mass_compare.txt'}")
