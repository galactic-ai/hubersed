"""Narrow and broad line fluxes of 39627770174637084 at the ML points of paper steps 3 and 4.

QUESTION: do the step-4 broad parts take different shares of the Balmer and forbidden lines, so
that Cue's narrow ratios in step 4 differ from its step-3 ratios, and by how much?
HYPOTHESIS: mechanism 2, the narrow ratios Cue must match change and push gas_logz up.
INPUTS: theta_ml of predict.npz of 2026-11-07 fit step 4 (paper step 3) and 2026-11-25 fit step 9
(paper step 4), models rebuilt with their fit.py build(); data ratios of rmatrix_check.txt.
SEED: none.
COMMAND: from the repository root,
``PYTHONPATH=<C3K_ER fsps site>:experiments/2026-10-15_broadline_free_amplitude SPS_HOME=<fsps>
uv run --no-sync python experiments/2026-11-29_case1_broad_share/analysis.py``.
RESULT: f_b is 0.207 (H), 0.171 ([NII]), 0.143 ([OIII]), 0.111 ([OII]). Step-4 narrow [NII]/Ha
and [OIII]/Hb are +0.019 and +0.034 dex above step 3, while the totals move by 0.001 dex or less.
Assumptions: one ML point per step, fluxes before R', Cue ratios inside each broad ion (end of txt).
FIGURES: none. Tables in results/2026-11-29_case1_broad_share/broad_share.txt.
"""

# %%
import importlib.util
import re
import textwrap

import numpy as np
from prospect.sources.constants import jansky_cgs, lightspeed
from scipy.sparse import csc_matrix

from hubersed.paths import PATHS

TID = 39627770174637084
EXPERIMENTS = PATHS["ROOT"] / "experiments"
FIT = {
    3: (EXPERIMENTS / "2026-11-07_emline_ladder_39627770174637084" / "fit.py", 4),
    4: (EXPERIMENTS / "2026-11-25_emline_masked_broad" / "fit.py", 9),
}  # paper step to (fit.py, fit step)
PREDICT = {
    3: PATHS["RESULTS"]
    / "2026-11-07_emline_ladder_39627770174637084"
    / "step4_dr1_rmatrix_cue_neff1024"
    / "predict.npz",
    4: PATHS["RESULTS"]
    / "2026-11-25_emline_masked_broad"
    / "step9_dr1_masked_broad_neff1024"
    / "predict.npz",
}
DATA_TXT = PATHS["RESULTS"] / "2026-11-28_case1_rmatrix_check" / "rmatrix_check.txt"
OUT = PATHS["RESULTS"] / "2026-11-29_case1_broad_share"
UNIT = 1e-17  # erg/s/cm^2
# Each reported line is a sum of these Cue lines.
LINES = {
    "Halpha": ("Ba-alpha 6563",),
    "Hbeta": ("Ba-beta 4861",),
    "[OIII]5007": ("[O III] 5007",),
    "[NII]6584": ("[N II] 6584",),
    "[OII]3726+29": ("[O II] 3726", "[O II] 3729"),
    "[NeIII]3869": ("[Ne III] 3869",),
    "[SII]6716+31": ("[S II] 6716", "[S II] 6731"),
    "[SIII]9069": ("[S III] 9069",),
    "[ArIII]7135": ("[Ar III] 7135",),
}
RATIOS = {  # keys as in rmatrix_check.txt
    "log [NII]6584/Ha": ("[NII]6584", "Halpha"),
    "log [OIII]5007/Hb": ("[OIII]5007", "Hbeta"),
    "log [OII]/Hb": ("[OII]3726+29", "Hbeta"),
    "log Ha/Hb": ("Halpha", "Hbeta"),
    "log [NeIII]/[OII]": ("[NeIII]3869", "[OII]3726+29"),
}
PARAMS = ("gas_logz", "gas_logu", "gas_lognH", "gas_logno", "gas_logco", "dust2", "dust_ratio",
          "dust_index")  # fmt: skip

OUT.mkdir(parents=True, exist_ok=True)
text = []


def say(line=""):
    """Print a line and keep it for the text file."""
    print(line)
    text.append(line)


def load(name, path):
    """Load the file at ``path`` as module ``name``."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def to_unit(lum):
    """Return line fluxes in maggies Hz, the units of _predict_spec_rmatrix, in UNIT."""
    return lum * 3631 * jansky_cgs / UNIT


def narrow_fluxes(model):
    """Return the Cue line fluxes in maggies Hz, as _predict_spec_rmatrix scales them."""
    a = 1 + float(np.atleast_1d(model._zred)[0])
    return model._eline_lum * model.flux_norm() / a


def broad_fluxes(model, obs, ew_names):
    """Return the broad flux per Cue line, per column and the broad spectrum, as the fit builds them.

    The column templates come from the model's _column_templates and the column fluxes from the
    formula of SpecModel._column_spectrum in the prospect fork.
    """
    rprime, fine, _ = obs.resampled()
    a = 1 + float(np.atleast_1d(model._zred)[0])
    elum = narrow_fluxes(model)
    sigma = float(np.atleast_1d(model.params["sigma_smooth"])[0])
    columns = model._column_templates(fine, elum, sigma)
    per_line = np.zeros(elum.size)
    per_column = {}
    flux = []
    for j, _, _, centre in columns:
        name = model.line_columns[j].name
        ew = float(np.atleast_1d(model.params[ew_names[name]])[0])
        cont = np.interp(centre, obs.wavelength, model._resolved_continuum)
        f = ew * a * cont * lightspeed / centre**2
        idx = model._column_lines[j]
        idx = idx[model._use_eline[idx]]
        per_line[idx] += f * elum[idx] / elum[idx].sum()
        per_column[name] = dict(ew=ew, centre=centre, flux=f, narrow=elum[idx].sum())
        flux.append(f)
    rows = np.concatenate([c[1] for c in columns])
    cols = np.repeat(np.arange(len(columns)), [c[1].size for c in columns])
    templates = csc_matrix((np.concatenate([c[2] for c in columns]), (rows, cols)),
                           shape=(rprime.shape[1], len(columns)))  # fmt: skip
    return per_line, per_column, (rprime @ templates).toarray() @ np.array(flux)


def sum_lines(model, per_line):
    """Return the flux of each LINES entry in UNIT from fluxes per Cue line."""
    names = np.char.strip(np.asarray(model.emline_info["name"]).astype(str))
    out = {}
    for key, parts in LINES.items():
        idx = [int(np.flatnonzero(names == p)[0]) for p in parts]
        out[key] = float(to_unit(per_line[idx].sum()))
    return out


def fitted(model, obs, parts):
    """Return y or n per line of ``parts``, y where the pixel nearest the line is fitted."""
    names = np.char.strip(np.asarray(model.emline_info["name"]).astype(str))
    wave = np.asarray(obs.wavelength)
    out = []
    for p in parts:
        lam = model._ewave_obs[int(np.flatnonzero(names == p)[0])]
        out.append("y" if np.asarray(obs.mask)[np.argmin(np.abs(wave - lam))] else "n")
    return "".join(out)


# %% rebuild each step, predict at theta_ml and read the line fluxes
narrow, broad, theta, inside, checks, columns = {}, {}, {}, {}, [], {}
for step, (path, fit_step) in FIT.items():
    fit = load(f"fit_paper_step{step}", path)
    observations, model, cue = fit.build(fit_step)
    obs = observations[0]
    d = np.load(PREDICT[step])
    assert list(d["labels"]) == model.theta_labels(), "labels differ from the rebuilt model"
    theta[step] = dict(zip(model.theta_labels(), d["theta_ml"], strict=True))
    spec = np.asarray(model.predict(d["theta_ml"], observations, sps=cue)[0][0])
    assert np.allclose(model._speccal, 1.0), "the response is not 1"
    mask = np.asarray(obs.mask, bool)
    unc = np.asarray(obs.uncertainty)
    dev = np.max(np.abs(spec - d["spec_ml"])[mask] / unc[mask])
    checks.append(f"step {step}: max |model - spec_ml| / unc over fitted pixels = {dev:.2e}")
    per_line = narrow_fluxes(model)
    narrow[step] = sum_lines(model, per_line)
    inside[step] = {k: fitted(model, obs, v) for k, v in LINES.items()}
    if step == 4:
        b_line, columns, b_spec = broad_fluxes(model, obs, fit.BROAD_EW)
        broad[step] = sum_lines(model, b_line)
        # the broad spectrum must equal the model at theta_ml minus the model with no broad flux
        zero = d["theta_ml"].copy()
        for name in fit.BROAD_EW.values():
            zero[model.theta_labels().index(name)] = 0.0
        spec0 = np.asarray(model.predict(zero, observations, sps=cue)[0][0])
        dev = np.max(np.abs(spec - spec0 - b_spec)[mask] / unc[mask])
        checks.append(f"step 4: max |broad rebuilt - (model - model at zero EW)| / unc = {dev:.2e}")
        mfit = model
    del observations, model, cue

# %% fluxes and broad fractions
say(f"TARGETID {TID}. Paper step 3 = 2026-11-07 fit step 4, paper step 4 = 2026-11-25 fit step 9.")
say("Model line fluxes at theta_ml in 1e-17 erg/s/cm^2, observed frame, after dust, before R'.")
say("n3, n4 are Cue narrow; b4 is the step-4 broad part; f_b = b4 / (n4 + b4).")
say("fit3, fit4: the pixel nearest each line of the entry is fitted (y) or not (n).")
say(
    f"{'line':14s}{'n3':>10s}{'n4':>10s}{'b4':>10s}{'n4+b4':>10s}{'f_b':>7s}{'fit3':>6s}{'fit4':>6s}"
)
total = {k: narrow[4][k] + broad[4][k] for k in LINES}
for k in LINES:
    fb = broad[4][k] / total[k]
    say(f"{k:14s}{narrow[3][k]:10.2f}{narrow[4][k]:10.2f}{broad[4][k]:10.2f}{total[k]:10.2f}"
        f"{fb:7.3f}{inside[3][k]:>6s}{inside[4][k]:>6s}")  # fmt: skip
say()
say("Step-4 broad columns. EW is the sampled rest-frame EW parameter; centre is the observed")
say("wavelength of the strongest line with eline_vbroad; f_b is the same for every line of an ion.")
say(f"{'column':14s}{'EW A':>8s}{'centre A':>10s}{'broad':>10s}{'narrow':>10s}{'f_b':>7s}")
for name, c in columns.items():
    b, n = to_unit(c["flux"]), to_unit(c["narrow"])
    say(f"{name:14s}{c['ew']:8.2f}{c['centre']:10.2f}{b:10.2f}{n:10.2f}{b / (b + n):7.3f}")
say()

# %% ratios
data = {}
for line in DATA_TXT.read_text().splitlines():
    m = re.match(r"(log \S+)\s+([-+]?\d+\.\d+)\s+(\d+\.\d+)\s", line)
    if m and m.group(1) in RATIOS:
        data[m.group(1)] = (float(m.group(2)), float(m.group(3)))
assert set(data) == set(RATIOS), "a data ratio is missing from rmatrix_check.txt"


def log_ratio(fluxes, pair):
    """Return log10 of the flux ratio of ``pair``."""
    return float(np.log10(fluxes[pair[0]] / fluxes[pair[1]]))


say("Ratios, log10. (a) step-3 Cue narrow (its total), (b) step-4 Cue narrow, (c) step-4")
say(
    "narrow + broad, (d) data integrated ratio and error from rmatrix_check.txt (windows, not fits)."
)
say("(a) and (c) both fit the observed lines; (b) is what Cue alone must give in step 4.")
say(f"{'ratio':20s}{'(a)':>8s}{'(b)':>8s}{'(c)':>8s}{'(d)':>8s}{'err':>7s}"
    f"{'b-a':>8s}{'c-a':>8s}{'b-c':>8s}{'a-d':>8s}{'c-d':>8s}")  # fmt: skip
for key, pair in RATIOS.items():
    ra, rb, rc = log_ratio(narrow[3], pair), log_ratio(narrow[4], pair), log_ratio(total, pair)
    rd, err = data[key]
    say(f"{key:20s}{ra:8.3f}{rb:8.3f}{rc:8.3f}{rd:8.3f}{err:7.3f}"
        f"{rb - ra:+8.3f}{rc - ra:+8.3f}{rb - rc:+8.3f}{ra - rd:+8.3f}{rc - rd:+8.3f}")  # fmt: skip
say()

# %% gas and dust parameters
say("Parameters at theta_ml.")
say(f"{'parameter':12s}{'step 3':>9s}{'step 4':>9s}{'4 - 3':>9s}")
for p in PARAMS:
    say(f"{p:12s}{theta[3][p]:9.3f}{theta[4][p]:9.3f}{theta[4][p] - theta[3][p]:+9.3f}")
for step in (3, 4):
    say(
        f"step {step}: dust1 = dust2 * dust_ratio = {theta[step]['dust2'] * theta[step]['dust_ratio']:.3f}"
    )
say()
say("Checks.")
for c in checks:
    say(c)
say()

# %% assumptions
say("Assumptions that could change the result.")
ASSUMPTIONS = (
    "theta_ml is the highest-lnlike pocoMC sample, one point per step. Posterior spread is not "
    "propagated, and ratios at other draws or at the median could differ.",
    "Fluxes are model line fluxes before R'. R column sums near the lines are 0.83-0.89 "
    "(rmatrix_check.txt), and lines of different width could pass R' differently.",
    "Broad lines keep Cue's ratios inside each ion, so f_b is one number per ion and ratios "
    "within an ion do not change. [NeIII], [SII], [SIII] and [ArIII] have no broad part.",
    "Broad fluxes use the fork's column rule, EW times (1 + z) times the continuum after R' "
    "at the strongest line. The check above compares the rebuilt broad spectrum with the model.",
    "(d) uses straight-line continua, which leave stellar Balmer absorption in the H fluxes, "
    "finite windows and only fitted pixels, so it is not the same quantity as (a)-(c).",
    "Ha/Hb and [OII]/Hb in (a)-(c) include dust1 and dust2 on the Cue lines, which change "
    "between the steps. [NII]/Ha and [OIII]/Hb are nearly free of dust.",
)
for i, a in enumerate(ASSUMPTIONS, start=1):
    say(textwrap.fill(f"{i}. {a}", width=96, subsequent_indent="   "))
(OUT / "broad_share.txt").write_text("\n".join(text) + "\n")
print(f"wrote {OUT / 'broad_share.txt'}")
