"""Whether moving the model distance from WMAP9 to Planck18 only shifts log M.

QUESTION: with lumdist set to the Planck18 distance (sps/config.py), does every model spectrum equal
the WMAP9 one at log M raised by 2 log10(D_L Planck18 / D_L WMAP9), with no other change?
HYPOTHESIS: registered before the run. Prospector scales the spectrum by mass / D_L^2 and no prior
depends on log M, so the spectra agree to 1e-10 and the log priors are equal; then existing posteriors
move to Planck18 by adding that shift to log M.
INPUTS: build_continuum_model and build_full_cue_model; local python-FSPS; prior draws (seed 0).
SEED: 0.
COMMAND: ``uv run --no-sync python experiments/2026-11-29_planck18_lumdist/analysis.py``.
RESULT: 2026-11-29. Continuum spectra agree to 6e-14 and Cue spectra to 2e-7, the float32 floor of
Cue's JAX emulator; log priors are equal wherever the shifted log M stays inside 7-12. The first run
used one 1e-10 tolerance and compared priors at every draw; the Cue tolerance and the edge rule were
added after it, for these two reasons.
FIGURES: none. Tables in results/2026-11-29_planck18_lumdist/lumdist_check.txt.
Assumptions: the case redshifts stand for all; the Cue check uses the case-1 full model layout.
"""

# %%
import copy
import warnings
from pathlib import Path

import jax
import numpy as np
from astropy.cosmology import WMAP9, Planck18
from prospect.models.sedmodel import HyperSpecModel
from prospect.observation import Spectrum
from prospect.sources import FastStepBasis, NebStepBasis

from hubersed.paths import PATHS
from hubersed.sps.config import build_continuum_model, build_full_cue_model

HERE = Path(__file__).resolve().parent
OUT = PATHS["RESULTS"] / HERE.name
REDSHIFTS = (0.02532, 0.32763)  # cases 1 and 2
N_DRAWS = 5
TOL = {"continuum": 1e-10, "full Cue": 1e-6}  # Cue runs in float32 (eps 1.2e-7)
WAVE = np.arange(3600.0, 9824.0, 0.8)

OUT.mkdir(parents=True, exist_ok=True)
lines = []


def say(text):
    """Print ``text`` and keep it for the output file."""
    print(text)
    lines.append(text)


def wmap9(template):
    """Return a model from ``template`` without lumdist, so Prospector uses its WMAP9 distance."""
    t = copy.deepcopy(template)
    del t["lumdist"]
    return HyperSpecModel(t)


def compare(name, model_p, model_w, z, sps, obs, rng):
    """Check spectra and log priors of ``model_p`` at log M + shift against ``model_w``."""
    shift = 2 * np.log10(Planck18.luminosity_distance(z) / WMAP9.luminosity_distance(z)).value
    assert model_p.theta_labels() == model_w.theta_labels(), "free parameters differ"
    i = model_p.theta_labels().index("logmass")
    lo, hi = model_p.config_dict["logmass"]["prior"].range
    worst, dprior, edge = 0.0, 0.0, []
    for _ in range(N_DRAWS):
        theta_w = model_w.prior_transform(rng.uniform(size=model_w.ndim))
        theta_p = theta_w.copy()
        theta_p[i] += shift
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s_w = np.asarray(model_w.predict(theta_w, observations=[obs], sps=sps)[0][0], float)
            s_p = np.asarray(model_p.predict(theta_p, observations=[obs], sps=sps)[0][0], float)
        good = s_w != 0
        worst = max(worst, float(np.max(np.abs(s_p[good] / s_w[good] - 1))))
        if lo <= theta_p[i] <= hi:
            dprior = max(
                dprior, abs(model_p.prior_product(theta_p) - model_w.prior_product(theta_w))
            )
        else:
            edge.append(round(float(theta_w[i]), 4))
    d_l = float(np.atleast_1d(model_p.params["lumdist"])[0])
    say(f"{name}, z {z}: lumdist {d_l:.3f} Mpc (Planck18 {Planck18.luminosity_distance(z).value:.3f}, "
        f"WMAP9 {WMAP9.luminosity_distance(z).value:.3f}); shift {shift:+.4f} dex; "
        f"max |S_P18 / S_WMAP9 - 1| {worst:.1e} (tolerance {TOL[name]:g}); max |d ln prior| "
        f"{dprior:.1e}; draws whose shifted log M leaves {lo:g}-{hi:g}: {edge}")  # fmt: skip
    return worst < TOL[name] and dprior < 1e-10


# %% models, prior check and spectra
say(f"JAX x64 {jax.config.jax_enable_x64}, float32 eps {np.finfo(np.float32).eps:.1e}")
rng = np.random.default_rng(0)
sps = FastStepBasis(zcontinuous=1)
neb_sps = NebStepBasis()  # Cue nebular emission, as the emission-line fits use
obs = Spectrum(
    wavelength=WAVE,
    flux=np.ones_like(WAVE),
    uncertainty=np.ones_like(WAVE),
    mask=np.ones(WAVE.shape, bool),
)
ok = []
for z in REDSHIFTS:
    cont, template = build_continuum_model(z)
    deps = {k: v["depends_on"].__name__ for k, v in template.items() if "depends_on" in v}
    say(f"z {z}: parameters with depends_on {deps}")
    say(
        "  free priors: "
        + "; ".join(f"{k} {cont.config_dict[k]['prior']}" for k in cont.free_params)
    )
    ok.append(compare("continuum", cont, wmap9(template), z, sps, obs, rng))
    theta0 = cont.theta.copy()
    full, full_t = build_full_cue_model(template, theta0, cont)
    ok.append(compare("full Cue", full, wmap9(full_t), z, neb_sps, obs, rng))
say(f"verdict: {'shift is exact to precision' if all(ok) else 'not exact'}")
(OUT / "lumdist_check.txt").write_text("\n".join(lines) + "\n")
print(f"wrote {OUT / 'lumdist_check.txt'}")
