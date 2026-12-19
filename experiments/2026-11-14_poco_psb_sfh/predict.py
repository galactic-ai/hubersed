"""Save the max-likelihood spectrum and the log evidence of each finished fit of fit.py.

For the Cue models sp_cont is the same spectrum without nebular emission.
COMMAND: with the C3K ER python-fsps build of fit.py, ``.venv/bin/python
experiments/2026-11-14_poco_psb_sfh/predict.py --cache <ssp_cache.npz>``.
OUTPUT: results/2026-11-14_poco_psb_sfh/<TARGETID>/<model>/maxl.npz.
"""

import argparse

import dill
import numpy as np
import pocomc as pc
from fit import MODELS, OUT, build, load_data
from prospect.fitting import lnprobfn

from hubersed.mocks import seds
from hubersed.sps.parameter_file import WAVE_OBS
from hubersed.sps.ssp_cache import load_ssp_cache

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--cache", required=True, help="SSP cache npz of this FSPS build")
args = p.parse_args()
sp = seds._ssp_population()
load_ssp_cache(sp, args.cache, free_speclib=True)

for path in sorted(OUT.glob("*/*/pmc_final.state")):
    tid, name = int(path.parts[-3]), path.parts[-2]
    if name not in MODELS:
        continue
    sampler = pc.Sampler.__new__(pc.Sampler)
    sampler.__dict__.update(dill.loads(path.read_bytes()))
    logz, logz_err = sampler.evidence()
    cube, _, lnlike, _ = sampler.posterior()
    best = int(np.argmax(lnlike))
    observations, model, sps = build(tid, name)
    theta = model.prior_transform(cube[best])
    lnl = float(lnprobfn(theta, model=model, observations=observations, sps=sps, nested=True))
    assert abs(lnl - lnlike[best]) < 1e-4, "the best lnlike does not reproduce"
    extra = {}
    sp_best = np.asarray(model.predict(theta, observations, sps=sps)[0][0], float)
    if "C" in name:
        model.params["add_neb_emission"] = np.array([False])
        extra["sp_cont"] = np.asarray(model.predict(theta, observations, sps=sps)[0][0], float)
        model.params["add_neb_emission"] = np.array([True])
    z, flux, unc, good, _ = load_data(tid, name)
    np.savez(path.with_name("maxl.npz"), wave=WAVE_OBS, z=z, flux=flux, unc=unc, good=good,
             labels=np.array(model.theta_labels()), best=theta, sp_best=sp_best, lnlike=lnl,
             logz=logz, logz_err=logz_err, **extra)  # fmt: skip
    print(f"{tid} {name}: ln L {lnl:.3f}, log Z {logz:.3f} +- {logz_err:.3f}", flush=True)
