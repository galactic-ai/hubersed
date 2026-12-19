"""Save the model spectrum of the max-likelihood pocoMC sample of one finished fit of fit.py.

COMMAND: with the python-fsps build of the step, ``.venv/bin/python
experiments/2026-11-01_poco_repeats/predict.py --tid <TARGETID> --step <step>``. predict.slurm runs
step dr1.
OUTPUT: results/2026-11-01_poco_repeats/<TARGETID>/<step>/<TARGETID>_<step>_maxl.npz, for dr1
<TARGETID>/<TARGETID>_poco_maxl.npz.
"""

import argparse

import fit
import numpy as np
from prospect.fitting import lnprobfn

from hubersed.sps.parameter_file import WAVE_OBS

p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
p.add_argument("--tid", type=int, required=True)
p.add_argument("--step", choices=fit.STEPS, default="dr1")
args = p.parse_args()

cube, _, lnlike, _ = fit.load_run(args.tid, args.step).posterior()
best = int(np.argmax(lnlike))
(obs,), model, sps = fit.build(args.tid, args.step)
theta = model.prior_transform(cube[best])
lnl = float(lnprobfn(theta, model=model, observations=[obs], sps=sps, nested=True))
print(f"stored lnlike {lnlike[best]:.6f}, recomputed {lnl:.6f}")
assert abs(lnl - lnlike[best]) < 1e-4, "the best lnlike does not reproduce"
spec = np.asarray(model.predict(theta, [obs], sps=sps)[0][0], float)
name = "poco" if args.step == "dr1" else args.step
path = fit.run_folder(args.tid, args.step).parent / f"{args.tid}_{name}_maxl.npz"
np.savez(path, wave=WAVE_OBS, z=float(model.params["zred"][0]), flux=obs.flux, unc=obs.uncertainty,
         good=obs.mask, labels=np.array(model.theta_labels()), best=theta, sp_best=spec,
         lnlike=lnl)  # fmt: skip
print(f"wrote {path}")
