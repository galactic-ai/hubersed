"""Band EWs with errors of the emission_line outliers and of every MILES + Cue training mock.

The estimator of 2026-11-14_emline_outlier_coverage/lines.py (hubersed.detect.lines), the same on
both sides. DESI errors come from ivar; the mocks are noiseless. The mock fluxes are maggies, so
f_lambda is flux / wavelength^2 as in lines.py. Also the good-pixel fraction of the Halpha and
[OIII]5007 bands of each DESI spectrum, for the masked_gap subclass of emline.py.
INPUTS: results/2026-12-13_both_pairs_census/rules.tsv (rules.py), data/datasets/desi_sv3_bright_v1,
data/prospector_model/prospector_miles_cue_train_500000_seed1.h5.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_census/ew.py``.
OUTPUT: results/2026-12-13_both_pairs_census/ew.npz.
"""

from pathlib import Path

import h5py
import numpy as np
from astropy.table import Table

from hubersed.detect.lines import BANDS, ew_batch
from hubersed.io.desi import DESI_WAV, load_by_targetid
from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / Path(__file__).resolve().parent.name
MOCKS = PATHS["DATA"] / "prospector_model" / "prospector_miles_cue_train_500000_seed1.h5"

r = Table.read(OUT / "rules.tsv", format="ascii.tab")
tids = np.asarray(r["target_id"][r["rule_class"] == "emission_line"], np.int64)
spec = [load_by_targetid(t) for t in tids]
assert all(s[3] == t for s, t in zip(spec, tids, strict=True))
fl, iv = (np.array([s[i] for s in spec], float) for i in (0, 1))
z = np.array([s[2] for s in spec], float)
rest = DESI_WAV[None, :] / (1 + z[:, None])
err = np.where(iv > 0, 1 / np.sqrt(np.clip(iv, 1e-30, None)), np.nan)
out = {"desi_tid": tids, "desi_z": z}
for k, b in BANDS.items():
    out[f"desi_{k}"], out[f"desi_{k}_err"] = ew_batch(rest, fl, iv > 0, b, err)
for k in ("ha", "oiii"):
    inb = (rest >= BANDS[k][0][0]) & (rest <= BANDS[k][0][1])
    n = inb.sum(1)
    out[f"desi_{k}_good"] = np.where(n > 0, (inb & (iv > 0)).sum(1) / np.maximum(n, 1), np.nan)
print(f"DESI: {tids.size} emission_line outliers measured", flush=True)
del spec, fl, iv, rest, err

with h5py.File(MOCKS, "r") as h:
    wave = h["wavelength"][:].astype(float)
    assert np.allclose(wave, DESI_WAV)
    n, step = h["fluxes"].shape[0], 3 * h["fluxes"].chunks[0]  # whole h5 chunks
    zm = h["priors/redshifts"][:]
    for k in BANDS:
        out[f"mock_{k}"] = np.full(n, np.nan)
    for a in range(0, n, step):
        b = min(a + step, n)
        flam = h["fluxes"][a:b].astype(float) / wave[None, :] ** 2
        restm = wave[None, :] / (1 + zm[a:b, None])
        good = np.isfinite(flam) & (flam > 0)
        for k, bd in BANDS.items():
            out[f"mock_{k}"][a:b] = ew_batch(restm, flam, good, bd)
        if (a // step) % 20 == 0:
            print(f"mocks: {b} of {n}", flush=True)
np.savez(OUT / "ew.npz", **out)
print(f"mocks: {n} measured", flush=True)
