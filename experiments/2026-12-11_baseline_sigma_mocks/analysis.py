"""Count the baseline mocks kept and dropped by the sigma-noise run, by reason and split.

QUESTION: how many baseline Cue mocks drop out of mocks_cue_sigma_v1, and why?
HYPOTHESIS: about 45-50% dropped, nearly all fainter than the flow's log10 A range.
INPUTS: data/prospector_model/prospector_stochastic_model_seds_cue_500000.h5 (the 310's mocks);
data/datasets/mocks_cue_sigma_v1 (run.slurm); data/checkpoints/desi_logsigma_flow_10x128.pt.
SEED: 42, in scripts/make_prospector_noisy_sed.py.
COMMAND: ``sbatch -A <account> experiments/2026-12-11_baseline_sigma_mocks/run.slurm`` (both steps).
RESULT: 2026-12-11, counts.txt. Kept 255,054 of 500,000 (0.510); 228,534 below the log10 A range
(0.457), 16,412 above (0.033), none failed normalization.
FIGURES: none (results/2026-12-11_baseline_sigma_mocks/counts.txt).
"""

import astropy.units as u
import h5py
import numpy as np
import torch
from astropy.table import Table
from spender.data.dataset import assign_split

from hubersed.conversion import to_flambda
from hubersed.detect.quantities import normalize_spectra
from hubersed.io.parquet import read_columns
from hubersed.paths import PATHS

D = PATHS["DATA"]
OUT = PATHS["RESULTS"] / "2026-12-11_baseline_sigma_mocks"
OUT.mkdir(parents=True, exist_ok=True)
lo, hi = torch.load(D / "checkpoints" / "desi_logsigma_flow_10x128.pt", weights_only=False)[
    "log10_A_range"
]

# %% log10 A of every mock, NaN where the normalization fails, as the script computes it
with h5py.File(D / "prospector_model" / "prospector_stochastic_model_seds_cue_500000.h5") as h:
    wave = torch.tensor(h["wavelength"][:])
    z = h["priors/redshifts"][:]
    log_a = np.full(z.size, np.nan)
    for i in range(0, z.size, 1024):
        flambda = to_flambda(wave.numpy() * u.AA, h["fluxes"][i : i + 1024] * u.mgy).value
        zb = torch.tensor(z[i : i + 1024])
        _, norm, good = normalize_spectra(torch.from_numpy(flambda), zb, wave, inplace=False)
        log_a[i : i + 1024][good.numpy()] = np.log10(norm.numpy()[good.numpy()])

# %% counts by reason and split; the kept set must equal the dataset's target_ids
reason = np.select(
    [np.isnan(log_a), log_a < lo, log_a > hi],
    ["normalization failed", "below range", "above range"],
    "kept",
)
kept = np.sort(read_columns(D / "datasets" / "mocks_cue_sigma_v1", ["target_id"])["target_id"])
assert np.array_equal(kept, np.flatnonzero(reason == "kept"))
split = assign_split(np.arange(z.size))
tab = Table({"reason": np.unique(reason)})
for s in ("train", "validation", "test"):
    tab[s] = [np.sum((reason == r) & (split == s)) for r in tab["reason"]]
tab["all"] = tab["train"] + tab["validation"] + tab["test"]
tab["fraction"] = np.round(tab["all"] / z.size, 4)
tab.write(OUT / "counts.txt", format="ascii.fixed_width_two_line", overwrite=True)
print(tab, f"\nlog10 A range ({lo:.4f}, {hi:.4f})")
