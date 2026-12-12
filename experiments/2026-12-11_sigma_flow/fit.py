"""Encode the BGS-parent log10 sigma spectra and fit a flow p(s | log10 A) to their latents.

Against scripts/train_noise_flow.py (the S/N noise flow): latents of the log10 sigma spender, context
log10 A standardized on the train split instead of raw A, the dataset's hash split instead of a
random 85/15 split, OneCycleLR stepped per batch, and 10 transforms with 128 hidden features
(the scripts/get_outliers_flow.py defaults) instead of 5 and 64. The flow class is the same
(spender NeuralDensityEstimator, MAF). The code is in hubersed.mocks.noise.
COMMAND: ``uv run python experiments/2026-12-11_sigma_flow/fit.py``.
OUTPUT: results/2026-12-11_sigma_flow/latents.npz and flow.pt.
"""

# %%
import numpy as np
import torch

from hubersed.mocks.noise import encode_logsigma, fit_sigma_flow
from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-11_sigma_flow"
OUT.mkdir(parents=True, exist_ok=True)

# %% latents of every parent spectrum, by split
lat = encode_logsigma(
    PATHS["DATA"] / "checkpoints" / "spender_desi_logsigma_10latent.pt",
    PATHS["DATA"] / "datasets" / "desi_bgs_logsigma_v1",
    device="mps",
)
assert lat["target_id"].size == np.unique(lat["target_id"]).size == 250_987
np.savez(OUT / "latents.npz", **lat)

# %% flow on the train split; keep the weights of the epoch with the lowest validation loss
ck = fit_sigma_flow(lat, epochs=600, batch=10_000, hidden=128, transforms=10, seed=0)
torch.save(ck, OUT / "flow.pt")
