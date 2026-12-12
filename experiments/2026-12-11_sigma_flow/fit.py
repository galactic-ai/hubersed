"""Encode the BGS-parent log10 sigma spectra and fit a flow p(s | log10 A) to their latents.

Against scripts/train_noise_flow.py (the S/N noise flow): latents of the log10 sigma spender, context
log10 A standardized on the train split instead of raw A, the dataset's hash split instead of a
random 85/15 split, OneCycleLR stepped per batch, and 10 transforms with 128 hidden features
(the scripts/get_outliers_flow.py defaults) instead of 5 and 64. The flow class is the same
(spender NeuralDensityEstimator, MAF).
COMMAND: ``uv run python experiments/2026-12-11_sigma_flow/fit.py``.
OUTPUT: results/2026-12-11_sigma_flow/latents.npz and flow.pt.
"""

# %%
import copy

import numpy as np
import torch
from spender import load_model
from spender.data.desi import DESI
from spender.flow import NeuralDensityEstimator
from tqdm import tqdm

from hubersed.io.parquet import iter_batches
from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-11_sigma_flow"
OUT.mkdir(parents=True, exist_ok=True)
SPLITS = ("train", "validation", "test")

EPOCHS = 600
BATCH = 10_000
HIDDEN = 128
TRANSFORMS = 10


# %% latents of every parent spectrum, by split
path = str(PATHS["DATA"] / "checkpoints" / "spender_desi_logsigma_10latent.pt")
model = load_model(path, DESI(), map_location="cpu", weights_only=False).float().eval().to("mps")
ds = PATHS["DATA"] / "datasets" / "desi_bgs_logsigma_v1"
cols = {k: [] for k in ("target_id", "split", "log10_A", "s")}
with torch.no_grad():
    for split in SPLITS:
        batches = iter_batches(ds, ["spec", "norm", "target_id"], split=split, batch_size=512)
        for b in tqdm(batches, desc=f"encode {split}"):
            cols["s"].append(model.encode(torch.from_numpy(b["spec"]).to("mps")).cpu().numpy())
            cols["log10_A"].append(np.log10(b["norm"]))
            cols["target_id"].append(b["target_id"])
            cols["split"].append(np.full(b["norm"].size, split))
lat = {k: np.concatenate(v) for k, v in cols.items()}
assert lat["target_id"].size == np.unique(lat["target_id"]).size == 250_987
np.savez(OUT / "latents.npz", **lat)

# %% flow on the train split; keep the weights of the epoch with the lowest validation loss
torch.manual_seed(0)
tr, va = lat["split"] == "train", lat["split"] == "validation"
s_mean, s_std = lat["s"][tr].mean(0), lat["s"][tr].std(0)
a_mean, a_std = lat["log10_A"][tr].mean(), lat["log10_A"][tr].std()
s = torch.from_numpy(lat["s"]).float()
c = torch.from_numpy((lat["log10_A"][:, None] - a_mean) / a_std).float()
nde = NeuralDensityEstimator(
    dim=s.shape[1],
    initial_pos={"bounds": [[m, m] for m in s_mean.tolist()], "std": s_std.tolist()},
    hidden_features=HIDDEN,
    num_transforms=TRANSFORMS,
    context_features=1,
)
opt = torch.optim.Adam(nde.parameters(), lr=1e-3)
n_step = int(np.ceil(tr.sum() / BATCH))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, steps_per_epoch=n_step, epochs=EPOCHS)
s_tr, c_tr = s[tr], c[tr]
history = {"train": [], "validation": []}
bar = tqdm(range(EPOCHS), desc="flow")
for _ in bar:
    losses = []
    for idx in torch.split(torch.randperm(len(s_tr)), BATCH):
        opt.zero_grad()
        loss = -nde.log_prob(s_tr[idx], context=c_tr[idx]).mean()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    with torch.no_grad():
        history["validation"].append(-nde.log_prob(s[va], context=c[va]).mean().item())
    history["train"].append(float(np.mean(losses)))
    bar.set_postfix(train=history["train"][-1], validation=history["validation"][-1])
    if history["validation"][-1] == min(history["validation"]):
        best = copy.deepcopy(nde.state_dict())
torch.save(
    {
        "state_dict": best,
        "hidden_features": HIDDEN,
        "num_transforms": TRANSFORMS,
        "s_mean": s_mean,
        "s_std": s_std,
        "log10_A_mean": a_mean,
        "log10_A_std": a_std,
        "history": history,
    },
    OUT / "flow.pt",
)
