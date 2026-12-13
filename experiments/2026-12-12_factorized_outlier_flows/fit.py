"""Fit p(s_cont15) and p(s_15 | s_cont15) on the S/N > 3 sigma mocks (mocks_cue_sigma_v2).

CHANGE: replaces the one unconditional flow per encoder of scripts/get_outliers_flow.py by a
continuum flow and a lines-given-continuum flow, calibrated on held-out mocks for conformal p-values.
COMMAND: ``uv run python experiments/2026-12-12_factorized_outlier_flows/fit.py``.
"""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from hubersed.detect.flow_model import build_flow
from hubersed.io.latents import load_latents
from hubersed.io.parquet import read_columns
from hubersed.paths import PATHS

L = PATHS["DATA"] / "latents"
OUT = PATHS["RESULTS"] / "2026-12-12_factorized_outlier_flows"
OUT.mkdir(parents=True, exist_ok=True)
# the settings of scripts/get_outliers_flow.py, with method nsf and more epochs
SETTINGS = {
    "hidden": 128,
    "n_transforms": 10,
    "num_bins": 10,
    "batch": 4096,
    "lr": 1e-3,
    "epochs": 800,
}
rng = np.random.default_rng(0)


def paired(folder, name):
    """Return the cont15 and 15latent latents of one set, matched by TARGETID, and the TARGETIDs."""
    c, tc, _ = load_latents(L / folder / name.format("cont15"))
    f, tf, _ = load_latents(L / folder / name.format("15"))
    assert np.array_equal(np.sort(tc), np.sort(tf))
    ic, i_f = np.argsort(tc), np.argsort(tf)
    return c[ic], f[i_f], tc[ic]


def train(x, x_stop, context=None, context_stop=None):
    """Train an NSF on x, given context if any, and keep the epoch with the lowest stop-slice loss.

    Adam with a one-cycle learning rate, as scripts/get_outliers_flow.py, for all epochs, on the
    gpu. Returns the best state (on cpu), its epoch and the mean negative log likelihood per epoch
    on the fit and stop sets.
    """
    s = SETTINGS
    dev = torch.device("cuda")
    torch.manual_seed(0)
    flow = build_flow(
        "nsf",
        x.shape[1],
        s["hidden"],
        s["n_transforms"],
        s["num_bins"],
        context_features=None if context is None else context.shape[1],
    ).to(dev)
    x, x_stop = x.to(dev), x_stop.to(dev)
    if context is not None:
        context, context_stop = context.to(dev), context_stop.to(dev)
    opt = torch.optim.Adam(flow.parameters(), lr=s["lr"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=s["lr"], steps_per_epoch=-(-len(x) // s["batch"]), epochs=s["epochs"]
    )
    history, best = {"fit": [], "stop": []}, (np.inf, None, -1)
    for epoch in (bar := tqdm(range(s["epochs"]), unit="epoch")):
        flow.train()
        losses = []
        for b in torch.randperm(len(x), device=dev).split(s["batch"]):
            opt.zero_grad()
            loss = -flow.log_prob(x[b], context=None if context is None else context[b]).mean()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        flow.eval()
        with torch.no_grad():
            stop_loss = -flow.log_prob(x_stop, context=context_stop).mean().item()
        history["fit"].append(float(np.mean(losses)))
        history["stop"].append(stop_loss)
        bar.set_postfix(train=f"{history['fit'][-1]:.3f}", stop=f"{stop_loss:.3f}")
        if stop_loss < best[0]:
            state = {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()}
            best = (stop_loss, state, epoch)
    return {"state": best[1], "best_epoch": best[2], "history": history}


# %% Step 1. Pair the latents and split the mocks: fit (train minus 10%), stop (10% of train),
# calibration (validation + test). Scalers are fit on the fit set only.
mock_c, mock_f, mock_tid = paired(
    "mocks_cue_sigma_v2", "prospector_noise_spec_cue_sigma_{}latent_snr3.h5"
)
desi_c, desi_f, desi_tid = paired("desi_sv3_bright_v1", "spender_spec_{}latent_snr3.h5")
split = {
    s: np.isin(
        mock_tid,
        read_columns(PATHS["DATA"] / "datasets" / "mocks_cue_sigma_v2", ["target_id"], split=s)[
            "target_id"
        ],
    )
    for s in ("train", "validation", "test")
}
assert (sum(split.values()) == 1).all()
train_rows = np.flatnonzero(split["train"])
stop = np.zeros(len(mock_tid), bool)
stop[rng.choice(train_rows, len(train_rows) // 10, replace=False)] = True
fit = split["train"] & ~stop
cal = split["validation"] | split["test"]
scale_c, scale_f = StandardScaler().fit(mock_c[fit]), StandardScaler().fit(mock_f[fit])
print(
    f"mocks fit {fit.sum()}, stop {stop.sum()}, calibration {cal.sum()}; DESI {len(desi_tid)}; "
    f"dims cont15 {mock_c.shape[1]}, 15latent {mock_f.shape[1]}"
)
zc = scale_c.transform(mock_c).astype(np.float32)
zf = scale_f.transform(mock_f).astype(np.float32)
np.savez(
    OUT / "latents.npz",
    cal_tid=mock_tid[cal],
    cal_c=zc[cal],
    cal_f=zf[cal],
    stop_c=zc[stop],
    stop_f=zf[stop],
    desi_tid=desi_tid,
    desi_c=scale_c.transform(desi_c).astype(np.float32),
    desi_f=scale_f.transform(desi_f).astype(np.float32),
)

# %% Step 2. q_c(s_cont15) on the standardised cont15 latents.
xc = torch.from_numpy(zc)
cont = train(xc[fit], xc[stop])
print(f"q_c: best epoch {cont['best_epoch']}, stop NLL {min(cont['history']['stop']):.3f}")

# %% Step 3. q_fc(s_15 | s_cont15) on the standardised 15latent latents, with the standardised
# cont15 latents as context; same settings as q_c.
xf = torch.from_numpy(zf)
lines = train(xf[fit], xf[stop], context=xc[fit], context_stop=xc[stop])
torch.save({"settings": SETTINGS, "cont": cont, "lines": lines}, OUT / "flows.pt")
print(f"q_fc: best epoch {lines['best_epoch']}, stop NLL {min(lines['history']['stop']):.3f}")
