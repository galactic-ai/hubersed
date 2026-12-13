"""Fit the flows of both latent pairs, five seeds each, on the S/N > 3 sigma mocks.

CHANGE: from 2026-12-12_factorized_outlier_flows, adds the cont10 pair, q(cont10) and
q(10 | cont10), to the cont15 pair, and fits every flow with five seeds for a seed-mean score.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_outlier_list/fit.py split``, then on a
GPU node ``... fit.py fit <set> <seed>`` for each set in SETS and seed 0 to 4.
"""

import sys

import h5py
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from hubersed.detect.flow_model import build_flow
from hubersed.io.latents import load_latents
from hubersed.io.parquet import read_columns
from hubersed.paths import PATHS

L = PATHS["DATA"] / "latents"
OUT = PATHS["RESULTS"] / "2026-12-13_both_pairs_outlier_list"
SETS = ("cont15", "15", "cont10", "10")
CONTEXT = {"cont15": None, "15": "cont15", "cont10": None, "10": "cont10"}
# the settings of 2026-12-12_factorized_outlier_flows/fit.py
SETTINGS = {"hidden": 128, "n_transforms": 10, "num_bins": 10, "batch": 4096, "lr": 1e-3}
EPOCHS = 800


def paired(folder, name):
    """Return the four latent sets of one sample, sorted by TARGETID, with z and median S/N.

    The four files must hold the same TARGETIDs, z and S/N.
    """
    out = {}
    for s in SETS:
        path = L / folder / name.format(s)
        lat, tid, _ = load_latents(path)
        o = np.argsort(tid)
        with h5py.File(path) as f:
            cov = np.stack([f["zs"][:], f["snr_med"][:]], 1)[o]
        if out:
            assert np.array_equal(out["tid"], tid[o])
            assert np.allclose(out["cov"], cov, equal_nan=True)
        out.update({"tid": tid[o], "cov": cov, s: lat[o]})
    return out


def split():
    """Step 1. Pair the latents, split the mocks as 2026-12-12 and scale each set on the fit rows.

    Splits: fit (train minus a 10% stop slice), stop (picks the epoch) and calibration
    (validation and test). Writes latents.npz with part 0 fit, 1 stop, 2 calibration.
    """
    mock = paired("mocks_cue_sigma_v2", "prospector_noise_spec_cue_sigma_{}latent_snr3.h5")
    desi = paired("desi_sv3_bright_v1", "spender_spec_{}latent_snr3.h5")
    folder = PATHS["DATA"] / "datasets" / "mocks_cue_sigma_v2"
    rows = {
        s: np.isin(mock["tid"], read_columns(folder, ["target_id"], split=s)["target_id"])
        for s in ("train", "validation", "test")
    }
    assert (sum(rows.values()) == 1).all()
    train = np.flatnonzero(rows["train"])
    stop = np.zeros(len(mock["tid"]), bool)
    stop[np.random.default_rng(0).choice(train, len(train) // 10, replace=False)] = True
    part = np.select([rows["train"] & ~stop, stop], [0, 1], 2).astype(np.int8)
    old = np.load(PATHS["RESULTS"] / "2026-12-12_factorized_outlier_flows" / "latents.npz")
    assert np.array_equal(old["cal_tid"], mock["tid"][part == 2]), "split differs from 2026-12-12"
    out = {"mock_tid": mock["tid"], "mock_part": part, "mock_cov": mock["cov"]}
    out.update({"desi_tid": desi["tid"], "desi_cov": desi["cov"]})
    for s in SETS:
        scale = StandardScaler().fit(mock[s][part == 0])
        out[f"mock_{s}"] = scale.transform(mock[s]).astype(np.float32)
        out[f"desi_{s}"] = scale.transform(desi[s]).astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "latents.npz", **out)
    n = np.bincount(part)
    print(f"mocks fit {n[0]}, stop {n[1]}, calibration {n[2]}; DESI {len(desi['tid'])}")


def fit(name, seed):
    """Step 2. Train the flow of one latent set with one seed and keep its best stop-slice epoch.

    The loop of 2026-12-12 train(): NSF, Adam with a one-cycle learning rate, all epochs on the
    gpu, given the paired continuum set as context for 15 and 10. Writes flow_<set>_s<seed>.pt.
    """
    s, dev = SETTINGS, torch.device("cuda")
    torch.manual_seed(seed)
    torch.set_num_threads(4)

    lat = np.load(OUT / "latents.npz")
    part, ctx = lat["mock_part"], CONTEXT[name]
    x, x_stop = (torch.from_numpy(lat[f"mock_{name}"][part == i]).to(dev) for i in (0, 1))
    c = c_stop = None

    if ctx:
        c, c_stop = (torch.from_numpy(lat[f"mock_{ctx}"][part == i]).to(dev) for i in (0, 1))

    flow = build_flow(
        "nsf",
        x.shape[1],
        s["hidden"],
        s["n_transforms"],
        s["num_bins"],
        context_features=None if c is None else c.shape[1],
    ).to(dev)

    opt = torch.optim.Adam(flow.parameters(), lr=s["lr"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=s["lr"], steps_per_epoch=-(-len(x) // s["batch"]), epochs=EPOCHS
    )
    history, best = {"fit": [], "stop": []}, (np.inf, None, -1)

    for epoch in range(EPOCHS):
        flow.train()
        losses = []

        for b in torch.randperm(len(x), device=dev).split(s["batch"]):
            opt.zero_grad()
            loss = -flow.log_prob(x[b], context=None if c is None else c[b]).mean()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())

        flow.eval()

        with torch.no_grad():
            stop_loss = -flow.log_prob(x_stop, context=c_stop).mean().item()

        history["fit"].append(float(np.mean(losses)))
        history["stop"].append(stop_loss)

        if stop_loss < best[0]:
            best = (
                stop_loss,
                {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()},
                epoch,
            )

        if epoch % 20 == 0 or epoch == EPOCHS - 1:
            print(
                f"{name} s{seed} epoch {epoch} stop {stop_loss:.3f} best {best[0]:.3f}@{best[2]}",
                flush=True,
            )

    out = {"settings": s, "context": ctx, "seed": seed, "state": best[1], "best_epoch": best[2]}
    torch.save({**out, "history": history}, OUT / f"flow_{name}_s{seed}.pt")


if __name__ == "__main__":
    if sys.argv[1] == "split":
        split()
    else:
        fit(sys.argv[2], int(sys.argv[3]))
