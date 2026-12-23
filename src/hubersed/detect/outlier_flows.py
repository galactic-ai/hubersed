"""Flows of the four paired latent sets, five seeds each, and the two cuts of the outlier list.

The continuum sets cont15 and cont10 get a flow q(cont); the full sets 15 and 10 get a flow
q(full | cont) given the paired continuum latents. ``split`` pairs and scales the latents of the
training mocks, calibration mocks and DESI, ``fit`` trains one flow of one set and seed on the gpu
and keeps its best epoch on the stop rows, and ``score`` gives -log q of every row under each flow.
``two_stage`` flags DESI rows, by the continuum flows first and then by the lines given the continuum.
"""

import h5py
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from hubersed.detect.flow_model import build_flow
from hubersed.io.latents import load_latents

SETS = ("cont15", "15", "cont10", "10")
CONTEXT = {"cont15": None, "15": "cont15", "cont10": None, "10": "cont10"}
SETTINGS = {"hidden": 128, "n_transforms": 10, "num_bins": 10, "batch": 4096, "lr": 1e-3}
EPOCHS = 1200
SEEDS = range(5)


def paired(folder, name):
    """Return the four latent sets of one sample, sorted by TARGETID, with z and median S/N.

    The four files ``folder / name.format(set)`` must hold the same TARGETIDs, z and S/N.
    """
    out = {}
    for s in SETS:
        path = folder / name.format(s)
        lat, tid, _ = load_latents(path)
        o = np.argsort(tid)
        with h5py.File(path) as f:
            cov = np.stack([f["zs"][:], f["snr_med"][:]], 1)[o]
        if out:
            assert np.array_equal(out["tid"], tid[o])
            assert np.allclose(out["cov"], cov, equal_nan=True)
        out.update({"tid": tid[o], "cov": cov, s: lat[o]})
    return out


def split(train, cal, desi, outdir):
    """Pair the latents, split the training mocks and scale each set on the fit rows.

    ``train``, ``cal`` and ``desi`` are (folder, name) pairs as ``paired`` takes them. The training
    mocks give fit (90%) and stop (a random 10% that picks the epoch); every calibration mock is
    calibration. Writes latents.npz in ``outdir`` with part 0 fit, 1 stop, 2 calibration.
    """
    train, cal, desi = paired(*train), paired(*cal), paired(*desi)
    mock = {k: np.concatenate([train[k], cal[k]]) for k in train}
    part = np.r_[np.zeros(len(train["tid"])), np.full(len(cal["tid"]), 2)].astype(np.int8)
    part[np.random.default_rng(0).choice(len(train["tid"]), len(train["tid"]) // 10, False)] = 1
    out = {"mock_tid": mock["tid"], "mock_part": part, "mock_cov": mock["cov"]}
    out.update({"desi_tid": desi["tid"], "desi_cov": desi["cov"]})
    for s in SETS:
        scale = StandardScaler().fit(mock[s][part == 0])
        out[f"mock_{s}"] = scale.transform(mock[s]).astype(np.float32)
        out[f"desi_{s}"] = scale.transform(desi[s]).astype(np.float32)
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez(outdir / "latents.npz", **out)
    n = np.bincount(part)
    print(f"mocks fit {n[0]}, stop {n[1]}, calibration {n[2]}; DESI {len(desi['tid'])}")


def _flow(x, ctx, s):
    """Return the NSF of SETTINGS ``s`` for latents ``x`` and context latents ``ctx`` or None."""
    return build_flow(
        "nsf",
        x.shape[1],
        s["hidden"],
        s["n_transforms"],
        s["num_bins"],
        context_features=None if ctx is None else ctx.shape[1],
    )


def fit(outdir, name, seed):
    """Train the flow of one latent set with one seed and keep its best stop-slice epoch.

    NSF, Adam with a one-cycle learning rate, all epochs on the gpu, given the paired continuum set
    as context for 15 and 10. Reads latents.npz and writes flow_<set>_s<seed>.pt in ``outdir``.
    """
    s, dev = SETTINGS, torch.device("cuda")
    torch.manual_seed(seed)
    torch.set_num_threads(4)

    lat = np.load(outdir / "latents.npz")
    part, ctx = lat["mock_part"], CONTEXT[name]
    x, x_stop = (torch.from_numpy(lat[f"mock_{name}"][part == i]).to(dev) for i in (0, 1))
    c = c_stop = None

    if ctx:
        c, c_stop = (torch.from_numpy(lat[f"mock_{ctx}"][part == i]).to(dev) for i in (0, 1))

    flow = _flow(x, c, s).to(dev)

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
    torch.save({**out, "history": history}, outdir / f"flow_{name}_s{seed}.pt")


def _score_one(outdir, name, seed, lat, sample):
    """Return -log q of every row of one sample under the flow of one set and seed."""
    d = torch.load(outdir / f"flow_{name}_s{seed}.pt", weights_only=False)
    ctx = d["context"]
    x = torch.from_numpy(lat[f"{sample}_{name}"])
    c = None if ctx is None else torch.from_numpy(lat[f"{sample}_{ctx}"])
    flow = _flow(x, c, d["settings"])
    flow.load_state_dict(d["state"])
    flow.eval()
    with torch.no_grad():
        return torch.cat(
            [
                -flow.log_prob(x[i : i + 20000], context=None if c is None else c[i : i + 20000])
                for i in range(0, len(x), 20000)
            ]
        ).numpy()


def score(outdir):
    """Score every mock and DESI row with the 20 flows in ``outdir`` and write scores.npz.

    scores.npz holds, per set, the scores of each seed (seed, row) for the mocks and for DESI.
    """
    lat = np.load(outdir / "latents.npz")
    out = {"mock_tid": lat["mock_tid"], "mock_part": lat["mock_part"], "desi_tid": lat["desi_tid"]}
    for name in SETS:
        for sample in ("mock", "desi"):
            out[f"{sample}_{name}"] = np.stack(
                [_score_one(outdir, name, seed, lat, sample) for seed in SEEDS]
            )
    np.savez(outdir / "scores.npz", **out)


def two_stage(scores, keep):
    """Flag DESI rows in two cuts, the continuum flows first and then the lines given the continuum.

    Each cut is the 99.9th percentile of the summed five-seed scores of the calibration mocks. The
    second cut leaves out the mocks and the DESI rows that the first one flags.

    Parameters
    ----------
    scores : mapping
        Arrays of scores.npz.
    keep : numpy.ndarray
        TARGETIDs of the sample.

    Returns
    -------
    dict of str to numpy.ndarray
        TARGETIDs flagged by each cut, ``continuum`` and ``lines``, highest score first.
    """
    cal, row = scores["mock_part"] == 2, np.isin(scores["desi_tid"], keep)
    out = {}
    for name, pair in (("continuum", ("cont10", "cont15")), ("lines", ("10", "15"))):
        mock = sum(scores[f"mock_{s}"].mean(0) for s in pair)
        desi = sum(scores[f"desi_{s}"].mean(0) for s in pair)
        cut = np.percentile(mock[cal], 99.9)
        flagged = np.flatnonzero(row & (desi > cut))
        out[name] = scores["desi_tid"][flagged[np.argsort(-desi[flagged])]]
        cal, row = cal & (mock <= cut), row & (desi <= cut)
    return out
