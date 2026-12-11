"""Reconstruct the 310 baseline outliers with the five spender autoencoders, by census class.

QUESTION: do artifact classes reconstruct worse than physical ones and than matched non-outliers?
HYPOTHESIS: none registered.
INPUTS: 2026-11-24_outlier_census/collect.tsv; data/checkpoints; desi_sv3_bright_v1; parent_bgs.npz;
data/dataset_z_snr.npz; results/noised_cue_meanzero_wide_flow (flows, thresholds, saved log p).
SEED: 0 (order in which the outliers draw their controls).
COMMAND: ``uv run python experiments/2026-12-10_outlier310_recon/analysis.py``.
RESULT: 2026-12-10, recon.txt. Artifacts are not worse than physical: 6latent all-pixel median
1.16 (45% above control p95) vs 1.50 (86%), controls 1.02. star, bad_data worse; bad_sky, fibre not.
FIGURES: results/2026-12-10_outlier310_recon/<cls>/<NNN>_<TARGETID>.png; recon.txt.
Assumptions: w is the true inverse variance; controls pass all five flows; z and log S/N scaled over
the pool; for the cont encoders only the cont pixel set is a fit.
"""

# %%
import importlib.util

import matplotlib.pyplot as plt
import numpy as np
import torch
from astropy.table import Table, join, vstack
from scipy.spatial import cKDTree
from spender import load_model
from spender.data.desi import DESI
from spender.instrument import get_emission_mask

from hubersed.io.desi import DATASET
from hubersed.io.parquet import read_columns
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

RES, DATA = PATHS["RESULTS"], PATHS["DATA"]
OUT = RES / "2026-12-10_outlier310_recon"
FLOWS = RES / "noised_cue_meanzero_wide_flow"
RESCORE = PATHS["ROOT"] / "experiments" / "2026-11-20_bgs_rescore" / "rescore.py"
CKPT = {  # as experiments/2026-11-20_bgs_rescore/rescore.py
    "6latent": "spender_asc_run_6latent_zmax.pt",
    "10latent": "spender_asc_run_10latent_zmax.pt",
    "15latent": "spender_asc_run_15latent_zmax.pt",
    "cont10latent": "spender_desi_cont_10latent_zmax.pt",
    "cont15latent": "spender_desi_cont_15latent_zmax.pt",
}
TAGS = tuple(CKPT)
ARTIFACT = ("bad_data", "bad_sky", "star", "fibre")  # as 2026-11-24_outlier_census/collect.py
PHYSICAL = ("agn", "composite", "emission_line", "psb", "quiescent", "transient")
SETS = ("all", "cont")
N_CTRL = 5
K_NEAR = 100  # nearest pool members checked per outlier
WAVE = DESI._wave_obs.numpy()
OUT.mkdir(parents=True, exist_ok=True)

_spec = importlib.util.spec_from_file_location("rescore", RESCORE)
rescore = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rescore)

# %% outliers, control pool (BGS parent minus the 310, S/N > 0), models and saved flow log p
zs = np.load(DATA / "dataset_z_snr.npz")
zs = Table({"target_id": zs["tid"], "z": zs["z"].astype(float), "snr": zs["snr"].astype(float)})
cen = Table.read(
    RES / "2026-11-24_outlier_census" / "collect.tsv", format="ascii.tab", converters={"nn": str}
)
assert len(cen) == 310 and (cen["nn"].astype(int) == np.arange(1, 311)).all()
assert np.isin(cen["cls"], ARTIFACT + PHYSICAL).all()
cen = join(cen["nn", "target_id", "cls"], zs)
cen.sort("nn")
assert len(cen) == 310
o_tid, o_z, o_snr = (np.asarray(cen[c]) for c in ("target_id", "z", "snr"))
assert np.isfinite(np.r_[o_z, o_snr]).all()
parent = np.load(RES / "2026-11-20_bgs_parent_selection" / "parent_bgs.npz")["targetid"]
pool = join(Table({"target_id": np.setdiff1d(parent.astype(np.int64), o_tid)}), zs)
pool = pool[pool["snr"] > 0]
p_tid, p_z, p_snr = (np.asarray(pool[c]) for c in ("target_id", "z", "snr"))

models, saved, thr = {}, {}, []
for tag, ckpt in CKPT.items():
    path = str(DATA / "checkpoints" / ckpt)
    models[tag] = load_model(path, DESI(), map_location="cpu", weights_only=False).float().eval()
    d = torch.load(
        FLOWS / f"desi_outliers_flow_nsf_{tag}_snr3.pt", map_location="cpu", weights_only=False
    )
    tid = np.asarray(d["desi_target_ids"], np.int64).tolist()
    saved[tag] = dict(zip(tid, np.asarray(d["log_p_desi"], float).tolist(), strict=True))
    thr.append(float(d["threshold"]))
thr = np.array(thr)

# %% controls: nearest in (z, log10 S/N) scaled to unit variance, non-outliers under all five flows
x_pool = np.column_stack([p_z, np.log10(p_snr)])
scale = x_pool.std(axis=0)
q_out = np.column_stack([o_z, np.log10(o_snr)]) / scale
near = cKDTree(x_pool / scale).query(q_out, k=K_NEAR)[1]
cand = np.unique(near)
p_lp = np.full((len(TAGS), p_tid.size), np.nan)
for a, tag in enumerate(TAGS):  # saved log p where there is one, the rest scored with rescore.py
    have = np.array([t in saved[tag] for t in p_tid[cand].tolist()])
    p_lp[a, cand[have]] = [saved[tag][t] for t in p_tid[cand[have]].tolist()]
    lp, t_, _ = rescore.flow_logp(tag, rescore.latents(tag, p_tid[cand[~have]], models)[0])
    assert t_ == thr[a]
    p_lp[a, cand[~have]] = lp
ok = np.zeros(p_tid.size, bool)
ok[cand] = (p_lp[:, cand] > thr[:, None]).all(axis=0)
used, ctrl = set(), np.full((310, N_CTRL), -1)
for i in np.random.default_rng(0).permutation(310):
    picks = [j for j in near[i] if ok[j] and j not in used][:N_CTRL]
    assert len(picks) == N_CTRL, f"outlier {i} has too few controls among its {K_NEAR} nearest"
    ctrl[i] = picks
    used.update(picks)
c_idx = ctrl.ravel()
c_tid, c_z, c_snr, c_lp = p_tid[c_idx], p_z[c_idx], p_snr[c_idx], p_lp[:, c_idx]
assert np.unique(c_tid).size == c_tid.size and (c_lp > thr[:, None]).all()

# %% spectra, S/N column and z checks
tids = np.concatenate([o_tid, c_tid])
got = read_columns(DATASET, ["spec", "w", "z", "target_id"], target_id=tids)
at = np.argsort(got["target_id"])
at = at[np.searchsorted(got["target_id"], tids, sorter=at)]
assert np.array_equal(got["target_id"][at], tids), "TARGETID missing from the dataset"
spec, w, z = (got[c][at] for c in ("spec", "w", "z"))
snr_med = np.array(
    [np.median(s[ww > 0] * np.sqrt(ww[ww > 0])) for s, ww in zip(spec, w, strict=True)]
)
assert np.allclose(snr_med, np.r_[o_snr, c_snr], rtol=1e-6) and np.allclose(z, np.r_[o_z, c_z])
line = get_emission_mask(DESI._wave_obs, torch.from_numpy(z.astype(np.float64))).numpy()

# %% reconstruct (spender _forward with normalize=False, as its training loss) and chi2 per pixel set
recon, stats, loss = {}, {}, {}
good = w > 0
for tag in TAGS:
    yhat, valid, lo = [], [], []
    with torch.no_grad():
        for b in range(0, len(spec), 256):
            y, ww, zz = (torch.from_numpy(x[b : b + 256]) for x in (spec, w, z))
            _, _, y_, v = models[tag]._forward(y, z=zz)
            yhat.append(y_.numpy())
            valid.append(v.numpy())
            lo.append(models[tag].loss(y, ww, z=zz, individual=True).numpy())
    yhat, valid, loss[tag] = (np.concatenate(x) for x in (yhat, valid, lo))
    recon[tag] = (yhat[:310], valid[:310])
    r2 = w.astype(np.float64) * (spec.astype(np.float64) - yhat) ** 2
    use = good & valid
    assert np.allclose(np.where(use, r2, 0.0).sum(1), 2 * WAVE.size * loss[tag], rtol=1e-6)
    stats[tag] = {}
    for name, sel in zip(SETS, (use, use & ~line), strict=True):
        n = sel.sum(1)
        stats[tag][name] = np.where(n > 0, np.where(sel, r2, 0.0).sum(1) / np.maximum(n, 1), np.nan)

# %% reduced chi2 by class: median, p16, p84 and fraction above the control p95
cls_all = np.r_[np.asarray(cen["cls"]), ["control"] * c_tid.size]
kind = np.where(np.isin(cls_all, ARTIFACT), "artifact", "physical")
rows = []
for tag in TAGS:
    for s in SETS:
        rc = stats[tag][s]
        above = rc > np.nanpercentile(rc[310:], 95)
        t = Table({"encoder": [tag] * rc.size, "set": [s] * rc.size, "class": cls_all, "rchi2": rc})
        t["above"] = above
        rows += [t, t[:310].copy()]
        rows[-1]["class"] = kind[:310]
t = vstack(rows)
g = t[np.isfinite(t["rchi2"])].group_by(["encoder", "set", "class"])
summary = g.groups.keys.copy()
summary["N"] = np.diff(g.groups.indices)
for name, q in (("median", 50), ("p16", 16), ("p84", 84)):
    summary[name] = g["rchi2"].groups.aggregate(lambda x, q=q: np.percentile(x, q))
summary["f>c95"] = g["above"].groups.aggregate(np.mean)
for c in ("median", "p16", "p84", "f>c95"):
    summary[c].format = ".3f"
summary.write(OUT / "recon.txt", format="ascii.fixed_width_two_line", overwrite=True)

# %% figures
use_apj_style()
rest_all = WAVE[None, :] / (1 + z[:310, None])
for i in range(310):
    nn, t, cls = cen["nn"][i], o_tid[i], cen["cls"][i]
    good = w[i] > 0
    rest = rest_all[i]
    fig, axes = plt.subplots(
        1 + len(TAGS), 1, figsize=(18, 11), sharex=True,
        gridspec_kw={"height_ratios": [3] + [1] * len(TAGS), "hspace": 0},
    )  # fmt: skip
    ax = axes[0]
    ax.plot(rest[good], spec[i, good], color="0.6", lw=0.5)
    for a, tag in enumerate(TAGS):
        yhat, valid = recon[tag][0][i], recon[tag][1][i]
        ax.plot(rest[valid], yhat[valid], color=f"C{a}", lw=0.6, label=tag)
        sel = good & valid
        chi = (spec[i, sel] - yhat[sel]) * np.sqrt(w[i, sel])
        cx = axes[1 + a]
        cx.plot(rest[sel], chi, color=f"C{a}", lw=0.4)
        for y in (-2, 2):
            cx.axhline(y, color="k", ls="--", lw=0.6)
        cx.set_ylim(-5, 5)
        cx.set_ylabel(rf"$\chi$ {tag}", fontsize=9)
    ax.legend(loc="upper right", ncol=len(TAGS))
    ax.set_ylabel(r"normalized $f_\lambda$", fontsize=11)
    title = f"{nn}   {t}   {cls}   z {z[i]:.3f}"
    ax.set_title(title.replace("_", r"\_") if plt.rcParams["text.usetex"] else title, fontsize=12)
    axes[-1].set_xlabel(r"rest wavelength [\AA]", fontsize=11)
    (OUT / cls).mkdir(exist_ok=True)
    fig.savefig(OUT / cls / f"{nn}_{t}.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
