"""Log p of DESI under the outlier flows, with and without a Milky Way dust correction.

QUESTION: do the log p of DESI and its outliers change when the spectra are corrected for Milky Way
dust? The mocks have none, so the flows and the calibration stay as they are.
HYPOTHESIS: little changes, since the share of outliers does not follow E(B-V).
INPUTS: datasets/desi_sv3_bright_v1, the June and Cue-mask encoders, EBV of FastSpecFit v4.0, sample.npz
of 2026-12-12_factorized_outlier_flows, and the flows, latents.npz and scores.npz of each run in RUNS.
SEED: none.
COMMAND: ``uv run python experiments/2026-12-16_train_cue_mask_spender/mw_dust.py``.
RESULT: 2026-12-18, little changes. The median log p moves by -0.85, -0.29 and -0.68 (RUNS order) and the
outliers go from 2,190 to 2,361 (29 drop out, 200 new), 73 to 81 (2, 10) and 29 to 30 (0, 1).
Assumptions: the encoders, trained on uncorrected DESI spectra, also hold for corrected ones.
FIGURES: results/2026-12-16_train_cue_mask_spender/mw_dust/logp.png.
"""

from itertools import chain

import matplotlib.pyplot as plt
import numpy as np
import torch
from astropy.io import fits
from desiutil.dust import dust_transmission
from spender import load_model
from spender.data import desi

from hubersed.detect.outlier_flows import SEEDS, SETS, _score_one
from hubersed.paths import PATHS
from hubersed.plotting.spectra import LADDER_COLOURS
from hubersed.plotting.style import use_apj_style

R = PATHS["RESULTS"]
OUT = R / "2026-12-16_train_cue_mask_spender" / "mw_dust"
RUNS = {  # flows and the encoders of their latents
    "baseline": (R / "2026-12-13_both_pairs_outlier_list", ""),
    "current_ubersed": (OUT.parent / "current_ubersed", ""),
    "cue_ubersed": (OUT.parent / "cue_ubersed", "cue_"),
}
OUT.mkdir(exist_ok=True)

# %% Encode each spectrum as observed and corrected, normalized as spender does.
if not (OUT / "latents.npz").exists():
    vac = PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits"
    meta = fits.getdata(vac, "METADATA")
    sample = np.load(R / "2026-12-12_factorized_outlier_flows" / "sample.npz")["target_id"]
    ebv_of = dict(zip(meta["TARGETID"].tolist(), meta["EBV"].tolist(), strict=True))
    inst = desi.DESI()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps")
    models = {}
    for enc in ("", "cue_"):
        for s in SETS:
            stem = "spender_desi_cont_" if s.startswith("cont") else "spender_asc_run_"
            path = (
                PATHS["DATA"] / "checkpoints" / f"{stem}{enc}{s.removeprefix('cont')}latent_zmax.pt"
            )
            model = load_model(str(path), inst, map_location="cpu", weights_only=False, mmap=True)
            models[enc + s] = model.float().to(device).eval()
    wave = inst._wave_obs
    unit = torch.from_numpy(
        dust_transmission(wave.numpy(), 1.0)
    )  # the extinction scales with E(B-V)
    out = {}
    loaders = (
        inst.get_data_loader(
            str(PATHS["DATA"] / "datasets" / "desi_sv3_bright_v1"),
            which=split,
            columns=("spec", "w", "z", "target_id"),
            batch_size=256,
        )
        for split in ("train", "validation", "test")
    )
    for i, batch in enumerate(chain.from_iterable(loaders)):
        keep = torch.from_numpy(np.isin(batch[3].numpy(), sample))
        spec, w, z, tid = (x[keep] for x in batch)
        ebv = torch.tensor([ebv_of[t] for t in tid.tolist()], dtype=torch.float64)
        rest = wave / (1 + z.reshape(-1, 1))
        window = (w > 0) & (rest > 5300) & (rest < 5850)
        new = spec / unit ** ebv[:, None]
        new /= torch.where(window, new, torch.nan).nanmedian(1, keepdim=True).values
        rows = {"target_id": tid.numpy(), "ebv": ebv.numpy()}
        with torch.no_grad():
            for version, x in (("before", spec), ("after", new)):
                x = x.float().to(device)
                rows |= {f"{k}_{version}": m.encode(x).cpu().numpy() for k, m in models.items()}
        if device.type == "mps":
            torch.mps.empty_cache()
        if i % 50 == 0:
            print(f"{sum(map(len, out.get('ebv', []))):,} of {len(sample):,} encoded", flush=True)
        for k, v in rows.items():
            out.setdefault(k, []).append(v)
    out = {k: np.concatenate(v) for k, v in out.items()}
    order = np.argsort(out["target_id"])
    assert np.array_equal(out["target_id"][order], np.sort(sample))
    np.savez(OUT / "latents.npz", **{k: v[order] for k, v in out.items()})

# %% Score both versions with the flows, on the latent scale each run was trained with.
if not (OUT / "logp.npz").exists():
    new = np.load(OUT / "latents.npz")
    logp = {k: new[k] for k in ("target_id", "ebv")}
    for run, (folder, enc) in RUNS.items():
        old = np.load(folder / "latents.npz")
        rows = np.searchsorted(old["desi_tid"], new["target_id"])
        assert np.array_equal(old["desi_tid"][rows], new["target_id"])
        for version in ("before", "after"):
            lat = {}
            for s in SETS:
                x, y = new[f"{enc}{s}_before"].astype(float), old[f"desi_{s}"][rows].astype(float)
                scaled = (new[f"{enc}{s}_{version}"] - x.mean(0)) / x.std(0) * y.std(0) + y.mean(0)
                lat[f"desi_{s}"] = scaled.astype(np.float32)
            logp[f"{run}_{version}"] = -sum(
                np.mean([_score_one(folder, s, seed, lat, "desi") for seed in SEEDS], 0)
                for s in SETS
            )
    np.savez(OUT / "logp.npz", **logp)

# %% Histograms of log p. Outliers are below the 0.1th percentile of the mocks.
p = np.load(OUT / "logp.npz")
use_apj_style()
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.7), layout="constrained")
for ax, (run, (folder, _)) in zip(axes, RUNS.items(), strict=True):
    sc = np.load(folder / "scores.npz")
    stored = -sum(sc[f"desi_{s}"].mean(0) for s in SETS)[np.isin(sc["desi_tid"], p["target_id"])]
    mocks = -sum(sc[f"mock_{s}"].mean(0) for s in SETS)[sc["mock_part"] == 2]
    cut = np.percentile(mocks, 0.1)
    before, after = p[f"{run}_before"], p[f"{run}_after"]
    a, b = before < cut, after < cut
    print(
        f"{run}: outliers {(stored < cut).sum()} stored, {a.sum()} before, {b.sum()} after; "
        f"{(a & b).sum()} stay, {(a & ~b).sum()} drop out, {(b & ~a).sum()} new; change in log p "
        f"{np.percentile(after - before, [16, 50, 84]).round(2)}; before - stored "
        f"{np.percentile(np.abs(before - stored), [50, 99, 100]).round(3)}"
    )
    bins = np.linspace(min(before.min(), after.min()), max(mocks.max(), before.max()), 120)
    for x, colour, label in (
        (mocks, "0.6", "calibration mocks"),
        (before, "k", "DESI as observed"),
        (after, LADDER_COLOURS[0], "DESI corrected for Milky Way dust"),
    ):
        ax.hist(x, bins, density=True, histtype="step", color=colour, label=label)
    ax.axvline(cut, color="0.3", ls="--")
    ax.set(yscale="log", xlabel=r"$\log p$", title=run.replace("_", r"\_"))
axes[0].set_ylabel("density")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
fig.savefig(OUT / "logp.png")
