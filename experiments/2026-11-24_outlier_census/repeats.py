"""Do the census outliers without a repeat state stay outliers in their other DR1 spectra?

QUESTION: for the 45 targets of sample.tsv with a missing repeat state, do their other DR1 coadds
pass their branch's flag rule under the baseline encoders, flows and thresholds?
HYPOTHESIS: none stated before the run.
INPUTS: results/2026-11-24_outlier_census/{sample.tsv, sparcl_spectra.npz}; the latents, encoders,
flows and thresholds of experiments/2026-11-20_bgs_rescore/rescore.py.
SEED: none.
COMMAND: ``uv run python experiments/2026-11-24_outlier_census/repeats.py``.
RESULT: 2026-11-24. Full 20: robust 8, cleared 1, no repeat 11. Cont 29: robust 3, cleared 9,
no repeat 17. SPARCL SV3 bright matches the Parquet log p (|d log p| max 0.0135, cont15).
Assumptions: as 2026-11-10_data_quality_screen/repeats.py, a usable repeat has S/N > 3 and z within
0.01 (1 + z); main coadds are shallower.
FIGURES: none (repeats.txt, repeats.csv).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from spender import load_model
from spender.data.desi import DESI

from hubersed.paths import PATHS

HERE = Path(__file__).resolve().parent
OUT = PATHS["RESULTS"] / "2026-11-24_outlier_census"
BRANCH = {"full": ("6latent", "10latent", "15latent"), "cont": ("cont10latent", "cont15latent")}


def rescore_module():
    """Load rescore.py of 2026-11-20_bgs_rescore."""
    path = HERE.parent / "2026-11-20_bgs_rescore" / "rescore.py"
    spec = importlib.util.spec_from_file_location("bgs_rescore", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prepare(flux, ivar, mask, z):
    """Return spender's normalised spectrum and weights, as DESI.prepare_spectra does."""
    ivar = np.asarray(ivar, float).copy()
    bad = (np.asarray(mask) != 0) | (ivar <= 1e-6)
    ivar[bad] = 0
    spec = torch.from_numpy(np.asarray(flux, float).astype(np.float32))
    w = torch.from_numpy(ivar.astype(np.float32))
    w[DESI._skyline_mask] = 0
    rest = DESI._wave_obs / (1 + torch.tensor(np.float32(z)))
    sel = (w > 0) & (rest > 5300) & (rest < 5850)
    norm = torch.median(spec[sel]) if sel.count_nonzero() > 0 else torch.tensor(0.0)
    if not torch.isfinite(norm):
        norm = torch.tensor(0.0)
    else:
        spec /= norm
    w *= norm**2
    return spec.numpy(), w.numpy()


def main():
    """Score every fetched spectrum and write the repeat state per target and branch."""
    rs = rescore_module()
    df = pd.read_csv(OUT / "sample.tsv", sep="\t", keep_default_na=False)
    need = df[(df["repeat_full"] == "missing") | (df["repeat_cont"] == "missing")]
    targets = need["target_id"].to_numpy(np.int64)

    sp = np.load(OUT / "sparcl_spectra.npz", allow_pickle=True)
    assert np.allclose(sp["wavelength"], DESI._wave_obs.numpy())
    tid = np.asarray(sp["targetid"], np.int64)
    key = [(str(s), str(p)) for s, p in zip(sp["survey"], sp["program"], strict=True)]
    z = np.asarray(sp["redshift"], float)
    spec = np.zeros((len(tid), sp["flux"].shape[1]), np.float32)
    snr = np.zeros(len(tid))
    for i in range(len(tid)):
        spec[i], w = prepare(sp["flux"][i], sp["ivar"][i], sp["mask"][i], z[i])
        s = spec[i] * np.sqrt(w)
        snr[i] = np.median(s[w > 0]) if (w > 0).any() else 0.0
    sv3_rows = [i for i in range(len(tid)) if key[i] == ("sv3", "bright")]
    sv3 = {int(tid[i]): i for i in sv3_rows}
    assert len(sv3) == len(sv3_rows) == len(targets), (len(sv3), len(sv3_rows), len(targets))

    models, flag, ref_flag, lines = {}, {}, {}, []
    for tags in BRANCH.values():
        for tag in tags:
            lat_ref, _ = rs.latents(tag, targets, models)
            lp_ref, thr, _ = rs.flow_logp(tag, lat_ref)
            if tag not in models:
                models[tag] = load_model(
                    str(PATHS["DATA"] / "checkpoints" / rs.CKPT[tag]), DESI(), map_location="cpu",
                    weights_only=False,
                ).float().eval()  # fmt: skip
            with torch.no_grad():
                lp, _, _ = rs.flow_logp(tag, models[tag].encode(torch.from_numpy(spec)).numpy())
            d = np.abs(lp[[sv3[t] for t in targets.tolist()]] - lp_ref)
            lines.append(
                f"{tag}: SPARCL SV3 bright vs Parquet |d log p| median {np.median(d):.4f}, "
                f"max {d.max():.4f}; threshold {thr:.3f}"
            )
            flag[tag] = lp <= thr
            ref_flag[tag] = dict(zip(targets.tolist(), lp_ref <= thr, strict=True))

    rows = []
    for t, br in zip(need["target_id"].tolist(), need["branch"], strict=True):
        for b in ("full", "cont") if br == "both" else (br,):
            assert all(ref_flag[tg][t] for tg in BRANCH[b]), f"{t} not flagged in {b}"
            z0 = z[sv3[t]]
            reps = [i for i in np.where(tid == t)[0] if key[i] != ("sv3", "bright")]
            use = [i for i in reps if snr[i] > 3 and abs(z[i] - z0) <= 0.01 * (1 + z0)]
            hit = [all(flag[tg][i] for tg in BRANCH[b]) for i in use]
            state = (
                "no repeat"
                if not use
                else "robust"
                if all(hit)
                else "cleared"
                if not any(hit)
                else "mixed"
            )
            rows.append({"branch": b, "target_id": t, "n_repeats": len(reps), "n_usable": len(use),
                         "n_flagged": sum(hit), "state": state})  # fmt: skip
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "repeats.csv", index=False)
    lines.append("every target passes its branch rule on its Parquet spectrum")
    for b, g in tab.groupby("branch"):
        lines.append(
            f"{b}: {len(g)} targets, "
            + ", ".join(f"{k} {v}" for k, v in g["state"].value_counts().items())
        )
    text = "\n".join(lines)
    print(text)
    (OUT / "repeats.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
