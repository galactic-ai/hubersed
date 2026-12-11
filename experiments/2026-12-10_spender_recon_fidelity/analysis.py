"""Measure how well the five spender encoders reconstruct line and continuum pixels.

QUESTION: how well do the encoders reconstruct test DESI and v2 mocks, and does their split match?
HYPOTHESIS: none registered.
INPUTS: data/checkpoints; test splits of desi_sv3_bright_v1, mocks_cuev2_noised; all_target_ids.npy.
SEED: 0, for the 5,000 test spectra drawn from each dataset.
COMMAND: ``uv run python experiments/2026-12-10_spender_recon_fidelity/analysis.py``.
RESULT: 2026-12-10, fidelity.txt. Training used a chunk-file split; 69.5% of hash test spectra are in
encoder training chunks. Median DESI chi2/N 0.99-1.00 (cont encoders 1.78, line 11.5); mocks 3.8-4.9.
FIGURES: none (fidelity.txt, fidelity.npz).
Assumptions: June runs read DESIchunk1024_0..248 sorted as strings (all_target_ids.npy matched chunk
files 0-7 in order on 2026-12-10); the 6latent split is unknown; mocks are encoded and scored at 7780
pixels; float32 models as rescore.py.
"""

# %%
import numpy as np
import torch
import torch.nn.functional as F
from astropy.table import Table
from spender import load_model
from spender.data.dataset import assign_split
from spender.data.desi import DESI
from spender.instrument import get_emission_mask

from hubersed.io.parquet import read_columns
from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-10_spender_recon_fidelity"
DATASETS = {
    "DESI": PATHS["DATA"] / "datasets" / "desi_sv3_bright_v1",
    "mocks": PATHS["DATA"] / "datasets" / "mocks_cuev2_noised",
}
CKPT = {  # as experiments/2026-11-20_bgs_rescore/rescore.py
    "6latent": "spender_asc_run_6latent_zmax.pt",
    "10latent": "spender_asc_run_10latent_zmax.pt",
    "15latent": "spender_asc_run_15latent_zmax.pt",
    "cont10latent": "spender_desi_cont_10latent_zmax.pt",
    "cont15latent": "spender_desi_cont_15latent_zmax.pt",
}
N_CHUNK, CHUNK = 249, 1024  # DESIchunk1024_0..248; chunk 249 holds 616 spectra under another tag
SETS = ("all", "line", "cont")
OUT.mkdir(parents=True, exist_ok=True)

# %% encoder split (chunk files sorted as strings: first 70% train, next 15% valid, rest test)
# against the dataset's hash split, which holds each split in chunk order
tids = np.load(PATHS["DATA"] / "all_target_ids.npy").astype(np.int64)
assert tids.size == N_CHUNK * CHUNK
rank = np.argsort(np.argsort([f"DESIchunk1024_{k}.pkl" for k in range(N_CHUNK)]))
chunk_split = np.array(["train", "valid", "test"])[
    np.digitize(rank, [int(0.7 * N_CHUNK), int(0.85 * N_CHUNK)])
]
enc_split = chunk_split[np.arange(tids.size) // CHUNK]
hash_split = assign_split(tids)
split = Table({"hash split": ["train", "validation", "test"]})
split["N"] = [(hash_split == s).sum() for s in split["hash split"]]
for s in split["hash split"]:
    t = read_columns(DATASETS["DESI"], ["target_id"], split=s)["target_id"]
    assert np.array_equal(t[: (hash_split == s).sum()], tids[hash_split == s])
for e in ("train", "valid", "test"):
    split[f"in encoder {e}"] = [
        np.mean(enc_split[hash_split == s] == e) for s in split["hash split"]
    ]
    split[f"in encoder {e}"].format = ".3f"

# %% 5,000 random test spectra of each dataset, in file order
sample = {}
for name, ds in DATASETS.items():
    ids = read_columns(ds, ["target_id"], split="test")["target_id"]
    pick = ids[np.sort(np.random.default_rng(0).choice(ids.size, 5000, replace=False))]
    sample[name] = read_columns(ds, ["spec", "w", "z", "target_id"], split="test", target_id=pick)
    assert np.array_equal(sample[name]["target_id"], pick)
    assert np.isfinite(sample[name]["spec"]).all() and np.isfinite(sample[name]["w"]).all()

# %% chi2 per spectrum in all, line and continuum pixels with w > 0 and model coverage, with the
# unscaled reconstruction (normalize=False) as in training; mocks lack the last DESI pixel
res = {}
for tag, ckpt in CKPT.items():
    path = str(PATHS["DATA"] / "checkpoints" / ckpt)
    model = load_model(path, DESI(), map_location="cpu", weights_only=False).float().eval()
    inst = model.encoder.instrument
    n_wave = inst.wave_obs.numel()
    for name, d in sample.items():
        spec, w, z = (torch.from_numpy(d[c]) for c in ("spec", "w", "z"))
        n = spec.shape[1]
        parts = []
        with torch.no_grad():
            for i in range(0, len(z), 128):
                y, wb, zb = spec[i : i + 128], w[i : i + 128], z[i : i + 128]
                _, _, y_, valid = model._forward(y, instrument=inst, z=zb, normalize=False)
                use = (wb > 0) & valid[:, :n]
                line = get_emission_mask(DESI._wave_obs, zb)[:, :n]
                r2 = wb.double() * (y.double() - y_[:, :n].double()) ** 2
                sel = (use, use & line, use & ~line)
                parts.append([(torch.where(s, r2, 0.0).sum(1), s.sum(1)) for s in sel])
            pad = (0, n_wave - n)  # 0.5 chi2_all / 7781 is model.loss, checked on 8 spectra
            y, wb, zb = spec[:8], w[:8], z[:8]
            ref = model.loss(F.pad(y, pad), F.pad(wb, pad), instrument=inst, z=zb,
                             s=model.encode(y), individual=True).double().numpy()  # fmt: skip
        for j, k in enumerate(SETS):
            res[name, tag, k] = tuple(torch.cat([p[j][q] for p in parts]).numpy() for q in (0, 1))
        ok = ref > 0
        chi2_8 = res[name, tag, "all"][0][:8]
        assert np.allclose(0.5 * chi2_8[ok] / n_wave, ref[ok], rtol=1e-5, atol=0)

# %% reduced chi2 = chi2 / N_pix over spectra with pixels in the set; held out = encoder test
# chunks or the 616 chunk, which is not in all_target_ids.npy
enc_of = dict(zip(tids.tolist(), enc_split.tolist(), strict=True))
desi_enc = np.array([enc_of.get(t, "unused") for t in sample["DESI"]["target_id"].tolist()])
blocks = {
    "DESI all": ("DESI", np.ones(5000, bool)),
    "DESI held out": ("DESI", np.isin(desi_enc, ["test", "unused"])),
    "mocks all": ("mocks", np.ones(5000, bool)),
}
rows = []
for block, (name, keep) in blocks.items():
    for tag in CKPT:
        for k in SETS:
            c2, n = res[name, tag, k]
            ok = keep & (n > 0)
            rows.append((block, tag, k, ok.sum(), *np.percentile(c2[ok] / n[ok], [50, 16, 84])))
tab = Table(rows=rows, names=("sample", "encoder", "set", "N", "median", "p16", "p84"))
for c in ("median", "p16", "p84"):
    tab[c].format = ".3f"
text = [*split.pformat(max_width=-1), "", *tab.pformat(max_lines=-1, max_width=-1)]
(OUT / "fidelity.txt").write_text("\n".join(text) + "\n")
np.savez(
    OUT / "fidelity.npz",
    mocks_target_id=sample["mocks"]["target_id"],
    mocks_10latent_all_chi2=res["mocks", "10latent", "all"][0],
    mocks_10latent_all_npix=res["mocks", "10latent", "all"][1],
)
