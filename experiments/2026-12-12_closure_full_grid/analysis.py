"""Do DESI copies made with the full 7781-pixel grid look like DESI in latent space?

CHANGE: as 2026-12-12_observation_closure, run twice: with all 7781 DESI pixels (55c70c3; N_WAVE
was 7780, so the encoders' pools never saw the last two pixels), then adding noise at interpolated
sigma on pixels with no drawn sigma (2ca84c1).
QUESTION: is the copies-DESI MMD^2 near the DESI-DESI null in all five encoders?
HYPOTHESIS: full grid below 0.03 in all five (refuted above 0.1); with the noise, below 0.002.
INPUTS: data/datasets/desi_sv3_bright_v1 (hash test split); spender checkpoints; sigma-noise
checkpoints; DESI and sigma-mock latents with S/N > 3 in data/latents (sigma mocks still 7780 px).
SEED: 42 (noise, as write_noisy_mocks); 0 (MMD samples).
COMMAND: ``uv run python experiments/2026-12-12_closure_full_grid/analysis.py``.
RESULT: 2026-12-12. Copies are 0.11-0.72 from DESI at 7780 px, 0.0008-0.018 with the full grid
(mmd_55c70c3.txt) and -0.00002-0.0009 with the noise (mmd.txt); null < 1e-4. Both hold.
FIGURES: mmd.txt, copies_latents.npz; the same with _55c70c3 for the full grid alone.
"""

import numpy as np
import torch
from astropy.table import Table
from scipy.spatial.distance import pdist
from spender import load_model
from spender.data.desi import DESI

from hubersed.detect.quantities import median_snr, mmd2, normalize_spectra
from hubersed.io.latents import load_latents
from hubersed.io.parquet import read_columns
from hubersed.mocks.noise import BLOCK, N_WAVE, SigmaNoise
from hubersed.paths import PATHS

C, L = PATHS["DATA"] / "checkpoints", PATHS["DATA"] / "latents"
OUT = PATHS["RESULTS"] / "2026-12-12_closure_full_grid"
OUT.mkdir(parents=True, exist_ok=True)
ENCODERS = {
    "6": "spender_asc_run_6latent_zmax.pt",
    "10": "spender_asc_run_10latent_zmax.pt",
    "15": "spender_asc_run_15latent_zmax.pt",
    "cont10": "spender_desi_cont_10latent_zmax.pt",
    "cont15": "spender_desi_cont_15latent_zmax.pt",
}
N = 8000
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
models = {
    t: load_model(str(C / f), DESI(), map_location="cpu", weights_only=False)
    .float()
    .to(device)
    .eval()
    for t, f in ENCODERS.items()
}
noise = SigmaNoise(C / "desi_logsigma_flow_10x128.pt", C / "spender_desi_logsigma_10latent.pt")

# %% Copies: 15latent reconstruction x DESI norm, renormalized and noised as write_noisy_mocks does
# the mocks, then the mocks' S/N > 3 cut; encoded with every encoder. Models run on 256 spectra at a
# time, as get_latent_space, and the MPS cache is emptied after each block (it grew 2 GB a block).
d = read_columns(
    PATHS["DATA"] / "datasets" / "desi_sv3_bright_v1",
    ["spec", "z", "norm", "target_id"],
    split="test",
)
lat, tid, n_range = {t: [] for t in ENCODERS}, [], 0
for block, i in enumerate(range(0, len(d["z"]), BLOCK)):
    torch_seed, numpy_seed = np.random.SeedSequence([42, block]).spawn(2)
    torch.manual_seed(int(torch_seed.generate_state(1)[0]))
    rng = np.random.default_rng(numpy_seed)
    spec, z = torch.from_numpy(d["spec"][i : i + BLOCK]), torch.from_numpy(d["z"][i : i + BLOCK])
    with torch.no_grad():
        recon = torch.cat(
            [
                models["15"]._forward(b.to(device), z=zb.to(device), normalize=False)[2].cpu()
                for b, zb in zip(spec.split(256), z.split(256), strict=True)
            ]
        )
    flambda = recon * torch.from_numpy(d["norm"][i : i + BLOCK])[:, None]
    flux, a, good = normalize_spectra(flambda, z, DESI._wave_obs, inplace=False)
    a, keep = a.numpy(), good.numpy() & (a.numpy() > 0)
    keep[keep] = noise.in_range(a[keep])
    n_range += keep.sum()
    s, w = noise.add(flux[keep, :N_WAVE].numpy(), a[keep], rng)
    s = torch.from_numpy(s.astype(np.float32))
    snr = median_snr(s, torch.from_numpy(w.astype(np.float32))) > 3
    tid.append(d["target_id"][i : i + BLOCK][keep][snr.numpy()])
    with torch.no_grad():
        for t, m in models.items():
            lat[t] += [m.encode(b.to(device)).cpu().numpy() for b in s[snr].split(256)]
    if device.type == "mps":
        torch.mps.empty_cache()
lat, tid = {t: np.concatenate(v) for t, v in lat.items()}, np.concatenate(tid)
np.savez(OUT / "copies_latents.npz", target_id=tid, **lat)

# %% MMD^2 as 11-14, in the space of the hash-test DESI at S/N > 3: DESI sample 1 against DESI
# sample 2 (null), the copies and the sigma mocks
rng = np.random.default_rng(0)
rows = []
for t in ENCODERS:
    desi_lat, desi_tid, _ = load_latents(
        L / "desi_sv3_bright_v1" / f"spender_spec_{t}latent_snr3.h5"
    )
    desi = desi_lat[np.isin(desi_tid, d["target_id"])]
    mock = load_latents(
        L / "mocks_cue_sigma_v1" / f"prospector_noise_spec_cue_sigma_{t}latent_snr3.h5"
    )[0]
    mu, sd = desi.mean(0), desi.std(0)
    idx = rng.permutation(len(desi))
    sets = {
        "DESI (null)": desi[idx[N : 2 * N]],
        "copies": lat[t][rng.choice(len(tid), N, replace=False)],
        "sigma mocks": mock[rng.choice(len(mock), N, replace=False)],
    }
    d1 = (desi[idx[:N]] - mu) / sd
    gamma = 1 / (2 * np.median(pdist(d1)) ** 2)
    for name, x in sets.items():
        rows.append({"encoder": t, "set": name, "mmd2": mmd2(d1, (x - mu) / sd, gamma)})

table = Table(rows)
table["mmd2"].format = ".5f"
table.meta["comments"] = [
    f"N {N} per set; DESI hash test {len(d['z'])}, at S/N > 3 {len(desi)}",
    f"copies with A in the sigma-flow range {n_range}, at S/N > 3 {len(tid)}",
    "sigma mocks: the stored 7780-pixel latents, for scale only",
]
table.write(OUT / "mmd.txt", format="ascii.fixed_width_two_line", overwrite=True)
