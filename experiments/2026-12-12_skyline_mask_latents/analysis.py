"""Does the DESI-mock latent gap shrink with the sky-line pixels at 0, or with mock noise on them?

QUESTION: per encoder, is the DESI-mock MMD^2 smaller with flux set to 0 on spender's sky-line mask
in both sets, or with mock noise from sigma interpolated across the mocks' sigma = 0 pixels?
HYPOTHESIS: mocks keep noise-free flux where sigma = 0 while DESI keeps its observed flux, so either
change shrinks the gap.
INPUTS: data/datasets/desi_sv3_bright_v1 and mocks_cue_sigma_v1; their S/N > 3 latents of the five
encoders in data/latents; the five encoder checkpoints.
SEED: 0.
COMMAND: ``uv run python experiments/2026-12-12_skyline_mask_latents/analysis.py``.
RESULT: 2026-12-12, mmd.txt. MMD^2 DESI against sigma mocks is 0.37-0.54; noise on the sigma = 0
pixels changes it by -0.005 to +0.008; sky-line flux at 0 gives 0.16-0.27 with or without it.
FIGURES: mmd.txt.
"""

import numpy as np
import torch
from astropy.table import Table
from scipy.spatial.distance import pdist
from spender import load_model
from spender.data.desi import DESI
from spender.instrument import get_skyline_mask

from hubersed.detect.quantities import mmd2
from hubersed.io.latents import load_latents
from hubersed.io.parquet import read_columns
from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-12_skyline_mask_latents"
OUT.mkdir(parents=True, exist_ok=True)
SETS = {
    "DESI": ("desi_sv3_bright_v1", "spender_spec_{}latent_snr3.h5"),
    "sigma mocks": ("mocks_cue_sigma_v1", "prospector_noise_spec_cue_sigma_{}latent_snr3.h5"),
}
ENCODERS = {
    "cont15": "spender_desi_cont_15latent_zmax.pt",
    "cont10": "spender_desi_cont_10latent_zmax.pt",
    "6": "spender_asc_run_6latent_zmax.pt",
    "10": "spender_asc_run_10latent_zmax.pt",
    "15": "spender_asc_run_15latent_zmax.pt",
}
N = 10_000
L = PATHS["DATA"] / "latents"
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
sky = get_skyline_mask(DESI._wave_obs).numpy()
rng = np.random.default_rng(0)


def encode(model, x, mask=False):
    """Encode spectra 256 at a time, with the sky-line flux set to 0 if ``mask``."""
    out = []
    with torch.no_grad():
        for b in x.split(256):
            if mask:
                b = b.clone()
                b[:, sky[: b.shape[1]]] = 0
            out.append(model.encode(b.to(device)).cpu().numpy())
    if device.type == "mps":
        torch.mps.empty_cache()
    return np.concatenate(out)


# %% The same 2N random spectra per set for every encoder, drawn from the cont10 files.
data = {}
for name, (ds, f) in SETS.items():
    tid = load_latents(L / ds / f.format("cont10"))[1]
    d = read_columns(
        PATHS["DATA"] / "datasets" / ds,
        ["spec", "w", "target_id"],
        target_id=rng.choice(tid, 2 * N, replace=False),
    )
    data[name] = (d["target_id"], torch.from_numpy(d["spec"]), d["w"])
perm, pick = rng.permutation(2 * N), rng.choice(2 * N, N, replace=False)

# %% Mock noise on the w = 0 pixels (sky-line mask and pixel 0): sigma = 1 / sqrt(w) interpolated
# linearly in wavelength across them, one Gaussian draw there; the other pixels are unchanged.
_, x, w = data["sigma mocks"]
wave = DESI._wave_obs.numpy()[: w.shape[1]]
sigma = np.stack([np.interp(wave, wave[k > 0], k[k > 0] ** -0.5) for k in w])
interp = x + torch.from_numpy(np.where(w == 0, rng.normal(0.0, sigma), 0.0).astype(np.float32))

# %% Per encoder: latents from the file and re-encoded. Re-encoding the first 256 unmasked must
# reproduce the file. MMD^2 as in 2026-11-14_latent_domain_gap, in each sky condition's
# DESI-standardised space: DESI sample 1 against DESI sample 2 (null) and against N mocks.
rows = []
for enc, ckpt in ENCODERS.items():
    model = load_model(
        str(PATHS["DATA"] / "checkpoints" / ckpt), DESI(), map_location="cpu", weights_only=False
    )
    model = model.float().to(device).eval()
    lat = {}
    for name, (ds, f) in SETS.items():
        file_lat, file_tid, _ = load_latents(L / ds / f.format(enc))
        tid, x, _ = data[name]
        order = np.argsort(file_tid)
        row = order[np.searchsorted(file_tid, tid, sorter=order)]
        assert np.array_equal(file_tid[row], tid)
        assert np.allclose(encode(model, x[:256]), file_lat[row[:256]], atol=1e-3)
        lat[name, "untouched", False] = file_lat[row]
        lat[name, "untouched", True] = encode(model, x, mask=True)
    lat["sigma mocks", "interp", False] = encode(model, interp)
    lat["sigma mocks", "interp", True] = encode(model, interp, mask=True)

    r = {"encoder": enc}
    for mask, tag in ((False, ""), (True, "_sky0")):
        desi = lat["DESI", "untouched", mask][perm]
        mu, sd = desi.mean(0), desi.std(0)
        d1, d2 = (desi[:N] - mu) / sd, (desi[N:] - mu) / sd
        gamma = 1 / (2 * np.median(pdist(d1)) ** 2)
        r["null" + tag] = mmd2(d1, d2, gamma)
        for noise in ("untouched", "interp"):
            r[noise + tag] = mmd2(d1, (lat["sigma mocks", noise, mask][pick] - mu) / sd, gamma)
    rows.append(r)

table = Table(rows)
for c in table.colnames[1:]:
    table[c].format = ".5f"
table.meta["comments"] = [
    f"N {N} per set; sky-line pixels: {sky.sum()} of {sky.size}",
    "untouched: mocks as stored; interp: mock noise from interpolated sigma on its w = 0 pixels",
    "_sky0: sky-line flux set to 0 in DESI and mocks before encoding",
]
table.write(OUT / "mmd.txt", format="ascii.fixed_width_two_line", overwrite=True)
