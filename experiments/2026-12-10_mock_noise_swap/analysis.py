"""Swap the noise of 10 v2 mocks for the noise of the closest DESI spectrum.

QUESTION: does the noise of the closest BGS-parent DESI spectrum bring mock chi2/N to about 1.0?
HYPOTHESIS: none registered.
INPUTS: mocks_v2_500000.h5, mocks_cuev2_noised, desi_sv3_bright_v1, parent_bgs, fidelity.npz,
spender checkpoints in CKPT.
SEED: 0, for the noise drawn from the DESI inverse variance.
COMMAND: ``uv run python experiments/2026-12-10_mock_noise_swap/analysis.py``.
RESULT: 2026-12-10, swap.txt. Median chi2/N, our noise to DESI noise, 4.7-5.3 to 1.32-1.43 (full
encoders) and 3.1-3.4 to 1.19-1.20 (cont); DESI noise raises it for 475133 and 496852.
FIGURES: none (swap.txt, swap.npz).
Assumptions: mocks outside the DESI norm range replaced by the nearest in chi2/N inside it (434249
by 141497); mocks normalized as scripts/make_prospector_noisy_sed.py does.
"""

# %%
import astropy.units as u
import h5py
import numpy as np
import torch
from astropy.table import Table
from spender import load_model
from spender.data.desi import DESI
from spender.instrument import get_emission_mask

from hubersed.conversion import to_flambda
from hubersed.detect.quantities import normalize_spectra
from hubersed.io.parquet import read_columns
from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-10_mock_noise_swap"
NOISY = PATHS["DATA"] / "datasets" / "mocks_cuev2_noised"
DESI_SET = PATHS["DATA"] / "datasets" / "desi_sv3_bright_v1"
PARENT = PATHS["RESULTS"] / "2026-11-20_bgs_parent_selection" / "parent_bgs.npz"
FIDELITY = PATHS["RESULTS"] / "2026-12-10_spender_recon_fidelity" / "fidelity.npz"
N_WAVE = 7780  # mock pixels, the DESI grid without its last pixel
CKPT = {  # as experiments/2026-11-20_bgs_rescore/rescore.py
    "6latent": "spender_asc_run_6latent_zmax.pt",
    "10latent": "spender_asc_run_10latent_zmax.pt",
    "15latent": "spender_asc_run_15latent_zmax.pt",
    "cont10latent": "spender_desi_cont_10latent_zmax.pt",
    "cont15latent": "spender_desi_cont_15latent_zmax.pt",
}
OUT.mkdir(parents=True, exist_ok=True)

# %% BGS-parent DESI z and norm
desi = read_columns(DESI_SET, ["z", "norm", "target_id"])
parent = np.load(PARENT)["targetid"].astype(np.int64)
inp = np.isin(desi["target_id"], parent)
assert inp.sum() == parent.size and (desi["norm"][inp] > 0).all()
lognorm_d = np.log10(np.where(inp, desi["norm"], np.nan))

# %% step 1, the 10 mocks nearest the 5th-95th percentiles of the 10latent all-pixel chi2/N,
# inside the DESI norm range
fid = np.load(FIDELITY)
fid_tid = fid["mocks_target_id"].astype(np.int64)
test = read_columns(NOISY, ["norm", "target_id"], split="test")
at = np.argsort(test["target_id"])
row = at[np.searchsorted(test["target_id"], fid_tid, sorter=at)]
assert np.array_equal(test["target_id"][row], fid_tid)
lognorm_f = np.log10(test["norm"][row])
inside = (lognorm_f >= np.nanmin(lognorm_d)) & (lognorm_f <= np.nanmax(lognorm_d))
r = fid["mocks_10latent_all_chi2"] / fid["mocks_10latent_all_npix"]
k = np.array(
    [
        np.argmin(np.where(inside, np.abs(r - q), np.inf))
        for q in np.percentile(r, np.arange(5, 100, 10))
    ]
)
assert np.unique(k).size == k.size and 434249 in fid_tid[k] and 141497 not in fid_tid[k]
k[fid_tid[k] == 434249] = np.flatnonzero(fid_tid == 141497)[
    0
]  # 434249 has no DESI match at dz 0.02
tid = fid_tid[k]

# %% noise-free normalized mock fluxes and our noisy spectra of the same mocks
order = np.argsort(tid)
back = np.argsort(order)
with h5py.File(PATHS["DATA"] / "prospector_model" / "mocks_v2_500000.h5", "r") as h:
    wavelength = torch.tensor(h["wavelength"][:])
    fluxes, z, failed = (h[p][tid[order]][back] for p in ("fluxes", "priors/redshifts", "failed"))
assert not failed.any()
flambda = torch.from_numpy(to_flambda(wavelength.numpy() * u.AA, fluxes * u.mgy).value)
flux, norm, good = normalize_spectra(flambda, torch.tensor(z), wavelength, inplace=False)
assert good.all()
flux, norm = flux[:, :-1].numpy(), norm.numpy()
noisy = read_columns(NOISY, ["spec", "w", "z", "norm", "target_id"], split="test", target_id=tid)
at = np.argsort(noisy["target_id"])
noisy = {c: v[at[np.searchsorted(noisy["target_id"], tid, sorter=at)]] for c, v in noisy.items()}
assert np.array_equal(noisy["target_id"], tid)
assert np.allclose(noisy["norm"], norm, rtol=1e-6) and np.allclose(noisy["z"], z, atol=1e-6)

# %% step 2, closest BGS-parent DESI spectrum within 0.1 dex in norm and dz 0.01 (0.02 if fewer
# than 20 candidates): least mean w (spec - flux)^2
cand = []
for i in range(len(tid)):
    near = inp & (np.abs(lognorm_d - np.log10(norm[i])) < 0.1)
    for width in (0.01, 0.02):
        c = np.flatnonzero(near & (np.abs(desi["z"] - z[i]) < width))
        if c.size >= 20:
            break
    assert c.size > 0, f"no DESI candidate for mock {tid[i]}"
    cand.append(desi["target_id"][c])
pool = read_columns(
    DESI_SET, ["spec", "w", "norm", "target_id"], target_id=np.unique(np.hstack(cand))
)
best, dist = [], []
for i, c in enumerate(cand):
    sel = np.flatnonzero(np.isin(pool["target_id"], c))
    s, ww = (
        pool["spec"][sel, :N_WAVE].astype(np.float64),
        pool["w"][sel, :N_WAVE].astype(np.float64),
    )
    npix = (ww > 0).sum(1)
    d = np.where(
        npix > 0,
        np.where(ww > 0, ww * (s - flux[i]) ** 2, 0.0).sum(1) / np.maximum(npix, 1),
        np.inf,
    )
    best.append(sel[np.argmin(d)])
    dist.append(d.min())
m_tid, m_norm, m_w = (pool[c][best] for c in ("target_id", "norm", "w"))

# %% step 3, mock flux plus noise drawn from the DESI inverse variance
w_desi = (norm / m_norm.astype(np.float64))[:, None] ** 2 * m_w[:, :N_WAVE].astype(np.float64)
sigma = np.divide(1.0, np.sqrt(w_desi), out=np.zeros_like(w_desi), where=w_desi > 0)
spec_desi = flux + np.random.default_rng(0).normal(0.0, sigma)
data = {
    "ours": (noisy["spec"], noisy["w"]),
    "desi": (spec_desi.astype(np.float32), w_desi.astype(np.float32)),
}

# %% step 4, chi2/N of the unscaled reconstruction: all pixels for the full encoders, continuum
# pixels for the cont encoders
z_t = torch.from_numpy(noisy["z"])
cont = ~get_emission_mask(DESI._wave_obs, z_t)[:, :N_WAVE]
chi2n, recon = {}, {}
for tag, ckpt in CKPT.items():
    path = str(PATHS["DATA"] / "checkpoints" / ckpt)
    model = load_model(path, DESI(), map_location="cpu", weights_only=False).float().eval()
    for noise, (s, w) in data.items():
        s, w = torch.from_numpy(s), torch.from_numpy(w)
        with torch.no_grad():
            _, _, y_, valid = model._forward(s, z=z_t, normalize=False)
        y_, valid = y_[:, : s.shape[1]], valid[:, : s.shape[1]]
        if tag == "10latent":
            recon[noise] = (y_.numpy(), valid.numpy())
        use = (w > 0) & valid & (cont if tag.startswith("cont") else True)
        r2 = torch.where(use, w.double() * (s.double() - y_.double()) ** 2, 0.0)
        chi2n[f"{tag} {noise}"] = (r2.sum(1) / use.sum(1)).numpy()

# %% table and arrays for figures.py
tab = Table({"target_id": tid, "DESI TARGETID": m_tid, "match dist": dist} | chi2n)
med = Table({c: [np.median(v)] for c, v in chi2n.items()})
for t in (tab, med):
    for c in t.colnames:
        if t[c].dtype.kind == "f":
            t[c].format = ".4g"
lines = [*tab.pformat(max_lines=-1, max_width=-1), "", "median over the 10 mocks"]
(OUT / "swap.txt").write_text("\n".join(lines + med.pformat(max_width=-1)) + "\n")
np.savez(
    OUT / "swap.npz",
    target_id=tid,
    z=z,
    wave=DESI._wave_obs[:N_WAVE].numpy(),
    flux=flux,
    spec_ours=data["ours"][0],
    w_ours=data["ours"][1],
    spec_desi=data["desi"][0],
    w_desi=data["desi"][1],
    desi_target_id=m_tid,
    desi_norm=m_norm,
    **{f"recon_{n}_10latent": recon[n][0] for n in data},
    **{f"valid_{n}_10latent": recon[n][1] for n in data},
)
