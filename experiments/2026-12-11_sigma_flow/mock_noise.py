"""Put sigma-flow noise on 15 v2 test mocks and compare it with their current noise.

QUESTION: how does sigma-flow noise differ from the current mock noise, in sigma and in the
10latent reconstruction of the noisy mock?
HYPOTHESIS: none registered; a visual look.
INPUTS: mocks_v2_500000.h5, mocks_cuev2_noised (7780 px), desi_logsigma_flow_10x128.pt (flow.pt of
fit.py), spender_desi_logsigma_10latent.pt, spender_asc_run_10latent_zmax.pt.
SEED: 0, for the flow draws and the noise.
COMMAND: ``uv run python experiments/2026-12-11_sigma_flow/mock_noise.py``, where
mocks_cuev2_noised is.
RESULT: 2026-12-11, code of c29ec87 (7780 px, no noise on sky-line pixels): chi2/N 1.2-1e3
(sigma flow) against 1.2-4e15 (current); current sigma goes to 0 where the noise-free flux does.
Full grid with noise on pixels with no drawn sigma (6dc5ebe, on ls6, no TeX): chi2/N 1.17-987
(sigma flow); current unchanged.
FIGURES: mock_noise_<NN>_<target_id>.png, NN the mock's row in mock_noise.txt.
Assumptions: the 15 mocks of the 2026-12-11 run, one random mock per cell of BGS-parent z tertiles
and log10 A quintiles; mock and DESI norm on one scale; one flow draw per mock; current noise
encoded at its 7780 px; pixels with zero inverse variance not shown; no sigma cap.
"""

# %%
import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from astropy.table import Table
from spender import load_model
from spender.data.desi import DESI

from hubersed.io.parquet import read_columns
from hubersed.mocks.noise import N_WAVE, SigmaNoise, normalize_mock_fluxes
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

OUT = PATHS["RESULTS"] / "2026-12-11_sigma_flow"
OUT.mkdir(parents=True, exist_ok=True)
NOISY = PATHS["DATA"] / "datasets" / "mocks_cuev2_noised"
CKPT = PATHS["DATA"] / "checkpoints"
rng = np.random.default_rng(0)
torch.manual_seed(0)

# %% the 15 test mocks drawn on 2026-12-11 (c29ec87), one per cell of BGS-parent z tertiles and
# log10 A quintiles
tid = np.array(
    [428967, 320981, 254193, 140839, 157225, 23026, 47621, 12917]
    + [92055, 409201, 323214, 456652, 242327, 309596, 484214]
)

# %% noise-free fluxes normalized as scripts/make_prospector_noisy_sed.py does, and the current
# noisy spectra
order = np.argsort(tid)
back = np.argsort(order)
with h5py.File(PATHS["DATA"] / "prospector_model" / "mocks_v2_500000.h5", "r") as h:
    wavelength = torch.tensor(h["wavelength"][:])
    fluxes, z, failed = (h[p][tid[order]][back] for p in ("fluxes", "priors/redshifts", "failed"))
assert not failed.any()
flux, norm, good = normalize_mock_fluxes(fluxes, wavelength, z)
assert good.all()
flux, norm = flux[:, :N_WAVE].numpy(), norm.numpy()
old = read_columns(NOISY, ["spec", "w", "z", "norm", "target_id"], split="test", target_id=tid)
at = np.argsort(old["target_id"])
old = {c: v[at[np.searchsorted(old["target_id"], tid, sorter=at)]] for c, v in old.items()}
assert np.array_equal(old["target_id"], tid)
assert np.allclose(old["norm"], norm, rtol=1e-6) and np.allclose(old["z"], z, atol=1e-6)

# %% new noise: one flow draw at each mock's log10 A, decoded by the sigma spender
sigma_noise = SigmaNoise(
    CKPT / "desi_logsigma_flow_10x128.pt", CKPT / "spender_desi_logsigma_10latent.pt"
)
noise = {"current": (old["spec"], old["w"]), "sigma flow": sigma_noise.add(flux, norm, rng)}

# %% 10latent reconstruction and chi2/N under each noise
path = str(CKPT / "spender_asc_run_10latent_zmax.pt")
model = load_model(path, DESI(), map_location="cpu", weights_only=False).float().eval()
recon, tab = {}, Table({"target_id": tid, "z": z, "log10 A": np.log10(norm)})
for name, (spec, w) in noise.items():
    with torch.no_grad():
        _, _, y_, ok = model._forward(
            torch.from_numpy(spec).float(), z=torch.from_numpy(old["z"]), normalize=False
        )
    n = spec.shape[1]  # 7780 for the current noise, 7781 for the sigma flow
    recon[name] = (y_[:, :n].numpy(), ok[:, :n].numpy())
    m = (w > 0) & recon[name][1]
    tab[f"median S/N, {name}"] = [
        np.median(f[k] * np.sqrt(v[k])) for f, v, k in zip(flux[:, :n], w, m, strict=True)
    ]
    tab[f"chi2/N, {name}"] = np.where(m, w * (spec - recon[name][0]) ** 2, 0).sum(1) / m.sum(1)
for col in tab.colnames[1:]:
    tab[col].format = ".3g"
(OUT / "mock_noise.txt").write_text("\n".join(tab.pformat(max_lines=-1, max_width=-1)) + "\n")

# %% per mock: noise-free flux and both sigmas, then each noisy spectrum with its reconstruction
wave = DESI._wave_obs[:N_WAVE].numpy()
use_apj_style()
for k, t in enumerate(tid):
    fig, ax = plt.subplots(
        5,
        1,
        figsize=(14, 11),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 2, 1, 2, 1], "hspace": 0},
    )
    ax[0].plot(wave, flux[k], color="k", lw=0.6, label="noise-free mock")
    shown = [flux[k]]
    for (name, (_, w)), color in zip(noise.items(), ("C1", "C2"), strict=True):
        wv = wave[: w.shape[1]]
        shown.append(w[k][w[k] > 0] ** -0.5)
        ax[0].plot(wv[w[k] > 0], shown[-1], color=color, lw=0.5, label=f"sigma, {name}")
    ax[0].set_ylim(top=np.percentile(np.concatenate(shown), 99.5))  # strong lines run off the top
    ax[0].legend(loc="upper right", fontsize=9)
    for row, (name, (spec, w)) in zip((1, 3), noise.items(), strict=True):
        wv = wave[: w.shape[1]]
        y_, ok = recon[name][0][k], recon[name][1][k]
        m = (w[k] > 0) & ok
        ax[row].plot(wv[w[k] > 0], spec[k][w[k] > 0], color="0.6", lw=0.5, label=f"{name} noise")
        ax[row].plot(wv[ok], y_[ok], color="C0", lw=0.6, label="10latent reconstruction")
        ax[row].legend(loc="upper right", fontsize=9)
        ax[row + 1].plot(wv[m], (spec[k][m] - y_[m]) * np.sqrt(w[k][m]), color="C0", lw=0.4)
        for y in (-2, 2):
            ax[row + 1].axhline(y, color="k", ls="--", lw=0.6)
        ax[row + 1].set_ylim(-5, 5)
        ax[row + 1].set_ylabel(r"$\chi$")
    for row in (0, 1, 3):
        ax[row].set_ylabel(r"normalized $f_\lambda$")
    ax[-1].set_xlabel(r"observed wavelength [\AA]")
    ax[0].set_title(f"mock {t}   z {z[k]:.3f}   log10 A {np.log10(norm[k]):.2f}", fontsize=12)
    fig.savefig(OUT / f"mock_noise_{k:02d}_{t}.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
