"""Put sigma-flow noise on 15 v2 test mocks and compare it with their current noise.

QUESTION: how does sigma-flow noise differ from the current mock noise, in sigma and in the
10latent reconstruction of the noisy mock?
HYPOTHESIS: none registered; a visual look.
INPUTS: mocks_v2_500000.h5, mocks_cuev2_noised, desi_bgs_logsigma_v1, flow.pt (fit.py),
spender_desi_logsigma_10latent.pt, spender_asc_run_10latent_zmax.pt.
SEED: 0, for the mock choice, the flow draws and the noise.
COMMAND: ``uv run python experiments/2026-12-11_sigma_flow/mock_noise.py``.
RESULT: 2026-12-11, mock_noise.txt. chi2/N 1.2-1e3 (sigma flow) against 1.2-4e15 (current);
current sigma goes to 0 where the noise-free flux does.
FIGURES: mock_noise_<NN>_<target_id>.png, NN the mock's row in mock_noise.txt.
Assumptions: one random mock per cell of BGS-parent z tertiles and log10 A quintiles; mock and
DESI norm on one scale; one flow draw per mock; no noise and zero inverse variance on spender's
sky-line pixels, as in the current noise; no sigma cap.
"""

# %%
import astropy.units as u
import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from astropy.table import Table
from spender import load_model
from spender.data.desi import DESI
from spender.instrument import get_skyline_mask

from hubersed.conversion import to_flambda
from hubersed.detect.quantities import normalize_spectra
from hubersed.detect.utils import load_flow_checkpoint
from hubersed.io.parquet import read_columns
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

OUT = PATHS["RESULTS"] / "2026-12-11_sigma_flow"
NOISY = PATHS["DATA"] / "datasets" / "mocks_cuev2_noised"
CKPT = PATHS["DATA"] / "checkpoints"
N_WAVE = 7780  # mock pixels, the DESI grid without its last pixel
rng = np.random.default_rng(0)
torch.manual_seed(0)

# %% one random test mock per cell of BGS-parent z tertiles and log10 A quintiles
desi = read_columns(PATHS["DATA"] / "datasets" / "desi_bgs_logsigma_v1", ["z_true", "norm"])
z_edges = np.percentile(desi["z_true"], np.linspace(0, 100, 4))
a_edges = np.percentile(np.log10(desi["norm"]), np.linspace(0, 100, 6))
mocks = read_columns(NOISY, ["z", "norm", "target_id"], split="test")
iz = np.digitize(mocks["z"], z_edges) - 1
ia = np.digitize(np.log10(mocks["norm"]), a_edges) - 1
tid = np.array(
    [rng.choice(mocks["target_id"][(iz == i) & (ia == j)]) for i in range(3) for j in range(5)]
)

# %% noise-free fluxes normalized as scripts/make_prospector_noisy_sed.py does, and the current
# noisy spectra
order = np.argsort(tid)
back = np.argsort(order)
with h5py.File(PATHS["DATA"] / "prospector_model" / "mocks_v2_500000.h5", "r") as h:
    wavelength = torch.tensor(h["wavelength"][:])
    fluxes, z, failed = (h[p][tid[order]][back] for p in ("fluxes", "priors/redshifts", "failed"))
assert not failed.any()
flambda = torch.from_numpy(to_flambda(wavelength.numpy() * u.AA, fluxes * u.mgy).value)
flux, norm, good = normalize_spectra(flambda, torch.tensor(z), wavelength, inplace=False)
assert good.all()
flux, norm = flux[:, :N_WAVE].numpy(), norm.numpy()
old = read_columns(NOISY, ["spec", "w", "z", "norm", "target_id"], split="test", target_id=tid)
at = np.argsort(old["target_id"])
old = {c: v[at[np.searchsorted(old["target_id"], tid, sorter=at)]] for c, v in old.items()}
assert np.array_equal(old["target_id"], tid)
assert np.allclose(old["norm"], norm, rtol=1e-6) and np.allclose(old["z"], z, atol=1e-6)

# %% new noise: one flow draw at each mock's log10 A, decoded by the sigma spender
nde, ck = load_flow_checkpoint(OUT / "flow.pt", map_location="cpu")
c = torch.from_numpy((np.log10(norm)[:, None] - ck["log10_A_mean"]) / ck["log10_A_std"]).float()
path = str(CKPT / "spender_desi_logsigma_10latent.pt")
sigma_model = load_model(path, DESI(), map_location="cpu", weights_only=False).float().eval()
with torch.no_grad():
    s = nde.sample(1, context=c)[:, 0]
    _, _, log_sigma, valid = sigma_model._forward(None, z=torch.zeros(len(tid)), s=s)
use = valid[:, :N_WAVE].numpy() & ~get_skyline_mask(DESI._wave_obs)[:N_WAVE].numpy()
sigma = np.where(use, 10.0 ** log_sigma[:, :N_WAVE].numpy() / norm[:, None], 0.0)
w_new = np.divide(1.0, sigma**2, out=np.zeros_like(sigma), where=use)
noise = {"current": (old["spec"], old["w"]), "sigma flow": (flux + rng.normal(0.0, sigma), w_new)}

# %% 10latent reconstruction and chi2/N under each noise
path = str(CKPT / "spender_asc_run_10latent_zmax.pt")
model = load_model(path, DESI(), map_location="cpu", weights_only=False).float().eval()
recon, tab = {}, Table({"target_id": tid, "z": z, "log10 A": np.log10(norm)})
for name, (spec, w) in noise.items():
    with torch.no_grad():
        _, _, y_, ok = model._forward(
            torch.from_numpy(spec).float(), z=torch.from_numpy(old["z"]), normalize=False
        )
    recon[name] = (y_[:, :N_WAVE].numpy(), ok[:, :N_WAVE].numpy())
    m = (w > 0) & recon[name][1]
    tab[f"median S/N, {name}"] = [
        np.median(f[k] * np.sqrt(v[k])) for f, v, k in zip(flux, w, m, strict=True)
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
        shown.append(w[k][w[k] > 0] ** -0.5)
        ax[0].plot(wave[w[k] > 0], shown[-1], color=color, lw=0.5, label=f"sigma, {name}")
    ax[0].set_ylim(top=np.percentile(np.concatenate(shown), 99.5))  # strong lines run off the top
    ax[0].legend(loc="upper right", fontsize=9)
    for row, (name, (spec, w)) in zip((1, 3), noise.items(), strict=True):
        y_, ok = recon[name][0][k], recon[name][1][k]
        m = (w[k] > 0) & ok
        ax[row].plot(wave[w[k] > 0], spec[k][w[k] > 0], color="0.6", lw=0.5, label=f"{name} noise")
        ax[row].plot(wave[ok], y_[ok], color="C0", lw=0.6, label="10latent reconstruction")
        ax[row].legend(loc="upper right", fontsize=9)
        ax[row + 1].plot(wave[m], (spec[k][m] - y_[m]) * np.sqrt(w[k][m]), color="C0", lw=0.4)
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
