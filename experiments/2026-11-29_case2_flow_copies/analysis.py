"""Score noisy copies of the case-2 best-fit models with the baseline flows.

QUESTION: does missing [alpha/Fe] alone move 39633332836764152 (z = 0.32763) out of the baseline
mock distribution, as judged by the baseline flows?
HYPOTHESIS: none registered before the run.
INPUTS: sp_best of miles/<TID>_miles_maxl.npz (M1, MILES) and <TID>_poco_maxl.npz (M2, C3K-ER, afe
free, R matrix) in results/2026-11-01_poco_repeats/<TID>/; M2a0 (M2 with afe 0) from m2a0_sp.npz in
the output folder when it exists; the noise models of scripts/make_prospector_noisy_sed.py; the
encoders, flows and thresholds of experiments/2026-11-20_bgs_rescore/rescore.py.
SEED: 20261129, reset before each model, so copy k of every model shares its random draws.
COMMAND: ``uv run --no-sync python experiments/2026-11-29_case2_flow_copies/analysis.py``.
RESULT: 2026-11-29, flow_copies.txt. Observed log p reproduced (within 1e-3). No copy is flagged by
the full flows. M1 copies fall below cont10 in 10.5%, cont15 5.0%, both 0.5%; M2 copies in 0%.
FIGURES: flow_copies.png, step histograms of copy log p per flow (30 bins over the shown values),
threshold dashed, observed log p solid.
Assumptions: copies have S/N 5.5 against 4.0 observed; sp_best below the fitted window (rest 3602 A
for M1, 3320 A for M2) is not fitted; no nebular lines; M1 and M2 differ in more than afe.
"""

# %%
import importlib.util
from pathlib import Path

import astropy.units as u
import numpy as np
import torch
from spender import load_model
from spender.data.desi import DESI
from spender.instrument import get_skyline_mask

from hubersed.conversion import to_flambda
from hubersed.detect.quantities import normalize_spectra
from hubersed.detect.utils import load_models
from hubersed.io.desi import load_spectrum
from hubersed.paths import PATHS
from hubersed.sps.lsf import DESI_WAV

HERE = Path(__file__).resolve().parent
RES, DATA = PATHS["RESULTS"], PATHS["DATA"]
OUT = RES / HERE.name
TID = 39633332836764152
FITS = RES / "2026-11-01_poco_repeats" / str(TID)
MODELS = {
    "M1": FITS / "miles" / f"{TID}_miles_maxl.npz",
    "M2": FITS / f"{TID}_poco_maxl.npz",
    "M2a0": OUT / "m2a0_sp.npz",  # same keys as the maxl files, made where FSPS has AFE_FLAG
}
FLOWS = RES / "noised_cue_meanzero_wide_flow"
# the observed log p of results/2026-11-25_case2_caveats/caveats.txt (T2, saved DR1)
PUBLISHED = {
    "6latent": -3.196,
    "10latent": 5.820,
    "15latent": -15.594,
    "cont10latent": -23.587,
    "cont15latent": -31.237,
}
N_COPIES = 200
SEED = 20261129
SNR_MIN = 3.0  # median S/N cut of the mock and DESI latent files (snr3)


def load_module(name, path):
    """Return the module at ``path``."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rescore = load_module("bgs_rescore", HERE.parent / "2026-11-20_bgs_rescore" / "rescore.py")
inst = DESI()
SKY = get_skyline_mask(inst._wave_obs)
noise_flow, noise_ae = load_models(
    flow_file=str(DATA / "checkpoints" / "desi_noise_spender_10latent_flow.pt"),
    spender_file=str(DATA / "checkpoints" / "desi_noise_spender_10latent.pt"),
    flow_latent=10,
    instrument=inst,
    map_location="cpu",
    weights_only=False,
)
noise_ae.eval()
encoders = {
    tag: load_model(
        str(DATA / "checkpoints" / rescore.CKPT[tag]),
        DESI(),
        map_location="cpu",
        weights_only=False,
    )
    .float()
    .eval()  # fmt: skip
    for tag in rescore.TAGS
}


def noisy_copies(sp, z, n, seed):
    """Return n noisy copies of one model spectrum, as scripts/make_prospector_noisy_sed.py does.

    Parameters
    ----------
    sp : np.ndarray
        Model flux in maggies on the DESI grid.
    z : float
        Redshift.
    n : int
        Number of copies.
    seed : int
        Seed of the noise flow draws and of the Gaussian noise.

    Returns
    -------
    spec, ivar : torch.Tensor
        Normalized noisy flux and its inverse variance, shape (n, 7780), the DESI grid without its
        last pixel.
    norm : float
        Median noiseless flux over rest-frame 5300-5850 A in 1e-17 erg/s/cm^2/A.
    """
    torch.manual_seed(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)
    wave = torch.from_numpy(DESI_WAV)
    flam = to_flambda(DESI_WAV * u.AA, np.tile(sp, (n, 1)) * u.mgy).value
    f_norm, norms, good = normalize_spectra(
        torch.from_numpy(flam), torch.full((n,), z, dtype=torch.float64), wave, inplace=False
    )
    assert good.all(), "a copy has no normalization"
    f_norm = f_norm[:, :-1]
    with torch.no_grad():
        s = noise_flow.sample(1, context=norms.unsqueeze(1).float()).permute(1, 0, 2).float()
        snr = noise_ae.decode(s).squeeze(0).clone()
    snr[:, SKY[:-1]] = float("nan")
    snr[snr <= 0] = float("nan")
    sigma = torch.nan_to_num((f_norm / snr).abs(), nan=0.0, posinf=0.0, neginf=0.0)
    sigma = torch.minimum(sigma, torch.nanquantile(sigma, 0.995, dim=1, keepdim=True))
    ivar = torch.nan_to_num(1.0 / sigma**2, nan=0.0, posinf=0.0, neginf=0.0)
    ivar[sigma == 0] = 0.0
    spec = f_norm + torch.normal(mean=0.0, std=sigma, generator=gen)
    return spec, ivar, float(norms[0])


def median_snr(spec, ivar):
    """Return the median of spec * sqrt(ivar) over pixels with ivar > 0, per spectrum."""
    s = torch.where(ivar > 0, spec * torch.sqrt(ivar), torch.nan)
    return torch.nanmedian(s, dim=1).values.numpy()


def score(spec):
    """Return the log p of each spectrum under each baseline flow, the thresholds and saved log p.

    The saved log p is that of TID in the flow's DESI outlier file.
    """
    lp, thr, saved = {}, {}, {}
    for tag in rescore.TAGS:
        with torch.no_grad():
            lat = encoders[tag].encode(spec.float()).numpy()
        lp[tag], thr[tag], desi = rescore.flow_logp(tag, lat, FLOWS)
        saved[tag] = desi[TID]
    return lp, thr, saved


# %% the observed DR1 spectrum, as the outlier search scores it
obs_spec = torch.from_numpy(rescore.normalized_spectra(np.array([TID])))
obs_lp, thr, saved = score(obs_spec)
s = load_spectrum(TID)
z = float(s.redshift.value)
flux, iv = np.asarray(s.flux.value), np.asarray(s.uncertainty.array)
use = iv > 0
obs_snr = float(np.median(flux[use] * np.sqrt(iv[use])))
nz = obs_spec[0].numpy() != 0
obs_norm = float(np.median(flux[nz] / obs_spec[0].numpy()[nz]))
lines = [f"TARGETID {TID}, z {z:.5f}; baseline flows {FLOWS.name}; {N_COPIES} copies, seed {SEED}"]
lines.append(f"observed DR1: norm {obs_norm:.4f}, median S/N {obs_snr:.2f}")
for tag in rescore.TAGS:
    lines.append(
        f"  {tag:13s} log p {obs_lp[tag][0]:8.3f} (saved {saved[tag]:8.3f}, published "
        f"{PUBLISHED[tag]:8.3f}), threshold {thr[tag]:8.3f}, flagged {bool(obs_lp[tag][0] <= thr[tag])}"
    )

# %% noisy copies of each model
copies = {}
for name, path in MODELS.items():
    if not path.exists():
        lines.append(f"{name}: {path.name} absent, skipped")
        continue
    d = np.load(path)
    assert np.allclose(d["wave"], DESI_WAV, rtol=0, atol=1e-3), f"{name}: not the DESI grid"
    assert np.isclose(float(d["z"]), z, rtol=0, atol=1e-6), f"{name}: z {float(d['z'])} vs {z}"
    spec, ivar, norm = noisy_copies(np.asarray(d["sp_best"], float), z, N_COPIES, SEED)
    snr = median_snr(spec, ivar)
    lp, _, _ = score(spec)
    copies[name] = lp
    afe = dict(zip([str(x) for x in d["labels"]], d["best"], strict=True)).get("afe")
    lines.append(
        f"{name} ({path.name}, afe {'none' if afe is None else f'{afe:.3f}'}): norm {norm:.4f}, "
        f"median S/N of the copies {np.median(snr):.2f} (16-84% {np.percentile(snr, 16):.2f} to "
        f"{np.percentile(snr, 84):.2f}), above {SNR_MIN:g} in {np.mean(snr > SNR_MIN):.3f}"
    )
    hi = snr > SNR_MIN
    for tag in rescore.TAGS:
        p16, p50, p84 = np.percentile(lp[tag], [16, 50, 84])
        below = lp[tag] <= thr[tag]
        lines.append(
            f"  {tag:13s} median {p50:8.3f}, 16-84% {p16:8.3f} to {p84:8.3f}, "
            f"below threshold {below.mean():.3f} (S/N > {SNR_MIN:g} only {below[hi].mean():.3f})"
        )
    flag = {t: lp[t] <= thr[t] for t in rescore.TAGS}
    full = flag["6latent"] & flag["10latent"] & flag["15latent"]
    cont = flag["cont10latent"] & flag["cont15latent"]
    lines.append(f"  full vote (6, 10, 15) {full.mean():.3f}, continuum vote (cont10, cont15) "
                 f"{cont.mean():.3f}")  # fmt: skip

text = "\n".join(lines) + "\n"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "flow_copies.txt").write_text(text)
print(text)

# %% log p of the copies per flow, with the threshold and the observed log p
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from hubersed.plotting.style import use_apj_style  # noqa: E402

use_apj_style()
COLOURS = {"M1": "#257de0", "M2": "#f47230", "M2a0": "#00b894"}  # first three palette slots
TITLES = {"6latent": "6", "10latent": "10", "15latent": "15", "cont10latent": "cont10",
          "cont15latent": "cont15"}  # fmt: skip
fig, axes = plt.subplots(1, len(rescore.TAGS), figsize=(7.1, 1.9), sharey=True)
for ax, tag in zip(axes, rescore.TAGS, strict=True):
    vals = [lp[tag] for lp in copies.values()] + [obs_lp[tag], [thr[tag]]]
    lo, hi = min(np.min(v) for v in vals), max(np.max(v) for v in vals)
    edges = np.linspace(lo, hi, 31)
    for name, lp in copies.items():
        ax.hist(lp[tag], bins=edges, histtype="step", lw=1.2, color=COLOURS[name], label=name)
    ax.axvline(thr[tag], color="k", ls="--", lw=0.8, label="threshold")
    ax.axvline(obs_lp[tag][0], color="k", ls="-", lw=0.8, label="observed")
    ax.set_title(TITLES[tag])
    ax.set_xlabel(r"$\log p$")
axes[0].set_ylabel("copies")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(labels),
           frameon=False)  # fmt: skip
fig.savefig(OUT / "flow_copies.png")
