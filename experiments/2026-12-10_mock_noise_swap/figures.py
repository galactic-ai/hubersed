"""Figures of the noise swap: each mock under our noise and under the closest DESI spectrum's noise.

QUESTION: what do the reconstructions of the 10 swap mocks look like under the two noises?
HYPOTHESIS: none registered; a visual look.
INPUTS: results/2026-12-10_mock_noise_swap/swap.npz; data/datasets/desi_sv3_bright_v1.
SEED: none.
COMMAND: ``uv run python experiments/2026-12-10_mock_noise_swap/figures.py``.
RESULT: figures only.
FIGURES: results/2026-12-10_mock_noise_swap/<NN>_<target_id>.png, NN the mock's row in swap.npz.
Assumptions: observed frame; the 10latent reconstruction stands for the five encoders.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from hubersed.io.desi import load_by_targetid
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

OUT = PATHS["RESULTS"] / "2026-12-10_mock_noise_swap"
TAG = "10latent"

# %%
d = np.load(OUT / "swap.npz")
wave = d["wave"]
use_apj_style()
for k, tid in enumerate(d["target_id"]):
    flux_d, _, _, got = load_by_targetid(int(d["desi_target_id"][k]))
    assert got == d["desi_target_id"][k], (got, d["desi_target_id"][k])
    fig, ax = plt.subplots(
        5,
        1,
        figsize=(14, 11),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 2, 1, 2, 1], "hspace": 0},
    )
    spec_d = flux_d[: wave.size] / float(d["desi_norm"][k])
    ax[0].plot(wave, spec_d, color="0.6", lw=0.5, label=f"DESI {d['desi_target_id'][k]}")
    ax[0].plot(wave, d["flux"][k], color="k", lw=0.6, label="noise-free mock")
    ax[0].legend(loc="upper right", fontsize=9)
    for row, which, label in ((1, "ours", "our noise"), (3, "desi", "DESI noise")):
        spec, w = d[f"spec_{which}"][k], d[f"w_{which}"][k]
        recon, valid = d[f"recon_{which}_{TAG}"][k], d[f"valid_{which}_{TAG}"][k]
        ax[row].plot(wave[w > 0], spec[w > 0], color="0.6", lw=0.5, label=label)
        ax[row].plot(wave[valid], recon[valid], color="C0", lw=0.6, label=f"{TAG} reconstruction")
        ax[row].legend(loc="upper right", fontsize=9)
        use = (w > 0) & valid
        chi = (spec[use] - recon[use]) * np.sqrt(w[use])
        ax[row + 1].plot(wave[use], chi, color="C0", lw=0.4)
        for y in (-2, 2):
            ax[row + 1].axhline(y, color="k", ls="--", lw=0.6)
        ax[row + 1].set_ylim(-5, 5)
        ax[row + 1].set_ylabel(r"$\chi$")
    for row in (0, 1, 3):
        ax[row].set_ylabel(r"normalized $f_\lambda$")
    ax[-1].set_xlabel(r"observed wavelength [\AA]")
    ax[0].set_title(f"mock {tid}   z {d['z'][k]:.3f}", fontsize=12)
    fig.savefig(OUT / f"{k:02d}_{tid}.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
