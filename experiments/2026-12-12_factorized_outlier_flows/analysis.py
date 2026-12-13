"""Which DESI galaxies does the baseline mock prior not reproduce, and is it the continuum or the lines?

QUESTION: at FDR 5% (BH on conformal p-values of -log p(s_cont15) p(s_15 | s_cont15)), which DESI
galaxies are outliers, and does the continuum or the lines-given-continuum part flag them?
HYPOTHESIS: flags concentrate in the lines-given-continuum part (fixed N/O, no DIG, no AGN in mocks).
INPUTS: results/2026-12-12_factorized_outlier_flows/flows.pt and latents.npz (fit.py, on
mocks_cue_sigma_v2).
SEED: 0 (fit.py).
COMMAND: ``uv run python experiments/2026-12-12_factorized_outlier_flows/analysis.py``.
RESULT: pending.
FIGURES: loss.png.
"""

import matplotlib.pyplot as plt
import torch

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-12_factorized_outlier_flows"
flows = torch.load(OUT / "flows.pt", weights_only=False)

# %% Loss curves: mean negative log likelihood per epoch on the fit and stop sets; the dot marks
# the epoch that is kept.
names = [k for k in ("cont", "lines") if k in flows]
fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 3.5), squeeze=False)
for ax, k in zip(axes[0], names, strict=True):
    h, e = flows[k]["history"], flows[k]["best_epoch"]
    ax.plot(h["fit"], label="fit")
    ax.plot(h["stop"], label="stop")
    ax.plot(e, h["stop"][e], "ko")
    title = {
        "cont": "q_c(s_cont15)",
        "lines": "q_fc(s_15 | s_cont15)",
    }
    ax.set(title=title[k], xlabel="epoch")
axes[0, 0].set_ylabel("NLL")
axes[0, 0].legend()
fig.tight_layout()
fig.savefig(OUT / "loss.png", dpi=150)
