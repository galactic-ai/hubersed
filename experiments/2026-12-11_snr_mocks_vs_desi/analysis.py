"""Compare the median S/N of the sigma-noised baseline mocks and the DESI parent by z and log10 A.

QUESTION: does median S/N of mocks_cue_sigma_v1 match the BGS parent within each z, log10 A cell?
HYPOTHESIS: yes in each cell, since the sigma flow draws the noise from log10 A alone.
INPUTS: data/datasets/mocks_cue_sigma_v1; data/datasets/desi_sv3_bright_v1 with the parent
TARGETIDs of results/2026-11-20_bgs_parent_selection/parent_bgs.npz; cell edges from
data/datasets/desi_bgs_logsigma_v1 as in experiments/2026-12-11_sigma_flow/mock_noise.py.
SEED: none.
COMMAND: ``uv run python experiments/2026-12-11_snr_mocks_vs_desi/analysis.py``
RESULT: 2026-12-11. S/N <= 3 is 0.546 of the DESI parent, 0.493 of mocks; middle log A cells agree
within 0.06; faintest cells 0.96-0.97 vs 0.99, brightest high-z cell 0.035 vs 0.101.
FIGURES: snr_grid.png; table snr_grid.txt (S/N <= 3 fraction and counts per cell).
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from astropy.table import Table

from hubersed.detect.quantities import median_snr
from hubersed.io.parquet import iter_batches, read_columns
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

D = PATHS["DATA"] / "datasets"
OUT = PATHS["RESULTS"] / "2026-12-11_snr_mocks_vs_desi"
OUT.mkdir(parents=True, exist_ok=True)
use_apj_style()


def snr_z_loga(dataset, target_id=None):
    """Return the median S/N, z and log10 A of every spectrum in a dataset."""
    snr, z, loga = [], [], []
    for b in iter_batches(
        dataset, ["spec", "w", "z", "norm"], target_id=target_id, batch_size=4096
    ):
        snr.append(median_snr(torch.from_numpy(b["spec"]), torch.from_numpy(b["w"])).numpy())
        z.append(b["z"])
        loga.append(np.log10(b["norm"]))
    return np.concatenate(snr), np.concatenate(z), np.concatenate(loga)


parent = np.load(PATHS["RESULTS"] / "2026-11-20_bgs_parent_selection" / "parent_bgs.npz")[
    "targetid"
]
sets = {
    "desi": snr_z_loga(D / "desi_sv3_bright_v1", parent),
    "mocks": snr_z_loga(D / "mocks_cue_sigma_v1"),
}
ref = read_columns(D / "desi_bgs_logsigma_v1", ["z_true", "norm"])
z_edges = np.percentile(ref["z_true"], np.linspace(0, 100, 4))
a_edges = np.percentile(np.log10(ref["norm"]), np.linspace(0, 100, 6))

# %% one panel per cell; values beyond the outer edges go to the end cells, S/N < 0.01 to the
# first bin
rows = [{"z_cell": -1, "logA_cell": -1}]  # all spectra
for k, (snr, _, _) in sets.items():
    rows[0][f"n_{k}"], rows[0][f"snr_le3_{k}"] = snr.size, np.mean(snr <= 3)
bins = np.logspace(-2, 3, 50)
fig, axes = plt.subplots(3, 5, figsize=(7.1, 4.6), sharex=True, sharey=True)
for i in range(3):
    for j in range(5):
        ax, row = axes[i, j], {"z_cell": i, "logA_cell": j}
        for (k, (snr, z, loga)), color in zip(sets.items(), ("k", "C0"), strict=True):
            cell = (np.digitize(z, z_edges[1:-1]) == i) & (np.digitize(loga, a_edges[1:-1]) == j)
            x = snr[cell]
            ax.hist(
                np.clip(x, bins[0], None),
                bins,
                density=True,
                histtype="step",
                color=color,
                label={"desi": "DESI parent"}.get(k, k),
            )
            row[f"n_{k}"], row[f"snr_le3_{k}"] = x.size, np.mean(x <= 3)
        rows.append(row)
        ax.axvline(3, ls="--", color="C3", lw=0.8)
        ax.set_xscale("log")
        if i == 0:
            ax.set_title(f"log A {a_edges[j]:.2f}-{a_edges[j + 1]:.2f}", fontsize=7)
        if j == 0:
            ax.set_ylabel(f"z {z_edges[i]:.2f}-{z_edges[i + 1]:.2f}\ndensity", fontsize=7)
for ax in axes[-1]:
    ax.set_xlabel("median S/N")
axes[0, 0].legend(fontsize=6, frameon=False)
fig.savefig(OUT / "snr_grid.png", dpi=200, bbox_inches="tight")

table = Table(rows)
table.meta["comments"] = [
    "cell -1 is all spectra",
    f"z edges {z_edges.round(3).tolist()}",
    f"log10 A edges {a_edges.round(3).tolist()}",
]
fmt = {"snr_le3_desi": "%.3f", "snr_le3_mocks": "%.3f"}
table.write(OUT / "snr_grid.txt", format="ascii.fixed_width_two_line", formats=fmt, overwrite=True)
