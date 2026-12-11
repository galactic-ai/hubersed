"""Fraction of v2 mocks fainter than every BGS galaxy.

QUESTION: what fraction of v2 mocks has A below the faintest BGS-parent galaxy and the noise flow?
HYPOTHESIS: none registered.
INPUTS: data/datasets/mocks_cuev2_noised, desi_sv3_bright_v1; parent_bgs.npz;
data/desi_noise_spender_10latent_space.pt (noise-flow A).
SEED: none.
COMMAND: ``uv run python experiments/2026-12-10_mock_faint_fraction/analysis.py``.
RESULT: 2026-12-10, faint.txt. 42.5% below every BGS galaxy (log10 A < -0.951), 13% at z < 0.1
to 59% at z 0.5-0.6; 51.2% below the noise-flow 0.1th percentile.
FIGURES: none.
Assumptions: A is the column norm; edges are the BGS-parent minimum and noise-flow 0.1th percentile.
"""

# %%
import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import binned_statistic

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-10_mock_faint_fraction"
PARENT = PATHS["RESULTS"] / "2026-11-20_bgs_parent_selection" / "parent_bgs.npz"
OUT.mkdir(parents=True, exist_ok=True)


def read(name, columns):
    """Return ``columns`` of every row of the spender Parquet dataset ``name``."""
    files = sorted(str(f) for f in (PATHS["DATA"] / "datasets" / name / "data").glob("*.parquet"))
    ds = load_dataset("parquet", data_files=files, split="train", streaming=True, columns=columns)
    batches = list(ds.with_format("numpy").iter(100_000))
    return {c: np.concatenate([b[c] for b in batches]) for c in columns}


# %%
mock = read("mocks_cuev2_noised", ["norm", "z"])
desi = read("desi_sv3_bright_v1", ["norm", "target_id"])
parent = np.load(PARENT)["targetid"]
in_parent = np.isin(desi["target_id"], parent)
assert in_parent.sum() == parent.size and (mock["norm"] > 0).all()
A_flow = torch.load(PATHS["DATA"] / "desi_noise_spender_10latent_space.pt", map_location="cpu")
A_flow = A_flow["A"].numpy().ravel()
lm = np.log10(mock["norm"])
bgs_min = np.log10(desi["norm"][in_parent]).min()
flow_cut = np.percentile(np.log10(A_flow[A_flow > 0]), 0.1)
by_z = binned_statistic(
    mock["z"], (lm < bgs_min).astype(float), bins=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
)
(OUT / "faint.txt").write_text(
    f"below the BGS-parent minimum, log10 A {bgs_min:.3f}: {100 * (lm < bgs_min).mean():.2f}%\n"
    f"below the noise-flow 0.1th percentile, log10 A {flow_cut:.3f}: {100 * (lm < flow_cut).mean():.2f}%\n"
    "below the BGS-parent minimum in z bins of 0.1 from 0 to 0.6: "
    + ", ".join(f"{100 * f:.1f}%" for f in by_z.statistic)
    + "\n"
)
