"""Step 3. Score every mock and DESI row with the 20 flows of fit.py.

The score of a row under one flow is -log q of its latents (given the paired continuum latents for
the 15 and 10 sets). Writes scores.npz with, per set, the scores of each seed (seed, row) for the
mocks and for DESI. The primary score is the sum over the four sets of the five-seed mean.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_outlier_list/score.py``.
"""

import numpy as np
import torch

from hubersed.detect.flow_model import build_flow
from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-13_both_pairs_outlier_list"
SETS = ("cont15", "15", "cont10", "10")
SEEDS = range(5)


def score(name, seed, lat, sample):
    """Return -log q of every row of one sample under the flow of one set and seed."""
    d = torch.load(OUT / f"flow_{name}_s{seed}.pt", weights_only=False)
    s, ctx = d["settings"], d["context"]
    x = torch.from_numpy(lat[f"{sample}_{name}"])
    c = None if ctx is None else torch.from_numpy(lat[f"{sample}_{ctx}"])
    flow = build_flow(
        "nsf",
        x.shape[1],
        s["hidden"],
        s["n_transforms"],
        s["num_bins"],
        context_features=None if c is None else c.shape[1],
    )
    flow.load_state_dict(d["state"])
    flow.eval()
    with torch.no_grad():
        return torch.cat(
            [
                -flow.log_prob(x[i : i + 20000], context=None if c is None else c[i : i + 20000])
                for i in range(0, len(x), 20000)
            ]
        ).numpy()


lat = np.load(OUT / "latents.npz")
out = {"mock_tid": lat["mock_tid"], "mock_part": lat["mock_part"], "desi_tid": lat["desi_tid"]}
for name in SETS:
    for sample in ("mock", "desi"):
        out[f"{sample}_{name}"] = np.stack([score(name, seed, lat, sample) for seed in SEEDS])
np.savez(OUT / "scores.npz", **out)
primary = sum(out[f"desi_{name}"].mean(0) for name in SETS)
print(
    f"DESI primary score: median {np.median(primary):.2f}, 99.9th percentile "
    f"{np.percentile(primary, 99.9):.2f}"
)
