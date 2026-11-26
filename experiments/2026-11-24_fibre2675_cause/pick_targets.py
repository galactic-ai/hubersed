"""Pick galaxies observed on a single sv3/bright fibre, for the fibre against repeat comparison.

A galaxy counts for a fibre when every one of its sv3/bright tile rows is on that fibre. Groups are
fibres 2675 and 2676 (next to the BADAMPZ block 2664-2674), fibre 2663 (on its other side), and a
random control of other single-fibre galaxies off petal 5 fibres 2650-2690.
INPUTS: results/2026-11-24_fibre2675_cause/fibres.npz (fibres.py).
COMMAND: ``uv run python experiments/2026-11-24_fibre2675_cause/pick_targets.py``.
OUTPUT: results/2026-11-24_fibre2675_cause/targets.npz (one array per group).
"""

import numpy as np

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-11-24_fibre2675_cause"
GROUPS = {"f2675": 2675, "f2676": 2676, "f2663": 2663}
N_CONTROL, SEED = 400, 0


def main():
    """Write the target lists."""
    r = np.load(OUT / "fibres.npz")
    tid, fib = r["tid"], r["fiber"]
    order = np.argsort(tid, kind="stable")
    tid, fib = tid[order], fib[order]
    uniq, start = np.unique(tid, return_index=True)
    lo = np.minimum.reduceat(fib, start)
    hi = np.maximum.reduceat(fib, start)
    single = lo == hi
    out = {g: uniq[single & (lo == f)] for g, f in GROUPS.items()}
    pool = uniq[single & ~((lo >= 2650) & (lo <= 2690))]
    out["control"] = np.sort(np.random.default_rng(SEED).choice(pool, N_CONTROL, replace=False))
    np.savez(OUT / "targets.npz", **out)
    print({g: v.size for g, v in out.items()}, f"pool {pool.size}")


if __name__ == "__main__":
    main()
