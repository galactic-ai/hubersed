"""Surviving stellar mass of 1000 posterior draws of refit step 9 or 10 (``--step``).

Runs main() of experiments/2026-11-07_emline_ladder_39627770174637084/mfrac.py with this folder's
fit.py, which has the same OUT, STEMS and build(step).
COMMAND: on the cluster, ``STEP=9 sbatch --export=ALL experiments/2026-11-25_emline_masked_broad/mfrac.slurm``.
OUTPUT: results/2026-11-25_emline_masked_broad/<STEMS[step]>/mfrac.npz.
"""

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name, path):
    """Load the file at ``path`` as module ``name``."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    ladder = load(
        "ladder_mfrac", HERE.parent / "2026-11-07_emline_ladder_39627770174637084" / "mfrac.py"
    )
    ladder.load_fit = lambda: load("refit_fit", HERE / "fit.py")
    ladder.main()
