"""Do the v2 outliers without a repeat state stay outliers in their other DR1 spectra?

Runs main() of experiments/2026-11-24_outlier_census/repeats.py with the v2 flows and thresholds
(results/2026-11-09_mocks_v2_outliers/flows) and the same encoders.
QUESTION: for the v2 outliers of sample.tsv with a missing repeat state, do their other DR1 coadds
pass their branch's flag rule under the v2 flows?
HYPOTHESIS: none stated before the run.
INPUTS: results/2026-11-25_v2_outlier_census/{sample.tsv, sparcl_spectra.npz}; the latents,
encoders and functions of experiments/2026-11-20_bgs_rescore/rescore.py.
SEED: none.
COMMAND: ``uv run python experiments/2026-11-25_v2_outlier_census/repeats.py``.
OUTPUT: results/2026-11-25_v2_outlier_census/{repeats.csv, repeats.txt}.
"""

import importlib.util
import sys
from pathlib import Path

from hubersed.paths import PATHS

HERE = Path(__file__).resolve().parent
V2_FLOWS = PATHS["RESULTS"] / "2026-11-09_mocks_v2_outliers" / "flows"


def load(name, path):
    """Load the file at ``path`` as module ``name``."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    census = load("census_repeats", HERE.parent / "2026-11-24_outlier_census" / "repeats.py")
    census.OUT = PATHS["RESULTS"] / HERE.name
    base = census.rescore_module

    def rescore_v2():
        """Return the rescore module with flow_logp reading the v2 flows."""
        rs = base()
        logp = rs.flow_logp
        rs.flow_logp = lambda tag, lat, flows=V2_FLOWS: logp(tag, lat, flows)
        return rs

    census.rescore_module = rescore_v2
    census.main()
