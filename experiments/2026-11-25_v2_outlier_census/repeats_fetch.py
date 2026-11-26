"""Fetch every DESI DR1 coadd spectrum of the v2 outliers that have no repeat row yet.

Runs main() of experiments/2026-11-24_outlier_census/repeats_fetch.py on this folder's sample.tsv.
INPUTS: results/2026-11-25_v2_outlier_census/sample.tsv (sample.py).
COMMAND: from the repository root,
``uv run --no-project --python 3.13 --with sparclclient --with "numpy>=2" --with "pandas>=2.2"
python experiments/2026-11-25_v2_outlier_census/repeats_fetch.py``.
OUTPUT: results/2026-11-25_v2_outlier_census/sparcl_spectra.npz.
"""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CENSUS = HERE.parent / "2026-11-24_outlier_census" / "repeats_fetch.py"

if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("census_repeats_fetch", CENSUS)
    census = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(census)
    census.OUT = ROOT / "results" / HERE.name
    census.main()
