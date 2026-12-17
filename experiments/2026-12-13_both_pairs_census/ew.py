"""Band EWs with errors of the emission_line outliers and of every MILES + Cue training mock.

SUPERSEDED: the census tags are redone from 2026-12-17_outlier_cutouts; the code is in the git history.

The estimator of 2026-11-14_emline_outlier_coverage/lines.py (hubersed.detect.lines), the same on
both sides. DESI errors come from ivar; the mocks are noiseless. The mock fluxes are maggies, so
f_lambda is flux / wavelength^2 as in lines.py. Also the good-pixel fraction of the Halpha and
[OIII]5007 bands of each DESI spectrum, for the masked_gap subclass of emline.py.
INPUTS: results/2026-12-13_both_pairs_census/rules.tsv (rules.py), data/datasets/desi_sv3_bright_v1,
data/prospector_model/prospector_miles_cue_train_500000_seed1.h5.
COMMAND: ``uv run python experiments/2026-12-13_both_pairs_census/ew.py``.
OUTPUT: results/2026-12-13_both_pairs_census/ew.npz.
"""

raise SystemExit("Superseded: see experiments/2026-12-17_outlier_cutouts.")
