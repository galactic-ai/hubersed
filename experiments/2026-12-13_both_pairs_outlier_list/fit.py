"""Fit the flows of both latent pairs, five seeds each, on the S/N > 3 MILES + Cue mocks.

SUPERSEDED: the code moved to hubersed.detect.outlier_flows (run it with scripts/outlier_flows.py); it is in the git history.

CHANGE: from 2026-12-12_factorized_outlier_flows, adds the cont10 pair, q(cont10) and
q(10 | cont10), to the cont15 pair, and fits every flow with five seeds for a seed-mean score.
Since 5e597c6 it trains on the new MILES + Cue training mocks (90% fit, 10% stop), calibrates on
the separate DESI-redshift calibration mocks of 2026-12-13_desi_matched_mocks, and runs 1200 epochs.
COMMAND: ``uv run python scripts/outlier_flows.py results/2026-12-13_both_pairs_outlier_list split
--train data/latents/mocks_miles_cue_train prospector_noise_spec_miles_cue_{}latent_snr3.h5 --cal
data/latents/mocks_miles_cue_cal prospector_noise_spec_miles_cue_{}latent_snr3.h5 --desi
data/latents/desi_sv3_bright_v1 spender_spec_{}latent_snr3.h5``, then ``... fit <set> <seed>``.
"""

raise SystemExit("Superseded: use scripts/outlier_flows.py.")
