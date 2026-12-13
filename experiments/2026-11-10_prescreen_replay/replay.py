"""Replay the prescreen of prescreened_sample_v1.npz and find the step that drops each spectrum.

Steps 1 encoded (S/N > 3), 2 in the fastspecfit VAC, 3 VAC z in [0.01, 0.6], 4 z agrees within 0.01
(1 + z), 5 Gaia star, 6 SGA, 7 PSF morphology with no gas, 8 BPT AGN, 9 shredded photometry.
COMMAND: ``uv run python experiments/2026-11-10_prescreen_replay/replay.py``.
OUTPUT: results/2026-11-10_prescreen_replay/prescreen_steps.npz (step 0 kept, else the step).
"""

# ruff: noqa: E402
raise SystemExit(
    "Retired 2026-12-12: the Gaia DR3, SGA and PSF weak-gas screens are dropped; the sample "
    "cuts are in experiments/2026-12-12_factorized_outlier_flows/sample.py. The BPT AGN screen is "
    "retired too. The shred code here is kept as the reference for that cut."
)
