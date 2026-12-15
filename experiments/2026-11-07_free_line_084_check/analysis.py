"""Bounded-EW free line columns of the prospector fork on 39627770174637084 at one parameter point.

SUPERSEDED: the free line columns are retired; the code is in the git history.

QUESTION: on real data, does the fork's box probability P_B of each block of free columns agree
with an independent value, how large are the blocks, and what does a prediction cost?
HYPOTHESIS: |ln P_B - reference| < 0.01 for blocks of 1-2 and within 3 Monte Carlo errors for
larger blocks (10^7 draws). The broad H column joins most columns into one block.
INPUTS: the 10-13 max-L point (_pred.npz `best`), 10-15 map_free.npz broad widths,
results/2026-11-06_line_ew_prior/ion_limits.json. C3K_ER Cue, afe 0.
SEED: numpy default_rng 0 for the Monte Carlo reference.
COMMAND: from the repository root, with the fork working copy first on the path,
``PYTHONPATH=<C3K_ER fsps site>:$HOME/Astronomy_Research/prospector:experiments/2026-10-13_nautilus_resolution_matrix
SPS_HOME=<fsps> uv run --no-sync python
experiments/2026-11-07_free_line_084_check/analysis.py``.
RESULT: 2026-11-07, check.txt. All 8 blocks pass (1-2 to 3e-11, 3 within 1.2 MC sigma). Blocks
[3, 3, 2, 1 x 5], broad H joins only [NeIII] and [NII] broad. 45 ms per prediction against 39 ms.
Assumptions: one parameter point; broad widths 86-88 km/s (wider broad lines make larger blocks).
FIGURES: results/2026-11-07_free_line_084_check/check.txt.
"""

raise SystemExit("Superseded: the free line columns are retired.")
