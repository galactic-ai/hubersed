"""Why does ladder step 5 reject about 3% of prior draws?

SUPERSEDED: ladder step 5 is retired with the split line widths; the code is in the git history.

QUESTION: which exception rejects the step 5 draws (0.967 and 0.969 finite first batches in two
checks, against 1.000 in steps 3 and 4), and in which part of the prior?
INPUTS: fit.build(5) (same data, model and Cue as the step 5 fit), 1024 unit-cube draws.
SEED: numpy default_rng(1).
COMMAND: through reject.slurm (one skx-dev node, the fit.py node pool).
RESULT: pending.
FIGURES: results/2026-11-07_emline_ladder_39627770174637084/reject_step5.txt.
"""

raise SystemExit("Superseded: ladder step 5 is retired.")
