"""Recompute the screening flags of the old scored sample from committed rules and compare.

The 2026-09 screening code was not kept, only its flags. This recomputes each flag for the
113,880 spectra that pass steps 1-4 of 2026-11-10_prescreen_replay and compares it with the saved
flag, then applies the recomputed chain and compares the result with prescreened_sample_v1.npz.
Rules: Gaia as in the replay; SGA-2020 r_ell <= 1 in a 0.25 deg box (sky_screens); weak gas,
fewer than NSPECIES_MIN forbidden species (line_screen.forbidden), counted only for PSF type;
BPT AGN (line_screen.bpt); shred, another target within 10 proper kpc and |dz| < 0.002 (Planck18,
build_cont_outlier_sample). The adopted shred pool is every DR1 SV3 bright catalog target, with the
catalog positions and redshifts; other pools are listed for comparison.
COMMAND: ``uv run python experiments/2026-11-20_survey_screen/validate.py``.
OUTPUT: results/2026-11-20_survey_screen/validate.txt and validate.npz.
RESULT: SGA, weak-gas and BPT flags match exactly. The adopted shred rule differs on 5 pairs at
9.91-10.05 kpc, with no single cutoff matching the saved flags, so the chain keeps 104,991 against
104,990 (2 extra, 1 missing; TARGETIDs in validate.txt).
Assumptions: the 2026-09 shred code is lost; SGA from the SGA-2020 file, not the Data Lab table.
"""

# ruff: noqa: E402
raise SystemExit(
    "Retired 2026-12-12: the Gaia DR3, SGA and PSF weak-gas screens are dropped; the sample "
    "cuts are in experiments/2026-12-12_factorized_outlier_flows/sample.py. The BPT AGN screen is "
    "retired too. The shred code here is kept as the reference for that cut."
)
