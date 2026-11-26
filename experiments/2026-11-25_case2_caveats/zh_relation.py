"""Does the MIST2 [Z/H] - [Fe/H] table follow [Z/H] = [Fe/H] + log10(1 - x + x 10^[alpha/Fe])?

QUESTION: for x = 0.687490, the value Stoffers+26 (CERIDWEN, arXiv:2609.30145) adopt for the MIST
abundance pattern, how far is the closed form from the [Z/H] - [Fe/H] of the MIST2 MESA models
(results/2026-11-01_poco_repeats/mist2_zh.txt, from mist2_zh.py)?
HYPOTHESIS: none; a check of the conversion the case study quotes.
INPUTS: results/2026-11-01_poco_repeats/mist2_zh.txt.
SEED: none.
COMMAND: ``uv run --no-sync python experiments/2026-11-25_case2_caveats/zh_relation.py``.
RESULT: 2026-11-25. The closed form with x = 0.687490 gives the MIST2 [Z/H] - [Fe/H] at all 85 grid
points to better than 5e-5 dex: -0.1271, 0, +0.1468, +0.3095, +0.4842 at [alpha/Fe] = -0.2 to +0.6.
FIGURES: results/2026-11-25_case2_caveats/zh_relation.txt.
"""

import numpy as np

from hubersed.paths import PATHS

X_ALPHA = 0.687490
TABLE = PATHS["RESULTS"] / "2026-11-01_poco_repeats" / "mist2_zh.txt"
OUT = PATHS["RESULTS"] / "2026-11-25_case2_caveats" / "zh_relation.txt"

t = np.loadtxt(TABLE, skiprows=1, comments="[")
afe, offset = t[:, 1], t[:, 5]
closed = np.log10(1 - X_ALPHA + X_ALPHA * 10**afe)
lines = [
    f"x_alpha = {X_ALPHA}; [alpha/Fe], MIST2 [Z/H]-[Fe/H] (median over [Fe/H]), closed form, max |diff|"
]
for a in np.unique(afe):
    sel = afe == a
    lines.append(f"{a:+.1f}  {np.median(offset[sel]):+.4f}  {closed[sel][0]:+.4f}  "
                 f"{np.abs(offset[sel] - closed[sel]).max():.4f}")  # fmt: skip
lines.append(f"all {len(t)} grid points: max |diff| {np.abs(offset - closed).max():.4f}")
OUT.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
