"""Write an empty visual_labels.txt with one line per census figure that has no gallery92 tag.

Each line is ``NNN. `` with NNN the figure number, for the visual tag to be typed after it.
Refuses to overwrite an existing file.
INPUTS: results/2026-11-24_outlier_census/sample.tsv (sample.py).
COMMAND: ``uv run python experiments/2026-11-24_outlier_census/labels_template.py``.
OUTPUT: experiments/2026-11-24_outlier_census/visual_labels.txt.
"""

from pathlib import Path

import pandas as pd

from hubersed.paths import PATHS

SAMPLE = PATHS["RESULTS"] / "2026-11-24_outlier_census" / "sample.tsv"
LABELS = Path(__file__).with_name("visual_labels.txt")


def main():
    """Write the template."""
    if LABELS.exists():
        raise FileExistsError(LABELS)
    df = pd.read_csv(SAMPLE, sep="\t", keep_default_na=False)
    nn = [k for k, c in enumerate(df["gallery92_class"], 1) if c == ""]
    LABELS.write_text("".join(f"{k:03d}. \n" for k in nn))
    print(f"wrote {len(nn)} lines to {LABELS}")


if __name__ == "__main__":
    main()
