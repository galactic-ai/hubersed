"""Pages and a table to tag 1,429 baseline outliers by eye, for the census table.

QUESTION: which baseline outliers are real, and what are they?
INPUTS: classes.ecsv, review_105.tsv, FastSpecFit METADATA, DESI spectra and Legacy Surveys cutouts.
COMMAND: ``uv run python experiments/2026-12-23_outlier_analysis/tagging_set.py``.
RESULT: all of the continuum cut and the small classes of the line cut, without the 105 tagged before.
FIGURES: tagging/<class>.pdf. Page n is the row with that class and page n in baseline_tags.tsv.
"""

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table, join
from matplotlib.backends.backend_pdf import PdfPages

from hubersed.io.cutouts import fetch_cutout
from hubersed.io.desi import deredden, load_spectrum
from hubersed.paths import PATHS
from hubersed.plotting.spectra import spectrum_page
from hubersed.plotting.style import use_apj_style

OUT = PATHS["RESULTS"] / "2026-12-23_outlier_analysis"
TAGS = OUT / "baseline_tags.tsv"
(OUT / "tagging").mkdir(exist_ok=True)
# Kinds of review_105.tsv. The other classes have no matching kind and stay blank
KIND = {
    "star-forming": "emission_line",
    "weak or no lines": "early_type",
    "bad data": "data",
    "composite": "composite",
}

# %% The galaxies, numbered within each class
t = Table.read(OUT / "classes.ecsv")
t["baseline"] = t["baseline"].filled("")
tagged = np.isin(t["TARGETID"], Table.read(OUT / "review_105.tsv", format="ascii.tab")["target_id"])
big = np.isin(t["class"], ["star-forming", "weak or no lines"])
t = t[~tagged & ((t["baseline"] == "continuum") | ((t["baseline"] == "lines") & ~big))]
t.rename_columns(["TARGETID", "baseline"], ["target_id", "cut"])
t["page"] = 0
for name in np.unique(t["class"]):
    t["page"][t["class"] == name] = np.arange(1, (t["class"] == name).sum() + 1)
t["kind"] = [KIND.get(name, "") for name in t["class"]]
t["note"] = ""
t.sort(["class", "page"])

# %% The table to edit. It is written once, so a rerun does not remove tags
if not TAGS.exists():
    t["class", "page", "target_id", "cut", "kind", "note"].write(TAGS, format="ascii.tab")

# %% One PDF per class, corrected for Milky Way dust
meta = Table.read(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits",
                  hdu="METADATA")["TARGETID", "RA", "DEC", "EBV"]  # fmt: skip
meta.rename_column("TARGETID", "target_id")
t = join(t, meta, "target_id")
t.sort(["class", "page"])
use_apj_style()
for name in np.unique(t["class"]):
    with PdfPages(OUT / "tagging" / f"{name.replace(' ', '_')}.pdf") as pdf:
        for row in t[t["class"] == name]:
            jpg = OUT / "cutouts" / f"{row['target_id']}.jpg"
            fetch_cutout(jpg, row["RA"], row["DEC"])
            spectrum = deredden(load_spectrum(row["target_id"]), row["EBV"])
            fig = spectrum_page(spectrum, str(row["target_id"]), plt.imread(jpg))
            pdf.savefig(fig)
            plt.close(fig)
