"""Spectra and cutouts of the 105 outliers of the UberSED mocks, one per page.

QUESTION: what are the outliers, and which are real?
INPUTS: scores.npz, sample.npz, FastSpecFit METADATA and review_105.tsv (classes by eye).
COMMAND: ``uv run python experiments/2026-12-23_outlier_analysis/analysis.py``.
RESULT: 46 left out (red cross), 8 unclear (yellow cross), 51 kept, 43 of them emission-line galaxies.
FIGURES: spectra.pdf.
"""

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from matplotlib.backends.backend_pdf import PdfPages

from hubersed.detect.outlier_flows import two_stage
from hubersed.io.cutouts import fetch_cutout
from hubersed.io.desi import deredden, load_spectrum
from hubersed.paths import PATHS
from hubersed.plotting.spectra import spectrum_page
from hubersed.plotting.style import use_apj_style

R = PATHS["RESULTS"]
OUT = R / "2026-12-23_outlier_analysis"
CUTOUTS = OUT / "cutouts"
CUTOUTS.mkdir(parents=True, exist_ok=True)

# %% The outliers, in the order of review_105.tsv
sample = np.load(R / "2026-12-12_factorized_outlier_flows" / "sample.npz")["target_id"]
groups = two_stage(np.load(R / "2026-12-14_ubersed_mocks" / "scores.npz"), sample)
order = np.concatenate(list(groups.values()))
review = Table.read(OUT / "review_105.tsv", format="ascii.tab")
assert np.array_equal(review["target_id"], order)
print(
    {k: len(v) for k, v in groups.items()},
    Counter(zip(review["crossed"], review["kind"], strict=True)),
)

# %% One page per outlier with its cutout, corrected for Milky Way dust
meta = Table.read(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits",
                  hdu="METADATA")["TARGETID", "RA", "DEC", "EBV"]  # fmt: skip
meta = {row["TARGETID"]: row for row in meta[np.isin(meta["TARGETID"], order)]}
use_apj_style()
with PdfPages(OUT / "spectra.pdf") as pdf:
    for t, crossed in zip(order, review["crossed"], strict=True):
        jpg = CUTOUTS / f"{t}.jpg"
        fetch_cutout(jpg, meta[t]["RA"], meta[t]["DEC"])
        spectrum = deredden(load_spectrum(t), meta[t]["EBV"])
        cross = {"no": None, "red": "r", "yellow": "gold"}[crossed]
        fig = spectrum_page(spectrum, str(t), plt.imread(jpg), cross)
        pdf.savefig(fig)
        plt.close(fig)
