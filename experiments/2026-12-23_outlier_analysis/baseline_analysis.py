"""Classes of the baseline and UberSED outliers from measured rules, for the census table.

QUESTION: what kinds of galaxies does each model flag?
INPUTS: outliers.tsv, sample.npz, FastSpecFit v4.0, DESI spectra, baseline_200_labels.tsv (by eye).
SEED: 0, for the 200 baseline outliers to check by eye.
COMMAND: ``uv run python experiments/2026-12-23_outlier_analysis/baseline_analysis.py``.
RESULT: baseline 2,844 star-forming, 776 weak or no lines, 88 bad data, 208 other; UberSED 49, 7, 27, 22.
By eye, 10 of 185 star-forming or weak-lined are wrong, and all 4 neighbours are star-forming galaxies.
Assumptions: the rules cannot find AGN, supernovae, wrong redshifts or most faint stars.
FIGURES: baseline_200.pdf. Tables classes.ecsv (one row per galaxy) and census.ecsv (counts).
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table, join
from matplotlib.backends.backend_pdf import PdfPages

from hubersed.io.cutouts import fetch_cutout
from hubersed.io.desi import deredden, load_by_targetid, load_spectrum
from hubersed.paths import PATHS
from hubersed.plotting.spectra import spectrum_page
from hubersed.plotting.style import use_apj_style
from hubersed.sps.lsf import DESI_WAV

R = PATHS["RESULTS"]
OUT = R / "2026-12-23_outlier_analysis"
BPT = ("HBETA", "OIII_5007", "HALPHA", "NII_6584")
COLUMNS = {
    "METADATA": [
        "TARGETID",
        "RA",
        "DEC",
        "Z",
        "EBV",
        "FIBERFLUX_R",
        "FIBERTOTFLUX_R",
        "FIBERTOTFLUX_G",
    ],
    "SPECPHOT": ["FLUX_SYNTH_G", "FLUX_SYNTH_R"],
    "FASTSPEC": ["HALPHA_EW", *(f"{line}_FLUX{x}" for line in BPT for x in ("", "_IVAR"))],
}

# %% Catalogue of the quality-cut sample. The colour offset is the spectrum minus the image in the fibre
sample = np.load(R / "2026-12-12_factorized_outlier_flows" / "sample.npz")["target_id"]
with fits.open(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits") as h:
    keep = np.isin(h["METADATA"].data["TARGETID"], sample)
    cat = Table({c: h[hdu].data[c][keep] for hdu, names in COLUMNS.items() for c in names})
cat["neighbour_share"] = 1 - cat["FIBERFLUX_R"] / cat["FIBERTOTFLUX_R"]
cat["colour_offset"] = -2.5 * np.log10(
    cat["FLUX_SYNTH_G"] / cat["FLUX_SYNTH_R"] * cat["FIBERTOTFLUX_R"] / cat["FIBERTOTFLUX_G"]
)
low, high = np.percentile(cat["colour_offset"], [0.05, 99.95])

# %% The flagged galaxies, with the S/N of their mean flux at 3650-4300 A
flagged = Table.read(R / "2026-12-14_ubersed_mocks" / "outliers.tsv", format="ascii.tab")
flagged.rename_column("target_id", "TARGETID")
t = join(flagged.filled(""), cat, "TARGETID")
assert len(t) == len(flagged)
blue = (DESI_WAV > 3650) & (DESI_WAV < 4300)
with ThreadPoolExecutor(8) as pool:
    spectra = pool.map(load_by_targetid, t["TARGETID"].tolist())
    t["blue_snr"] = [(f[blue] * w[blue]).sum() / np.sqrt(w[blue].sum()) for f, w, _, _ in spectra]

# %% The rules, first match wins. BPT curves of Kewley et al. (2001) and Kauffmann et al. (2003)
snr = {line: t[f"{line}_FLUX"] * np.sqrt(t[f"{line}_FLUX_IVAR"]) for line in BPT}
bpt = np.min(list(snr.values()), axis=0) >= 3
with np.errstate(divide="ignore", invalid="ignore"):
    x = np.log10(t["NII_6584_FLUX"] / t["HALPHA_FLUX"])
    y = np.log10(t["OIII_5007_FLUX"] / t["HBETA_FLUX"])
    kewley = (x >= 0.47) | (y > 0.61 / (x - 0.47) + 1.19)
    kauffmann = (x >= 0.05) | (y > 0.61 / (x - 0.05) + 1.3)
rules = {
    "neighbour": t["neighbour_share"] > 0.5,
    "bad data": (t["blue_snr"] < -3) | (t["colour_offset"] < low) | (t["colour_offset"] > high),
    "LINER-like": bpt & kewley,
    "composite": bpt & kauffmann,
    "star-forming": (t["HALPHA_EW"] >= 3) & (snr["HALPHA"] >= 3),
    "no Halpha": t["HALPHA_FLUX_IVAR"] == 0,
}
t["class"] = np.select(list(rules.values()), list(rules), "weak or no lines")

# %% Counts per class, model and cut
census = Table({"class": [*rules, "weak or no lines"]})
for run in ("baseline", "ubersed"):
    for cut in ("continuum", "lines"):
        census[f"{run}_{cut}"] = [
            ((t["class"] == c) & (t[run] == cut)).sum() for c in census["class"]
        ]
census.write(OUT / "census.ecsv", overwrite=True)
print(f"colour offset {low:.2f} to {high:.2f}", census)

# %% 200 random baseline outliers to check by eye, one per page
pick = np.random.default_rng(0).choice(np.flatnonzero(t["baseline"] != ""), 200, replace=False)
t["page"] = 0
t["page"][pick] = np.arange(1, 201)
t["TARGETID", "baseline", "ubersed", "class", "page", "Z", "neighbour_share", "colour_offset", "blue_snr",
  "HALPHA_EW"].write(OUT / "classes.ecsv", overwrite=True)  # fmt: skip
use_apj_style()
with PdfPages(OUT / "baseline_200.pdf") as pdf:
    for row in t[pick]:
        jpg = OUT / "cutouts" / f"{row['TARGETID']}.jpg"
        fetch_cutout(jpg, row["RA"], row["DEC"])
        spectrum = deredden(load_spectrum(row["TARGETID"]), row["EBV"])
        fig = spectrum_page(spectrum, str(row["TARGETID"]), plt.imread(jpg))
        pdf.savefig(fig)
        plt.close(fig)

# %% The rules against the labels by eye, which were given without seeing the classes
labels = join(
    Table.read(OUT / "baseline_200_labels.tsv", format="ascii.tab"), t["TARGETID", "class"]
)
for pair, n in sorted(Counter(zip(labels["class"], labels["eye"], strict=True)).items()):
    print(*pair, n)
