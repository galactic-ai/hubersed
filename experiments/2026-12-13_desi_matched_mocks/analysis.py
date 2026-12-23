"""New MILES + Cue mocks: kept and S/N > 3 counts, and the calibration (z, S/N) against DESI.

QUESTION: how many training and calibration mocks pass the noise step and S/N > 3, and do the
S/N > 3 calibration mocks follow DESI's z and S/N?
HYPOTHESIS: the noise step's log10 A range cut depends on z, so the kept calibration mocks no
longer follow DESI's z; their S/N comes from the noise model and differs from DESI's.
INPUTS: data/datasets/mocks_miles_cue_{train,cal} (mocks.slurm); DESI z and S/N of the 12-12
quality-cut sample from the 12-13 both-pairs latents.npz.
SEED: none.
COMMAND: ``uv run python experiments/2026-12-13_desi_matched_mocks/analysis.py``.
RESULT: 2026-12-13, kept 254,515 of 500,000 training mocks (128,360 at S/N > 3) and 221,168 of
384,000 calibration mocks (127,548); calibration S/N > 3 median z 0.173 and S/N 13.8, DESI 0.196
and 4.5, so (z, S/N) weights stay. Assumptions: the median S/N of the encode step.
FIGURES: z_snr_cal_vs_desi.png.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import torch

from hubersed.detect.quantities import median_snr
from hubersed.io.parquet import iter_batches
from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-13_desi_matched_mocks"
N_SED = {"train": 500_000, "cal": 384_000}

# %% z and median S/N of every kept mock, with the S/N of the encode step
mocks = {}
for name, n in N_SED.items():
    z, snr = [], []
    for b in iter_batches(
        PATHS["DATA"] / "datasets" / f"mocks_miles_cue_{name}", ["spec", "w", "z"]
    ):
        z.append(b["z"])
        snr.append(median_snr(torch.from_numpy(b["spec"]), torch.from_numpy(b["w"])).numpy())
    z, snr = np.concatenate(z), np.concatenate(snr)
    mocks[name] = z[snr > 3], snr[snr > 3]
    print(f"{name}: {len(z):,} of {n:,} kept ({len(z) / n:.1%}), {(snr > 3).sum():,} at S/N > 3")

lat = np.load(PATHS["RESULTS"] / "2026-12-13_both_pairs_outlier_list" / "latents.npz")
sample = np.load(PATHS["RESULTS"] / "2026-12-12_factorized_outlier_flows" / "sample.npz")
desi = lat["desi_cov"][np.isin(lat["desi_tid"], sample["target_id"])].T
for label, (z, snr) in (("calibration, S/N > 3", mocks["cal"]), ("DESI", desi)):
    print(f"{label}: median z {np.median(z):.3f}, median S/N {np.median(snr):.1f}")

# %% figure: z and log10 S/N of the S/N > 3 calibration mocks and DESI
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
for i, (ax, xlabel) in enumerate(zip(axes, ("z", r"$\log_{10}$ median S/N"), strict=True)):
    cal, ref = mocks["cal"][i], desi[i]
    if i == 1:
        cal, ref = np.log10(cal), np.log10(ref)
    bins = np.linspace(min(cal.min(), ref.min()), max(cal.max(), ref.max()), 61)
    ax.hist(ref, bins, density=True, histtype="step", color="k", label=f"DESI ({len(ref):,})")
    ax.hist(
        cal,
        bins,
        density=True,
        histtype="step",
        color="C0",
        label=f"calibration mocks ({len(cal):,})",
    )
    ax.set(xlabel=xlabel, ylabel="density")
axes[0].legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "z_snr_cal_vs_desi.png", dpi=150)
