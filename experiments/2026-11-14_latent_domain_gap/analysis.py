"""How far are mock latents from DESI latents, per encoder and mock set?

QUESTION: what is the MMD^2 between DESI latents and each mock set's latents, against the value for
two DESI samples, for old (S/N-flow) and new (sigma-flow) mock noise?
HYPOTHESIS: sigma-flow noise brings the baseline mocks closer to DESI than S/N-flow noise does
(lower MMD^2); a scratch coverage test on the cont encoders (2026-12-12) pointed the other way.
INPUTS: data/latents/spender_spec_<enc>latent_snr3.h5 (DESI); mocks in data/latents/mocks_v2 (v2,
S/N-flow noise), noised_cue_meanzero_wide (baseline, S/N-flow noise, the 310's) and mocks_cue_sigma_v1
(baseline, sigma-flow noise); all S/N > 3.
SEED: 0.
COMMAND: ``uv run python experiments/2026-11-14_latent_domain_gap/analysis.py``.
RESULT: 2026-12-12, mmd.txt. MMD^2 0.35-0.61 for every encoder and mock set against 2-4e-5 for two
DESI samples. Baseline with S/N noise is closest in all five encoders (0.35-0.50); sigma noise
0.37-0.54 does not bring the mocks closer; v2 0.42-0.61.
FIGURES: latent_pca.png (DESI and mock 68/95% contours on the first two DESI principal components);
mmd.txt.
"""

import corner
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA

from hubersed.detect.quantities import mmd2
from hubersed.io.latents import load_latents
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

L = PATHS["DATA"] / "latents"
OUT = PATHS["RESULTS"] / "2026-11-14_latent_domain_gap"
OUT.mkdir(parents=True, exist_ok=True)
ENCODERS = ("6", "10", "15", "cont10", "cont15")
MOCKS = {
    "v2, S/N noise": "mocks_v2/prospector_noise_spec_cuev2_{}latent_snr3.h5",
    "baseline, S/N noise": "noised_cue_meanzero_wide/prospector_noise_spec_cue_{}latent_snr3.h5",
    "baseline, sigma noise": "mocks_cue_sigma_v1/prospector_noise_spec_cue_sigma_{}latent_snr3.h5",
}
N = 10_000
use_apj_style()


# %% One space and one kernel per encoder: latents standardised by DESI, Gaussian kernel with the
# median pairwise distance of the DESI sample as its width. A second, disjoint DESI sample gives
# the MMD^2 of one distribution at this N.
rows = []
fig, axes = plt.subplots(len(MOCKS), len(ENCODERS), figsize=(7.1, 4.6))
for j, enc in enumerate(ENCODERS):
    rng = np.random.default_rng(0)
    desi = load_latents(L / f"spender_spec_{enc}latent_snr3.h5")[0]
    mu, sd = desi.mean(0), desi.std(0)
    idx = rng.permutation(len(desi))
    d1, d2 = ((desi[idx[k * N : (k + 1) * N]] - mu) / sd for k in (0, 1))
    gamma = 1 / (2 * np.median(pdist(d1)) ** 2)
    rows.append({"encoder": enc, "set": "DESI (null)", "mmd2": mmd2(d1, d2, gamma)})
    pca = PCA(2).fit(d1)
    for i, (name, pattern) in enumerate(MOCKS.items()):
        mock = load_latents(L / pattern.format(enc))[0]
        m = (mock[rng.choice(len(mock), N, replace=False)] - mu) / sd
        rows.append({"encoder": enc, "set": name, "mmd2": mmd2(d1, m, gamma)})

        ax = axes[i, j]
        p_desi, p_mock = pca.transform(d1), pca.transform(m)
        both = np.vstack([p_desi, p_mock])
        extent = list(zip(both.min(0), both.max(0), strict=True))
        for p, color in ((p_desi, "k"), (p_mock, "C0")):
            corner.hist2d(
                *p.T,
                ax=ax,
                color=color,
                bins=50,
                range=extent,
                levels=(0.68, 0.95),
                plot_datapoints=False,
                plot_density=False,
                no_fill_contours=True,
            )
        ax.set_xticks([])
        ax.set_yticks([])
        if i == 0:
            ax.set_title(f"{enc}latent", fontsize=7)
        if j == 0:
            ax.set_ylabel(name, fontsize=6)
fig.legend(
    handles=[axes[0, 0].plot([], [], c)[0] for c in ("k", "C0")],
    labels=["DESI", "mocks"],
    loc="upper center",
    bbox_to_anchor=(0.5, 1.04),
    ncol=2,
    fontsize=7,
    frameon=False,
)
fig.savefig(OUT / "latent_pca.png", dpi=200, bbox_inches="tight")

table = Table(rows)
table["mmd2"].format = ".5f"
table.meta["comments"] = [f"N {N} per set; unbiased MMD^2 against a DESI sample of {N}"]
table.write(OUT / "mmd.txt", format="ascii.fixed_width_two_line", overwrite=True)
