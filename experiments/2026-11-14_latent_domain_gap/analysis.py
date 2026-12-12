"""How far are mock latents from DESI latents, per encoder and mock set?

QUESTION: what is the MMD^2 between DESI latents and each mock set's latents, against the value for
two DESI samples, for old (S/N-flow) and new (sigma-flow) mock noise?
HYPOTHESIS: sigma-flow noise brings the baseline mocks closer to DESI than S/N-flow noise does
(lower MMD^2); a scratch coverage test on the cont encoders (2026-12-12) pointed the other way.
INPUTS: data/latents/spender_spec_<enc>latent_snr3.h5 (DESI); mocks in data/latents/mocks_v2 (v2,
S/N-flow noise), noised_cue_meanzero_wide (baseline, S/N-flow noise, the 310's), mocks_cue_sigma_v1
(baseline, sigma-flow noise, 7780 px) and mocks_cue_sigma_v2 (the same on the full grid, with noise
on pixels with no drawn sigma); all S/N > 3.
SEED: 0.
COMMAND: ``uv run python experiments/2026-11-14_latent_domain_gap/analysis.py``.
RESULT: 2026-12-12, mmd.txt; null 2-4e-5. Sigma noise v2 (full grid) is closest in all five
encoders, 0.27-0.44. The 7780-pixel sets: baseline S/N noise 0.35-0.50, sigma noise v1 0.37-0.54,
v2 mocks 0.42-0.61.
FIGURES: none (mmd.txt). latent_pca.png was dropped after a905df5.
"""

import numpy as np
from astropy.table import Table
from scipy.spatial.distance import pdist

from hubersed.detect.quantities import mmd2
from hubersed.io.latents import load_latents
from hubersed.paths import PATHS

L = PATHS["DATA"] / "latents"
OUT = PATHS["RESULTS"] / "2026-11-14_latent_domain_gap"
OUT.mkdir(parents=True, exist_ok=True)
ENCODERS = ("6", "10", "15", "cont10", "cont15")
MOCKS = {
    "v2, S/N noise": "mocks_v2/prospector_noise_spec_cuev2_{}latent_snr3.h5",
    "baseline, S/N noise": "noised_cue_meanzero_wide/prospector_noise_spec_cue_{}latent_snr3.h5",
    "baseline, sigma noise": "mocks_cue_sigma_v1/prospector_noise_spec_cue_sigma_{}latent_snr3.h5",
    "baseline, sigma noise v2": "mocks_cue_sigma_v2/prospector_noise_spec_cue_sigma_{}latent_snr3.h5",
}
N = 10_000


# %% One space and one kernel per encoder: latents standardised by DESI, Gaussian kernel with the
# median pairwise distance of the DESI sample as its width. A second, disjoint DESI sample gives
# the MMD^2 of one distribution at this N.
rows = []
for enc in ENCODERS:
    rng = np.random.default_rng(0)
    desi = load_latents(L / f"spender_spec_{enc}latent_snr3.h5")[0]
    mu, sd = desi.mean(0), desi.std(0)
    idx = rng.permutation(len(desi))
    d1, d2 = ((desi[idx[k * N : (k + 1) * N]] - mu) / sd for k in (0, 1))
    gamma = 1 / (2 * np.median(pdist(d1)) ** 2)
    rows.append({"encoder": enc, "set": "DESI (null)", "mmd2": mmd2(d1, d2, gamma)})
    for name, pattern in MOCKS.items():
        mock = load_latents(L / pattern.format(enc))[0]
        m = (mock[rng.choice(len(mock), N, replace=False)] - mu) / sd
        rows.append({"encoder": enc, "set": name, "mmd2": mmd2(d1, m, gamma)})

table = Table(rows)
table["mmd2"].format = ".5f"
table.meta["comments"] = [f"N {N} per set; unbiased MMD^2 against a DESI sample of {N}"]
table.write(OUT / "mmd.txt", format="ascii.fixed_width_two_line", overwrite=True)
