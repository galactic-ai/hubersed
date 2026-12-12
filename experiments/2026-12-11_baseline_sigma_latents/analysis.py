"""Check the S/N > 3 latents of the sigma-noised baseline mocks and of the re-encoded DESI spectra.

QUESTION: do re-encoded DESI latents match the existing ones, and are the mock latents the S/N > 3 set?
HYPOTHESIS: DESI matches up to float differences of the device; 129,428 mocks per encoder.
INPUTS: data/latents/desi_sv3_bright_v1 and data/latents/mocks_cue_sigma_v2 (encode.sh);
data/latents/spender_spec_*latent_snr3.h5 (2026-06-10, cont15 2026-08-25); data/datasets/mocks_cue_sigma_v2.
SEED: none.
COMMAND: ``bash experiments/2026-12-11_baseline_sigma_latents/encode.sh``, then this file.
RESULT: 2026-12-12, v1 mocks (7780 px, 070ffdc, latents_v1.txt): 129,428 per encoder, the median
S/N > 3 set. DESI 114,902 against 114,693 before; all old TARGETIDs kept with identical latents
(cont15 max 1.4e-3, latent std 0.70); 209 spectra are new, cause not checked. v2 mocks (7781 px,
latents.txt): 129,432 per encoder, the median S/N > 3 set; DESI unchanged.
FIGURES: none (results/2026-12-11_baseline_sigma_latents/latents.txt).
"""

import numpy as np
import torch
from astropy.table import Table

from hubersed.detect.quantities import median_snr
from hubersed.io.latents import load_latents
from hubersed.io.parquet import iter_batches
from hubersed.paths import PATHS

L = PATHS["DATA"] / "latents"
OUT = PATHS["RESULTS"] / "2026-12-11_baseline_sigma_latents"

# %% the mocks with median S/N > 3, from the dataset itself
tid, snr = [], []
for b in iter_batches(
    PATHS["DATA"] / "datasets" / "mocks_cue_sigma_v2", ["spec", "w", "target_id"]
):
    snr.append(median_snr(torch.from_numpy(b["spec"]), torch.from_numpy(b["w"])).numpy())
    tid.append(b["target_id"])
expected = np.sort(np.concatenate(tid)[np.concatenate(snr) > 3])

# %% per encoder: mock count and TARGETIDs; new DESI latents against the existing ones on common TARGETIDs
rows = []
for t in ("6", "10", "15", "cont10", "cont15"):
    _, mock_tid, _ = load_latents(
        L / "mocks_cue_sigma_v2" / f"prospector_noise_spec_cue_sigma_{t}latent_snr3.h5"
    )
    new, new_tid, _ = load_latents(L / "desi_sv3_bright_v1" / f"spender_spec_{t}latent_snr3.h5")
    old, old_tid, _ = load_latents(L / f"spender_spec_{t}latent_snr3.h5")
    assert np.unique(new_tid).size == new_tid.size
    _, i_old, i_new = np.intersect1d(old_tid, new_tid, return_indices=True)
    d = np.abs(new[i_new] - old[i_old])
    rows.append(
        {
            "encoder": t,
            "n_mocks": mock_tid.size,
            "mocks_are_snr_gt3": np.array_equal(np.sort(mock_tid), expected),
            "n_desi_new": new_tid.size,
            "n_desi_old": old_tid.size,
            "desi_common": i_old.size,
            "desi_only_new": new_tid.size - i_new.size,
            "desi_only_old": old_tid.size - i_old.size,
            "max_dlatent": np.max(d),
            "median_dlatent": np.median(d),
            "latent_std": old.std(),
        }
    )
Table(rows).write(
    OUT / "latents.txt",
    format="ascii.fixed_width_two_line",
    formats={"max_dlatent": "%.3g", "median_dlatent": "%.3g", "latent_std": "%.3g"},
    overwrite=True,
)
