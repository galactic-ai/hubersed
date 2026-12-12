"""Add DESI-like noise to Prospector mock SEDs and write them as a spender Parquet dataset.

Each mock gets one sigma spectrum from the sigma flow and the sigma spender
(``hubersed.mocks.noise.SigmaNoise``), drawn at its normalization A. Mocks whose log10 A lies
outside the range the flow was trained on are dropped; ``target_id`` stays the mock's row in the
h5 file. Run it as ``uv run python scripts/make_prospector_noisy_sed.py --input MOCKS.h5
--outdir data/datasets/<name>``.
"""

import argparse
from pathlib import Path

import astropy.units as u
import h5py
import numpy as np
import torch
from spender.data.dataset import get_features, write_dataset
from tqdm import tqdm

from hubersed.conversion import to_flambda
from hubersed.detect.quantities import normalize_spectra
from hubersed.mocks.noise import N_WAVE, SigmaNoise
from hubersed.paths import PATHS

CKPT = PATHS["DATA"] / "checkpoints"
BATCH = 1024

ap = argparse.ArgumentParser(description="Add DESI-like noise to Prospector mock SEDs.")
ap.add_argument("--input", type=Path, required=True, help="mock h5 file")
ap.add_argument("--outdir", type=Path, required=True, help="Parquet dataset to write")
ap.add_argument("--device", default="cpu", help="cpu, mps or cuda, for the flow and decoder")
args = ap.parse_args()

torch.manual_seed(42)
rng = np.random.default_rng(42)
noise = SigmaNoise(
    CKPT / "desi_logsigma_flow_10x128.pt",
    CKPT / "spender_desi_logsigma_10latent.pt",
    device=args.device,
)


def noisy_batches():
    """Yield each batch of kept noisy mocks as a dict of the spender dataset columns."""
    with h5py.File(args.input, "r") as h:
        fluxes = h["fluxes"]  # maggies, read per batch
        wavelength = torch.tensor(h["wavelength"][:])
        redshifts = torch.tensor(h["priors/redshifts"][:])

        n_kept = 0
        bar = tqdm(range(0, len(redshifts), BATCH), desc="noise")

        for i in bar:
            flambda = to_flambda(wavelength.numpy() * u.AA, fluxes[i : i + BATCH] * u.mgy).value
            z = redshifts[i : i + BATCH]

            flux, norm, good = normalize_spectra(
                torch.from_numpy(flambda), z, wavelength, inplace=False
            )
            norm, keep = norm.numpy(), good.numpy()
            keep[keep] = noise.in_range(norm[keep])

            n_kept += keep.sum()
            bar.set_postfix(kept=n_kept, dropped=min(i + BATCH, len(redshifts)) - n_kept)

            if not keep.any():
                continue

            spec, w = noise.add(flux[keep, :N_WAVE].numpy(), norm[keep], rng)

            yield {
                "spec": spec,
                "w": w,
                "z": z.numpy()[keep],
                "zerr": np.zeros(keep.sum()),
                "norm": norm[keep],
                "target_id": np.arange(i, i + len(z))[keep],
            }


features = get_features(N_WAVE, ["target_id"])
counts = write_dataset(str(args.outdir), noisy_batches(), features, ["target_id"])
print(f"wrote {sum(counts.values())} mocks to {args.outdir}, split counts {counts}")
