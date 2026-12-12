"""Add DESI-like noise to Prospector mock SEDs and write them as a spender Parquet dataset.

Each mock gets one sigma spectrum from the sigma flow and the sigma spender
(``hubersed.mocks.noise.SigmaNoise``), drawn at its normalization A. Mocks whose log10 A lies
outside the range the flow was trained on are dropped; ``target_id`` stays the mock's row in the
h5 file. Blocks of mocks run in worker processes, each seeded from ``[SEED, block]``, so the
output does not depend on the number of workers. Run it as ``uv run python
scripts/make_prospector_noisy_sed.py --input MOCKS.h5 --outdir data/datasets/<name>``.
"""

import argparse
import multiprocessing as mp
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
SEED = 42
_W = {}  # per-worker state set by _init_worker


def _init_worker(input_file, device):
    """Load the noise model and open the mock h5 in this worker, on one torch thread."""
    torch.set_num_threads(1)
    _W["noise"] = SigmaNoise(
        CKPT / "desi_logsigma_flow_10x128.pt",
        CKPT / "spender_desi_logsigma_10latent.pt",
        device=device,
    )
    _W["h5"] = h5py.File(input_file, "r")
    _W["wavelength"] = torch.tensor(_W["h5"]["wavelength"][:])


def noisy_block(block):
    """Return the size of mock block ``block`` and its kept noisy mocks as dataset columns.

    The columns are None when no mock of the block is kept.
    """
    h, noise, wavelength = _W["h5"], _W["noise"], _W["wavelength"]
    torch_seed, numpy_seed = np.random.SeedSequence([SEED, block]).spawn(2)
    torch.manual_seed(int(torch_seed.generate_state(1)[0]))
    rng = np.random.default_rng(numpy_seed)

    i = block * BATCH
    flambda = to_flambda(wavelength.numpy() * u.AA, h["fluxes"][i : i + BATCH] * u.mgy).value
    z = torch.tensor(h["priors/redshifts"][i : i + BATCH])
    flux, norm, good = normalize_spectra(torch.from_numpy(flambda), z, wavelength, inplace=False)
    norm, keep = norm.numpy(), good.numpy().copy()
    keep[keep] = noise.in_range(norm[keep])
    if not keep.any():
        return len(z), None

    spec, w = noise.add(flux[keep, :N_WAVE].numpy(), norm[keep], rng)
    return len(z), {
        "spec": spec.astype(np.float32),
        "w": w.astype(np.float32),
        "z": z.numpy()[keep],
        "zerr": np.zeros(keep.sum()),
        "norm": norm[keep],
        "target_id": np.arange(i, i + len(z))[keep],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Add DESI-like noise to Prospector mock SEDs.")
    ap.add_argument("--input", type=Path, required=True, help="mock h5 file")
    ap.add_argument("--outdir", type=Path, required=True, help="Parquet dataset to write")
    ap.add_argument("--device", default="cpu", help="cpu, mps or cuda, for the flow and decoder")
    ap.add_argument("--workers", type=int, default=1, help="worker processes")
    args = ap.parse_args()

    with h5py.File(args.input, "r") as h:
        n_mocks = len(h["priors/redshifts"])
    blocks = range(-(-n_mocks // BATCH))

    def noisy_batches(pool):
        """Yield the kept mocks of each block, in block order, and show the counts."""
        n_seen = n_kept = 0
        bar = tqdm(total=n_mocks, desc="noise")
        for size, cols in pool.imap(noisy_block, blocks):
            n_seen += size
            n_kept += 0 if cols is None else len(cols["target_id"])
            bar.update(size)
            bar.set_postfix(kept=n_kept, dropped=n_seen - n_kept)
            if cols is not None:
                yield cols

    # spawn, not fork: torch in a forked child can hang
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, _init_worker, (args.input, args.device)) as pool:
        features = get_features(N_WAVE, ["target_id"])
        counts = write_dataset(str(args.outdir), noisy_batches(pool), features, ["target_id"])
    print(f"wrote {sum(counts.values())} mocks to {args.outdir}, split counts {counts}")
