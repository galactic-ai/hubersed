"""Add DESI-like noise to Prospector mock SEDs and write them as a spender Parquet dataset.

``hubersed.mocks.noise.write_noisy_mocks`` does the work, with the sigma flow and sigma spender
checkpoints in ``data/checkpoints``. Run it as ``uv run python
scripts/make_prospector_noisy_sed.py --input MOCKS.h5 --outdir data/datasets/<name>``.
"""

import argparse
from pathlib import Path

from hubersed.mocks.noise import write_noisy_mocks
from hubersed.paths import PATHS

CKPT = PATHS["DATA"] / "checkpoints"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Add DESI-like noise to Prospector mock SEDs.")
    ap.add_argument("--input", type=Path, required=True, help="mock h5 file")
    ap.add_argument("--outdir", type=Path, required=True, help="Parquet dataset to write")
    ap.add_argument("--device", default="cpu", help="cpu, mps or cuda, for the flow and decoder")
    ap.add_argument("--workers", type=int, default=1, help="worker processes")
    ap.add_argument("--seed", type=int, default=42, help="base seed of the noise blocks")
    ap.add_argument("--start", type=int, default=0, help="target_id of the first mock")
    ap.add_argument("--bank", type=Path, help="R bank of UberSED mocks")
    args = ap.parse_args()

    counts = write_noisy_mocks(
        args.input,
        args.outdir,
        CKPT / "desi_logsigma_flow_10x128.pt",
        CKPT / "spender_desi_logsigma_10latent.pt",
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        start=args.start,
        bank_file=args.bank,
    )
    print(f"wrote {sum(counts.values())} mocks to {args.outdir}, split counts {counts}")
