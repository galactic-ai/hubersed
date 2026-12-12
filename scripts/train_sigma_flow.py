"""Encode a log10 sigma dataset with the sigma spender and fit the flow p(s | log10 A).

Run it as ``uv run python scripts/train_sigma_flow.py --spender SIGMA_SPENDER.pt
--dataset data/datasets/<name> --out OUTDIR``. It writes OUTDIR/latents.npz and OUTDIR/flow.pt,
which ``hubersed.mocks.noise.SigmaNoise`` reads. It replaces the S/N noise flow training.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from hubersed.mocks.noise import encode_logsigma, fit_sigma_flow

ap = argparse.ArgumentParser(description="Fit the sigma flow p(s | log10 A).")
ap.add_argument("--spender", type=Path, required=True, help="log10 sigma spender checkpoint")
ap.add_argument("--dataset", type=Path, required=True, help="log10 sigma dataset")
ap.add_argument("--out", type=Path, required=True, help="output folder")
ap.add_argument("--device", default="cpu", help="where the encoder runs; the flow trains on cpu")
ap.add_argument("--epochs", type=int, default=600)
ap.add_argument("--batch", type=int, default=10_000)
ap.add_argument("--hidden", type=int, default=128, help="hidden features per layer")
ap.add_argument("--transforms", type=int, default=10, help="autoregressive transforms")
args = ap.parse_args()

args.out.mkdir(parents=True, exist_ok=True)
lat = encode_logsigma(args.spender, args.dataset, device=args.device)
np.savez(args.out / "latents.npz", **lat)
ck = fit_sigma_flow(lat, args.epochs, args.batch, args.hidden, args.transforms)
torch.save(ck, args.out / "flow.pt")
