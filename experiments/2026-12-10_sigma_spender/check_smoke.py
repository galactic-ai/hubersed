"""Reload each smoke-test checkpoint and print its last decoder activation, epochs and losses."""

import torch
from spender import load_model
from spender.data import desi

from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-12-10_sigma_spender" / "smoke"

for name in ("one", "two"):
    path = OUT / f"{name}.pt"
    losses = torch.load(path, map_location="cpu", weights_only=False)["losses"]
    model = load_model(str(path), desi.DESI(), map_location="cpu", weights_only=False)
    last_act = type(model.decoder.mlp[-2]).__name__
    tr, va = losses["train"]["fidelity"], losses["valid"]["fidelity"]
    print(
        f"{name}: last activation {last_act}, epochs {losses['epoch']}, "
        f"train fidelity {tr[0]:.4g} -> {tr[-1]:.4g}, valid {va[0]:.4g} -> {va[-1]:.4g}"
    )
