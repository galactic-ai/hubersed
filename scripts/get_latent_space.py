#!/usr/bin/env python
"""Encode the spectra of a spender Parquet dataset and stream the latents to HDF5.

All three splits are encoded, on mps or cuda when available. Run it as
``uv run python scripts/get_latent_space.py DATASET CHECKPOINT OUTFILE.h5 --snr_min 3``.
With ``--mask_lines`` the lines the fits mask get flux 0 before encoding.
"""

import argparse
from importlib.resources import files
from itertools import chain
from pathlib import Path

import h5py
import numpy as np
import torch
from spender import load_model
from spender.data import desi

from hubersed.detect.quantities import median_snr
from hubersed.sps.line_columns import MASK_LINES, line_mask

SPLITS = ("train", "validation", "test")
COLUMNS = ("spec", "w", "z", "target_id", "norm", "zerr")


def encode_to_h5(model, loader, device, outfile, snr_min=0.0, meta=None, line_rest=None):
    """Encode every batch from a loader and append the results to an HDF5 file.

    Each kept spectrum is saved with its latents, ``zs``, ``A``, its TARGETID in
    ``target_ids``, ``specs`` (float16) and its median per-pixel S/N in ``snr_med``.
    Match rows to a catalogue by TARGETID, never by row position.

    Parameters
    ----------
    model : torch.nn.Module
        Spender model with an ``encode`` method.
    loader : iterable
        Yields batches of (spec, w, z, target_id, norm, zerr) CPU tensors.
    device : torch.device
        Device the encoder runs on.
    outfile : str or pathlib.Path
        HDF5 file to create. An existing file is overwritten.
    snr_min : float, optional
        Keep only spectra whose median S/N is above this value. 0 keeps all.
    meta : dict, optional
        Written as file attributes.
    line_rest : array_like, optional
        Rest wavelengths in Angstrom of lines whose pixels get flux 0, within ``MASK_KMS`` at each
        spectrum's z, after the S/N cut. ``specs`` holds the masked spectra.

    Returns
    -------
    int
        Number of spectra written.
    """
    kept = 0
    with h5py.File(outfile, "w") as f, torch.no_grad():
        f.attrs.update(meta or {})

        for i, (spec, w, z, target_id, norm, _) in enumerate(loader):
            med = median_snr(spec, w)
            keep = med > snr_min if snr_min > 0 else torch.ones(len(spec), dtype=torch.bool)

            if not keep.any():
                continue

            spec = spec[keep]
            if line_rest is not None:
                masked = [line_mask(desi.DESI._wave_obs, zi, line_rest) for zi in z[keep].tolist()]
                spec[torch.from_numpy(np.stack(masked))] = 0.0

            lat = model.encode(spec.float().to(device)).cpu().numpy().astype("float32")

            columns = {
                "latents": lat,
                "zs": z[keep].numpy().astype("float32").reshape(-1),
                "A": norm[keep].unsqueeze(1).numpy().astype("float32"),
                "target_ids": target_id[keep].numpy().astype("int64"),
                "specs": spec.half().numpy(),
                "snr_med": med[keep].numpy().astype("float32"),
            }

            for name, arr in columns.items():
                if name not in f:
                    shape = arr.shape[1:]
                    f.create_dataset(
                        name, (0, *shape), arr.dtype, maxshape=(None, *shape), chunks=True
                    )
                f[name].resize(kept + len(arr), axis=0)
                f[name][kept:] = arr

            kept += len(lat)

            if device.type == "mps" and (i + 1) % 20 == 0:
                torch.mps.empty_cache()

            if (i + 1) % 50 == 0:
                print(f"batch {i + 1}, kept {kept}", end="\r", flush=True)
    return kept


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Encode spectra with a spender autoencoder.")
    parser.add_argument("dataset", help="spender Parquet dataset of the spectra")
    parser.add_argument("checkpoint", help="spender autoencoder checkpoint")
    parser.add_argument("outfile", type=Path, help="HDF5 file to write")
    parser.add_argument("-b", "--batch_size", type=int, default=256, help="spectra per batch")
    parser.add_argument(
        "--snr_min", type=float, default=0.0, help="keep median S/N above this; 0 keeps all"
    )
    parser.add_argument("--mask_lines", action="store_true", help="flux 0 at the lines fits mask")
    args = parser.parse_args()

    if args.outfile.suffix != ".h5":
        raise RuntimeError(f"{args.outfile} does not end with .h5")

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    inst = desi.DESI()
    model = load_model(args.checkpoint, inst, map_location="cpu", weights_only=False, mmap=True)
    model = model.float().to(device).eval()

    meta = {
        "snr_min": args.snr_min,
        "dataset": Path(args.dataset).name,
        "checkpoint": Path(args.checkpoint).name,  # latents of different encoders differ
        "mask_lines": args.mask_lines,
    }
    line_rest = None
    if args.mask_lines:
        # Cue's line list, the one prospect reads for the fits
        info = np.genfromtxt(
            files("cuejax") / "data" / "cue_emlines_info.dat",
            dtype=[("wave", "f8"), ("name", "<U20")],
            delimiter=",",
        )
        names = np.char.strip(info["name"])
        if not np.isin(MASK_LINES, names).all():
            raise ValueError("a masked line is not in Cue's line list")
        line_rest = info["wave"][np.isin(names, MASK_LINES)]
    loader = chain.from_iterable(
        inst.get_data_loader(args.dataset, which=s, columns=COLUMNS, batch_size=args.batch_size)
        for s in SPLITS
    )
    n = encode_to_h5(model, loader, device, args.outfile, args.snr_min, meta, line_rest)
    print(f"\nSaved {n} spectra to {args.outfile}")
