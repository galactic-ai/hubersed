"""Measure the same emission-line EWs on the 58 emission_line outliers and on every v2 mock.

Raw-spectrum rest-frame EWs in Westfall et al. (2019) bands, for analysis.py.
COMMAND: ``uv run --no-sync python experiments/2026-11-14_emline_outlier_coverage/lines.py``.
OUTPUT: results/2026-11-14_emline_outlier_coverage/{ew_desi.npz, ew_mocks.npz}.
"""

import h5py
import numpy as np
import pandas as pd
from spender.data.desi import DESI

from hubersed.detect.lines import BANDS, ew_batch
from hubersed.io.desi import load_by_index, tids_to_indices
from hubersed.paths import PATHS

OUT = PATHS["RESULTS"] / "2026-11-14_emline_outlier_coverage"
MOCKS = PATHS["DATA"] / "prospector_model" / "mocks_v2_500000.h5"
CHUNK = 5000


def desi_targets():
    """Return the target ids and redshifts of the 58 emission_line outliers."""
    rev = pd.read_csv(
        PATHS["ROOT"] / "experiments" / "2026-11-13_gallery105" / "review.tsv", sep="\t"
    )
    tab = pd.read_csv(PATHS["RESULTS"] / "2026-11-13_gallery105" / "gallery105.tsv", sep="\t")
    g = rev.merge(tab[["nn", "target_id", "z", "branch"]], on="nn")
    g = g[g.review_class == "emission_line"]
    return g.target_id.to_numpy(np.int64), g.branch.to_numpy(str), g.nn.to_numpy(int)


def main():
    """Measure the DESI outliers and the mocks."""
    OUT.mkdir(parents=True, exist_ok=True)
    wave = DESI._wave_obs.numpy().astype(float)
    tids, branch, nn = desi_targets()
    fl, iv, zz = [], [], []
    for g in tids_to_indices(tids):
        f, i, z, _ = load_by_index(int(g))
        fl.append(np.asarray(f, float))
        iv.append(np.asarray(i, float))
        zz.append(float(z))
    fl, iv, zz = np.array(fl), np.array(iv), np.array(zz)
    rest = wave[None, :] / (1 + zz[:, None])
    err = np.where(iv > 0, 1 / np.sqrt(np.clip(iv, 1e-30, None)), np.nan)
    out = {"id": tids, "nn": nn, "branch": branch, "z": zz}
    for k, b in BANDS.items():
        out[k], out[k + "_err"] = ew_batch(rest, fl, iv > 0, b, err)
    np.savez(OUT / "ew_desi.npz", **out)
    print(f"DESI: {tids.size} targets measured", flush=True)

    with h5py.File(MOCKS, "r") as h:
        n = h["fluxes"].shape[0]
        zs, failed = h["priors/redshifts"][:], h["failed"][:]
        res = {k: np.full(n, np.nan) for k in BANDS}
        for a in range(0, n, CHUNK):
            b = min(a + CHUNK, n)
            flam = h["fluxes"][a:b].astype(float) / wave[None, :] ** 2
            restm = wave[None, :] / (1 + zs[a:b, None])
            good = np.isfinite(flam) & (flam > 0)
            for k, bd in BANDS.items():
                res[k][a:b] = ew_batch(restm, flam, good, bd)
            if (a // CHUNK) % 10 == 0:
                print(f"mocks: {b} of {n}", flush=True)
    np.savez(OUT / "ew_mocks.npz", z=zs, failed=failed, **res)
    print("mocks done", flush=True)


if __name__ == "__main__":
    main()
