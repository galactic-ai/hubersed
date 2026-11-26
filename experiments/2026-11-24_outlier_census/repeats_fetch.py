"""Fetch every DESI DR1 coadd spectrum of the census outliers that have no repeat row yet.

These are the targets with ``missing`` in repeat_full or repeat_cont of sample.tsv. As
experiments/2026-11-10_data_quality_screen/repeats_fetch.py.
INPUTS: results/2026-11-24_outlier_census/sample.tsv (sample.py).
COMMAND: from the repository root,
``uv run --no-project --python 3.13 --with sparclclient --with "numpy>=2" --with "pandas>=2.2"
python experiments/2026-11-24_outlier_census/repeats_fetch.py``.
OUTPUT: results/2026-11-24_outlier_census/sparcl_spectra.npz.
RESULT: 2026-11-24. 78 spectra of all 45 targets: sv3/bright 45, main/bright 24, sv3/dark 7,
main/dark 2.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sparcl.client import SparclClient

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "2026-11-24_outlier_census"
FIELDS = ["targetid", "survey", "program", "healpix", "redshift", "redshift_warning", "spectype",
          "coadd_fiberstatus", "coadd_numexp", "tsnr2_bgs", "deltachi2"]  # fmt: skip
ARRAYS = ["flux", "ivar", "mask", "wavelength"]


def main():
    """Find and retrieve the records, check the grid, and save them."""
    df = pd.read_csv(OUT / "sample.tsv", sep="\t", keep_default_na=False)
    need = (df["repeat_full"] == "missing") | (df["repeat_cont"] == "missing")
    tids = sorted(int(t) for t in df.loc[need, "target_id"])
    client = SparclClient()
    found = client.find(
        outfields=["sparcl_id", "targetid"],
        constraints={"targetid": tids, "data_release": ["DESI-DR1"]},
        limit=10000,
    )
    ids = [r["sparcl_id"] for r in found.records]
    recs = []
    for i in range(0, len(ids), 500):
        got = client.retrieve(uuid_list=ids[i : i + 500], include=FIELDS + ARRAYS,
                              dataset_list=["DESI-DR1"], limit=500)  # fmt: skip
        recs += [dict(r) for r in got.records]
    assert len(recs) == len(ids), (len(recs), len(ids))
    wave = np.asarray(recs[0]["wavelength"], float)
    assert all(np.array_equal(np.asarray(r["wavelength"], float), wave) for r in recs)
    out = {k: np.array([r.get(k) for r in recs]) for k in FIELDS}
    out.update({k: np.array([np.asarray(r[k]) for r in recs]) for k in ("flux", "ivar", "mask")})
    np.savez(OUT / "sparcl_spectra.npz", wavelength=wave, sparcl_id=np.array(ids), **out)
    missing = sorted(set(tids) - {int(t) for t in out["targetid"]})
    print(f"{len(recs)} spectra of {len(set(out['targetid'].tolist()))} of {len(tids)} targets; "
          f"missing {len(missing)}")  # fmt: skip
    print(pd.Series([f"{s}/{p}" for s, p in zip(out["survey"], out["program"], strict=True)])
          .value_counts().to_string())  # fmt: skip


if __name__ == "__main__":
    main()
