"""Find spectra by TARGETID in a Parquet dataset spread over splits, files and row groups."""

import numpy as np
import pytest
from spender.data.dataset import get_features, write_dataset

from hubersed.io import desi

N = 5000
# DESI-sized TARGETIDs, shuffled so that sorted order differs from write order
TIDS = np.random.default_rng(0).permutation(N) + 39_627_000_000_000_000


@pytest.fixture
def dataset(tmp_path):
    """Write N two-pixel spectra whose first pixel holds their write position.

    Small shards and row groups put the spectra in many files and row groups.
    """
    pos = np.arange(N, dtype=np.float32)
    batches = [
        dict(
            spec=np.stack([pos[k : k + 1000], pos[k : k + 1000]], axis=1),
            w=np.ones((len(pos[k : k + 1000]), 2), np.float32),
            z=np.zeros(len(pos[k : k + 1000]), np.float32),
            zerr=np.zeros(len(pos[k : k + 1000]), np.float32),
            norm=np.ones(len(pos[k : k + 1000]), np.float32),
            target_id=TIDS[k : k + 1000],
        )
        for k in range(0, N, 1000)
    ]
    path = tmp_path / "ds"
    write_dataset(
        str(path), batches, get_features(2, ["target_id"]), ["target_id"], shard_size=512,
        row_group_size=128,
    )  # fmt: skip
    assert len(list((path / "data").glob("*.parquet"))) > 3
    return path


@pytest.mark.parametrize("i", [0, 1, 777, 2048, N - 1])
def test_tid_round_trip(dataset, i):
    """The spectrum found for a TARGETID is the one written with it."""
    flux, _, _, tid = desi.load_by_targetid(int(TIDS[i]), dataset)
    assert tid == TIDS[i]
    assert flux[0] == i
