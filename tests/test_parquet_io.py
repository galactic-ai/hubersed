"""The spender Parquet reader keeps row order, reads one split and filters by TARGETID."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from hubersed.io.parquet import iter_batches, read_columns


def make_dataset(path):
    """Write a test and a train file of 5 rows each, with spec rows equal to their target_id."""
    (path / "data").mkdir()
    for split, start in (("train", 10), ("test", 0)):
        tid = np.arange(start, start + 5)
        spec = pa.array(list(np.repeat(tid[:, None], 3, axis=1).astype(np.float32)))
        table = pa.table({"target_id": tid, "spec": spec})
        pq.write_table(table, path / "data" / f"{split}-00000-of-00001.parquet")
    return path


def test_read_columns(tmp_path):
    """Rows come in sorted file order, spec rows as a 2D array, and split and filter work."""
    d = make_dataset(tmp_path)
    out = read_columns(d, ["target_id", "spec"])
    assert out["target_id"].tolist() == [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]
    assert out["spec"].shape == (10, 3)
    assert (out["spec"][:, 0] == out["target_id"]).all()
    assert read_columns(d, ["target_id"], split="train")["target_id"].tolist() == list(
        range(10, 15)
    )
    assert read_columns(d, ["target_id"], target_id=[12, 3])["target_id"].tolist() == [3, 12]


def test_iter_batches(tmp_path):
    """Batches hold at most batch_size rows and cover every row."""
    batches = iter_batches(make_dataset(tmp_path), ["target_id"], batch_size=4)
    sizes = [b["target_id"].size for b in batches]
    assert sum(sizes) == 10 and max(sizes) <= 4
