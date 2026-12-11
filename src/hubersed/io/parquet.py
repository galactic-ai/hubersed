"""Read spender Parquet datasets as numpy arrays."""

from pathlib import Path

import numpy as np
from datasets import load_dataset


def iter_batches(dataset, columns, split=None, target_id=None, batch_size=1024):
    """Stream numpy batches of some columns of a spender Parquet dataset.

    Rows come in the order of the sorted file names, then in file order.

    Parameters
    ----------
    dataset : str or pathlib.Path
        Dataset folder. The Parquet files are in its ``data`` folder.
    columns : list of str
        Columns to read.
    split : str, optional
        ``train``, ``validation`` or ``test``. The default reads every file.
    target_id : array_like, optional
        Keep only the rows with these TARGETIDs.
    batch_size : int, optional
        Rows per batch. The default is 1024.

    Yields
    ------
    dict of np.ndarray
        One array per column.
    """
    files = sorted(str(f) for f in (Path(dataset) / "data").glob(f"{split or '*'}-*.parquet"))
    keep = None if target_id is None else [("target_id", "in", [int(t) for t in target_id])]
    ds = load_dataset(
        "parquet", data_files=files, split="train", streaming=True, columns=columns, filters=keep
    )
    yield from ds.with_format("numpy").iter(batch_size)


def read_columns(dataset, columns, split=None, target_id=None):
    """Read whole columns of a spender Parquet dataset. Arguments are as in ``iter_batches``.

    Returns
    -------
    dict of np.ndarray
        One array per column.
    """
    batches = list(iter_batches(dataset, columns, split, target_id, batch_size=100_000))
    return {c: np.concatenate([b[c] for b in batches]) for c in columns}
