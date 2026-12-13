"""Project directory paths.

Importing this module does not touch the disk. git keeps an empty results/ in every clone,
so scripts can write there directly. data/ has to be provided.
"""

from pathlib import Path

PathLike = str | Path


def get_paths(base: PathLike | None = None) -> dict[str, Path]:
    """Return the main project directories.

    Parameters
    ----------
    base : str or Path, optional
        Repository root. By default it is two levels above this file, which is the root
        for the src/hubersed layout.

    Returns
    -------
    dict of str to Path
        Paths keyed by ROOT, SRC, DATA, RESULTS, LOGS, CACHE, CONFIG and TMP.
    """
    if base is None:
        base_path = Path(__file__).resolve().parents[2]
    else:
        base_path = Path(base).resolve()

    src = base_path / "src"
    return {
        "ROOT": base_path,
        "SRC": src,
        "DATA": base_path / "data",
        "RESULTS": base_path / "results",
        "LOGS": base_path / "logs",
        "CACHE": base_path / ".cache",
        "CONFIG": base_path / "config",
        "TMP": base_path / "tmp",
    }


PATHS = get_paths()
