"""Data Lab TAP address and a retrying TAP query.

The Gaia star and SGA-2020 galaxy screens that were here are retired; the sample cuts are in
experiments/2026-12-12_factorized_outlier_flows/sample.py.
"""

import time

DL_TAP = "https://datalab.noirlab.edu/tap"


def query(fn, tries=4):
    """Run a TAP query, retrying on any exception, and raise if every try fails.

    It never returns a sentinel, because a screen that cannot answer must stop the run rather
    than report "not flagged". It relies on astroquery raising on VOTable error documents,
    which TAP serves with HTTP 200, so an error body is not mistaken for an empty result.

    Parameters
    ----------
    fn : callable
        Zero-argument function that runs the query and returns its result table.
    tries : int, optional
        Number of attempts. After the k-th failure it sleeps 2k seconds.

    Returns
    -------
    object
        Whatever ``fn`` returns on its first successful call.

    Raises
    ------
    RuntimeError
        If every attempt raises.
    """
    for k in range(tries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - any TAP failure is retried, then re-raised
            last = exc
            print(f"    TAP attempt {k + 1}/{tries} failed: {type(exc).__name__}: {exc}")
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"TAP query failed {tries}x: {type(last).__name__}: {last}") from last
