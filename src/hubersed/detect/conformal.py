"""Conformal p-values and the simultaneous null envelope for outlier lists."""

import numpy as np


def conformal_p(cal, s):
    """Return the conformal p-values of scores ``s`` against calibration scores ``cal``.

    The p-value is (1 + #{cal >= s}) / (n + 1), so large scores are unusual (Bates et al. 2023,
    arXiv:2104.08279).

    Parameters
    ----------
    cal, s : numpy.ndarray
        Calibration and test scores.

    Returns
    -------
    numpy.ndarray
        One p-value per test score.
    """
    return (1 + len(cal) - np.searchsorted(np.sort(cal), s, side="left")) / (len(cal) + 1)


def weighted_p(cal, cal_w, s, w):
    """Return weighted conformal p-values, for a null shifted in covariates by known weights.

    The p-value is (sum_i w_i 1{cal_i >= s} + w) / (sum_i w_i + w), the deterministic form of
    Jin and Candes 2023 (arXiv:2307.09291). With all weights equal it is ``conformal_p``.

    Parameters
    ----------
    cal, cal_w : numpy.ndarray
        Calibration scores and their weights.
    s, w : numpy.ndarray
        Test scores and their weights.

    Returns
    -------
    numpy.ndarray
        One p-value per test score.
    """
    o = np.argsort(cal)
    cs = np.concatenate([[0.0], np.cumsum(cal_w[o])])
    below = cs[np.searchsorted(cal[o], s, side="left")]
    return (cs[-1] - below + w) / (cs[-1] + w)


def null_envelope(n, m, delta=0.05, ell=None, r=0.99, n_draws=10000, seed=0):
    """Return G(t), which bounds the share of null p-values at or below every t at once.

    For m null conformal p-values against n calibration scores, the share at or below t is at most
    G(t) for all t on the grid k / (n + 1) together, with probability 1 - delta (Song, Jin and
    Candes 2026, arXiv:2605.20726). G comes from the truncated higher criticism statistic over
    ell <= t <= r, drawn with Dirichlet(1, ..., 1) calibration gaps, as in the 12-12
    count_bound.py.

    Parameters
    ----------
    n, m : int
        Number of calibration and test points.
    delta : float, optional
        Error probability. The default is 0.05.
    ell, r : float, optional
        Range of t of the statistic. ell defaults to 1 / (n + 1); r is 0.99.
    n_draws : int, optional
        Null draws. The default is 10,000.
    seed : int, optional
        Seed of the draws. The default is 0.

    Returns
    -------
    numpy.ndarray
        G on t = k / (n + 1), k = 1..n.
    """
    t = np.arange(1, n + 1) / (n + 1)
    ell = 1 / (n + 1) if ell is None else ell
    sel = (t >= ell) & (t <= r)
    rng = np.random.default_rng(seed)
    T = np.empty(n_draws)
    for b in range(n_draws):
        e = rng.standard_exponential(n + 1)
        c = np.cumsum(rng.multinomial(m, e / e.sum()))[:n]
        T[b] = ((c / m - t) / np.sqrt(t * (1 - t)))[sel].max()
    t_hat = np.sort(T)[int(np.ceil((1 - delta) * (n_draws + 1))) - 1]
    s = np.maximum(t, ell)
    return np.where(t > r, 1.0, np.minimum(s + t_hat * np.sqrt(s * (1 - s)), 1.0))
