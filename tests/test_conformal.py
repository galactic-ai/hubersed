"""Conformal p-values and the null envelope on known answers."""

import numpy as np

from hubersed.detect.conformal import conformal_p, null_envelope, weighted_p


def test_conformal_p_known_values():
    """Three calibration scores give p of 1, 3/4 and 1/4."""
    p = conformal_p(np.array([1.0, 2.0, 3.0]), np.array([0.0, 2.0, 4.0]))
    np.testing.assert_allclose(p, [1.0, 0.75, 0.25])


def test_weighted_p_equals_plain_with_unit_weights():
    """Unit weights give the plain conformal p-values."""
    rng = np.random.default_rng(0)
    cal, s = rng.normal(size=500), rng.normal(size=200)
    np.testing.assert_allclose(weighted_p(cal, np.ones(500), s, np.ones(200)), conformal_p(cal, s))


def test_null_envelope_covers_null_draws():
    """The envelope holds for about 1 - delta of null draws."""
    n, m, delta = 99, 50, 0.1
    G = null_envelope(n, m, delta, n_draws=2000)
    t = np.arange(1, n + 1) / (n + 1)
    assert np.all(G >= t) and np.all(G <= 1)
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(500):
        u = conformal_p(rng.random(n), rng.random(m))
        F = np.searchsorted(np.sort(u), t, side="right") / m
        hits += np.all(F <= G + 1e-12)
    assert hits / 500 >= 1 - delta - 0.04
