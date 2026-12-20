"""The SFH hyperparameters stay fixed in a MAP fit, where free ones make ln p unbounded."""

import pytest

pytestmark = pytest.mark.fsps


def test_continuum_model_is_15_free_with_hypers_frozen():
    """The continuum model fits 15 values and keeps the five SFH hyperparameters fixed."""
    from hubersed.sps.config import build_continuum_model

    model, template = build_continuum_model(0.0187021)
    single = {"logzsol", "dust2", "logmass", "dust_ratio", "dust_index", "sigma_smooth"}
    assert set(model.theta_labels()) == single | {f"logsfr_ratios_{i}" for i in range(1, 10)}
    for k in ("sigma_reg", "tau_eq", "tau_in", "sigma_dyn", "tau_dyn"):
        assert not template[k]["isfree"], k
