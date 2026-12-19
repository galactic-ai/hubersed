"""The baseline mock prior: its free parameters, their priors and the per-mock draws."""

import numpy as np
import pytest

pytestmark = pytest.mark.fsps  # prospect needs SPS_HOME at import


def test_baseline_free_set_and_priors():
    """The free parameters are the baseline set, with the baseline priors at z = 0.3."""
    from prospect.models import priors

    from hubersed.mocks.priors import baseline_params
    from hubersed.sps.utils import universe_age_gyr

    t = baseline_params(0.3)
    t_h = float(universe_age_gyr(0.3))
    expected = {
        "logmass": (priors.TopHat, (7, 12)),
        "logzsol": (priors.TopHat, (-2.5, 0.5)),
        "sigma_reg": (priors.LogUniform, (0.1, 5)),
        "tau_eq": (priors.TopHat, (0.01, t_h)),
        "tau_in": (priors.TopHat, (0.01, t_h)),
        "sigma_dyn": (priors.LogUniform, (0.001, 0.5)),
        "tau_dyn": (priors.ClippedNormal, (0.005, 0.2)),
        "dust2": (priors.ClippedNormal, (0, 4)),
        "dust_ratio": (priors.ClippedNormal, (0, 2)),
        "dust_index": (priors.TopHat, (-2.5, 0.4)),
        "sigma_smooth": (priors.TopHat, (10, 400)),
        "eline_sigma": (priors.TopHat, (10, 250)),
        "gas_logz": (priors.TopHat, (-2.2, 0.5)),
        "gas_logu": (priors.TopHat, (-4, -1)),
        "gas_lognH": (priors.TopHat, (1, 4)),
        "gas_logno": (priors.TopHat, (-1, np.log10(5.4))),
        "gas_logco": (priors.TopHat, (-1, np.log10(5.4))),
    }
    free = {k for k, v in t.items() if v.get("isfree")}
    assert free == set(expected) | {"logsfr_ratios"}
    for name, (kind, bounds) in expected.items():
        assert type(t[name]["prior"]) is kind, name
        assert t[name]["prior"].range == pytest.approx(bounds), name
    assert not t["zred"]["isfree"] and t["zred"]["init"] == 0.3


def test_ubersed_free_set_and_priors():
    """The free parameters are the UberSED set, with the improved priors at z = 0.3."""
    import json

    from prospect.models import priors

    from hubersed.mocks.priors import ubersed_params
    from hubersed.sps.line_ew_limits import ION_LIMITS
    from hubersed.sps.utils import universe_age_gyr

    t = ubersed_params(0.3, 12.7)
    w = json.loads(ION_LIMITS.read_text())
    expected = {
        "logmass": (priors.TopHat, (7, 12)),
        "logzsol": (priors.TopHat, (-2.5, 0.5)),
        "afe": (priors.TopHat, (-0.2, 0.6)),
        "sigma_reg": (priors.LogUniform, (0.1, 3)),
        "tau_eq": (priors.LogUniform, (0.01, 1)),
        "sigma_dyn": (priors.LogUniform, (0.01, 1)),
        "tau_dyn": (priors.LogUniform, (0.001, 0.02)),
        "dust2": (priors.ClippedNormal, (0, 4)),
        "dust_ratio": (priors.ClippedNormal, (0, 2)),
        "dust_index": (priors.TopHat, (-2.5, 0.4)),
        "sigma_smooth": (priors.TopHat, (12.7, 400)),
        "eline_sigma": (priors.TopHat, (10, 450)),
        "r_broad": (priors.TopHat, (1.2, 40)),
        "r_broad_forb": (priors.TopHat, (1.2, 40)),
        "eline_vbroad": (priors.TopHat, (-300, 300)),
        "ew_broad_h": (priors.LogUniform, (0.01, w["H broad"])),
        "ew_broad_oii": (priors.LogUniform, (0.01, w["[OII] broad"])),
        "ew_broad_oiii": (priors.LogUniform, (0.01, w["[OIII] broad"])),
        "ew_broad_nii": (priors.LogUniform, (0.01, w["[NII] broad"])),
        "gas_logz": (priors.TopHat, (-2.2, 0.5)),
        "gas_logu": (priors.TopHat, (-4, -1)),
        "gas_lognH": (priors.TopHat, (1, 4)),
        "gas_logno": (priors.TopHat, (-1, np.log10(5.4))),
        "gas_logco": (priors.TopHat, (-1, np.log10(5.4))),
    }
    free = {k for k, v in t.items() if v.get("isfree")}
    assert free == set(expected) | {"logsfr_ratios"}
    for name, (kind, bounds) in expected.items():
        assert type(t[name]["prior"]) is kind, name
        assert t[name]["prior"].range == pytest.approx(bounds), name
    assert t["tau_in"]["init"] == pytest.approx(float(universe_age_gyr(0.3)))


def test_draws_repeat_per_mock_and_respect_bounds():
    """A mock's draw depends only on seed and index, and every value lies inside its prior."""
    from hubersed.mocks.seds import draw_params

    a, b = draw_params(5, seed=1), draw_params(5, seed=1)
    assert np.array_equal(a["logsfr_ratios"]["init"], b["logsfr_ratios"]["init"])
    assert len(a["logsfr_ratios"]["init"]) == 9
    assert a["logmass"]["init"] != draw_params(6, seed=1)["logmass"]["init"]
    for name, p in a.items():
        if p.get("isfree") and name != "logsfr_ratios":
            assert p["init"] == b[name]["init"]
            lo, hi = p["prior"].range
            assert lo <= p["init"] <= hi, name
