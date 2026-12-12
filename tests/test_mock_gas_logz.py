"""Each baseline mock uses its drawn gas_logz, not the stellar logzsol."""

import numpy as np
import pytest

pytestmark = pytest.mark.fsps


def test_model_gas_logz_is_the_drawn_value():
    """The model built for mock i has gas_logz equal to its draw, not logzsol."""
    from prospect.models.sedmodel import HyperSpecModel

    from hubersed.mocks.seds import draw_params

    for i in range(3):
        params = draw_params(i, seed=0)
        model = HyperSpecModel(configuration=params)
        # predict applies depends_on through set_parameters (prospect parameters.py:146-158)
        model.set_parameters(model.theta)
        gas = float(np.atleast_1d(model.params["gas_logz"])[0])
        assert gas == pytest.approx(params["gas_logz"]["init"])
        assert gas != pytest.approx(params["logzsol"]["init"])
