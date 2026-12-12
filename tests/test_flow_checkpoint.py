"""load_flow_checkpoint rebuilds a saved flow that gives the same log probability."""

import pytest
import torch
from spender.flow import NeuralDensityEstimator

from hubersed.detect.utils import load_flow_checkpoint


# spender builds its z-score step with nflows AffineTransform, which nflows deprecates
@pytest.mark.filterwarnings("ignore:Use PointwiseAffineTransform:DeprecationWarning")
def test_round_trip(tmp_path):
    """A reloaded flow matches the saved one on random latents and context."""
    torch.manual_seed(0)
    flow = NeuralDensityEstimator(
        dim=3,
        initial_pos={"bounds": [[1, 1], [-2, -2], [0, 0]], "std": [0.5, 2.0, 1.0]},
        hidden_features=8,
        num_transforms=2,
        context_features=1,
    ).eval()
    path = tmp_path / "flow.pt"
    torch.save({"state_dict": flow.state_dict(), "hidden_features": 8, "num_transforms": 2}, path)
    loaded, checkpoint = load_flow_checkpoint(path)
    x, c = torch.randn(50, 3), torch.randn(50, 1)
    with torch.no_grad():
        assert torch.equal(loaded.log_prob(x, context=c), flow.log_prob(x, context=c))
    assert not loaded.training and checkpoint["num_transforms"] == 2
