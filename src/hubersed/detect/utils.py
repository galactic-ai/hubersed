"""Load a trained normalizing flow from its checkpoint."""

import torch
from spender.flow import NeuralDensityEstimator


def load_flow_checkpoint(filename, **kwargs):
    """Load a flow saved as a checkpoint dict that records its size.

    The dict holds ``state_dict``, ``hidden_features`` and ``num_transforms``, as
    ``hubersed.mocks.noise.fit_sigma_flow`` returns it. The flow has one context feature. Its
    dimension is the length of the z-score shift in front of the transforms.

    Parameters
    ----------
    filename : str or Path
        Saved checkpoint.
    **kwargs
        Passed to ``torch.load``, for example ``map_location``.

    Returns
    -------
    flow : spender.flow.NeuralDensityEstimator
        The flow with its weights loaded, in eval mode.
    checkpoint : dict
        The whole checkpoint, for the scalers and history stored next to the weights.
    """
    checkpoint = torch.load(filename, weights_only=False, **kwargs)
    dim = checkpoint["state_dict"]["_transform._transforms.0._shift"].numel()
    flow = NeuralDensityEstimator(
        dim=dim,
        initial_pos={"bounds": [[0, 0]] * dim, "std": [1] * dim},  # replaced by the saved buffers
        hidden_features=checkpoint["hidden_features"],
        num_transforms=checkpoint["num_transforms"],
        context_features=1,
    )
    flow.load_state_dict(checkpoint["state_dict"])
    return flow.eval(), checkpoint
