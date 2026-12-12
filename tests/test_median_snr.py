"""Tests for median_snr."""

import torch

from hubersed.detect.quantities import median_snr


def test_median_snr_known_answer():
    """Masked pixels are skipped, even counts take the lower middle, no good pixel gives NaN."""
    spec = torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0]])
    w = torch.tensor([[1.0, 1.0, 1.0, 0.0], [4.0, 4.0, 4.0, 4.0], [0.0, 0.0, 0.0, 0.0]])
    snr = median_snr(spec, w)
    assert snr[0] == 2.0  # odd count, masked pixel skipped
    assert snr[1] == 4.0  # even count, lower middle of 2, 4, 6, 8
    assert torch.isnan(snr[2])  # no good pixel
