"""The ladder figure takes any number of steps and leaves pixels that were not fitted blank."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from hubersed.plotting.spectra import (
    ABSORPTION_LINES,
    LADDER_COLOURS,
    add_cutout,
    ladder_figure,
    windows_figure,
)


@pytest.mark.parametrize("n_steps", [1, 3])
def test_ladder_figure(n_steps):
    """One residual panel per step, blanks off the mask, and only the lines in the fitted range."""
    wave = np.linspace(3600, 9800, 500)
    flux, unc = np.full(wave.size, 2e-9), np.full(wave.size, 1e-10)
    mask = wave < 6000
    steps = [
        dict(
            wave=wave, z=0.1, flux=flux, unc=unc, model=flux - i * unc, mask=mask, color=c, label=c
        )
        for i, c in zip(range(n_steps), LADDER_COLOURS, strict=False)
    ]
    fig, axes = ladder_figure(steps, ABSORPTION_LINES)
    assert len(axes) == n_steps + 1
    for i, ax in enumerate(axes[1:]):
        chi = ax.lines[0].get_ydata()
        np.testing.assert_allclose(chi[mask], i, atol=1e-6)
        assert np.isnan(chi[~mask]).all()
    for line in axes[0].lines[:3]:
        assert np.isnan(line.get_ydata()[~mask]).all()
    names = [t.get_text() for t in axes[0].texts]
    assert "Mg b" in names and "Na D" not in names  # rest 5900 A was not fitted
    inset = add_cutout(axes[0], np.zeros((96, 96, 3)))
    assert inset.patches[0].radius == pytest.approx(0.75 / 0.262)
    plt.close(fig)


def test_windows_figure():
    """Residuals, chi2/N over the fitted pixels of the window, and no curve for an unfitted line."""
    wave = np.linspace(4900, 5100, 400)
    flux, unc = np.full(wave.size, 2e-9), np.full(wave.size, 1e-10)
    step = dict(wave=wave, z=0.0, flux=flux, unc=unc, model=flux - 2 * unc, color="C0")
    step["mask"] = wave < 5050
    fig, axes = windows_figure([step], {"fitted": 5000.0, "not fitted": 5090.0})
    assert axes.shape == (2, 2)
    np.testing.assert_allclose(axes[1, 0].lines[0].get_ydata(), 2, atol=1e-6)
    assert axes[0, 0].get_legend().get_texts()[0].get_text() == r"$\chi^2/N$ = 4.0"
    assert not axes[0, 1].get_legend().get_texts()
    plt.close(fig)
