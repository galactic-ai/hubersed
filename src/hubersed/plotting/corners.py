"""Corner plots of several posteriors, with their sSFR histories in the empty upper triangle."""

import corner
import matplotlib.pyplot as plt
import numpy as np

from hubersed.plotting.sfh import LOOKBACK_LABEL, plot_ssfr

WIDTH, RIGHT = 7.1, 0.02  # full ApJ width and right margin in inches


def corner_figure(
    samples,
    labels,
    colors,
    *,
    margins,
    gap=0.06,
    labelpad=0.2,
    fontsize=12,
    tails=None,
    include=None,
):
    """Draw the 68 and 95% contours of several posteriors in one corner plot.

    Parameters
    ----------
    samples : list of dict
        Equally weighted draws of each posterior by quantity name. Later posteriors lie on top.
    labels : dict
        Axis label of each quantity to draw, in order.
    colors : list of str
        Colour of each posterior.
    margins : tuple of float
        Left, bottom and top margin in inches.
    gap : float
        Space between panels, as a fraction of a panel.
    labelpad : float
        Distance of the axis labels, as ``corner`` takes it.
    fontsize : float
        Size of the axis labels.
    tails : dict, optional
        Quantile of the draws at each end of an axis. The default is 0.001 for every quantity.
    include : dict, optional
        Values that the axis of a quantity must also span.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    axes : np.ndarray of matplotlib.axes.Axes
        The panels, one row and one column per quantity.
    """
    ranges = []
    for name in labels:
        tail = (tails or {}).get(name, 0.001)
        ends = [np.quantile(s[name], (tail, 1 - tail)) for s in samples]
        ends = np.append(np.ravel(ends), (include or {}).get(name, []))
        pad = 0.1 * np.ptp(ends)
        ranges.append((ends.min() - pad, ends.max() + pad))

    left, bottom, top = margins
    height = bottom + WIDTH - left - RIGHT + top
    fig = plt.figure(figsize=(WIDTH, height))
    for s, color in zip(samples, colors, strict=True):
        x = np.column_stack([s[name] for name in labels])
        corner.corner(
            x,
            weights=np.full(len(x), 1 / len(x)),
            range=ranges,
            labels=list(labels.values()),
            color=color,
            fig=fig,
            bins=30,
            smooth=1.0,
            smooth1d=1.0,
            levels=(0.68, 0.95),
            fill_contours=True,
            plot_datapoints=False,
            plot_density=False,
            max_n_ticks=2,
            labelpad=labelpad,
            label_kwargs={"fontsize": fontsize},
        )
    axes = np.array(fig.axes).reshape(len(labels), len(labels))
    for ax in np.diag(axes):
        ax.relim()
        ax.autoscale(axis="y")
        ax.set_ylim(bottom=0)
    fig.subplots_adjust(
        left=left / WIDTH,
        right=1 - RIGHT / WIDTH,
        bottom=bottom / height,
        top=1 - top / height,
        wspace=gap,
        hspace=gap,
    )
    return fig, axes


def drop_edge_ticks(axes):
    """Drop the outer ticks within 8% of an upper axis end, so labels of two panels cannot touch."""
    for axis in [a.xaxis for a in axes[-1]] + [a.yaxis for a in axes[1:, 0]]:
        lo, hi = axis.get_view_interval()
        ticks = axis.get_ticklocs()
        axis.set_ticks([t for t in ticks if lo <= t <= hi - 0.08 * (hi - lo)])


def mark_value(axes, column, value, **line):
    """Draw a line at ``value`` of one quantity through its column and its row."""
    for ax in axes[column:, column]:
        ax.axvline(value, **line)
    for ax in axes[column, :column]:
        ax.axhline(value, **line)


def ssfr_inset(fig, axes, block, histories, colors, *, pad, fontsize=12):
    """Draw the median and 16-84% sSFR history of each posterior over some empty panels.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure of ``corner_figure``.
    axes : np.ndarray of matplotlib.axes.Axes
        Its panels.
    block : tuple
        Row and column of the top left and of the bottom right panel to cover.
    histories : list of tuple
        Age bin edges in Gyr and the sSFR in 1/yr of every draw and bin, for each posterior.
    colors : list of str
        Colour of each posterior.
    pad : tuple of float
        Space in inches for the y and the x labels inside the block.
    fontsize : float
        Size of the axis labels.

    Returns
    -------
    matplotlib.axes.Axes
        The inset.
    """
    width, height = fig.get_size_inches()
    first, last = (axes[cell].get_position() for cell in block)
    x0, x1 = first.x0 + pad[0] / width, last.x1 - 0.03 / width
    y0, y1 = last.y0 + pad[1] / height, first.y1 - 0.03 / height
    ax = fig.add_axes((x0, y0, x1 - x0, y1 - y0))

    for i, ((edges, ssfr), color) in enumerate(zip(histories, colors, strict=True)):
        lo, median, hi = np.percentile(ssfr, [16, 50, 84], axis=0)
        ax.stairs(hi, edges, baseline=lo, fill=True, color=color, alpha=0.25, lw=0)
        guides = {} if i == 0 else {"guides": ()}  # the 10 and 100 Myr guides once
        line = {"color": color, "lw": 1.5, "baseline": None}  # no drop to zero at the ends
        plot_ssfr(ax, edges, median, ssfr_kw=line, **guides)
    ax.get_legend().remove()
    ax.set_xlabel(LOOKBACK_LABEL, fontsize=fontsize)
    ax.yaxis.label.set_size(fontsize)
    return ax
