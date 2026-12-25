"""Plot spectra, models and residuals against rest wavelength."""

from __future__ import annotations

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.constants import c
from matplotlib.patches import Circle
from scipy.signal import medfilt

from hubersed.conversion import to_flambda
from hubersed.plotting.style import use_apj_style

DESI_FLUX_LABEL = r"$f_\lambda\ [10^{-17}\,\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}]$"
REST_WAVE_LABEL = r"rest wavelength [$\mathrm{\AA}$]"

LADDER_COLOURS = ("#D55E00", "#56B4E9", "#CC79A7", "#009E73", "#0072B2")

# Rest vacuum wavelengths in Angstrom, one label per group of close lines
EMISSION_LINES = {
    "[OII]": (3727.09, 3729.88),
    "[NeIII]": (3869.86,),
    r"H$\delta$": (4102.89,),
    r"H$\gamma$": (4341.69,),
    "": (4364.44,),  # [OIII]4363, too close to label
    r"H$\beta$": (4862.68,),
    "[OIII]": (4960.30, 5008.24),
    "HeI": (5877.25,),
    "[OI]": (6302.05,),
    r"H$\alpha$+[NII]": (6549.86, 6564.61, 6585.27),
    "[SII]": (6718.29, 6732.67),
    "[ArIII]": (7137.77,),
    "[OII]7325": (7321.94, 7332.21),
}
# The features marked most often on spectra of quiescent galaxies
ABSORPTION_LINES = {
    "Ca II\nH+K": (3934.81, 3969.62),
    r"H$\delta$": (4102.89,),
    r"H$\gamma$": (4341.68,),
    r"H$\beta$": (4862.68,),
    "Mg b": (5176.44,),
    "Fe5270\n5335": (5267.12, 5333.61),
    "Na D": (5891.58, 5897.55),
    r"H$\alpha$": (6564.61,),
}
# Lines of the zoomed figures, title and rest vacuum wavelength in Angstrom; [OII] at its midpoint
LINE_WINDOWS = {
    r"[O\,\textsc{ii}]\,$\lambda\lambda$3726, 3729": 3728.6184,
    r"[Ne\,\textsc{iii}]\,$\lambda$3869": 3869.9172,
    r"H$\beta$": 4862.7629,
    r"[O\,\textsc{iii}]\,$\lambda$5007": 5008.3137,
    r"H$\alpha$": 6564.7229,
    r"[N\,\textsc{ii}]\,$\lambda$6584": 6585.3687,
}


def _rest(wave, z):
    """Divide wavelength by 1 + z, or return it unchanged when z is None."""
    w = np.asarray(wave, float)
    return w / (1.0 + z) if z is not None else w


def residual_chi(data, model, unc, mask=None):
    """Return the residual in units of the uncertainty, (data - model) / unc.

    Parameters
    ----------
    data, model, unc : np.ndarray
        Observed flux, model flux and one sigma uncertainty, in the same units.
    mask : np.ndarray, optional
        True for pixels to keep.

    Returns
    -------
    np.ndarray
        The residual. NaN where ``unc`` is not positive and finite, or where ``mask`` is False.
    """
    data, model, unc = (np.asarray(a, float) for a in (data, model, unc))
    out = np.full(data.shape, np.nan)
    good = np.isfinite(unc) & (unc > 0)
    if mask is not None:
        good &= np.asarray(mask, bool)
    out[good] = (data[good] - model[good]) / unc[good]
    return out


def plot_spectrum(
    ax,
    wave,
    *,
    z=None,
    data=None,
    unc=None,
    medfilt=None,
    models=None,
    data_kw=None,
    medfilt_kw=None,
    band_kw=None,
):
    """Draw a spectrum, its median-filtered version, and any number of models.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    wave : np.ndarray
        Wavelength in Angstrom. If ``z`` is given it is taken as observed and shifted to
        rest frame, otherwise it is used as it is.
    z : float, optional
        Redshift.
    data, unc : np.ndarray, optional
        Observed flux and its one sigma uncertainty. The y label assumes DESI units of
        1e-17 erg/s/cm^2/A.
    medfilt : np.ndarray, optional
        Median-filtered data, computed by the caller, for example with
        ``scipy.signal.medfilt``.
    models : list of dict, optional
        One dict per model with a ``flux`` key, an optional ``wave`` key, and any other
        keys passed to ``ax.plot``, such as ``label`` or ``color``.
    data_kw, medfilt_kw : dict, optional
        Extra keyword arguments for the data and median-filter lines.
    band_kw : dict, optional
        Keyword arguments for the uncertainty band. The band is drawn only when this is
        given, so pass ``{}`` for the default look.

    Returns
    -------
    matplotlib.axes.Axes
        The same axes.
    """
    w = _rest(wave, z)

    if data is not None:
        if unc is not None and band_kw is not None:
            u = np.asarray(unc, float)
            ax.fill_between(
                w,
                data - u,
                data + u,
                **{"alpha": 0.25, "lw": 0, "color": "0.6", **band_kw},
            )
        ax.plot(w, data, **{"color": "0.4", "lw": 0.5, "label": "DESI spectrum", **(data_kw or {})})

    if medfilt is not None:
        ax.plot(
            w, medfilt, **{"color": "k", "lw": 1.0, "label": "median filter", **(medfilt_kw or {})}
        )

    for m in models or []:
        m = dict(m)
        flux = m.pop("flux")
        mw = _rest(m.pop("wave"), z) if "wave" in m else w
        ax.plot(mw, flux, **{"lw": 1.2, **m})

    ax.set_ylabel(DESI_FLUX_LABEL)
    if data is not None or medfilt is not None or models:
        ax.legend(frameon=False, fontsize="small")
    return ax


def plot_residual(
    ax,
    wave,
    *,
    z=None,
    chi=None,
    data=None,
    model=None,
    unc=None,
    mask=None,
    levels=(2, 5),
    line_kw=None,
    **plot_kw,
):
    """Draw the residual in units of sigma against rest wavelength.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    wave : np.ndarray
        Wavelength in Angstrom, shifted to rest frame when ``z`` is given.
    z : float, optional
        Redshift.
    chi : np.ndarray, optional
        Residual to plot. If not given it is computed from ``data``, ``model``, ``unc``
        and ``mask`` with ``residual_chi``.
    data, model, unc, mask : np.ndarray, optional
        Inputs for ``residual_chi``.
    levels : tuple of float
        Dashed guide lines are drawn at plus and minus each level, with a solid line at zero.
    line_kw : dict, optional
        Extra keyword arguments for the guide lines.
    **plot_kw
        Extra keyword arguments for the residual line.

    Returns
    -------
    matplotlib.axes.Axes
        The same axes.

    Raises
    ------
    ValueError
        If neither ``chi`` nor all of ``data``, ``model`` and ``unc`` are given.
    """
    w = _rest(wave, z)
    if chi is None:
        if data is None or model is None or unc is None:
            raise ValueError("pass chi=..., or data + model + unc")
        chi = residual_chi(data, model, unc, mask)
    ax.plot(w, chi, **{"color": "0.3", "lw": 0.5, **plot_kw})
    ax.axhline(0.0, color="0.5", lw=0.8)
    lk = {"color": "0.5", "ls": "--", "lw": 0.8, **(line_kw or {})}
    for lv in levels:
        ax.axhline(+lv, **lk)
        ax.axhline(-lv, **lk)
    ax.set_xlabel(REST_WAVE_LABEL)
    ax.set_ylabel(r"$\chi = (d - m)/\sigma$")
    return ax


def spectrum_figure(
    wave,
    *,
    extra_panels=0,
    height_ratios=None,
    figsize=(9, 5),
    apj_style=True,
    **spectrum_kwargs,
):
    """Make a figure with the spectrum on top and an empty residual panel below.

    The residual is left for the caller to draw with ``plot_residual``, so it is always
    clear which model it compares against.

    Parameters
    ----------
    wave : np.ndarray
        Wavelength in Angstrom, passed to ``plot_spectrum``.
    extra_panels : int
        Number of empty panels added below, sharing the x axis.
    height_ratios : list of float, optional
        Panel heights. The default is 3 for the spectrum and 1 for each other panel.
    figsize : tuple of float
        Figure size in inches.
    apj_style : bool
        Apply ``use_apj_style`` first. False keeps the active style.
    **spectrum_kwargs
        Passed to ``plot_spectrum``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    axes : np.ndarray of matplotlib.axes.Axes
        Spectrum panel, residual panel, then the extra panels.
    """
    if apj_style:
        use_apj_style()

    n = 2 + int(extra_panels)
    if height_ratios is None:
        height_ratios = [3, 1] + [1] * int(extra_panels)
    fig, axes = plt.subplots(
        n,
        1,
        sharex=True,
        figsize=figsize,
        gridspec_kw={"height_ratios": height_ratios, "hspace": 0.05},
        squeeze=False,
    )
    axes = axes[:, 0]
    plot_spectrum(axes[0], wave, **spectrum_kwargs)
    axes[0].tick_params(labelbottom=False)
    return fig, axes


def mark_lines(ax, lines, fontsize=16):
    """Mark spectral lines with ticks at the top of the axes and one label above each group.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes with rest wavelength in Angstrom on x and its final x limits.
    lines : dict
        Rest wavelengths of each label, such as ``EMISSION_LINES`` or ``ABSORPTION_LINES``. The
        label sits at their median. Groups outside the x limits are left out.
    fontsize : float
        Label size.

    Returns
    -------
    list of matplotlib.text.Text
        The labels.
    """
    lo, hi = ax.get_xlim()
    labels = []
    for label, waves in lines.items():
        mid = np.median(waves)
        if lo < mid < hi:
            for w in waves:
                ax.axvline(w, ymin=0.95, ymax=1.0, color="k", lw=1.2)
            kw = {"rotation": 90, "ha": "center", "va": "bottom", "fontsize": fontsize}
            labels.append(ax.text(mid, 1.01, label, transform=ax.get_xaxis_transform(), **kw))
    return labels


def add_cutout(ax, image, rect=(0.885, 0.58, 0.11, 0.34), pixscale=0.262):
    """Inset an image of the galaxy with the 1.5 arcsec DESI fibre drawn at its centre.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    image : np.ndarray or PIL.Image.Image
        The image, north up.
    rect : tuple of float
        Left, bottom, width and height of the inset in axes units.
    pixscale : float
        Image scale in arcsec per pixel.

    Returns
    -------
    matplotlib.axes.Axes
        The inset.
    """
    inset = ax.inset_axes(rect)
    inset.imshow(image, origin="upper")
    ny, nx = np.shape(image)[:2]
    centre = ((nx - 1) / 2, (ny - 1) / 2)
    inset.add_patch(Circle(centre, 0.75 / pixscale, fill=False, ec="lime", lw=1.0))
    inset.set_axis_off()
    return inset


def spectrum_page(spectrum, label, image, cross=None, *, n_median=9, fontsize=16):
    """Draw one spectrum as the top panel of ``ladder_figure``, with its image and no model.

    The y axis stops at the 99.5th percentile of the flux, so strong lines run off the top. It goes
    higher where the label (left) or the image (right) would cover the continuum.

    Parameters
    ----------
    spectrum : specutils.Spectrum
        Observed frame spectrum with a mask and a redshift, from ``hubersed.io.desi``.
    label : str
        Text of the box at the top left.
    image : np.ndarray
        Image for ``add_cutout``.
    cross : str, optional
        Colour of a cross over the whole panel. None draws no cross.
    n_median : int
        Width in pixels of the median filter.
    fontsize : float
        Size of all text.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    good, flux = ~spectrum.mask, np.where(spectrum.mask, np.nan, spectrum.flux.value)
    median = np.full(flux.size, np.nan)
    median[good] = medfilt(flux[good], n_median)
    rest = spectrum.spectral_axis.value / (1 + spectrum.redshift.value)
    fig, ax = plt.subplots(figsize=(14, 4.5))
    data_kw = {"color": "0.6", "lw": 0.6, "label": "DESI Spectrum"}
    median_kw = {"lw": 0.5, "label": "Median Filter"}
    plot_spectrum(ax, rest, data=flux, data_kw=data_kw, medfilt=median, medfilt_kw=median_kw)
    bottom = min(0, np.nanpercentile(median, 0.5))
    left, right = np.nanpercentile(rest[good], (20, 80))
    blue = np.nanpercentile(median[rest < left], 95) - bottom
    red = np.nanpercentile(flux[rest > right], 95) - bottom
    top = max(np.nanpercentile(flux, 99.5), bottom + blue / 0.8, bottom + red / 0.6)
    ax.set(xlim=rest[good][[0, -1]], ylim=(bottom, top))
    ax.set_xlabel(REST_WAVE_LABEL, fontsize=fontsize)
    ax.yaxis.label.set_size(fontsize)
    ax.tick_params(labelsize=fontsize)
    add_cutout(ax, image, rect=(0.885, 0.64, 0.11, 0.34))
    box = {"facecolor": "white", "edgecolor": "k", "boxstyle": "round,pad=0.25"}
    ax.text(0.01, 0.93, label, transform=ax.transAxes, va="top", fontsize=fontsize, bbox=box)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=fontsize)
    if cross:
        for y in ((0, 1), (1, 0)):
            ax.plot((0, 1), y, color=cross, lw=3, transform=ax.transAxes, zorder=10)
    return fig


def _step_flux(step, key):
    """Return ``step[key]`` in DESI flux units, NaN at pixels that were not fitted."""
    flux = to_flambda(step["wave"] * u.AA, step[key] * u.mgy).value
    return np.where(step["mask"], flux, np.nan)


def ladder_figure(steps, lines, *, n_median=9, fontsize=16):
    """Draw a spectrum with the model of the last step, and one residual panel per step.

    Parameters
    ----------
    steps : list of dict
        One fit of the same galaxy per dict, from top to bottom. The keys are ``wave`` (observed,
        in Angstrom), ``z``, ``flux``, ``unc`` and ``model`` (in maggies), ``mask`` (True for
        fitted pixels), ``color`` and, to name the panel, ``label``.
    lines : dict
        Lines to mark, passed to ``mark_lines``.
    n_median : int
        Width in pixels of the median filter of the data.
    fontsize : float
        Size of all text.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    axes : np.ndarray of matplotlib.axes.Axes
        Spectrum panel, then the residual panels. Pixels that were not fitted are blank.
    """
    top = steps[-1]
    wave, mask = top["wave"], top["mask"]
    data = _step_flux(top, "flux")
    med = np.full(data.size, np.nan)
    med[mask] = medfilt(data[mask], n_median)
    fig, axes = spectrum_figure(
        wave,
        z=top["z"],
        extra_panels=len(steps) - 1,
        figsize=(14, 4 + 1.6 * len(steps)),
        data=data,
        data_kw={"color": "0.6", "lw": 0.6, "label": "DESI Spectrum"},
        medfilt=med,
        medfilt_kw={"lw": 0.5, "label": "Median Filter"},
        models=[
            {
                "flux": _step_flux(top, "model"),
                "color": top["color"],
                "lw": 0.9,
                "label": "Model Fit",
            }
        ],
    )
    for ax, s in zip(axes[1:], steps, strict=True):
        chi = residual_chi(s["flux"], s["model"], s["unc"], s["mask"])
        guide = {"color": "0.3", "lw": 1.0}
        plot_residual(
            ax, s["wave"], z=s["z"], chi=chi, levels=(2,), line_kw=guide, color=s["color"]
        )
        ax.set(ylim=(-5, 5), yticks=(-4, -2, 0, 2, 4), ylabel=r"$\chi$")
        if "label" in s:
            box = {"facecolor": "white", "edgecolor": s["color"], "boxstyle": "round,pad=0.25"}
            kw = {"transform": ax.transAxes, "va": "top", "fontsize": fontsize, "bbox": box}
            ax.text(0.01, 0.93, s["label"], **kw)
    fitted = np.concatenate([_rest(s["wave"], s["z"])[s["mask"]] for s in steps])
    axes[0].set(xlim=(fitted.min(), fitted.max()))
    axes[0].set_ylim(bottom=0)
    for ax in axes:
        ax.label_outer()
        ax.tick_params(labelsize=fontsize)
        ax.xaxis.label.set_size(fontsize)
        ax.yaxis.label.set_size(fontsize)
    # The legend goes just above the tallest line label.
    to_axes = axes[0].transAxes.inverted()
    labels = mark_lines(axes[0], lines, fontsize)
    height = max((to_axes.transform(t.get_window_extent().max)[1] for t in labels), default=1.0)
    kw = {"loc": "lower center", "bbox_to_anchor": (0.5, height), "ncol": 3}
    axes[0].legend(frameon=False, fontsize=fontsize, **kw)
    return fig, axes


def windows_figure(steps, windows=LINE_WINDOWS, *, vmax=500.0, data_label="DESI Spectrum"):
    """Draw the data and the model of every step around each line, with the residuals below.

    Parameters
    ----------
    steps : list of dict
        As in ``ladder_figure``. The data are drawn from the last step, so every step should be a
        fit to the same data.
    windows : dict
        Title and rest wavelength in Angstrom of each line.
    vmax : float
        Half-width of the windows in km/s. The chi2/N in each panel covers the fitted pixels
        inside it.
    data_label : str
        Name of the data in the legend.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    axes : np.ndarray of matplotlib.axes.Axes
        Flux panels in the first row, residual panels in the second, one column per line.
    """
    use_apj_style()
    fig, axes = plt.subplots(
        2,
        len(windows),
        figsize=(3 * len(windows), 5.4),
        sharex="col",
        squeeze=False,
        gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.04, "wspace": 0.22},
    )
    for (top, bottom), (title, centre) in zip(axes.T, windows.items(), strict=True):
        v = [c.to_value("km/s") * (_rest(s["wave"], s["z"]) / centre - 1) for s in steps]
        near = [np.abs(x) < vmax + 80 for x in v]  # a little wider, so the curves reach the edges
        top.plot(v[-1][near[-1]], _step_flux(steps[-1], "flux")[near[-1]], color="0.2", lw=1.6)
        for s, x, n in zip(steps, v, near, strict=True):
            chi = residual_chi(s["flux"], s["model"], s["unc"], s["mask"])
            inside = s["mask"] & (np.abs(x) <= vmax)
            if not inside.any():
                continue
            label = rf"$\chi^2/N$ = {np.mean(chi[inside] ** 2):.1f}"
            top.plot(x[n], _step_flux(s, "model")[n], color=s["color"], lw=1.1, label=label)
            bottom.plot(x[n], chi[n], color=s["color"], lw=0.9)
        top.set_xlim(-vmax, vmax)
        top.set_title(title, fontsize=14, pad=4)
        lo, hi = top.get_ylim()
        top.set_ylim(lo, lo + 1.35 * (hi - lo))  # room for the chi2 legend above the lines
        top.legend(*top.get_legend_handles_labels(), frameon=False, fontsize=10, loc="upper left")
        for level in (-2, 2):
            bottom.axhline(level, color="0.3", ls=":", lw=0.8)
        bottom.axhline(0, color="0.3", lw=0.6)
        bottom.set(ylim=(-5, 5), yticks=(-4, -2, 0, 2, 4))
        bottom.set_xlabel(r"velocity [km s$^{-1}$]", fontsize=12)
    axes[0, 0].set_ylabel(DESI_FLUX_LABEL, fontsize=13)
    axes[1, 0].set_ylabel(r"$\chi$", fontsize=13)
    handles = [plt.Line2D([], [], color="0.2", lw=2, label=data_label)]
    handles += [
        plt.Line2D([], [], color=s["color"], lw=3, label=s.get("label", "Model Fit")) for s in steps
    ]
    kw = {"loc": "lower center", "bbox_to_anchor": (0.5, 0.9), "ncol": 5, "columnspacing": 1.2}
    fig.legend(handles=handles, frameon=False, fontsize=13, handlelength=1.6, **kw)
    return fig, axes
