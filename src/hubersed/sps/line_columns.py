"""Broad line columns for the Cue model, with their ions, the line widths and the line mask."""

import numpy as np
from astropy.constants import c

BALMER_PREFIX = "Ba-"
SIGMA_NARROW_MIN = 10.0  # km/s
SIGMA_NARROW_INIT = 130.0  # km/s
# broad width = r * narrow, bounds from the EmFit widths of the parent sample
# (2026-11-10_line_width_split: narrow Halpha p99 408 km/s; second-component ratio p5 1.1-1.3,
# p99 13.5 (Halpha) to 38 ([OIII]))
SIGMA_NARROW_MAX = 450.0  # km/s
RATIO_MIN, RATIO_MAX = 1.2, 40.0
RATIO_INIT = 2.4  # median Halpha second-component ratio
VBROAD_MAX = 300.0  # km/s, bound on the broad offset
# The broad columns whose amplitudes are parameters: column name to its rest-frame EW parameter.
BROAD_EW = {"H broad": "ew_broad_h", "[OII] broad": "ew_broad_oii", "[OIII] broad": "ew_broad_oiii",
            "[NII] broad": "ew_broad_nii"}  # fmt: skip
# Lines the fits mask instead of modelling (2026-11-25 ladder steps 9-10), each within MASK_KMS
MASK_KMS = 500.0  # half-width of each line mask
MASK_LINES = ("[O I] 6300", "[O I] 6363", "[S II] 6716", "[S II] 6731", "[Ar III] 7135",
              "[S III] 6312", "[S III] 9069", "[O III] 4363", "[O II] 7323", "[O II] 7332",
              "[N II] 5755")  # fmt: skip
# Each ion with a broad column: its Cue line names (None for the Balmer series) and broad width.
IONS = {
    "H": dict(lines=None, broad="balmer"),
    "[OII]": dict(lines=("[O II] 3726", "[O II] 3729"), broad="forb"),
    "[OIII]": dict(lines=("[O III] 4959", "[O III] 5007"), broad="forb"),
    "[NII]": dict(lines=("[N II] 6548", "[N II] 6584"), broad="forb"),
}


def ion_lines(names):
    """Return the line indices of each ion of ``IONS``.

    Parameters
    ----------
    names : array_like of str
        Line names of the model, as in the Cue line list.

    Returns
    -------
    dict
        Ion name to an integer array of line indices.

    Raises
    ------
    ValueError
        If a line named in ``IONS`` is not in ``names``.
    """
    names = np.char.strip(np.asarray(names).astype(str))
    out = {}
    for ion, spec in IONS.items():
        if spec["lines"] is None:
            out[ion] = np.where(np.char.startswith(names, BALMER_PREFIX))[0]
            continue
        idx = [np.where(names == n)[0] for n in spec["lines"]]
        missing = [n for n, i in zip(spec["lines"], idx, strict=True) if i.size == 0]
        if missing:
            raise ValueError(f"lines {missing} of {ion} are not in the model's line list")
        out[ion] = np.concatenate(idx)
    return out


def broad_width_h(eline_sigma=None, r_broad=None, **extras):
    """Return the Balmer broad width, ``r_broad`` times the narrow width, in km/s."""
    return eline_sigma * r_broad


def broad_width_forb(eline_sigma=None, r_broad_forb=None, **extras):
    """Return the forbidden broad width, ``r_broad_forb`` times the narrow width, in km/s."""
    return eline_sigma * r_broad_forb


def add_line_params(params):
    """Set the narrow line width and add the broad widths and the broad offset.

    The narrow width ``eline_sigma`` gets TopHat(10, 450) km/s and each broad width is the narrow
    width times a free ratio, ``r_broad`` (Balmer) or ``r_broad_forb`` (forbidden), each
    TopHat(1.2, 40). The broad offset gets TopHat(-300, 300) km/s.

    Parameters
    ----------
    params : dict
        Parameter specification with ``eline_sigma``, as from ``build_full_cue_model``.
        Changed in place.

    Returns
    -------
    dict
        ``params``.
    """
    from prospect.models import priors

    params["eline_sigma"] = {
        **params["eline_sigma"],
        "isfree": True,
        "init": SIGMA_NARROW_INIT,
        "prior": priors.TopHat(mini=SIGMA_NARROW_MIN, maxi=SIGMA_NARROW_MAX),
    }
    broad = (
        ("eline_sigma_broad", "r_broad", broad_width_h),
        ("eline_sigma_broad_forb", "r_broad_forb", broad_width_forb),
    )
    for name, ratio, fn in broad:
        params[ratio] = dict(
            N=1, isfree=True, init=RATIO_INIT, prior=priors.TopHat(mini=RATIO_MIN, maxi=RATIO_MAX)
        )
        params[name] = dict(
            N=1,
            isfree=False,
            init=RATIO_INIT * params["eline_sigma"]["init"],
            units="km/s",
            depends_on=fn,
        )
    params["eline_vbroad"] = dict(
        N=1,
        isfree=True,
        init=0.0,
        units="km/s",
        prior=priors.TopHat(mini=-VBROAD_MAX, maxi=VBROAD_MAX),
    )
    return params


def build_columns(names, limits):
    """Return the broad line columns of ``IONS``.

    The columns add to Cue, with width ``eline_sigma_broad`` (H) or ``eline_sigma_broad_forb``
    (forbidden) and offset ``eline_vbroad``. Lines in a column keep Cue's ratios.

    Parameters
    ----------
    names : array_like of str
        Line names of the model, as in the Cue line list.
    limits : dict
        Upper bound W of each column's rest-frame EW prior, keyed by "<ion> broad", as in
        ``hubersed.sps.line_ew_limits.ION_LIMITS``.

    Returns
    -------
    list of prospect.models.line_marginalisation.LineColumn
        The columns in ``IONS`` order.
    """
    from prospect.models.line_marginalisation import LineColumn

    names = np.char.strip(np.asarray(names).astype(str))
    index = ion_lines(names)
    columns = []
    for ion, spec in IONS.items():
        width = "eline_sigma_broad" if spec["broad"] == "balmer" else "eline_sigma_broad_forb"
        name = f"{ion} broad"
        lines = tuple(names[index[ion]])
        columns.append(LineColumn(name, lines, float(limits[name]), width, "eline_vbroad", False))
    return columns


def line_mask(wave_obs, z, rest, kms=MASK_KMS):
    """Return True at observed wavelengths within ``kms`` of any rest wavelength in ``rest``."""
    centre = np.asarray(rest, float)[None, :] * (1 + z)
    return np.any(
        np.abs(np.asarray(wave_obs)[:, None] / centre - 1) < kms / c.to_value("km/s"), axis=1
    )
