"""Upper limits W of the uniform rest-frame EW priors of the line columns, from FastSpecFit.

W of an ion is the 99.99th percentile of its summed FastSpecFit EW in the parent sample.
``scripts/make_line_ew_limits.py`` writes them to ``ION_LIMITS``.
"""

from pathlib import Path

import numpy as np
from astropy.io import fits

ION_LIMITS = Path(__file__).with_name("ion_limits.json")
QUANTILE = 99.99
# Each column: its FastSpecFit lines. "[OI]" and "[NeIII]" also carry the line FastSpecFit
# lacks ([OI]6363, [NeIII]3968), added at Cue's median ratio to the measured one.
FSF_IONS = {
    "[SII]": ("SII_6716", "SII_6731"),
    "[OI]": ("OI_6300",),
    "[ArIII]7135": ("ARIII_7135",),
    "[OIII]4363": ("OIII_4363",),
    "[OII]7325": ("OII_7320", "OII_7330"),
    "[NII]5755": ("NII_5755",),
    "[NeIII]": ("NEIII_3869",),
    "[SIII]6312": ("SIII_6312",),
    "[SIII]9069": ("SIII_9069",),
    "[OII]": ("OII_3726", "OII_3729"),
    "[OIII]": ("OIII_4959", "OIII_5007"),
    "[NII]": ("NII_6548", "NII_6584"),
    "H broad": ("HALPHA_BROAD", "HBETA_BROAD"),
}
CUE_PARTNER = {"[OI]": ("[O I] 6363", "[O I] 6300"), "[NeIII]": ("[Ne III] 3968", "[Ne III] 3869")}
BROAD_FORB = ("[OII]", "[OIII]", "[NII]", "[SII]", "[OI]")  # broad W = the ion's narrow W


def cue_ratio(missing, measured, n=500, seed=0):
    """Return Cue's median luminosity ratio of two lines over random gas parameters."""
    import importlib.resources

    from cuejax.emulator import Emulator

    path = importlib.resources.files("cuejax").joinpath("data/cue_emlines_info.dat")
    info = np.genfromtxt(path, dtype=[("wave", "f8"), ("name", "<U20")], delimiter=",")
    names = [str(x).strip() for x in info["name"]]

    emu = Emulator()
    order = list(emu.free_parameter_order)

    theta = np.tile([float(np.atleast_1d(getattr(emu, k))[0]) for k in order], (n, 1))
    rng = np.random.default_rng(seed)

    ranges = {"gas_logu": (-4, -1), "gas_logn": (1, 4), "gas_logz": (-2.2, 0.5),
              "gas_logno": (-1, np.log10(5.4)), "gas_logco": (-1, np.log10(5.4))}  # fmt: skip

    for k, (lo, hi) in ranges.items():
        theta[:, order.index(k)] = rng.uniform(lo, hi, n)

    lum = np.asarray(emu.predict_lines(theta=theta))

    return float(np.median(lum[:, names.index(missing)] / lum[:, names.index(measured)]))


def ion_ew_limits(fastspec, parent):
    """Return W per line column from a FastSpecFit catalogue.

    Parameters
    ----------
    fastspec : str or Path
        FastSpecFit catalogue with METADATA and FASTSPEC extensions.
    parent : array_like of int
        TARGETIDs of the parent sample.

    Returns
    -------
    dict
        Column name to W in Angstrom. A galaxy's EW of an ion is the sum of its lines' EWs, a line
        with EW <= 0 or zero inverse variance counting zero; only parent galaxies enter.
    """
    with fits.open(fastspec, memmap=True) as h:
        meta, fs = h["METADATA"].data, h["FASTSPEC"].data
        gal = meta["SPECTYPE"] == "GALAXY"
        tid = np.asarray(meta["TARGETID"])[gal]
        assert np.unique(tid).size == tid.size, "repeated TARGETID in FastSpecFit"
        good = np.isin(tid, parent)
        ew = {}
        for line in sum(FSF_IONS.values(), ()):
            e = np.asarray(fs[f"{line}_EW"])[gal]
            ok = good & (e > 0) & (np.asarray(fs[f"{line}_EW_IVAR"])[gal] > 0)
            ew[line] = np.where(ok, e, np.nan)

    weight = {ion: 1 + cue_ratio(*pair) for ion, pair in CUE_PARTNER.items()}
    limits = {}

    for ion, members in FSF_IONS.items():
        total = weight.get(ion, 1.0) * sum(np.nan_to_num(ew[m]) for m in members)
        seen = np.any([np.isfinite(ew[m]) for m in members], axis=0)
        e = np.where(seen & (total > 0), total, np.nan)
        limits[ion] = float(np.nanpercentile(e, QUANTILE))

    limits.update({f"{ion} broad": limits[ion] for ion in BROAD_FORB})
    return limits
