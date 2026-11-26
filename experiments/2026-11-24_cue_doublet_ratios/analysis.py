"""Compare the line ratios Cue keeps inside each free-line column with PyNeb atomic data.

QUESTION: Do Cue's within-ion ratios match atomic physics and the density curves?
HYPOTHESIS: The fixed doublets agree with PyNeb within 2%. The density doublets follow PyNeb's curve
    at T = 1e4 K within 5% over log n_H = 1 to 4.
INPUTS: the cuejax emulator and PyNeb's default atomic data, both at the versions in uv.lock.
SEED: none. The grid is fixed.
COMMAND: uv run python experiments/2026-11-24_cue_doublet_ratios/analysis.py
RESULT: Hypothesis fails. Cue medians sit within 1.2% of PyNeb for [OIII], [NII] and [NeIII] but 4.6%
    high for [OI], with grid scatter of 3-10%. Density doublets agree within 2% ([OII] 3729/3726) and
    7% ([SII]) at log n_H <= 2, and deviate up to 13% above. [OII] 7323/7332 agrees within 3.4%.
    Assumptions: T = 1e4 K, n_e = n_H, Cue's default ionizing spectrum, Cue's 7323 and 7332 lines
    taken as the two-line blends, and PyNeb's default atomic data as the reference.
    Follow-ups: all four fixed-doublet offsets lie within Cue's 1-sigma emulator error of the ratio
    (5.7-8.3%). At T from Cue's [OIII] 4363/5007 the density doublets still miss 5% above log n_H ~ 2.5;
    [OII] 3729/3726 runs up to 11% high (error 5.0%), [SII] up to 9.9% off (error 5.9%). Extra
    assumptions: independent line errors, and T[OIII] standing in for the O+ and S+ zone. At T from
    Cue's [NII] 5755/6584 the misses barely change ([OII] 11.1%, [SII] 9.4%), so the choice of
    temperature does not explain them.
FIGURES: none. Tables ratios.txt, emulator_errors.txt, density_toiii.txt and density_tnii.txt in
    results/2026-11-24_cue_doublet_ratios/.
"""

# %%
import importlib.resources
from pathlib import Path

import numpy as np
import pyneb as pn
from cuejax.emulator import Emulator

OUT = Path(__file__).resolve().parents[2] / "results" / "2026-11-24_cue_doublet_ratios"
LOGU = np.array([-4.0, -3.0, -2.0, -1.0])
LOGZ = np.array([-2.0, -1.0, -0.5, 0.0, 0.5])
LOGN = np.arange(1.0, 4.01, 0.25)
TE = 1.0e4

# Each pair is the Cue numerator and denominator lines, then the PyNeb atom and the wavelengths
# summed for the numerator and the denominator.
FIXED = {
    "[OIII] 5007/4959": (("O 3 5006.84A",), ("O 3 4958.91A",), ("O", 3), (5007,), (4959,)),
    "[NII] 6584/6548": (("N 2 6583.45A",), ("N 2 6548.05A",), ("N", 2), (6584,), (6548,)),
    "[OI] 6300/6363": (("O 1 6300.30A",), ("O 1 6363.78A",), ("O", 1), (6300,), (6364,)),
    "[NeIII] 3869/3968": (("Ne 3 3868.76A",), ("Ne 3 3967.47A",), ("Ne", 3), (3869,), (3968,)),
}
DENSITY = {
    "[OII] 3729/3726": (("O 2 3728.81A",), ("O 2 3726.03A",), ("O", 2), (3729,), (3726,)),
    "[SII] 6716/6731": (("S 2 6716.44A",), ("S 2 6730.82A",), ("S", 2), (6716,), (6731,)),
    "[OII] 7323/7332": (("O 2 7323.00A",), ("O 2 7332.00A",), ("O", 2), (7319, 7320), (7330, 7331)),
}


# %%
def cue_lines():
    """Return the Cue line luminosities on the grid, the grid columns and the line names.

    Returns
    -------
    lum : np.ndarray
        Line luminosities in Lsun, one row per grid point.
    grid : np.ndarray
        Columns log U, log Z and log n_H of each row.
    names : list of str
        Cue line names, in the column order of ``lum``.
    """
    emul = Emulator(num_lines=128)
    grid = np.array(np.meshgrid(LOGU, LOGZ, LOGN, indexing="ij")).reshape(3, -1).T
    n = len(grid)
    default = {k: np.full(n, float(emul.params[k])) for k in emul.free_parameter_order}
    default.update(gas_logu=grid[:, 0], gas_logz=grid[:, 1], gas_logn=grid[:, 2])
    default.update(gas_logno=np.zeros(n), gas_logco=np.zeros(n))
    lum = np.asarray(emul.predict_lines(**default))
    return lum, grid, [" ".join(s.split()) for s in emul.line_names]


def cue_ratio(lum, names, num, den):
    """Return the ratio of the summed Cue lines ``num`` to the summed lines ``den``."""
    idx = {s: i for i, s in enumerate(names)}
    return lum[:, [idx[s] for s in num]].sum(1) / lum[:, [idx[s] for s in den]].sum(1)


def pyneb_ratio(atom, num, den, den_e, tem=TE):
    """Return the PyNeb emissivity ratio and the transitions used.

    Parameters
    ----------
    atom : tuple
        Element and ionization stage.
    num, den : tuple of int
        Wavelength labels summed for the numerator and the denominator.
    den_e : float
        Electron density in cm^-3.
    tem : float
        Electron temperature in K.

    Returns
    -------
    ratio : float
        Numerator over denominator emissivity.
    waves : str
        The matched wavelengths in Angstrom.
    """
    a = pn.Atom(*atom)
    tr = {w: a.getTransition(w) for w in num + den}

    def em(ws):
        return sum(float(a.getEmissivity(tem, den_e, lev_i=tr[w][0], lev_j=tr[w][1])) for w in ws)

    waves = " ".join(f"{a.wave_Ang[tr[w][0] - 1, tr[w][1] - 1]:.2f}" for w in num + den)
    return em(num) / em(den), waves


# %%
def main():
    """Write the comparison table and print the summary."""
    OUT.mkdir(parents=True, exist_ok=True)
    lum, grid, names = cue_lines()
    lines = [
        f"# Cue grid: log U {LOGU.tolist()}, log Z {LOGZ.tolist()}, log n_H 1-4 step 0.25",
        "# Cue ionizing spectrum at the cuejax default; log N/O = log C/O = 0.",
        f"# PyNeb {pn.__version__} default atomic data at T = {TE:.0f} K, n_e = n_H.",
        "",
    ]
    summary = []

    lines.append("# Fixed doublets: PyNeb at n_e = 100 cm^-3; Cue min, median, max over the grid")
    lines.append("pair  pyneb_waves  pyneb  cue_min  cue_med  cue_max  max_abs_dev")
    for key, (cn, cd, atom, pn_n, pn_d) in FIXED.items():
        r = cue_ratio(lum, names, cn, cd)
        ref, waves = pyneb_ratio(atom, pn_n, pn_d, 100.0)
        dev = np.max(np.abs(r / ref - 1))
        lines.append(
            f"{key}  [{waves}]  {ref:.4f}  {r.min():.4f}  {np.median(r):.4f}  "
            f"{r.max():.4f}  {dev:.4f}"
        )
        summary.append((key, dev, 0.02))

    lines += [
        "",
        "# Density doublets: per log n_H and log Z, Cue median over log U; dev is max over U",
    ]
    lines.append("pair  log_n  log_Z  pyneb  cue_med  max_abs_dev")
    for key, (cn, cd, atom, pn_n, pn_d) in DENSITY.items():
        r = cue_ratio(lum, names, cn, cd)
        worst = 0.0
        for logn in LOGN:
            ref, waves = pyneb_ratio(atom, pn_n, pn_d, 10**logn)
            for logz in LOGZ:
                sel = np.isclose(grid[:, 2], logn) & np.isclose(grid[:, 1], logz)
                dev = np.max(np.abs(r[sel] / ref - 1))
                worst = max(worst, dev)
                lines.append(
                    f"{key}  {logn:.2f}  {logz:+.1f}  {ref:.4f}  {np.median(r[sel]):.4f}  {dev:.4f}"
                )
        lines.append(f"# {key} PyNeb transitions [{waves}]")
        summary.append((key, worst, 0.05))

    head = ["# Summary: pair, max |Cue/PyNeb - 1| over the grid, threshold, pass"]
    head += [f"# {k}  {d:.4f}  {t:.2f}  {'pass' if d <= t else 'FAIL'}" for k, d, t in summary]
    (OUT / "ratios.txt").write_text("\n".join(head + [""] + lines) + "\n")
    print("\n".join(head))
    emulator_check(lum, names)
    for diag in T_DIAGS:
        temperature_check(lum, grid, names, diag)


# %%
def emulator_frac_error(wanted):
    """Return Cue's 1-sigma fractional emulator error for each named line.

    The error file lists the lines in the emulator's own order, the order of eline_names.dat, so
    it is read here directly rather than through the Emulator attribute.
    """
    d = importlib.resources.files("cuejax.data")
    err = np.loadtxt(d / "eline_frac_error.dat")
    order = [" ".join(row) for row in np.loadtxt(d / "eline_names.dat", dtype=str)]
    return {n: float(err[order.index(n)]) for n in wanted}


def emulator_check(lum, names):
    """Compare the fixed-doublet scatter about PyNeb with Cue's emulator error of the ratio.

    The ratio error is the two line errors added in quadrature, which assumes they are independent.
    A pair is consistent when both its median offset and its rms offset are within that error.
    """
    out = [
        "# Fixed doublets against Cue's 1-sigma emulator error (eline_frac_error.dat)",
        "pair  e_num  e_den  sigma_ratio  median_offset  rms_offset  max_abs_dev  consistent",
    ]
    for key, (cn, cd, atom, pn_n, pn_d) in FIXED.items():
        e = emulator_frac_error(cn + cd)
        sig = np.hypot(e[cn[0]], e[cd[0]])
        off = cue_ratio(lum, names, cn, cd) / pyneb_ratio(atom, pn_n, pn_d, 100.0)[0] - 1
        med, rms = np.median(off), np.sqrt(np.mean(off**2))
        ok = "yes" if abs(med) <= sig and rms <= sig else "no"
        out.append(
            f"{key}  {e[cn[0]]:.4f}  {e[cd[0]]:.4f}  {sig:.4f}  {med:+.4f}  {rms:.4f}  "
            f"{np.abs(off).max():.4f}  {ok}"
        )
    (OUT / "emulator_errors.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


# %%
T_DIAGS = {
    "[OIII]": (("O", 3), "O 3 4363.21A", "O 3 5006.84A", 4363, 5007, "density_toiii.txt"),
    "[NII]": (("N", 2), "N 2 5754.61A", "N 2 6583.45A", 5755, 6584, "density_tnii.txt"),
}


def temperature_check(lum, grid, names, diag):
    """Repeat the density-doublet comparison at the temperature from a Cue auroral line ratio.

    ``diag`` is a key of ``T_DIAGS``: [OIII] 4363/5007 or [NII] 5755/6584.

    PyNeb inverts the ratio at each grid point's density. Points where the inversion fails are
    counted and left out.
    """
    atom, aur, neb, w_aur, w_neb, fname = T_DIAGS[diag]
    ion = pn.Atom(*atom)
    r43 = cue_ratio(lum, names, (aur,), (neb,))
    t3 = np.array(
        [
            float(ion.getTemDen(r, den=10**n, wave1=w_aur, wave2=w_neb))
            for r, n in zip(r43, grid[:, 2], strict=True)
        ]
    )
    e43 = emulator_frac_error((aur,))[aur]
    out = [
        f"# T from Cue {diag} {w_aur}/{w_neb} via PyNeb; Cue 1-sigma emulator error of {w_aur} = "
        f"{e43:.4f}",
        f"# T{diag} median (min, max) per log Z: "
        + "; ".join(
            f"{z:+.1f}: {np.nanmedian(t3[np.isclose(grid[:, 1], z)]):.0f} "
            f"({np.nanmin(t3[np.isclose(grid[:, 1], z)]):.0f}, "
            f"{np.nanmax(t3[np.isclose(grid[:, 1], z)]):.0f})"
            for z in LOGZ
        ),
        f"# inversion failed at {int(np.isnan(t3).sum())} of {len(t3)} grid points",
        "",
        "pair  log_n  max_abs_dev  median_dev",
    ]
    summary = []
    for key, (cn, cd, atom, pn_n, pn_d) in DENSITY.items():
        r = cue_ratio(lum, names, cn, cd)
        ref = np.array(
            [
                pyneb_ratio(atom, pn_n, pn_d, 10**n, tem=t)[0] if np.isfinite(t) else np.nan
                for n, t in zip(grid[:, 2], t3, strict=True)
            ]
        )
        dev = r / ref - 1
        for logn in LOGN:
            d = dev[np.isclose(grid[:, 2], logn) & np.isfinite(dev)]
            out.append(f"{key}  {logn:.2f}  {np.abs(d).max():.4f}  {np.median(d):+.4f}")
        worst = np.nanmax(np.abs(dev))
        e = emulator_frac_error(cn + cd)
        sig = np.hypot(e[cn[0]], e[cd[0]])
        summary.append(
            f"# {key}  {worst:.4f}  0.05  {'pass' if worst <= 0.05 else 'FAIL'}  {sig:.4f}"
        )
    head = [
        f"# Summary at T{diag}: pair, max |Cue/PyNeb - 1|, threshold, pass, "
        "Cue 1-sigma emulator error of the ratio"
    ] + summary
    (OUT / fname).write_text("\n".join(head + [""] + out) + "\n")
    print("\n".join(head + out[:3]))


if __name__ == "__main__":
    main()
