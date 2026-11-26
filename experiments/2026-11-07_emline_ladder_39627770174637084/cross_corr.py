"""Correlations between the gas and the stellar and dust quantities of case 1, step by step.

The 2x2 corner draws gas and stars in separate corners, so their cross pairs are not shown. This
gives the Pearson and Spearman coefficient of each cross pair over the 1000 mfrac.py draws of each
step. log Z*/Zsun is the MIST2 value at [alpha/Fe] = 0, as in analysis.py.
COMMAND: ``uv run --no-sync python experiments/2026-11-07_emline_ladder_39627770174637084/cross_corr.py``
after sfh_derived.py.
OUTPUT: cross_corr.txt and corr_all.txt (every pair of the 11 quantities) in
results/2026-11-07_emline_ladder_39627770174637084/
"""

import importlib.util
from pathlib import Path

import numpy as np
from prospect.io.read_results import results_from
from scipy.stats import spearmanr

from hubersed.paths import PATHS

HERE = Path(__file__).resolve().parent
GAS = ("gas_logz", "gas_logno", "gas_logu", "gas_lognH", "gas_logco")
STARS = ("logz_zsun", "logmass_surv", "dust2", "dust_ratio", "t50", "log_ssfr10")


def load(name, path):
    """Return the module at ``path``."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def columns(folder, logz_zsun):
    """Return every gas and stellar quantity of the mfrac.py draws in ``folder``.

    Parameters
    ----------
    folder : pathlib.Path
        Results folder of one step, with its results file, mfrac.npz and sfh_derived.npz.
    logz_zsun : callable
        MIST2 log Z/Zsun as a function of [Fe/H] and [alpha/Fe].

    Returns
    -------
    dict
        One array per quantity, one value per draw.
    """
    res, _, _ = results_from(str(folder / f"{folder.name}.h5"))
    mf, sd = np.load(folder / "mfrac.npz"), np.load(folder / "sfh_derived.npz")
    assert np.array_equal(mf["index"], sd["index"]), "sfh_derived.npz is from other draws"
    chain = res["chain"][mf["index"]]
    col = {n: chain[n].reshape(-1) for n in GAS + ("dust2", "dust_ratio")}
    col["logz_zsun"] = logz_zsun(chain["logzsol"].reshape(-1), 0.0)
    col["logmass_surv"] = mf["logmass_surv"]
    col["t50"], col["log_ssfr10"] = sd["t50"], sd["log_ssfr10"]
    return col


def main():
    """Write the cross-pair coefficients of every step that has sfh_derived.npz."""
    sd = load("sfh_derived", HERE / "sfh_derived.py")
    hist = load("ladder_hist_1101", HERE.parent / "2026-11-01_poco_repeats" / "ladder_hist.py")
    logz_zsun, _ = hist.mist2_logz(PATHS["RESULTS"] / "2026-11-01_poco_repeats" / "mist2_zh.txt")
    rows = ["rows: gas; columns: stars and dust; Pearson r / Spearman rho over 1000 draws"]
    cols = {}
    for step, folder in sd.STEP_DIRS.items():
        if not (folder / "sfh_derived.npz").exists():
            rows.append(f"\nstep {step}: no sfh_derived.npz yet")
            continue
        col = cols[step] = columns(folder, logz_zsun)
        rows += [f"\nstep {step}", f"{'':12s}" + "".join(f"{s:>16s}" for s in STARS)]
        for g in GAS:
            cells = []
            for s in STARS:
                r = np.corrcoef(col[g], col[s])[0, 1]
                rho = spearmanr(col[g], col[s]).statistic
                cells.append(f"{r:+.2f} / {rho:+.2f}".rjust(16))
            rows.append(f"{g:12s}" + "".join(cells))
    res = PATHS["RESULTS"] / "2026-11-07_emline_ladder_39627770174637084"
    (res / "cross_corr.txt").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))
    # every pair of the 11 quantities, Pearson r per step, largest |r| in any step first
    names = GAS + STARS
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
    r = {p: [np.corrcoef(cols[s][p[0]], cols[s][p[1]])[0, 1] for s in cols] for p in pairs}
    order = sorted(pairs, key=lambda p: -max(abs(v) for v in r[p]))
    head = "pair" + "".join(f"{f'step {s}':>9s}" for s in cols) + "  (Pearson r over 1000 draws)"
    lines = [head] + [
        f"{a} - {b}".ljust(28) + "".join(f"{v:+9.2f}" for v in r[(a, b)]) for a, b in order
    ]
    (res / "corr_all.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:25]))


if __name__ == "__main__":
    main()
