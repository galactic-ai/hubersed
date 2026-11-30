"""t50 and sSFR10 of the mfrac.py draws of the case-1 steps 1, 4, 9 and 10.

t50 is the lookback time by which half the formed mass had formed. The SFR is constant inside each
age bin, as in prospect's FastStepBasis, so the formed mass grows linearly inside a bin. SFR10 is the
mass formed in the last 10 Myr over 10 Myr. sSFR10 divides it by the surviving mass of mfrac.py, as
2026-11-01_poco_repeats/derived.py does for sSFR100. Bin masses, SFRs and the cumulative mass come
from prospect.plotting.sfh. The age bins are the ones stored in each step's results file.
COMMAND: ``uv run --no-sync python experiments/2026-11-07_emline_ladder_39627770174637084/sfh_derived.py``.
OUTPUT: sfh_derived.npz (index, t50, log_sfr10, log_ssfr10, and per age bin edges_gyr and
log_ssfr_bins, the bin SFR over the surviving mass) next to each step's mfrac.npz, and sfh_bins.txt
(median and 16-84% of log_ssfr_bins per step and bin) in the ladder results folder.
"""

import json

import h5py
import numpy as np
from prospect.io.read_results import results_from
from prospect.plotting.sfh import nonpar_recent_sfr, ratios_to_sfrs, sfh_to_cmf

from hubersed.paths import PATHS

LADDER = PATHS["RESULTS"] / "2026-11-07_emline_ladder_39627770174637084"
REFIT = PATHS["RESULTS"] / "2026-11-25_emline_masked_broad"
STEP_DIRS = {
    1: LADDER / "step1_dr1_miles_zeroed_cue_neff1024",
    4: LADDER / "step4_dr1_rmatrix_cue_neff1024",
    9: REFIT / "step9_dr1_masked_broad_neff1024",
    10: REFIT / "step10_recoadd_masked_broad_neff1024",
}


def t50_gyr(logmass, logsfr_ratios, agebins):
    """Return the lookback time in Gyr by which half the formed mass had formed.

    Parameters
    ----------
    logmass : np.ndarray
        Log total formed mass of each draw.
    logsfr_ratios : np.ndarray
        SFR ratios of adjacent bins of each draw, shape ``(n, nbin - 1)``.
    agebins : np.ndarray
        Bin edges as log10 lookback time in years, shape ``(nbin, 2)``.

    Returns
    -------
    np.ndarray
        t50 of each draw.
    """
    sfrs = np.array(
        [ratios_to_sfrs(m, r, agebins) for m, r in zip(logmass, logsfr_ratios, strict=True)]
    )
    ages, cmf = sfh_to_cmf(sfrs, agebins)
    # cmf[:, i] is the share of the mass formed before lookback ages[i], so it falls with ages
    return np.array([np.interp(0.5, c[::-1], ages[::-1]) for c in np.atleast_2d(cmf)])


def step_quantities(folder):
    """Return t50, log SFR10 and log sSFR10 of the mfrac.py draws in ``folder``.

    Parameters
    ----------
    folder : pathlib.Path
        Results folder of one step, with its results file and mfrac.npz.

    Returns
    -------
    dict
        The draw index and the three quantities, one value per draw.
    """
    path = folder / f"{folder.name}.h5"
    res, _, _ = results_from(str(path))
    with h5py.File(path, "r") as f:
        agebins = np.array(json.loads(f.attrs["model_params"])["agebins"], float)
    mf = np.load(folder / "mfrac.npz")
    chain = res["chain"][mf["index"]]
    logmass, ratios = chain["logmass"].reshape(-1), chain["logsfr_ratios"]
    assert np.allclose(logmass, mf["logmass"]), "draws differ from mfrac.py"
    sfr10 = nonpar_recent_sfr(logmass, ratios, agebins, sfr_period=0.01)
    sfrs = np.array([ratios_to_sfrs(m, r, agebins) for m, r in zip(logmass, ratios, strict=True)])
    edges = np.append(10 ** agebins[:, 0], 10 ** agebins[-1, 1]) / 1e9
    return {
        "index": mf["index"],
        "t50": t50_gyr(logmass, ratios, agebins),
        "log_sfr10": np.log10(sfr10),
        "log_ssfr10": np.log10(sfr10) - mf["logmass_surv"],
        "edges_gyr": edges,
        "log_ssfr_bins": np.log10(sfrs) - mf["logmass_surv"][:, None],
    }


def main():
    """Write sfh_derived.npz for every step that has mfrac.npz, and the per-bin table."""
    rows = []
    for step, folder in STEP_DIRS.items():
        if not (folder / "mfrac.npz").exists():
            print(f"step {step}: no mfrac.npz yet")
            continue
        q = step_quantities(folder)
        np.savez(folder / "sfh_derived.npz", **q)
        text = ", ".join(
            f"{k} {np.median(q[k]):.3f} [{np.percentile(q[k], 16):.3f}, {np.percentile(q[k], 84):.3f}]"
            for k in ("t50", "log_sfr10", "log_ssfr10")
        )
        print(f"step {step}: {text}")
        e, b = q["edges_gyr"], q["log_ssfr_bins"]
        rows.append(f"step {step}")
        for i in range(b.shape[1]):
            lo, mid, hi = np.percentile(b[:, i], (16, 50, 84))
            rows.append(f"  {e[i]:.4f}-{e[i + 1]:.4f} Gyr  log sSFR {mid:.2f} [{lo:.2f}, {hi:.2f}]")
    (LADDER / "sfh_bins.txt").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
