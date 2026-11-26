"""Does the z arm of galaxies on fibre 2675 differ from their repeats, unlike other fibres?

QUESTION: for galaxies whose sv3/bright exposures are all on fibre 2675 (or 2676, 2663), how does
the ratio of their sv3/bright coadd to an independent DR1 repeat run with observed wavelength, per
arm, against single-fibre control galaxies?
HYPOTHESIS: if fibre 2675 shares the z-camera problem that gets fibres 2664-2674 flagged BADAMPZ,
its z-arm ratio departs from the controls by more than 3 sigma while its b and r arms agree.
INPUTS: results/2026-11-24_fibre2675_cause/{targets.npz, sparcl_spectra.npz} (pick_targets.py,
fetch.py).
SEED: 0 (bootstrap).
COMMAND: ``uv run python experiments/2026-11-24_fibre2675_cause/analysis.py``.
RESULT: 2026-11-24. 7 of the 15 fibre-2675 galaxies have a usable repeat. Their arm medians match
the 174 controls (z arm -0.027 +- 0.020, 1.4 sigma), so the 3 sigma group test fails. But the step
of 3 of the 7 (-0.22, -0.19, -0.11) lies below all 174 controls (control 16-84% -0.02 to +0.02),
and their median ratio dips to about 0.93 at 8100-8700 A after a bump at the 7600 A r/z join. None
of the 7 is a cont outlier. 2676 and 2663 have one galaxy each, too few to test.
Assumptions: the repeats (other fibres) are clean; deepest usable repeat; 40 A bins.
FIGURES: results/2026-11-24_fibre2675_cause/ratio.png; tables in analysis.txt.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu

from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

OUT = PATHS["RESULTS"] / "2026-11-24_fibre2675_cause"
EDGES = np.arange(3600.0, 9841.0, 40.0)
NORM = (6000.0, 7400.0)
ARMS = {"b": (3600.0, 5550.0), "r": (5800.0, 7500.0), "z": (7650.0, 9800.0)}
STEP = ((8080.0, 8280.0), (8300.0, 8500.0))
SNR_MIN, N_BOOT, SEED = 3.0, 2000, 0


def binned(wave, flux, ivar, mask):
    """Return the inverse-variance mean flux and its error in each wavelength bin."""
    w = np.where((mask == 0) & (ivar > 0) & np.isfinite(flux), ivar, 0.0)
    k = np.digitize(wave, EDGES) - 1
    ok = (k >= 0) & (k < EDGES.size - 1)
    sw = np.bincount(k[ok], weights=w[ok], minlength=EDGES.size - 1)
    sf = np.bincount(k[ok], weights=(w * np.nan_to_num(flux))[ok], minlength=EDGES.size - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sf / sw, 1 / np.sqrt(sw)


def ratios(sp):
    """Return {TARGETID: normalised sv3/bright over best repeat ratio per bin}."""
    wave = sp["wavelength"]
    tid = np.asarray(sp["targetid"], np.int64)
    key = [f"{s}/{p}" for s, p in zip(sp["survey"], sp["program"], strict=True)]
    z = np.asarray(sp["redshift"], float)
    tsnr = np.asarray(sp["tsnr2_bgs"], float)
    out = {}
    for t in np.unique(tid):
        rows = np.flatnonzero(tid == t)
        (i0,) = [i for i in rows if key[i] == "sv3/bright"]
        reps = []
        for i in rows:
            if i == i0 or abs(z[i] - z[i0]) > 0.01 * (1 + z[i0]):
                continue
            good = (sp["mask"][i] == 0) & (sp["ivar"][i] > 0)
            snr = np.median((sp["flux"][i] * np.sqrt(sp["ivar"][i]))[good]) if good.any() else 0.0
            if snr > SNR_MIN:
                reps.append(i)
        if not reps:
            continue
        i1 = max(reps, key=lambda i: tsnr[i])
        f0, e0 = binned(wave, sp["flux"][i0], sp["ivar"][i0], sp["mask"][i0])
        f1, e1 = binned(wave, sp["flux"][i1], sp["ivar"][i1], sp["mask"][i1])
        good = (f0 / e0 > 5) & (f1 / e1 > 5)
        r = np.where(good, f0 / f1, np.nan)
        mid = 0.5 * (EDGES[1:] + EDGES[:-1])
        norm = np.nanmedian(r[(mid > NORM[0]) & (mid < NORM[1])])
        if np.isfinite(norm) and norm > 0:
            out[int(t)] = r / norm
    return out


def band(r, lo, hi):
    """Return the median of a ratio curve over observed wavelengths lo to hi."""
    mid = 0.5 * (EDGES[1:] + EDGES[:-1])
    return np.nanmedian(r[(mid > lo) & (mid < hi)])


def main():
    """Write the per-arm comparison, the step test and the figure."""
    t = np.load(OUT / "targets.npz")
    sp = np.load(OUT / "sparcl_spectra.npz", allow_pickle=True)
    rat = ratios(sp)
    rng = np.random.default_rng(SEED)
    groups = {g: [rat[int(x)] for x in t[g] if int(x) in rat] for g in t.files}
    lines = ["group  n_with_repeat / n  " + "  ".join(f"{a}-arm median [16,84]" for a in ARMS)
             + "  step(8300-8500 minus 8080-8280)"]  # fmt: skip
    stats = {}
    for g, rs in groups.items():
        if not rs:
            lines.append(f"{g}: no usable repeat")
            continue
        per = {a: np.array([band(r, *ARMS[a]) for r in rs]) for a in ARMS}
        per["step"] = np.array([band(r, *STEP[1]) - band(r, *STEP[0]) for r in rs])
        stats[g] = per
        cells = [f"{np.nanmedian(per[a]):.3f} [{np.nanpercentile(per[a], 16):.3f},"
                 f"{np.nanpercentile(per[a], 84):.3f}]" for a in [*ARMS, "step"]]  # fmt: skip
        lines.append(f"{g}  {len(rs)}/{t[g].size}  " + "  ".join(cells))
    lines += ["", "against control (groups with >= 3 galaxies): median difference, bootstrap sigma, z, "
              "Mann-Whitney p"]  # fmt: skip
    for g in ("f2675", "f2676", "f2663"):
        if g not in stats or len(groups[g]) < 3:
            continue
        for a in [*ARMS, "step"]:
            x, c = stats[g][a][np.isfinite(stats[g][a])], stats["control"][a]
            c = c[np.isfinite(c)]
            d = np.median(x) - np.median(c)
            boot = [np.median(rng.choice(x, x.size)) - np.median(rng.choice(c, c.size))
                    for _ in range(N_BOOT)]  # fmt: skip
            s = np.std(boot)
            p = mannwhitneyu(x, c).pvalue if x.size > 1 else np.nan
            lines.append(f"{g} {a}: {d:+.3f} +- {s:.3f} (z {d / s:+.1f}), p {p:.2g}, n {x.size}")
    fr = np.load(OUT / "fibres.npz")
    out_cont = dict(zip(fr["tid"].tolist(), fr["out_cont"].tolist(), strict=True))
    lines += ["", "per galaxy: z-arm ratio and step, with their percentile among the controls"]
    for g in ("f2675", "f2676", "f2663"):
        for x in t[g]:
            r = rat.get(int(x))
            if r is None:
                continue
            za, st = band(r, *ARMS["z"]), band(r, *STEP[1]) - band(r, *STEP[0])
            pz = (stats["control"]["z"] < za).mean() * 100
            ps = (stats["control"]["step"] < st).mean() * 100
            lines.append(f"{g} {int(x)} cont outlier {out_cont[int(x)]}: z-arm {za:.3f} ({pz:.0f}%), "
                         f"step {st:+.3f} ({ps:.0f}%)")  # fmt: skip
    text = "\n".join(lines)
    print(text)
    (OUT / "analysis.txt").write_text(text + "\n")

    use_apj_style()
    mid = 0.5 * (EDGES[1:] + EDGES[:-1])
    fig, ax = plt.subplots(figsize=(10, 4))
    c = np.array(groups["control"])
    ax.fill_between(mid, np.nanpercentile(c, 16, axis=0), np.nanpercentile(c, 84, axis=0),
                    color="0.85", label=f"control 16-84% ({len(c)})")  # fmt: skip
    ax.plot(mid, np.nanmedian(c, axis=0), color="0.4", lw=1, label="control median")
    for r in groups["f2675"]:
        ax.plot(mid, r, color="C3", lw=0.4, alpha=0.5)
    ax.plot(mid, np.nanmedian(np.array(groups["f2675"]), axis=0), color="C3", lw=1.5,
            label=f"fibre 2675 median ({len(groups['f2675'])})")  # fmt: skip
    ax.axhline(1, color="k", lw=0.5, ls=":")
    ax.set_xlabel(r"observed wavelength [\AA]")
    ax.set_ylabel("sv3/bright / repeat, normalised at 6000-7400")
    ax.legend(fontsize=8)
    fig.savefig(OUT / "ratio.png", dpi=120, bbox_inches="tight")


if __name__ == "__main__":
    main()
