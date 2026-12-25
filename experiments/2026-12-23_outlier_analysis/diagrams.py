"""Check the tags of the baseline outliers with five standard diagrams.

QUESTION: which tags of baseline_tags.tsv disagree with where the galaxy sits?
METHOD: BPT, WHAN, ageing diagram, Dn4000-HdeltaA and UVJ. A galaxy is listed when at least 95% of
    1,000 draws within its errors fall in regions that its tag does not allow.
INPUTS: baseline_tags.tsv, diagram_indices.ecsv (diagram_indices.py), FastSpecFit v4.0.
SEED: 0, for the draws.
COMMAND: ``uv run python experiments/2026-12-23_outlier_analysis/diagrams.py``.
RESULT: 225 galaxies listed, but unflagged galaxies fail about as often, 13% against 16% of the early
    types in the ageing diagram and 4% against 5% in UVJ. No tag fails BPT.
Assumptions: Gaussian errors, none for the redshift, the calibration or the K-correction to J.
FIGURES: diagrams.pdf. Tables diagram_candidates.tsv (the list) and diagram_counts.ecsv.
"""

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table, join
from matplotlib.backends.backend_pdf import PdfPages

from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

OUT = PATHS["RESULTS"] / "2026-12-23_outlier_analysis"
LINES = ("HBETA", "OIII_5007", "HALPHA", "NII_6584")
OLD, SF, COMP = "early_type", "emission_line", "composite"
COLORS = {OLD: "C3", SF: "C0", COMP: "C1"}


def bpt(x, x0, b):
    """Curve 0.61 / (x - x0) + b, minus infinity to the right of x0."""
    return np.where(x < x0, 0.61 / np.minimum(x - x0, -1e-9) + b, -np.inf)


def ageing(d, k, a, c):
    """Line of the ageing diagram, EW = k 10^(-a D4000) + c."""
    return k * 10 ** (-a * d) + c


# %% Tags, indices from the spectra and FastSpecFit values
tags = Table.read(OUT / "baseline_tags.tsv", format="ascii.tab")["target_id", "kind"]
t = Table.read(OUT / "diagram_indices.ecsv")
now = dict(tags.iterrows())
t["kind"] = [now.get(i, "unflagged") for i in t["target_id"]]
fluxes = [f"{n}_FLUX" for n in LINES]
columns = {
    "SPECPHOT": [f"ABSMAG00_{x}{m}" for m in ("U", "V", "TWOMASS_J") for x in ("", "IVAR_")],
    "FASTSPEC": ["HDELTA_EW", *(f"{q}{x}" for q in ("HALPHA_EW", *fluxes) for x in ("", "_IVAR"))],
}
with fits.open(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits") as h:
    keep = np.isin(h["METADATA"].data["TARGETID"], t["target_id"])
    cat = {c: h[hdu].data[c][keep].astype(float) for hdu, names in columns.items() for c in names}
    t = join(t, Table({"target_id": h["METADATA"].data["TARGETID"][keep], **cat}), "target_id")
t["hda"] += np.maximum(t["HDELTA_EW"], 0)  # take out the filling by the emission line

# %% Place in each diagram, first the measured value and then 1,000 draws within the errors
rng = np.random.default_rng(0)


def draw(name, ivar=None):
    """Measured values in row 0, draws below. Without an error there is no value."""
    with np.errstate(divide="ignore"):
        sigma = 1 / np.sqrt(np.array(t[ivar])) if ivar else np.array(t[f"e_{name}"])
    noise = rng.standard_normal((1001, len(t)))
    noise[0] = 0
    return np.array(t[name]) + np.where(np.isfinite(sigma), sigma, np.nan) * noise


with np.errstate(all="ignore"):
    hb, o3, ha, n2 = (draw(f, f"{f}_IVAR") for f in fluxes)
    x, y, ew = np.log10(n2 / ha), np.log10(o3 / hb), draw("HALPHA_EW", "HALPHA_EW_IVAR")
    snr = np.array([t[f] * np.sqrt(t[f"{f}_IVAR"]) for f in fluxes])
raw, hda, d4, dn = (draw(n) for n in ("ew_raw", "hda", "d4000", "dn4000"))
u, v, j = (draw(f"ABSMAG00_{m}", f"ABSMAG00_IVAR_{m}") for m in ("U", "V", "TWOMASS_J"))
uv, vj = u - v, v - j
top, low = ageing(d4, 250, 1.2, -4.3), ageing(d4, -12, 0.5, 1.8)
box = (uv > 1.3) & (vj < 1.5) & (uv > 0.88 * vj + 0.69)
four, n2ha = (snr >= 3).all(0), (snr[2:] >= 3).all(0)

# %% Where each diagram can be used, and the regions that a tag does not allow
quiet = {"undetermined": (raw < top) & (raw > low), "quenched": (raw < top) & (raw < low)}
retired, active = {"retired": (raw > top) & (raw < low)}, {"ageing": (raw > top) & (raw > low)}
agn = {"weak AGN": (x > -0.4) & (ew > 3) & (ew < 6), "strong AGN": (x > -0.4) & (ew > 6)}
diagrams = {
    "BPT": (four, {SF: {"above Kauffmann+03": y > bpt(x, 0.05, 1.3)},
                   COMP: {"above Kewley+01": y > bpt(x, 0.47, 1.19), "below Kauffmann+03": y < bpt(x, 0.05, 1.3)}}),
    "WHAN": (n2ha, {SF: {"retired": ew < 3, **agn}, COMP: {"retired": ew < 3}}),
    "ageing": (np.isfinite(raw[0] + d4[0]), {OLD: active | quiet, SF: retired | quiet, COMP: retired | quiet}),
    "Dn4000-HdA": (np.isfinite(hda[0] + dn[0]), {OLD: {"post-starburst": (hda > 4) & (ew < 3)}}),
    "UVJ": (np.isfinite(uv[0] + vj[0]), {OLD: {"not quiescent": ~box}, SF: {"quiescent": box}, COMP: {"quiescent": box}}),
}  # fmt: skip
# %% Unflagged galaxies get the tag that the class rules would give, as a control
kind, strong = np.array(t["kind"]), (t["HALPHA_EW"] >= 3) & (snr[2] >= 3)
unflagged = kind == "unflagged"
above = [four & (y[0] > bpt(x[0], *c)) for c in ((0.47, 1.19), (0.05, 1.3))]
kind[unflagged] = np.select([*above, strong], ["liner", COMP, SF], OLD)[unflagged]
zbin = np.digitize(t["z"], [0.03, 0.06, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4])


def control(hit, mine):
    """Percent of unflagged galaxies that are hit, at the redshifts of the outliers ``mine``."""
    share = [hit[unflagged & (kind == kind[mine][0]) & (zbin == b)] for b in zbin[mine]]
    return 100 * np.mean([s.mean() for s in share if len(s) >= 5])


rows, counts, listed = [], [], {}
for name, (usable, kinds) in diagrams.items():
    listed[name] = np.zeros(len(t), bool)
    for tag, regions in kinds.items():
        each = np.array([region[1:].mean(0) for region in regions.values()])
        p, here = each.sum(0), usable & (kind == tag)
        hit, mine = here & (p >= 0.95), (kind == tag) & ~unflagged
        listed[name] |= hit
        n, agrees = (hit & mine).sum(), (here & mine & (p <= 0.05)).sum()
        rest = (here & mine).sum() - n - agrees
        counts.append(
            (
                name,
                tag,
                n,
                agrees,
                rest,
                (mine & ~usable).sum(),
                100 * n / mine.sum(),
                control(hit, mine),
            )
        )
        where = np.array(list(regions))[each.argmax(0)]
        rows += [
            (*t["class", "page", "target_id"][i], tag, name, where[i], p[i])
            for i in np.flatnonzero(hit & mine)
        ]
times = np.sum(list(listed.values()), 0)
for tag in COLORS:
    mine = (kind == tag) & ~unflagged
    n = (times[mine] >= 2).sum()
    counts.append(("two or more", tag, n, 0, 0, 0, 100 * n / mine.sum(), control(times >= 2, mine)))
names = [
    "diagram",
    "tag",
    "disagrees",
    "agrees",
    "unclear",
    "not usable",
    "percent",
    "percent unflagged",
]
counts = Table(rows=counts, names=names)
counts["percent"].format = counts["percent unflagged"].format = "%.1f"
counts.write(OUT / "diagram_counts.ecsv", overwrite=True)
found = Table(rows=rows, names=["class", "page", "target_id", "kind", "diagram", "region", "share"])
found["diagrams"] = [times[t["target_id"] == i][0] for i in found["target_id"]]
found.sort(["class", "page"])
found.write(
    OUT / "diagram_candidates.tsv", format="ascii.tab", overwrite=True, formats={"share": "%.3f"}
)
counts.pprint(max_lines=-1, max_width=-1)
print(len(set(found["target_id"])), "galaxies listed")

# %% One page per tag. Grey is unflagged, a ring is a listed galaxy, with its page if two diagrams list it
use_apj_style()
g, d = np.linspace(-1.5, 0.46, 500), np.linspace(0.8, 2.6, 300)
panels = {
    "BPT": (x[0], y[0], (-1.5, 0.7), (-1.3, 1.3), r"log [N\,II] / H$\alpha$", r"log [O\,III] / H$\beta$"),
    "WHAN": (x[0], ew[0], (-1.5, 0.7), (0.3, 500), r"log [N\,II] / H$\alpha$", r"EW(H$\alpha$) [\AA]"),
    "ageing": (d4[0], raw[0], (0.8, 2.6), (-8, 500), r"D4000 (4150 / 3900 \AA)", r"raw EW(H$\alpha$) [\AA]"),
    "Dn4000-HdA": (dn[0], hda[0], (0.8, 2.6), (-8, 13), r"D$_n$(4000)", r"H$\delta_A$ [\AA]"),
    "UVJ": (vj[0], uv[0], (-0.3, 2.1), (0, 2.7), "$V-J$", "$U-V$"),
}  # fmt: skip
with PdfPages(OUT / "diagrams.pdf") as pdf:
    for tag, color in COLORS.items():
        fig, axes = plt.subplots(2, 3, figsize=(7.1, 5), layout="constrained")
        for ax, (name, (px, py, xlim, ylim, xlabel, ylabel)) in zip(
            axes.flat, panels.items(), strict=False
        ):
            ok, mine = diagrams[name][0], (kind == tag) & ~unflagged
            grey, ring = ok & unflagged, listed[name] & mine
            ax.plot(
                px[grey],
                py[grey],
                ".",
                ms=1.5,
                color="0.7",
                mew=0,
                rasterized=True,
                label="unflagged",
            )
            ax.plot(
                px[ok & mine],
                py[ok & mine],
                ".",
                ms=3,
                color=color,
                mew=0,
                alpha=0.6,
                label=f"tagged {tag.replace('_', ' ')}",
            )
            ax.plot(
                px[ring], py[ring], "o", ms=4, mfc="none", mec="k", mew=0.5, label="tag disagrees"
            )
            for i in np.flatnonzero(ring & (times >= 2)):
                ax.annotate(
                    str(t["page"][i]),
                    (px[i], py[i]),
                    (2, 2),
                    textcoords="offset points",
                    fontsize=4,
                    clip_on=True,
                )
            ax.set(xlim=xlim, ylim=ylim, xlabel=xlabel, ylabel=ylabel)
        a = axes.flat
        a[0].plot(g[g < 0.05], bpt(g[g < 0.05], 0.05, 1.3), "k--", lw=0.8)
        a[0].plot(g, bpt(g, 0.47, 1.19), "k-", lw=0.8)
        a[1].set_yscale("log")
        a[1].plot(
            [-0.4, -0.4],
            [3, 500],
            "k-",
            [-1.5, 0.7],
            [3, 3],
            "k-",
            [-0.4, 0.7],
            [6, 6],
            "k-",
            lw=0.8,
        )
        a[2].set_yscale("symlog", linthresh=10)
        for lines, style in (
            (((250, 1.2, -4.3), (-12, 0.5, 1.8)), "-"),
            (((3915, 2.3, -2.0), (-5.9, 0.5, 0.05)), "--"),
        ):
            for p in lines:
                a[2].plot(d, ageing(d, *p), f"k{style}", lw=0.8)
        a[3].axhline(4, color="k", lw=0.8)
        a[4].plot([-0.3, 0.693, 1.5, 1.5], [1.3, 1.3, 2.01, 2.7], "k-", lw=0.8)
        a[5].axis("off")
        a[5].legend(*a[4].get_legend_handles_labels(), loc="center", markerscale=2)
        pdf.savefig(fig)
        fig.savefig(OUT / f"diagrams_{tag}.png", dpi=200)
        plt.close(fig)
