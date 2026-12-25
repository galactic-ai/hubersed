"""Pages of the 84 baseline outliers whose tag the blind plan questions, to judge by eye.

QUESTION: is the tag wrong because of a broad line, a star next to the galaxy or a bad blue end?
INPUTS: baseline_tags.tsv, broad_fit.fits, gaia_xmatch.fits and spec_features.fits of the blind plan,
    FastSpecFit v4.0, cutouts, DESI DR1 spectra from SPARCL.
COMMAND: ``uv run --with sparclclient python experiments/2026-12-23_outlier_analysis/check_84.py``.
RESULT: 33 with a possible broad Halpha, 44 with a moving Gaia star within 3 arcsec, 7 with a blue end
    3 sigma below zero.
Assumptions: the limits are those of the blind plan. Its broad-line fit is a first try.
FIGURES: check_84.pdf. Table check_84.tsv, row n is page n.
"""

import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.io import fits
from astropy.table import Table, join
from matplotlib.backends.backend_pdf import PdfPages
from scipy.signal import medfilt
from sparcl.client import SparclClient

from hubersed.io.desi import deredden, desi_spectrum
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

OUT = PATHS["RESULTS"] / "2026-12-23_outlier_analysis"
CACHE = PATHS["RESULTS"] / "2026-12-23_blind_classification" / "cache"
LINES = [3727.1, 3729.9, 3934.8, 3969.6, 4862.7, 4960.3, 5008.2, 5176.0, 5895.0, 6302.0, 6549.9, 6564.6, 6585.3, 6718.3, 6732.7]  # fmt: skip
STAR = [8500.4, 8544.4, 8664.5]
BANDS = {"G": 4770, "R": 6430, "Z": 9170}

# %% The three groups, with the limits of the blind plan
tags = Table.read(OUT / "baseline_tags.tsv", format="ascii.tab")[
    "target_id", "class", "page", "kind"
]
why = {}
b = Table.read(CACHE / "broad_fit.fits")
flag = np.char.strip(np.array(b["set"]).astype(str)) == "flag"
gain = np.where((b["sig_broad"] > 600) & (b["sig_broad"] < 5900), b["dchi2"], 0)
for i in np.flatnonzero(flag & (gain > np.percentile(gain[~flag], 99.5))):
    text = f"chi2 gain {gain[i]:.0f}, sigma {b['sig_broad'][i]:.0f} km/s"
    why[int(b["target_id"][i])] = ("1 possible broad Halpha", text, np.nan)
x = Table.read(CACHE / "gaia_xmatch.fits")
for c in ("pmra", "pmra_error", "pmdec", "pmdec_error", "parallax", "parallax_error"):
    x[c] = np.ma.filled(x[c].astype(float), np.nan)
moving = np.hypot(x["pmra"] / x["pmra_error"], x["pmdec"] / x["pmdec_error"]) > 5
moving |= x["parallax"] / x["parallax_error"] > 5
for r in x[(x["sep"] < 3) & moving & x["flag"]]:
    text = f"star G = {r['phot_g_mean_mag']:.1f} at {r['sep']:.1f} arcsec"
    why.setdefault(int(r["target_id"]), ("2 Gaia star within 3 arcsec", text, r["sep"]))
f = Table.read(CACHE / "spec_features.fits")
f = f[
    (np.char.strip(np.array(f["set"]).astype(str)) == "flag")
    & (f["blue_mean"] < -3 * f["blue_err"])
]
for r in f:
    text = f"mean blue flux {r['blue_mean']:.2f} +- {r['blue_err']:.2f}"
    why.setdefault(int(r["target_id"]), ("3 blue end below zero", text, np.nan))
right = {"1": "agn", "2": "blend", "3": "data"}
keep = [i for i, k in tags["target_id", "kind"].iterrows() if i in why and right[why[i][0][0]] != k]
t = tags[np.isin(tags["target_id"], keep)]
for k, name in enumerate(("reason", "detail", "separation")):
    t[name] = [why[i][k] for i in t["target_id"].tolist()]
assert len(t) == 84
with fits.open(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits") as h:
    m = h["METADATA"].data[np.isin(h["METADATA"].data["TARGETID"], keep)]
columns = {
    "target_id": "TARGETID",
    "z": "Z",
    "ebv": "EBV",
    **{c: f"FIBERTOTFLUX_{c}" for c in BANDS},
}
t = join(t, Table({n: m[c] for n, c in columns.items()}), "target_id")
t.sort(["reason", "class", "page"])
t["target_id", "reason", "detail", "class", "page", "kind"].write(
    OUT / "check_84.tsv", format="ascii.tab", overwrite=True
)

# %% Full spectra of SV3 bright
client = SparclClient()
want = {"targetid": t["target_id"].tolist(), "data_release": ["DESI-DR1"]}
found = client.find(outfields=["sparcl_id"], constraints=want, limit=1000).ids
fields = ["targetid", "survey", "program", "flux", "ivar"]
got = client.retrieve(uuid_list=found, include=fields, dataset_list=["DESI-DR1"], limit=500).records
spectra = {r.targetid: r for r in got if (r.survey, r.program) == ("sv3", "bright")}
assert len(spectra) == 84


# %% One page per galaxy
def window(ax, x, y, lo, hi, title, lines=()):
    """Draw the spectrum between lo and hi with its lines marked."""
    q = (x > lo) & (x < hi) & np.isfinite(y)
    ax.set(xlim=(lo, hi))
    ax.set_title(title, fontsize=8)
    for line in lines:
        if lo < line < hi:
            ax.axvline(line, color="C3", lw=0.5, ls=":", zorder=0)
    if q.sum() > 10:
        ax.plot(x[q], y[q], "k", lw=0.6)
        a, b = np.percentile(y[q], (0.5, 99.9))
        ax.set_ylim(a - 0.1 * (b - a), b + 0.15 * (b - a))


use_apj_style()
plt.rcParams.update({"font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
with PdfPages(OUT / "check_84.pdf") as pdf:
    for n, r in enumerate(t, 1):
        s = spectra[int(r["target_id"])]
        s = deredden(
            desi_spectrum(np.array(s.flux), np.array(s.ivar), r["z"], r["target_id"]), r["ebv"]
        )
        wave, flux = s.spectral_axis.value, np.where(s.mask, np.nan, s.flux.value)
        rest, smooth = wave / (1 + r["z"]), medfilt(np.nan_to_num(flux), 9)
        fig = plt.figure(figsize=(11, 5.8), layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.97))
        grid = fig.add_gridspec(2, 10, height_ratios=(1.15, 1))
        top, image = fig.add_subplot(grid[0, :8]), fig.add_subplot(grid[0, 8:])
        image.imshow(plt.imread(OUT / "cutouts" / f"{r['target_id']}.jpg"))
        image.add_patch(plt.Circle((47.5, 47.5), 0.75 / 0.262, fill=False, ec="lime"))
        if np.isfinite(r["separation"]):
            image.add_patch(
                plt.Circle((47.5, 47.5), r["separation"] / 0.262, fill=False, ec="w", ls=":")
            )
        image.axis("off")
        top.plot(wave, flux, color="0.7", lw=0.4)
        top.plot(wave, smooth, "k", lw=0.6)
        photo = [(r[c] * 3.631 * u.uJy).to_value(1e-17 * u.erg / u.s / u.cm**2 / u.AA, u.spectral_density(w * u.AA)) for c, w in BANDS.items()]  # fmt: skip
        photo = np.array(photo) / photo[1] * np.median(smooth[abs(wave - BANDS["R"]) < 400])
        top.plot(list(BANDS.values()), photo, "o", mfc="none", mec="C3", ms=7)
        top.axhline(0, color="C0", lw=0.6)
        a, b = min(0, np.percentile(smooth, 0.3)), max(np.percentile(smooth, 99), photo.max())
        top.set(xlim=wave[[0, -1]], ylim=(a - 0.08 * (b - a), b + 0.2 * (b - a)))
        for line in LINES:
            top.axvline(line * (1 + r["z"]), color="C3", lw=0.4, ls=":", zorder=0)
        low = [fig.add_subplot(grid[1, 2 * k : 2 * k + 2]) for k in range(5)]
        window(low[0], rest, flux, 4820, 5040, r"rest, H$\beta$, [O\,III]", LINES)
        window(low[1], rest, flux, 6480, 6760, r"rest, H$\alpha$, [N\,II], [S\,II]", LINES)
        for line, color, name in ((6564.61, "k", r"H$\alpha$"), (5008.24, "C0", r"[O\,III]")):
            v = (rest / line - 1) * 299792.458
            near, side = abs(v) < 6000, (abs(v) > 4500) & (abs(v) < 8000)
            if np.isfinite(flux[near]).sum() > 50:
                level = np.nanmedian(flux[side])
                peak = np.nanmax((flux - level)[abs(v) < 300], initial=0)
                if peak > 10 * np.nanstd(flux[side]):
                    y = (flux[near] - level) / peak
                    low[2].plot(v[near] / 1000, y, color=color, lw=0.6, label=name)
        low[2].set(xlim=(-6, 6), ylim=(-0.08, 0.3))
        low[2].set_title(r"velocity [1000 km/s], peak = 1", fontsize=8)
        if low[2].lines:
            low[2].legend(fontsize=6, loc="upper left")
        window(low[3], wave, medfilt(np.nan_to_num(flux), 15), 3600, 4600, "observed, blue end")
        low[3].axhline(0, color="C0", lw=0.8)
        window(low[4], wave, flux, 8460, 8700, r"observed, Ca\,II at $z = 0$", STAR)
        title = f"{n}. {r['reason'][2:]}: {r['detail']}. {r['class']} page {r['page']}, tag {r['kind']}, {r['target_id']}, z = {r['z']:.4f}"
        fig.suptitle(
            title.replace("_", " ")
            .replace("Halpha", r"H$\alpha$")
            .replace("chi2", r"$\chi^2$")
            .replace("+-", r"$\pm$"),
            fontsize=9,
            y=0.985,
        )
        pdf.savefig(fig)
        plt.close(fig)
print(len(t), "pages", {k: int((t["reason"] == k).sum()) for k in np.unique(t["reason"])})
