"""Caveat checks of a continuum case study: colour, flow scores, seeing, SDSS spectra, petal colours.

QUESTION: for a continuum candidate (256 = 39633332836764152, 086 = 39627836721463943), is its colour
offset d_gr in every DESI spectrum of it (T1), is each spectrum a continuum outlier (T2), how did the
SV3 exposure's seeing compare (T3), does an SDSS spectrum agree (T4), and is the offset shared by the
other galaxies on its SV3 petal (T5)?
HYPOTHESIS: none registered.
INPUTS: FastSpecFit v4.0 SV3 bright METADATA and SPECPHOT; the SV3 DR1 coadd via load_spectrum;
results/2026-11-01_poco_repeats/<TID>/recoadd/resolution_matrix_rows_ivar.npz (SV3 recoadd);
main bright spectra in results/2026-11-01_repeats92/sparcl_spectra.npz; BASS (PHOTSYS N) or DECam
(PHOTSYS S) g and r of data/filters/speclite_v1.0.0; the checkpoints, flows and thresholds of
experiments/2026-11-20_bgs_rescore/rescore.py; results/2026-10-31_spectrum_qa_cont_outliers/
sv3_bright_exposures.csv; data/iron_tileqa; SDSS spectra within 3 arcsec via astroquery.
SEED: none.
COMMAND: ``uv run --no-sync python experiments/2026-11-25_case2_caveats/analysis.py --tid <TID>``.
RESULT: 2026-11-25, Legacy Surveys fluxes in the observed frame (vac_rows). 256: T1 synthetic d_gr
-0.365 (DR1, FastSpecFit -0.369) and -0.361 (recoadd); spectrum / FIBERFLUX 2.37 (g) and 1.69 (r), the
99.2th and 92.8th percentiles of 260,143 SV3 bright galaxies (median d_gr +0.012; <= -0.369 in 0.39%);
FIBERTOTFLUX = FIBERFLUX. T2: DR1 and recoadd are continuum outliers only (cont10 -23.59 and -23.58 vs
-15.72; cont15 -31.24 and -31.22 vs -25.24); the rebuilt DR1 input gives the saved log p. T3: one
exposure, 85636, seeing 1.29 arcsec (69th percentile of 288); petal 7 STARRMS 0.061, the highest on tile
314 with petal 1. T4: no SDSS spectrum within 3 arcsec. T5: petal 7 is not blue (median -0.018, 58
others; +0.004 elsewhere); 256 is the bluest of 59 on its petal. DR1 has no other spectrum of 256.
086: T1 d_gr -0.364 (SV3, FastSpecFit -0.367), -0.363 (recoadd) and -0.334 (main bright, an independent
exposure); spectrum / FIBERFLUX g 2.30 and 2.52, r 1.65 and 1.85. T2: SV3, recoadd and main are continuum
outliers only, matching repeats.txt (cont10 -22.63, -18.63; cont15 -39.06, -44.20). T3: SV3 seeing 0.93
arcsec (26th percentile). T4: no SDSS spectrum. T5: petal 8 of tile 282 is not blue (median +0.040, 200
others; +0.031 elsewhere); 086 is the bluest of 201.
Assumptions: the recoadd of a single exposure is not independent of DR1; synthetic photometry bridges
masked pixels linearly; Tractor gives one colour per source, so FIBERFLUX and FLUX colours agree by
construction; the LOWEFFTIME reading of bit 15 is from an earlier note, not checked here.
FIGURES: results/2026-11-25_case2_caveats/<TID>/ caveats.txt, spectra.png, sdss_spectra.npz.
"""

# %%
import argparse
import csv
import importlib.util
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import torch
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from scipy.signal import medfilt
from spender import load_model
from spender.data.desi import DESI

from hubersed.io.desi import load_spectrum
from hubersed.paths import PATHS
from hubersed.plotting.style import use_apj_style

HERE = Path(__file__).resolve().parent
OUT = PATHS["RESULTS"] / HERE.name
VAC = PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits"
EXPOSURES = PATHS["RESULTS"] / "2026-10-31_spectrum_qa_cont_outliers" / "sv3_bright_exposures.csv"
SPARCL = PATHS["RESULTS"] / "2026-11-01_repeats92" / "sparcl_spectra.npz"
REPEATS = PATHS["RESULTS"] / "2026-11-01_repeats92" / "repeats.txt"
FILTERS = PATHS["DATA"] / "filters" / "speclite_v1.0.0"
BANDS = {"N": ("BASS-g", "BASS-r"), "S": ("decam2014-g", "decam2014-r")}
NORM_WINDOW = (5300.0, 5850.0)  # rest A, spender's normalisation window
C_AA = 2.99792458e18  # speed of light in A/s
COLOURS = ("0.2", "#1b9e77", "#d95f02", "#7570b3", "#e7298a")


def gr(fg, fr):
    """Return g - r in mag from fluxes in any common unit."""
    return float(-2.5 * np.log10(fg / fr))


def band(name):
    """Return the wavelength (A) and response of a speclite filter, in the unit its file states."""
    t = Table.read(FILTERS / f"{name}.ecsv", format="ascii.ecsv")
    unit = t["wavelength"].unit or u.AA
    return (np.asarray(t["wavelength"], float) * unit).to_value(u.AA), np.asarray(
        t["response"], float
    )


def synth_nmgy(wave, flux, ivar, name):
    """Return the AB flux in nanomaggies of a 1e-17 cgs spectrum through filter ``name``.

    Pixels with ivar <= 0 are bridged by linear interpolation over the good pixels, and the
    filter's faint tails beyond the spectrum take its end values.
    """
    good = ivar > 0
    f = np.interp(wave, wave[good], flux[good]) * 1e-17
    bw, br = band(name)
    resp = np.interp(wave, bw, br, left=0.0, right=0.0)
    main_ = resp > 0.01 * resp.max()  # the curve's tails can run past the spectrum
    assert wave[main_].min() > wave[good].min() and wave[main_].max() < wave[good].max()
    fnu = np.trapezoid(f * resp * wave, wave) / np.trapezoid(resp * C_AA / wave, wave)
    return float(10 ** (-0.4 * (-2.5 * np.log10(fnu) - 48.6 - 22.5)))


def load(name, path):
    """Load the file at ``path`` as module ``name``."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def spender_input(d, z):
    """Return a spectrum normalised as spender's prepare_spectra does, for the encoders.

    Spender keeps the flux of masked and sky-line pixels and only zeroes their weight, and the
    encoders see every pixel, so the flux is left as it is here.
    """
    w = np.where(d["ivar"] > 0, d["ivar"], 0.0)
    w[np.asarray(DESI._skyline_mask)] = 0
    rest = d["wave"] / (1 + z)
    sel = (w > 0) & (rest > NORM_WINDOW[0]) & (rest < NORM_WINDOW[1])
    return (d["flux"] / np.median(d["flux"][sel])).astype(np.float32)


def vac_rows(cols_meta, cols_spec, rows=None):
    """Return the named METADATA and SPECPHOT columns of the SV3 bright VAC, all rows or ``rows``.

    v4.0 corrects FLUX, FIBERFLUX and FIBERTOTFLUX for Milky Way extinction (fastspecfit issue 237,
    PR 249) and not FLUX_SYNTH or the spectra, so those three come back multiplied by
    MW_TRANSMISSION, in the observed frame of the spectra.
    """
    with fits.open(VAC, memmap=True) as h:
        m, sp = h["METADATA"].data, h["SPECPHOT"].data
        sl = slice(None) if rows is None else rows
        out = {k: np.asarray(m[k][sl]) for k in cols_meta}
        for k in cols_meta:
            pre, _, b = k.rpartition("_")
            if pre in ("FLUX", "FIBERFLUX", "FIBERTOTFLUX") and b in ("G", "R", "Z"):
                out[k] = out[k].astype(float) * np.asarray(m[f"MW_TRANSMISSION_{b}"][sl], float)
        out |= {k: np.asarray(sp[k][sl]) for k in cols_spec}
    return out


def main(tid):
    """Run every check for ``tid`` and write caveats.txt and spectra.png."""
    out = OUT / str(tid)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    allt = vac_rows(["TARGETID"], [])["TARGETID"].astype(np.int64)
    i = int(np.flatnonzero(allt == tid)[0])
    v = vac_rows(["RA", "DEC", "PHOTSYS", "Z", "TILEID_LIST", "FIBERFLUX_G", "FIBERFLUX_R",
                  "FIBERTOTFLUX_G", "FIBERTOTFLUX_R", "FLUX_G", "FLUX_R"],
                 ["FLUX_SYNTH_G", "FLUX_SYNTH_R"], rows=[i])  # fmt: skip
    v = {k: x[0] for k, x in v.items()}
    z, photsys, tile = float(v["Z"]), str(v["PHOTSYS"]).strip(), str(v["TILEID_LIST"]).strip()
    assert tile.isdigit(), f"one SV3 tile expected, got {tile}"
    bg, br = BANDS[photsys]
    phot = {k: float(v[k]) for k in v if "FLUX" in k}

    # spectra, flux in 1e-17 erg/s/cm^2/A on the DESI grid
    s = load_spectrum(tid)
    spectra = {"SV3 DR1 coadd": dict(wave=np.asarray(s.spectral_axis.value, float),
                                     flux=np.asarray(s.flux.value, float),
                                     ivar=np.asarray(s.uncertainty.array, float))}  # fmt: skip
    rec = PATHS["RESULTS"] / "2026-11-01_poco_repeats" / str(tid) / "recoadd"
    if (rec / "resolution_matrix_rows_ivar.npz").exists():
        r = np.load(rec / "resolution_matrix_rows_ivar.npz")
        spectra["SV3 recoadd"] = dict(wave=np.asarray(r["wave"], float),
                                      flux=np.asarray(r["flux"], float),
                                      ivar=np.asarray(r["ivar"], float))  # fmt: skip
    sc = np.load(SPARCL)
    for j in np.flatnonzero((sc["targetid"] == tid) & (sc["survey"] == "main")):
        spectra[f"main {sc['program'][j]} (SPARCL)"] = dict(
            wave=np.asarray(sc["wavelength"], float), flux=np.asarray(sc["flux"][j], float),
            ivar=np.asarray(sc["ivar"][j], float) * (np.asarray(sc["mask"][j]) == 0),
        )  # fmt: skip
    for d in spectra.values():
        assert np.allclose(d["wave"], spectra["SV3 DR1 coadd"]["wave"]), "grids differ"

    # T1: synthetic g - r against the fibre photometry
    say(f"# {tid}, z = {z:.5f}, RA {v['RA']:.5f}, Dec {v['DEC']:.5f}, PHOTSYS {photsys}, "
        f"SV3 tile {tile}")  # fmt: skip
    say(f"## T1 synthetic g - r ({bg}, {br}) against the fibre photometry (Legacy Surveys)")
    fib = gr(phot["FIBERFLUX_G"], phot["FIBERFLUX_R"])
    say(
        f"FIBERFLUX g, r = {phot['FIBERFLUX_G']:.3f}, {phot['FIBERFLUX_R']:.3f} nmgy, g - r {fib:.3f}"
    )
    say(f"FIBERTOTFLUX g, r = {phot['FIBERTOTFLUX_G']:.3f}, {phot['FIBERTOTFLUX_R']:.3f} nmgy "
        "(all sources in the fibre)")  # fmt: skip
    say(f"total FLUX g, r = {phot['FLUX_G']:.3f}, {phot['FLUX_R']:.3f} nmgy")
    fs = gr(phot["FLUX_SYNTH_G"], phot["FLUX_SYNTH_R"])
    say(f"FastSpecFit FLUX_SYNTH (SV3) g, r = {phot['FLUX_SYNTH_G']:.3f}, "
        f"{phot['FLUX_SYNTH_R']:.3f}, d_gr {fs - fib:+.3f}")  # fmt: skip
    for name, d in spectra.items():
        g, rr = (synth_nmgy(d["wave"], d["flux"], d["ivar"], b) for b in (bg, br))
        say(f"{name}: synthetic g, r = {g:.3f}, {rr:.3f} nmgy (spectrum / FIBERFLUX: g "
            f"{g / phot['FIBERFLUX_G']:.2f}, r {rr / phot['FIBERFLUX_R']:.2f}), g - r "
            f"{gr(g, rr):.3f}, d_gr {gr(g, rr) - fib:+.3f}")  # fmt: skip
    say()

    # T2: flow scores, after checking the SV3 path against the stored spender input
    rs = load("rescore_1120", HERE.parent / "2026-11-20_bgs_rescore" / "rescore.py")
    stored = rs.normalized_spectra(np.array([tid]))[0]
    names = ["stored SV3 input"] + list(spectra)
    x = np.stack([stored] + [spender_input(d, z) for d in spectra.values()])
    say("## T2 flow scores (11-20 flows and thresholds; full: 6, 10, 15 latents; continuum: "
        "cont10, cont15)")  # fmt: skip
    t2 = {}
    for tag in rs.TAGS:
        model = load_model(str(PATHS["DATA"] / "checkpoints" / rs.CKPT[tag]), DESI(),
                           map_location="cpu", weights_only=False).float().eval()  # fmt: skip
        with torch.no_grad():
            lat = model.encode(torch.from_numpy(x)).numpy()
        lp, thr, saved = rs.flow_logp(tag, lat)
        t2[tag] = (lp, thr)
        cells = "; ".join(f"{n} {p:8.3f}" for n, p in zip(names, lp, strict=True))
        say(f"{tag:13s} threshold {thr:8.3f}; saved SV3 {saved.get(tid, np.nan):8.3f}; {cells}")
    for k, n in enumerate(names[1:], start=1):
        full = all(t2[t][0][k] <= t2[t][1] for t in ("6latent", "10latent", "15latent"))
        cont = all(t2[t][0][k] <= t2[t][1] for t in ("cont10latent", "cont15latent"))
        say(f"{n}: full-spectrum outlier {full}, continuum outlier {cont}")
    say("repeats.txt rows (2026-11-01_repeats92) for comparison:")
    for line in REPEATS.read_text().splitlines():
        if str(tid) in line:
            say(f"  {line.strip()}")
    say()

    # T3: seeing of the SV3 exposures of the tile
    say("## T3 seeing (GFA) of the SV3 exposures, against FIBERFLUX's 1 arcsec Gaussian seeing")
    with open(EXPOSURES) as f:
        ex = list(csv.DictReader(f))
    see = np.array([float(e["seeing_gfa"]) for e in ex if e["seeing_gfa"] not in ("", "nan")])
    for e in (e for e in ex if e["tileid"] == tile):
        s_ = float(e["seeing_gfa"])
        say(f"tile {tile} EXPID {e['expid']} night {e['night']}: seeing {s_:.2f} arcsec, "
            f"transparency {float(e['transparency_gfa']):.2f}, EFFTIME_SPEC "
            f"{float(e['efftime_spec']):.1f} s; {100 * np.mean(see < s_):.0f}th percentile of the "
            f"{see.size} SV3 bright exposures")  # fmt: skip
    say("main survey exposures: no local seeing table")
    say()

    # context: the SV3 bright population, and the tile QA
    say("## context: FastSpecFit FLUX_SYNTH against FIBERFLUX over the SV3 bright VAC")
    c = vac_rows(["FIBERFLUX_G", "FIBERFLUX_R"], ["FLUX_SYNTH_G", "FLUX_SYNTH_R"])
    c = {k: x.astype(float) for k, x in c.items()}
    ok = np.all([np.isfinite(x) & (x > 0) for x in c.values()], axis=0)
    dgr = (-2.5 * np.log10(c["FLUX_SYNTH_G"][ok] / c["FLUX_SYNTH_R"][ok])) - (
        -2.5 * np.log10(c["FIBERFLUX_G"][ok] / c["FIBERFLUX_R"][ok])
    )
    say(f"{ok.sum()} galaxies; d_gr median {np.median(dgr):+.3f}; fraction <= {fs - fib:+.3f}: "
        f"{np.mean(dgr <= fs - fib):.4f}")  # fmt: skip
    for b in ("G", "R"):
        rat = c[f"FLUX_SYNTH_{b}"][ok] / c[f"FIBERFLUX_{b}"][ok]
        val = phot[f"FLUX_SYNTH_{b}"] / phot[f"FIBERFLUX_{b}"]
        say(f"FLUX_SYNTH_{b} / FIBERFLUX_{b}: median {np.median(rat):.2f}; this target {val:.2f}, "
            f"{100 * np.mean(rat < val):.1f}th percentile")  # fmt: skip
    (qa,) = sorted((PATHS["DATA"] / "iron_tileqa" / tile).glob(f"tile-qa-{tile}-*.fits"))
    with fits.open(qa) as h:
        fq, pq_ = h["FIBERQA"].data, h["PETALQA"].data
    k = int(np.flatnonzero(fq["TARGETID"] == tid)[0])
    petal = int(fq["PETAL_LOC"][k])
    say(f"{qa.name} FIBERQA: petal {petal}, fibre {fq['FIBER'][k]}, QAFIBERSTATUS "
        f"{fq['QAFIBERSTATUS'][k]}, EFFTIME_SPEC {fq['EFFTIME_SPEC'][k]:.1f} s")  # fmt: skip
    for row in pq_:
        mark = " <- target" if row["PETAL_LOC"] == petal else ""
        say(f"petal {row['PETAL_LOC']}: NSTDSTAR {row['NSTDSTAR']}, STARRMS {row['STARRMS']:.3f}, "
            f"EFFTIME_SPEC {row['EFFTIME_SPEC']:.1f}{mark}")  # fmt: skip
    say()

    # T5: galaxies observed only on this tile, by petal
    say(f"## T5 galaxies observed only on tile {tile}: d_gr and FLUX_SYNTH / FIBERFLUX by petal")
    a = vac_rows(["TARGETID", "TILEID_LIST", "FIBERFLUX_G", "FIBERFLUX_R"],
                 ["FLUX_SYNTH_G", "FLUX_SYNTH_R"])  # fmt: skip
    on = np.char.strip(a["TILEID_LIST"].astype(str)) == tile
    t5 = a["TARGETID"][on].astype(np.int64)
    fg, fr, sg, sr = (a[k][on].astype(float) for k in ("FIBERFLUX_G", "FIBERFLUX_R",
                                                         "FLUX_SYNTH_G", "FLUX_SYNTH_R"))  # fmt: skip
    petal_of = dict(zip(fq["TARGETID"].astype(np.int64).tolist(), fq["PETAL_LOC"].tolist(),
                        strict=True))  # fmt: skip
    pet = np.array([petal_of.get(t, -1) for t in t5.tolist()])
    ok = np.all([np.isfinite(x) & (x > 0) for x in (fg, fr, sg, sr)], axis=0) & (pet >= 0)
    d5 = (-2.5 * np.log10(sg / sr)) - (-2.5 * np.log10(fg / fr))
    say(
        f"{ok.sum()} galaxies with finite positive fluxes on a petal ({on.sum()} on tile {tile} only)"
    )
    for p in np.unique(pet[ok]):
        sel = ok & (pet == p)
        q = np.percentile(d5[sel], [25, 50, 75])
        mark = " <- target" if p == petal else ""
        say(f"petal {p}: n {sel.sum():3d}, d_gr median {q[1]:+.3f} (IQR {q[0]:+.3f} to {q[2]:+.3f}), "
            f"g ratio median {np.median((sg / fg)[sel]):.2f}{mark}")  # fmt: skip
    same = ok & (pet == petal)
    me = d5[t5 == tid][0]
    say(f"petal {petal} without the target: d_gr median {np.median(d5[same & (t5 != tid)]):+.3f}; "
        f"other petals {np.median(d5[ok & (pet != petal)]):+.3f}; target {me:+.3f}, rank "
        f"{np.sum(d5[same] < me) + 1} of {same.sum()} on its petal")  # fmt: skip
    say()

    # T4: independent SDSS spectra within 3 arcsec
    say("## T4 SDSS spectra within 3 arcsec")
    path = out / "sdss_spectra.npz"
    if not path.exists():
        from astroquery.sdss import SDSS

        pos = SkyCoord(float(v["RA"]), float(v["DEC"]), unit="deg")
        mt = SDSS.query_region(pos, radius=3 * u.arcsec, spectro=True, data_release=17,
                               specobj_fields=["plate", "mjd", "fiberID", "z", "instrument"])  # fmt: skip
        keep = {}
        if mt is not None:
            for j, sp_ in enumerate(SDSS.get_spectra(matches=mt, data_release=17)):
                d = sp_[1].data
                tag = f"{mt['instrument'][j]}_{mt['plate'][j]}_{mt['mjd'][j]}_{mt['fiberID'][j]}"
                keep[f"{tag}_wave"] = 10 ** np.asarray(d["loglam"], float)
                keep[f"{tag}_flux"] = np.asarray(d["flux"], float)
                keep[f"{tag}_ivar"] = np.asarray(d["ivar"], float) * (
                    np.asarray(d["and_mask"]) == 0
                )
                keep[f"{tag}_z"] = float(mt["z"][j])
        np.savez(path, **keep)
    sd = dict(np.load(path))
    tags = sorted({key.rsplit("_", 1)[0] for key in sd})
    if not tags:
        say("no SDSS spectrum within 3 arcsec")
    sdss = {}
    for tag in tags:
        w_, f_, iv = sd[f"{tag}_wave"], sd[f"{tag}_flux"], sd[f"{tag}_ivar"]
        g, rr = (synth_nmgy(w_, f_, iv, b) for b in (bg, br))
        sdss[f"SDSS {tag}"] = dict(wave=w_, flux=f_, ivar=iv)
        say(f"{tag}: z {sd[f'{tag}_z']:.5f}, synthetic g - r {gr(g, rr):.3f}, d_gr against "
            f"FIBERFLUX {gr(g, rr) - fib:+.3f} (SDSS/BOSS fibres are 3 or 2 arcsec)")  # fmt: skip
    (out / "caveats.txt").write_text("\n".join(lines) + "\n")

    # figure: every spectrum normalised over rest 5300-5850 A, median filtered (51 pixels)
    use_apj_style()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for (label, d), colour in zip((spectra | sdss).items(), COLOURS, strict=False):
        rest = d["wave"] / (1 + z)
        good = d["ivar"] > 0
        sel = good & (rest > NORM_WINDOW[0]) & (rest < NORM_WINDOW[1])
        y = d["flux"][good] / np.median(d["flux"][sel])
        ax.plot(rest[good], medfilt(y, 51), color=colour, lw=1.0, label=label)
    ax.set_xlabel(r"rest wavelength [$\AA$]", fontsize=14)
    ax.set_ylabel(r"$f_\lambda$ / median over 5300-5850 $\AA$", fontsize=14)
    ax.legend(frameon=False, fontsize=12)
    fig.savefig(out / "spectra.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / 'caveats.txt'} and spectra.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tid", type=int, required=True)
    main(ap.parse_args().tid)
