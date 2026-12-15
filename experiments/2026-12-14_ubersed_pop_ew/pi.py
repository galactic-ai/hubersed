"""Share of DESI galaxies with a broad Balmer or a forbidden outflow component, for a mock EW prior.

QUESTION: what fraction pi of the 111,406 has a detected broad Balmer component (FastSpecFit v4.0) or
an [OIII] or [NII] outflow component (EmFit), and what EWs do the detected ones have?
HYPOTHESIS: pi is a few percent at most, far below the share of mocks with a strong broad column.
INPUTS: FastSpecFit v4.0 SV3 bright; emfit_sv3_bright.fits of 2026-11-06_line_ew_prior; sample.npz
of 2026-12-12_factorized_outlier_flows.
SEED: none.
COMMAND: ``uv run python experiments/2026-12-14_ubersed_pop_ew/pi.py``.
RESULT: 2026-12-14, pi broad H 0.0010 (116 of 111,406); forbidden outflow 0.0179 (1,659 of 92,660 at
z <= 0.45; [OIII] only 0.0052, [NII] only 0.0101, both 0.0026). Detected rest EW, 1st percentile and
median: H 3.25 and 16.9 A, [OIII] 1.49 and 11.6, [NII] 1.95 and 9.7.
FIGURES: none.
Assumptions: detection is each catalogue's own test; EmFit covers z <= 0.45 only; outflow EW is the
EmFit flux over the FastSpecFit continuum.
"""

import numpy as np
from astropy.io import fits
from astropy.table import Table, join

from hubersed.paths import PATHS

R = PATHS["RESULTS"]
tid = np.load(R / "2026-12-12_factorized_outlier_flows" / "sample.npz")["target_id"]
with fits.open(PATHS["DATA"] / "fastspecfit_v4.0" / "fastspec-iron-sv3-bright.fits") as h:
    meta, fs = Table(h["METADATA"].data), Table(h["FASTSPEC"].data)
cols = [
    f"{a}_{b}"
    for a in ("HALPHA_BROAD", "HBETA_BROAD", "OIII_5007", "NII_6584")
    for b in ("EW", "EW_IVAR", "FLUX", "CONT")
]
fsf = Table([meta["TARGETID"], meta["Z"], *[fs[c] for c in cols]])
fsf = fsf[(meta["SPECTYPE"] == "GALAXY") & np.isin(meta["TARGETID"], tid)]
assert len(np.unique(fsf["TARGETID"])) == len(fsf)
pct = [1, 5, 50, 95, 99]


# %% Broad Balmer: FastSpecFit keeps a broad component only past its own test; EW > 0 with IVAR > 0.
det = [(fsf[f"{b}_EW"] > 0) & (fsf[f"{b}_EW_IVAR"] > 0) for b in ("HALPHA_BROAD", "HBETA_BROAD")]
on = det[0] | det[1]
ew = (np.where(det[0], fsf["HALPHA_BROAD_EW"], 0) + np.where(det[1], fsf["HBETA_BROAD_EW"], 0))[on]
print(f"FastSpecFit galaxies in the sample {len(fsf)} of {len(tid)}")
print(
    f"broad H: pi {on.mean():.4f} ({on.sum()}); EW percentiles {pct}: {np.round(np.percentile(ew, pct), 2)}"
)


# %% Forbidden outflows: EmFit sets an undetected component to zero. EW = flux / continuum, checked
# on FastSpecFit's own narrow lines first.
for line in ("OIII_5007", "NII_6584"):
    ok = (fsf[f"{line}_EW"] > 0) & (fsf[f"{line}_CONT"] > 0)
    r = fsf[f"{line}_EW"][ok] / (fsf[f"{line}_FLUX"][ok] / fsf[f"{line}_CONT"][ok])
    print(
        f"{line}: FastSpecFit EW / (flux / cont) median {np.median(r):.4f}, vs 1 / (1+z) {np.median(1 / (1 + fsf['Z'][ok])):.4f}"
    )
em = Table.read(R / "2026-11-06_line_ew_prior" / "emfit_sv3_bright.fits")
em = join(em, fsf, keys_left="targetid", keys_right="TARGETID")
assert len(np.unique(em["targetid"])) == len(em)
em = em[em["z"] <= 0.45]
out = {"OIII_5007": em["oiii5007_out_flux"] > 0, "NII_6584": em["nii6583_out_flux"] > 0}
anyout = out["OIII_5007"] | out["NII_6584"]
print(f"EmFit rows in the sample at z <= 0.45: {len(em)}")
print(f"forbidden outflow ([OIII] or [NII]): pi {anyout.mean():.4f} ({anyout.sum()})")
o, n = out["OIII_5007"], out["NII_6584"]
print(
    f"  [OIII] only {(o & ~n).mean():.4f}, [NII] only {(n & ~o).mean():.4f}, both {(o & n).mean():.4f}"
)
for line, flux in (("OIII_5007", "oiii5007_out_flux"), ("NII_6584", "nii6583_out_flux")):
    d = out[line] & (em[f"{line}_CONT"] > 0)
    e = em[flux][d] / em[f"{line}_CONT"][d] / (1 + em["Z"][d])
    print(
        f"  {line} outflow: pi {out[line].mean():.4f}; rest EW percentiles {pct}: {np.round(np.percentile(e, pct), 2)}"
    )
