"""Predict the pocoMC max-likelihood point of one target with the median DESI LSF, ladder step 4.

The point is ``best`` of <TARGETID>_poco_maxl.npz (predict.py).
COMMAND: through predict_lsf.slurm, with the C3K_ER AFE_FLAG build.
OUTPUT: results/2026-11-01_poco_repeats/<TARGETID>/median_lsf/<TARGETID>_median_lsf_pred.npz.
"""

import argparse
import warnings

import fit
import numpy as np

from hubersed.sps import rebin
from hubersed.sps.lsf import desi_resolution
from hubersed.sps.parameter_file import WAVE_OBS, build_obs

LSF = rebin.C_KMS / (2.355 * desi_resolution(WAVE_OBS.astype(np.float64)))


def make_obs(z, flux, unc, good, sps):
    """Return the observation with the median DESI LSF as its resolution in km/s."""
    lib = np.interp(WAVE_OBS, sps.wavelengths * (1 + z), sps.spectral_resolution)
    assert np.all(LSF[good] > lib[good]), "library coarser than the LSF on fitted pixels"
    res = np.where(good, LSF, np.maximum(LSF, np.hypot(lib, 10.0)))
    obs = build_obs(spec=flux, unc=unc, mask=good, resolution=res, wavelength=WAVE_OBS)
    for spec in obs:
        wave = spec.padded_wavelength
        lib_pad = np.interp(wave, sps.wavelengths * (1 + z), sps.spectral_resolution)
        pad = (wave < WAVE_OBS[0]) | (wave > WAVE_OBS[-1])
        spec.padded_resolution[pad] = np.maximum(
            spec.padded_resolution[pad], np.hypot(lib_pad[pad], 10.0)
        )
    return obs


def main(tid):
    """Predict at the max-likelihood point and save it."""
    (robs,), model, sps = fit.build(tid, "dr1")
    z, good = float(model.params["zred"][0]), robs.mask
    m = np.load(fit.OUT / str(tid) / f"{tid}_poco_maxl.npz")
    assert np.array_equal(m["good"], good) and float(m["z"]) == z, "data differ from the fit"
    flux, unc = m["flux"], m["unc"]
    labels = [str(x) for x in model.theta_labels()]
    assert labels == [str(x) for x in m["labels"]], "labels differ"
    obs = make_obs(z, flux, unc, good, sps)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        preds, _ = model.predict(np.asarray(m["best"], float), observations=obs, sps=sps)
    sp = np.asarray(preds[0], float)
    chi = (flux[good] - sp[good]) / unc[good]
    chi_r = (flux[good] - m["sp_best"][good]) / unc[good]
    print(f"{tid}: chi2 median LSF {np.sum(chi**2):.1f}, R matrix {np.sum(chi_r**2):.1f}, "
          f"{good.sum()} px", flush=True)  # fmt: skip
    out = fit.OUT / str(tid) / "median_lsf"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{tid}_median_lsf_pred.npz"
    np.savez(path, wave=WAVE_OBS, z=z, flux=flux, unc=unc, good=good, labels=np.array(labels),
             best=m["best"], sp_best=sp, sp_best_rmatrix=m["sp_best"])  # fmt: skip
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tid", type=int, required=True)
    main(ap.parse_args().tid)
