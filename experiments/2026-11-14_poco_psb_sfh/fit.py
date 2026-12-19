"""pocoMC fits of gallery105 22, 51, 69 and 99 with a stochastic SFH (A) and a PSB SFH (B).

AC and BC add Cue, AC0 is AC with afe fixed at 0, and the _main models fit the main survey coadd of
99. Prospector runs pocoMC. The workers of the node share one set of SSPs.

COMMAND: from the repository root, on one node with a C3K ER python-fsps build on PYTHONPATH,
``SPS_HOME=<fsps> .venv/bin/python experiments/2026-11-14_poco_psb_sfh/fit.py --tid <TARGETID>
--model B --cache <ssp_cache.npz>``. A rerun resumes from the newest state. On several nodes, launch
one ``python -m mpi4py fit.py --mpi`` per node with the same options.
OUTPUT: results/2026-11-14_poco_psb_sfh/<TARGETID>/<model>/ (pmc_<i>.state, fit.h5).
"""

import argparse
import copy
import multiprocessing as mp
from functools import cache, partial

import astropy.units as u
import fsps
import numpy as np
from jax._src.xla_bridge import backends_are_initialized
from prospect.fitting import fit_model
from prospect.io.write_results import write_hdf5
from prospect.models.priors import LogUniform, TopHat
from prospect.models.sedmodel import HyperSpecModel, SpecModel
from prospect.models.templates import TemplateLibrary
from prospect.observation import ResolutionMatrixSpectrum
from spender.data.desi import DESI

from hubersed.conversion import DESI_FLAM, ivar_to_maggies, to_maggies
from hubersed.fitting.node_pool import NodePool, serve
from hubersed.io.desi import load_resolution_npz, load_spectrum
from hubersed.mocks import seds
from hubersed.paths import PATHS
from hubersed.sps.config import build_continuum_model
from hubersed.sps.parameter_file import WAVE_OBS, build_sps
from hubersed.sps.ssp_cache import load_ssp_cache
from hubersed.sps.utils import universe_age_gyr

OUT = PATHS["RESULTS"] / "2026-11-14_poco_psb_sfh"
MODELS = ("A", "B", "AC", "BC", "AC0", "AC_main", "BC_main")
Z_MAIN = {39633421919584782: 0.01507489}  # Redrock redshift of the main survey coadd, from SPARCL
STOCHASTIC = ("agebins", "mass", "logsfr_ratios", "sfh", "sigma_reg", "tau_eq", "tau_in",
              "sigma_dyn", "tau_dyn")  # fmt: skip
PSB = ("sfh", "tflex", "nflex", "nfixed", "tlast", "logsfr_ratio_young", "logsfr_ratio_old",
       "logsfr_ratios", "mass", "agebins")  # fmt: skip


def load_data(tid, name):
    """Return z, flux and uncertainty in maggies, good pixels and the R file for model ``name``."""
    main = name.endswith("_main")
    stem = "resolution_matrix_main" if main else "resolution_matrix"
    r = load_resolution_npz(OUT / str(tid) / f"{stem}.npz")
    assert np.allclose(r["wave"], WAVE_OBS, rtol=0, atol=1e-3), "R grid differs from WAVE_OBS"
    if main:  # spender's pixel cuts, as in the SV3 spectra
        z = Z_MAIN[tid]
        flux, ivar = r["flux"] * DESI_FLAM, r["ivar"] * DESI_FLAM**-2
        good = (r["ivar"] > 1e-6) & ~np.asarray(DESI._skyline_mask, bool)
    else:
        s = load_spectrum(tid)
        z = float(s.redshift.value)
        flux, ivar = s.flux, s.uncertainty.quantity
        good = ~s.mask & (r["ivar"] > 0)
    rest = WAVE_OBS / (1 + z)
    flux = to_maggies(WAVE_OBS * u.AA, flux).value
    ivar = ivar_to_maggies(WAVE_OBS * u.AA, ivar).value
    good &= np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    good &= (rest >= seds.REST_WINDOW[0]) & (rest < seds.REST_WINDOW[1])
    unc = np.where(good, 1 / np.sqrt(np.where(good, ivar, 1.0)), np.inf)
    return z, np.where(good, flux, 0.0), unc, good, r


def stochastic_params(z):
    """Return the parameters of model A at redshift ``z``."""
    _, params = build_continuum_model(z)
    params["add_neb_emission"] = dict(N=1, isfree=False, init=False)
    params["tau_in"].update(isfree=False, init=universe_age_gyr(z))
    free = dict(isfree=True)
    params["sigma_reg"].update(free, prior=LogUniform(mini=0.1, maxi=3.0))
    params["tau_eq"].update(free, init=0.1, prior=LogUniform(mini=0.01, maxi=1.0))
    params["sigma_dyn"].update(free, init=0.05, prior=LogUniform(mini=0.01, maxi=1.0))
    params["tau_dyn"].update(free, init=0.005, prior=LogUniform(mini=0.001, maxi=0.02))
    params["afe"] = dict(N=1, isfree=True, init=0.0, prior=TopHat(mini=-0.2, maxi=0.6))
    return params


def psb_params(z):
    """Return the parameters of model B, model A with the PSB SFH of prospector."""
    params = {k: v for k, v in stochastic_params(z).items() if k not in STOCHASTIC}
    psb = copy.deepcopy(TemplateLibrary["continuity_psb_sfh"])
    params.update({k: psb[k] for k in PSB})
    tflex, nflex = float(psb["tflex"]["init"]), int(psb["nflex"]["init"])
    young = float(10 ** psb["agebins"]["init"][0, 1])  # 0.2 Gyr, the tlast init
    flexible = np.linspace(young + 0.2e9, tflex * 1e9, nflex)
    fixed = np.linspace(tflex * 1e9, universe_age_gyr(z) * 1e9, 4)[1:]
    edges = np.r_[1.0, young, flexible, fixed]
    params["agebins"]["init"] = np.log10(np.array([edges[:-1], edges[1:]]).T)
    return params


def make_model(name, z):
    """Return model ``name`` of MODELS at redshift ``z``."""
    params = stochastic_params(z) if name[0] == "A" else psb_params(z)
    if "C" in name:
        params.update(copy.deepcopy(TemplateLibrary["cue_stellar_nebular"]))
        params["nebemlineinspec"] = dict(N=1, isfree=False, init=False)
        width = TopHat(mini=10.0, maxi=250.0)
        params["eline_sigma"] = dict(N=1, isfree=True, init=100.0, units="km/s", prior=width)
    if name == "AC0":
        params["afe"] = dict(N=1, isfree=False, init=0.0)
    return HyperSpecModel(params) if name[0] == "A" else SpecModel(params)


@cache
def build(tid, name):
    """Return ([observation], model, source) of one fit. Each process builds it once."""
    sps = seds._get_sps() if "C" in name else build_sps(zero_library_resolution=False)
    assert sps.ssp.libraries[1] == b"c3k_er", sps.ssp.libraries
    assert fsps.fsps.driver.get_nafe() == 5, "FSPS was built without AFE_FLAG"
    z, flux, unc, good, r = load_data(tid, name)
    obs = ResolutionMatrixSpectrum(
        wavelength=r["wave"], resolution_matrix=r["res"], flux=flux, uncertainty=unc, mask=good
    )
    obs.rectify()
    return [obs], make_model(name, z), sps


def run(pool, tid, name):
    """Run or resume pocoMC through prospector and write the result."""
    observations, model, _ = build(tid, name)
    folder = OUT / str(tid) / name
    folder.mkdir(parents=True, exist_ok=True)
    states = folder.glob("pmc_[0-9]*.state")
    resume = max(states, key=lambda p: int(p.stem.split("_")[1]), default=None)
    print(f"{tid} model {name}: {model.ndim} parameters, resume from {resume}", flush=True)
    settings = dict(
        nested_sampler="pocomc",
        nested_target_n_effective=4096,
        n_effective=1024,
        n_active=512,
        n_evidence=4096,
        random_state=0,
        save_every=1,
        output_dir=str(folder),
        output_label="pmc",
        pytorch_threads=16,  # the flow trains in the parent while the workers wait
        verbose=True,
    )
    sampling = fit_model(
        observations,
        model,
        None,
        likelihood_builder=partial(build, tid, name),
        pool=pool,
        resume_state_path=resume,
        **settings,
    )["sampling"]
    write_hdf5(str(folder / "fit.h5"), settings, model, observations, sampling, None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tid", type=int, required=True)
    p.add_argument("--model", choices=MODELS, default="A")
    p.add_argument("--cache", required=True, help="SSP cache npz of this FSPS build")
    p.add_argument("--workers", type=int, default=124, help="workers per node")
    p.add_argument("--mpi", action="store_true", help="one MPI process per node")
    args = p.parse_args()
    seds._setup_process()
    sp = seds._ssp_population()  # kept for the life of the pool, as write_mock_seds does
    load_ssp_cache(sp, args.cache, free_speclib=True)
    assert not backends_are_initialized(), "a JAX backend started before the workers were forked"
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers, seds._init_worker, (0, None, ctx.Value("i", 0))) as pool:
        if not args.mpi:
            run(pool, args.tid, args.model)
            raise SystemExit
        from mpi4py import MPI  # starts MPI, so only after the fork

        if MPI.COMM_WORLD.rank > 0:
            serve(MPI.COMM_WORLD, pool)
        else:
            nodes = NodePool(MPI.COMM_WORLD, pool)
            run(nodes, args.tid, args.model)
            nodes.close()
