"""Priors of the baseline and UberSED mock spectra, as prospector parameter dicts built at each z.

The baseline mocks are MILES stars with the Cue (Li+24) nebular model, the stochastic star
formation history of Wan+24 and Kriek & Conroy dust. Dust emission stays at the template
values. The UberSED mocks keep these fixed parameters and take the improved priors, with free
[alpha/Fe] and broad lines. ``hubersed.mocks.seds`` draws every free parameter from its prior here.
"""

import copy
import json

import numpy as np
from prospect.models import priors, transforms
from prospect.models.templates import TemplateLibrary

from hubersed.sps.line_columns import BROAD_EW, add_line_params
from hubersed.sps.line_ew_limits import ION_LIMITS
from hubersed.sps.utils import luminosity_distance_mpc, make_stochastic_agebins, universe_age_gyr

Z_RANGE = (0.01, 0.6)


def baseline_params(z):
    """Return the parameters of a baseline mock at redshift z, each free one with its prior.

    Parameters
    ----------
    z : float
        Redshift. It sets the age bins and the upper bound of the tau_eq and tau_in priors,
        the age of the universe at z.

    Returns
    -------
    dict
        Prospector parameter specification. The logsfr_ratios prior is set later by
        ``adjust_stochastic_params`` from the five stochastic hyperparameters.
    """
    t = copy.deepcopy(TemplateLibrary["stochastic_sfh"])
    t.update(copy.deepcopy(TemplateLibrary["dust_emission"]))
    t.update(copy.deepcopy(TemplateLibrary["cue_stellar_nebular"]))
    t_h = float(universe_age_gyr(z))

    t["zred"]["init"] = z
    t["agebins"]["init"] = make_stochastic_agebins(z=z)
    t["mass"]["init"] = 10**10.7
    t["dust_type"]["init"] = 4
    t["nebemlineinspec"] = {"N": 1, "isfree": False, "init": False}
    t["dust1"] = {"N": 1, "isfree": False, "init": 0.0, "depends_on": transforms.dustratio_to_dust1}
    t["smoothtype"] = {"N": 1, "isfree": False, "init": "vel"}
    t["fftsmooth"] = {"N": 1, "isfree": False, "init": True}
    # Planck18 distance in place of Prospector's WMAP9 one, recomputed from zred
    t["lumdist"] = {"N": 1, "isfree": False, "init": 1e-5, "depends_on": luminosity_distance_mpc}

    free = {
        "logmass": priors.TopHat(mini=7.0, maxi=12.0),
        "logzsol": priors.TopHat(mini=-2.5, maxi=0.5),
        "sigma_reg": priors.LogUniform(mini=0.1, maxi=5.0),
        "tau_eq": priors.TopHat(mini=0.01, maxi=t_h),
        "tau_in": priors.TopHat(mini=0.01, maxi=t_h),
        "sigma_dyn": priors.LogUniform(mini=0.001, maxi=0.5),
        "tau_dyn": priors.ClippedNormal(mean=0.01, sigma=0.02, mini=0.005, maxi=0.2),
        "dust2": priors.ClippedNormal(mean=0.3, sigma=1.0, mini=0.0, maxi=4.0),
        "dust_ratio": priors.ClippedNormal(mean=1.0, sigma=0.3, mini=0.0, maxi=2.0),
        "dust_index": priors.TopHat(mini=-2.5, maxi=0.4),
        "sigma_smooth": priors.TopHat(mini=10.0, maxi=400.0),  # km/s
        "eline_sigma": priors.TopHat(mini=10.0, maxi=250.0),  # km/s
        "gas_logz": priors.TopHat(mini=-2.2, maxi=0.5),
        "gas_logu": priors.TopHat(mini=-4.0, maxi=-1.0),
        "gas_lognH": priors.TopHat(mini=1.0, maxi=4.0),
        "gas_logno": priors.TopHat(mini=-1.0, maxi=np.log10(5.4)),
        "gas_logco": priors.TopHat(mini=-1.0, maxi=np.log10(5.4)),
    }
    return set_free(t, free)


def ubersed_params(z, sigma_floor):
    """Return the parameters of an UberSED mock at redshift z, each free one with its prior.

    The baseline parameters with the improved priors: free [alpha/Fe], tau_in fixed at the age of
    the universe, log-uniform star formation history hyperparameters, the line widths of
    ``add_line_params`` and log-uniform broad-line EWs from 0.01 A to the limit W of each ion.

    Parameters
    ----------
    z : float
        Redshift.
    sigma_floor : float
        Lower bound of the sigma_smooth prior in km/s, the stellar library's resolution
        (``hubersed.sps.config.library_sigma_floor``).

    Returns
    -------
    dict
        Prospector parameter specification, as ``baseline_params``.
    """
    t = baseline_params(z)
    t["tau_in"] = {**t["tau_in"], "isfree": False, "init": float(universe_age_gyr(z))}
    limits = json.loads(ION_LIMITS.read_text())
    free = {
        "afe": priors.TopHat(mini=-0.2, maxi=0.6),
        "sigma_reg": priors.LogUniform(mini=0.1, maxi=3.0),
        "tau_eq": priors.LogUniform(mini=0.01, maxi=1.0),
        "sigma_dyn": priors.LogUniform(mini=0.01, maxi=1.0),
        "tau_dyn": priors.LogUniform(mini=0.001, maxi=0.02),
        "sigma_smooth": priors.TopHat(mini=sigma_floor, maxi=400.0),  # km/s
    }
    free.update({p: priors.LogUniform(mini=0.01, maxi=limits[c]) for c, p in BROAD_EW.items()})
    return add_line_params(set_free(t, free), "ratio")


def set_free(t, free):
    """Free each parameter of ``free`` in ``t`` with its prior, starting at the prior median."""
    for name, prior in free.items():
        median = float(prior.unit_transform(0.5))
        t[name] = {**t.get(name, {"N": 1}), "isfree": True, "prior": prior, "init": median}
    return t
