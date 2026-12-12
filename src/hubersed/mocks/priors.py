"""Prior of the baseline mock spectra, as a prospector parameter dict built at each redshift.

The baseline mocks are MILES stars with the Cue (Li+24) nebular model, the stochastic star
formation history of Wan+24 and Kriek & Conroy dust. Dust emission stays at the template
values. ``hubersed.mocks.seds`` draws every free parameter from its prior here.
"""

import copy

import numpy as np
from prospect.models import priors, transforms
from prospect.models.templates import TemplateLibrary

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
    for name, prior in free.items():
        median = float(prior.unit_transform(0.5))
        t[name] = {**t.get(name, {"N": 1}), "isfree": True, "prior": prior, "init": median}
    return t
