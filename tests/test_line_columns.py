"""Tests of the broad line columns."""

import pytest


def test_ion_lines():
    """Balmer lines are found by prefix, and a missing ion line raises."""
    from hubersed.sps.line_columns import IONS, ion_lines

    names = ["Ba-beta 4861", "Ba-alpha 6563"]
    names += [n for spec in IONS.values() if spec["lines"] for n in spec["lines"]]
    idx = ion_lines(names)
    assert idx["H"].tolist() == [0, 1]
    assert [names[i] for i in idx["[OIII]"]] == ["[O III] 4959", "[O III] 5007"]
    with pytest.raises(ValueError, match=r"\[N II\] 6584"):
        ion_lines([n for n in names if n != "[N II] 6584"])


def _names():
    """Return Balmer and every IONS line name."""
    from hubersed.sps.line_columns import IONS

    names = ["Ba-beta 4861", "Ba-alpha 6563"]
    return names + [n for spec in IONS.values() if spec["lines"] for n in spec["lines"]]


@pytest.mark.fsps
def test_build_columns():
    """Four broad columns add to Cue with their own widths and the broad offset."""
    from hubersed.sps.line_columns import build_columns

    broad = ["H broad", "[OII] broad", "[OIII] broad", "[NII] broad"]
    limits = {k: float(i + 1) for i, k in enumerate(broad)}
    cols = build_columns(_names(), limits)
    assert [c.name for c in cols] == broad
    assert not any(c.replace for c in cols)
    assert cols[0].sigma == "eline_sigma_broad" and cols[0].lines == (
        "Ba-beta 4861",
        "Ba-alpha 6563",
    )
    assert {c.sigma for c in cols[1:]} == {"eline_sigma_broad_forb"}
    assert {c.velocity for c in cols} == {"eline_vbroad"}
    assert [c.ew_max for c in cols] == [limits[c.name] for c in cols]


@pytest.mark.fsps
def test_add_line_params():
    """Narrow 10-450 km/s, broad = ratio 1.2-40 times narrow, broad offset within +-300 km/s."""
    from prospect.models import priors

    from hubersed.sps.line_columns import add_line_params

    params = add_line_params({"eline_sigma": dict(N=1, isfree=True, init=100.0,
                                                  prior=priors.TopHat(mini=10.0, maxi=250.0))})  # fmt: skip
    assert params["eline_sigma"]["prior"].range == (10.0, 450.0)
    assert params["eline_sigma"]["init"] == 130.0
    for k, r in (("eline_sigma_broad", "r_broad"), ("eline_sigma_broad_forb", "r_broad_forb")):
        assert params[r]["isfree"] and params[r]["prior"].range == (1.2, 40.0)
        assert (
            not params[k]["isfree"]
            and params[k]["depends_on"](eline_sigma=100.0, **{r: 2.0}) == 200.0
        )
    assert params["eline_vbroad"]["prior"].range == (-300.0, 300.0)
