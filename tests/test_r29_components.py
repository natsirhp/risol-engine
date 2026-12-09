"""R29: common names, supplement values and the polar check for components without a dipole."""
import pytest

from risol import simdata


def test_common_name_finds_systematic_id():
    c = simdata.find_component("isobutane")
    assert c.id == "2_methylpropane" and c.display_name == "isobutane"
    assert simdata.find_component("MEK").id == "2_butanone"
    assert simdata.find_component("2-methylpropane").display_name == "isobutane"


def test_unknown_name_suggests_nearest():
    with pytest.raises(KeyError, match="Did you mean.*isobutane"):
        simdata.find_component("isobutan")


def test_supplement_fills_blank_cells_only():
    assert simdata.find_component("squalane").s_ig == pytest.approx(1266.84)
    assert simdata.find_component("indene").dipole == pytest.approx(0.62)
    assert simdata.find_component("indene").dipole_known
    # a value components.csv already has is never replaced
    assert simdata.find_component("2_methylpropane").s_ig == pytest.approx(295.34)


def test_blank_dipole_marked_unknown():
    mdea = simdata.find_component("methyldiethanolamine")
    assert not mdea.dipole_known and mdea.family == "amine"
