"""Property package registry and the NRTL package (stage E3-1)."""
import copy

import numpy as np
import pytest
from scipy.optimize import brentq

from risol import contract, packages
from risol.package_factory import make_package
from risol.simdata import find_component
from risol.thermo_pkg import PackageError, PropertyPackage, package_code

from helpers import block, codes, feed_specs, load_fixture, model, solve, stream, FIXTURE


def test_the_registry_is_one_table_with_honest_statuses():
    by_id = {p.id: p for p in packages.PACKAGES}
    assert len(by_id) == len(packages.PACKAGES)
    for p in packages.implemented():
        assert p.code and p.family in ("eos", "nrtl", "amine", "sour") and p.data in ("sourced", "partly unverified")
    for p in packages.PACKAGES:
        if p.status == "declared":
            assert not p.code and p.data == "missing"
    assert {"Peng-Robinson", "SRK", "NRTL", "Amine - MDEA (equilibrium)", "Sour Water (NH3-H2S-H2O)"} <= {p.id for p in packages.implemented()}
    assert packages.resolve("  peng_robinson ").id == "Peng-Robinson"
    assert packages.resolve("Acid Gas - Chemical Solvents").id.startswith("Amine") and packages.resolve("Acid Gas - Chemical Solvents").status == "implemented"
    assert packages.resolve("Sour PR").id.startswith("Sour Water") and packages.resolve("Sour PR").status == "implemented"
    assert packages.resolve("ELECNRTL").status == "declared"
    assert packages.resolve("nonsense") is None and packages.resolve(None).id == "Peng-Robinson"
    assert package_code("elecnrtl") == ("PR", False)


def test_a_declared_package_is_refused_or_falls_back_with_a_message():
    comps = [find_component("water"), find_component("ethanol")]
    with pytest.raises(PackageError, match="declared but not implemented"):
        make_package(comps, "Electrolyte NRTL")
    d = copy.deepcopy(load_fixture(FIXTURE))
    _, run, st, bl = solve(d, package="Electrolyte NRTL")
    assert not run.converged and "E-INPUT" in codes(run)
    assert any("declared but not implemented" in w.message for w in run.warnings)
    _, run, st, bl = solve(d, package="Peng-Robinson Polar")  # declared, but it names a fallback
    assert any("Peng-Robinson is used instead" in w.message for w in run.warnings) and run.converged


@pytest.fixture(scope="module")
def we():
    return PropertyPackage([find_component("water"), find_component("ethanol")], "NRTL")


def cp_bubble_t(x_etoh, P=101325.0):
    import CoolProp.CoolProp as CP

    st = CP.AbstractState("HEOS", "Water&Ethanol")
    st.set_mole_fractions([1 - x_etoh, x_etoh])
    st.update(CP.PQ_INPUTS, P, 0.0)
    return st.T(), st.mole_fractions_vapor()[1]


@pytest.mark.parametrize("x,tol", [(0.02, 0.8), (0.1, 0.35), (0.3, 0.35), (0.5, 0.3), (0.7, 0.3), (0.894, 0.3), (0.95, 0.3)])
def test_nrtl_bubble_points_follow_the_coolprop_mixture_model(we, x, tol):
    """Reference: CoolProp's HEOS water + ethanol mixture (Bell et al. 2014). The NRTL parameters are ChemSep's, not fitted here."""
    pytest.importorskip("CoolProp")
    st = we.flash_pvf(101325.0, 0.0, [1 - x, x])
    t_ref, y_ref = cp_bubble_t(x)
    assert abs(st.T - t_ref) < tol, (x, st.T, t_ref)
    assert abs(st.y[1] - y_ref) < 0.02


def test_nrtl_finds_the_water_ethanol_azeotrope_that_a_cubic_eos_with_kij_zero_cannot(we):
    """A minimum-boiling azeotrope near 88-89 mol % ethanol at 351.3 K. Reference: the azeotrope of CoolProp's water + ethanol
    mixture model (found the same way, y = x); no remembered literature number is asserted."""
    pytest.importorskip("CoolProp")
    f = lambda x: we.flash_pvf(101325.0, 0.0, [1 - x, x]).y[1] - x
    xa = brentq(f, 0.8, 0.95, xtol=1e-6)
    ta = we.flash_pvf(101325.0, 0.0, [1 - xa, xa]).T
    xa_cp = brentq(lambda x: cp_bubble_t(x)[1] - x, 0.8, 0.95, xtol=1e-6)
    ta_cp = cp_bubble_t(xa_cp)[0]
    assert abs(xa - xa_cp) < 0.03 and abs(ta - ta_cp) < 0.2, (xa, ta, xa_cp, ta_cp)
    assert 0.85 < xa < 0.92 and 351.0 < ta < 351.7
    # the azeotrope is a minimum of the boiling point: both sides are warmer
    assert we.flash_pvf(101325.0, 0.0, [0.15, 0.85]).T > ta - 1e-3 and we.flash_pvf(101325.0, 0.0, [0.02, 0.98]).T > ta


def test_nrtl_enthalpy_is_consistent_across_the_boiling_range(we):
    z = [0.7, 0.3]
    Ts = np.linspace(300.0, 400.0, 51)
    H = [we.flash_tp(T, 101325.0, z).H for T in Ts]
    assert all(b > a for a, b in zip(H, H[1:]))
    # PH round trip through the two-phase region
    s = we.flash_tp(355.0, 101325.0, z)
    assert s.phases == "two-phase"
    back = we.flash_ph(101325.0, s.H, z, T_guess=340.0)
    assert back.T == pytest.approx(355.0, abs=1e-5) and back.VF == pytest.approx(s.VF, abs=1e-6)
    # latent heat of the mixture is of the order of the pure values (about 40 kJ/mol)
    dh = we.flash_tp(400.0, 101325.0, z).H - we.flash_tp(300.0, 101325.0, z).H
    assert 40000 < dh < 60000


def test_nrtl_refuses_pairs_without_parameters_instead_of_guessing():
    comps = [find_component("water"), find_component("ammonia")]
    with pytest.raises(PackageError, match="water / ammonia"):
        PropertyPackage(comps, "NRTL")
    d = model([block("1", "source"), block("2", "heater", {"outlet_temperature": 350.0}), block("3", "sink")],
              [stream("1", ("1", "out"), ("2", "in"), **feed_specs(T=300.0, P=1e5, mol=1.0, water=0.9, ammonia=0.1)), stream("2", ("2", "out"), ("3", "in"))],
              ("water", "ammonia"))
    _, run, st, bl = solve(d, package="NRTL")
    assert not run.converged and any("no ChemSep binary parameters" in w.message for w in run.warnings)


def water_ethanol_heater(T_out):
    return model(
        [block("1", "source"), block("2", "heater", {"outlet_temperature": T_out}), block("3", "sink")],
        [stream("1", ("1", "out"), ("2", "in"), **feed_specs(T=300.0, P=101325.0, mol=10.0, water=0.7, ethanol=0.3)), stream("2", ("2", "out"), ("3", "in"))],
        ("water", "ethanol"),
    )


def test_the_water_ethanol_screening_gap_is_closed_in_a_flowsheet():
    # PR with kij = 0 is a screening model here: flagged, every status approximate
    _, run_pr, st_pr, _ = solve(water_ethanol_heater(358.0), package="Peng-Robinson")
    assert "W-RANGE" in codes(run_pr) and all(s.status == "approximate" for s in st_pr.values() if s.molar_flow)
    # NRTL: no screening flag, a vapour-liquid split in the two-phase region, statuses solved
    _, run, st, bl = solve(water_ethanol_heater(358.0), package="NRTL")
    assert run.converged and "W-RANGE" not in codes(run), [w.message for w in run.warnings]
    assert 0.0 < st["2"].vapour_fraction < 1.0 and st["2"].extra["phases"] == "two-phase"
    assert all(s.status == "solved" for s in st.values())
    assert bl["2"].duty > 0
    # hot enough for PR's spurious liquid-liquid split: NRTL still answers
    _, run, st, _ = solve(water_ethanol_heater(375.0), package="NRTL")
    assert run.converged and st["2"].vapour_fraction == pytest.approx(1.0)


def test_molecular_weight_is_shown_in_the_unit_set_and_si_is_kg_per_mol():
    from helpers import FIXTURE_HC

    d = load_fixture(FIXTURE_HC, ".v2.model.json")
    m = contract.parse_model(copy.deepcopy(d))
    eng, run, st, bl = solve(d)
    doc = contract.results_json(m, run, st, bl)
    mw = doc["streams"]["9"]["molecular_weight"]
    assert mw["unit"] == "kg/kmol" and mw["value"] == pytest.approx(56.018213, rel=1e-6) and mw["siValue"] == pytest.approx(0.056018213, rel=1e-6)
    d["unitSet"] = "US"
    m = contract.parse_model(copy.deepcopy(d))
    doc = contract.results_json(m, run, st, bl)
    assert doc["streams"]["9"]["molecular_weight"]["unit"] == "lb/lbmol" and doc["streams"]["9"]["molecular_weight"]["value"] == pytest.approx(56.018213, rel=1e-6)
