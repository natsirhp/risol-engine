"""Speciation solver (stage E3-2). The constants below are TEST VALUES chosen for analytic checks; they are not data and are
not used by any package."""
import math

import numpy as np
import pytest

from risol import speciation as sp

KW = math.log(1.0e-14)
ln_kw = lambda T: KW


def const(ka):
    return lambda T: math.log(ka)


def weak_acid(ka, name="HA"):
    return sp.Acid(name, (name, "A-"), (0, -1), (const(ka),), total=name)


def weak_base(ka, name="B"):
    """``BH+ <-> H+ + B`` with the acid constant of the conjugate acid."""
    return sp.Acid(name, ("BH+", "B"), (1, 0), (const(ka),), total=name)


def test_a_weak_acid_matches_the_exact_cubic():
    ka, c = 1.0e-5, 0.1
    r = sp.solve_speciation(298.15, {"HA": c}, [weak_acid(ka)], ln_kw)
    # exact: h^3 + Ka h^2 - (Kw + Ka c) h - Ka Kw = 0
    roots = np.roots([1.0, ka, -(1e-14 + ka * c), -ka * 1e-14])
    h = max(x.real for x in roots if abs(x.imag) < 1e-12)
    assert r.h == pytest.approx(h, rel=1e-9) and r.pH == pytest.approx(-math.log10(h), abs=1e-9)
    assert abs(r.charge_residual) < 1e-12


def test_mass_and_charge_balances_close_and_apparent_equals_sum_of_true():
    systems = [weak_acid(4.3e-7, "H2X"), weak_base(5.6e-10, "NH3")]
    systems[0] = sp.Acid("H2X", ("H2X", "HX-", "X2-"), (0, -1, -2), (const(4.3e-7), const(5.6e-11)), total="H2X")
    r = sp.solve_speciation(300.0, {"H2X": 0.3, "NH3": 0.5}, systems, ln_kw)
    assert abs(r.charge_residual) < 1e-12
    assert r.species["H2X"] + r.species["HX-"] + r.species["X2-"] == pytest.approx(0.3, rel=1e-12)
    assert r.species["BH+"] + r.species["B"] == pytest.approx(0.5, rel=1e-12)
    # apparent <-> true: the neutral molecule is what sets the vapour pressure
    assert r.molecular["H2X"] == pytest.approx(r.species["H2X"]) and r.molecular["NH3"] == pytest.approx(r.species["B"])
    # electroneutrality from the species themselves
    z = {"H+": 1, "OH-": -1, "HX-": -1, "X2-": -2, "BH+": 1}
    assert sum(z[k] * v for k, v in r.species.items() if k in z) == pytest.approx(0.0, abs=1e-12)
    assert r.true_fractions()["B"] < 1.0 and sum(r.true_fractions().values()) == pytest.approx(1.0)


def test_acid_gas_loading_into_an_amine_raises_the_acid_and_lowers_the_ph():
    amine = weak_base(1.0e-8, "MDEA")
    acid = sp.Acid("CO2", ("CO2", "HCO3-", "CO32-"), (0, -1, -2), (const(4.0e-7), const(5.0e-11)), total="CO2")
    prev = None
    for x in (0.1, 0.3, 0.5, 0.8):
        r = sp.solve_speciation(313.15, {"MDEA": 2.0, "CO2": 2.0 * x}, [amine, acid], ln_kw)
        assert sp.loading(r.totals, ("CO2",), "MDEA") == pytest.approx(x)
        if prev:
            assert r.pH < prev.pH and r.species["BH+"] > prev.species["BH+"] and r.molecular["CO2"] > prev.molecular["CO2"]
        prev = r
    with pytest.raises(ValueError, match="loading is not defined"):
        sp.loading({"CO2": 1.0}, ("CO2",), "MDEA")


def test_strong_ions_and_pure_water():
    r = sp.solve_speciation(298.15, {}, [weak_acid(1e-5)], ln_kw)
    assert r.pH == pytest.approx(7.0, abs=1e-9)
    # 0.01 molal strong acid counter-ion deficit (anion in excess): pH 2
    r = sp.solve_speciation(298.15, {}, [weak_acid(1e-5)], ln_kw, anion=0.01)
    assert r.pH == pytest.approx(2.0, abs=1e-6)
    r = sp.solve_speciation(298.15, {}, [weak_acid(1e-5)], ln_kw, cation=0.01)
    assert r.pH == pytest.approx(12.0, abs=1e-6)


def test_davies_activity_changes_the_ph_slightly_and_converges():
    s = [weak_acid(1.0e-5)]
    ideal = sp.solve_speciation(298.15, {"HA": 0.1}, s, ln_kw, cation=0.05)
    dav = sp.solve_speciation(298.15, {"HA": 0.1}, s, ln_kw, cation=0.05, activity="davies")
    assert dav.iterations > 1 and dav.ionic_strength > 0 and 0 < dav.gamma_h < 1
    assert abs(dav.charge_residual) < 1e-9
    assert dav.pH != ideal.pH and abs(dav.pH - ideal.pH) < 0.3
    assert sp.davies_gamma(0, 1.0) == 1.0 and sp.davies_gamma(2, 0.1) < sp.davies_gamma(1, 0.1) < 1.0


def test_inputs_are_checked():
    with pytest.raises(ValueError, match="not defined"):
        sp.solve_speciation(298.15, {"zzz": 1.0}, [weak_acid(1e-5)], ln_kw)
    with pytest.raises(ValueError, match="activity"):
        sp.solve_speciation(298.15, {}, [weak_acid(1e-5)], ln_kw, activity="pitzer")
    with pytest.raises(ValueError, match="one proton"):
        sp.Acid("bad", ("a", "b"), (0, -2), (const(1e-5),))


def test_constant_forms_and_reaction_enthalpy():
    f = sp.ln_k_abcd(1.0, -2000.0, 0.5, 0.001)
    assert f(300.0) == pytest.approx(1.0 - 2000.0 / 300.0 + 0.5 * math.log(300.0) + 0.3)
    vh = sp.van_t_hoff(-10.0, 50000.0)
    assert vh(298.15) == pytest.approx(-10.0) and vh(350.0) > -10.0
    assert sp.reaction_enthalpy(vh, 320.0) == pytest.approx(50000.0, rel=1e-5)
    # the temperature sets the speciation: a heat-absorbing dissociation dissociates more when hot
    cold = sp.solve_speciation(300.0, {"HA": 0.1}, [sp.Acid("HA", ("HA", "A-"), (0, -1), (sp.van_t_hoff(math.log(1e-5), 40000.0),), total="HA")], ln_kw)
    hot = sp.solve_speciation(360.0, {"HA": 0.1}, [sp.Acid("HA", ("HA", "A-"), (0, -1), (sp.van_t_hoff(math.log(1e-5), 40000.0),), total="HA")], ln_kw)
    assert hot.species["A-"] > cold.species["A-"]
