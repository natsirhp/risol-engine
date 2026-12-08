"""Property package: flash numerics, consistency (fugacity equality, balances), Peneloux, kij sources."""
import numpy as np
import pytest

from risol import flash_algo
from risol.simdata import find_component
from risol.thermo_pkg import FlashError, PropertyPackage, package_code


def pkg(names, package="Peng-Robinson", peneloux=True):
    return PropertyPackage([find_component(n) for n in names], package, peneloux)


@pytest.fixture(scope="module")
def hc():
    return pkg(["methane", "ethane", "propane", "butane", "pentane"])


Z_HC = np.array([0.30, 0.20, 0.20, 0.15, 0.15])


def test_package_names():
    assert package_code("Peng-Robinson") == ("PR", True)
    assert package_code("srk") == ("SRK", True)
    assert package_code("NRTL") == ("NRTL", True)  # implemented in stage E3
    assert package_code("Electrolyte NRTL") == ("PR", False)  # declared only: the engine does not run it
    assert package_code("no such package") == ("PR", False)


def test_rachford_rice_solution_and_poles():
    z = np.array([0.5, 0.3, 0.2])
    K = np.array([3.0, 0.8, 0.1])
    b = flash_algo.rachford_rice(z, K)
    assert 0 < b < 1
    assert abs(np.sum(z * (K - 1) / (1 + b * (K - 1)))) < 1e-12
    x = z / (1 + b * (K - 1))
    y = K * x
    assert abs(x.sum() - 1) < 1e-12 and abs(y.sum() - 1) < 1e-12
    assert flash_algo.rachford_rice(z, np.array([0.5, 0.2, 0.1])) is None  # all K < 1: liquid
    assert flash_algo.rachford_rice(z, np.array([5.0, 2.0, 1.5])) is None  # all K > 1: vapour
    # negative flash: root outside 0..1 is returned only when clipping is off
    K2 = np.array([1.05, 1.02, 0.5])
    assert flash_algo.rachford_rice(z, K2) is None or 0 < flash_algo.rachford_rice(z, K2) < 1


def test_wilson_k_orders_by_volatility(hc):
    comps = hc.components
    K = flash_algo.wilson_k(300.0, 5e5, [c.tc for c in comps], [c.pc for c in comps], [c.omega for c in comps])
    assert list(K) == sorted(K, reverse=True)


@pytest.mark.parametrize("T,P", [(250.0, 2e6), (300.0, 1e6), (330.0, 3e5), (200.0, 1e5), (400.0, 5e6)])
def test_own_flash_agrees_with_thermo(hc, T, P):
    """The engine's own Michelsen/Rachford-Rice/SS flash reproduces thermo's flash (same EOS, independent numerics)."""
    a = hc.flash_tp(T, P, Z_HC)
    b = hc.own_tp(T, P, Z_HC)
    assert a.phases == b.phases
    assert a.VF == pytest.approx(b.VF, abs=1e-7)
    assert a.H == pytest.approx(b.H, rel=1e-7, abs=1e-3)
    if a.phases == "two-phase":
        assert np.allclose(a.x, b.x, atol=1e-7) and np.allclose(a.y, b.y, atol=1e-7)


@pytest.mark.parametrize("T,P", [(250.0, 2e6), (300.0, 1e6), (320.0, 2e6)])
def test_two_phase_solution_is_in_equilibrium_and_balances(hc, T, P):
    own = hc.own_tp(T, P, Z_HC)
    lo = hc._lnphi("l", T, P, own.x) + np.log(own.x)
    lg = hc._lnphi("g", T, P, own.y) + np.log(own.y)
    assert np.max(np.abs(lo - lg)) < 1e-10  # the engine's own flash converges tightly
    s = hc.flash_tp(T, P, Z_HC)
    assert s.phases == "two-phase"
    # material balance z = (1-beta) x + beta y
    assert np.allclose(Z_HC, (1 - s.VF) * s.x + s.VF * s.y, atol=1e-9)
    assert s.x.sum() == pytest.approx(1, abs=1e-9) and s.y.sum() == pytest.approx(1, abs=1e-9)
    # equal fugacities: ln(x phi_l) = ln(y phi_g)
    lnl = hc._lnphi("l", T, P, s.x) + np.log(s.x)
    lng = hc._lnphi("g", T, P, s.y) + np.log(s.y)
    assert np.max(np.abs(lnl - lng)) < 1e-6  # thermo's own convergence tolerance
    # K-values ordered by volatility, light component richer in the vapour
    assert s.y[0] > s.x[0] and s.y[-1] < s.x[-1]


def test_single_phase_states(hc):
    assert hc.flash_tp(150.0, 5e6, Z_HC).phases == "liquid"
    assert hc.flash_tp(450.0, 1e5, Z_HC).phases == "vapour"
    liq, vap = hc.flash_tp(150.0, 5e6, Z_HC), hc.flash_tp(450.0, 1e5, Z_HC)
    assert liq.VF == 0.0 and liq.rho_liquid > 400 and liq.x is not None and liq.y is None
    assert vap.VF == 1.0 and vap.rho_vapour < 5 and vap.y is not None and vap.x is None


def test_ph_flash_round_trip(hc):
    for T, P in [(260.0, 2e6), (320.0, 5e5), (180.0, 3e6), (420.0, 2e5)]:
        s = hc.flash_tp(T, P, Z_HC)
        back = hc.flash_ph(P, s.H, Z_HC, T_guess=300.0)
        assert back.T == pytest.approx(T, abs=1e-5)
        assert back.VF == pytest.approx(s.VF, abs=1e-6)


def test_pvf_flash_gives_the_requested_vapour_fraction(hc):
    for vf in (0.0, 0.25, 0.6, 1.0):
        s = hc.flash_pvf(1e6, vf, Z_HC)
        assert s.VF == pytest.approx(vf, abs=1e-6)
    # bubble point below dew point
    assert hc.flash_pvf(1e6, 0.0, Z_HC).T < hc.flash_pvf(1e6, 1.0, Z_HC).T


def test_enthalpy_increases_with_temperature_and_is_continuous_across_boiling(hc):
    Ts = np.linspace(200.0, 400.0, 41)
    H = [hc.flash_tp(T, 1e6, Z_HC).H for T in Ts]
    assert all(b > a for a, b in zip(H, H[1:]))
    steps = np.diff(H)
    assert steps.max() < 20 * np.median(steps)  # no jump larger than the latent-heat ramp


def test_peneloux_changes_liquid_density_but_not_vle():
    plain = pkg(["propane", "butane"], peneloux=False)
    shifted = pkg(["propane", "butane"], peneloux=True)
    z = [0.5, 0.5]
    a, b = plain.flash_tp(300.0, 1e6, z), shifted.flash_tp(300.0, 1e6, z)
    assert a.phases == b.phases == "liquid"
    # V = V_eos - c  =>  H shifts by -c P (c is the mole-fraction average of the pure-component shifts)
    c_mix = float(np.dot(z, shifted.cs))
    assert b.H - a.H == pytest.approx(-c_mix * 1e6, rel=1e-6)
    assert abs(a.rho_liquid - b.rho_liquid) / b.rho_liquid > 0.005  # the shift is a real correction
    # K-values (two-phase point) are unchanged by a constant volume shift
    a2, b2 = plain.flash_tp(300.0, 5e5, z), shifted.flash_tp(300.0, 5e5, z)
    assert a2.phases == b2.phases == "two-phase"
    assert np.allclose(a2.x, b2.x, atol=1e-8) and np.allclose(a2.y, b2.y, atol=1e-8)


def test_peneloux_shift_formula_uses_simdata_zra():
    p = pkg(["propane"], "Peng-Robinson")
    c = find_component("propane")
    from chemicals.utils import R
    assert p.cs[0] == pytest.approx(0.50033 * R * c.tc / c.pc * (0.25969 - c.zra))
    s = pkg(["propane"], "SRK")
    assert s.cs[0] == pytest.approx(0.40768 * R * c.tc / c.pc * (0.29441 - c.zra))


def test_co2_ch4_kij_comes_from_the_chemsep_table():
    """SimData known issue: kij.csv is empty; thermo's bundled ChemSep table has CO2-CH4 = 0.0978."""
    p = pkg(["methane", "carbon_dioxide"])
    assert p.kijs[0][1] == pytest.approx(0.0978)
    assert pkg(["methane", "carbon_dioxide"], "SRK").kijs[0][1] == 0.0  # no open SRK table (SD-8 schema-only)


def test_srk_and_pr_differ_for_a_mixture():
    z = [0.5, 0.5]
    a = pkg(["propane", "butane"], "Peng-Robinson").flash_tp(300.0, 6e5, z)
    b = pkg(["propane", "butane"], "SRK").flash_tp(300.0, 6e5, z)
    assert a.phases == b.phases == "two-phase"
    assert a.VF != pytest.approx(b.VF, abs=1e-6)
    assert abs(a.VF - b.VF) < 0.05  # but they are the same family of model


def test_simdata_constants_are_used():
    p = pkg(["water"])
    w = find_component("water")
    assert p.constants.Tcs[0] == w.tc and p.constants.omegas[0] == w.omega


def test_bad_input_is_a_flash_error():
    p = pkg(["water"])
    with pytest.raises(FlashError):
        p.flash_tp(300.0, 1e5, [0.0])
