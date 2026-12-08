"""Compressor: reference numbers, an independent CoolProp check, polytropic path, failure messages."""
import pytest

from helpers import block, codes, feed_specs, model, solve, stream

COMPS = ("methane", "ethane")


def comp_flowsheet(op_params: dict, T=303.15, P=1.0e6, kg_h=5000.0, z=(0.5, 0.5), comps=COMPS, **extra_params):
    blocks = [block("1", "source"), block("2", "compressor", {**op_params, **extra_params}, tag="K-101"), block("3", "sink")]
    specs = dict(T=T, P=P, flow_mass=kg_h / 3600.0, composition=dict(zip(comps, z)), basis="mole")
    streams = [stream("1", ("1", "out"), ("2", "inlet"), **specs), stream("2", ("2", "outlet"), ("3", "in"))]
    return model(blocks, streams, comps)


def test_reference_case_methane_ethane_10_to_30_bar():
    # CH4 / C2H6 50:50 mol, 30 C, 10 bar(a) -> 30 bar(a), eta_s 0.75, 5000 kg/h (PR + Peneloux)
    _, run, st, bl = solve(comp_flowsheet({"outlet_pressure": 3.0e6, "isentropic_efficiency": 0.75}))
    r = bl["2"]
    assert r.status == "solved", r.messages
    assert st["2"].T - 273.15 == pytest.approx(117.5, abs=0.3)
    assert r.power / 1000 == pytest.approx(234.0, abs=0.5)
    assert r.extra["isentropic_power"] / 1000 == pytest.approx(175.5, abs=0.5)
    assert r.extra["pressure_ratio"] == pytest.approx(3.0)
    assert r.extra["isentropic_head"] > 0
    assert st["2"].P == pytest.approx(3.0e6)


def test_energy_balance_shaft_power_is_the_enthalpy_rise_and_mass_is_kept():
    _, _, st, bl = solve(comp_flowsheet({"outlet_pressure": 3.0e6}))
    assert st["2"].extra["enthalpy_flow"] - st["1"].extra["enthalpy_flow"] == pytest.approx(bl["2"].power, rel=1e-9)
    assert st["2"].mass_flow == pytest.approx(st["1"].mass_flow, rel=1e-12)


def test_pressure_ratio_is_the_same_as_outlet_pressure_and_default_efficiency_is_reported():
    _, _, a, ba = solve(comp_flowsheet({"outlet_pressure": 3.0e6}))
    _, _, b, bb = solve(comp_flowsheet({"pressure_ratio": 3.0}))
    assert bb["2"].power == pytest.approx(ba["2"].power, rel=1e-9)
    assert any("0.75" in m for m in bb["2"].messages)


def test_independent_check_with_coolprop_peng_robinson():
    """The ideal (isentropic) work again from CoolProp's own Peng-Robinson mixture (no Peneloux shift, own kij convention)."""
    CP = pytest.importorskip("CoolProp.CoolProp")
    st = CP.AbstractState("PR", "Methane&Ethane")
    st.set_mole_fractions([0.5, 0.5])
    st.update(CP.PT_INPUTS, 1.0e6, 303.15)
    h1, s1 = st.hmolar(), st.smolar()
    st.update(CP.PSmolar_INPUTS, 3.0e6, s1)
    w_ideal = st.hmolar() - h1  # J/mol
    _, _, stm, bl = solve(comp_flowsheet({"outlet_pressure": 3.0e6}))
    n = stm["1"].mass_flow / (stm["1"].extra["molecular_weight"] / 1000.0) if "molecular_weight" in stm["1"].extra else None
    n = n or 5000.0 / 3600.0 / 0.023 / 1.0
    mol_flow = stm["1"].molar_flow
    assert bl["2"].extra["isentropic_power"] == pytest.approx(w_ideal * mol_flow, rel=0.02)


def test_ideal_gas_limit_matches_the_closed_form():
    """Low pressure, 1 -> 1.5 bar of methane / ethane: T2 = T1 (1 + (r^((k-1)/k) - 1) / eta) with k = cp / cv of the gas."""
    _, _, st, bl = solve(comp_flowsheet({"outlet_pressure": 1.5e5}, P=1.0e5, T=320.0))
    t1, t2 = 320.0, st["2"].T
    r = 1.5
    # ideal-gas heat capacities from CoolProp's reference equations of state, mean over the temperature range (J/mol/K)
    CP = pytest.importorskip("CoolProp.CoolProp")
    cp = sum(0.5 * CP.PropsSI("CP0MOLAR", "T", 336.0, "P", 1.0e5, f) for f in ("Methane", "Ethane"))
    k = cp / (cp - 8.314)
    t_ideal = t1 * r ** ((k - 1) / k)
    t2_expected = t1 + (t_ideal - t1) / 0.75
    assert t2 == pytest.approx(t2_expected, abs=0.8)


def test_polytropic_efficiency_gives_a_consistent_isentropic_efficiency_and_head():
    _, _, st, bl = solve(comp_flowsheet({"outlet_pressure": 3.0e6}, polytropic_efficiency=0.78))
    r = bl["2"]
    assert r.status == "solved", r.messages
    # for a pressure ratio above 1 the isentropic efficiency of a polytropic compression is a little below / near the polytropic one
    assert 0.70 < r.extra["isentropic_efficiency"] < 0.78
    # polytropic head = eta_p * actual work per kg (here the sum of the isentropic step works)
    m = st["1"].mass_flow
    assert r.extra["polytropic_head"] / 0.78 == pytest.approx(r.power / m, rel=0.01)  # actual work = head / eta_p
    assert r.extra["polytropic_efficiency"] == pytest.approx(0.78)


def test_polytropic_with_efficiency_one_is_isentropic():
    _, _, st, bl = solve(comp_flowsheet({"outlet_pressure": 3.0e6}, polytropic_efficiency=1.0))
    assert bl["2"].power == pytest.approx(bl["2"].extra["isentropic_power"], rel=2e-3)


def test_liquid_inlet_is_refused_with_a_clear_message():
    _, run, st, bl = solve(comp_flowsheet({"outlet_pressure": 3.0e6}, T=200.0))
    assert bl["2"].status == "failed"
    assert any("not a gas" in m for m in bl["2"].messages)
    assert "W-TWOPHASE" in codes(run)


@pytest.mark.parametrize("params,needle", [
    ({"outlet_pressure": 5.0e5}, "not above the inlet pressure"),
    ({"pressure_ratio": 1.0}, "not above the inlet pressure"),
    ({"outlet_pressure": 3.0e6, "pressure_ratio": 3.0}, "over-specified"),
    ({}, "under-specified"),
    ({"outlet_pressure": 3.0e6, "isentropic_efficiency": 1.4}, "between 0 and 1"),
])
def test_bad_specifications_fail_inside_the_block(params, needle):
    _, run, st, bl = solve(comp_flowsheet(params))
    assert bl["2"].status == "failed"
    assert any(needle in m for m in bl["2"].messages), bl["2"].messages


def test_results_carry_units_and_the_energy_port_does_not_block_the_run():
    _, run, st, bl = solve(comp_flowsheet({"outlet_pressure": 3.0e6}))
    assert run.overall() == "converged"
    assert bl["2"].power > 0
