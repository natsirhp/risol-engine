"""Comprehensive tests for Reactor Audit Remediation (P0-P3: C1-C5, M1-M7, m1-m3)."""
from __future__ import annotations

import json
import pytest

from tests.helpers import solve


def _p(val, unit=""):
    return {"value": val, "unit": unit, "siValue": val}


def _wgs_comps():
    return [
        {"id": "carbon_monoxide", "name": "carbon monoxide", "cas": "630-08-0"},
        {"id": "water", "name": "water", "cas": "7732-18-5"},
        {"id": "carbon_dioxide", "name": "carbon dioxide", "cas": "124-38-9"},
        {"id": "hydrogen", "name": "hydrogen", "cas": "1333-74-0"},
    ]


def _model(unit_op: str, params: dict, comps=None, feed_comp=None, T_in=600.0, P_in=5e5, reaction_sets=None, extra_ins=None, extra_outs=None):
    comps = comps or _wgs_comps()
    feed_comp = feed_comp or {"carbon_monoxide": 0.5, "water": 0.5, "carbon_dioxide": 0.0, "hydrogen": 0.0}
    blocks = [
        {"id": "1", "tag": "FEED", "unitOp": "source", "params": {}},
        {"id": "2", "tag": "R-101", "unitOp": unit_op, "params": params},
        {"id": "3", "tag": "PROD", "unitOp": "sink", "params": {}},
    ]
    streams = [
        {
            "id": "10", "name": "1", "role": "material",
            "from": {"block": "1", "port": "outlet"}, "to": {"block": "2", "port": "inlet"},
            "spec": {"temperature": _p(T_in, "K"), "pressure": _p(P_in, "Pa"), "molarFlow": _p(2.0, "mol/s"), "composition": feed_comp},
        },
        {"id": "11", "name": "2", "role": "material", "from": {"block": "2", "port": "outlet"}, "to": {"block": "3", "port": "inlet"}},
    ]
    for idx_e, (port, spec) in enumerate(extra_ins or [], start=4):
        sid = str(20 + idx_e)
        bid = str(100 + idx_e)
        blocks.append({"id": bid, "tag": f"F-{bid}", "unitOp": "source", "params": {}})
        streams.append({"id": sid, "name": f"in_{port}", "role": "material", "from": {"block": bid, "port": "outlet"}, "to": {"block": "2", "port": port}, "spec": spec})
    for idx_o, port in enumerate(extra_outs or [], start=5):
        sid = str(50 + idx_o)
        bid = str(200 + idx_o)
        blocks.append({"id": bid, "tag": f"S-{bid}", "unitOp": "sink", "params": {}})
        streams.append({"id": sid, "name": f"out_{port}", "role": "material", "from": {"block": "2", "port": port}, "to": {"block": bid, "port": "inlet"}})
    d = {
        "format": "risol-model", "version": 2, "components": comps,
        "environment": {"propertyPackage": "Peng-Robinson"}, "blocks": blocks, "streams": streams,
    }
    if reaction_sets is not None:
        d["reactionSets"] = reaction_sets
    return d


def test_p0_c4_formula_parsing_and_m7_result_keys():
    # C4: Chemical formulas "CO + H2O -> CO2 + H2" resolve cleanly to SimData components
    d = _model("reactor_conversion", {"reaction_set": {"value": None, "unit": "", "text": "CO + H2O -> CO2 + H2"}, "conversion": _p(0.75)})
    _, run, st, bl = solve(d)
    assert run.converged, run.warnings
    assert st["11"].composition["carbon_dioxide"] == pytest.approx(0.375, rel=1e-3)
    assert float(bl["2"].extra["heat_of_reaction"]) < 0.0  # WGS is exothermic
    assert float(bl["2"].extra["extent"]) == pytest.approx(0.75, rel=1e-3)
    assert float(bl["2"].extra["outlet_temperature"]) > 600.0  # adiabatic T rise


def test_p0_c1_c2_coupled_adiabatic_equilibrium_and_gibbs():
    # C1: Adiabatic Equilibrium & Gibbs couple extent with outlet temperature (exothermic rise shifts K_eq lower than isothermal at T_in)
    d_eq = _model("reactor_equilibrium", {"reaction_set": {"value": None, "unit": "", "text": "CO + H2O -> CO2 + H2"}}, T_in=600.0)
    d_gb = _model("reactor_gibbs", {}, T_in=600.0)
    _, r_eq, st_eq, bl_eq = solve(d_eq)
    _, r_gb, st_gb, bl_gb = solve(d_gb)
    assert r_eq.converged and r_gb.converged
    t_eq = float(st_eq["11"].T)
    t_gb = float(st_gb["11"].T)
    assert t_eq > 700.0 and t_gb > 700.0
    assert t_eq == pytest.approx(t_gb, abs=15.0)
    # Outlet composition matches equilibrium at T_out, NOT at T_in=600 K: K_eq(T_out) matches Q_out closely
    y = st_eq["11"].composition
    q_ratio = (y["carbon_dioxide"] * y["hydrogen"]) / max(y["carbon_monoxide"] * y["water"], 1e-12)
    keq_out = float(bl_eq["2"].extra["keq"])
    assert q_ratio == pytest.approx(keq_out, rel=0.15)


def test_p0_c1_c2_adiabatic_pfr_dynamic_profile_and_vdot():
    rxn = json.dumps([{"equation": "CO + H2O -> CO2 + H2", "A": 25.0, "Ea": 20000.0, "orders": {"CO": 1.0, "H2O": 0.5}}])
    d = _model("reactor_pfr", {"volume": _p(0.5, "m3"), "reaction_set": {"value": None, "unit": "", "text": rxn}}, T_in=600.0)
    _, run, st, bl = solve(d)
    assert run.converged, run.warnings
    prof = bl["2"].extra.get("profile")
    assert isinstance(prof, list) and len(prof) == 21
    # Coupled energy ODE: T increases monotonically along adiabatic exothermic PFR
    assert prof[-1]["T"] > prof[0]["T"] + 20.0
    assert prof[-1]["T"] == pytest.approx(float(st["11"].T), abs=25.0)


def test_p0_m1_cstr_pfr_negative_p_out_fails_cleanly():
    rxn = json.dumps([{"equation": "CO + H2O -> CO2 + H2", "A": 1.0, "Ea": 0.0}])
    d = _model("reactor_cstr", {"volume": _p(0.2, "m3"), "pressure_drop": _p(10e5, "Pa"), "reaction_set": {"value": None, "unit": "", "text": rxn}}, P_in=5e5)
    _, run, _, bl = solve(d)
    assert bl["2"].status == "failed"


def test_p1_m3_inert_component_missing_s0_does_not_fail():
    comps = _wgs_comps() + [{"id": "dibenzothiophene", "name": "dibenzothiophene", "cas": "132-65-0"}]
    feed = {"carbon_monoxide": 0.45, "water": 0.45, "carbon_dioxide": 0.0, "hydrogen": 0.0, "dibenzothiophene": 0.10}
    d = _model("reactor_conversion", {"reaction_set": {"value": None, "unit": "", "text": "CO + H2O -> CO2 + H2"}, "conversion": _p(0.5)}, comps=comps, feed_comp=feed)
    _, run, st, _ = solve(d)
    assert run.converged, run.warnings
    assert st["11"].composition["dibenzothiophene"] == pytest.approx(0.10, rel=1e-4)


def test_p1_m2_lhhw_reversible_and_ergun_pfr():
    rxn = json.dumps([{
        "equation": "CO + H2O -> CO2 + H2",
        "A": 500.0,
        "Ea": 15000.0,
        "reversible": True,
        "basis": "partial_pressure",
        "orders": {"CO": 1.0},
        "lhhw_terms": [{"component": "H2O", "A": 1e-6, "Ea": 0.0, "order": 1.0, "basis": "partial_pressure"}],
        "lhhw_exponent": 2.0,
    }])
    d = _model(
        "reactor_pfr",
        {"volume": _p(0.4, "m3"), "diameter": _p(0.5, "m"), "particle_diameter": _p(0.005, "m"), "reaction_set": {"value": None, "unit": "", "text": rxn}},
        T_in=650.0,
        P_in=10e5,
    )
    _, run, st, bl = solve(d)
    assert run.converged, run.warnings
    assert st["11"].P < 10e5  # Ergun pressure drop computed
    assert bl["2"].extra.get("catalyst_mass", 0.0) > 0.0


def test_p2_m4_m5_named_reaction_set_and_jacket_ua():
    sets = {"WGS-Set": "CO + H2O -> CO2 + H2"}
    d = _model(
        "reactor_conversion",
        {
            "reaction_set": {"value": None, "unit": "", "text": "WGS-Set"},
            "conversion": _p(0.6),
            "ua": _p(200.0, "W/K"),
            "jacket_temperature": _p(500.0, "K"),
        },
        reaction_sets=sets,
    )
    _, run, st, bl = solve(d)
    assert run.converged, run.warnings
    # Heat removed to 500 K jacket -> duty should be negative and less outlet T rise than purely adiabatic
    assert float(bl["2"].duty) < 0.0


def _custom_flowsheet(unit_op: str, params: dict, comps: list, in_streams: list[tuple[str, dict]], out_ports: list[str], T_ref=600.0, P_ref=5e5):
    blocks = [{"id": "2", "tag": "R-101", "unitOp": unit_op, "params": params}]
    streams = []
    for k, (port, spec) in enumerate(in_streams, start=10):
        bid = f"F{k}"
        blocks.append({"id": bid, "tag": bid, "unitOp": "source", "params": {}})
        streams.append({
            "id": f"s_{k}", "name": f"in_{port}", "role": "material",
            "from": {"block": bid, "port": "outlet"}, "to": {"block": "2", "port": port},
            "spec": {"temperature": _p(spec.get("T", T_ref), "K"), "pressure": _p(spec.get("P", P_ref), "Pa"), "molarFlow": _p(spec.get("flow", 2.0), "mol/s"), "composition": spec["composition"]},
        })
    for k, port in enumerate(out_ports, start=50):
        bid = f"P{k}"
        blocks.append({"id": bid, "tag": bid, "unitOp": "sink", "params": {}})
        streams.append({"id": f"out_{port}", "name": f"out_{port}", "role": "material", "from": {"block": "2", "port": port}, "to": {"block": bid, "port": "inlet"}})
    return {
        "format": "risol-model", "version": 2, "components": comps,
        "environment": {"propertyPackage": "Peng-Robinson"}, "blocks": blocks, "streams": streams,
    }


def test_p3_c3_five_refining_reactors():
    # 1. Hydrotreater (feed + hydrogen -> product + off_gas)
    ht_comps = [
        {"id": "dodecane", "name": "dodecane", "cas": "112-40-3"},
        {"id": "dibenzothiophene", "name": "dibenzothiophene", "cas": "132-65-0"},
        {"id": "hydrogen", "name": "hydrogen", "cas": "1333-74-0"},
        {"id": "hydrogen_sulfide", "name": "hydrogen sulfide", "cas": "7783-06-4"},
    ]
    d_ht = _custom_flowsheet(
        "hydrotreater",
        {"outlet_temperature": _p(623.15, "K"), "pressure": _p(45e5, "Pa")},
        ht_comps,
        [
            ("feed", {"T": 600.0, "P": 45e5, "flow": 1.5, "composition": {"dodecane": 0.9, "dibenzothiophene": 0.1, "hydrogen": 0.0, "hydrogen_sulfide": 0.0}}),
            ("hydrogen", {"T": 600.0, "P": 45e5, "flow": 1.0, "composition": {"dodecane": 0.0, "dibenzothiophene": 0.0, "hydrogen": 1.0, "hydrogen_sulfide": 0.0}}),
        ],
        ["product", "off_gas"],
    )
    _, r_ht, st_ht, bl_ht = solve(d_ht)
    assert r_ht.converged, r_ht.warnings
    assert float(bl_ht["2"].extra["conversion"]) > 0.5
    assert float(bl_ht["2"].extra["h2_consumption"]) > 0.0

    # 2. Hydrocracker (feed + hydrogen -> product)
    hc_comps = [
        {"id": "dodecane", "name": "dodecane", "cas": "112-40-3"},
        {"id": "heptane", "name": "heptane", "cas": "142-82-5"},
        {"id": "propane", "name": "propane", "cas": "74-98-6"},
        {"id": "hydrogen", "name": "hydrogen", "cas": "1333-74-0"},
    ]
    d_hc = _custom_flowsheet(
        "hydrocracker",
        {"outlet_temperature": _p(663.15, "K"), "pressure": _p(120e5, "Pa")},
        hc_comps,
        [
            ("feed", {"T": 650.0, "P": 120e5, "flow": 1.2, "composition": {"dodecane": 1.0, "heptane": 0.0, "propane": 0.0, "hydrogen": 0.0}}),
            ("hydrogen", {"T": 650.0, "P": 120e5, "flow": 2.0, "composition": {"dodecane": 0.0, "heptane": 0.0, "propane": 0.0, "hydrogen": 1.0}}),
        ],
        ["product"],
    )
    _, r_hc, st_hc, _ = solve(d_hc)
    assert r_hc.converged, r_hc.warnings
    assert st_hc["out_product"].composition["heptane"] > 0.0

    # 3. Catalytic reformer (feed -> hydrogen + reformate)
    ref_comps = [
        {"id": "cyclohexane", "name": "cyclohexane", "cas": "110-82-7"},
        {"id": "toluene", "name": "toluene", "cas": "108-88-3"},
        {"id": "hydrogen", "name": "hydrogen", "cas": "1333-74-0"},
    ]
    d_ref = _custom_flowsheet(
        "catalytic_reformer",
        {"outlet_temperature": _p(780.0, "K"), "pressure": _p(15e5, "Pa"), "octane_target": _p(99.0)},
        ref_comps,
        [("feed", {"T": 770.0, "P": 15e5, "flow": 2.0, "composition": {"cyclohexane": 0.8, "toluene": 0.2, "hydrogen": 0.0}})],
        ["hydrogen", "reformate"],
    )
    _, r_ref, st_ref, _ = solve(d_ref)
    assert r_ref.converged, r_ref.warnings
    assert st_ref["out_hydrogen"].composition["hydrogen"] > 0.9
    assert st_ref["out_reformate"].composition["toluene"] > 0.5

    # 4. Delayed coker (feed -> vapour + liquid)
    d_cok = _custom_flowsheet(
        "delayed_coker",
        {"furnace_outlet_temperature": _p(768.15, "K"), "drum_pressure": _p(2.5e5, "Pa"), "feed_ccr": _p(0.15)},
        [{"id": "dodecane", "name": "dodecane", "cas": "112-40-3"}, {"id": "propane", "name": "propane", "cas": "74-98-6"}],
        [("feed", {"T": 650.0, "P": 3e5, "flow": 2.0, "composition": {"dodecane": 0.9, "propane": 0.1}})],
        ["vapour", "liquid"],
    )
    _, r_cok, _, bl_cok = solve(d_cok)
    assert r_cok.converged, r_cok.warnings
    assert 0.20 < float(bl_cok["2"].extra["coke_yield"]) < 0.35

    # 5. Alkylation unit (olefin + isobutane -> alkylate)
    alk_comps = [
        {"id": "2_methylpropane", "name": "2-methylpropane", "cas": "75-28-5"},
        {"id": "224_trimethylpentane", "name": "2,2,4-trimethylpentane", "cas": "540-84-1"},
        {"id": "1_butene", "name": "1-butene", "cas": "106-98-9"},
    ]
    d_alk = _custom_flowsheet(
        "alkylation_unit",
        {"temperature": _p(281.15, "K"), "isobutane_to_olefin": _p(9.0), "acid_strength": _p(0.94)},
        alk_comps,
        [
            ("olefin", {"T": 281.15, "P": 5e5, "flow": 0.5, "composition": {"2_methylpropane": 0.0, "1_butene": 1.0, "224_trimethylpentane": 0.0}}),
            ("isobutane", {"T": 281.15, "P": 5e5, "flow": 4.5, "composition": {"2_methylpropane": 1.0, "1_butene": 0.0, "224_trimethylpentane": 0.0}}),
        ],
        ["alkylate"],
    )
    _, r_alk, st_alk, bl_alk = solve(d_alk)
    assert r_alk.converged, r_alk.warnings
    assert st_alk["out_alkylate"].composition["224_trimethylpentane"] > 0.08
    assert 93.0 <= float(bl_alk["2"].extra["ron"]) <= 99.0
