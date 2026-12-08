"""End-to-end verification tests for P5 and P6 capabilities."""
from __future__ import annotations

import numpy as np

from risol import analyses, contract, reactive, simdata, thermo_pkg
from tests.helpers import block, feed_specs, model, solve, stream


def test_p5_naoh_caustic_shifts_sour_water_ph_and_retains_h2s():
    comps = [simdata.find_component(c) for c in ("water", "ammonia", "h2s", "sodium_hydroxide")]
    pkg = reactive.SourWaterPackage(comps)
    x_no_caustic = np.array([0.96, 0.01, 0.03, 0.0])
    sp0 = pkg.liquid_speciation(310.0, x_no_caustic)
    x_caustic = np.array([0.93, 0.01, 0.03, 0.03])
    sp1 = pkg.liquid_speciation(310.0, x_caustic)
    assert sp0 is not None and sp1 is not None
    assert sp1["pH"] > sp0["pH"] + 1.0
    assert sp1["species_molality"].get("Na+", 0.0) > 1.0
    assert sp1["species_molality"].get("S--", 0.0) > sp0["species_molality"].get("S--", 0.0)


def test_p5_pumparound_draw_return_stage_keys_and_monitor_specs():
    b_src = block("src", "source")
    b_col = block("col", "column", {}, tag="T-101")
    b_col["column"] = {
        "stages": 16,
        "condenser": "total",
        "reboiler": True,
        "pressure": {"condenser": 1.6e6, "stage_drop": 1000.0},
        "feeds": [{"stage": 8}],
        "specs": [
            {"kind": "overhead_purity", "component": "propane", "basis": "mass", "value": 0.90},
            {"kind": "bottoms_purity", "component": "n-butane", "basis": "mass", "value": 0.90},
            {"kind": "top_temperature", "value": 250.0, "active": False, "op": "<"},
        ],
        "pumparounds": [{"draw_stage": 6, "return_stage": 3, "rate": 20.0, "temperature": 310.0}],
    }
    snk_o = block("snko", "sink")
    snk_b = block("snkb", "sink")
    s_f = stream("sf", ("src", "outlet"), ("col", "feed"), **feed_specs(T=330.0, P=1.7e6, mol=100.0, propane=0.5, **{"n-butane": 0.5}))
    s_o = stream("so", ("col", "overhead"), ("snko", "inlet"))
    s_b = stream("sb", ("col", "bottoms"), ("snkb", "inlet"))
    _, run, st, _ = solve(model([b_src, b_col, snk_o, snk_b], [s_f, s_o, s_b], ["propane", "n-butane"]))
    assert run.converged, run.warnings
    mw = np.array([simdata.find_component("propane").mw, simdata.find_component("n-butane").mw])
    n_o = np.array([st["so"].composition["propane"], st["so"].composition["n-butane"]])
    wt_c3 = float((n_o * mw)[0] / (n_o * mw).sum())
    assert abs(wt_c3 - 0.90) < 1e-3
    assert any(w.code == "W-MONITOR" for w in run.warnings)


def test_p5_partial_condenser_sws_overhead_purity_converges():
    b_src = block("src", "source")
    b_col = block("col", "column", {}, tag="T-SWS")
    b_col["column"] = {
        "stages": 10,
        "condenser": "partial",
        "reboiler": True,
        "pressure": {"condenser": 2.0e5},
        "feeds": [{"stage": 2}],
        "specs": [
            {"kind": "overhead_purity", "component": "water", "value": 0.25},
            {"kind": "reboiler_duty", "value": 4.5e5},
        ],
    }
    snk_o = block("snko", "sink")
    snk_b = block("snkb", "sink")
    s_f = stream("sf", ("src", "outlet"), ("col", "feed"), **feed_specs(T=360.0, P=2.5e5, mol=100.0, water=0.88, ammonia=0.06, h2s=0.06))
    s_o = stream("so", ("col", "overhead"), ("snko", "inlet"))
    s_b = stream("sb", ("col", "bottoms"), ("snkb", "inlet"))
    _, run, st, _ = solve(
        model([b_src, b_col, snk_o, snk_b], [s_f, s_o, s_b], ["water", "ammonia", "h2s"]),
        package="Sour Water (NH3-H2S-H2O)",
    )
    assert run.converged, run.warnings
    assert abs(st["so"].composition["water"] - 0.25) < 5e-3


def test_p5_heat_exchanger_vapour_fraction_specs():
    b_h = block("sh", "source")
    b_c = block("sc", "source")
    b_hx = block(
        "hx", "heat_exchanger_2side",
        {"cold_vapour_fraction": (0.4, "-", True)},
        ports=[("hot_in", "in"), ("cold_in", "in"), ("hot_out", "out"), ("cold_out", "out")],
    )
    snk_h = block("oh", "sink")
    snk_c = block("oc", "sink")
    sh_in = stream("s1", ("sh", "outlet"), ("hx", "hot_in"), **feed_specs(T=420.0, P=5e5, mol=40.0, water=1.0))
    sc_in = stream("s2", ("sc", "outlet"), ("hx", "cold_in"), **feed_specs(T=280.0, P=5e5, mol=10.0, propane=0.5, **{"n-butane": 0.5}))
    sh_out = stream("s3", ("hx", "hot_out"), ("oh", "inlet"))
    sc_out = stream("s4", ("hx", "cold_out"), ("oc", "inlet"))
    _, run, st, _ = solve(model([b_h, b_c, b_hx, snk_h, snk_c], [sh_in, sc_in, sh_out, sc_out], ["water", "propane", "n-butane"]))
    assert run.converged, run.warnings
    assert abs(st["s4"].vapour_fraction - 0.4) < 1e-3


def test_p6_three_phase_vlle_splits_aqueous_and_hydrocarbon_liquids():
    comps = [simdata.find_component(c) for c in ("methane", "propane", "n-hexane", "water")]
    pkg = thermo_pkg.PropertyPackage(comps, "Peng-Robinson")
    fl = pkg.flash_tp_vlle(295.0, 2.0e6, np.array([0.2, 0.2, 0.3, 0.3]))
    assert fl.phases == "three-phase"
    assert fl.x is not None and fl.x2 is not None
    assert (fl.LF2 or 0.0) > 0.05
    assert (fl.rho_heavy_liquid or 0.0) > (fl.rho_liquid or 0.0)
    assert float(fl.x2[3]) > 0.85
    assert float(fl.x[2]) > 0.35


def test_p6_rate_based_column_and_hydraulics():
    b_src = block("src", "source")
    b_col = block("col", "column", {}, tag="T-RATE")
    b_col["column"] = {
        "stages": 12,
        "condenser": "total",
        "reboiler": True,
        "pressure": {"condenser": 1.6e6},
        "feeds": [{"stage": 6}],
        "specs": [{"kind": "reflux_ratio", "value": 2.0}, {"kind": "distillate_rate", "value": 50.0}],
        "model_type": "rate_based",
        "internals": {"type": "sieve_tray", "diameter": 0.9, "tray_spacing": 0.6, "system_factor": 1.0},
    }
    snk_o = block("snko", "sink")
    snk_b = block("snkb", "sink")
    s_f = stream("sf", ("src", "outlet"), ("col", "feed"), **feed_specs(T=330.0, P=1.7e6, mol=100.0, propane=0.5, **{"n-butane": 0.5}))
    s_o = stream("so", ("col", "overhead"), ("snko", "inlet"))
    s_b = stream("sb", ("col", "bottoms"), ("snkb", "inlet"))
    _, run, _, bl = solve(model([b_src, b_col, snk_o, snk_b], [s_f, s_o, s_b], ["propane", "n-butane"]))
    assert run.converged, run.warnings
    col_res = bl["col"]
    assert col_res.extra.get("model_type") == "rate_based"
    assert col_res.extra.get("max_flooding_pct", 0.0) > 0.0
    stages = col_res.stages or []
    assert any(st["efficiency"] < 0.99 for st in stages[1:-1])
    assert any(st.get("flooding_pct", 0.0) > 0.0 for st in stages[1:-1])


def test_p6_hydrate_curve_rvp_tvp_boiling_and_co2_freeze_out():
    m = contract.parse_model(model(
        [block("src", "source"), block("snk", "sink")],
        [stream("s1", ("src", "outlet"), ("snk", "inlet"), **feed_specs(T=260.0, P=3.0e6, mol=50.0, methane=0.80, propane=0.05, co2=0.05, water=0.10))],
        ["methane", "propane", "co2", "water"],
    ))
    res = analyses.analyze_stream(m, "s1", kind="all", p_min=5.0e5, p_max=6.0e6, points=6)
    hyd = res["phase_envelope"]["hydrate_curve"]
    assert hyd["status"] == "computed"
    pts = hyd["points"]
    assert len(pts) >= 4
    assert 250.0 < pts[0]["T"] < pts[-1]["T"] < 305.0
    fa = res["flow_assurance"]
    assert fa["co2_freeze_out"]["present"] is True
    assert 140.0 < fa["co2_freeze_out"]["freeze_out_T_K"] <= 216.58
    assert isinstance(fa["boiling_curve_1atm"], list)
