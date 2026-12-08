"""R16 equipment block tests: expander, multistage compressor, air cooler, component splitter,
3-phase separator (with declared VLLE limit), multi-stream exchanger, makeup/blowdown,
pipe segment (Darcy-Weisbach), control valve (IEC 60534), orifice meter (ISO 5167), saturator.
"""
from __future__ import annotations

from helpers import block, feed_specs, model, solve, stream


def test_r16_expander_and_multistage_compressor():
    b_src = block("src", "source")
    b_exp = block("exp", "expander", {"outlet_pressure": (1.0e6, "Pa", True), "isentropic_efficiency": (0.8, "-", True)}, tag="EXP-1")
    b_cmp = block("comp", "compressor_multistage", {"stages": (2, "-", True), "outlet_pressure": (4.0e6, "Pa", True), "interstage_temperature": (310.0, "K", True)}, tag="K-1")
    b_snk = block("snk", "sink")
    s1 = stream("s1", ("src", "outlet"), ("exp", "inlet"), **feed_specs(T=350.0, P=3.0e6, mol=100.0, methane=0.8, ethane=0.2))
    s2 = stream("s2", ("exp", "outlet"), ("comp", "inlet"))
    s3 = stream("s3", ("comp", "outlet"), ("snk", "inlet"))
    _, run, st, bl = solve(model([b_src, b_exp, b_cmp, b_snk], [s1, s2, s3], ["methane", "ethane"]))
    assert run.converged, [w.message for w in run.warnings]
    assert bl["exp"].power < 0
    assert bl["exp"].extra["outlet_temperature"] < 350.0
    assert bl["comp"].power > 0
    assert bl["comp"].extra["intercooler_duty"] > 0
    assert abs(st["s3"].P - 4.0e6) < 1.0


def test_r16_pipe_control_valve_and_orifice():
    b_src = block("src", "source")
    b_pipe = block("pipe", "pipe_segment", {"length": (200.0, "m", True), "diameter": (0.1, "m", True)}, tag="P-1")
    b_fcv = block("fcv", "control_valve", {"pressure_drop": (2.0e5, "Pa", True)}, tag="FCV-1")
    b_fe = block("fe", "flow_meter_orifice", {"beta_ratio": (0.5, "-", True), "diameter": (0.1, "m", True)}, tag="FE-1")
    b_snk = block("snk", "sink")
    s1 = stream("s1", ("src", "outlet"), ("pipe", "inlet"), **feed_specs(T=300.0, P=2.0e6, mol=100.0, propane=0.5, butane=0.5))
    s2 = stream("s2", ("pipe", "outlet"), ("fcv", "inlet"))
    s3 = stream("s3", ("fcv", "outlet"), ("fe", "inlet"))
    s4 = stream("s4", ("fe", "outlet"), ("snk", "inlet"))
    _, run, st, bl = solve(model([b_src, b_pipe, b_fcv, b_fe, b_snk], [s1, s2, s3, s4], ["propane", "butane"]))
    assert run.converged, [w.message for w in run.warnings]
    assert bl["pipe"].extra["pressure_drop"] > 0
    assert bl["fcv"].extra["cv"] > 0
    assert bl["fe"].extra["pressure_drop"] > 0
    assert st["s4"].P < st["s3"].P < st["s2"].P < st["s1"].P


def test_r16_air_cooler_component_splitter_and_3phase_sep():
    b_src = block("src", "source")
    b_ac = block("ac", "air_cooler", {"outlet_temperature": (295.0, "K", True), "air_temperature": (290.0, "K", True), "fan_power": (5000.0, "W", True)}, tag="AC-1")
    b_sep = block("sep3", "separator_3phase", {"pressure_drop": (0.0, "Pa", True)}, tag="V-3PH")
    b_cs = block("cs", "component_splitter", {"recovery": (0.8, "-", True)}, tag="CS-1")
    snk_l = block("snkl", "sink")
    snk_h = block("snkh", "sink")
    snk_a = block("snka", "sink")
    snk_b = block("snkb", "sink")
    s1 = stream("s1", ("src", "outlet"), ("ac", "inlet"), **feed_specs(T=330.0, P=2.5e6, mol=100.0, methane=0.6, propane=0.25, water=0.15))
    s2 = stream("s2", ("ac", "outlet"), ("sep3", "inlet.1"))
    sv = stream("sv", ("sep3", "vapour"), ("cs", "inlet"))
    sl = stream("sl", ("sep3", "light_liquid"), ("snkl", "inlet"))
    sh = stream("sh", ("sep3", "heavy_liquid"), ("snkh", "inlet"))
    sa = stream("sa", ("cs", "outlet_a"), ("snka", "inlet"))
    sb = stream("sb", ("cs", "outlet_b"), ("snkb", "inlet"))
    _, run, st, bl = solve(model([b_src, b_ac, b_sep, b_cs, snk_l, snk_h, snk_a, snk_b], [s1, s2, sv, sl, sh, sa, sb], ["methane", "propane", "water"]))
    assert run.converged
    assert bl["ac"].extra["approach"] == 5.0
    assert bl["ac"].power == 5000.0
    # P6: 3-phase VLLE solves without W-LIMIT and separates aqueous heavy liquid vs hydrocarbon light liquid
    assert not any(w.code == "W-LIMIT" for w in run.warnings)
    assert st["sh"].molar_flow > 0.0
    assert st["sh"].composition.get("water", 0.0) > 0.9
    assert abs(st["sa"].molar_flow / max(st["sv"].molar_flow, 1e-9) - 0.8) < 1e-6


def test_r16_multi_exchanger_makeup_and_saturator():
    b1 = block("src1", "source")
    b2 = block("src2", "source")
    b_hx = block("hx", "heat_exchanger_multi", {"side_1_outlet_temperature": (350.0, "K", True)}, tag="HX-M")
    b_mu = block("src_mu", "source")
    b_mb = block("mb", "makeup_blowdown", {"blowdown_fraction": (0.1, "-", True)}, tag="MB-1")
    b_liq = block("src_l", "source")
    b_sat = block("sat", "saturator", {"outlet_temperature": (310.0, "K", True)}, tag="SAT-1")
    snk2 = block("snk2", "sink")
    snkb = block("snkb", "sink")
    snkg = block("snkg", "sink")
    snkl = block("snkl", "sink")
    s1 = stream("s1", ("src1", "outlet"), ("hx", "side_1_in"), **feed_specs(T=400.0, P=5.0e5, mol=40.0, propane=1.0))
    s2 = stream("s2", ("src2", "outlet"), ("hx", "side_2_in"), **feed_specs(T=300.0, P=5.0e5, mol=40.0, butane=0.6, pentane=0.4))
    so1 = stream("so1", ("hx", "side_1_out"), ("mb", "process_in"))
    so2 = stream("so2", ("hx", "side_2_out"), ("snk2", "inlet"))
    smu = stream("smu", ("src_mu", "outlet"), ("mb", "makeup_in"), **feed_specs(T=300.0, P=5.0e5, mol=10.0, pentane=1.0))
    spo = stream("spo", ("mb", "process_out"), ("sat", "gas_in"))
    sbo = stream("sbo", ("mb", "blowdown_out"), ("snkb", "inlet"))
    sliq = stream("sliq", ("src_l", "outlet"), ("sat", "liquid_in"), **feed_specs(T=300.0, P=5.0e5, mol=5.0, pentane=1.0))
    sgo = stream("sgo", ("sat", "gas_out"), ("snkg", "inlet"))
    slo = stream("slo", ("sat", "liquid_out"), ("snkl", "inlet"))
    _, run, st, _ = solve(model(
        [b1, b2, b_hx, b_mu, b_mb, b_liq, b_sat, snk2, snkb, snkg, snkl],
        [s1, s2, so1, so2, smu, spo, sbo, sliq, sgo, slo],
        ["propane", "butane", "pentane"],
    ))
    assert run.converged, [w.message for w in run.warnings]
    assert st["so2"].T > 300.0
    assert abs(st["sbo"].molar_flow - 5.0) < 1e-6
    assert abs(st["sgo"].molar_flow + st["slo"].molar_flow - (st["spo"].molar_flow + 5.0)) < 1e-6
