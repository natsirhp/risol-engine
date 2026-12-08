"""Two-sided heat exchanger (E3-3): the lean / rich exchanger of an amine loop and any process-process exchanger."""
import copy

import pytest

from risol import contract

from helpers import block, codes, feed_specs, model, solve, stream

HOT_PORTS = [("hot_in", "in"), ("hot_out", "out"), ("cold_in", "in"), ("cold_out", "out")]


def exchanger(params, hot=dict(T=370.0, P=5e5, mol=10.0, water=1.0), cold=dict(T=300.0, P=5e5, mol=8.0, water=1.0), comps=("water",)):
    return model(
        [block("1", "source"), block("2", "source"), block("3", "heat_exchanger", params, ports=HOT_PORTS), block("4", "sink"), block("5", "sink")],
        [
            stream("1", ("1", "out"), ("3", "hot_in"), "hot in", **feed_specs(**hot)),
            stream("2", ("2", "out"), ("3", "cold_in"), "cold in", **feed_specs(**cold)),
            stream("3", ("3", "hot_out"), ("4", "in"), "hot out"),
            stream("4", ("3", "cold_out"), ("5", "in"), "cold out"),
        ],
        comps,
    )


def run(params, **kw):
    return solve(exchanger(params, **kw))[1:]


def test_cold_outlet_temperature_closes_both_energy_balances():
    r, st, bl = run({"cold_outlet_temperature": 340.0})
    assert r.converged, [w.message for w in r.warnings]
    assert st["4"].T == pytest.approx(340.0, abs=1e-6) and 300.0 < st["3"].T < 370.0
    b = bl["3"]
    assert b.duty > 0 and b.extra["cold_duty"] == pytest.approx(b.duty) and b.extra["hot_duty"] == pytest.approx(-b.duty)
    assert b.extra["hot_outlet_temperature"] == pytest.approx(st["3"].T) and b.extra["cold_outlet_temperature"] == pytest.approx(340.0)
    # liquid water has an almost constant heat capacity: hot side loses what the cold side gains, 8 * dT_cold = 10 * dT_hot to a few %
    assert 8.0 * (340.0 - 300.0) == pytest.approx(10.0 * (370.0 - st["3"].T), rel=0.03)
    # material balance
    assert st["3"].molar_flow == pytest.approx(10.0) and st["4"].molar_flow == pytest.approx(8.0)


def test_the_four_thermal_specifications_describe_the_same_exchanger():
    _, st, bl = run({"cold_outlet_temperature": 340.0})
    q, ua, app = bl["3"].duty, bl["3"].extra["ua"], bl["3"].extra["approach"]
    assert ua > 0 and bl["3"].extra["min_approach"] > 0
    for spec in ({"duty": q}, {"approach": app}, {"ua": ua}):
        r, s2, b2 = run(spec)
        assert r.converged, (spec, [w.message for w in r.warnings])
        assert b2["3"].duty == pytest.approx(q, rel=1e-6)
        assert s2["4"].T == pytest.approx(340.0, abs=1e-4) and s2["3"].T == pytest.approx(st["3"].T, abs=1e-4)
    # UA from the integral against the log-mean estimate with constant heat capacities
    assert ua == pytest.approx(q / bl["3"].extra["lmtd"], rel=0.03)


def test_pressure_drops_and_outlet_pressures():
    r, st, bl = run({"cold_outlet_temperature": 330.0, "hot_pressure_drop": 0.5e5, "cold_pressure_drop": 1.0e5})
    assert r.converged and st["3"].P == pytest.approx(4.5e5) and st["4"].P == pytest.approx(4.0e5)


def test_an_impossible_duty_is_a_temperature_cross_not_a_result():
    r, st, bl = run({"cold_outlet_temperature": 369.0})  # needs more than the counter-current limit with 8 vs 10 mol/s? the cold side is the smaller flow
    # 8 mol/s can reach almost 370 K with the hotter stream at 10 mol/s: allowed; ask for more than the hot stream can give instead
    r, st, bl = run({"cold_outlet_temperature": 371.0})
    assert not r.converged and bl["3"].status == "failed" and any("cross" in m or "not" in m for m in bl["3"].messages)
    r, st, bl = run({"cold_outlet_temperature": 330.0}, hot=dict(T=370.0, P=5e5, mol=2.0, water=1.0))
    assert not r.converged and any("temperature cross" in m for m in bl["3"].messages)
    r, st, bl = run({"approach": -5.0})
    assert not r.converged and bl["3"].status == "failed"


def test_specification_checks():
    r, st, bl = run({})
    assert not r.converged and "W-MISSPEC" in codes(r)
    r, st, bl = run({"duty": 1e5, "approach": 10.0})
    assert not r.converged and "W-OVERSPEC" in codes(r)
    r, st, bl = run({"duty": 1e5}, hot=dict(T=290.0, P=5e5, mol=10.0, water=1.0))
    assert not r.converged and any("not hotter" in m for m in bl["3"].messages)


def test_a_boiling_cold_side_is_handled_with_phase_change():
    # propane / butane at 10 bar heated from a liquid at 300 K to a vapour at 385 K by hot liquid decane
    comps = ("propane", "n-butane", "n-decane")
    hot = dict(T=480.0, P=5e5, mol=20.0, **{"n-decane": 1.0})
    cold = dict(T=300.0, P=1e6, mol=5.0, propane=0.5, **{"n-butane": 0.5})
    r, st, bl = run({"cold_outlet_temperature": 385.0}, hot=hot, cold=cold, comps=comps)
    assert r.converged, [w.message for w in r.warnings]
    assert st["4"].vapour_fraction == pytest.approx(1.0) and bl["3"].extra["min_approach"] > 0
    assert bl["3"].duty > 5.0 * 15000.0  # more than the sensible heat of the liquid alone: it includes the latent heat
    # the integral UA with a phase change differs from the log-mean estimate
    assert bl["3"].extra["ua"] > 0 and bl["3"].extra["ua"] != pytest.approx(bl["3"].duty / bl["3"].extra["lmtd"], rel=0.01)


def test_extra_results_have_units_in_the_v2_shape():
    ua = contract.extra_value("ua", 1500.0)
    assert ua["unit"] == "W/K" and ua["siValue"] == 1500.0
    assert contract.extra_value("lmtd", 12.0)["unit"].startswith("Δ")
    assert contract.extra_value("hot_outlet_temperature", 350.0)["unit"] == "K"
    # the v1 block results carry the plain numbers
    r, st, bl = run({"cold_outlet_temperature": 340.0})
    assert bl["3"].extra["ua"] > 0
