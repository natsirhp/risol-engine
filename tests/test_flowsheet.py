"""Whole flowsheets: the contract fixtures, balances, recycle convergence, determinism, scope."""
import json

import pytest

from risol import flowsheet
from helpers import FIXTURE, FIXTURE_HC, block, codes, feed_specs, load_fixture, model, solve, stream

HC = ("propane", "butane", "pentane")
Z = dict(propane=0.4, butane=0.35, pentane=0.25)


def H(st, sid):
    return st[sid].extra["enthalpy_flow"]


def test_hydrocarbon_fixture_splits_and_balances():
    eng, run, st, bl = solve(load_fixture(FIXTURE_HC))
    assert run.converged and not [w for w in run.warnings if w.severity == "error"]
    ids = sorted(st, key=int)
    feed, pumped, heated, vap, liq = (st[i] for i in ids)
    assert 0 < sum(1 for s in (vap, liq) if s.molar_flow > 0) and vap.molar_flow > 0 and liq.molar_flow > 0
    assert vap.molar_flow + liq.molar_flow == pytest.approx(feed.molar_flow, rel=1e-9)
    # energy: feed + pump work + heater duty = products
    pump, heater = bl["3"], bl["4"]  # fixture block ids: 2 feed, 3 pump, 4 heater, 5 flash, 6 and 7 products
    assert pump.power > 0 and heater.duty > 0
    assert H(st, ids[3]) + H(st, ids[4]) == pytest.approx(H(st, ids[0]) + pump.power + heater.duty, rel=1e-8)
    assert vap.composition["propane"] > feed.composition["propane"] > liq.composition["propane"]
    assert all(s.status in ("solved", "approximate") for s in st.values())


def test_polar_fixture_is_solved_but_flagged_as_approximate_for_the_package():
    _, run, st, bl = solve(load_fixture(FIXTURE))
    assert run.converged
    assert "W-RANGE" in codes(run)  # Peng-Robinson for water + ethanol: screening only
    assert all(s.status == "approximate" for s in st.values() if s.molar_flow)


def test_two_runs_give_identical_results():
    a = solve(load_fixture(FIXTURE_HC))
    b = solve(load_fixture(FIXTURE_HC))
    for sid in a[2]:
        assert a[2][sid].T == b[2][sid].T and a[2][sid].molar_flow == b[2][sid].molar_flow
    assert [e["type"] for e in a[0].ev.log] == [e["type"] for e in b[0].ev.log]


def test_events_are_in_order_and_complete():
    eng, run, st, bl = solve(load_fixture(FIXTURE_HC))
    types = [e["type"] for e in eng.ev.log]
    assert types[0] == "solve.started" and types[-1] == "solve.finished"
    started = [e["blockId"] for e in eng.ev.log if e["type"] == "solve.block.started"]
    finished = [e["blockId"] for e in eng.ev.log if e["type"] == "solve.block.finished"]
    assert started == finished and started[:4] == ["2", "3", "4", "5"] and sorted(started[4:]) == ["6", "7"]  # upstream first
    assert set(started) == set(bl)
    assert eng.ev.log[-1]["converged"] is True


def test_scope_block_solves_only_the_ancestors_of_the_target():
    eng, run, st, bl = solve(load_fixture(FIXTURE_HC), scope="block", target="4")
    done = {b for b, r in bl.items() if r.status in ("solved", "approximate")}
    assert done == {"2", "3", "4"}  # the heater and everything upstream of it; the flash and the products are not touched


def recycle_flowsheet(split_to_recycle=0.6, tol=None):
    """feed + recycle -> mixer -> heater -> flash; the flash's liquid is split, part of it goes back to the mixer."""
    blocks = [
        block("1", "source"),
        block("2", "mixer"),
        block("3", "heater", {"outlet_temperature": 320.0, "pressure_drop": 0.0}),
        block("4", "flash", {"pressure": 6e5, "duty": 0.0}),
        block("5", "splitter", {"split_fraction": split_to_recycle}),
        block("6", "recycle"),
        block("7", "sink"),
        block("8", "sink"),
    ]
    streams = [
        stream("1", ("1", "out"), ("2", "in1"), **feed_specs(T=290.0, P=1e6, mol=10.0, **Z)),
        stream("2", ("2", "out"), ("3", "in")),
        stream("3", ("3", "out"), ("4", "in")),
        stream("4", ("4", "vapour"), ("7", "in")),
        stream("5", ("4", "liquid"), ("5", "in")),
        stream("6", ("5", "out1"), ("6", "in")),
        stream("7", ("5", "out2"), ("8", "in")),
        stream("8", ("6", "out"), ("2", "in2")),
    ]
    m = model(blocks, streams, HC)
    if tol:
        m["solverOptions"] = {"tolerance": tol}
    return m


def test_recycle_loop_converges_and_closes_the_balance():
    eng, run, st, bl = solve(recycle_flowsheet())
    assert run.converged, [w.message for w in run.warnings]
    assert 2 <= run.iterations <= 40
    assert not any(w.code == "W-NOCONV" for w in run.warnings)
    # overall material balance: feed in = vapour product + liquid purge
    out = st["4"].molar_flow + st["7"].molar_flow
    assert out == pytest.approx(st["1"].molar_flow, rel=1e-5)
    for c in HC:
        c_in = st["1"].molar_flow * st["1"].composition[c]
        c_out = st["4"].molar_flow * st["4"].composition[c] + st["7"].molar_flow * st["7"].composition[c]
        assert c_out == pytest.approx(c_in, rel=1e-5, abs=1e-9)
    # the recycle stream equals what the splitter sends back
    assert st["8"].molar_flow == pytest.approx(st["6"].molar_flow, rel=1e-5)
    assert st["8"].molar_flow > 0
    # the mixer sees feed + recycle
    assert st["2"].molar_flow == pytest.approx(st["1"].molar_flow + st["8"].molar_flow, rel=1e-6)


def test_recycle_energy_balance_closes():
    _, run, st, bl = solve(recycle_flowsheet())
    q = bl["3"].duty
    assert H(st, "4") + H(st, "7") == pytest.approx(H(st, "1") + q, rel=1e-5)


def test_recycle_does_not_converge_in_one_iteration_and_says_so():
    _, run, st, bl = solve(recycle_flowsheet(), options={"maxIterations": 1})
    assert not run.converged and "W-NOCONV" in codes(run)
    assert any(r.status == "approximate" for r in bl.values())


def test_recycle_with_a_higher_fraction_needs_more_iterations_but_still_converges():
    _, a, _, _ = solve(recycle_flowsheet(0.3))
    _, b, st, _ = solve(recycle_flowsheet(0.9))
    assert a.converged and b.converged
    assert b.iterations >= a.iterations


def test_strongly_coupled_loop_is_accelerated():
    """With 90 % of the liquid recycled plain substitution needs dozens of passes; the secant (Broyden) update is far shorter."""
    _, run, _, _ = solve(recycle_flowsheet(0.9))
    assert run.iterations <= 15


def test_tarjan_finds_the_loop():
    comps = flowsheet.tarjan(["a", "b", "c", "d"], {"a": ["b"], "b": ["c"], "c": ["b", "d"], "d": []})
    assert sorted(map(sorted, comps)) == [["a"], ["b", "c"], ["d"]]


def test_a_stream_with_no_source_is_reported_not_crashed():
    d = load_fixture(FIXTURE_HC)
    d["streams"][0]["from"] = None
    _, run, st, bl = solve(d)
    assert "W-CONN" in codes(run)


def test_r23a_lone_stream_solves_as_flash():
    # D1: A lone material stream (no blocks, both ends free) with T, P, flow, and composition flashes directly.
    d = {
        "format": "risol-model",
        "version": 2,
        "components": [
            {"id": "methane", "name": "methane", "cas": "74-82-8"},
            {"id": "ethane", "name": "ethane", "cas": "74-84-0"},
        ],
        "environment": {"propertyPackage": "Peng-Robinson"},
        "blocks": [],
        "streams": [
            {
                "id": "1",
                "name": "1",
                "role": "material",
                "from": None,
                "to": None,
                "spec": {
                    "temperature": {"value": 303.15, "unit": "K", "siValue": 303.15},
                    "pressure": {"value": 1e6, "unit": "Pa", "siValue": 1e6},
                    "massFlow": {"value": 5000.0 / 3600.0, "unit": "kg/s", "siValue": 5000.0 / 3600.0},
                    "composition": {
                        "methane": {"value": 0.5, "unit": "-", "siValue": 0.5},
                        "ethane": {"value": 0.5, "unit": "-", "siValue": 0.5},
                    },
                    "basis": "mole",
                },
            }
        ],
    }
    _, run, st, bl = solve(d)
    assert run.converged, run.warnings
    assert not bl
    assert st["1"].T == pytest.approx(303.15, abs=1e-4)
    assert st["1"].P == pytest.approx(1e6, rel=1e-6)
    assert st["1"].mass_flow == pytest.approx(5000.0 / 3600.0, rel=1e-4)
    assert st["1"].vapour_fraction == pytest.approx(1.0, abs=1e-6)


def test_r23a_free_upstream_and_downstream_ends_act_as_feed_and_product():
    # D1: Feed stream (from=None -> compressor) + product stream (compressor -> to=None) solve without Source/Sink blocks.
    d = {
        "format": "risol-model",
        "version": 2,
        "components": [
            {"id": "methane", "name": "methane", "cas": "74-82-8"},
            {"id": "ethane", "name": "ethane", "cas": "74-84-0"},
        ],
        "environment": {"propertyPackage": "Peng-Robinson"},
        "blocks": [
            {
                "id": "K1",
                "tag": "K-101",
                "unitOp": "compressor",
                "params": {
                    "outlet_pressure": {"value": 3e6, "unit": "Pa", "siValue": 3e6, "state": "user_specified"},
                    "isentropic_efficiency": {"value": 0.75, "unit": "-", "siValue": 0.75, "state": "user_specified"},
                },
                "ports": [
                    {"id": "inlet", "direction": "inlet", "kind": "material", "role": "feed", "multi": False, "required": True},
                    {"id": "outlet", "direction": "outlet", "kind": "material", "role": "product", "multi": False, "required": True},
                ],
            }
        ],
        "streams": [
            {
                "id": "S1",
                "name": "1",
                "role": "material",
                "from": None,
                "to": {"block": "K1", "port": "inlet"},
                "spec": {
                    "temperature": {"value": 303.15, "unit": "K", "siValue": 303.15},
                    "pressure": {"value": 1e6, "unit": "Pa", "siValue": 1e6},
                    "massFlow": {"value": 5000.0 / 3600.0, "unit": "kg/s", "siValue": 5000.0 / 3600.0},
                    "composition": {
                        "methane": {"value": 0.5, "unit": "-", "siValue": 0.5},
                        "ethane": {"value": 0.5, "unit": "-", "siValue": 0.5},
                    },
                    "basis": "mole",
                },
            },
            {
                "id": "S2",
                "name": "2",
                "role": "material",
                "from": {"block": "K1", "port": "outlet"},
                "to": None,
                "spec": {},
            },
        ],
    }
    _, run, st, bl = solve(d)
    assert run.converged, run.warnings
    assert st["S2"].T - 273.15 == pytest.approx(117.46, abs=0.2)
    assert bl["K1"].power / 1000.0 == pytest.approx(233.97, abs=0.5)


def test_r23d_compressor_outlet_p_on_outlet_stream_and_heater_sync():
    # D9: Setting outlet pressure (30 bar(a)) ONLY on the outlet stream (empty on block) solves K-101 identically.
    d = {
        "format": "risol-model",
        "version": 2,
        "components": [
            {"id": "methane", "name": "methane", "cas": "74-82-8"},
            {"id": "ethane", "name": "ethane", "cas": "74-84-0"},
        ],
        "environment": {"propertyPackage": "Peng-Robinson"},
        "blocks": [
            {
                "id": "K1",
                "tag": "K-101",
                "unitOp": "compressor",
                "params": {
                    "outlet_pressure": {"value": None, "unit": "Pa", "siValue": None, "state": "empty"},
                    "isentropic_efficiency": {"value": 0.75, "unit": "-", "siValue": 0.75, "state": "user_specified"},
                },
                "ports": [
                    {"id": "inlet", "direction": "inlet", "kind": "material", "role": "feed", "multi": False, "required": True},
                    {"id": "outlet", "direction": "outlet", "kind": "material", "role": "product", "multi": False, "required": True},
                ],
            }
        ],
        "streams": [
            {
                "id": "S1",
                "name": "1",
                "role": "material",
                "from": None,
                "to": {"block": "K1", "port": "inlet"},
                "spec": {
                    "temperature": {"value": 303.15, "unit": "K", "siValue": 303.15},
                    "pressure": {"value": 1e6, "unit": "Pa", "siValue": 1e6},
                    "massFlow": {"value": 5000.0 / 3600.0, "unit": "kg/s", "siValue": 5000.0 / 3600.0},
                    "composition": {
                        "methane": {"value": 0.5, "unit": "-", "siValue": 0.5},
                        "ethane": {"value": 0.5, "unit": "-", "siValue": 0.5},
                    },
                    "basis": "mole",
                },
            },
            {
                "id": "S2",
                "name": "2",
                "role": "material",
                "from": {"block": "K1", "port": "outlet"},
                "to": None,
                "spec": {
                    "pressure": {"value": 3e6, "unit": "Pa", "siValue": 3e6},
                },
            },
        ],
    }
    _, run, st, bl = solve(d)
    assert run.converged, run.warnings
    assert st["S2"].T - 273.15 == pytest.approx(117.5, abs=0.2)
    assert bl["K1"].power / 1000.0 == pytest.approx(234.0, abs=0.5)
    assert bl["K1"].extra["pressure_ratio"] == pytest.approx(3.0, abs=1e-6)

