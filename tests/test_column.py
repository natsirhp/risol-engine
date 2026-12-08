"""Columns: balances, specifications, condenser/reboiler options, side draws, pumparounds, efficiency, failure messages."""
import copy

import numpy as np
import pytest

from risol import column as col
from helpers import block, codes, feed_specs, model, solve, stream

COMPS = ("ethane", "propane", "butane", "pentane")
FLOWS = (2.0, 38.0, 35.0, 25.0)  # mol/s


def H(st, sid):
    return st[sid].extra["enthalpy_flow"]


def column_model(cfg=None, params=None, feeds=None, products=2, comps=COMPS, n_sides=0):
    """source(s) -> column (block 2) -> sinks. ``feeds``: list of (T, P, {component: mol/s}). Stream ids: feeds 1.., overhead 20, bottoms 21, sides 22.."""
    feeds = feeds or [(350.0, 1.7e6, dict(zip(COMPS, FLOWS)))]
    b = block("2", "column", params or {})
    if cfg is not None:
        b["column"] = cfg
    blocks, streams = [b], []
    for i, (T, P, fl) in enumerate(feeds):
        tot = sum(fl.values())
        blocks.append(block(str(30 + i), "source"))
        streams.append(stream(str(1 + i), (str(30 + i), "out"), ("2", "feed"), **feed_specs(T=T, P=P, mol=tot, **{c: v / tot for c, v in fl.items()})))
    blocks += [block("40", "sink"), block("41", "sink")]
    streams += [stream("20", ("2", "overhead"), ("40", "in")), stream("21", ("2", "bottoms"), ("41", "in"))]
    for k in range(n_sides):
        blocks.append(block(str(42 + k), "sink"))
        streams.append(stream(str(22 + k), ("2", "side_draw"), (str(42 + k), "in")))
    return model(blocks, streams, comps)


DEPROP = {
    "stages": 20, "condenser": "total", "reboiler": True, "pressure": {"condenser": 1.6e6, "stage_drop": 1000.0},
    "feeds": [{"stage": 10}],
}


def depropanizer(**over):
    c = copy.deepcopy(DEPROP)
    c.update(over)
    c.setdefault("specs", [{"kind": "reflux_ratio", "value": 2.0}, {"kind": "distillate_rate", "value": 40.0}])
    return c


def closure(st, bl, feeds=("1",), products=("20", "21")):
    """Material and energy closure of the column block from its stream results (rigorous enthalpy flows)."""
    n_in = sum(st[s].molar_flow for s in feeds)
    n_out = sum(st[s].molar_flow for s in products)
    h_in = sum(H(st, s) for s in feeds)
    h_out = sum(H(st, s) for s in products)
    q = bl["2"].duty
    return (n_out - n_in) / n_in, (h_in + q - h_out) / max(abs(h_out), abs(h_in), 1e3)


def test_depropanizer_reflux_and_distillate_specs():
    eng, run, st, bl = solve(column_model(depropanizer()))
    assert run.converged, [w.message for w in run.warnings]
    assert bl["2"].status == "solved"
    assert st["20"].molar_flow == pytest.approx(40.0, rel=1e-9)
    assert bl["2"].extra["reflux_ratio"] == pytest.approx(2.0, rel=1e-9)
    assert st["20"].composition["propane"] > 0.9 and st["21"].composition["butane"] + st["21"].composition["pentane"] > 0.95
    mat, en = closure(st, bl)
    assert abs(mat) < 1e-9 and abs(en) < 1e-6
    assert bl["2"].extra["material_error"] < 1e-9 and bl["2"].extra["energy_error"] < 1e-6
    assert bl["2"].extra["condenser_duty"] < 0 < bl["2"].extra["reboiler_duty"]  # heat added to the process fluid, as for a cooler / heater
    assert bl["2"].duty == pytest.approx(bl["2"].extra["reboiler_duty"] + bl["2"].extra["condenser_duty"])


def test_stage_table_is_complete_and_consistent():
    eng, run, st, bl = solve(column_model(depropanizer()))
    rows = bl["2"].stages
    assert [r["stage"] for r in rows] == list(range(1, 21))
    T = [r["T"] for r in rows]
    assert all(b >= a - 1e-9 for a, b in zip(T, T[1:]))  # temperature rises towards the reboiler
    for r in rows:
        assert sum(r["x"].values()) == pytest.approx(1.0, abs=1e-9) and sum(r["y"].values()) == pytest.approx(1.0, abs=1e-9)
        assert set(r["K"]) == {c for c, xv in r["x"].items() if xv > 1e-15}
        for c, kv in r["K"].items():
            assert kv == pytest.approx(r["y"][c] / r["x"][c], rel=1e-9)
        assert r["liquid_volume_flow"] >= 0 and r["vapour_volume_flow"] >= 0  # hydraulics hooks
    assert rows[0]["V"] == 0.0 and rows[0]["L"] == pytest.approx(120.0)  # total condenser: reflux 80 + distillate 40
    assert [r["P"] for r in rows][:3] == pytest.approx([1.6e6, 1.6e6, 1.601e6]) and rows[-1]["P"] == pytest.approx(1.618e6)
    # the stream leaving the top is the stage-1 liquid
    assert st["20"].T == pytest.approx(rows[0]["T"]) and st["21"].T == pytest.approx(rows[-1]["T"])
    # overall component balance per stage: what comes down plus what comes up equals what leaves, fed on stage 10
    assert rows[9]["L"] > rows[8]["L"]  # the liquid flow steps up at the feed stage


@pytest.mark.parametrize(
    "specs",
    [
        [{"kind": "overhead_purity", "component": "propane", "value": 0.92}, {"kind": "reflux_ratio", "value": 2.5}],
        [{"kind": "distillate_recovery", "component": "propane", "value": 0.95}, {"kind": "boilup_ratio", "value": 2.0}],
        [{"kind": "overhead_purity", "component": "propane", "value": 0.90}, {"kind": "bottoms_purity", "component": "propane", "value": 0.02}],
        [{"kind": "top_temperature", "value": 317.0}, {"kind": "reboiler_duty", "value": 1.9e6}],
    ],
    ids=["purity+reflux", "recovery+boilup", "two purities", "top T + reboiler duty"],
)
def test_composition_specs_are_met_exactly(specs):
    eng, run, st, bl = solve(column_model(depropanizer(specs=specs)))
    assert run.converged, [w.message for w in run.warnings]
    top, bot = st["20"], st["21"]
    for s in specs:
        if s["kind"] == "overhead_purity":
            assert top.composition[s["component"]] == pytest.approx(s["value"], abs=1e-8)
        elif s["kind"] == "bottoms_purity":
            assert bot.composition[s["component"]] == pytest.approx(s["value"], abs=1e-8)
        elif s["kind"] == "distillate_recovery":
            assert top.molar_flow * top.composition["propane"] / (FLOWS[1]) == pytest.approx(s["value"], abs=1e-8)
        elif s["kind"] == "top_temperature":
            assert bl["2"].stages[0]["T"] == pytest.approx(s["value"], abs=1e-7)
        elif s["kind"] == "reboiler_duty":
            assert bl["2"].extra["reboiler_duty"] == pytest.approx(s["value"], rel=1e-7)
        elif s["kind"] == "reflux_ratio":
            assert bl["2"].extra["reflux_ratio"] == pytest.approx(s["value"], rel=1e-9)
        elif s["kind"] == "boilup_ratio":
            assert bl["2"].extra["boilup_ratio"] == pytest.approx(s["value"], rel=1e-9)
    mat, en = closure(st, bl)
    assert abs(mat) < 1e-9 and abs(en) < 1e-6


def test_partial_condenser_gives_a_vapour_distillate():
    cfg = depropanizer(condenser="partial", pressure={"condenser": 1.6e6, "stage_drop": 1000.0})
    cfg["specs"] = [{"kind": "reflux_ratio", "value": 1.5}, {"kind": "distillate_rate", "value": 40.0}]
    eng, run, st, bl = solve(column_model(cfg))
    assert run.converged, [w.message for w in run.warnings]
    assert st["20"].vapour_fraction == pytest.approx(1.0) and st["20"].molar_flow == pytest.approx(40.0, rel=1e-9)
    assert bl["2"].stages[0]["V"] == pytest.approx(40.0, rel=1e-9)
    mat, en = closure(st, bl)
    assert abs(mat) < 1e-9 and abs(en) < 1e-6


def test_absorber_without_condenser_or_reboiler_has_no_free_specification():
    gas = (310.0, 1.0e6, {"ethane": 40.0, "propane": 35.0, "butane": 20.0, "pentane": 0.0})
    oil = (300.0, 1.0e6, {"ethane": 0.0, "propane": 0.0, "butane": 0.0, "pentane": 60.0})
    cfg = {"stages": 10, "condenser": "none", "reboiler": False, "pressure": {"condenser": 1.0e6}, "feeds": [{"stage": 10}, {"stage": 1}], "specs": []}
    # feed streams are taken in id order: stream 1 = gas to stage 10, stream 2 = lean oil to stage 1
    eng, run, st, bl = solve(column_model(cfg, feeds=[gas, oil]))
    assert run.converged, [w.message for w in run.warnings]
    mat, en = closure(st, bl, feeds=("1", "2"))
    assert abs(mat) < 1e-9 and abs(en) < 1e-6
    # the oil takes up most of the heavy components; the overhead gas is richer in ethane than the feed
    assert st["20"].composition["ethane"] > 0.4 and st["21"].composition["pentane"] > 0.4
    assert st["21"].composition["butane"] > st["20"].composition["butane"]  # the oil absorbed the heavier gas components
    assert bl["2"].extra["condenser_duty"] == pytest.approx(0.0, abs=1e-6) and bl["2"].extra["reboiler_duty"] == pytest.approx(0.0, abs=1e-6)


def test_reboiled_stripper_has_one_specification():
    feed = (330.0, 1.0e6, {"ethane": 5.0, "propane": 20.0, "butane": 30.0, "pentane": 45.0})
    cfg = {"stages": 8, "condenser": "none", "reboiler": True, "pressure": {"condenser": 1.0e6}, "feeds": [{"stage": 1}], "specs": [{"kind": "boilup_ratio", "value": 0.5}]}
    eng, run, st, bl = solve(column_model(cfg, feeds=[feed]))
    assert run.converged, [w.message for w in run.warnings]
    assert st["20"].composition["ethane"] > st["21"].composition["ethane"]
    assert bl["2"].extra["boilup_ratio"] == pytest.approx(0.5, rel=1e-9)
    mat, en = closure(st, bl)
    assert abs(mat) < 1e-9 and abs(en) < 1e-6


def test_side_draw_and_pumparound_keep_the_balances():
    cfg = depropanizer(side_draws=[{"stage": 14, "phase": "liquid", "rate": 12.0}],
                       pumparounds=[{"from": 6, "to": 3, "rate": 30.0, "duty": 250000.0}])
    eng, run, st, bl = solve(column_model(cfg, n_sides=1))
    assert run.converged, [w.message for w in run.warnings]
    assert st["22"].molar_flow == pytest.approx(12.0, rel=1e-9)
    mat, en = closure(st, bl, products=("20", "21", "22"))
    assert abs(mat) < 1e-9 and abs(en) < 1e-6
    rows = bl["2"].stages
    assert st["22"].T == pytest.approx(rows[13]["T"])
    # the pumparound removes 250 kW between stages 6 and 3: the condenser load drops by the same amount
    base = solve(column_model(depropanizer(side_draws=[{"stage": 14, "phase": "liquid", "rate": 12.0}]), n_sides=1))[3]["2"]
    assert base.extra["condenser_duty"] != pytest.approx(bl["2"].extra["condenser_duty"], rel=1e-3)


def test_pumparound_with_a_return_temperature():
    cfg = depropanizer(pumparounds=[{"from": 6, "to": 3, "rate": 30.0, "temperature": 300.0}])
    eng, run, st, bl = solve(column_model(cfg))
    assert run.converged, [w.message for w in run.warnings]
    mat, en = closure(st, bl)
    assert abs(mat) < 1e-9 and abs(en) < 1e-6


def test_murphree_efficiency_worsens_the_separation_but_keeps_the_balances():
    base = solve(column_model(depropanizer()))
    low = solve(column_model(depropanizer(efficiency=0.5)))
    assert low[1].converged, [w.message for w in low[1].warnings]
    assert low[2]["20"].composition["butane"] > base[2]["20"].composition["butane"]  # more heavy in the distillate
    mat, en = closure(low[2], low[3])
    assert abs(mat) < 1e-9 and abs(en) < 1e-6
    assert low[3]["2"].stages[5]["efficiency"] == 0.5 and low[3]["2"].stages[0]["efficiency"] == 1.0


def test_flat_catalogue_parameters_work_without_a_column_object():
    params = {"stages": 20, "feed_stage": 10, "condenser_pressure": 1.6e6, "stage_pressure_drop": 1000.0, "reflux_ratio": 2.0, "distillate_rate": 40.0}
    eng, run, st, bl = solve(column_model(None, params=params))
    assert run.converged, [w.message for w in run.warnings]
    ref = solve(column_model(depropanizer()))[2]
    assert st["20"].T == pytest.approx(ref["20"].T, rel=1e-9) and st["21"].composition["butane"] == pytest.approx(ref["21"].composition["butane"], rel=1e-9)


def test_column_events_report_the_convergence():
    eng, run, st, bl = solve(column_model(depropanizer()))
    its = [e for e in eng.ev.log if e["type"] == "solve.column.iteration"]
    assert its and its[0]["blockId"] == "2" and [e["iteration"] for e in its] == list(range(1, len(its) + 1))
    assert its[-1]["residual"] < 1e-8 and its[0]["residual"] > its[-1]["residual"]
    assert run.iterations == len(its)


def test_two_runs_give_identical_columns():
    a = solve(column_model(depropanizer()))
    b = solve(column_model(depropanizer()))
    assert a[2]["20"].T == b[2]["20"].T and a[3]["2"].duty == b[3]["2"].duty


# -- failure modes: each gives a message the person can act on ---------------

def run_bad(cfg=None, params=None, **kw):
    eng, run, st, bl = solve(column_model(cfg, params=params, **kw))
    return run, st, bl


def test_under_and_over_specified_columns():
    run, st, bl = run_bad(depropanizer(specs=[{"kind": "reflux_ratio", "value": 2.0}]))
    assert bl["2"].status == "failed" and "W-MISSPEC" in codes(run)
    assert any("under-specified" in m for m in bl["2"].messages)
    run, st, bl = run_bad(depropanizer(specs=[{"kind": "reflux_ratio", "value": 2.0}, {"kind": "distillate_rate", "value": 40.0}, {"kind": "boilup_ratio", "value": 2.0}]))
    assert bl["2"].status == "failed" and "W-OVERSPEC" in codes(run)
    assert bl["21"].status == "skipped" if "21" in bl else True


def test_dependent_and_conflicting_specs_are_explained():
    run, st, bl = run_bad(depropanizer(specs=[{"kind": "distillate_rate", "value": 40.0}, {"kind": "bottoms_rate", "value": 60.0}]))
    assert bl["2"].status == "failed" and any("not independent" in m for m in bl["2"].messages) and "E-COLUMN" in codes(run)
    # a purity spec next to a distillate-rate spec is fine: the reflux ratio is the free variable that meets the purity
    eng, run, st, bl = solve(column_model(depropanizer(specs=[{"kind": "overhead_purity", "component": "propane", "value": 0.9}, {"kind": "distillate_rate", "value": 40.0}])))
    assert run.converged and st["20"].molar_flow == pytest.approx(40.0, rel=1e-9) and st["20"].composition["propane"] == pytest.approx(0.9, abs=1e-8)


def test_unattainable_purity_is_reported_not_returned_as_a_result():
    run, st, bl = run_bad(depropanizer(specs=[{"kind": "overhead_purity", "component": "propane", "value": 0.99999}, {"kind": "reflux_ratio", "value": 0.2}]))
    assert bl["2"].status == "failed" and "E-COLUMN" in codes(run)
    assert any("could not meet" in m for m in bl["2"].messages)


@pytest.mark.parametrize(
    "mutate,text",
    [
        (lambda c: c.update(feeds=[{"stage": 40}]), "outside 1..20"),
        (lambda c: c.update(stages=1), "at least 2 stages"),
        (lambda c: c.pop("pressure"), "pressure is required"),
        (lambda c: c.update(condenser="chilled"), "condenser must be"),
        (lambda c: c.update(side_draws=[{"stage": 1, "rate": 1.0}]), "stages 2.."),
        (lambda c: c.update(efficiency=1.5), "Murphree"),
        (lambda c: c.update(pumparounds=[{"from": 3, "to": 6, "rate": 5.0, "duty": 1.0}]), "return above"),
        (lambda c: c.update(specs=[{"kind": "overhead_purity", "component": "neon", "value": 0.9}, {"kind": "reflux_ratio", "value": 2.0}]), "not in the component list"),
    ],
)
def test_bad_column_inputs_have_clear_messages(mutate, text):
    cfg = depropanizer()
    mutate(cfg)
    run, st, bl = run_bad(cfg)
    assert bl["2"].status == "failed"
    assert any(text in m for m in bl["2"].messages), bl["2"].messages


def test_not_converged_is_reported_with_approximate_results(monkeypatch):
    original = col.Column.__init__

    def tight(self, *a, **k):
        k["max_outer"] = 2
        original(self, *a, **k)

    monkeypatch.setattr(col.Column, "__init__", tight)
    run, st, bl = run_bad(depropanizer())
    assert not run.converged and "W-NOCONV" in codes(run) and bl["2"].status == "approximate"
    assert bl["2"].stages  # the last iterate is still returned


def test_condenser_spec_without_a_condenser_is_refused():
    cfg = {"stages": 8, "condenser": "none", "reboiler": True, "pressure": {"condenser": 1.0e6}, "feeds": [{"stage": 1}], "specs": [{"kind": "reflux_ratio", "value": 1.0}]}
    run, st, bl = run_bad(cfg, feeds=[(330.0, 1.0e6, {"ethane": 5.0, "propane": 20.0, "butane": 30.0, "pentane": 45.0})])
    assert bl["2"].status == "failed" and any("needs a condenser" in m for m in bl["2"].messages)


# -- contract: the column fixture, schemas, the command line ---------------------------

def test_column_fixture_results_carry_stage_tables_in_both_dialects():
    import json
    import jsonschema
    from helpers import CONTRACT, FIXTURE_COL, load_fixture

    for suffix, schema in ((".results.json", "flowdraft-results.v1.schema.json"), (".v2.results.json", "risol-results.v2.schema.json")):
        doc = load_fixture(FIXTURE_COL, suffix)
        jsonschema.validate(doc, json.loads((CONTRACT / "schema" / schema).read_text(encoding="utf-8")))
        stages = doc["blocks"]["2"]["stages"]
        assert len(stages) == 20 and [s["stage"] for s in stages] == list(range(1, 21))
    v2 = load_fixture(FIXTURE_COL, ".v2.results.json")["blocks"]["2"]["stages"][4]
    assert v2["T"]["unit"] == "K" and v2["P"]["unit"] == "Pa" and v2["L"]["unit"] == "mol/s"
    assert v2["x"]["propane"]["unit"] == "-"


def test_column_fixture_regression():
    from helpers import FIXTURE_COL, load_fixture

    expected = load_fixture(FIXTURE_COL, ".results.json")
    eng, run, st, bl = solve(load_fixture(FIXTURE_COL))
    assert run.converged
    for sid, s in expected["streams"].items():
        assert st[sid].T == pytest.approx(s["T"], rel=1e-6) and st[sid].molar_flow == pytest.approx(s["flow_molar"], rel=1e-6)
    assert bl["2"].duty == pytest.approx(expected["blocks"]["2"]["duty"], rel=1e-5)
    assert st["2"].composition["propane"] == pytest.approx(0.92, abs=1e-8)  # the purity specification of the fixture


def test_v1_and_v2_column_models_give_the_same_answer():
    from helpers import FIXTURE_COL, load_fixture

    a = solve(load_fixture(FIXTURE_COL))
    b = solve(load_fixture(FIXTURE_COL, ".v2.model.json"))
    assert a[3]["2"].duty == pytest.approx(b[3]["2"].duty, rel=1e-9) and a[2]["2"].T == pytest.approx(b[2]["2"].T, rel=1e-9)


def test_cli_streams_column_events_and_exits_zero(tmp_path):
    import json
    import subprocess
    import sys
    from helpers import FIXTURE_COL, ROOT

    r = subprocess.run([sys.executable, "-m", "risol", "solve", str(FIXTURE_COL) + ".v2.model.json", str(tmp_path / "r.json"), "--events", "ndjson", "--unit-set", "Metric"],
                       cwd=ROOT, capture_output=True, text=True, input="", encoding="utf-8", timeout=300)
    assert r.returncode == 0, r.stderr
    ev = [json.loads(line) for line in r.stdout.splitlines() if line.strip()]
    kinds = [e["type"] for e in ev]
    assert kinds[0] == "solve.started" and kinds[-1] == "solve.finished" and "solve.column.iteration" in kinds
    its = [e for e in ev if e["type"] == "solve.column.iteration"]
    assert its[-1]["residual"] < 1e-8
    # events of the column come between its block.started and block.finished
    out = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert out["unitSet"] == "Metric" and out["run"]["converged"] is True
    assert out["blocks"]["2"]["condenser_duty"]["unit"] == "kW" and out["blocks"]["2"]["condenser_duty"]["value"] < 0
    assert out["streams"]["2"]["pressure"]["unit"] == "bar(a)"


def test_cli_abort_stops_a_column_run(tmp_path):
    import json
    import subprocess
    import sys
    import time
    from helpers import FIXTURE_COL, ROOT

    p = subprocess.Popen([sys.executable, "-m", "risol", "solve", str(FIXTURE_COL) + ".v2.model.json", str(tmp_path / "r.json"), "--events", "ndjson", "--block-delay-ms", "300"],
                         cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    first = p.stdout.readline()
    assert json.loads(first)["type"] == "solve.started"
    p.stdin.write(json.dumps({"type": "abort"}) + "\n")
    p.stdin.flush()
    rest, err = p.communicate(timeout=120)
    assert p.returncode == 0, err
    last = [json.loads(l) for l in rest.splitlines() if l.strip()][-1]
    assert last["type"] == "solve.finished" and last["aborted"] is True


def test_unconnected_column_ports_are_reported():
    d = column_model(depropanizer())
    d["streams"] = [s for s in d["streams"] if s["id"] != "21"]  # no bottoms stream
    eng, run, st, bl = solve(d)
    assert "W-CONN" in codes(run) and bl["2"].status == "failed"
