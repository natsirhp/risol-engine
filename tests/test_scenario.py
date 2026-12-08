"""Scenario tool: sweeps, case tables, outputs, failures inside a sweep, the command line."""
import json
import subprocess
import sys

import jsonschema
import pytest

from risol import contract, scenario
from helpers import CONTRACT, FIXTURE_COL, FIXTURE_HC, ROOT, load_fixture


def base(name=FIXTURE_COL, suffix=".v2.model.json"):
    return contract.parse_model(load_fixture(name, suffix))


def test_parse_sweep_and_expand_the_grid_in_order():
    sw = [scenario.parse_sweep("block:T-101.column.specs.1.value=1.5, 2"), scenario.parse_sweep("stream:1.T=330,350,370")]
    cases = scenario.expand(sw, None)
    assert len(cases) == 6 and cases[0] == {"block:T-101.column.specs.1.value": "1.5", "stream:1.T": "330"}
    assert [c["stream:1.T"] for c in cases[:3]] == ["330", "350", "370"]  # the last sweep varies fastest
    with pytest.raises(scenario.ScenarioError):
        scenario.parse_sweep("no-equals-sign")
    with pytest.raises(scenario.ScenarioError):
        scenario.expand([], None)


def test_cases_from_csv_and_json_are_combined_with_a_sweep(tmp_path):
    csv_path = tmp_path / "c.csv"
    csv_path.write_text("stream:1.T,stream:1.P\n330,1.7e6\n350,1.8e6\n", encoding="utf-8")
    js_path = tmp_path / "c.json"
    js_path.write_text(json.dumps([{"stream:1.T": 340}]), encoding="utf-8")
    assert scenario.read_cases(csv_path) == [{"stream:1.T": "330", "stream:1.P": "1.7e6"}, {"stream:1.T": "350", "stream:1.P": "1.8e6"}]
    assert scenario.read_cases(js_path) == [{"stream:1.T": 340}]
    rows = scenario.expand([scenario.parse_sweep("block:T-101.column.specs.1.value=2,3")], scenario.read_cases(csv_path))
    assert len(rows) == 4
    js_path.write_text("{}", encoding="utf-8")
    with pytest.raises(scenario.ScenarioError):
        scenario.read_cases(js_path)


def test_values_may_carry_units_and_paths_find_things_by_id_or_tag():
    m = base(FIXTURE_HC, ".v2.model.json")
    scenario.apply(m, "stream:8.T", "50 \u00b0C")
    assert m.streams[0].spec.temperature == pytest.approx(323.15)
    scenario.apply(m, "block:P-101.outlet_pressure", "10 bar(g)")
    assert m.block("3").spec("outlet_pressure") == pytest.approx(1.101325e6)
    scenario.apply(m, "block:3.outlet_pressure", 2.5e6)
    assert m.block("3").spec("outlet_pressure") == 2.5e6
    scenario.apply(m, "stream:8.composition.propane", 0.5)
    assert m.streams[0].spec.composition["propane"] == 0.5
    for bad in ("nonsense", "block:nope.x", "stream:nope.T", "stream:8.colour"):
        with pytest.raises(scenario.ScenarioError):
            scenario.apply(m, bad, 1)
    with pytest.raises(scenario.ScenarioError):
        scenario.apply(m, "stream:8.T", "5 parsecs")


def test_reflux_sweep_gives_a_consistent_table():
    cases = scenario.expand([scenario.parse_sweep("block:T-101.column.specs.1.value=2.5,3,4")], None)
    doc = scenario.run_scenarios(base(), cases, ["stream:2.composition.propane", "block:T-101.reboiler_duty", "block:T-101.reflux_ratio"])
    rows = doc["rows"]
    assert [r["case"] for r in rows] == [1, 2, 3] and all(r["converged"] for r in rows)
    assert [r["block:T-101.reflux_ratio"] for r in rows] == pytest.approx([2.5, 3.0, 4.0], rel=1e-9)
    assert all(r["stream:2.composition.propane"] == pytest.approx(0.92, abs=1e-8) for r in rows)  # the purity spec holds in every case
    duty = [r["block:T-101.reboiler_duty"] for r in rows]
    assert duty[0] < duty[1] < duty[2]  # more reflux costs more heat
    assert doc["columns"][0] == "case" and doc["columns"][-3:] == ["stream:2.composition.propane", "block:T-101.reboiler_duty", "block:T-101.reflux_ratio"]
    jsonschema.validate(doc, json.loads((CONTRACT / "schema" / "risol-scenarios.v1.schema.json").read_text(encoding="utf-8")))


def test_a_failing_case_is_a_row_not_a_crash():
    cases = scenario.expand([scenario.parse_sweep("block:T-101.column.specs.1.value=1.0,2.5")], None)
    doc = scenario.run_scenarios(base(), cases, ["block:T-101.reboiler_duty"])
    bad, good = doc["rows"]
    assert good["converged"] and good["block:T-101.reboiler_duty"] > 0
    assert not bad["converged"] and bad["status"] == "error" and "could not meet" in bad["message"] and bad["block:T-101.reboiler_duty"] is None


def test_default_outputs_cover_every_stream_and_block():
    m = base(FIXTURE_HC)
    doc = scenario.run_scenarios(m, scenario.expand([scenario.parse_sweep("stream:8.T=280,290")], None))
    assert len(doc["rows"]) == 2 and all(r["converged"] for r in doc["rows"])
    assert "stream:9.P" in doc["columns"] and "block:4.duty" in doc["columns"]
    assert doc["rows"][0]["block:4.duty"] > doc["rows"][1]["block:4.duty"]  # a colder feed needs more heat to reach 60 C


def test_the_base_model_is_not_changed_by_a_sweep():
    m = base(FIXTURE_HC)
    before = m.streams[0].spec.temperature
    scenario.run_scenarios(m, scenario.expand([scenario.parse_sweep("stream:8.T=280")], None), ["stream:9.T"])
    assert m.streams[0].spec.temperature == before


def test_scenario_events_and_abort():
    from risol.events import Control, Events

    ev = Events(enabled=False)
    ctl = Control()
    cases = scenario.expand([scenario.parse_sweep("stream:8.T=280,285,290")], None)
    doc = scenario.run_scenarios(base(FIXTURE_HC), cases, ["stream:9.T"], ev, ctl)
    kinds = [e["type"] for e in ev.log]
    assert kinds[0] == "scenario.started" and kinds[-1] == "scenario.finished" and kinds.count("scenario.case.finished") == 3 and not doc["aborted"]
    ctl.abort()
    doc = scenario.run_scenarios(base(FIXTURE_HC), cases, ["stream:9.T"], Events(enabled=False), ctl)
    assert doc["aborted"] and doc["rows"] == []


def test_command_line_writes_csv_and_json(tmp_path):
    r = subprocess.run(
        [sys.executable, "-m", "risol", "scenario", str(FIXTURE_COL) + ".v2.model.json", "--sweep", "block:T-101.column.specs.1.value=2.5,3",
         "--output", "stream:2.T", "--output", "block:T-101.condenser_duty", "--csv", str(tmp_path / "t.csv"), "--json", str(tmp_path / "t.json")],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=300,
    )
    assert r.returncode == 0, r.stderr
    lines = (tmp_path / "t.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("case,block:T-101.column.specs.1.value,status,converged") and len(lines) == 3
    doc = json.loads((tmp_path / "t.json").read_text(encoding="utf-8"))
    assert doc["format"] == "risol-scenarios" and len(doc["rows"]) == 2 and doc["rows"][1]["block:T-101.condenser_duty"] < doc["rows"][0]["block:T-101.condenser_duty"]


def test_command_line_bad_input_is_exit_2(tmp_path):
    for extra in (["--sweep", "oops"], [], ["--sweep", "stream:1.colour=1"]):
        r = subprocess.run([sys.executable, "-m", "risol", "scenario", str(FIXTURE_COL) + ".v2.model.json", *extra], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert r.returncode == 2, (extra, r.stderr)
    r = subprocess.run([sys.executable, "-m", "risol", "scenario", str(tmp_path / "missing.json"), "--sweep", "stream:1.T=300"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert r.returncode == 2 and "not found" in r.stderr.lower()
