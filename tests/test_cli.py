"""The command line: exit codes, the NDJSON event stream, abort on stdin, results dialect."""
import json
import os
import subprocess
import sys
import time

import jsonschema
import pytest

from helpers import CONTRACT, FIXTURE, FIXTURE_HC, ROOT, load_fixture


def run_cli(*args, stdin: str | None = None, timeout=120):
    return subprocess.run(
        [sys.executable, "-m", "risol", "solve", *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, input=stdin, timeout=timeout, encoding="utf-8",
    )


def events(stdout: str) -> list[dict]:
    return [json.loads(line) for line in stdout.splitlines() if line.strip()]


def test_solve_writes_v1_results_for_a_v1_model(tmp_path):
    out = tmp_path / "r.json"
    r = run_cli(str(FIXTURE) + ".model.json", out)
    assert r.returncode == 0, r.stderr
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["format"] == "flowdraft-results" and d["version"] == 1
    jsonschema.validate(d, json.loads((CONTRACT / "schema" / "flowdraft-results.v1.schema.json").read_text(encoding="utf-8")))


def test_solve_writes_v2_results_for_a_v2_model_and_v1_on_request(tmp_path):
    out = tmp_path / "r.json"
    assert run_cli(str(FIXTURE) + ".v2.model.json", out).returncode == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["format"] == "risol-results" and d["version"] == 2
    assert d["run"]["converged"] is True and d["run"]["aborted"] is False
    jsonschema.validate(d, json.loads((CONTRACT / "schema" / "risol-results.v2.schema.json").read_text(encoding="utf-8")))
    out1 = tmp_path / "r1.json"
    assert run_cli(str(FIXTURE) + ".v2.model.json", out1, "--results-format", "flowdraft-v1").returncode == 0
    assert json.loads(out1.read_text(encoding="utf-8"))["format"] == "flowdraft-results"


def test_event_stream_order_and_content(tmp_path):
    r = run_cli(str(FIXTURE_HC) + ".model.json", tmp_path / "r.json", "--events", "ndjson", stdin="")
    assert r.returncode == 0, r.stderr
    ev = events(r.stdout)
    assert ev[0]["type"] == "solve.started" and ev[-1]["type"] == "solve.finished"
    assert ev[-1]["converged"] is True and ev[-1]["aborted"] is False
    starts = [e for e in ev if e["type"] == "solve.block.started"]
    fins = [e for e in ev if e["type"] == "solve.block.finished"]
    assert len(starts) == len(fins) == 6
    for s, f in zip(starts, fins):  # every block finishes right after it starts (sequential solver)
        assert s["blockId"] == f["blockId"]
    assert [e["index"] for e in starts] == sorted(e["index"] for e in starts)
    assert all("status" in f and "wallTimeMs" in f for f in fins)


def test_missing_file_is_exit_2(tmp_path):
    r = run_cli(tmp_path / "nope.json", tmp_path / "r.json")
    assert r.returncode == 2 and "not found" in r.stderr.lower()


def test_not_json_and_wrong_format_are_exit_2(tmp_path):
    p = tmp_path / "m.json"
    p.write_text("{oops", encoding="utf-8")
    assert run_cli(p, tmp_path / "r.json").returncode == 2
    p.write_text(json.dumps({"format": "other", "version": 1}), encoding="utf-8")
    r = run_cli(p, tmp_path / "r.json")
    assert r.returncode == 2 and "format" in r.stderr.lower()
    assert not (tmp_path / "r.json").exists()


def test_block_scope_without_a_target_is_exit_2(tmp_path):
    assert run_cli(str(FIXTURE) + ".model.json", tmp_path / "r.json", "--scope", "block").returncode == 2


def test_unsolvable_input_still_exits_0_and_says_why_in_the_results(tmp_path):
    d = load_fixture(FIXTURE_HC)
    d["blocks"][2]["params"] = {}  # the heater loses its spec
    p = tmp_path / "m.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    r = run_cli(p, tmp_path / "r.json")
    assert r.returncode == 0
    out = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert out["status"] == "error" and any("W-MISSPEC" in json.dumps(m) or "specif" in json.dumps(m) for m in out["messages"])


def test_abort_on_stdin_stops_the_run_and_marks_the_results(tmp_path):
    out = tmp_path / "r.json"
    p = subprocess.Popen(
        [sys.executable, "-m", "risol", "solve", str(FIXTURE_HC) + ".model.json", str(out), "--events", "ndjson", "--block-delay-ms", "400"],
        cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
    )
    seen = []
    while True:
        line = p.stdout.readline()
        assert line, p.stderr.read()
        ev_line = json.loads(line)
        seen.append(ev_line)
        if ev_line["type"] == "solve.block.started":
            break
    assert seen[0]["type"] == "solve.started"
    t0 = time.time()
    p.stdin.write(json.dumps({"type": "abort"}) + "\n")
    p.stdin.flush()
    rest, err = p.communicate(timeout=60)
    assert p.returncode == 0, err
    assert time.time() - t0 < 2.0  # remaining blocks at 0.4 s would take longer: the abort cut the run short
    ev = seen + events(rest)
    assert ev[-1]["type"] == "solve.finished" and ev[-1]["aborted"] is True
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["status"] in ("warning", "error")
    assert sum(1 for e in ev if e["type"] == "solve.block.finished") < 6


def test_missing_simdata_is_exit_2_without_traceback(tmp_path):
    env = {**os.environ, "RISOL_SIMDATA": str(tmp_path / "missing_simdata")}
    r = subprocess.run(
        [sys.executable, "-m", "risol", "solve", str(FIXTURE) + ".model.json", str(tmp_path / "r.json")],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60, encoding="utf-8",
    )
    assert r.returncode == 2
    assert "simdata not found" in r.stderr.lower()
    assert "traceback" not in r.stderr.lower()
