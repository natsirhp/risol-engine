"""The RiSol launcher (stage 7.1): ``engine/bin/risol.cmd`` / ``risol.ps1`` and the commands ``--version``, ``run``, ``check``, ``selftest``."""
import json
import os
import shutil
import subprocess
import sys

import pytest

from risol import cli, packages
from risol.version import VERSION

from helpers import CONTRACT, FIXTURE, FIXTURE_HC, ROOT, block, feed_specs, model, stream

BIN = ROOT / "bin"
windows_only = pytest.mark.skipif(os.name != "nt", reason="risol.cmd is a Windows launcher")


def launch(*args, cwd, env_python=sys.executable, stdin=None, launcher="risol.cmd", extra_env=None, bin_dir=BIN, timeout=300):
    env = {k: v for k, v in os.environ.items() if k not in ("RISOL_PYTHON", "PYTHONPATH")}
    if env_python is not None:
        env["RISOL_PYTHON"] = env_python
    env.update(extra_env or {})
    return subprocess.run([str(bin_dir / launcher), *map(str, args)], cwd=cwd, capture_output=True, text=True, input=stdin, env=env, timeout=timeout, encoding="utf-8")


@windows_only
def test_version_lists_contract_and_every_package_from_another_folder(tmp_path):
    r = launch("--version", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert f"RiSol {VERSION}" in r.stdout and "risol-model v2" in r.stdout and "flowdraft-model v1" in r.stdout
    for p in packages.PACKAGES:
        assert p.id in r.stdout
    assert "declared" in r.stdout and "implemented" in r.stdout
    j = json.loads(launch("--version", "--json", cwd=tmp_path).stdout)
    assert j["version"] == VERSION and {p["id"] for p in j["packages"]} == set(packages.ids())


@windows_only
def test_run_from_another_folder_with_relative_paths_events_and_exit_code(tmp_path):
    shutil.copy(str(FIXTURE_HC) + ".v2.model.json", tmp_path / "m.json")
    r = launch("run", "m.json", "--out", "r.json", "--events", "ndjson", cwd=tmp_path, stdin="")
    assert r.returncode == 0, r.stderr
    ev = [json.loads(x) for x in r.stdout.splitlines() if x.strip()]
    assert ev[0]["type"] == "solve.started" and ev[-1]["type"] == "solve.finished" and ev[-1]["converged"] is True
    d = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert d["format"] == "risol-results" and d["run"]["converged"] is True


@windows_only
def test_abort_on_stdin_goes_through_the_launcher(tmp_path):
    shutil.copy(str(FIXTURE_HC) + ".v2.model.json", tmp_path / "m.json")
    r = launch("run", "m.json", "--out", "r.json", "--events", "ndjson", "--block-delay-ms", "300", cwd=tmp_path, stdin=json.dumps({"type": "abort"}) + "\n")
    assert r.returncode == 0, r.stderr
    d = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert d["run"]["aborted"] is True


@windows_only
def test_exit_codes_pass_through_the_launcher(tmp_path):
    assert launch("run", "nothing.json", "--out", "r.json", cwd=tmp_path).returncode == 2
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    assert launch("run", "bad.json", "--out", "r.json", cwd=tmp_path).returncode == 2
    assert launch("check", "nothing.json", cwd=tmp_path).returncode == 2


@windows_only
def test_missing_python_gives_a_clear_error_not_a_traceback(tmp_path):
    r = launch("--version", cwd=tmp_path, env_python=str(tmp_path / "no" / "python.exe"))
    assert r.returncode == 9 and "was not found" in r.stderr and "RISOL_PYTHON" in r.stderr and "Traceback" not in r.stderr
    # nothing configured at all: a copy of the launcher with no config file next to it
    lone = tmp_path / "engine" / "bin"
    lone.mkdir(parents=True)
    shutil.copy(BIN / "risol.cmd", lone / "risol.cmd")
    r = launch("--version", cwd=tmp_path, env_python=None, bin_dir=lone)
    assert r.returncode == 9 and "no Python is configured" in r.stderr


@windows_only
def test_python_can_come_from_the_config_file(tmp_path):
    eng = tmp_path / "engine"
    shutil.copytree(ROOT / "risol", eng / "risol", ignore=shutil.ignore_patterns("__pycache__"))
    (eng / "bin").mkdir()
    shutil.copy(BIN / "risol.cmd", eng / "bin" / "risol.cmd")
    (eng / "bin" / "risol.config").write_text(f"# comment\nOTHER=1\nRISOL_PYTHON={sys.executable}\n", encoding="utf-8")
    r = launch("--version", cwd=tmp_path, env_python=None, bin_dir=eng / "bin")
    assert r.returncode == 0, r.stderr
    assert f"RiSol {VERSION}" in r.stdout
    # the environment variable wins over the file
    r = launch("--version", cwd=tmp_path, env_python=str(tmp_path / "nope.exe"), bin_dir=eng / "bin")
    assert r.returncode == 9


@windows_only
def test_the_powershell_launcher_runs_too(tmp_path):
    ps = shutil.which("powershell")
    if not ps:
        pytest.skip("no powershell")
    env = dict(os.environ, RISOL_PYTHON=sys.executable)
    env.pop("PYTHONPATH", None)
    r = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(BIN / "risol.ps1"), "--version"], cwd=tmp_path, capture_output=True, text=True, env=env, timeout=300, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    assert f"RiSol {VERSION}" in r.stdout


@windows_only
def test_selftest_through_the_launcher(tmp_path):
    r = launch("selftest", cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("PASS") >= 3 and "FAIL" not in r.stdout and "selftest: PASS" in r.stdout


# -- the commands themselves (no launcher) --------------------------------------------------------------------------------

def test_run_is_solve_with_out(tmp_path):
    out = tmp_path / "r.json"
    assert cli.main(["run", str(FIXTURE) + ".model.json", "--out", str(out)]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["format"] == "flowdraft-results" and "status" in d
    out2 = tmp_path / "r2.json"
    assert cli.main(["solve", str(FIXTURE) + ".model.json", str(out2)]) == 0 and out2.exists()  # the E1 form still works


def test_check_ok_and_problems(tmp_path, capsys):
    assert cli.main(["check", str(FIXTURE_HC) + ".model.json"]) == 0
    assert "OK (nothing was solved)" in capsys.readouterr().out
    # an under-specified heater, a stream that goes nowhere
    d = model([block("1", "source"), block("2", "heater"), block("3", "sink")],
              [stream("1", ("1", "out"), ("2", "in"), **feed_specs(T=300.0, P=1e5, mol=1.0, water=1.0)), stream("2", ("2", "out"), ("3", "in"))], ("water",))
    f = tmp_path / "bad.json"
    f.write_text(json.dumps(d), encoding="utf-8")
    assert cli.main(["check", str(f), "--json"]) == 2
    j = json.loads(capsys.readouterr().out)
    assert j["ok"] is False and any(p["code"] == "W-MISSPEC" for p in j["problems"]) and j["blocks"] == 3
    # a declared package is a problem the check reports, without solving anything
    d2 = json.loads((CONTRACT / "feed-pump-heater-flash-hc.model.json").read_text(encoding="utf-8"))
    d2["environment"] = {"propertyPackage": "Electrolyte NRTL"}
    g = tmp_path / "pkg.json"
    g.write_text(json.dumps(d2), encoding="utf-8")
    assert cli.main(["check", str(g)]) == 2
    assert "declared but not implemented" in capsys.readouterr().out


def test_check_does_not_solve(tmp_path, monkeypatch):
    from risol import flowsheet

    def boom(*a, **k):
        raise AssertionError("a block was solved during check")

    monkeypatch.setattr(flowsheet.Engine, "_solve_block", boom)
    assert cli.main(["check", str(FIXTURE_HC) + ".model.json"]) == 0


def test_selftest_in_process(capsys):
    assert cli.main(["selftest"]) == 0
    out = capsys.readouterr().out
    assert out.count("PASS") >= 3 and "FAIL" not in out


def test_version_in_one_place():
    from risol import __version__
    from risol.version import VERSION as v

    assert __version__ == v == VERSION
