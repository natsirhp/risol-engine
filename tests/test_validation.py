"""The validation script is part of the suite: a regression in the flash shows up here."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "validation"))
import validate  # noqa: E402

from helpers import block, codes, feed_specs, model, solve, stream
from risol import simdata


def test_engine_matches_the_independent_pr_implementation():
    rows = validate.check_oracle()
    bad = [r for r in rows if not r.ok]
    assert not bad, bad
    assert len(rows) >= 30


def test_oracle_critical_constants_are_the_exact_pr_values():
    a, b = validate.PROracle.critical_constants()
    assert a == pytest.approx(0.457235528921, abs=1e-9) and b == pytest.approx(0.077796073903, abs=1e-9)


def test_engine_is_close_to_the_coolprop_reference_equations():
    pytest.importorskip("CoolProp")
    rows = validate.check_reference()
    bad = [r for r in rows if not r.ok]
    assert not bad, bad


def test_known_issues_are_read_from_simdata_and_flagged():
    issues = simdata.known_issues()
    assert {i.id for i in issues} >= {"KI-1", "KI-2", "KI-3"}
    assert simdata.costald_suspects() >= {"105-59-9", "74-82-8", "7664-41-7"}
    d = model(
        [block("1", "source"), block("2", "heater", {"outlet_temperature": 320.0}), block("3", "sink")],
        [stream("1", ("1", "out"), ("2", "in"), **feed_specs(T=300.0, P=2e6, mol=1.0, methane=0.5, propane=0.5)),
         stream("2", ("2", "out"), ("3", "in"))],
        ("methane", "propane"),
    )
    _, run, st, _ = solve(d)
    flagged = [w for w in run.warnings if w.code == "E-KNOWNISSUE"]
    assert flagged and flagged[0].severity == "info"  # reported, not fatal
    assert run.converged


def test_columns_agree_with_an_independent_naphtali_sandholm_solution_and_fenske():
    import validate_columns as vc

    checks, rows = vc.all_checks()
    bad = [c for c in checks if c[2] > c[3]]
    assert not bad, bad
    assert len(checks) >= 15 and len(rows) == 5


def test_the_engine_accepts_exactly_the_specifications_listed_in_simdata_sd18():
    import csv

    from risol import column

    rows = list(csv.DictReader(open(simdata.root() / "catalog" / "column_settings.csv", encoding="utf-8")))
    assert {r["id"] for r in rows if r["group"] == "spec"} == column.ALL_SPECS
    assert {r["id"] for r in rows if r["group"] == "spec" and r["applies_to"] == "top"} == column.TOP_ONLY
    assert {r["id"] for r in rows if r["group"] == "spec" and r["applies_to"] == "bottom"} == column.BOTTOM_ONLY


def test_refining_data_is_readable_from_simdata():
    ky = simdata.refining_kinetics_yields()
    cy = simdata.refining_coker_yields()
    assert len(ky) >= 44
    assert all(r["value"] and r["source"] and r["verified_by"] for r in ky)
    assert len(cy) >= 5
    assert {r["ccr_fraction"] for r in cy} >= {"0.05", "0.1", "0.15", "0.2", "0.25"}
