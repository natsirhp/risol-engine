"""Tests for R17: recycle options, loop closure, specifier, calculator, solver (adjust), energy recycle, sheet connectors."""
from __future__ import annotations

import pytest

from tests.helpers import solve


def _base_components():
    return [
        {"id": "methane", "name": "methane", "cas": "74-82-8"},
        {"id": "propane", "name": "propane", "cas": "74-98-6"},
    ]


def _p(val, unit=""):
    return {"value": val, "unit": unit, "siValue": val}


def test_recycle_direct_wegstein_broyden_and_weight():
    from tests.test_flowsheet import recycle_flowsheet

    for method in ("direct", "wegstein", "broyden"):
        doc = recycle_flowsheet(0.5)
        for b in doc["blocks"]:
            if b.get("kind") == "recycle" or b.get("unitOp") == "recycle":
                b.setdefault("params", {})["acceleration"] = {"value": method, "raw": method, "unit": "-", "specified": True}
                b["params"]["weight"] = {"value": 0.9, "siValue": 0.9, "unit": "-", "specified": True}
                b["params"]["priority"] = {"value": 5, "siValue": 5, "unit": "-", "specified": True}
        _, run, _, bl = solve(doc)
        assert run.converged, f"{method} failed: {run.warnings}"
        assert run.residual < 1e-6
        rec_br = next(br for bid, br in bl.items() if any(b["id"] == bid and (b.get("kind") == "recycle" or b.get("unitOp") == "recycle") for b in doc["blocks"]))
        assert "iterations" in rec_br.extra
        assert "residual" in rec_br.extra


def test_loop_closure_and_energy_recycle():
    doc = {
        "format": "risol-model",
        "version": 2,
        "components": _base_components(),
        "environment": {"propertyPackage": "Peng-Robinson"},
        "blocks": [
            {"id": "1", "tag": "S1", "unitOp": "source", "params": {}},
            {"id": "2", "tag": "LC-1", "unitOp": "loop_closure", "params": {"pass_temperature": _p(310.0, "K")}},
            {"id": "3", "tag": "P1", "unitOp": "sink", "params": {}},
            {"id": "4", "tag": "RQ-1", "unitOp": "energy_recycle", "params": {"duty": _p(1250.0, "W")}},
        ],
        "streams": [
            {"id": "10", "name": "1", "role": "material", "from": {"block": "1", "port": "outlet"}, "to": {"block": "2", "port": "inlet"},
             "spec": {"temperature": _p(298.15, "K"), "pressure": _p(5e5, "Pa"), "molarFlow": _p(1.0, "mol/s"), "composition": {"methane": 0.5, "propane": 0.5}}},
            {"id": "11", "name": "2", "role": "material", "from": {"block": "2", "port": "outlet"}, "to": {"block": "3", "port": "inlet"}},
        ],
    }
    _, run, st, bl = solve(doc)
    assert run.converged, run.warnings
    assert st["11"].T == pytest.approx(310.0, abs=1e-4)
    assert bl["4"].duty == pytest.approx(1250.0)


def test_specifier_and_calculator_update_target_block():
    doc = {
        "format": "risol-model",
        "version": 2,
        "components": _base_components(),
        "environment": {"propertyPackage": "Peng-Robinson"},
        "blocks": [
            {"id": "1", "tag": "F1", "unitOp": "source", "params": {}},
            {"id": "2", "tag": "SPEC-1", "unitOp": "specifier", "params": {
                "expression": {"value": "300 + 25"},
                "target_block": {"value": "H-1"},
                "target_param": {"value": "outlet_temperature"},
            }},
            {"id": "3", "tag": "H-1", "unitOp": "heater", "params": {"outlet_temperature": _p(310.0, "K")}},
            {"id": "4", "tag": "CALC-1", "unitOp": "calculator", "params": {
                "expression": {"value": "sqrt(16) + 2"},
            }},
            {"id": "5", "tag": "P1", "unitOp": "sink", "params": {}},
        ],
        "streams": [
            {"id": "10", "name": "1", "role": "material", "from": {"block": "1", "port": "outlet"}, "to": {"block": "3", "port": "inlet"},
             "spec": {"temperature": _p(290.0, "K"), "pressure": _p(5e5, "Pa"), "molarFlow": _p(1.0, "mol/s"), "composition": {"methane": 0.5, "propane": 0.5}}},
            {"id": "11", "name": "2", "role": "material", "from": {"block": "3", "port": "outlet"}, "to": {"block": "5", "port": "inlet"}},
        ],
    }
    _, run, st, bl = solve(doc)
    assert run.converged, run.warnings
    assert bl["2"].extra["calculated_value"] == pytest.approx(325.0)
    assert bl["4"].extra["calculated_value"] == pytest.approx(6.0)
    assert st["11"].T == pytest.approx(325.0, abs=1e-4)


def test_solver_adjust_converges_vapour_fraction_with_bounds():
    doc = {
        "format": "risol-model",
        "version": 2,
        "components": _base_components(),
        "environment": {"propertyPackage": "Peng-Robinson"},
        "blocks": [
            {"id": "1", "tag": "F1", "unitOp": "source", "params": {}},
            {"id": "2", "tag": "H-1", "unitOp": "heater", "params": {"outlet_temperature": _p(250.0, "K")}},
            {"id": "3", "tag": "P1", "unitOp": "sink", "params": {}},
            {"id": "4", "tag": "ADJ-1", "unitOp": "solver", "params": {
                "adjusted_block": {"value": "H-1"},
                "adjusted_param": {"value": "outlet_temperature"},
                "measured_object": {"value": "2"},
                "measured_property": {"value": "vapour_fraction"},
                "target_value": _p(0.5),
                "min_bound": _p(150.0, "K"),
                "max_bound": _p(350.0, "K"),
                "max_iterations": _p(25),
                "tolerance": _p(1e-4),
            }},
        ],
        "streams": [
            {"id": "10", "name": "1", "role": "material", "from": {"block": "1", "port": "outlet"}, "to": {"block": "2", "port": "inlet"},
             "spec": {"temperature": _p(200.0, "K"), "pressure": _p(10e5, "Pa"), "molarFlow": _p(1.0, "mol/s"), "composition": {"methane": 0.5, "propane": 0.5}}},
            {"id": "11", "name": "2", "role": "material", "from": {"block": "2", "port": "outlet"}, "to": {"block": "3", "port": "inlet"}},
        ],
    }
    _, run, st, bl = solve(doc)
    assert run.converged, run.warnings
    assert st["11"].vapour_fraction == pytest.approx(0.5, abs=1e-3)
    assert bl["4"].extra["residual"] < 1e-3


def test_sheet_connector_handoff_and_mapping_threshold_warning():
    doc = {
        "format": "risol-model",
        "version": 2,
        "components": _base_components(),
        "environment": {"propertyPackage": "Peng-Robinson"},
        "blocks": [
            {"id": "1", "tag": "F1", "unitOp": "source", "params": {}},
            {"id": "2", "tag": "SC-OUT", "unitOp": "sheet_connector", "params": {"pair_id": {"value": "LINK-A"}}},
            {"id": "3", "tag": "SC-IN", "unitOp": "sheet_connector", "params": {
                "pair_id": {"value": "LINK-A"},
                "mapping_threshold": _p(0.01),
                "component_map": {"value": "methane"},
            }},
            {"id": "4", "tag": "P1", "unitOp": "sink", "params": {}},
        ],
        "streams": [
            {"id": "10", "name": "1", "role": "material", "from": {"block": "1", "port": "outlet"}, "to": {"block": "2", "port": "inlet"},
             "spec": {"temperature": _p(300.0, "K"), "pressure": _p(5e5, "Pa"), "molarFlow": _p(2.0, "mol/s"), "composition": {"methane": 0.6, "propane": 0.4}}},
            {"id": "11", "name": "2", "role": "material", "from": {"block": "3", "port": "outlet"}, "to": {"block": "4", "port": "inlet"}},
        ],
    }
    _, run, st, _ = solve(doc)
    assert st["11"].molar_flow == pytest.approx(2.0, rel=1e-6)
    assert any(w.code == "W-SHEETMAP" and "propane" in w.message for w in run.warnings)
