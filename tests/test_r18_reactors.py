"""Tests for R18: Conversion, Equilibrium, Gibbs, CSTR, and PFR reactors using SimData thermochemistry."""
from __future__ import annotations

import json
import math
import pytest

from tests.helpers import solve


def _p(val, unit=""):
    return {"value": val, "unit": unit, "siValue": val}


def _wgs_components():
    return [
        {"id": "carbon monoxide", "name": "carbon monoxide", "cas": "630-08-0"},
        {"id": "water", "name": "water", "cas": "7732-18-5"},
        {"id": "carbon dioxide", "name": "carbon dioxide", "cas": "124-38-9"},
        {"id": "hydrogen", "name": "hydrogen", "cas": "1333-74-0"},
    ]


def _reactor_model(unit_op: str, params: dict, T_in: float = 600.0, P_in: float = 5e5):
    return {
        "format": "risol-model",
        "version": 2,
        "components": _wgs_components(),
        "environment": {"propertyPackage": "Peng-Robinson"},
        "blocks": [
            {"id": "1", "tag": "FEED", "unitOp": "source", "params": {}},
            {"id": "2", "tag": "R-101", "unitOp": unit_op, "params": params},
            {"id": "3", "tag": "PROD", "unitOp": "sink", "params": {}},
        ],
        "streams": [
            {
                "id": "10",
                "name": "1",
                "role": "material",
                "from": {"block": "1", "port": "outlet"},
                "to": {"block": "2", "port": "inlet"},
                "spec": {
                    "temperature": _p(T_in, "K"),
                    "pressure": _p(P_in, "Pa"),
                    "molarFlow": _p(2.0, "mol/s"),
                    "composition": {"carbon monoxide": 0.5, "water": 0.5, "carbon dioxide": 0.0, "hydrogen": 0.0},
                },
            },
            {"id": "11", "name": "2", "role": "material", "from": {"block": "2", "port": "outlet"}, "to": {"block": "3", "port": "inlet"}},
        ],
    }


def test_reactor_conversion_wgs():
    doc = _reactor_model(
        "reactor_conversion",
        {
            "reaction_set": {"value": "carbon monoxide + water -> carbon dioxide + hydrogen"},
            "conversion": _p(0.8),
            "outlet_temperature": _p(650.0, "K"),
        },
    )
    _, run, st, bl = solve(doc)
    assert run.converged, run.warnings
    out = st["11"]
    assert out.molar_flow == pytest.approx(2.0, rel=1e-6)
    assert out.composition["carbon monoxide"] == pytest.approx(0.1, rel=1e-5)
    assert out.composition["carbon dioxide"] == pytest.approx(0.4, rel=1e-5)
    assert out.composition["hydrogen"] == pytest.approx(0.4, rel=1e-5)
    # WGS is exothermic (~ -41.2 kJ/mol at 298 K) -> negative heat_of_reaction
    assert bl["2"].extra["heat_of_reaction"] < -30_000.0


def test_reactor_equilibrium_wgs():
    doc = _reactor_model(
        "reactor_equilibrium",
        {
            "reaction_set": {"value": "carbon monoxide + water -> carbon dioxide + hydrogen"},
            "outlet_temperature": _p(700.0, "K"),
        },
    )
    _, run, st, bl = solve(doc)
    assert run.converged, run.warnings
    out = st["11"]
    # At 700 K, WGS equilibrium strongly favours CO2 + H2 (> 80% conversion)
    assert out.composition["carbon dioxide"] > 0.35
    assert out.composition["carbon dioxide"] == pytest.approx(out.composition["hydrogen"], rel=1e-4)


def test_reactor_gibbs_minimisation_conserves_atoms():
    doc = _reactor_model(
        "reactor_gibbs",
        {"temperature": _p(800.0, "K")},
    )
    _, run, st, bl = solve(doc)
    assert run.converged, run.warnings
    out = st["11"]
    # Atom balances: C = 1.0 mol/s, O = 2.0 mol/s, H = 2.0 mol/s
    c_out = out.molar_flow * (out.composition["carbon monoxide"] + out.composition["carbon dioxide"])
    h_out = out.molar_flow * 2.0 * (out.composition["water"] + out.composition["hydrogen"])
    assert c_out == pytest.approx(1.0, rel=1e-4)
    assert h_out == pytest.approx(2.0, rel=1e-4)
    assert out.composition["carbon dioxide"] > 0.25


def test_reactor_cstr_and_pfr_kinetics():
    rxn_json = json.dumps([
        {
            "equation": "carbon monoxide + water -> carbon dioxide + hydrogen",
            "A": 5.0,
            "Ea": 10000.0,
            "orders": {"carbon monoxide": 1.0},
        }
    ])
    doc_cstr = _reactor_model("reactor_cstr", {"volume": _p(0.2, "m3"), "temperature": _p(600.0, "K"), "reaction_set": {"value": rxn_json}})
    doc_pfr = _reactor_model("reactor_pfr", {"volume": _p(0.2, "m3"), "temperature": _p(600.0, "K"), "reaction_set": {"value": rxn_json}})
    _, r_c, st_c, _ = solve(doc_cstr)
    _, r_p, st_p, _ = solve(doc_pfr)
    assert r_c.converged, r_c.warnings
    assert r_p.converged, r_p.warnings
    # For first-order positive kinetics at equal volume, PFR conversion > CSTR conversion
    assert st_p["11"].composition["carbon dioxide"] > st_c["11"].composition["carbon dioxide"] > 0.0
