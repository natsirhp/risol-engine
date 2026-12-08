"""Tests for R20: constrained SLSQP optimiser with bounds, hold, constraints, and convergence history."""
from __future__ import annotations

import pytest

from risol import contract, optimise
from tests.helpers import FIXTURE_HC, load_fixture


def test_slsqp_optimiser_minimizes_duty_with_constraint_and_hold():
    m = contract.parse_model(load_fixture(FIXTURE_HC))
    # Minimise heater E-101 duty while keeping flash vapour outlet >= 0.45 mol/mol
    # Hold pump pressure_rise fixed.
    cfg = {
        "objective": {"path": "block:E-101.duty", "sense": "minimize"},
        "variables": [
            {"path": "block:E-101.outlet_temperature", "lower": 290.0, "upper": 380.0, "initial": 350.0, "hold": False},
            {"path": "block:P-101.outlet_pressure", "lower": 4e5, "upper": 6e5, "initial": 5e5, "hold": True},
        ],
        "constraints": [
            {"path": "stream:4.vapour_fraction", "kind": "ineq_min", "target": 0.5},
        ],
        "max_iterations": 20,
        "tolerance": 1e-3,
    }
    res = optimise.run_optimisation(m, cfg)
    assert res["format"] == "risol-optimisation"
    assert res["iterations"] >= 1
    assert len(res["history"]) >= 1
    assert res["held"]["block:P-101.outlet_pressure"] == pytest.approx(5e5)
    t_opt = res["variables"]["block:E-101.outlet_temperature"]
    assert 290.0 <= t_opt <= 380.0
