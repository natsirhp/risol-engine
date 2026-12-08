"""R20 Constrained flowsheet optimiser (scipy SLSQP) with bounds, hold, constraints, and convergence history."""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
from scipy.optimize import minimize

from . import contract, scenario
from .events import Control, Events
from .flowsheet import Engine


def run_optimisation(model: contract.Model, cfg: dict[str, Any], control: Control | None = None) -> dict[str, Any]:
    """Run SLSQP optimisation on `model` using `cfg`:
    {
      "objective": {"path": "block:H-1.duty", "sense": "minimize" | "maximize"},
      "variables": [{"path": "stream:1.T", "lower": 280.0, "upper": 400.0, "initial": 320.0, "hold": false}],
      "constraints": [{"path": "stream:2.vapour_fraction", "kind": "ineq_min" | "ineq_max" | "eq", "target": 0.5}],
      "max_iterations": 30,
      "tolerance": 1e-4
    }
    """
    obj_cfg = cfg.get("objective") or {}
    obj_path = str(obj_cfg.get("path") or "")
    if not obj_path:
        raise ValueError("optimiser config requires objective.path")
    sense = str(obj_cfg.get("sense") or "minimize").lower()
    sign = -1.0 if sense == "maximize" else 1.0

    vars_all = list(cfg.get("variables") or [])
    active_vars = [v for v in vars_all if not v.get("hold", False)]
    held_vars = [v for v in vars_all if v.get("hold", False)]
    if not active_vars:
        raise ValueError("optimiser requires at least one non-held decision variable")

    constraints_cfg = list(cfg.get("constraints") or [])
    max_iter = int(cfg.get("max_iterations") or 30)
    tol = float(cfg.get("tolerance") or 1e-4)

    x0 = np.array([float(v["initial"]) for v in active_vars], dtype=float)
    bounds = [(float(v.get("lower", -1e12)), float(v.get("upper", 1e12))) for v in active_vars]

    history: list[dict[str, Any]] = []
    eval_cache: dict[tuple[float, ...], tuple[float, list[float], bool]] = {}

    def _evaluate(x: np.ndarray) -> tuple[float, list[float], bool]:
        key = tuple(round(float(xi), 12) for xi in x)
        if key in eval_cache:
            return eval_cache[key]
        if control is not None:
            control.check()
        m = copy.deepcopy(model)
        for v in held_vars:
            if "initial" in v and v["initial"] is not None:
                scenario.apply(m, v["path"], float(v["initial"]))
        for v, xi in zip(active_vars, x):
            scenario.apply(m, v["path"], float(xi))
        eng = Engine(m, Events(enabled=False), control or Control())
        run, streams, blocks = eng.run()
        raw_obj = scenario.read(obj_path, m, streams, blocks)
        obj_val = float(raw_obj) if raw_obj is not None else 1e12
        c_vals: list[float] = []
        for c in constraints_cfg:
            cv = scenario.read(c["path"], m, streams, blocks)
            c_vals.append(float(cv) if cv is not None else 0.0)
        res_tuple = (obj_val, c_vals, bool(run.converged))
        eval_cache[key] = res_tuple
        return res_tuple

    def _record(x: np.ndarray) -> None:
        obj_val, c_vals, conv = _evaluate(x)
        max_viol = 0.0
        for c, cv in zip(constraints_cfg, c_vals):
            tgt = float(c["target"])
            kind = c.get("kind", "eq")
            if kind == "eq":
                max_viol = max(max_viol, abs(cv - tgt))
            elif kind == "ineq_min":
                max_viol = max(max_viol, max(0.0, tgt - cv))
            elif kind == "ineq_max":
                max_viol = max(max_viol, max(0.0, cv - tgt))
        history.append({
            "iteration": len(history) + 1,
            "objective": obj_val,
            "max_violation": max_viol,
            "converged": conv,
            "variables": {v["path"]: float(xi) for v, xi in zip(active_vars, x)},
        })

    def fun(x: np.ndarray) -> float:
        obj_val, _, _ = _evaluate(x)
        return sign * obj_val

    scipy_cons = []
    for idx_c, c in enumerate(constraints_cfg):
        tgt = float(c["target"])
        kind = c.get("kind", "eq")
        if kind == "eq":
            scipy_cons.append({"type": "eq", "fun": lambda x, i=idx_c, t=tgt: _evaluate(x)[1][i] - t})
        elif kind == "ineq_min":
            scipy_cons.append({"type": "ineq", "fun": lambda x, i=idx_c, t=tgt: _evaluate(x)[1][i] - t})
        else:
            scipy_cons.append({"type": "ineq", "fun": lambda x, i=idx_c, t=tgt: t - _evaluate(x)[1][i]})

    _record(x0)
    res = minimize(
        fun,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=scipy_cons,
        callback=_record,
        options={"ftol": tol, "maxiter": max_iter},
    )
    opt_obj, _, _ = _evaluate(res.x)
    return {
        "format": "risol-optimisation",
        "version": 1,
        "success": bool(res.success),
        "message": str(res.message),
        "iterations": len(history),
        "objective": float(opt_obj),
        "sense": sense,
        "variables": {v["path"]: float(xi) for v, xi in zip(active_vars, res.x)},
        "held": {v["path"]: float(v["initial"]) for v in held_vars if v.get("initial") is not None},
        "history": history,
    }
