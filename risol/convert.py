"""v1 -> v2 model conversion (``flowdraft-model`` v1 to ``risol-model`` v2, round 3d).

FlowDraft will export v2 itself once round 3d stage A is done; until then this converter lets the engine and its
tests work with the v2 dialect against the fixture FlowDraft really exports today.
"""
from __future__ import annotations

import copy

from .contract import KIND_TO_UNITOP

DEFAULT_ENVIRONMENT = {
    "id": "env-1",
    "name": "Environment 1",
    "propertyPackage": "Peng-Robinson",
    "packageMode": "predefined",
    "options": {"checkFreezeOut": False, "freezeOutDelta_K": 5.0, "phaseTolerancePct": 0.1, "emulsionEnabled": False},
}
DEFAULT_SOLVER_OPTIONS = {"maxIterations": 100, "tolerance": 1e-6, "recycleAcceleration": "wegstein", "timeoutSeconds": 600}

QUANTITY = {"T": "temperature", "P": "pressure", "flow_molar": "molar_flow", "flow_mass": "mass_flow"}
V2_NAME = {"T": "temperature", "P": "pressure", "flow_molar": "molarFlow", "flow_mass": "massFlow", "vapour_fraction": "vapourFraction"}
SI_SYMBOL = {"temperature": "K", "pressure": "Pa", "molar_flow": "mol/s", "mass_flow": "kg/s", "fraction": "-"}


def _uv(value, unit: str, state: str) -> dict:
    return {"value": value, "siValue": value, "unit": unit, "state": state}


def v1_to_v2(model: dict) -> dict:
    """The same flowsheet in the v2 dialect (values stay in SI, so ``value == siValue`` and the unit is the SI symbol)."""
    assert model["format"] == "flowdraft-model" and model["version"] == 1
    out = {
        "format": "risol-model",
        "version": 2,
        "components": copy.deepcopy(model.get("components", [])),
        "environment": copy.deepcopy(DEFAULT_ENVIRONMENT),
        "unitSet": "SI",
        "solverOptions": copy.deepcopy(DEFAULT_SOLVER_OPTIONS),
        "blocks": [],
        "streams": [],
    }
    for b in model["blocks"]:
        params = {}
        for name, p in b.get("params", {}).items():
            if p.get("value") is None:
                state = "empty" if p.get("spec", True) else "calculated_overwritable"
            else:
                state = "user_specified" if p.get("spec", True) else "calculated_overwritable"
            params[name] = {"value": p.get("value"), "siValue": p.get("value"), "unit": p.get("unit", "-"), "state": state}
        blk = {
                "id": b["id"],
                "tag": b.get("tag", ""),
                "unitOp": KIND_TO_UNITOP.get(b.get("kind", "generic"), "generic"),
                "params": params,
                "ports": [{**p, "role": "", "multi": False, "required": p.get("kind") == "material" and p.get("direction") != "bidirectional"} for p in b.get("ports", [])],
        }
        if b.get("column"):
            blk["column"] = copy.deepcopy(b["column"])
        out["blocks"].append(blk)
    for s in model["streams"]:
        spec = {}
        for k, v in (s.get("specs") or {}).items():
            if k == "composition":
                spec["composition"] = {c: _uv(x, "-", "user_specified") for c, x in v.items()}
            elif k == "basis":
                spec["basis"] = v
            elif k in V2_NAME:
                q = QUANTITY.get(k, "fraction")
                spec[V2_NAME[k]] = _uv(v, SI_SYMBOL[q], "user_specified")
        out["streams"].append({"id": s["id"], "name": s.get("name", ""), "role": s["role"], "from": s.get("from"), "to": s.get("to"), "spec": spec})
    return out
