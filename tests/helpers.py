"""Builders for small test models in the ``flowdraft-model`` v1 dialect, and a solve helper."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from risol import contract
from risol.events import Control, Events
from risol.flowsheet import Engine

ROOT = Path(__file__).resolve().parent.parent
CONTRACT = ROOT / "contract"
FIXTURE = CONTRACT / "feed-pump-heater-flash"
FIXTURE_HC = CONTRACT / "feed-pump-heater-flash-hc"
FIXTURE_COL = CONTRACT / "depropanizer"


def load_fixture(name: Path | str = FIXTURE, suffix: str = ".model.json") -> dict:
    return json.loads(Path(str(name) + suffix).read_text(encoding="utf-8"))


def block(bid: str, kind: str, params: dict | None = None, tag: str | None = None, ports: list[tuple[str, str]] | None = None) -> dict:
    """``params``: name -> value (SI, a user spec), or (value, unit, spec) for full control. ``ports``: (id, direction)."""
    ps = {}
    for name, v in (params or {}).items():
        if isinstance(v, tuple):
            value, unit, spec = v
        else:
            value, unit, spec = v, "-", True
        ps[name] = {"value": value, "unit": unit, "spec": spec}
    return {
        "id": bid, "tag": tag or f"B{bid}", "kind": kind, "params": ps,
        "ports": [{"id": pid, "direction": d, "kind": "material"} for pid, d in (ports or [])],
    }


def stream(sid: str, src: tuple[str, str] | None, dst: tuple[str, str] | None, name: str | None = None, **specs) -> dict:
    return {
        "id": sid, "name": name or sid, "role": "material",
        "from": {"block": src[0], "port": src[1]} if src else None,
        "to": {"block": dst[0], "port": dst[1]} if dst else None,
        "specs": specs,
    }


def feed_specs(T=300.0, P=101325.0, mol=1.0, **comp) -> dict:
    return {"T": T, "P": P, "flow_molar": mol, "composition": comp, "basis": "mole"}


def model(blocks: list[dict], streams: list[dict], comps=("water", "ethanol"), solver_options: dict | None = None, package: str | None = None) -> dict:
    m = {
        "format": "flowdraft-model", "version": 1, "units": "SI",
        "components": [{"id": c, "name": c} for c in comps],
        "blocks": blocks, "streams": streams,
    }
    return m


def solve(data: dict, **kw):
    """Run the engine on a model dict. Returns (engine, run summary, stream results, block results)."""
    mdl = contract.parse_model(copy.deepcopy(data))
    if kw.get("package"):
        mdl.environment = {"propertyPackage": kw.pop("package")}
    if kw.get("options"):
        mdl.solver_options = kw.pop("options")
    eng = Engine(mdl, Events(enabled=False), Control(), scope=kw.get("scope", "project"), target=kw.get("target"))
    run, streams, blocks = eng.run()
    return eng, run, streams, blocks


def codes(run) -> list[str]:
    return [w.code for w in run.warnings]
