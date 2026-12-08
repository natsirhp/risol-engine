"""The FlowDraft <-> RiSol contract: reading model files, writing results files (spec §10.10, round 3d).

Two model dialects are read and one is chosen for the results:

* ``flowdraft-model`` version 1 (what FlowDraft exports today, ``app/docs/flowsheet-model.md``) -> results are
  written as ``flowdraft-results`` version 1, which ``flowdraft --apply-results`` imports.
* ``risol-model`` version 2 (round 3d: ``unitOp``, ``spec``, ``{value, siValue, unit, state}`` quantities,
  ``environment``, ``unitSet``, ``solverOptions``) -> results are written as ``risol-results`` version 2.

Everything inside the engine is SI (K, Pa, mol/s, W).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import units_si

V1_MODEL, V1_RESULTS = "flowdraft-model", "flowdraft-results"
V2_MODEL, V2_RESULTS = "risol-model", "risol-results"

# FlowDraft block kind -> SimData catalogue key (round 3d stage A, item 3). Kinds without a key map to
# "generic" and are reported as not implemented.
KIND_TO_UNITOP = {
    "source": "source",
    "sink": "sink",
    "mixer": "mixer",
    "splitter": "splitter",
    "flash": "flash_tank",
    "heater": "heater",
    "cooler": "cooler",
    "heat_exchanger": "heat_exchanger_2side",
    "pump": "pump",
    "compressor": "compressor",
    "expander": "expander",
    "valve": "valve_jt",
    "column": "column",
    "reactor": "reactor_conversion",
    "recycle": "recycle",
    "adjust": "solver",
    "generic": "generic",
}

# Stream spec keys: both dialects' names -> (internal field, SimData quantity)
SPEC_KEYS = {
    "T": ("temperature", "temperature"), "temperature": ("temperature", "temperature"),
    "P": ("pressure", "pressure"), "pressure": ("pressure", "pressure"),
    "flow_molar": ("molar_flow", "molar_flow"), "molar_flow": ("molar_flow", "molar_flow"), "molarFlow": ("molar_flow", "molar_flow"),
    "flow_mass": ("mass_flow", "mass_flow"), "mass_flow": ("mass_flow", "mass_flow"), "massFlow": ("mass_flow", "mass_flow"),
    "vapour_fraction": ("vapour_fraction", "fraction"), "vapor_fraction": ("vapour_fraction", "fraction"), "vapourFraction": ("vapour_fraction", "fraction"),
    "H": ("enthalpy", "molar_enthalpy"), "enthalpy": ("enthalpy", "molar_enthalpy"), "molarEnthalpy": ("enthalpy", "molar_enthalpy"),
    "S": ("entropy", "molar_entropy"), "entropy": ("entropy", "molar_entropy"), "molarEntropy": ("entropy", "molar_entropy"),
    "std_liquid_vol_flow": ("std_liquid_vol_flow", "volumetric_flow"), "stdLiquidVolFlow": ("std_liquid_vol_flow", "volumetric_flow"),
}


class ContractError(ValueError):
    """The model file is not a valid model."""


@dataclass
class Param:
    name: str
    value: float | None  # SI (None = empty)
    unit: str
    state: str  # empty | user_specified | calculated_overwritable | ...
    text: str | None = None

    @property
    def specified(self) -> bool:
        return self.state == "user_specified" and (self.value is not None or bool(self.text))


@dataclass
class PortDef:
    id: str
    direction: str  # inlet | outlet | bidirectional
    kind: str  # material | energy | signal | any
    label: str = ""
    role: str = ""
    multi: bool | None = None
    required: bool | None = None


@dataclass
class Block:
    id: str
    tag: str
    unit_op: str  # SimData catalogue key
    kind: str  # the kind or unitOp as written in the file
    params: dict[str, Param]
    ports: list[PortDef]
    config: dict = field(default_factory=dict)  # structured settings of a column (``column`` object, E2)

    def param(self, *names: str) -> Param | None:
        for n in names:
            if n in self.params:
                return self.params[n]
        return None

    def spec(self, *names: str) -> float | None:
        """SI value of the first of ``names`` that the user specified."""
        p = self.param(*names)
        return p.value if p is not None and p.specified else None

    @property
    def label(self) -> str:
        return self.tag or self.id


@dataclass
class End:
    block: str
    port: str | None


@dataclass
class StreamSpec:
    temperature: float | None = None
    pressure: float | None = None
    molar_flow: float | None = None
    mass_flow: float | None = None
    std_liquid_vol_flow: float | None = None
    vapour_fraction: float | None = None
    enthalpy: float | None = None
    entropy: float | None = None
    composition: dict[str, float] = field(default_factory=dict)
    component_flows: dict[str, float] = field(default_factory=dict)
    basis: str = "mole"

    def empty(self) -> bool:
        return (
            self.temperature is None and self.pressure is None and self.molar_flow is None and self.mass_flow is None
            and self.std_liquid_vol_flow is None and self.vapour_fraction is None and self.enthalpy is None
            and self.entropy is None and not self.composition and not self.component_flows
        )


@dataclass
class Stream:
    id: str
    name: str
    role: str  # material | energy | signal
    src: End | None
    dst: End | None
    spec: StreamSpec

    @property
    def label(self) -> str:
        return self.name or self.id


@dataclass
class Model:
    dialect: str  # "flowdraft-v1" | "risol-v2"
    components: list[dict]  # {id, name, cas?}
    blocks: list[Block]
    streams: list[Stream]
    environment: dict = field(default_factory=dict)
    unit_set: str = "SI"
    solver_options: dict = field(default_factory=dict)
    custom_units: dict = field(default_factory=dict)  # SimData quantity -> unit, the "Custom" unit set
    reaction_sets: dict = field(default_factory=dict)  # named reaction sets (id/name -> list[dict] or str)

    @property
    def calorie(self) -> str:
        return ((self.environment or {}).get("options") or {}).get("calorie") or "IT"

    def units(self) -> units_si.UnitSet:
        return units_si.UnitSet(self.unit_set, self.custom_units)

    @property
    def package(self) -> str:
        return self.environment.get("propertyPackage") or "Peng-Robinson"

    def block(self, bid: str) -> Block | None:
        return next((b for b in self.blocks if b.id == bid), None)

    def results_format(self) -> str:
        return V2_RESULTS if self.dialect == "risol-v2" else V1_RESULTS


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def _num(v: Any, quantity: str | None = None) -> float | None:
    """A number from a plain number or a ``{value, siValue, unit}`` object, in SI."""
    if v is None:
        return None
    if isinstance(v, bool):
        raise ContractError(f"{v!r} is not a number")
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, dict):
        if v.get("siValue") is not None:
            return float(v["siValue"])
        if v.get("value") is None:
            return None
        val = float(v["value"])
        unit = v.get("unit")
        return units_si.to_si(val, unit, quantity) if unit else val
    raise ContractError(f"{v!r} is not a number or a quantity")


def _spec(d: dict | None) -> StreamSpec:
    s = StreamSpec()
    for key, val in (d or {}).items():
        if key == "composition":
            if isinstance(val, dict):
                s.composition = {k: float(_num(v) or 0.0) for k, v in val.items()}
            elif isinstance(val, list):  # [{"component": ..., "fraction": ...}]
                s.composition = {e["component"]: float(e["fraction"]) for e in val}
        elif key in ("component_flows", "componentFlows"):
            if isinstance(val, dict):
                s.component_flows = {k: float(_num(v) or 0.0) for k, v in val.items()}
            elif isinstance(val, list):
                s.component_flows = {e["component"]: float(e["fraction"]) for e in val}
        elif key == "basis":
            s.basis = val or "mole"
        elif key in SPEC_KEYS:
            attr, quantity = SPEC_KEYS[key]
            setattr(s, attr, _num(val, quantity))
    return s


def _end(d: dict | None) -> End | None:
    if not d or d.get("block") is None:
        return None
    return End(str(d["block"]), d.get("port"))


def _param(name: str, d: Any, v2: bool) -> Param:
    if not isinstance(d, dict):
        if isinstance(d, str):
            return Param(name, None, "", "user_specified", d)
        return Param(name, _num(d), "", "user_specified" if d is not None else "empty")
    if isinstance(d.get("value"), str) or (d.get("text") is not None and d.get("value") is None and d.get("siValue") is None):
        txt = str(d.get("text") if d.get("text") is not None else d.get("value"))
        state = d.get("state") or ("user_specified" if txt else "empty")
        return Param(name, None, d.get("unit") or "", state, txt)
    value = _num(d, None) if d.get("siValue") is not None or not d.get("unit") else d.get("value")
    if v2:
        state = d.get("state") or ("user_specified" if value is not None else "empty")
        if d.get("siValue") is not None:
            value = float(d["siValue"])
        elif value is not None:
            value = float(value)
    else:  # v1: "spec": true = the person's input, false = to be calculated
        if value is None:
            state = "empty" if d.get("spec", True) else "calculated_overwritable"
        else:
            state = "user_specified" if d.get("spec", True) else "calculated_overwritable"
    return Param(name, value, d.get("unit") or "", state, d.get("text"))


def parse_model(data: dict) -> Model:
    fmt, ver = data.get("format"), data.get("version")
    if fmt == V1_MODEL:
        v2 = False
        if ver != 1:
            raise ContractError(f"{V1_MODEL} version {ver} is not supported (expected 1)")
    elif fmt == V2_MODEL:
        v2 = True
        if ver != 2:
            raise ContractError(f"{V2_MODEL} version {ver} is not supported (expected 2)")
    else:
        raise ContractError(f'Expected format "{V1_MODEL}" or "{V2_MODEL}", found "{fmt}".')
    try:
        return _parse_body(data, v2)
    except ContractError:
        raise
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        raise ContractError(f"The model file is malformed: {type(e).__name__}: {e}") from e


def _parse_body(data: dict, v2: bool) -> Model:
    for key in ("blocks", "streams"):
        if not isinstance(data.get(key), list):
            raise ContractError(f'The model has no "{key}" list')
    env = data.get("environment") or {}
    units_si.set_calorie((env.get("options") or {}).get("calorie"))  # before any value with a unit is read
    blocks: list[Block] = []
    for b in data.get("blocks", []):
        kind = b.get("unitOp") if v2 else b.get("kind")
        unit_op = kind if v2 else KIND_TO_UNITOP.get(kind or "generic", kind or "generic")
        ports = [
            PortDef(p["id"], p.get("direction", "bidirectional"), p.get("kind", "any"), p.get("label", ""), p.get("role", ""), p.get("multi"), p.get("required"))
            for p in b.get("ports", [])
        ]
        blocks.append(
            Block(str(b["id"]), b.get("tag") or "", unit_op or "generic", kind or "generic", {n: _param(n, p, v2) for n, p in (b.get("params") or {}).items()}, ports, dict(b.get("column") or {}))
        )
    streams: list[Stream] = []
    for s in data.get("streams", []):
        streams.append(
            Stream(str(s["id"]), s.get("name") or "", s.get("role", "material"), _end(s.get("from")), _end(s.get("to")), _spec(s.get("spec") if v2 else s.get("specs")))
        )
    ids = [b.id for b in blocks]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ContractError(f"Duplicate block id(s): {', '.join(dup)}")
    sids = [s.id for s in streams]
    dup = sorted({i for i in sids if sids.count(i) > 1})
    if dup:
        raise ContractError(f"Duplicate stream id(s): {', '.join(dup)}")
    for s in streams:
        for end in (s.src, s.dst):
            if end is not None and end.block not in ids:
                raise ContractError(f"Stream {s.id} refers to unknown block {end.block}")
    return Model(
        dialect="risol-v2" if v2 else "flowdraft-v1",
        components=list(data.get("components", [])),
        blocks=blocks,
        streams=streams,
        environment=env,
        unit_set=data.get("unitSet") or data.get("units") or "SI",
        solver_options=data.get("solverOptions") or {},
        custom_units=dict(data.get("customUnits") or {}),
        reaction_sets=dict(data.get("reactionSets") or data.get("reaction_sets") or {}),
    )


def load_model(path: str | Path) -> Model:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise ContractError(f"Model file not found: {path}") from e
    except json.JSONDecodeError as e:
        raise ContractError(f"Model file is not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise ContractError("A model file is a JSON object.")
    return parse_model(data)


# ---------------------------------------------------------------------------
# Writing results
# ---------------------------------------------------------------------------

def unit_value(value: float | None, quantity: str, uset: units_si.UnitSet | None = None, state: str = "calculated_locked") -> dict | None:
    """The v2 ``UnitValue`` shape: the value in the unit set's unit, the SI value, that unit and the state."""
    if value is None:
        return None
    uset = uset or units_si.UnitSet("SI")
    value = float(value)
    if quantity == "molecular_weight":
        value /= 1000.0  # the engine carries g/mol; the SimData quantity is kg/mol (so kg/kmol shows the same number as g/mol)
    shown, unit = uset.show(value, quantity)
    return {"value": shown, "siValue": value, "unit": unit, "state": state}


def extra_value(name: str, value: Any, uset: units_si.UnitSet | None = None):
    """An extra result field in the v2 shape (numbers become UnitValues, nested dicts recurse, text stays text)."""
    uset = uset or units_si.UnitSet("SI")
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return unit_value(float(value), uset.quantity_of(name), uset)
    if isinstance(value, dict):
        sub_q = "fraction" if name.endswith("_composition") else None
        return {k: extra_value(sub_q or k, v, uset) for k, v in value.items()}
    if isinstance(value, list):
        return [extra_value(name, v, uset) for v in value]
    return value


@dataclass
class StreamResult:
    id: str
    status: str = "solved"  # solved | approximate | failed | empty
    T: float | None = None
    P: float | None = None
    molar_flow: float | None = None
    mass_flow: float | None = None
    vapour_fraction: float | None = None
    composition: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)  # enthalpy_molar, phase breakdown, transport, speciation, ...
    messages: list[str] = field(default_factory=list)


@dataclass
class BlockResult:
    id: str
    status: str = "solved"  # solved | approximate | failed | skipped
    duty: float | None = None  # W, heat added to the process fluid is positive
    power: float | None = None  # W, shaft power into the fluid is positive
    extra: dict[str, float | str] = field(default_factory=dict)
    messages: list[str] = field(default_factory=list)
    stages: list[dict] | None = None  # column: one row per stage (SI numbers)


@dataclass
class Warning:
    code: str
    object: str
    message: str
    severity: str  # info | warning | error
    target: str | None = None  # a stream or block id, for FlowDraft's click-to-select


@dataclass
class RunSummary:
    converged: bool = True
    iterations: int = 0
    wall_time_ms: int = 0
    aborted: bool = False
    residual: float = 0.0
    warnings: list[Warning] = field(default_factory=list)

    def overall(self) -> str:
        if any(w.severity == "error" for w in self.warnings) or not self.converged:
            return "error" if any(w.severity == "error" for w in self.warnings) else "warning"
        return "warning" if any(w.severity == "warning" for w in self.warnings) else "converged"


def results_json(model: Model, run: RunSummary, streams: dict[str, StreamResult], blocks: dict[str, BlockResult], fmt: str | None = None) -> dict:
    fmt = fmt or model.results_format()
    if fmt == V2_RESULTS:
        return _results_v2(run, streams, blocks, model.units())
    return _results_v1(run, streams, blocks)


def _round(v: float | None) -> float | None:
    return None if v is None else float(v)


def _results_v1(run: RunSummary, streams: dict[str, StreamResult], blocks: dict[str, BlockResult]) -> dict:
    out_streams = {}
    for sid, r in streams.items():
        if r.status == "empty":
            continue
        d: dict[str, Any] = {}
        for key, val in (("T", r.T), ("P", r.P), ("flow_molar", r.molar_flow), ("flow_mass", r.mass_flow), ("vapour_fraction", r.vapour_fraction)):
            if val is not None:
                d[key] = _round(val)
        if r.composition:
            d["composition"] = {k: float(v) for k, v in r.composition.items()}
        d.update(r.extra)
        d["status"] = r.status
        out_streams[sid] = d
    out_blocks = {}
    for bid, r in blocks.items():
        d = {}
        if r.duty is not None:
            d["duty"] = _round(r.duty)
        if r.power is not None:
            d["power"] = _round(r.power)
        d.update(r.extra)
        if r.stages is not None:
            d["stages"] = r.stages
        d["status"] = r.status if not r.messages else f"{r.status}: {r.messages[0]}"
        out_blocks[bid] = d
    messages = [{"level": w.severity if w.severity in ("info", "warning", "error") else "warning", "text": w.message, **({"target": w.target} if w.target else {})} for w in run.warnings]
    return {
        "format": V1_RESULTS,
        "version": 1,
        "status": run.overall(),
        "messages": messages,
        "streams": out_streams,
        "blocks": out_blocks,
    }


def _stage_row_v2(row: dict, uset: units_si.UnitSet) -> dict:
    out: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, dict):  # composition: component -> fraction
            out[k] = {c: unit_value(float(f), "fraction", uset) for c, f in v.items()}
        else:
            out[k] = v if k == "stage" else extra_value(k, v, uset)
    return out


def _results_v2(run: RunSummary, streams: dict[str, StreamResult], blocks: dict[str, BlockResult], uset: units_si.UnitSet) -> dict:
    out_streams = {}
    for sid, r in streams.items():
        if r.status == "empty":
            continue
        d: dict[str, Any] = {}
        for key, val, q in (
            ("temperature", r.T, "temperature"), ("pressure", r.P, "pressure"), ("molarFlow", r.molar_flow, "molar_flow"),
            ("massFlow", r.mass_flow, "mass_flow"), ("vapourFraction", r.vapour_fraction, "fraction"),
        ):
            uv = unit_value(val, q, uset)
            if uv:
                d[key] = uv
        if r.composition:
            d["composition"] = {k: unit_value(v, "fraction", uset) for k, v in r.composition.items()}
        for k, v in r.extra.items():
            d[k] = extra_value(k, v, uset)
        d["status"] = r.status
        d["messages"] = [uset.localise(m) for m in r.messages]
        out_streams[sid] = d
    out_blocks = {}
    for bid, r in blocks.items():
        d = {}
        if r.duty is not None:
            d["duty"] = unit_value(r.duty, "energy_rate", uset)
        if r.power is not None:
            d["power"] = unit_value(r.power, "power", uset)
        for k, v in r.extra.items():
            d[k] = extra_value(k, v, uset)
        if r.stages is not None:
            d["stages"] = [_stage_row_v2(row, uset) for row in r.stages]
        d["status"] = r.status
        d["messages"] = [uset.localise(m) for m in r.messages]
        out_blocks[bid] = d
    return {
        "format": V2_RESULTS,
        "version": 2,
        "unitSet": uset.name,
        "run": {
            "converged": run.converged,
            "iterations": run.iterations,
            "wallTimeMs": run.wall_time_ms,
            "aborted": run.aborted,
            "residual": float(run.residual),
            "warnings": [{"code": w.code, "object": w.object, "message": uset.localise(w.message), "severity": w.severity} for w in run.warnings],
        },
        "streams": out_streams,
        "blocks": out_blocks,
    }


def write_results(path: str | Path, doc: dict) -> None:
    Path(path).write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
