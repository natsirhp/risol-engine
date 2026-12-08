"""Scenario tool: run one base model many times with changed inputs and collect the answers in a single table.

    python -m risol scenario MODEL.json --sweep "block:T-101.reflux_ratio=1.5,2,2.5" --sweep "stream:1.T=330,350" \\
        --output "stream:2.composition.propane" --output "block:T-101.reboiler_duty" --csv table.csv --json table.json
    python -m risol scenario MODEL.json --cases cases.csv --csv table.csv        # one row of settings per case

* Two or more ``--sweep`` options give the full grid (the first one varies slowest). ``--cases`` reads a CSV (header = the
  paths below) or a JSON list of ``{path: value}`` objects, one case per row. Both can be combined: every case row is
  run at every grid point.
* Paths address things by id or by tag/name, and are resolved on the parsed model, so they work for both model dialects:
  ``block:<id|tag>.<param>``            a block parameter (``outlet_temperature``, ``reflux_ratio``, ``efficiency`` ...)
  ``block:<id|tag>.column.<a.b.0.c>``    inside a column's ``column`` object (``column.specs.0.value``, ``column.pressure.condenser``)
  ``stream:<id|name>.<T|P|flow_molar|flow_mass|vapour_fraction>`` and ``stream:<id|name>.composition.<component>``
  A value is a number in SI, or a number with a unit symbol from SimData (``"5 bar(g)"``, ``"80 °C"``).
* Outputs use the same paths: ``stream:<id>.T``, ``stream:<id>.composition.<c>``, ``stream:<id>.enthalpy_flow``,
  ``block:<id>.duty``, ``block:<id>.power``, ``block:<id>.<extra>`` and ``block:<id>.stages.<n>.<T|P|L|V|x.<c>|y.<c>>``.
  Without ``--output`` the table has T, P and molar flow of every stream and the duty / power of every block.
* A case that fails to solve is a row with its status and first message; the other cases still run.
* The table is written as CSV and as JSON (``risol-scenarios`` v1). All numbers are SI.
"""
from __future__ import annotations

import copy
import csv
import itertools
import json
import re
import time
from pathlib import Path
from typing import Any

from . import simdata, units_si
from .contract import SPEC_KEYS, Model, Param
from .events import Aborted, Control, Events
from .flowsheet import Engine

FORMAT = "risol-scenarios"


class ScenarioError(ValueError):
    """The scenario definition is wrong (bad path, unknown parameter, unreadable cases file)."""


# -- paths -----------------------------------------------------------------

def _split(path: str) -> tuple[str, str, list[str]]:
    m = re.fullmatch(r"(block|stream):([^.]+)\.(.+)", path.strip())
    if not m:
        raise ScenarioError(f'"{path}" is not a path; use block:<id or tag>.<name> or stream:<id or name>.<name>')
    return m.group(1), m.group(2), m.group(3).split(".")


def _block(model: Model, key: str):
    for b in model.blocks:
        if b.id == key or b.tag == key:
            return b
    raise ScenarioError(f'no block "{key}" (give a block id or tag)')


def _stream(model: Model, key: str):
    for s in model.streams:
        if s.id == key or s.name == key:
            return s
    raise ScenarioError(f'no stream "{key}" (give a stream id or name)')


def _value(raw: Any, quantity: str | None) -> float:
    """A number from ``2.5``, ``"2.5"`` or ``"5 bar(g)"`` in SI."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    text = str(raw).strip()
    m = re.fullmatch(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(.*)", text)
    if not m:
        raise ScenarioError(f'"{raw}" is not a number')
    num, unit = float(m.group(1)), m.group(2).strip()
    if not unit:
        return num
    try:
        return units_si.to_si(num, unit, quantity)
    except KeyError:
        try:
            return units_si.to_si(num, unit, None)
        except KeyError as e:
            raise ScenarioError(f'unknown unit "{unit}" in "{raw}"') from e


def _setting(raw: Any) -> Any:
    """A column setting: a number (with an optional unit) or, failing that, text such as a component name."""
    try:
        return _value(raw, None)
    except ScenarioError:
        return str(raw)


def _param_quantity(block, name: str) -> str | None:
    op = simdata.unitops().get(block.unit_op) or {}
    return next((p.get("quantity") for p in op.get("params", []) if p["id"] == name), None)


def apply(model: Model, path: str, raw: Any) -> None:
    kind, key, rest = _split(path)
    if kind == "block":
        b = _block(model, key)
        if rest[0] == "column":
            node: Any = b.config
            if not rest[1:]:
                raise ScenarioError(f"{path}: name a setting inside column")
            for part in rest[1:-1]:
                try:
                    node = node[int(part)] if isinstance(node, list) else node[part]
                except (KeyError, IndexError, ValueError, TypeError) as e:
                    raise ScenarioError(f"{path}: {part} does not exist in the column settings") from e
            last = rest[-1]
            try:
                if isinstance(node, list):
                    node[int(last)] = _setting(raw)
                else:
                    if last not in node:
                        raise KeyError(last)
                    node[last] = _setting(raw)
            except (KeyError, IndexError, ValueError, TypeError) as e:
                raise ScenarioError(f"{path}: {last} does not exist in the column settings") from e
            return
        name = ".".join(rest)
        q = _param_quantity(b, name)
        old = b.params.get(name)
        b.params[name] = Param(name, _value(raw, q), old.unit if old else "", "user_specified", old.text if old else None)
        return
    s = _stream(model, key)
    if rest[0] == "composition" and len(rest) == 2:
        s.spec.composition = dict(s.spec.composition)
        s.spec.composition[rest[1]] = _value(raw, None)
        return
    if len(rest) == 1 and rest[0] in SPEC_KEYS:
        attr, quantity = SPEC_KEYS[rest[0]]
        setattr(s.spec, attr, _value(raw, quantity))
        return
    raise ScenarioError(f"{path}: a stream setting is one of T, P, flow_molar, flow_mass, vapour_fraction or composition.<component>")


_STREAM_FIELDS = {"T": "T", "P": "P", "flow_molar": "molar_flow", "flow_mass": "mass_flow", "vapour_fraction": "vapour_fraction"}


def read(path: str, model: Model, streams: dict, blocks: dict) -> Any:
    kind, key, rest = _split(path)
    if kind == "stream":
        s = _stream(model, key)
        r = streams.get(s.id)
        if r is None or r.status == "empty":
            return None
        if rest[0] == "composition" and len(rest) == 2:
            return r.composition.get(rest[1])
        if len(rest) == 1 and rest[0] in _STREAM_FIELDS:
            return getattr(r, _STREAM_FIELDS[rest[0]])
        if len(rest) == 1 and rest[0] in r.extra:
            return r.extra[rest[0]]
        raise ScenarioError(f"{path}: unknown stream result {'.'.join(rest)}")
    b = _block(model, key)
    r = blocks.get(b.id)
    if r is None:
        return None
    if rest[0] == "stages":
        if r.stages is None:
            return None
        try:
            row: Any = r.stages[int(rest[1]) - 1]
            for part in rest[2:]:
                row = row[part]
            return row
        except (IndexError, KeyError, ValueError) as e:
            raise ScenarioError(f"{path}: no such stage result") from e
    if len(rest) == 1 and rest[0] in ("duty", "power", "status"):
        return getattr(r, rest[0])
    if len(rest) == 1 and rest[0] in r.extra:
        return r.extra[rest[0]]
    if r.status in ("failed", "skipped"):
        return None  # a block that did not solve has no results to read
    raise ScenarioError(f"{path}: unknown block result {'.'.join(rest)}")


# -- case definition -----------------------------------------------------------

def parse_sweep(text: str) -> tuple[str, list[str]]:
    path, sep, values = text.partition("=")
    if not sep or not values.strip():
        raise ScenarioError(f'"{text}" is not path=value1,value2,...')
    return path.strip(), [v.strip() for v in values.split(",") if v.strip()]


def read_cases(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    try:
        if p.suffix.lower() == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
                raise ScenarioError("a JSON cases file is a list of {path: value} objects")
            return data
        return [dict(r) for r in csv.DictReader(p.open(encoding="utf-8", newline=""))]
    except (OSError, json.JSONDecodeError) as e:
        raise ScenarioError(f"cannot read the cases file {path}: {e}") from e


def expand(sweeps: list[tuple[str, list[str]]], cases: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    grid = [dict(zip([p for p, _ in sweeps], combo)) for combo in itertools.product(*[v for _, v in sweeps])] if sweeps else [{}]
    rows = cases or [{}]
    out = [{**g, **c} for g in grid for c in rows]
    if not out or out == [{}]:
        raise ScenarioError("no cases: give --sweep and/or --cases")
    return out


def default_outputs(model: Model) -> list[str]:
    outs = []
    for s in model.streams:
        if s.role == "material":
            outs += [f"stream:{s.id}.T", f"stream:{s.id}.P", f"stream:{s.id}.flow_molar"]
    for b in model.blocks:
        outs += [f"block:{b.id}.duty", f"block:{b.id}.power"]
    return outs


# -- running ---------------------------------------------------------------------

def run_scenarios(base: Model, cases: list[dict[str, Any]], outputs: list[str] | None = None, events: Events | None = None,
                  control: Control | None = None, scope: str = "project") -> dict:
    """Run every case; returns the ``risol-scenarios`` document."""
    events = events or Events(enabled=False)
    control = control or Control()
    outputs = outputs or default_outputs(base)
    inputs: list[str] = []
    for c in cases:
        for k in c:
            if k not in inputs:
                inputs.append(k)
    for path in inputs + outputs:  # validate every path once, before the first run
        copy_model = copy.deepcopy(base)
        _split(path)
        if path in inputs:
            apply(copy_model, path, next(c[path] for c in cases if path in c))
        else:
            read(path, copy_model, {}, {})
    events.emit("scenario.started", cases=len(cases), inputs=inputs, outputs=outputs)
    rows: list[dict[str, Any]] = []
    aborted = False
    for i, case in enumerate(cases, start=1):
        try:
            control.check()
        except Aborted:
            aborted = True
            break
        events.emit("scenario.case.started", case=i, settings=case)
        t0 = time.monotonic()
        model = copy.deepcopy(base)
        row: dict[str, Any] = {"case": i, **{k: case.get(k) for k in inputs}}
        try:
            for k, v in case.items():
                apply(model, k, v)
            eng = Engine(model, Events(enabled=False), control, scope=scope)
            run, streams, blocks = eng.run()
            row.update(status=run.overall(), converged=run.converged, iterations=run.iterations)
            first = next((w.message for w in run.warnings if w.severity in ("error", "warning")), "")
            row["message"] = first
            for o in outputs:
                row[o] = read(o, model, streams, blocks)
        except Aborted:
            aborted = True
            break
        except ScenarioError as e:
            row.update(status="error", converged=False, iterations=0, message=str(e))
            for o in outputs:
                row[o] = None
        row["wall_ms"] = int((time.monotonic() - t0) * 1000)
        rows.append(row)
        events.emit("scenario.case.finished", case=i, status=row["status"], converged=row["converged"], wallTimeMs=row["wall_ms"])
    columns = ["case", *inputs, "status", "converged", "iterations", "wall_ms", "message", *outputs]
    events.emit("scenario.finished", cases=len(rows), aborted=aborted)
    return {"format": FORMAT, "version": 1, "inputs": inputs, "outputs": outputs, "columns": columns, "aborted": aborted, "rows": rows}


def write_csv(doc: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(doc["columns"])
        for r in doc["rows"]:
            w.writerow(["" if r.get(c) is None else r.get(c) for c in doc["columns"]])


def read_cases_xlsx(path: str | Path) -> list[dict[str, Any]]:
    try:
        import openpyxl
    except ImportError as e:
        raise ScenarioError("openpyxl is not installed in the Python environment; install openpyxl to read .xlsx case tables") from e
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return []
    header = [str(c).strip() if c is not None else "" for c in rows[0]]
    out: list[dict[str, Any]] = []
    for row in rows[1:]:
        if all(v is None or str(v).strip() == "" for v in row):
            continue
        item = {h: row[i] for i, h in enumerate(header) if h and i < len(row) and row[i] is not None and str(row[i]).strip() != ""}
        if item:
            out.append(item)
    return out


def write_xlsx(doc: dict, path: str | Path) -> None:
    try:
        import openpyxl
    except ImportError as e:
        raise ScenarioError("openpyxl is not installed in the Python environment; install openpyxl to write .xlsx scenario tables") from e
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Scenarios"
    ws.append(list(doc["columns"]))
    for r in doc["rows"]:
        ws.append([r.get(c) for c in doc["columns"]])
    wb.save(path)


def write_json(doc: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
