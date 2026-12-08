"""Degree-of-freedom and connection check, driven by SimData ``catalog/unitops.yaml`` (SD-2).

The catalogue's ``spec_rules`` are text. The patterns this module understands are exactly the ones the
catalogue uses today:

* ``exactly one of a, b, c`` (anything after a ``;`` is a note): exactly one of the named parameters must be
  specified by the user, else W-MISSPEC (none) or W-OVERSPEC (more than one);
* ``... or ... must be given``: at least one of the named parameters must be specified;
* parameters marked ``spec: required`` with no ``default`` must be specified.

Other rule lines are descriptions of behaviour and are left to the unit-operation solver.
Required **material** ports must have a stream (W-CONN); an energy port is satisfied by the block's own
``duty`` / ``power`` parameter as well as by an energy stream, because FlowDraft keeps a duty as a block parameter.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .contract import Block, Model, Param

# Names the catalogue uses in prose, and parameter aliases FlowDraft may write.
ALIASES = {
    "vapour_fraction": ["vapour_fraction", "vapor_fraction", "outlet_vapour_fraction", "outlet_vapor_fraction"],
    "outlet_temperature": ["outlet_temperature"],
    "pressure_ratio": ["pressure_ratio"],
    "pressure_rise": ["pressure_rise", "delta_pressure"],
}
PHRASES = {
    "outlet pressure": ["pressure", "outlet_pressure"],
    "pressure drop": ["pressure_drop"],
    "pressure": ["pressure", "outlet_pressure"],
}


@dataclass
class Issue:
    code: str
    block: str
    property: str
    message: str


def _names(group: str) -> list[str]:
    return [n.strip() for n in re.split(r",|\bor\b", group) if n.strip()]


def _specified(block: Block, name: str) -> bool:
    for alias in ALIASES.get(name, [name]):
        p = block.params.get(alias)
        if p is not None and p.specified:
            return True
    return False


def parse_rules(op: dict) -> tuple[list[list[str]], list[list[str]]]:
    """(exactly-one groups, at-least-one groups) from a catalogue unit operation."""
    exactly, at_least = [], []
    for rule in op.get("spec_rules", []) or []:
        m = re.search(r"exactly one of ([\w ,]+)", rule)
        if m:
            exactly.append(_names(m.group(1).split(";")[0]))
            continue
        m = re.match(r"^(.*?) must be given", rule)
        if m and " or " in m.group(1):
            names: list[str] = []
            for phrase in (p.strip() for p in m.group(1).split(" or ")):
                names += PHRASES.get(phrase, [phrase.replace(" ", "_")])
            at_least.append(names)
    return exactly, at_least


def check_block(block: Block, op: dict, inlets: int, outlets: int, thermal_extension: bool = False) -> list[Issue]:
    """Issues for one block. ``inlets`` / ``outlets`` count its connected material streams."""
    issues: list[Issue] = []
    exactly, at_least = parse_rules(op)
    for group in exactly:
        n = sum(_specified(block, g) for g in group)
        if n == 0:
            issues.append(Issue("W-MISSPEC", block.label, group[0], f"{block.label} is under-specified: one of {', '.join(group)} is required"))
        elif n > 1:
            given = [g for g in group if _specified(block, g)]
            issues.append(Issue("W-OVERSPEC", block.label, given[0], f"{block.label} is over-specified: {' and '.join(given)} are all given, but exactly one is allowed"))
    for group in at_least:
        if not any(_specified(block, g) for g in group):
            issues.append(Issue("W-MISSPEC", block.label, group[0], f"{block.label} is under-specified: one of {', '.join(group)} must be given"))
    for p in op.get("params", []):
        if block.config and ((p["id"] == "stages" and "stages" in block.config) or (p["id"] == "feed_stage" and block.config.get("feeds"))):
            continue  # a column's structured ``column`` object supplies it
        if p.get("spec") == "required" and p.get("default") is None and not _specified(block, p["id"]):
            # A source gets its T, P and flow from the stream it feeds, not from block parameters.
            if op is not None and block.unit_op == "source":
                continue
            # Specifier needs either expression or target_value; Solver needs measured_moniker or target_value.
            if block.unit_op == "specifier" and (_specified(block, "expression") or _specified(block, "target_value")):
                continue
            if block.unit_op == "solver" and (_specified(block, "measured_moniker") or _specified(block, "target_value") or _specified(block, "adjusted_block")):
                continue
            if block.unit_op == "reactor_conversion" and p["id"] == "conversion" and _specified(block, "reaction_set"):
                # Allow conversion to be specified per-reaction inside reaction_set (JSON or named set)
                rs = block.params.get("reaction_set")
                if rs and rs.text:
                    continue
            if block.unit_op in ("reactor_cstr", "reactor_pfr") and p["id"] == "volume":
                if _specified(block, "catalyst_mass") or _specified(block, "lhsv") or _specified(block, "whsv") or _specified(block, "residence_time"):
                    continue
            if block.unit_op in ("hydrotreater", "hydrocracker", "catalytic_reformer", "delayed_coker", "alkylation_unit"):
                if p["id"] in ("reaction_set", "conversion", "octane_target", "lhsv", "catalyst_volume", "pressure", "temperature", "isobutane_to_olefin"):
                    # Solver validates unit-specific default refining kinetics vs explicit specs
                    continue
            issues.append(Issue("W-MISSPEC", block.label, p["id"], f"{block.label} is under-specified: {p['id']} is required"))
    in_ports = [p for p in op.get("ports", []) if p["direction"] == "in" and p["kind"] == "material"]
    out_ports = [p for p in op.get("ports", []) if p["direction"] == "out" and p["kind"] == "material"]
    if block.unit_op == "sheet_connector":
        if inlets + outlets == 0:
            issues.append(Issue("W-CONN", block.label, "inlet", f"{block.label}: connect either inlet (sender) or outlet (receiver)"))
        return issues
    required_in = sum(1 for p in in_ports if p["required"])
    if required_in and inlets < required_in:
        issues.append(Issue("W-CONN", block.label, "inlet", f"{block.label}: required port inlet is not connected ({inlets} of {required_in} inlet streams)" if required_in > 1 else f"{block.label}: required port inlet is not connected"))
    if in_ports and all(not p["multi"] for p in in_ports) and inlets > len(in_ports):
        issues.append(Issue("W-CONN", block.label, "inlet", f"{block.label}: the inlet takes one stream but {inlets} are connected" if len(in_ports) == 1 else f"{block.label}: {inlets} inlet streams are connected but the block has {len(in_ports)} inlet ports"))
    required_out = sum(1 for p in out_ports if p["required"])
    if required_out and outlets < required_out:
        issues.append(Issue("W-CONN", block.label, "outlet", f"{block.label}: required port outlet is not connected ({outlets} of {required_out} outlet streams)"))
    if out_ports and all(not p["multi"] for p in out_ports) and outlets > len(out_ports):
        issues.append(Issue("W-CONN", block.label, "outlet", f"{block.label}: {outlets} outlet streams are connected but the block has {len(out_ports)}"))
    return issues


def model_issues(model: Model, ops: dict, connected: dict[str, tuple[int, int]]) -> list[Issue]:
    out: list[Issue] = []
    for b in model.blocks:
        op = ops.get(b.unit_op)
        if op is None:
            continue
        i, o = connected.get(b.id, (0, 0))
        out += check_block(b, op, i, o)
    return out
