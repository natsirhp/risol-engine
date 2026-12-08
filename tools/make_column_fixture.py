"""Writes ``contract/depropanizer.model.json``: a feed, a 20-stage depropanizer (total condenser, reboiler) and two product sinks.

    python tools/make_column_fixture.py   (then python tools/make_expected.py for the results)

Unlike the Feed-Pump-Heater-Flash fixture, this one is written by the engine's tooling and not exported from FlowDraft
(the FlowDraft application does not carry column settings yet); it uses the ``column`` object that the engine reads
(see README "Column settings"). Treat it as the engine's own regression reference.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMPS = ["ethane", "propane", "butane", "pentane"]
FLOWS = [2.0, 38.0, 35.0, 25.0]  # mol/s, 100 mol/s in all


def port(pid: str, direction: str) -> dict:
    return {"id": pid, "direction": direction, "kind": "material"}


def main() -> int:
    total = sum(FLOWS)
    model = {
        "format": "flowdraft-model",
        "version": 1,
        "units": "SI",
        "components": [{"id": c, "name": c.capitalize()} for c in COMPS],
        "blocks": [
            {"id": "1", "tag": "Feed", "kind": "source", "params": {}, "ports": [port("out", "outlet")]},
            {
                "id": "2", "tag": "T-101", "kind": "column", "params": {}, "ports": [port("feed", "inlet"), port("overhead", "outlet"), port("bottoms", "outlet")],
                "column": {
                    "stages": 20, "condenser": "total", "reboiler": True,
                    "pressure": {"condenser": 1.6e6, "stage_drop": 1000.0},
                    "feeds": [{"stage": 10}],
                    "specs": [{"kind": "overhead_purity", "component": "propane", "value": 0.92}, {"kind": "reflux_ratio", "value": 2.5}],
                },
            },
            {"id": "3", "tag": "Overhead", "kind": "sink", "params": {}, "ports": [port("in", "inlet")]},
            {"id": "4", "tag": "Bottoms", "kind": "sink", "params": {}, "ports": [port("in", "inlet")]},
        ],
        "streams": [
            {"id": "1", "name": "Feed", "role": "material", "from": {"block": "1", "port": "out"}, "to": {"block": "2", "port": "feed"},
             "specs": {"T": 350.0, "P": 1.7e6, "flow_molar": total, "composition": {c: f / total for c, f in zip(COMPS, FLOWS)}, "basis": "mole"}},
            {"id": "2", "name": "Propane", "role": "material", "from": {"block": "2", "port": "overhead"}, "to": {"block": "3", "port": "in"}, "specs": {}},
            {"id": "3", "name": "C4+", "role": "material", "from": {"block": "2", "port": "bottoms"}, "to": {"block": "4", "port": "in"}, "specs": {}},
        ],
    }
    (ROOT / "contract" / "depropanizer.model.json").write_text(json.dumps(model, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote depropanizer.model.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
