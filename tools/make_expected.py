"""Regenerates the expected results next to the fixture models, and the v2 dialect of the fixtures.

    python tools/make_expected.py

For each ``contract/<name>.model.json`` (flowdraft-model v1, exported by FlowDraft) this writes
``<name>.results.json`` (flowdraft-results v1, what ``flowdraft --apply-results`` imports), and the converted
``<name>.v2.model.json`` with its ``<name>.v2.results.json`` (risol-model / risol-results v2).
The engine output is reviewed against independent checks in ``tests/`` before the files are committed;
they are regression references, not a second source of truth (see contract/README.md).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from risol.convert import v1_to_v2  # noqa: E402

CONTRACT = ROOT / "contract"
NAMES = ["feed-pump-heater-flash", "feed-pump-heater-flash-hc", "depropanizer"]


def solve(model: Path, results: Path) -> None:
    r = subprocess.run([sys.executable, "-m", "risol", "solve", str(model), str(results)], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"risol failed on {model.name}: {r.stderr}")


def stable(doc: dict) -> dict:
    """Drop the one run-dependent field (wall time) so regenerated files only change when the physics does."""
    doc = json.loads(json.dumps(doc))
    if "run" in doc:
        doc["run"]["wallTimeMs"] = 0
    return doc


def main() -> int:
    for name in NAMES:
        v1 = CONTRACT / f"{name}.model.json"
        solve(v1, CONTRACT / f"{name}.results.json")
        v2 = CONTRACT / f"{name}.v2.model.json"
        v2.write_text(json.dumps(v1_to_v2(json.loads(v1.read_text(encoding="utf-8"))), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        solve(v2, CONTRACT / f"{name}.v2.results.json")
        for suffix in (".results.json", ".v2.results.json"):
            p = CONTRACT / f"{name}{suffix}"
            p.write_text(json.dumps(stable(json.loads(p.read_text(encoding="utf-8"))), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
