"""``risol selftest``: solve the two bundled flowsheets and compare them with the committed reference results.

* Feed -> Pump -> Heater -> Flash drum (propane / butane / pentane), ``contract/feed-pump-heater-flash-hc.*``;
* a 20-stage depropanizer with the ``column`` object, ``contract/depropanizer.*``.

The references are the engine's own regression results (reviewed against independent checks in ``validation/``); the self-test tells you
that this installation (Python, thermo, SimData) reproduces them, not that the physics is right. Tolerances: temperature 1e-3 K, pressure
and flows 1e-6 relative, vapour fraction 1e-6.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import contract
from .events import Control, Events
from .flowsheet import Engine

CONTRACT_DIR = Path(__file__).resolve().parent.parent / "contract"
CASES = (
    ("Feed -> Pump -> Heater -> Flash", "feed-pump-heater-flash-hc"),
    ("Depropanizer (20 stages)", "depropanizer"),
)


def _close(a, b, rel=0.0, abs_=0.0) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) <= abs_ + rel * abs(b)


def run_case(stem: str) -> tuple[bool, list[str], float]:
    """(passed, problems, seconds) for one bundled case."""
    t0 = time.monotonic()
    model_file, ref_file = CONTRACT_DIR / f"{stem}.model.json", CONTRACT_DIR / f"{stem}.results.json"
    if not model_file.exists() or not ref_file.exists():
        return False, [f"the bundled files {stem}.* are missing from {CONTRACT_DIR}"], 0.0
    model = contract.load_model(model_file)
    ref = json.loads(ref_file.read_text(encoding="utf-8"))
    engine = Engine(model, Events(enabled=False), Control())
    run, streams, blocks = engine.run()
    doc = contract.results_json(model, run, streams, blocks)
    problems: list[str] = []
    if not run.converged:
        problems.append("the run did not converge: " + "; ".join(w.message for w in run.warnings if w.severity == "error")[:300])
    for sid, r in ref["streams"].items():
        s = doc["streams"].get(sid)
        if s is None:
            problems.append(f"stream {sid} has no result")
            continue
        for key, rel, ab in (("T", 0.0, 1e-3), ("P", 1e-6, 0.0), ("flow_molar", 1e-6, 1e-12), ("vapour_fraction", 0.0, 1e-6)):
            if key in r and not _close(s.get(key), r[key], rel, ab):
                problems.append(f"stream {sid} {key}: {s.get(key)} against reference {r[key]}")
    return not problems, problems, time.monotonic() - t0


def main() -> int:
    ok = True
    for title, stem in CASES:
        try:
            passed, problems, secs = run_case(stem)
        except Exception as e:  # a crash is a failure of the installation, not a traceback for the user
            passed, problems, secs = False, [f"{type(e).__name__}: {e}"], 0.0
        print(f"{'PASS' if passed else 'FAIL'}  {title}  ({secs:.1f} s)")
        for p in problems[:8]:
            print(f"      {p}")
        ok = ok and passed
    print("selftest: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1
