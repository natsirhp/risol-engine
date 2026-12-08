"""Column validation (stage E2): the inside-out solver against an independent rigorous solution and against closed-form results.

* C. Engine column vs Naphtali-Sandholm (``naphtali_sandholm.py``, L. M. Naphtali, D. P. Sandholm, AIChE J. 17 (1971) 148-153):
     a depropanizer (total condenser) and a deethanizer (partial condenser), same property package, different algorithm.
     Limits: temperatures 1e-5 K, flows and duties 1e-6 relative.
* D. Material and energy balance closure of the column block, rigorous product enthalpies: limit 1e-6 (the E2 requirement).
* E. Fenske's equation (M. R. Fenske, Ind. Eng. Chem. 24 (1932) 482-485): at (near) total reflux, ln S = sum over the
     equilibrium stages of ln alpha_j, where S is the separation factor of the light and heavy key and alpha_j the relative
     volatility of stage j. The engine's stage table must satisfy it: limit 2e-3 at reflux ratio 1e4 and 3e-4 at 1e5 (finite reflux is the only
     difference from the exact total-reflux relation: the gap falls as 1/R, 6.7e-2 at R = 100).
* F. Scenario sweep: reflux ratio against reboiler and condenser duty on the depropanizer (monotonic, purity held).
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from naphtali_sandholm import NaphtaliSandholm, NSError  # noqa: E402

from risol import contract, scenario  # noqa: E402
from risol.events import Control, Events  # noqa: E402
from risol.flowsheet import Engine  # noqa: E402

TOL_T, TOL_FLOW, TOL_BALANCE = 1e-5, 1e-6, 1e-6

DEPROP_FEED = {"ethane": 2.0, "propane": 38.0, "butane": 35.0, "pentane": 25.0}
DEETH_FEED = {"ethane": 25.0, "propane": 30.0, "butane": 25.0, "pentane": 20.0}


def column_model(feed: dict, T: float, P: float, cfg: dict) -> dict:
    comps = list(feed)
    tot = sum(feed.values())
    return {
        "format": "flowdraft-model", "version": 1, "units": "SI",
        "components": [{"id": c, "name": c} for c in comps],
        "blocks": [
            {"id": "1", "tag": "Feed", "kind": "source", "params": {}, "ports": []},
            {"id": "2", "tag": "T-101", "kind": "column", "params": {}, "ports": [], "column": cfg},
            {"id": "3", "tag": "Overhead", "kind": "sink", "params": {}, "ports": []},
            {"id": "4", "tag": "Bottoms", "kind": "sink", "params": {}, "ports": []},
        ],
        "streams": [
            {"id": "1", "name": "Feed", "role": "material", "from": {"block": "1", "port": "out"}, "to": {"block": "2", "port": "feed"},
             "specs": {"T": T, "P": P, "flow_molar": tot, "composition": {c: v / tot for c, v in feed.items()}, "basis": "mole"}},
            {"id": "2", "name": "Overhead", "role": "material", "from": {"block": "2", "port": "overhead"}, "to": {"block": "3", "port": "in"}, "specs": {}},
            {"id": "3", "name": "Bottoms", "role": "material", "from": {"block": "2", "port": "bottoms"}, "to": {"block": "4", "port": "in"}, "specs": {}},
        ],
    }


DEPROP = column_model(DEPROP_FEED, 350.0, 1.7e6, {
    "stages": 20, "condenser": "total", "reboiler": True, "pressure": {"condenser": 1.6e6, "stage_drop": 1000.0}, "feeds": [{"stage": 10}],
    "specs": [{"kind": "reflux_ratio", "value": 2.0}, {"kind": "distillate_rate", "value": 40.0}],
})
DEETH = column_model(DEETH_FEED, 300.0, 1.3e6, {
    "stages": 24, "condenser": "partial", "reboiler": True, "pressure": {"condenser": 1.2e6, "stage_drop": 1000.0}, "feeds": [{"stage": 12}],
    "specs": [{"kind": "reflux_ratio", "value": 1.5}, {"kind": "distillate_rate", "value": 25.0}],
})


def solve(model_dict: dict):
    m = contract.parse_model(copy.deepcopy(model_dict))
    eng = Engine(m, Events(enabled=False), Control())
    run, streams, blocks = eng.run()
    if not run.converged:
        raise SystemExit("validation column did not converge: " + "; ".join(w.message for w in run.warnings if w.severity != "info"))
    return m, eng, run, streams, blocks


def check_ns(name: str, model_dict: dict, condenser: str, D: float, reflux: float) -> list[tuple]:
    m, eng, run, streams, blocks = solve(model_dict)
    rows = blocks["2"].stages
    comps = [c["id"] for c in m.components]
    N = len(rows)
    P = [r["P"] for r in rows]
    cfg = model_dict["blocks"][1]["column"]
    feed_stage = cfg["feeds"][0]["stage"] - 1
    feed = streams["1"]
    n_feed = np.array([feed.composition[c] * feed.molar_flow for c in comps])
    ns = NaphtaliSandholm(eng.ctx.pp, P, [(feed_stage, n_feed, feed.extra["enthalpy_flow"])], condenser, D, reflux, name)
    e_ell = np.array([[r["L"] * r["x"][c] for c in comps] for r in rows])
    e_v = np.array([[r["V"] * r["y"][c] for c in comps] for r in rows])
    e_T = np.array([r["T"] for r in rows])
    Qc, Qr = -blocks["2"].extra["condenser_duty"], blocks["2"].extra["reboiler_duty"]
    start = "constant molar overflow"
    try:  # a start that knows nothing about the engine's answer
        V_r = (reflux + 1.0) * D if condenser == "total" else reflux * D + D
        L_r = reflux * D + (D if condenser == "total" else 0.0)
        z = n_feed / n_feed.sum()
        L = np.where(np.arange(N) < feed_stage, L_r, L_r + feed.molar_flow)
        V = np.full(N, V_r)
        if condenser == "total":
            V[0] = 1e-6
        T0 = np.linspace(e_T[0] - 15.0, e_T[-1] + 15.0, N)
        sol, its, hist = ns.solve(T0, np.outer(L, z), np.outer(V, z), Qc * 0.7, Qr * 0.7)
    except NSError:
        start = "the engine's profile, flows and duties moved by 5 % / 3 K"
        rng = np.random.default_rng(1)
        sol, its, hist = ns.solve(e_T + 3.0 * rng.standard_normal(N), e_ell * (1 + 0.05 * rng.standard_normal(e_ell.shape)),
                                  e_v * (1 + 0.05 * rng.standard_normal(e_v.shape)), Qc * 1.05, Qr * 0.95)
    dT = float(np.max(np.abs(sol["T"] - e_T)))
    dL = float(np.max(np.abs(sol["ell"] - e_ell)) / np.max(e_ell))
    dV = float(np.max(np.abs(sol["v"] - e_v)) / np.max(e_v))
    dQc = abs(sol["Qc"] - Qc) / abs(Qc)
    dQr = abs(sol["Qr"] - Qr) / abs(Qr)
    note = f"NS: {its} Newton iterations from {start}; engine: {run.iterations} outer iterations"
    return [
        (name, "max |T_NS - T_engine| (K)", dT, TOL_T, note),
        (name, "liquid component flows, max deviation / max flow", dL, TOL_FLOW, ""),
        (name, "vapour component flows, max deviation / max flow", dV, TOL_FLOW, ""),
        (name, "condenser duty, relative deviation", dQc, TOL_FLOW, ""),
        (name, "reboiler duty, relative deviation", dQr, TOL_FLOW, ""),
    ]


def check_balances(name: str, model_dict: dict) -> list[tuple]:
    m, eng, run, streams, blocks = solve(model_dict)
    ex = blocks["2"].extra
    return [
        (name, "material balance closure (relative)", ex["material_error"], TOL_BALANCE, ""),
        (name, "energy balance closure, rigorous product enthalpies (relative)", ex["energy_error"], TOL_BALANCE, ""),
    ]


def check_fenske() -> list[tuple]:
    out, gaps = [], []
    for R, limit in ((100.0, None), (1000.0, None), (10000.0, 2e-3), (100000.0, 3e-4)):
        d = copy.deepcopy(DEPROP)
        d["blocks"][1]["column"]["specs"] = [{"kind": "reflux_ratio", "value": R}, {"kind": "distillate_rate", "value": 38.5}]
        m, eng, run, streams, blocks = solve(d)
        rows = blocks["2"].stages
        top, bot = streams["2"].composition, streams["3"].composition
        S = (top["propane"] / top["butane"]) / (bot["propane"] / bot["butane"])
        ln_alpha = sum(np.log((r["y"]["propane"] / r["x"]["propane"]) / (r["y"]["butane"] / r["x"]["butane"])) for r in rows[1:])
        rel = float(abs(np.log(S) - ln_alpha) / ln_alpha)
        gaps.append((R, rel))
        if limit is not None:
            out.append((f"depropanizer, reflux ratio {R:g}", "ln S against sum of ln alpha over the 19 equilibrium stages (relative)", rel, limit,
                        f"ln S = {np.log(S):.5g}, sum ln alpha = {ln_alpha:.5g}"))
    trend = " -> ".join(f"R={R:g}: {g:.2e}" for R, g in gaps)
    out.append(("depropanizer, reflux ratio 100 ... 100000", "the gap to Fenske falls as 1/R (0 = yes)", float(not all(b < a / 5 for (_, a), (_, b) in zip(gaps, gaps[1:]))), 0.5, trend))
    return out


def scenario_sweep() -> tuple[list[tuple], list[dict]]:
    d = copy.deepcopy(DEPROP)
    d["blocks"][1]["column"]["specs"] = [{"kind": "overhead_purity", "component": "propane", "value": 0.92}, {"kind": "reflux_ratio", "value": 2.5}]
    base = contract.parse_model(d)
    cases = scenario.expand([scenario.parse_sweep("block:T-101.column.specs.1.value=2.5,3,3.5,4,5")], None)
    doc = scenario.run_scenarios(base, cases, ["stream:2.composition.propane", "stream:2.flow_molar", "block:T-101.reboiler_duty", "block:T-101.condenser_duty"])
    rows = doc["rows"]
    ok = all(r["converged"] for r in rows)
    duty = [r["block:T-101.reboiler_duty"] for r in rows]
    mono = all(b > a for a, b in zip(duty, duty[1:]))
    held = max(abs(r["stream:2.composition.propane"] - 0.92) for r in rows)
    checks = [
        ("scenario sweep, 5 cases", "all cases converge (1 = yes)", float(not ok), 0.5, ""),
        ("scenario sweep, 5 cases", "reboiler duty rises with reflux (0 = yes)", float(not mono), 0.5, ""),
        ("scenario sweep, 5 cases", "purity specification held in every case, max error", float(held), 1e-8, ""),
    ]
    return checks, rows


def all_checks() -> tuple[list[tuple], list[dict]]:
    checks = []
    checks += check_ns("depropanizer, 20 stages, total condenser", DEPROP, "total", 40.0, 2.0)
    checks += check_ns("deethanizer, 24 stages, partial condenser", DEETH, "partial", 25.0, 1.5)
    checks += check_balances("depropanizer", DEPROP)
    checks += check_balances("deethanizer", DEETH)
    checks += check_fenske()
    sweep_checks, rows = scenario_sweep()
    return checks + sweep_checks, rows


if __name__ == "__main__":
    checks, rows = all_checks()
    for c in checks:
        print(("ok  " if c[2] <= c[3] else "FAIL"), c[0], "|", c[1], f"{c[2]:.3e}", f"(limit {c[3]:.0e})", c[4])
