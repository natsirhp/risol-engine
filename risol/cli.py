"""Command line.

    risol --version [--json]                      version, contract versions, property packages with status
    risol run MODEL.json --out RESULTS.json [--events ndjson] [--scope ...]   solve (events on stdout, abort on stdin)
    risol check MODEL.json [--json]               components, package, connections and degrees of freedom; nothing is solved
    risol selftest                                solve the bundled Feed->Pump->Heater->Flash and a depropanizer, print PASS / FAIL
    risol solve MODEL RESULTS [...]               the E1 form of ``run`` (kept: it is part of the contract)
    risol scenario MODEL ...                      sweeps and case tables (E2)

Exit codes (round 3d stage B): 0 finished (converged or not: see the results file), 2 bad input, 3 crash. ``check`` exits 0 when the model
has no errors, 2 when it has (or cannot be read); ``selftest`` exits 0 on PASS and 1 on FAIL.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import traceback

from . import contract, scenario
from .events import Control, Events
from .flowsheet import Engine
from .version import CONTRACT, STAGE, VERSION

EXIT_OK, EXIT_BAD_INPUT, EXIT_CRASH = 0, 2, 3

# Codes from the degree-of-freedom and connection checks that make a block unsolvable even though their severity word is "warning".
PROBLEM_CODES = {"W-MISSPEC", "W-OVERSPEC", "W-CONN", "E-NOTIMPL"}


def _add_solve_options(s: argparse.ArgumentParser) -> None:
    s.add_argument("--events", choices=["ndjson"], help="write NDJSON events to stdout, read control messages from stdin")
    s.add_argument("--scope", choices=["project", "flowsheet", "block"], default="project")
    s.add_argument("--target", help="block id for --scope block")
    s.add_argument("--results-format", choices=["flowdraft-v1", "risol-v2"], help="default: the dialect of the model")
    s.add_argument("--unit-set", choices=["SI", "Metric", "US", "Field"], help="display units of a risol-results v2 file (default: the model's unitSet)")
    s.add_argument("--block-delay-ms", type=int, default=0, help=argparse.SUPPRESS)  # test aid: slows each step so abort can be tested


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="risol", description=f"RiSol steady-state process engine {VERSION} ({STAGE}); 'risol --version' lists the packages")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="solve a model file and write a results file")
    r.add_argument("model")
    r.add_argument("--out", required=True, metavar="RESULTS.json", help="the results file to write")
    _add_solve_options(r)
    s = sub.add_parser("solve", help="the E1 form of run: solve MODEL and write RESULTS")
    s.add_argument("model")
    s.add_argument("results")
    _add_solve_options(s)
    c = sub.add_parser("check", help="check a model (components, property package, connections, degrees of freedom) without solving it")
    c.add_argument("model")
    c.add_argument("--json", action="store_true", help="print the findings as JSON")
    sub.add_parser("selftest", help="solve the bundled Feed->Pump->Heater->Flash and a depropanizer and print PASS / FAIL")
    sc = sub.add_parser("scenario", help="run a model for many cases (sweeps or a case table) and write one table")
    sc.add_argument("model")
    sc.add_argument("--sweep", action="append", default=[], metavar="PATH=V1,V2,...", help="a parameter and the values to run; repeat for a grid")
    sc.add_argument("--cases", help="CSV (header = paths) or JSON list of {path: value}: one case per row")
    sc.add_argument("--output", action="append", default=[], metavar="PATH", help="a result to put in the table (default: T, P, flow of every stream, duty and power of every block)")
    sc.add_argument("--csv", help="write the table as CSV")
    sc.add_argument("--xlsx", help="write the table as Excel .xlsx (requires openpyxl)")
    sc.add_argument("--json", help="write the table as JSON (risol-scenarios v1)")
    sc.add_argument("--events", choices=["ndjson"], help="scenario.* events on stdout, control messages (abort) on stdin")
    op = sub.add_parser("optimise", help="run constrained SLSQP optimisation on a model")
    op.add_argument("model")
    op.add_argument("--config", required=True, help="JSON config with objective, variables, constraints")
    op.add_argument("--out", help="write optimisation JSON to path (default: stdout)")
    an = sub.add_parser("analyze", help="run stream analyses (property, phase_envelope, flash_curve, transport_vs_t)")
    an.add_argument("model")
    an.add_argument("--stream", required=True, help="stream id or name")
    an.add_argument("--kind", default="all", choices=["property", "phase_envelope", "flash_curve", "transport_vs_t", "all"])
    an.add_argument("--t-min", type=float, default=None)
    an.add_argument("--t-max", type=float, default=None)
    an.add_argument("--p-min", type=float, default=None)
    an.add_argument("--p-max", type=float, default=None)
    an.add_argument("--points", type=int, default=20)
    an.add_argument("--out", help="write analysis JSON to path (default: stdout)")
    return p


# ---------------------------------------------------------------------------
# --version
# ---------------------------------------------------------------------------

def version_info() -> dict:
    from . import packages, simdata

    try:
        import thermo

        thermo_v = getattr(thermo, "__version__", "?")
    except Exception:  # pragma: no cover - the engine cannot run without it
        thermo_v = "missing"
    try:
        sd = str(simdata.root())
    except FileNotFoundError as e:
        sd = f"NOT FOUND ({e})"
    return {
        "name": "RiSol", "version": VERSION, "stage": STAGE, "contract": CONTRACT,
        "python": platform.python_version(), "thermo": thermo_v, "simdata": sd,
        "packages": [{"id": p.id, "status": p.status, "data": p.data, "fallback": p.fallback or None} for p in packages.PACKAGES],
    }


def print_version(as_json: bool) -> int:
    info = version_info()
    if as_json:
        print(json.dumps(info, indent=2))
        return EXIT_OK
    print(f"RiSol {info['version']} (engine stage {info['stage']})")
    print("contract:")
    for k, v in info["contract"].items():
        print(f"  {k}: {', '.join(v) if isinstance(v, list) else v}")
    print(f"python {info['python']}, thermo {info['thermo']}, SimData: {info['simdata']}")
    print("property packages:")
    width = max(len(p["id"]) for p in info["packages"])
    for p in info["packages"]:
        extra = f"; runs {p['fallback']} instead" if p["fallback"] else ""
        print(f"  {p['id']:<{width}}  {p['status']:<11} data: {p['data']}{extra}")
    return EXIT_OK


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------

def run_check(args) -> int:
    try:
        model = contract.load_model(args.model)
    except contract.ContractError as e:
        print(f"risol: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except Exception as e:  # unreadable file
        print(f"risol: cannot read the model: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    try:
        warnings = Engine(model, Events(enabled=False), Control()).check()
    except FileNotFoundError as e:
        print(f"risol: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except Exception:
        traceback.print_exc()
        return EXIT_CRASH
    problems = [w for w in warnings if w.severity == "error" or w.code in PROBLEM_CODES]
    others = [w for w in warnings if w not in problems]
    if args.json:
        rows = lambda ws: [{"code": w.code, "severity": w.severity, "object": w.object, "message": w.message, "target": w.target} for w in ws]
        print(json.dumps({
            "ok": not problems, "blocks": len(model.blocks), "streams": len(model.streams), "components": [c.get("id") for c in model.components],
            "package": model.package, "problems": rows(problems), "notes": rows(others),
        }, indent=2))
    else:
        print(f"{args.model}: {len(model.blocks)} block(s), {len(model.streams)} stream(s), {len(model.components)} component(s), package {model.package or 'Peng-Robinson'}")
        for w in problems:
            print(f"  PROBLEM {w.code}: {w.message}")
        for w in others:
            print(f"  note    {w.code}: {w.message}")
        print("check: " + (f"{len(problems)} problem(s); the model cannot be solved as it is" if problems else "OK (nothing was solved)"))
    return EXIT_BAD_INPUT if problems else EXIT_OK


# ---------------------------------------------------------------------------
# scenario / run
# ---------------------------------------------------------------------------

def run_scenario(args) -> int:
    try:
        model = contract.load_model(args.model)
        sweeps = [scenario.parse_sweep(s) for s in args.sweep]
        raw_cases = scenario.read_cases_xlsx(args.cases) if (args.cases and args.cases.lower().endswith(".xlsx")) else (scenario.read_cases(args.cases) if args.cases else None)
        cases = scenario.expand(sweeps, raw_cases)
    except (contract.ContractError, scenario.ScenarioError) as e:
        print(f"risol: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    events = Events(enabled=args.events == "ndjson")
    control = Control(sys.stdin if args.events == "ndjson" else None)
    try:
        doc = scenario.run_scenarios(model, cases, args.output or None, events, control)
        if args.csv:
            scenario.write_csv(doc, args.csv)
        if getattr(args, "xlsx", None):
            scenario.write_xlsx(doc, args.xlsx)
        if args.json:
            scenario.write_json(doc, args.json)
    except (scenario.ScenarioError, FileNotFoundError) as e:
        print(f"risol: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except Exception:
        traceback.print_exc()
        return EXIT_CRASH
    if args.events != "ndjson":
        ok = sum(1 for r in doc["rows"] if r["converged"])
        print(f"risol: {len(doc['rows'])} case(s), {ok} converged", file=sys.stderr)
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--version" in argv or argv[:1] == ["version"]:
        return print_version("--json" in argv)
    args = build_parser().parse_args(argv)
    if args.command == "scenario":
        return run_scenario(args)
    if args.command == "optimise":
        from pathlib import Path
        from . import optimise
        try:
            model = contract.load_model(args.model)
            cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
            res = optimise.run_optimisation(model, cfg)
            txt = json.dumps(res, indent=2)
            if args.out:
                Path(args.out).write_text(txt, encoding="utf-8")
            else:
                print(txt)
            return EXIT_OK
        except (contract.ContractError, scenario.ScenarioError, ValueError, FileNotFoundError) as e:
            print(f"risol: {e}", file=sys.stderr)
            return EXIT_BAD_INPUT
        except Exception as e:
            print(f"risol: optimise failed: {e}", file=sys.stderr)
            return EXIT_CRASH
    if args.command == "analyze":
        from . import analyses
        try:
            model = contract.load_model(args.model)
            res = analyses.analyze_stream(
                model,
                args.stream,
                kind=args.kind,
                t_min=args.t_min,
                t_max=args.t_max,
                p_min=args.p_min,
                p_max=args.p_max,
                points=args.points,
            )
            txt = json.dumps(res, indent=2)
            if args.out:
                from pathlib import Path
                Path(args.out).write_text(txt, encoding="utf-8")
            else:
                print(txt)
            return EXIT_OK
        except (contract.ContractError, FileNotFoundError) as e:
            print(f"risol: {e}", file=sys.stderr)
            return EXIT_BAD_INPUT
        except Exception as e:
            print(f"risol: analyze failed: {e}", file=sys.stderr)
            return EXIT_CRASH
    if args.command == "check":
        return run_check(args)
    if args.command == "selftest":
        from . import selftest

        return selftest.main()
    results_path = args.out if args.command == "run" else args.results
    try:
        model = contract.load_model(args.model)
    except contract.ContractError as e:
        print(f"risol: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except Exception as e:  # unreadable file
        print(f"risol: cannot read the model: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    if args.scope == "block" and not args.target:
        print("risol: --scope block needs --target", file=sys.stderr)
        return EXIT_BAD_INPUT
    if args.unit_set:
        model.unit_set, model.custom_units = args.unit_set, {}
    events = Events(enabled=args.events == "ndjson")
    control = Control(sys.stdin if args.events == "ndjson" else None, block_delay_s=args.block_delay_ms / 1000.0)
    try:
        engine = Engine(model, events, control, scope=args.scope, target=args.target)
        run, streams, blocks = engine.run()
        fmt = {"flowdraft-v1": contract.V1_RESULTS, "risol-v2": contract.V2_RESULTS}.get(args.results_format or "")
        doc = contract.results_json(model, run, streams, blocks, fmt)
        contract.write_results(results_path, doc)
    except FileNotFoundError as e:
        print(f"risol: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except Exception:
        traceback.print_exc()
        return EXIT_CRASH
    if args.events != "ndjson":
        print(f"risol: {'converged' if run.converged else 'not converged'}; {len(run.warnings)} warning(s); wrote {results_path}", file=sys.stderr)
    return EXIT_OK
