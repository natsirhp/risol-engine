"""R26 study: 8 assay cuts (SimData fixture, sourced correlations) through a 20-stage column at different separations.

Run:  python studies/r26_pseudo_column.py   (writes studies/r26_pseudo_column.md)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests"))
sys.path.insert(0, str(HERE.parent))
from helpers import block, feed_specs, solve, stream  # noqa: E402
from risol import simdata  # noqa: E402

FIX = simdata.root() / "components" / "assay" / "fixtures" / "synthetic_tbp_pseudo_8cuts.csv"


def _estimator():
    """SimData scripts/estimate_pseudo.py (the same coefficients the app reads)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("estimate_pseudo", simdata.root() / "scripts" / "estimate_pseudo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cuts(method="lee_kesler"):
    """The 8 fixture cuts; Tc/Pc re-estimated by `method`, plus Rackett Z and ideal-gas Cp (Kesler-Lee)."""
    est = _estimator()
    k = est.coefs()
    out = []
    for r in csv.DictReader(FIX.open(encoding="utf-8")):
        e = est.estimate(tb=float(r["tb_k"]), sg=float(r["sg"]), k=k, method=method)
        r = dict(r, tc_k=e["tc_k"], pc_pa=e["pc_bar"] * 1e5, omega=e["omega"])
        extra = {"zra": e["zra"], "cp_a": e["cp_a"], "cp_b": e["cp_b"], "cp_c": e["cp_c"], "method": method}
        out.append({
            "id": f"syn_{r['pseudo_id'].lower()}", "name": f"Synthetic {r['pseudo_id']} (NBP {float(r['tb_k']) - 273.15:.0f} C)",
            "x": float(r["mole_fraction"]), "tb": float(r["tb_k"]),
            "pseudo": {"assay": "Synthetic", "tb_k": float(r["tb_k"]), "sg": float(r["sg"]), "mw": float(r["mw_g_per_mol"]),
                       "tc_k": float(r["tc_k"]), "pc_pa": float(r["pc_pa"]), "omega": float(r["omega"]), "proxy": r["proxy_component"],
                       "vol_from": float(r["vol_percent_from"]), "vol_to": float(r["vol_percent_to"]), **extra},
        })
    return out


def run_case(cs, distillate, reflux, feed_T=420.0, stages=20, feed_stage=10, p_cond=1.5e5):
    F = 100.0  # mol/s
    col = block("2", "column", {})
    col["column"] = {
        "stages": stages, "condenser": "total", "reboiler": True,
        "pressure": {"condenser": p_cond, "stage_drop": 700.0},
        "feeds": [{"stage": feed_stage}],
        "specs": [{"kind": "reflux_ratio", "value": reflux}, {"kind": "distillate_rate", "value": distillate}],
    }
    blocks = [block("30", "source"), col, block("40", "sink"), block("41", "sink")]
    streams = [
        stream("1", ("30", "out"), ("2", "feed"), **feed_specs(T=feed_T, P=p_cond + 0.5e5, mol=F, **{c["id"]: c["x"] for c in cs})),
        stream("20", ("2", "overhead"), ("40", "in")),
        stream("21", ("2", "bottoms"), ("41", "in")),
    ]
    m = {"format": "flowdraft-model", "version": 1, "units": "SI",
         "components": [{"id": c["id"], "name": c["name"], "pseudo": c["pseudo"]} for c in cs],
         "blocks": blocks, "streams": streams}
    eng, run, st, bl = solve(m)
    return run, st, bl


CASES = [
    ("A  D=40 %, RR 1.5", 40.0, 1.5),
    ("B  D=40 %, RR 4.0 (sharper)", 40.0, 4.0),
    ("C  D=60 %, RR 2.0 (higher cut point)", 60.0, 2.0),
    ("D  D=25 %, RR 2.0 (lower cut point)", 25.0, 2.0),
    ("E  D=25 %, RR 2.0, feed 450 K (46 % vapour)", 25.0, 2.0, 450.0),
]


def main():
    cs = cuts()
    lines = ["# R26 study: assay pseudo-components in a column", "",
             f"Feed: 100 mol/s of the 8 cuts of SimData `{FIX.relative_to(simdata.root())}` (TBP 300-800 K, SG 0.85; MW/Tc/Pc/omega from the sourced correlations), 420 K (21 % vapour) unless stated, 2.0 bar.",
             "Column: 20 stages, feed stage 10, total condenser at 1.5 bar, 700 Pa per stage, reboiler, Peng-Robinson. Specs: distillate rate and reflux ratio.", ""]
    summary = ["| Case | Converged | T top / bottom (C) | Qcond / Qreb (MW) | Distillate MW | Bottoms MW | 50 % split at NBP (C) |", "|---|---|---|---|---|---|---|"]
    detail = []
    for name, D, rr, *ft in CASES:
        run, st, bl = run_case(cs, D, rr, *(ft or [420.0]))
        if not (run.converged and bl["2"].status == "solved"):
            summary.append(f"| {name} | NO | - | - | - | - | - |")
            detail += [f"### {name}", "", "Not solved: " + "; ".join(w.message for w in run.warnings[:3]), ""]
            print(name, "FAILED")
            continue
        b = bl["2"]
        ok = run.converged and b.status == "solved"
        rec = []
        for c in cs:
            top = st["20"].molar_flow * st["20"].composition.get(c["id"], 0.0)
            bot = st["21"].molar_flow * st["21"].composition.get(c["id"], 0.0)
            rec.append(top / (top + bot) if top + bot > 0 else float("nan"))
        cut_pt = "-"
        for (c0, r0), (c1, r1) in zip(zip(cs, rec), zip(cs[1:], rec[1:])):
            if r0 >= 0.5 > r1:
                tb = c0["tb"] + (r0 - 0.5) / (r0 - r1) * (c1["tb"] - c0["tb"])
                cut_pt = f"{tb - 273.15:.0f}"
        mw = lambda s: sum(st[s].composition.get(c["id"], 0.0) * c["pseudo"]["mw"] for c in cs)
        rows = b.stages or []
        tt = f"{rows[0]['T'] - 273.15:.1f} / {rows[-1]['T'] - 273.15:.1f}" if rows else "-"
        q = f"{b.extra.get('condenser_duty', float('nan')) / 1e6:.2f} / {b.extra.get('reboiler_duty', float('nan')) / 1e6:.2f}"
        summary.append(f"| {name} | {'yes' if ok else 'NO'} | {tt} | {q} | {mw('20'):.1f} | {mw('21'):.1f} | {cut_pt} |")
        detail += [f"### {name}", "", "| Cut | NBP (C) | Feed x | Distillate x | Bottoms x | to distillate |", "|---|---|---|---|---|---|"]
        for c, r in zip(cs, rec):
            detail.append(f"| {c['id']} | {c['tb'] - 273.15:.0f} | {c['x']:.4f} | {st['20'].composition.get(c['id'], 0):.4f} | {st['21'].composition.get(c['id'], 0):.4f} | {100 * r:.1f} % |")
        if not ok:
            detail.append("")
            detail.append("Messages: " + "; ".join(w.message for w in run.warnings[:5]))
        detail.append("")
        print(name, "converged" if ok else "FAILED", tt, q, cut_pt)
    text = "\n".join(lines + summary + [""] + detail)
    (HERE / "r26_pseudo_column.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
