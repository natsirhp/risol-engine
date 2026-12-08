"""R27 study: an oil (assay pseudo-components) through a simple distillation column - base case checks and case sets A-F.

Run:  python studies/r27_column_study.py   (writes studies/r27_column_study.md, studies/r27_*.png, studies/r27_results.json)

Every property comes from SimData (curve, cutting rule, correlations); nothing is typed in here except the
study choices (column, specs, case values).
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests"))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from risol import simdata  # noqa: E402
from r26_pseudo_column import run_case  # noqa: E402

ROOT = simdata.root()
CURVE = ROOT / "components" / "assay" / "fixtures" / "synthetic_tbp.csv"
D86_TABLE = ROOT / "components" / "assay" / "d86_tbp_coefficients.csv"
SG = 0.85  # SimData fixture assay SG (synthetic_tbp_pseudo_8cuts.csv)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MP = _load("make_pseudo")
EST = _load("estimate_pseudo")
K = EST.coefs()
HC = MP.load_components()


def make_cuts(rows, n: int, sg: float, method: str = "lee_kesler", tag: str = "oil"):
    """SimData make_pseudo.py cutting rule (equal volume cuts, mid-volume NBP, mole fraction = vol*SG/MW normalised)."""
    out = []
    for k in range(n):
        v0, v1 = 100.0 * k / n, 100.0 * (k + 1) / n
        tb = MP.interp(rows, 0.5 * (v0 + v1), 1)
        e = EST.estimate(tb=tb, sg=sg, k=K, method=method)
        out.append({
            "id": f"{tag}_pc{k + 1:02d}", "name": f"{tag} {v0:.0f}-{v1:.0f} % (NBP {tb - 273.15:.0f} C)", "tb": tb, "vol": (v1 - v0) / 100.0,
            "pseudo": {"assay": tag, "tb_k": tb, "sg": sg, "mw": e["mw_g_per_mol"], "tc_k": e["tc_k"], "pc_pa": e["pc_bar"] * 1e5,
                       "omega": e["omega"], "proxy": MP.nearest(HC, tb)["id"], "vol_from": v0, "vol_to": v1,
                       "zra": e["zra"], "cp_a": e["cp_a"], "cp_b": e["cp_b"], "cp_c": e["cp_c"], "method": method},
        })
    w = [c["vol"] * sg / c["pseudo"]["mw"] for c in out]
    for c, wi in zip(out, w):
        c["x"] = wi / sum(w)
    return out


def curve_points(cs, comp: dict, flow: float):
    """Boiling curve of a product from its cut mix: (cumulative liquid volume % at each cut's middle, NBP K)."""
    vols = [flow * comp.get(c["id"], 0.0) * c["pseudo"]["mw"] / c["pseudo"]["sg"] for c in cs]
    tot = sum(vols)
    pts, cum = [], 0.0
    for c, v in zip(cs, vols):
        if v <= 0:
            continue
        pts.append((100.0 * (cum + 0.5 * v) / tot, c["tb"]))
        cum += v
    return pts


def t_at(pts, pct: float) -> float:
    if pct <= pts[0][0]:
        return pts[0][1]
    for (v0, t0), (v1, t1) in zip(pts, pts[1:]):
        if v0 <= pct <= v1:
            return t0 + (pct - v0) / (v1 - v0) * (t1 - t0)
    return pts[-1][1]


def run(cs, D, rr, feed_T=420.0, stages=20, feed_stage=10):
    t0 = time.perf_counter()
    r, st, bl = run_case(cs, D, rr, feed_T=feed_T, stages=stages, feed_stage=feed_stage)
    dt = time.perf_counter() - t0
    b = bl["2"]
    ok = r.converged and b.status == "solved"
    res = {"D": D, "RR": rr, "feed_T": feed_T, "stages": stages, "ok": ok, "seconds": round(dt, 1), "n_cuts": len(cs)}
    if not ok:
        res["why"] = "; ".join(w.message for w in r.warnings[:2])
        return res
    top, bot = st["20"], st["21"]
    dp, bp = curve_points(cs, top.composition, top.molar_flow), curve_points(cs, bot.composition, bot.molar_flow)
    rec = []
    for c in cs:
        a, z = top.molar_flow * top.composition.get(c["id"], 0.0), bot.molar_flow * bot.composition.get(c["id"], 0.0)
        rec.append(a / (a + z) if a + z > 0 else float("nan"))
    cut = None
    for (c0, r0), (c1, r1) in zip(zip(cs, rec), zip(cs[1:], rec[1:])):
        if r0 >= 0.5 > r1:
            cut = c0["tb"] + (r0 - 0.5) / (r0 - r1) * (c1["tb"] - c0["tb"])
    mw = lambda s: sum(s.composition.get(c["id"], 0.0) * c["pseudo"]["mw"] for c in cs)
    rows = b.stages
    res.update({
        "T_top_C": rows[0]["T"] - 273.15, "T_bot_C": rows[-1]["T"] - 273.15,
        "Qc_MW": b.extra["condenser_duty"] / 1e6, "Qr_MW": b.extra["reboiler_duty"] / 1e6,
        "mat_err": b.extra.get("material_error"), "en_err": b.extra.get("energy_error"),
        "mw_D": mw(top), "mw_B": mw(bot), "cut_C": cut - 273.15 if cut else None,
        "D95_C": t_at(dp, 95) - 273.15, "B5_C": t_at(bp, 5) - 273.15,
        "D_curve": [(v, t - 273.15) for v, t in dp], "B_curve": [(v, t - 273.15) for v, t in bp],
        "profile": [(s["stage"], s["T"] - 273.15, s["L"], s["V"]) for s in rows],
        "recovery": rec,
    })
    res["gap_C"] = res["B5_C"] - res["D95_C"]
    return res


def d86_rows():
    """The SimData D86 worked example (a light distillate), 0-95 % only: as typed (D86) and converted to TBP."""
    import csv
    pts = [(float(r["vol_percent"]), float(r["example_d86_c"]) + 273.15) for r in csv.DictReader(D86_TABLE.open(encoding="utf-8"))]
    as_tbp = [(v, EST.d86_to_tbp_k(v, t), None) for v, t in pts]
    raw = [(v, t, None) for v, t in pts]
    return as_tbp, raw


def fmt(x, f="{:.1f}"):
    return "-" if x is None else f.format(x)


def main():
    rows = MP.read_curve(CURVE)
    base16 = make_cuts(rows, 16, SG)
    out = {}
    log = lambda k, r: print(f"{k:28s} {'ok ' if r['ok'] else 'NO '} {r['seconds']:5.1f}s", fmt(r.get('cut_C')), fmt(r.get('gap_C')), r.get("why", ""), flush=True)

    # base case: 16 cuts, D 40 %, RR 3, 420 K, 20 stages
    out["base"] = r = run(base16, 40.0, 3.0)
    log("base", r)
    # A: Tc/Pc method
    out["A"] = {}
    for m in ("lee_kesler", "twu"):
        out["A"][m] = r = run(make_cuts(rows, 16, SG, m), 40.0, 3.0)
        log(f"A {m}", r)
    # B: number of cuts
    out["B"] = {}
    for n in (8, 16, 24):
        out["B"][n] = r = run(make_cuts(rows, n, SG), 40.0, 3.0)
        log(f"B {n} cuts", r)
    # C: distillate x reflux
    out["C"] = {}
    for D in (25.0, 40.0, 60.0):
        for rr in (1.5, 3.0, 5.0):
            out["C"][f"{D:.0f}/{rr}"] = r = run(base16, D, rr)
            log(f"C D{D:.0f} RR{rr}", r)
    # D: feed temperature, lowest reflux that solves
    out["D"] = {}
    for T in (420.0, 450.0, 480.0):
        for rr in (1.5, 2.0, 3.0, 4.0, 6.0):
            out["D"][f"{T:.0f}/{rr}"] = r = run(base16, 40.0, rr, feed_T=T)
            log(f"D {T:.0f}K RR{rr}", r)
            if r["ok"]:
                break
    # E: stages (feed in the middle)
    out["E"] = {}
    for n in (10, 20, 30):
        out["E"][n] = r = run(base16, 40.0, 3.0, stages=n, feed_stage=n // 2)
        log(f"E {n} stages", r)
    # F: a D86 distillate converted to TBP vs the D86 numbers taken as TBP
    as_tbp, raw = d86_rows()
    out["F"] = {}
    for name, rws in (("converted", as_tbp), ("D86 as TBP", raw)):
        cs = make_cuts(rws, 16, 0.80, tag="dist")
        r = run(cs, 50.0, 3.0, feed_T=330.0)
        out["F"][name] = r
        log(f"F {name}", r)
    (HERE / "r27_results.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("wrote r27_results.json")


if __name__ == "__main__":
    main()
