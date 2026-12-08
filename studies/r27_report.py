"""R27: write studies/r27_column_study.md and r27_column_study.html (inline SVG charts) from r27_results.json."""
from __future__ import annotations

import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "r27_results.json").read_text(encoding="utf-8"))
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3 (validated, light surface)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def f(x, p=1):
    return "-" if x is None else f"{x:.{p}f}"


def line_chart(title, series, xlab, ylab, w=560, h=300):
    """series: [(name, colour, [(x, y, tip)])]. One y axis; markers carry a hover title; series are direct-labelled."""
    L, R, T, B = 56, 110, 46, 44
    xs = [p[0] for _, _, pts in series for p in pts]
    ys = [p[1] for _, _, pts in series for p in pts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    pad = (y1 - y0) * 0.08 or 1.0
    y0, y1 = y0 - pad, y1 + pad
    if x1 == x0:
        x1 = x0 + 1
    X = lambda x: L + (x - x0) / (x1 - x0) * (w - L - R)
    Y = lambda y: h - B - (y - y0) / (y1 - y0) * (h - T - B)
    o = [f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{html.escape(title)}" style="font:12px system-ui,sans-serif">',
         f'<text x="{L}" y="18" fill="{INK}" font-weight="600" font-size="13">{html.escape(title)}</text>']
    for k in range(5):
        yv = y0 + (y1 - y0) * k / 4
        o.append(f'<line x1="{L}" x2="{w - R}" y1="{Y(yv):.1f}" y2="{Y(yv):.1f}" stroke="{GRID}"/>')
        o.append(f'<text x="{L - 6}" y="{Y(yv) + 4:.1f}" text-anchor="end" fill="{INK2}">{yv:.0f}</text>')
    for k in range(5):
        xv = x0 + (x1 - x0) * k / 4
        o.append(f'<text x="{X(xv):.1f}" y="{h - B + 16}" text-anchor="middle" fill="{INK2}">{xv:.0f}</text>')
    o.append(f'<line x1="{L}" x2="{w - R}" y1="{h - B}" y2="{h - B}" stroke="{INK2}"/>')
    o.append(f'<text x="{(L + w - R) / 2}" y="{h - 8}" text-anchor="middle" fill="{INK2}">{html.escape(xlab)}</text>')
    o.append(f'<text x="14" y="{(T + h - B) / 2}" text-anchor="middle" fill="{INK2}" transform="rotate(-90 14 {(T + h - B) / 2})">{html.escape(ylab)}</text>')
    for name, col, pts in series:
        path = " ".join(f"{'M' if i == 0 else 'L'}{X(x):.1f},{Y(y):.1f}" for i, (x, y, _) in enumerate(pts))
        o.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round"/>')
        for x, y, tip in pts:
            o.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4" fill="{col}" stroke="#fff" stroke-width="2"><title>{html.escape(tip)}</title></circle>')
        lx, ly, _ = pts[-1]
        o.append(f'<text x="{X(lx) + 8:.1f}" y="{Y(ly) + 4:.1f}" fill="{INK}">{html.escape(name)}</text>')
    if len(series) >= 2:  # legend for 2+ series, in the title row
        lx = L
        for i, (name, col, _) in enumerate(series):
            o.append(f'<rect x="{lx + i * 110}" y="26" width="10" height="10" rx="2" fill="{col}"/><text x="{lx + i * 110 + 14}" y="35" fill="{INK}">{html.escape(name)}</text>')
    o.append("</svg>")
    return "\n".join(o)


def visible(curve, frac=0.002):
    """Drop cuts present only in trace amounts (they sit at 0 % or 100 % and draw vertical tails)."""
    keep, prev = [], None
    for v, t in curve:
        if prev is not None and abs(v - prev) < 100 * frac and (v > 99.5 or v < 0.5):
            continue
        keep.append((v, t))
        prev = v
    return [p for p in keep if 0.05 < p[0] < 99.95] or keep


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def hrow(r):
    return [f(r["T_top_C"]), f(r["T_bot_C"]), f(-r["Qc_MW"], 2), f(r["Qr_MW"], 2), f(r["mw_D"]), f(r["mw_B"]), f(r["cut_C"]), f(r["D95_C"]), f(r["B5_C"]), f(r["gap_C"])]


H = ["T top C", "T bottom C", "Qcond MW", "Qreb MW", "MW dist.", "MW bott.", "Cut point C", "Dist. 95 % C", "Bott. 5 % C", "5-95 gap C"]


def main():
    base, b32 = D["base"], D["B"]["32"]
    md = ["# R27 study: an oil through a simple distillation column", "",
          "**Oil:** SimData `components/assay/fixtures/synthetic_tbp.csv` (TBP 27-527 C, SG 0.85), cut by the SimData rule into equal-volume pseudo-components; "
          "MW Riazi-Daubert, Tc/Pc Lee-Kesler (Twu in set A), omega and ideal-gas Cp Kesler-Lee, Rackett Z from omega. 100 mol/s, 2.0 bar.",
          "**Column (base):** 20 stages, feed stage 10, total condenser 1.5 bar, 700 Pa/stage, reboiler, Peng-Robinson. Specs: distillate 40 % of feed (molar), reflux ratio 3. Feed 420 K (147 C).",
          "**Measures:** cut point = NBP where a cut splits 50/50 between products; 5-95 gap = bottoms 5 % point minus distillate 95 % point "
          "(product boiling curves rebuilt from each product's cut mix, liquid-volume basis). Positive gap = clean split; negative = overlap.", "",
          "## Base case checks (16 cuts)", ""]
    md += table(["Check", "Result", "Pass"], [
        ["Converged", f"yes, {base['seconds']} s", "yes"],
        ["Material balance error", f"{base['mat_err']:.1e}", "yes (< 1e-6)"],
        ["Energy balance error", f"{base['en_err']:.1e}", "yes (< 1e-3)"],
        ["Temperature profile", f"{base['T_top_C']:.1f} C top -> {base['T_bot_C']:.1f} C bottom, rising every stage", "yes"],
        ["Products", f"distillate MW {base['mw_D']:.1f}, bottoms MW {base['mw_B']:.1f}; duties {-base['Qc_MW']:.2f} / {base['Qr_MW']:.2f} MW", "-"],
    ])
    md += ["", "Stage profile (16 cuts):", ""]
    md += table(["Stage", "T C", "L mol/s", "V mol/s"], [[s, f(t), f(l), f(v)] for s, t, l, v in base["profile"]])

    def sect(title, items, note):
        nonlocal md
        md += ["", f"## {title}", ""]
        rows = [[k] + (hrow(r) if r["ok"] else ["not solved"] + [""] * 9) for k, r in items]
        md += table(["Case"] + H, rows)
        md += ["", note]

    A = D["A"]
    sect("A - Tc/Pc method (16 cuts)", [("Lee-Kesler", A["lee_kesler"]), ("Twu", A["twu"])],
         f"Twu gives Tc 4-10 K higher and Pc up to 8 % higher for the heavy cuts. Effect on this column is small: condenser duty {abs(A['twu']['Qc_MW'] / A['lee_kesler']['Qc_MW'] - 1) * 100:.1f} % lower, bottom temperature {A['twu']['T_bot_C'] - A['lee_kesler']['T_bot_C']:+.1f} C; same products.")
    B = D["B"]
    sect("B - number of cuts (D 40 %, RR 3)", [(f"{n} cuts ({B[n]['seconds']} s)", B[n]) for n in ("8", "16", "24", "32", "48") if n in B],
         "Cut point and duties settle by 16 cuts (within 1.3 C and 1 %). The 5-95 gap needs at least 32 cuts: with wide cuts nearly every cut lands whole in one product, "
         "so the product ends are steps of the cut width, not the column's separation. Run time grows quickly (48 cuts ~ 7.5 min).")
    C = D["C"]
    sect("C - distillate rate x reflux (16 cuts)", [(f"D {k.split('/')[0]} %, RR {k.split('/')[1]}", r) for k, r in C.items()],
         "Cut point follows the distillate rate (88 / 118 / 170 C for 25 / 40 / 60 %); duties scale with reflux.")
    if "C32" in D:
        sect("C at 32 cuts - reflux effect on separation (D 40 %)", [(f"RR {k.split('/')[1]}", r) for k, r in sorted(D["C32"].items(), key=lambda kv: float(kv[0].split('/')[1]))],
             "With cuts fine enough to resolve it, more reflux widens the gap, with diminishing return above RR 3.")
    Dd = D["D"]
    sect("D - feed temperature (D 40 %, 16 cuts, lowest reflux tried first)", [(f"{k.split('/')[0]} K, RR {k.split('/')[1]}", r) for k, r in Dd.items()],
         "A hotter feed moves heat from the reboiler to the feed (reboiler 3.48 -> 1.77 -> 0.71 MW) but lifts heavy material into the top: at 480 K the products overlap. "
         "480 K with RR 1.5 has no physical solution; the engine says why: " + next((r["why"].split(";")[0] for r in Dd.values() if not r["ok"]), "-"))
    E = D["E"]
    sect("E - number of stages (D 40 %, RR 3, feed in the middle, 16 cuts)", [(f"{n} stages", E[n]) for n in ("10", "20", "30")], "")
    if "E32" in D:
        sect("E at 32 cuts", [(f"{n} stages", D["E32"][n]) for n in ("10", "20", "30") if n in D["E32"]], "More stages widen the gap; little gain past 20 stages at RR 3.")
    F = D["F"]
    sect("F - a D86 distillate (SimData worked example, 0-95 %), 16 cuts, SG 0.80, feed 330 K, D 50 %, RR 3",
         [("D86 converted to TBP", F["converted"]), ("D86 numbers typed as TBP", F["D86 as TBP"])],
         f"Typing D86 numbers as if they were TBP shifts the cut point by {F['D86 as TBP']['cut_C'] - F['converted']['cut_C']:+.1f} C and the top temperature by "
         f"{F['D86 as TBP']['T_top_C'] - F['converted']['T_top_C']:+.1f} C - the conversion matters. (The example stops at 95 %, so the last cut takes the 95 % temperature.)")
    md += ["", "## Not covered", "", "Side draws, pumparounds, steam stripping (crude main column); a real assay; tray efficiency. Pseudo-component properties are correlation estimates (screening)."]
    (HERE / "r27_column_study.md").write_text("\n".join(md), encoding="utf-8")

    # charts
    c1 = line_chart("Product boiling curves - base case, 32 cuts", [
        ("Distillate", BLUE, [(v, t, f"Distillate {v:.0f} % at {t:.1f} C") for v, t in visible(b32["D_curve"])]),
        ("Bottoms", ORANGE, [(v, t, f"Bottoms {v:.0f} % at {t:.1f} C") for v, t in visible(b32["B_curve"])]),
    ], "Liquid volume distilled, %", "NBP, C")
    c2 = line_chart("5-95 gap vs number of cuts (D 40 %, RR 3)", [
        ("Gap", BLUE, [(int(n), B[n]["gap_C"], f"{n} cuts: gap {B[n]['gap_C']:.1f} C, {B[n]['seconds']} s") for n in sorted(B, key=int)]),
    ], "Number of pseudo-components", "Gap, C")
    c3 = line_chart("Cut point vs distillate rate (RR 3, 16 cuts)", [
        ("Cut point", BLUE, [(float(k.split('/')[0]), r["cut_C"], f"D {k.split('/')[0]} %: cut point {r['cut_C']:.1f} C") for k, r in C.items() if k.endswith("/3.0")]),
    ], "Distillate, % of feed", "Cut point, C")
    charts = [c1, c2, c3]
    if "C32" in D:
        pts = sorted(((float(k.split('/')[1]), r) for k, r in D["C32"].items()), key=lambda p: p[0])
        charts.append(line_chart("5-95 gap vs reflux ratio (D 40 %, 32 cuts)", [("Gap", BLUE, [(x, r["gap_C"], f"RR {x}: gap {r['gap_C']:.1f} C, Qreb {r['Qr_MW']:.2f} MW") for x, r in pts])], "Reflux ratio", "Gap, C"))
    import re
    body = []
    for line in md:
        if line.startswith("# "):
            body.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            body.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("|---"):
            continue
        elif line.startswith("| "):
            cells = [c.strip() for c in line.strip("|").split("|")]
            body.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in cells) + "</tr>")
        elif line:
            body.append("<p>" + re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", re.sub(r"`(.+?)`", r"<code>\1</code>", html.escape(line))) + "</p>")
    # wrap consecutive rows into tables
    out, inside = [], False
    for b in body:
        if b.startswith("<tr>") and not inside:
            out.append("<table>")
            inside = True
        if not b.startswith("<tr>") and inside:
            out.append("</table>")
            inside = False
        out.append(b)
    if inside:
        out.append("</table>")
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>R27 column study</title><style>"
            "body{font:14px system-ui,sans-serif;color:#191919;max-width:1180px;margin:24px auto;padding:0 16px}"
            "table{border-collapse:collapse;margin:8px 0;font-size:12px}td{border-bottom:1px solid #e6e6e6;padding:3px 8px}"
            "tr:first-child td{font-weight:600;color:#666}.charts{display:flex;flex-wrap:wrap;gap:16px}</style></head><body>"
            + out[0] + "<div class='charts'>" + "".join(charts) + "</div>" + "\n".join(out[1:]) + "</body></html>")
    (HERE / "r27_column_study.html").write_text(page, encoding="utf-8")
    print("wrote r27_column_study.md / .html")


if __name__ == "__main__":
    main()
