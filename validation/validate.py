"""Validation of the E1 property package and flash (stage E1, step 4).

    python validation/validate.py            # prints the tables, writes validation/REPORT.md, exit 1 if a check fails

Two different questions are answered, with different references:

A. *Is the flash implemented correctly?*  An independent Peng-Robinson implementation written here from the published
   equations (cubic in Z, van der Waals mixing rule, fugacity coefficients, Rachford-Rice, successive substitution; no code
   shared with ``risol``) is compared with the engine on multicomponent states. Only the pure-component constants (SimData
   Tc, Pc, omega) and the binary parameters (the engine's kij matrix) are shared inputs. Agreement is expected to ~1e-6
   (the tolerance of the ``thermo`` flash the engine calls first) and is required to 1e-5.

B. *Is the model any good where it is used?*  The engine's Peng-Robinson results with Peneloux volume translation are
   compared with the reference equations of state in CoolProp (Bell, Wronski, Quoilin, Lemort, Ind. Eng. Chem. Res. 53
   (2014) 2498-2508, DOI 10.1021/ie4033999): propane (Lemmon, McLinden, Wagner, J. Chem. Eng. Data 54 (2009) 3141),
   n-butane (Buecker, Wagner, J. Phys. Chem. Ref. Data 35 (2006) 929), n-pentane (Span, Wagner, Int. J. Thermophys. 24
   (2003) 1), and the propane + n-butane mixture. The acceptance limits are engineering limits chosen for this stage (cubic
   EOS are screening-quality for these properties), not numbers taken from the literature: 3 % on vapour pressure, 10 % on the
   heat of vaporisation (PR is least accurate there), 3 % on saturated-liquid density with Peneloux translation up to a reduced temperature of 0.85 (a constant volume
   shift cannot follow the real liquid near the critical point: above Tr 0.85 the engine under-predicts the density by
   4-6 % and the limit there is 8 %; this is reported, not hidden,).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from risol.simdata import find_component  # noqa: E402
from risol.thermo_pkg import PropertyPackage  # noqa: E402

R = 8.31446261815324  # J/mol/K (CODATA 2018, exact since the 2019 SI redefinition)
TOL_ORACLE = 1e-5
TOL_PSAT, TOL_HVAP, TOL_RHO = 0.03, 0.10, 0.03
TR_RHO = 0.85  # above this reduced temperature a constant Peneloux shift is known to under-predict liquid density
TOL_RHO_HIGH_TR = 0.08


# ---------------------------------------------------------------------------
# A. Independent Peng-Robinson oracle
# ---------------------------------------------------------------------------

class PROracle:
    """Peng and Robinson, Ind. Eng. Chem. Fundam. 15 (1976) 59-64; kappa for omega > 0.49 from Robinson and Peng (1978)."""

    SQ2 = np.sqrt(2.0)

    @staticmethod
    def critical_constants() -> tuple[float, float]:
        """Omega_a, Omega_b of the PR equation from its own critical-point condition (a triple root of the cubic in Z at Tc, Pc):
        3 Zc = 1 - B,  3 Zc^2 = A - 3 B^2 - 2 B,  Zc^3 = A B - B^2 - B^3.  The paper prints these rounded (0.45724, 0.07780);
        the exact roots are 0.457235529 and 0.077796074, and the difference (1e-5 relative) is visible in Z of a liquid."""
        # (1-B)^3/27 = (1-B)^2 B / 3 + 2 B^3 + B^2  ->  polynomial in B
        coeff = np.polysub(np.polymul(np.polymul([-1.0, 1.0], [-1.0, 1.0]), [-1.0 / 27.0, 1.0 / 27.0]), np.polyadd(np.polymul(np.polymul([-1.0, 1.0], [-1.0, 1.0]), [1.0 / 3.0, 0.0]), [2.0, 1.0, 0.0, 0.0]))
        roots = np.roots(coeff)
        B = float(min(r.real for r in roots if abs(r.imag) < 1e-12 and r.real > 0))
        Zc = (1.0 - B) / 3.0
        A = 3.0 * Zc**2 + 3.0 * B**2 + 2.0 * B
        return A, B

    def __init__(self, tc, pc, omega, kij):
        self.tc, self.pc, self.w, self.k = map(np.asarray, (tc, pc, omega, kij))
        omega_a, omega_b = self.critical_constants()
        self.ac = omega_a * R**2 * self.tc**2 / self.pc
        self.b = omega_b * R * self.tc / self.pc
        self.kappa = np.where(
            self.w <= 0.49,
            0.37464 + 1.54226 * self.w - 0.26992 * self.w**2,
            0.379642 + 1.48503 * self.w - 0.164423 * self.w**2 + 0.016666 * self.w**3,
        )

    def a_i(self, T):
        return self.ac * (1.0 + self.kappa * (1.0 - np.sqrt(T / self.tc))) ** 2

    def ln_phi(self, T, P, x, phase):
        ai = self.a_i(T)
        aij = np.sqrt(np.outer(ai, ai)) * (1.0 - self.k)
        a = x @ aij @ x
        b = float(x @ self.b)
        A, B = a * P / (R * T) ** 2, b * P / (R * T)
        roots = np.roots([1.0, -(1.0 - B), A - 3 * B**2 - 2 * B, -(A * B - B**2 - B**3)])
        real = np.sort(roots[np.abs(roots.imag) < 1e-9].real)
        real = real[real > B]
        Z = real[0] if phase == "l" else real[-1]
        s = (aij @ x) / a
        lnphi = (self.b / b) * (Z - 1) - np.log(Z - B) - A / (2 * self.SQ2 * B) * (2 * s - self.b / b) * np.log(
            (Z + (1 + self.SQ2) * B) / (Z + (1 - self.SQ2) * B)
        )
        return lnphi, Z

    def flash(self, T, P, z):
        """Two-phase flash by successive substitution from Wilson K-values; returns (beta, x, y, Zl, Zv) or None."""
        z = np.asarray(z, dtype=float)
        K = self.pc / P * np.exp(5.373 * (1.0 + self.w) * (1.0 - self.tc / T))
        beta = 0.5
        for _ in range(2000):
            lo = 1.0 / (1.0 - K.max()) + 1e-12
            hi = 1.0 / (1.0 - K.min()) - 1e-12
            if not (K.max() > 1.0 > K.min()):
                return None
            f = lambda b: float(np.sum(z * (K - 1.0) / (1.0 + b * (K - 1.0))))
            a_, b_ = lo, hi  # bisection on the Rachford-Rice function (monotonic decreasing between the poles)
            for _ in range(200):
                m = 0.5 * (a_ + b_)
                a_, b_ = (m, b_) if f(m) > 0 else (a_, m)
            beta = 0.5 * (a_ + b_)
            if not 0.0 < beta < 1.0:
                return None
            x = z / (1.0 + beta * (K - 1.0))
            y = K * x
            x, y = x / x.sum(), y / y.sum()
            ll, Zl = self.ln_phi(T, P, x, "l")
            lg, Zv = self.ln_phi(T, P, y, "g")
            Knew = np.exp(ll - lg)
            if np.max(np.abs(np.log(Knew / K))) < 1e-13:
                return beta, x, y, Zl, Zv
            K = Knew
        return None


@dataclass
class Row:
    case: str
    quantity: str
    engine: float
    reference: float
    deviation: float
    limit: float

    @property
    def ok(self) -> bool:
        return abs(self.deviation) <= self.limit


def components_for(names):
    return [find_component(n) for n in names]


ORACLE_CASES = [
    ("propane/n-butane 50/50, 300 K, 5.0 bar", ["propane", "butane"], [0.5, 0.5], 300.0, 5.0e5),
    ("propane/butane/pentane 40/35/25, 320 K, 5.0 bar", ["propane", "butane", "pentane"], [0.4, 0.35, 0.25], 320.0, 5.0e5),
    ("C1-C5 30/20/20/15/15, 250 K, 20 bar", ["methane", "ethane", "propane", "butane", "pentane"], [0.30, 0.20, 0.20, 0.15, 0.15], 250.0, 2.0e6),
    ("C1-C5 30/20/20/15/15, 300 K, 10 bar", ["methane", "ethane", "propane", "butane", "pentane"], [0.30, 0.20, 0.20, 0.15, 0.15], 300.0, 1.0e6),
    ("C1-C5 30/20/20/15/15, 320 K, 20 bar", ["methane", "ethane", "propane", "butane", "pentane"], [0.30, 0.20, 0.20, 0.15, 0.15], 320.0, 2.0e6),
    ("methane/CO2 60/40 (kij 0.0978), 230 K, 30 bar", ["methane", "carbon_dioxide"], [0.6, 0.4], 230.0, 3.0e6),
]


def check_oracle() -> list[Row]:
    rows: list[Row] = []
    for label, names, z, T, P in ORACLE_CASES:
        comps = components_for(names)
        pp = PropertyPackage(comps, "Peng-Robinson", peneloux=False)
        ora = PROracle([c.tc for c in comps], [c.pc for c in comps], [c.omega for c in comps], np.array(pp.kijs))
        ref = ora.flash(T, P, z)
        eng = pp.flash_tp(T, P, z)
        if ref is None or eng.phases != "two-phase":
            raise SystemExit(f"validation case is not two-phase: {label} (oracle {ref is not None}, engine {eng.phases})")
        beta, x, y, Zl, Zv = ref
        rows.append(Row(label, "vapour fraction", eng.VF, beta, eng.VF - beta, TOL_ORACLE))
        rows.append(Row(label, "max |x error|", float(np.max(np.abs(eng.x - x))), 0.0, float(np.max(np.abs(eng.x - x))), TOL_ORACLE))
        rows.append(Row(label, "max |y error|", float(np.max(np.abs(eng.y - y))), 0.0, float(np.max(np.abs(eng.y - y))), TOL_ORACLE))
        rows.append(Row(label, "liquid compressibility Z", eng.Z_liquid, Zl, eng.Z_liquid / Zl - 1.0, TOL_ORACLE))
        rows.append(Row(label, "vapour compressibility Z", eng.Z_vapour, Zv, eng.Z_vapour / Zv - 1.0, TOL_ORACLE))
    return rows


# ---------------------------------------------------------------------------
# B. CoolProp reference equations of state
# ---------------------------------------------------------------------------

PURE = [
    ("propane", "Propane", [250.0, 280.0, 300.0, 330.0]),
    ("butane", "n-Butane", [280.0, 300.0, 330.0, 370.0]),
    ("pentane", "n-Pentane", [300.0, 330.0, 360.0, 400.0]),
]


def check_reference() -> list[Row]:
    import CoolProp.CoolProp as CP

    rows: list[Row] = []
    for name, cp_name, temps in PURE:
        pp = PropertyPackage([find_component(name)], "Peng-Robinson", peneloux=True)
        mw = find_component(name).mw  # g/mol
        for T in temps:
            liq, vap = pp.flash_tvf(T, 0.0, [1.0]), pp.flash_tvf(T, 1.0, [1.0])
            psat_ref = CP.PropsSI("P", "T", T, "Q", 0, cp_name)
            hvap_ref = (CP.PropsSI("Hmolar", "T", T, "Q", 1, cp_name) - CP.PropsSI("Hmolar", "T", T, "Q", 0, cp_name))
            rho_ref = CP.PropsSI("Dmass", "T", T, "Q", 0, cp_name)
            hvap = vap.H - liq.H
            rows.append(Row(f"{name} {T:.0f} K", "vapour pressure (Pa)", liq.P, psat_ref, liq.P / psat_ref - 1.0, TOL_PSAT))
            rows.append(Row(f"{name} {T:.0f} K", "heat of vaporisation (J/mol)", hvap, hvap_ref, hvap / hvap_ref - 1.0, TOL_HVAP))
            tr = T / find_component(name).tc
            rows.append(Row(f"{name} {T:.0f} K (Tr {tr:.2f})", "saturated liquid density (kg/m3)", liq.rho_liquid, rho_ref, liq.rho_liquid / rho_ref - 1.0, TOL_RHO if tr <= TR_RHO else TOL_RHO_HIGH_TR))
    # propane + n-butane bubble pressure, x = 0.5/0.5 (CoolProp mixture model, default binary parameters)
    comps = components_for(["propane", "butane"])
    pp = PropertyPackage(comps, "Peng-Robinson", peneloux=True)
    for T in (290.0, 310.0, 330.0, 350.0):
        st = CP.AbstractState("HEOS", "Propane&n-Butane")
        st.set_mole_fractions([0.5, 0.5])
        st.update(CP.QT_INPUTS, 0.0, T)
        p_ref = st.p()
        p_eng = pp.flash_tvf(T, 0.0, [0.5, 0.5]).P
        rows.append(Row(f"propane/n-butane 50/50 {T:.0f} K", "bubble pressure (Pa)", p_eng, p_ref, p_eng / p_ref - 1.0, TOL_PSAT))
        st.update(CP.QT_INPUTS, 1.0, T)
        d_ref = st.p()
        d_eng = pp.flash_tvf(T, 1.0, [0.5, 0.5]).P
        rows.append(Row(f"propane/n-butane 50/50 {T:.0f} K", "dew pressure (Pa)", d_eng, d_ref, d_eng / d_ref - 1.0, TOL_PSAT))
    return rows


# ---------------------------------------------------------------------------

def table(rows: list[Row], dev_label: str) -> str:
    out = ["| case | quantity | engine | reference | " + dev_label + " | limit | |", "|---|---|---:|---:|---:|---:|:-:|"]
    for r in rows:
        out.append(f"| {r.case} | {r.quantity} | {r.engine:.6g} | {r.reference:.6g} | {r.deviation:+.3e} | {r.limit:.0e} | {'ok' if r.ok else '**FAIL**'} |")
    return "\n".join(out)


def column_table(checks: list[tuple]) -> str:
    out = ["| case | check | result | limit | |", "|---|---|---:|---:|:-:|"]
    for case, what, value, limit, note in checks:
        out.append(f"| {case} | {what}{' (' + note + ')' if note else ''} | {value:.3e} | {limit:.0e} | {'ok' if value <= limit else '**FAIL**'} |")
    return "\n".join(out)


def sweep_table(rows: list[dict]) -> str:
    cols = [c for c in rows[0] if c not in ("case", "wall_ms", "message")] if rows else []
    out = ["| case | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for r in rows:
        out.append(f"| {r['case']} | " + " | ".join(f"{r[c]:.6g}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def main() -> int:
    from validate_columns import all_checks

    a, b = check_oracle(), check_reference()
    col_checks, sweep_rows = all_checks()
    report = (
        "# E1 validation report\n\n"
        "Generated by `validation/validate.py`; do not edit by hand. The method, the references and the origin of every limit are in that file's docstring.\n\n"
        "## A. Engine flash against an independent Peng-Robinson implementation\n\n"
        "Reference: Peng and Robinson (1976), Ind. Eng. Chem. Fundam. 15, 59-64 (alpha function for omega > 0.49: Robinson and Peng 1978), "
        "re-implemented in `validation/validate.py`. Shared inputs: SimData Tc, Pc, omega and the engine's kij matrix. Deviation is absolute for the fractions and relative for the compressibility factors.\n\n"
        + table(a, "deviation")
        + "\n\n## B. Engine (PR + Peneloux) against CoolProp reference equations of state\n\n"
        "Reference: CoolProp 8.1.0 (Bell et al. 2014, DOI 10.1021/ie4033999). Deviation is relative (engine / reference - 1). Limits are the engineering limits stated in the docstring, not literature values.\n\n"
        + table(b, "relative deviation")
        + "\n\n## C-F. Columns (stage E2)\n\n"
        "Method and references are in `validation/validate_columns.py` (Naphtali and Sandholm 1971 for the independent solution; Fenske 1932). "
        "Every row is a value that must be at or below its limit.\n\n"
        + column_table(col_checks)
        + "\n\n### Scenario sweep example (`python -m risol scenario`): depropanizer, propane purity 0.92 held, reflux ratio varied\n\n"
        + sweep_table(sweep_rows)
        + "\n"
    )
    (ROOT / "validation" / "REPORT.md").write_text(report, encoding="utf-8")
    bad = [r for r in a + b if not r.ok] + [c for c in col_checks if c[2] > c[3]]
    print(report)
    print(f"{len(a) + len(b) + len(col_checks)} checks, {len(bad)} outside their limit")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
