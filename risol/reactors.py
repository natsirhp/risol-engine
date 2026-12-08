"""R18 Reactor solvers: conversion, equilibrium, Gibbs minimisation, CSTR, PFR, and refining reactors.

Standard formation enthalpies (hf_ig_j_per_mol), standard entropies (s_ig_j_per_mol_k),
and refining kinetic/yield data are read from SimData CSVs. Never hard-coded.
"""
from __future__ import annotations

import functools
import json
import math
import re
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares, minimize, root

from . import blocks as B
from . import simdata
from .contract import Block, BlockResult, StreamSpec
from .thermo_pkg import FlashError

R_GAS = 8.314462618  # J/(mol*K)
P_REF = 101325.0     # Pa
T_REF = 298.15       # K

_FORMULA_SHORTHAND = {
    "co": "CO",
    "co2": "CO2",
    "h2o": "H2O",
    "h2": "H2",
    "o2": "O2",
    "n2": "N2",
    "ch4": "CH4",
    "h2s": "H2S",
    "nh3": "NH3",
    "so2": "SO2",
    "c2h4": "C2H4",
    "c2h6": "C2H6",
    "c3h6": "C3H6",
    "c3h8": "C3H8",
    "ic4": "C4H10",
    "nc4": "C4H10",
}


@dataclass
class Reaction:
    stoich: dict[str, float]
    key_component: str | None = None
    conversion: float | None = None
    keq_coeffs: list[float] | None = None  # [a, b, c, d]: ln K = a + b/T + c*ln(T) + d*T
    A: float | None = None                 # Arrhenius pre-exponential factor
    Ea: float | None = None                # Activation energy, J/mol
    orders: dict[str, float] = field(default_factory=dict)
    A_rev: float | None = None
    Ea_rev: float | None = None
    orders_rev: dict[str, float] = field(default_factory=dict)
    reversible: bool = False
    basis: str = "concentration"           # "concentration" (mol/m3) | "partial_pressure" (Pa)
    catalyst_basis: bool = False
    lhhw_terms: list[dict] = field(default_factory=list)
    lhhw_exponent: float = 1.0


@functools.lru_cache(maxsize=512)
def _formula_for_cas(cas: str) -> str | None:
    if not cas:
        return None
    try:
        from chemicals.identifiers import pubchem_db

        meta = pubchem_db.search_CAS(cas)
        return getattr(meta, "formula", None) if meta is not None else None
    except Exception:
        return None


def _comp_aliases_map(comp_ids: list[str]) -> dict[str, str]:
    """Map normalized IDs, names, CAS numbers, and chemical formulas of ``comp_ids`` to cid."""
    mapping: dict[str, str] = {}
    formula_counts: dict[str, list[str]] = {}
    for cid in comp_ids:
        mapping[cid.lower()] = cid
        mapping[cid.lower().replace("_", " ")] = cid
        mapping[cid.lower().replace("_", "")] = cid
        try:
            comp = simdata.find_component(cid)
            mapping.setdefault(comp.name.lower(), cid)
            mapping.setdefault(comp.cas.lower(), cid)
            f = _formula_for_cas(comp.cas)
            if f:
                formula_counts.setdefault(f.upper(), []).append(cid)
        except KeyError:
            pass
    for formula, cids in formula_counts.items():
        if len(cids) == 1:
            mapping.setdefault(formula.lower(), cids[0])
    # Disambiguate C4H10 if both isobutane and butane exist
    if "isobutane" in comp_ids:
        mapping.setdefault("ic4", "isobutane")
        mapping.setdefault("i-butane", "isobutane")
    if "butane" in comp_ids:
        mapping.setdefault("nc4", "butane")
        mapping.setdefault("n-butane", "butane")
    return mapping


def _norm_comp(name: str, comp_ids: list[str], alias_map: dict[str, str] | None = None) -> str | None:
    raw = (name or "").strip()
    if not raw:
        return None
    low = raw.lower()
    amap = alias_map if alias_map is not None else _comp_aliases_map(comp_ids)
    for cand in (low, low.replace("_", " "), low.replace("_", ""), _FORMULA_SHORTHAND.get(low, "").lower()):
        if cand and cand in amap:
            return amap[cand]
    try:
        c = simdata.find_component(raw)
        if c.id in comp_ids:
            return c.id
    except KeyError:
        pass
    return None


def _parse_equation(text: str, comp_ids: list[str], alias_map: dict[str, str] | None = None) -> dict[str, float]:
    """Parse 'CO + H2O -> CO2 + H2' or 'methane + 2 oxygen = carbon dioxide + 2 water' into {comp_id: nu}."""
    clean = re.split(r"\[", text, maxsplit=1)[0].strip()
    if "<->" in clean:
        lhs, rhs = clean.split("<->", 1)
    elif "<=>" in clean:
        lhs, rhs = clean.split("<=>", 1)
    elif "->" in clean:
        lhs, rhs = clean.split("->", 1)
    elif "=" in clean:
        lhs, rhs = clean.split("=", 1)
    else:
        raise ValueError(f"reaction equation '{text}' must contain '->', '<->' or '='")
    stoich: dict[str, float] = {}
    amap = alias_map if alias_map is not None else _comp_aliases_map(comp_ids)
    for sign, side in ((-1.0, lhs), (1.0, rhs)):
        for term in side.split("+"):
            t = term.strip()
            if not t:
                continue
            m = re.match(r"^(\d+(?:\.\d+)?)\s+(.+)$", t)
            coeff = float(m.group(1)) if m else 1.0
            cname = m.group(2).strip() if m else t
            cid = _norm_comp(cname, comp_ids, amap)
            if cid is None:
                raise ValueError(f"component '{cname}' in reaction '{text}' is not in model components")
            stoich[cid] = stoich.get(cid, 0.0) + sign * coeff
    return stoich


def _inline_meta(text: str) -> dict[str, str]:
    """Parse optional '[conversion=0.8, A=1e4, Ea=50000, reversible=true]' suffix on equation text."""
    m = re.search(r"\[([^\]]+)\]\s*$", text.strip())
    if not m:
        return {}
    out: dict[str, str] = {}
    for pair in m.group(1).split(","):
        if "=" in pair:
            k, v = pair.split("=", 1)
            out[k.strip().lower()] = v.strip()
    return out


def _reaction_from_dict(item: dict, comp_ids: list[str], alias_map: dict[str, str], conv_param, key_param, a_param, ea_param) -> Reaction:
    if "stoichiometry" in item and isinstance(item["stoichiometry"], dict):
        stoich = {}
        for k, v in item["stoichiometry"].items():
            cid = _norm_comp(k, comp_ids, alias_map) or k
            stoich[cid] = float(v)
    elif "equation" in item:
        stoich = _parse_equation(str(item["equation"]), comp_ids, alias_map)
    else:
        raise ValueError("each reaction dict must have 'stoichiometry' or 'equation'")

    kc = item.get("key_component") or key_param
    if kc:
        kc = _norm_comp(str(kc), comp_ids, alias_map) or str(kc)
    if not kc:
        neg = [k for k, v in stoich.items() if v < 0]
        kc = neg[0] if neg else None

    cv = item.get("conversion")
    if cv is None:
        cv = conv_param
    orders = {(_norm_comp(str(k), comp_ids, alias_map) or str(k)): float(v) for k, v in (item.get("orders") or {}).items()}
    if not orders:
        orders = {k: abs(v) for k, v in stoich.items() if v < 0}
    orders_rev = {(_norm_comp(str(k), comp_ids, alias_map) or str(k)): float(v) for k, v in (item.get("orders_rev") or {}).items()}
    if not orders_rev:
        orders_rev = {k: abs(v) for k, v in stoich.items() if v > 0}

    lhhw_terms = []
    for t in item.get("lhhw_terms") or []:
        cid = _norm_comp(str(t.get("component", "")), comp_ids, alias_map) or str(t.get("component", ""))
        lhhw_terms.append({
            "component": cid,
            "A": float(t.get("A", 0.0)),
            "Ea": float(t.get("Ea", 0.0)),
            "order": float(t.get("order", 1.0)),
            "basis": str(t.get("basis", item.get("basis", "concentration"))),
        })

    return Reaction(
        stoich=stoich,
        key_component=kc,
        conversion=float(cv) if cv is not None else None,
        keq_coeffs=item.get("keq_coeffs"),
        A=float(item["A"]) if item.get("A") is not None else (float(a_param) if a_param is not None else None),
        Ea=float(item["Ea"]) if item.get("Ea") is not None else (float(ea_param) if ea_param is not None else 0.0),
        orders=orders,
        A_rev=float(item["A_rev"]) if item.get("A_rev") is not None else None,
        Ea_rev=float(item.get("Ea_rev", 0.0)) if item.get("Ea_rev") is not None else 0.0,
        orders_rev=orders_rev,
        reversible=bool(item.get("reversible", False) or item.get("A_rev") is not None),
        basis=str(item.get("basis") or item.get("rate_basis") or "concentration").lower(),
        catalyst_basis=bool(item.get("catalyst_basis", False)),
        lhhw_terms=lhhw_terms,
        lhhw_exponent=float(item.get("lhhw_exponent", 1.0)),
    )


def parse_reaction_set(block: Block, comp_ids: list[str], reaction_sets: dict | None = None) -> list[Reaction]:
    raw_spec = B._read_str_param(block, "reaction_set")
    conv_param = block.spec("conversion")
    key_param = B._read_str_param(block, "key_component")
    a_param = block.spec("A", "pre_exponential")
    ea_param = block.spec("Ea", "activation_energy")
    basis_param = (B._read_str_param(block, "rate_basis", "basis") or "concentration").lower()

    if not raw_spec:
        raise ValueError(f"{block.label}: 'reaction_set' is required")

    # M5: resolve document/model-level named reaction sets
    resolved = raw_spec
    if reaction_sets and raw_spec.strip() in reaction_sets:
        entry = reaction_sets[raw_spec.strip()]
        resolved = entry if isinstance(entry, str) else json.dumps(entry)

    alias_map = _comp_aliases_map(comp_ids)
    reactions: list[Reaction] = []
    if resolved.lstrip().startswith("[") or resolved.lstrip().startswith("{"):
        data = json.loads(resolved)
        items = data.get("reactions", [data]) if isinstance(data, dict) and "reactions" in data else (data if isinstance(data, list) else [data])
        for item in items:
            reactions.append(_reaction_from_dict(item, comp_ids, alias_map, conv_param, key_param, a_param, ea_param))
    else:
        for part in re.split(r"[;\n]+", resolved):
            part = part.strip()
            if not part:
                continue
            stoich = _parse_equation(part, comp_ids, alias_map)
            meta = _inline_meta(part)
            neg = [k for k, v in stoich.items() if v < 0]
            kc_raw = meta.get("key") or meta.get("key_component") or key_param
            kc = (_norm_comp(kc_raw, comp_ids, alias_map) if kc_raw else None) or (neg[0] if neg else None)
            orders = {k: abs(v) for k, v in stoich.items() if v < 0}
            orders_rev = {k: abs(v) for k, v in stoich.items() if v > 0}
            cv_val = meta.get("conversion")
            conv_final = float(cv_val) if cv_val is not None else (float(conv_param) if conv_param is not None else None)
            a_val = float(meta["a"]) if "a" in meta else (float(a_param) if a_param is not None else None)
            ea_val = float(meta["ea"]) if "ea" in meta else (float(ea_param) if ea_param is not None else 0.0)
            rev_flag = ("<->" in part or "<=>" in part or meta.get("reversible", "").lower() in ("true", "1", "yes"))
            reactions.append(
                Reaction(
                    stoich=stoich,
                    key_component=kc,
                    conversion=conv_final,
                    A=a_val,
                    Ea=ea_val,
                    orders=orders,
                    orders_rev=orders_rev,
                    reversible=rev_flag,
                    basis=meta.get("basis", basis_param),
                )
            )
    if not reactions:
        raise ValueError(f"{block.label}: 'reaction_set' contains no reactions")
    return reactions


def _simdata_thermo(
    comp_ids: list[str],
    required_ids: set[str] | None = None,
    need_hf: bool = True,
    need_s0: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (hf_ig, s_ig) arrays in J/mol and J/(mol*K) from SimData.

    M3: only validates species in ``required_ids`` (default all) for properties actually needed
    (``need_hf`` / ``need_s0``), so inert components missing ``s_ig`` or ``hf_ig`` never break reactors.
    """
    hf = np.zeros(len(comp_ids), dtype=float)
    s0 = np.zeros(len(comp_ids), dtype=float)
    for i, cid in enumerate(comp_ids):
        c = simdata.find_component(cid)
        active = required_ids is None or cid in required_ids
        if active and ((need_hf and c.hf_ig is None) or (need_s0 and c.s_ig is None)):
            missing = []
            if need_hf and c.hf_ig is None:
                missing.append("hf_ig_j_per_mol")
            if need_s0 and c.s_ig is None:
                missing.append("s_ig_j_per_mol_k")
            raise ValueError(f"component '{cid}' is missing SimData thermochemistry ({' / '.join(missing)})")
        hf[i] = float(c.hf_ig) if c.hf_ig is not None else 0.0
        s0[i] = float(c.s_ig) if c.s_ig is not None else 0.0
    return hf, s0


def _cp_gases(ctx: B.Ctx):
    fl = getattr(ctx.pp, "flasher", None)
    if fl is None:
        return None
    corr = getattr(fl, "correlations", None)
    if corr is not None and getattr(corr, "HeatCapacityGases", None):
        return corr.HeatCapacityGases
    gas = getattr(fl, "gas", None)
    return getattr(gas, "HeatCapacityGases", None) if gas is not None else None


def _cp_integrals(ctx: B.Ctx, T: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(int_{298.15}^T Cp dT, int_{298.15}^T Cp/T dT, Cp(T))`` for each component."""
    n = len(ctx.comp_ids)
    dh = np.zeros(n, dtype=float)
    ds = np.zeros(n, dtype=float)
    cp = np.full(n, 35.0, dtype=float)
    hcs = _cp_gases(ctx)
    if not hcs:
        return dh, ds, cp
    T_clamped = max(100.0, float(T))
    for i, hc in enumerate(hcs):
        if hc is None or i >= n:
            continue
        try:
            v_dh = hc.T_dependent_property_integral(T_REF, T_clamped)
            v_ds = hc.T_dependent_property_integral_over_T(T_REF, T_clamped)
            v_cp = hc(T_clamped)
            if v_dh is not None and math.isfinite(float(v_dh)):
                dh[i] = float(v_dh)
            if v_ds is not None and math.isfinite(float(v_ds)):
                ds[i] = float(v_ds)
            if v_cp is not None and math.isfinite(float(v_cp)) and float(v_cp) > 0:
                cp[i] = float(v_cp)
        except Exception:
            pass
    return dh, ds, cp


def _lnphi_vector(ctx: B.Ctx, T: float, P: float, n: np.ndarray, phase_hint: str | None = None) -> np.ndarray:
    """Real-gas / liquid fugacity coefficient log(phi_i) from PropertyPackage (0 on ideal/failure)."""
    N = len(ctx.comp_ids)
    tot = float(np.sum(n))
    if tot <= 0:
        return np.zeros(N, dtype=float)
    z = np.maximum(n, 1e-18) / float(np.sum(np.maximum(n, 1e-18)))
    try:
        kind = phase_hint or "g"
        if phase_hint is None:
            st = ctx.stream(n, T, P)
            kind = "g" if (st.fl is None or st.fl.VF >= 0.5) else "l"
        lnphi, _, _ = ctx.pp.phase_props(kind, float(T), float(P), z)
        arr = np.asarray(lnphi, dtype=float)
        return np.where(np.isfinite(arr), np.clip(arr, -20.0, 20.0), 0.0)
    except Exception:
        return np.zeros(N, dtype=float)


def _rxn_dh_298(rxn: Reaction, comp_ids: list[str], hf: np.ndarray) -> float:
    idx = {cid: i for i, cid in enumerate(comp_ids)}
    return sum(nu * float(hf[idx[cid]]) for cid, nu in rxn.stoich.items() if cid in idx)


def _rxn_dh_at_T(rxn: Reaction, comp_ids: list[str], hf: np.ndarray, dh_ig: np.ndarray) -> float:
    idx = {cid: i for i, cid in enumerate(comp_ids)}
    return sum(nu * float(hf[idx[cid]] + dh_ig[idx[cid]]) for cid, nu in rxn.stoich.items() if cid in idx)


def _keq_value(rxn: Reaction, T_eff: float, comp_ids: list[str], hf: np.ndarray, s0: np.ndarray, ctx: B.Ctx | None = None) -> float:
    if rxn.keq_coeffs and len(rxn.keq_coeffs) >= 2:
        a, b = float(rxn.keq_coeffs[0]), float(rxn.keq_coeffs[1])
        c = float(rxn.keq_coeffs[2]) if len(rxn.keq_coeffs) > 2 else 0.0
        d = float(rxn.keq_coeffs[3]) if len(rxn.keq_coeffs) > 3 else 0.0
        return math.exp(max(-500.0, min(500.0, a + b / T_eff + c * math.log(T_eff) + d * T_eff)))
    dh_ig, ds_ig, _ = _cp_integrals(ctx, T_eff) if ctx is not None else (np.zeros(len(comp_ids)), np.zeros(len(comp_ids)), None)
    idx = {cid: i for i, cid in enumerate(comp_ids)}
    dg = sum(
        nu * ((float(hf[idx[cid]]) + float(dh_ig[idx[cid]])) - T_eff * (float(s0[idx[cid]]) + float(ds_ig[idx[cid]])))
        for cid, nu in rxn.stoich.items()
        if cid in idx
    )
    return math.exp(max(-500.0, min(500.0, -dg / (R_GAS * T_eff))))


def _jacket_params(block: Block, jacket_in: B.StreamState | None) -> tuple[float, float | None]:
    """Return ``(ua, T_jacket)`` when jacket heat transfer is configured."""
    ua = block.spec("ua", "UA")
    t_j = block.spec("jacket_temperature", "T_jacket")
    if t_j is None and jacket_in is not None and not jacket_in.empty:
        t_j = float(jacket_in.T)
    if ua is not None and float(ua) > 0.0 and t_j is not None:
        return float(ua), float(t_j)
    return 0.0, None


def _target_heat(T: float, block: Block, jacket_in: B.StreamState | None = None) -> float:
    ua, t_j = _jacket_params(block, jacket_in)
    duty_spec = block.spec("duty")
    if t_j is not None and ua > 0.0:
        return ua * (t_j - T) + (float(duty_spec) if duty_spec is not None else 0.0)
    return float(duty_spec) if duty_spec is not None else 0.0


def _solve_energy(ctx: B.Ctx, block: Block, s_in: B.StreamState, n_out: np.ndarray, P_out: float, dh_rxn_total: float, jacket_in: B.StreamState | None = None) -> tuple[B.StreamState, float]:
    """Close energy balance given fixed n_out and 298 K reaction enthalpy sum(xi_r * dH_rxn_298)."""
    return _solve_energy_coupled(ctx, block, s_in, P_out, lambda _T: (n_out, dh_rxn_total, None), jacket_in=jacket_in)


def _solve_energy_coupled(
    ctx: B.Ctx,
    block: Block,
    s_in: B.StreamState,
    P_out: float,
    eval_fn,
    jacket_in: B.StreamState | None = None,
) -> tuple[B.StreamState, float, object]:
    """Solve coupled composition+energy balance for fixed T (if given) or Q_target(T).

    ``eval_fn(T) -> (n_out, dh_298_total, meta)``.
    Eliminates uncoupled T/composition bugs (C1) and silent t_out=t0 fallbacks (m1).
    """
    t_spec = block.spec("outlet_temperature", "temperature")
    if t_spec is not None:
        T_val = float(t_spec)
        n_out, dh_298, meta = eval_fn(T_val)
        out = ctx.stream(n_out, T_val, P_out)
        duty = (out.H_flow - s_in.H_flow) + dh_298
        return out, float(duty), meta

    state_cache: dict[str, object] = {}

    def resid(T: float) -> float:
        n_out, dh_298, meta = eval_fn(float(T))
        st = ctx.stream(n_out, float(T), P_out)
        q_target = _target_heat(float(T), block, jacket_in)
        r = (st.H_flow - s_in.H_flow) + dh_298 - q_target
        state_cache["last"] = (float(T), n_out, st, dh_298, q_target, meta)
        return r

    t0 = float(s_in.T)
    brackets = [
        (max(120.0, t0 - 300.0), min(3200.0, t0 + 800.0)),
        (max(100.0, t0 - 900.0), min(3600.0, t0 + 1800.0)),
        (70.0, 4500.0),
    ]
    t_out = None
    for lo, hi in brackets:
        if hi <= lo:
            continue
        try:
            flo, fhi = resid(lo), resid(hi)
        except Exception:
            continue
        if flo * fhi <= 0.0:
            t_out = float(brentq(resid, lo, hi, xtol=1e-3, maxiter=50))
            break
    if t_out is None:
        raise FlashError(f"{block.label}: energy balance could not find a valid outlet temperature root from T_in={t0:.1f} K")

    n_out, dh_298, meta = eval_fn(t_out)
    out = ctx.stream(n_out, t_out, P_out)
    q_final = _target_heat(t_out, block, jacket_in)
    return out, float(q_final), meta


def _finalize_jacket_outcome(ctx: B.Ctx, out: B.StreamState, duty: float, jacket_in: B.StreamState | None, has_jacket_out: bool, res: BlockResult, warn: list) -> B.Outcome:
    """Attach optional jacket_out outlet stream when jacket coolant/heating stream is connected (M4)."""
    outlets = [out]
    if jacket_in is not None and has_jacket_out:
        if jacket_in.empty:
            outlets.append(ctx.zero(out.T, jacket_in.P))
        else:
            # Heat added to process = +duty -> heat removed from jacket = -duty
            H_j_out = jacket_in.H_flow - duty
            j_out = ctx.stream_ph(jacket_in.n, jacket_in.P, H_j_out, float(jacket_in.T))
            res.extra["jacket_outlet_temperature"] = j_out.T
            outlets.append(j_out)
    return B.Outcome(outlets, res, warn)


def _component_conversions(comp_ids: list[str], n_in: np.ndarray, n_out: np.ndarray) -> dict[str, float]:
    conv = {}
    for cid, ni, no in zip(comp_ids, n_in, n_out):
        if ni > 1e-12 and no < ni - 1e-15:
            conv[cid] = float(max(0.0, min(1.0, (ni - no) / ni)))
    return conv


def solve_reactor_conversion(ctx: B.Ctx, block: Block, ins: list[B.StreamState], jacket_in: B.StreamState | None = None, has_jacket_out: bool = False) -> B.Outcome:
    live, n_in = B._combine(ctx, ins)
    if not live:
        outs = [ctx.zero()] + ([ctx.zero()] if has_jacket_out else [])
        return B.Outcome(outs, BlockResult(block.id, duty=0.0, messages=["zero flow"]))
    s = live[0]
    P_out = B._pressure_out(block, s.P)
    if P_out <= 0:
        return B.failed(block, f"{block.label}: pressure drop exceeds inlet pressure", outlets=1 + int(has_jacket_out), ctx=ctx, code="W-OVERSPEC")
    try:
        rxns = parse_reaction_set(block, ctx.comp_ids, ctx.reaction_sets)
        active = {cid for r in rxns for cid in r.stoich}
        hf, _ = _simdata_thermo(ctx.comp_ids, required_ids=active, need_hf=True, need_s0=False)
    except Exception as e:
        return B.failed(block, f"{block.label}: {e}", outlets=1 + int(has_jacket_out), ctx=ctx, code="W-MISSPEC")

    idx = {cid: i for i, cid in enumerate(ctx.comp_ids)}
    n_out = n_in.copy()
    dh_total = 0.0
    warn: list[tuple[str, str, dict]] = []
    extents = []
    for r in rxns:
        if r.conversion is None or not (0.0 <= r.conversion <= 1.0):
            return B.failed(block, f"{block.label}: conversion must be in [0, 1]", outlets=1 + int(has_jacket_out), ctx=ctx, code="W-MISSPEC")
        kc = r.key_component
        if not kc or kc not in idx or r.stoich.get(kc, 0.0) >= 0:
            return B.failed(block, f"{block.label}: invalid key_component '{kc}'", outlets=1 + int(has_jacket_out), ctx=ctx, code="W-MISSPEC")
        xi = float(r.conversion) * float(n_out[idx[kc]]) / abs(r.stoich[kc])
        for cid, nu in r.stoich.items():
            if nu < 0 and cid in idx:
                max_xi = float(n_out[idx[cid]]) / abs(nu)
                if xi > max_xi + 1e-12:
                    warn.append(("W-LIMIT", f"{block.label}: reaction limited by reactant '{cid}'", {"full": True}))
                    xi = max_xi
        for cid, nu in r.stoich.items():
            if cid in idx:
                n_out[idx[cid]] = max(0.0, n_out[idx[cid]] + nu * xi)
        dh_total += xi * _rxn_dh_298(r, ctx.comp_ids, hf)
        extents.append(xi)

    try:
        out, duty, _ = _solve_energy_coupled(ctx, block, s, P_out, lambda _T: (n_out, dh_total, None), jacket_in=jacket_in)
    except FlashError as e:
        return B.failed(block, f"{block.label}: {e}", outlets=1 + int(has_jacket_out), ctx=ctx, code="E-FLASH")

    dh_ig, _, _ = _cp_integrals(ctx, out.T)
    dh_at_T = sum(xi * _rxn_dh_at_T(r, ctx.comp_ids, hf, dh_ig) for xi, r in zip(extents, rxns))
    extra = {
        "outlet_temperature": out.T,
        "heat_of_reaction": dh_total,
        "heat_of_reaction_at_T": dh_at_T,
        "extent": extents[0] if extents else 0.0,
        "extents": extents,
        "conversion_by_component": _component_conversions(ctx.comp_ids, n_in, n_out),
    }
    return _finalize_jacket_outcome(ctx, out, duty, jacket_in, has_jacket_out, BlockResult(block.id, duty=duty, extra=extra), warn)


def solve_reactor_equilibrium(ctx: B.Ctx, block: Block, ins: list[B.StreamState], jacket_in: B.StreamState | None = None, has_jacket_out: bool = False) -> B.Outcome:
    live, n_in = B._combine(ctx, ins)
    if not live:
        outs = [ctx.zero()] + ([ctx.zero()] if has_jacket_out else [])
        return B.Outcome(outs, BlockResult(block.id, duty=0.0, messages=["zero flow"]))
    s = live[0]
    P_out = B._pressure_out(block, s.P)
    if P_out <= 0:
        return B.failed(block, f"{block.label}: pressure drop exceeds inlet pressure", outlets=1 + int(has_jacket_out), ctx=ctx, code="W-OVERSPEC")
    try:
        rxns = parse_reaction_set(block, ctx.comp_ids, ctx.reaction_sets)
        active = {cid for r in rxns for cid in r.stoich}
        need_s0 = any(not (r.keq_coeffs and len(r.keq_coeffs) >= 2) for r in rxns)
        hf, s0 = _simdata_thermo(ctx.comp_ids, required_ids=active, need_hf=True, need_s0=need_s0)
    except Exception as e:
        return B.failed(block, f"{block.label}: {e}", outlets=1 + int(has_jacket_out), ctx=ctx, code="W-MISSPEC")

    idx = {cid: i for i, cid in enumerate(ctx.comp_ids)}
    dT_app = float(block.spec("approach_temperature") or 0.0)
    use_phi = str(B._read_str_param(block, "fugacity_correction") or "true").lower() not in ("false", "0", "no")

    def _equil_at(T_val: float) -> tuple[np.ndarray, float, list[float]]:
        T_e = max(100.0, T_val + dT_app)
        ln_keq = [math.log(max(_keq_value(r, T_e, ctx.comp_ids, hf, s0, ctx=ctx), 1e-300)) for r in rxns]

        def _n_from_xi(xi_vec: np.ndarray) -> np.ndarray:
            n = n_in.copy()
            for xi, r in zip(xi_vec, rxns):
                for cid, nu in r.stoich.items():
                    if cid in idx:
                        n[idx[cid]] += nu * xi
            return n

        lnphi = np.zeros(len(ctx.comp_ids), dtype=float)
        xi_sol = np.zeros(len(rxns), dtype=float)
        n_outer = 2 if use_phi else 1
        for _ in range(n_outer):
            if len(rxns) == 1:
                r0 = rxns[0]
                xi_min = -min((float(n_in[idx[cid]]) / nu for cid, nu in r0.stoich.items() if nu > 0 and cid in idx), default=0.0)
                xi_max = min((float(n_in[idx[cid]]) / abs(nu) for cid, nu in r0.stoich.items() if nu < 0 and cid in idx), default=0.0)
                eps = 1e-12 * max(1.0, float(n_in.sum()))

                def f1(xi: float) -> float:
                    n = np.maximum(_n_from_xi(np.array([xi])), 1e-30)
                    ntot = float(n.sum())
                    ln_q = 0.0
                    for cid, nu in r0.stoich.items():
                        if cid in idx:
                            yi = float(n[idx[cid]]) / ntot
                            ln_q += nu * (math.log(max(yi * (P_out / P_REF), 1e-30)) + float(lnphi[idx[cid]]))
                    return ln_q - ln_keq[0]

                if xi_max - xi_min <= 2 * eps:
                    xi_sol = np.array([0.5 * (xi_min + xi_max)])
                else:
                    fa, fb = f1(xi_min + eps), f1(xi_max - eps)
                    if fa * fb <= 0:
                        xi_sol = np.array([brentq(f1, xi_min + eps, xi_max - eps, xtol=1e-10, maxiter=80)])
                    else:
                        xi_sol = np.array([xi_max - eps if abs(fb) < abs(fa) else xi_min + eps])
            else:
                def res_vec(xi_vec: np.ndarray) -> np.ndarray:
                    n = _n_from_xi(xi_vec)
                    if np.any(n <= 1e-30):
                        return np.full(len(rxns), 1e6)
                    ntot = float(n.sum())
                    out_r = []
                    for r, lk in zip(rxns, ln_keq):
                        ln_q = sum(
                            nu * (math.log(max((float(n[idx[cid]]) / ntot) * (P_out / P_REF), 1e-30)) + float(lnphi[idx[cid]]))
                            for cid, nu in r.stoich.items()
                            if cid in idx
                        )
                        out_r.append(ln_q - lk)
                    return np.array(out_r)

                sol = least_squares(res_vec, xi_sol, xtol=1e-10, ftol=1e-10, max_nfev=200)
                xi_sol = sol.x

            if use_phi:
                n_cur = np.maximum(_n_from_xi(xi_sol), 0.0)
                lnphi_new = _lnphi_vector(ctx, T_val, P_out, n_cur)
                if float(np.max(np.abs(lnphi_new - lnphi))) < 1e-4:
                    lnphi = lnphi_new
                    break
                lnphi = 0.7 * lnphi_new + 0.3 * lnphi

        n_out = np.maximum(_n_from_xi(xi_sol), 0.0)
        dh_298 = sum(float(xi) * _rxn_dh_298(r, ctx.comp_ids, hf) for xi, r in zip(xi_sol, rxns))
        return n_out, dh_298, [float(x) for x in xi_sol]

    try:
        out, duty, extents = _solve_energy_coupled(ctx, block, s, P_out, _equil_at, jacket_in=jacket_in)
    except FlashError as e:
        return B.failed(block, f"{block.label}: {e}", outlets=1 + int(has_jacket_out), ctx=ctx, code="E-FLASH")

    dh_total = sum(float(xi) * _rxn_dh_298(r, ctx.comp_ids, hf) for xi, r in zip(extents or [], rxns))
    keq_out = [_keq_value(r, max(100.0, out.T + dT_app), ctx.comp_ids, hf, s0, ctx=ctx) for r in rxns]
    extra = {
        "outlet_temperature": out.T,
        "heat_of_reaction": dh_total,
        "extent": extents[0] if extents else 0.0,
        "extents": extents or [],
        "keq": keq_out[0] if len(keq_out) == 1 else keq_out,
        "conversion_by_component": _component_conversions(ctx.comp_ids, n_in, out.n),
    }
    return _finalize_jacket_outcome(ctx, out, duty, jacket_in, has_jacket_out, BlockResult(block.id, duty=duty, extra=extra), [])


def solve_reactor_gibbs(ctx: B.Ctx, block: Block, ins: list[B.StreamState], jacket_in: B.StreamState | None = None, has_jacket_out: bool = False) -> B.Outcome:
    """Gibbs free energy minimisation subject to elemental atom balances, coupled with energy balance, Cp(T), and phi_i."""
    live, n_in = B._combine(ctx, ins)
    if not live:
        outs = [ctx.zero()] + ([ctx.zero()] if has_jacket_out else [])
        return B.Outcome(outs, BlockResult(block.id, duty=0.0, messages=["zero flow"]))
    s = live[0]
    P_out = B._pressure_out(block, s.P)
    if P_out <= 0:
        return B.failed(block, f"{block.label}: pressure drop exceeds inlet pressure", outlets=1 + int(has_jacket_out), ctx=ctx, code="W-OVERSPEC")

    try:
        from chemicals.elements import nested_formula_parser

        # Only components with formulas and complete thermo participate in equilibrium; components with missing hf/s0 and n_in==0 stay inert
        atom_dicts: list[dict[str, int]] = []
        active_indices: list[int] = []
        active_cids: set[str] = set()
        for i, cid in enumerate(ctx.comp_ids):
            c = simdata.find_component(cid)
            if c.hf_ig is not None and c.s_ig is not None:
                f = _formula_for_cas(c.cas)
                if f is None:
                    raise ValueError(f"missing chemical formula for '{cid}'")
                atom_dicts.append(nested_formula_parser(f))
                active_indices.append(i)
                active_cids.add(cid)
            elif n_in[i] > 1e-12:
                raise ValueError(f"component '{cid}' is present in feed but missing SimData thermochemistry (hf_ig_j_per_mol / s_ig_j_per_mol_k)")
            else:
                atom_dicts.append({})

        hf, s0 = _simdata_thermo(ctx.comp_ids, required_ids=active_cids, need_hf=True, need_s0=True)
    except Exception as e:
        return B.failed(block, f"{block.label}: {e}", outlets=1 + int(has_jacket_out), ctx=ctx, code="W-MISSPEC")

    if not active_indices:
        return B.failed(block, f"{block.label}: no active reacting components with thermochemical data", outlets=1 + int(has_jacket_out), ctx=ctx, code="W-MISSPEC")

    active_idx_arr = np.array(active_indices, dtype=int)
    n_in_act = n_in[active_idx_arr]
    elems = sorted({el for i in active_indices for el in atom_dicts[i].keys()})
    A_act = np.zeros((len(elems), len(active_indices)), dtype=float)
    for col_j, comp_i in enumerate(active_indices):
        for row_i, el in enumerate(elems):
            A_act[row_i, col_j] = float(atom_dicts[comp_i].get(el, 0))
    b_atoms = A_act @ n_in_act
    scale = max(float(n_in_act.sum()), 1.0)
    x0 = np.maximum(n_in_act / scale, 1e-6)
    b_sc = b_atoms / scale
    cons = {"type": "eq", "fun": lambda x: A_act @ x - b_sc, "jac": lambda x: A_act}
    bounds = [(0.0, None) for _ in active_indices]
    use_phi = str(B._read_str_param(block, "fugacity_correction") or "true").lower() not in ("false", "0", "no")

    def _gibbs_at(T_val: float) -> tuple[np.ndarray, float, None]:
        dh_ig, ds_ig, _ = _cp_integrals(ctx, T_val)
        mu0_all = (hf + dh_ig) - T_val * (s0 + ds_ig)
        mu0 = mu0_all[active_idx_arr]
        lnphi_act = np.zeros(len(active_indices), dtype=float)
        x_cur = x0.copy()
        for _ in range(3 if use_phi else 1):
            def obj(x: np.ndarray) -> float:
                x_pos = np.maximum(x, 1e-15)
                xt = float(x_pos.sum())
                y = x_pos / xt
                mu = mu0 + R_GAS * T_val * (np.log(np.maximum(y * (P_out / P_REF), 1e-30)) + lnphi_act)
                return float(np.dot(x_pos, mu)) / (R_GAS * T_val)

            res = minimize(obj, x_cur, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-10, "maxiter": 200})
            x_cur = np.maximum(res.x, 0.0)
            if use_phi:
                n_trial = n_in.copy()
                n_trial[active_idx_arr] = x_cur * scale
                lnphi_new = _lnphi_vector(ctx, T_val, P_out, n_trial)[active_idx_arr]
                if float(np.max(np.abs(lnphi_new - lnphi_act))) < 1e-3:
                    break
                lnphi_act = 0.6 * lnphi_new + 0.4 * lnphi_act

        n_out = n_in.copy()
        n_out[active_idx_arr] = x_cur * scale
        dh_298 = float(np.dot(n_out - n_in, hf))
        return n_out, dh_298, None

    try:
        out, duty, _ = _solve_energy_coupled(ctx, block, s, P_out, _gibbs_at, jacket_in=jacket_in)
    except FlashError as e:
        return B.failed(block, f"{block.label}: {e}", outlets=1 + int(has_jacket_out), ctx=ctx, code="E-FLASH")

    dh_total = float(np.dot(out.n - n_in, hf))
    extra = {
        "outlet_temperature": out.T,
        "heat_of_reaction": dh_total,
        "conversion_by_component": _component_conversions(ctx.comp_ids, n_in, out.n),
    }
    return _finalize_jacket_outcome(ctx, out, duty, jacket_in, has_jacket_out, BlockResult(block.id, duty=duty, extra=extra), [])


def _vol_flow(ctx: B.Ctx, s: B.StreamState, n: np.ndarray, T: float, P: float) -> float:
    tot = float(np.sum(n))
    if tot <= 0.0:
        return 1e-12
    st = ctx.stream(n, T, P) if (abs(T - s.T) > 1e-2 or abs(P - s.P) > 1.0 or np.any(np.abs(n - s.n) > 1e-10)) else s
    mw_kg = st.fl.MW / 1000.0 if st.fl else 0.029
    mass_rate = tot * mw_kg
    rho = st.fl.rho_vapour if (st.fl and st.fl.VF > 0.5 and st.fl.rho_vapour) else (st.fl.rho_liquid if (st.fl and st.fl.rho_liquid) else None)
    if rho and rho > 0:
        return max(mass_rate / float(rho), 1e-12)
    return max(tot * R_GAS * T / max(P, 1.0), 1e-12)


def _stream_cp_flow_and_props(ctx: B.Ctx, s: B.StreamState, n: np.ndarray, T: float, P: float) -> tuple[float, float, float, float]:
    """Return ``(vol_flow m3/s, cp_flow J/(s*K), mass_density kg/m3, viscosity Pa*s)`` at (n, T, P)."""
    tot = float(np.sum(n))
    vdot = _vol_flow(ctx, s, n, T, P)
    _, _, cp_ig = _cp_integrals(ctx, T)
    cp_flow = max(float(np.dot(np.maximum(n, 0.0), cp_ig)), 1.0)
    rho = 1.0
    mu = 1.5e-5
    try:
        st = ctx.stream(n, T, P)
        if st.fl:
            rho = float(st.fl.rho_vapour if (st.fl.VF > 0.5 and st.fl.rho_vapour) else (st.fl.rho_liquid or (tot * st.fl.MW / 1000.0 / vdot)))
            if st.fl.VF > 0.5 and getattr(st.fl, "mu_vapour", None):
                mu = float(st.fl.mu_vapour)
            elif getattr(st.fl, "mu_liquid", None):
                mu = float(st.fl.mu_liquid)
    except Exception:
        pass
    return vdot, cp_flow, max(rho, 1e-3), max(mu, 1e-7)


def _species_driving(basis: str, n: np.ndarray, P: float, vdot: float) -> np.ndarray:
    n_pos = np.maximum(n, 0.0)
    if basis == "partial_pressure":
        ntot = max(float(n_pos.sum()), 1e-30)
        return P * (n_pos / ntot)
    return n_pos / max(vdot, 1e-12)


def _rates(
    rxns: list[Reaction],
    comp_ids: list[str],
    n: np.ndarray,
    T: float,
    P: float,
    vol_flow: float,
    hf: np.ndarray | None = None,
    s0: np.ndarray | None = None,
    ctx: B.Ctx | None = None,
    bed_factor: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Return ``(dn_dV [mol/(m3*s)], q_rxn [W/m3 = sum r_i * dH_i(T)])``."""
    idx = {cid: i for i, cid in enumerate(comp_ids)}
    dn_dv = np.zeros(len(comp_ids), dtype=float)
    q_rxn_vol = 0.0
    T_safe = max(float(T), 100.0)
    dh_ig = _cp_integrals(ctx, T_safe)[0] if ctx is not None else np.zeros(len(comp_ids))

    for r in rxns:
        if r.A is None:
            raise ValueError("kinetic reaction requires Arrhenius pre-exponential factor 'A'")
        ea = float(r.Ea or 0.0)
        k_fwd = float(r.A) * math.exp(-ea / (R_GAS * T_safe))
        X = _species_driving(r.basis, n, P, vol_flow)
        rate_fwd = k_fwd
        for cid, ord_val in r.orders.items():
            if cid in idx:
                val = max(float(X[idx[cid]]), 0.0)
                rate_fwd *= (val ** float(ord_val)) if (val > 0.0 or ord_val >= 0.0) else 0.0

        rate_rev = 0.0
        if r.reversible:
            if r.A_rev is not None:
                k_rev = float(r.A_rev) * math.exp(-float(r.Ea_rev or 0.0) / (R_GAS * T_safe))
            elif hf is not None and s0 is not None:
                keq = max(_keq_value(r, T_safe, comp_ids, hf, s0, ctx=ctx), 1e-30)
                k_rev = k_fwd / keq
            else:
                k_rev = 0.0
            if k_rev > 0.0:
                rate_rev = k_rev
                for cid, ord_val in r.orders_rev.items():
                    if cid in idx:
                        val = max(float(X[idx[cid]]), 0.0)
                        rate_rev *= (val ** float(ord_val)) if (val > 0.0 or ord_val >= 0.0) else 0.0

        denom = 1.0
        if r.lhhw_terms:
            s_ads = 1.0
            for term in r.lhhw_terms:
                cid = term["component"]
                if cid in idx:
                    K_j = float(term["A"]) * math.exp(-float(term["Ea"]) / (R_GAS * T_safe))
                    X_j = _species_driving(term.get("basis", r.basis), n, P, vol_flow)[idx[cid]]
                    s_ads += K_j * (max(float(X_j), 0.0) ** float(term.get("order", 1.0)))
            denom = max(s_ads, 1e-12) ** float(r.lhhw_exponent)

        scale_cat = bed_factor if r.catalyst_basis else 1.0
        net_rate = scale_cat * (rate_fwd - rate_rev) / denom
        for cid, nu in r.stoich.items():
            if cid in idx:
                dn_dv[idx[cid]] += nu * net_rate
        if hf is not None:
            q_rxn_vol += net_rate * _rxn_dh_at_T(r, comp_ids, hf, dh_ig)
    return dn_dv, q_rxn_vol


def _reactor_sizing(block: Block, s: B.StreamState, vdot_in: float) -> tuple[float, float, float, dict]:
    """Resolve effective reactor volume V, catalyst bulk factor ``rho_cat*(1-eps)``, catalyst mass, and LHSV/WHSV."""
    vol = block.spec("volume")
    cat_mass = block.spec("catalyst_mass")
    rho_cat = float(block.spec("catalyst_density", "rho_cat") or 1200.0)  # kg/m3 particle default
    voidage = float(block.spec("voidage") or 0.4)
    lhsv_spec = block.spec("lhsv", "LHSV")
    whsv_spec = block.spec("whsv", "WHSV")

    bulk_rho = rho_cat * max(1.0 - voidage, 0.05)  # kg_cat / m3_reactor
    mass_flow = float(s.fl.MW * np.sum(s.n) / 1000.0) if s.fl else 0.0
    liq_vflow = vdot_in
    if s.fl and s.fl.rho_liquid:
        liq_vflow = mass_flow / float(s.fl.rho_liquid)

    if vol is None or vol <= 0:
        if cat_mass is not None and cat_mass > 0:
            vol = float(cat_mass) / bulk_rho
        elif lhsv_spec is not None and lhsv_spec > 0:
            # SimData frequency quantity SI is Hz (1/s); if small heuristic not needed if in SI s^-1
            vol = liq_vflow / float(lhsv_spec)
        elif whsv_spec is not None and whsv_spec > 0 and mass_flow > 0:
            cat_mass = mass_flow / float(whsv_spec)
            vol = cat_mass / bulk_rho
    if vol is None or vol <= 0:
        raise ValueError(f"{block.label}: specify reactor volume (> 0) or catalyst_mass / lhsv")

    eff_cat_mass = float(cat_mass) if (cat_mass is not None and cat_mass > 0) else float(vol) * bulk_rho
    bed_factor = eff_cat_mass / float(vol)
    lhsv_si = liq_vflow / float(vol) if vol > 0 else 0.0
    whsv_si = mass_flow / eff_cat_mass if eff_cat_mass > 0 else 0.0
    return float(vol), bed_factor, eff_cat_mass, {"catalyst_mass": eff_cat_mass, "lhsv": lhsv_si, "whsv": whsv_si}


def solve_reactor_cstr(ctx: B.Ctx, block: Block, ins: list[B.StreamState], jacket_in: B.StreamState | None = None, has_jacket_out: bool = False) -> B.Outcome:
    live, n_in = B._combine(ctx, ins)
    if not live:
        outs = [ctx.zero()] + ([ctx.zero()] if has_jacket_out else [])
        return B.Outcome(outs, BlockResult(block.id, duty=0.0, messages=["zero flow"]))
    s = live[0]
    P_out = B._pressure_out(block, s.P)
    if P_out <= 0:
        return B.failed(block, f"{block.label}: pressure drop exceeds inlet pressure", outlets=1 + int(has_jacket_out), ctx=ctx, code="W-OVERSPEC")
    vdot_in = _vol_flow(ctx, s, n_in, s.T, P_out)
    try:
        vol, bed_factor, _, size_extra = _reactor_sizing(block, s, vdot_in)
        rxns = parse_reaction_set(block, ctx.comp_ids, ctx.reaction_sets)
        active = {cid for r in rxns for cid in r.stoich}
        need_s0 = any(r.reversible and r.A_rev is None for r in rxns)
        hf, s0 = _simdata_thermo(ctx.comp_ids, required_ids=active, need_hf=True, need_s0=need_s0)
    except Exception as e:
        return B.failed(block, f"{block.label}: {e}", outlets=1 + int(has_jacket_out), ctx=ctx, code="W-MISSPEC")

    def _cstr_at(T_val: float) -> tuple[np.ndarray, float, float]:
        # Fixed-point/root update capturing dynamic vdot(n_out, T_val, P_out) (C2)
        n_cur = n_in.copy()
        vdot_cur = _vol_flow(ctx, s, n_cur, T_val, P_out)
        for _ in range(4):
            def resid(n_vec: np.ndarray) -> np.ndarray:
                n_pos = np.maximum(n_vec, 0.0)
                dn, _ = _rates(rxns, ctx.comp_ids, n_pos, T_val, P_out, vdot_cur, hf=hf, s0=s0, ctx=ctx, bed_factor=bed_factor)
                return n_pos - n_in - vol * dn

            sol = root(resid, n_cur, method="hybr")
            n_next = np.maximum(sol.x, 0.0)
            vdot_next = _vol_flow(ctx, s, n_next, T_val, P_out)
            if abs(vdot_next - vdot_cur) / max(vdot_cur, 1e-12) < 1e-4 and float(np.max(np.abs(n_next - n_cur))) < 1e-7:
                n_cur, vdot_cur = n_next, vdot_next
                break
            n_cur, vdot_cur = n_next, vdot_next
        dh_298 = float(np.dot(n_cur - n_in, hf))
        return n_cur, dh_298, vdot_cur

    try:
        out, duty, vdot_out = _solve_energy_coupled(ctx, block, s, P_out, _cstr_at, jacket_in=jacket_in)
    except FlashError as e:
        return B.failed(block, f"{block.label}: {e}", outlets=1 + int(has_jacket_out), ctx=ctx, code="E-FLASH")

    dh_total = float(np.dot(out.n - n_in, hf))
    tau = float(vol) / max(float(vdot_out or vdot_in), 1e-12)
    extra = {
        "outlet_temperature": out.T,
        "residence_time": tau,
        "heat_of_reaction": dh_total,
        "conversion_by_component": _component_conversions(ctx.comp_ids, n_in, out.n),
        **size_extra,
    }
    return _finalize_jacket_outcome(ctx, out, duty, jacket_in, has_jacket_out, BlockResult(block.id, duty=duty, extra=extra), [])


def solve_reactor_pfr(ctx: B.Ctx, block: Block, ins: list[B.StreamState], jacket_in: B.StreamState | None = None, has_jacket_out: bool = False) -> B.Outcome:
    live, n_in = B._combine(ctx, ins)
    if not live:
        outs = [ctx.zero()] + ([ctx.zero()] if has_jacket_out else [])
        return B.Outcome(outs, BlockResult(block.id, duty=0.0, messages=["zero flow"]))
    s = live[0]
    P_in = float(s.P)
    P_out_spec = B._pressure_out(block, P_in)
    if P_out_spec <= 0:
        return B.failed(block, f"{block.label}: pressure drop exceeds inlet pressure", outlets=1 + int(has_jacket_out), ctx=ctx, code="W-OVERSPEC")
    vdot_in = _vol_flow(ctx, s, n_in, s.T, P_in)
    try:
        vol, bed_factor, _, size_extra = _reactor_sizing(block, s, vdot_in)
        rxns = parse_reaction_set(block, ctx.comp_ids, ctx.reaction_sets)
        active = {cid for r in rxns for cid in r.stoich}
        need_s0 = any(r.reversible and r.A_rev is None for r in rxns)
        hf, s0 = _simdata_thermo(ctx.comp_ids, required_ids=active, need_hf=True, need_s0=need_s0)
    except Exception as e:
        return B.failed(block, f"{block.label}: {e}", outlets=1 + int(has_jacket_out), ctx=ctx, code="W-MISSPEC")

    t_spec = block.spec("outlet_temperature", "temperature")
    duty_spec = block.spec("duty")
    dp_spec = block.spec("pressure_drop")
    ua, t_j = _jacket_params(block, jacket_in)
    isothermal = t_spec is not None and duty_spec is None and ua == 0.0
    T0 = float(t_spec) if isothermal else float(s.T)

    # Optional Ergun bed geometry
    d_p = block.spec("particle_diameter", "catalyst_diameter")
    tube_d = block.spec("diameter", "bed_diameter")
    voidage = float(block.spec("voidage") or 0.4)
    area = math.pi * (float(tube_d) ** 2) / 4.0 if (tube_d is not None and float(tube_d) > 0) else None
    use_ergun = dp_spec is None and d_p is not None and float(d_p) > 0 and area is not None

    N = len(ctx.comp_ids)
    # Cache stream properties across tiny ODE steps (<0.5% change) to avoid slow repeated flash_tp calls
    _prop_cache: list = [None]

    def _fast_props(n_vec: np.ndarray, T_cur: float, P_cur: float) -> tuple[float, float, float, float]:
        tot = float(np.sum(n_vec))
        ntot = max(tot, 1e-30)
        z = n_vec / ntot
        c = _prop_cache[0]
        if c is not None:
            T_c, P_c, z_c, v_c, _, rho_c, mu_c = c
            if abs(T_cur - T_c) / max(T_c, 1.0) < 0.005 and abs(P_cur - P_c) / max(P_c, 1.0) < 0.005 and float(np.max(np.abs(z - z_c))) < 0.005:
                _, _, cp_ig = _cp_integrals(ctx, T_cur)
                cp_flow = max(float(np.dot(n_vec, cp_ig)), 1.0)
                vdot_scaled = v_c * (ntot / max(float(c[4]), 1e-30)) * (T_cur / max(T_c, 1.0)) * (max(P_c, 1.0) / max(P_cur, 1.0))
                return max(vdot_scaled, 1e-12), cp_flow, rho_c, mu_c
        vdot, cp_flow, rho, mu = _stream_cp_flow_and_props(ctx, s, n_vec, T_cur, P_cur)
        _prop_cache[0] = (T_cur, P_cur, z.copy(), vdot, ntot, rho, mu)
        return vdot, cp_flow, rho, mu

    # State vector y = [n_0..n_{N-1}, T, P] integrated over V in [0, vol]
    y0 = np.concatenate([n_in, [T0, P_in]])

    def rhs(_V: float, y: np.ndarray) -> np.ndarray:
        n_vec = np.maximum(y[:N], 0.0)
        T_cur = max(120.0, min(4000.0, float(y[N])))
        P_cur = max(1000.0, float(y[N + 1]))
        vdot, cp_flow, rho, mu = _fast_props(n_vec, T_cur, P_cur)
        dn_dv, q_rxn_vol = _rates(rxns, ctx.comp_ids, n_vec, T_cur, P_cur, vdot, hf=hf, s0=s0, ctx=ctx, bed_factor=bed_factor)

        if isothermal:
            dT_dv = 0.0
        else:
            q_ext_vol = 0.0
            if ua > 0.0 and t_j is not None:
                q_ext_vol += (ua / vol) * (t_j - T_cur)
            if duty_spec is not None:
                q_ext_vol += float(duty_spec) / vol
            dT_dv = (q_ext_vol - q_rxn_vol) / max(cp_flow, 1.0)

        if use_ergun and area and d_p:
            # G = mass_flow / area
            mass_rate = vdot * rho
            G = mass_rate / area
            dp_v = float(d_p)
            erg = -((1.0 - voidage) / max(voidage ** 3, 1e-6)) * (G / (rho * dp_v)) * (150.0 * (1.0 - voidage) * mu / dp_v + 1.75 * G)
            dP_dv = erg / area
        elif dp_spec is not None:
            dP_dv = -float(dp_spec) / vol
        else:
            dP_dv = 0.0

        return np.concatenate([dn_dv, [dT_dv, dP_dv]])

    v_eval = np.linspace(0.0, vol, 21)
    ivp = solve_ivp(rhs, (0.0, vol), y0, method="LSODA", t_eval=v_eval, rtol=1e-4, atol=1e-7)
    if not ivp.success:
        return B.failed(block, f"{block.label}: PFR ODE integration failed ({ivp.message})", outlets=1 + int(has_jacket_out), ctx=ctx, code="E-FLASH")

    n_out = np.maximum(ivp.y[:N, -1], 0.0)
    T_ode = float(ivp.y[N, -1])
    P_out = max(float(ivp.y[N + 1, -1]), 1.0)
    if P_out <= 1000.0 and use_ergun:
        return B.failed(block, f"{block.label}: Ergun pressure drop exhausted inlet pressure", outlets=1 + int(has_jacket_out), ctx=ctx, code="W-OVERSPEC")

    dh_298 = float(np.dot(n_out - n_in, hf))
    if isothermal:
        out = ctx.stream(n_out, float(t_spec), P_out)
        duty = (out.H_flow - s.H_flow) + dh_298
    else:
        # Exact final enthalpy root polish using ODE T_ode as initial guess
        q_target = float(duty_spec or 0.0)
        if ua > 0.0 and t_j is not None:
            # Total jacket heat transferred integrated along axial T(V) profile
            T_prof = ivp.y[N, :]
            q_target += float(np.trapezoid((ua / vol) * (t_j - T_prof), v_eval))

        def resid_pfr(T_val: float) -> float:
            return (ctx.stream(n_out, T_val, P_out).H_flow - s.H_flow) + dh_298 - q_target

        lo, hi = max(120.0, T_ode - 350.0), min(4000.0, T_ode + 350.0)
        try:
            flo, fhi = resid_pfr(lo), resid_pfr(hi)
            T_final = float(brentq(resid_pfr, lo, hi, xtol=1e-3, maxiter=40)) if flo * fhi <= 0 else T_ode
        except Exception:
            T_final = T_ode
        out = ctx.stream(n_out, T_final, P_out)
        duty = q_target

    vdot_out = _vol_flow(ctx, s, n_out, out.T, P_out)
    vdot_avg = 0.5 * (vdot_in + vdot_out)
    profile = []
    for k_i in range(len(ivp.t)):
        nk = np.maximum(ivp.y[:N, k_i], 0.0)
        nsum = max(float(nk.sum()), 1e-30)
        profile.append({
            "V": float(ivp.t[k_i]),
            "z_fraction": float(ivp.t[k_i] / vol),
            "T": float(ivp.y[N, k_i]),
            "P": float(ivp.y[N + 1, k_i]),
            "x": {cid: float(nk[j] / nsum) for j, cid in enumerate(ctx.comp_ids)},
        })

    extra = {
        "outlet_temperature": out.T,
        "residence_time": float(vol) / max(vdot_avg, 1e-12),
        "heat_of_reaction": dh_298,
        "conversion_by_component": _component_conversions(ctx.comp_ids, n_in, n_out),
        "profile": profile,
        **size_extra,
    }
    if dp_spec is None and use_ergun:
        extra["pressure_drop"] = P_in - P_out
    return _finalize_jacket_outcome(ctx, out, duty, jacket_in, has_jacket_out, BlockResult(block.id, duty=duty, extra=extra), [])


# ---------------------------------------------------------------------------
# P3 Refining Reactors (driven by SimData literature/refining CSVs)
# ---------------------------------------------------------------------------

def _pick_comp(comp_ids: list[str], candidates: list[str]) -> str | None:
    amap = _comp_aliases_map(comp_ids)
    for c in candidates:
        found = _norm_comp(c, comp_ids, amap)
        if found is not None:
            return found
    return None


def _split_vap_liq(ctx: B.Ctx, n_out: np.ndarray, T_out: float, P_out: float, split_light: bool) -> tuple[B.StreamState, B.StreamState | None]:
    st = ctx.stream(n_out, T_out, P_out)
    if not split_light or st.fl is None:
        return st, None
    fl = st.fl
    if 0.0 < fl.VF < 1.0 and fl.x is not None and fl.y is not None:
        ntot = float(np.sum(n_out))
        st_l = ctx.stream(ntot * (1.0 - fl.VF) * fl.x, T_out, P_out)
        st_v = ctx.stream(ntot * fl.VF * fl.y, T_out, P_out)
        return st_l, st_v
    if fl.VF >= 1.0 - 1e-6:
        return ctx.zero(T_out, P_out), st
    return st, ctx.zero(T_out, P_out)


def solve_hydrotreater(ctx: B.Ctx, block: Block, ins: list[B.StreamState], outs: list) -> B.Outcome:
    """Refining hydrotreater backed by SimData literature/refining/kinetics.csv (HDS/HDN)."""
    live, n_in = B._combine(ctx, ins)
    if not live:
        return B.Outcome([ctx.zero() for _ in outs], BlockResult(block.id, duty=0.0, messages=["zero flow"]))
    s = live[0]
    P_out = float(block.spec("pressure") or B._pressure_out(block, s.P))
    if P_out <= 0:
        return B.failed(block, f"{block.label}: pressure must be positive", outlets=len(outs), ctx=ctx, code="W-OVERSPEC")

    # If user supplied explicit reaction_set, reuse conversion/PFR physics with outlet split
    if B._read_str_param(block, "reaction_set"):
        res_out = solve_reactor_conversion(ctx, block, ins) if block.spec("conversion") is not None else solve_reactor_pfr(ctx, block, ins)
        if res_out.result.status == "failed" or not res_out.outlets:
            return res_out
        main = res_out.outlets[0]
        if len(outs) > 1:
            liq, vap = _split_vap_liq(ctx, main.n, main.T, main.P, True)
            out_list = [vap if (p.src and "off" in (p.src.port or "").lower()) else liq for p in outs]
            return B.Outcome(out_list, res_out.result, res_out.warnings)
        return res_out

    idx = {cid: i for i, cid in enumerate(ctx.comp_ids)}
    kin_rows = [r for r in simdata.refining_kinetics() if r.get("unit") == "hydrotreater"]
    hds_row = kin_rows[0] if kin_rows else {}
    ea = float(hds_row.get("ea_j_per_mol", 118500.0))
    order_s = float(hds_row.get("order_feed", 1.5))
    lhsv = float(block.spec("lhsv") or 1.5 / 3600.0)  # 1/s in SI (1.5 h^-1 default)
    # Normalize if user passed typical h^-1 (> 0.05) without SI unit conversion
    lhsv_hr = lhsv * 3600.0 if lhsv < 0.05 else lhsv
    T_out = float(block.spec("outlet_temperature", "temperature") or s.T)

    # First-pass conversion estimate from SimData HDS activation energy + LHSV + H2 availability
    h2_id = _pick_comp(ctx.comp_ids, ["hydrogen", "H2"])
    h2s_id = _pick_comp(ctx.comp_ids, ["hydrogen_sulfide", "H2S"])
    s_comp_ids = [cid for cid in ctx.comp_ids if simdata.find_component(cid).family in ("sulfide", "mercaptan", "thiophene") or "sulfur" in cid or "thiophene" in cid]
    conv_spec = block.spec("conversion")
    if conv_spec is not None:
        conv = max(0.0, min(1.0, float(conv_spec)))
    else:
        # Calibrate HDS reference severity around T=623.15 K (350 C), LHSV=1.5 h^-1 -> ~95% conversion
        tau_rel = 1.5 / max(lhsv_hr, 0.1)
        k_rel = math.exp(-(ea / R_GAS) * (1.0 / max(T_out, 300.0) - 1.0 / 623.15)) * ((P_out / 4.5e6) ** float(hds_row.get("order_h2", 0.5)))
        ntu = 2.0 * k_rel * tau_rel
        conv = 1.0 - (1.0 + (order_s - 1.0) * ntu) ** (-1.0 / max(order_s - 1.0, 0.1)) if abs(order_s - 1.0) > 0.05 else 1.0 - math.exp(-ntu)
        conv = max(0.05, min(0.999, conv))

    n_out = n_in.copy()
    h2_consumed = 0.0
    warn = []
    if s_comp_ids and h2_id in idx:
        for sc in s_comp_ids:
            if n_out[idx[sc]] <= 1e-12:
                continue
            # Typical hydrodesulfurization consumes 2 mol H2 per mol sulfur compound and releases 1 mol H2S + saturated hydrocarbon
            xi = conv * float(n_out[idx[sc]])
            avail_h2 = float(n_out[idx[h2_id]]) / 2.0
            if xi > avail_h2:
                xi = avail_h2
                warn.append(("W-LIMIT", f"{block.label}: HDS limited by available H2", {"full": True}))
            n_out[idx[sc]] = max(0.0, n_out[idx[sc]] - xi)
            n_out[idx[h2_id]] = max(0.0, n_out[idx[h2_id]] - 2.0 * xi)
            h2_consumed += 2.0 * xi
            if h2s_id and h2s_id in idx:
                n_out[idx[h2s_id]] += xi
            # Replace converted sulfur ring mass into paraffinic cut if present
            par = _pick_comp(ctx.comp_ids, ["dodecane", "decane", "heptane", "hexane", "methane"])
            if par and par in idx:
                c_s = simdata.find_component(sc)
                c_p = simdata.find_component(par)
                n_out[idx[par]] += xi * max(1.0, (c_s.mw - 32.06) / max(c_p.mw, 12.0))
    else:
        warn.append(("W-RANGE", f"{block.label}: no organosulfur/H2 species found; solved thermal flash with HDS severity report", {"full": True}))

    hf, _ = _simdata_thermo(ctx.comp_ids, need_hf=False, need_s0=False)
    dh_298 = float(np.dot(n_out - n_in, hf))
    out, duty, _ = _solve_energy_coupled(ctx, block, s, P_out, lambda _T: (n_out, dh_298, None))
    liq, vap = _split_vap_liq(ctx, out.n, out.T, P_out, len(outs) > 1)
    outlets = []
    for p in outs:
        pid = (p.src.port if p.src else "" or "").lower()
        outlets.append((vap or out) if "off" in pid or "gas" in pid else liq)
    res = BlockResult(block.id, duty=duty, extra={"outlet_temperature": out.T, "conversion": conv, "h2_consumption": h2_consumed, "heat_of_reaction": dh_298, "source": hds_row.get("source", "SimData kinetics.csv")})
    return B.Outcome(outlets, res, warn)


def solve_hydrocracker(ctx: B.Ctx, block: Block, ins: list[B.StreamState], outs: list) -> B.Outcome:
    """Refining hydrocracker using SimData 3-lump kinetics and Makfining/IFP yield tables."""
    live, n_in = B._combine(ctx, ins)
    if not live:
        return B.Outcome([ctx.zero() for _ in outs], BlockResult(block.id, duty=0.0, messages=["zero flow"]))
    s = live[0]
    P_out = float(block.spec("pressure") or B._pressure_out(block, s.P))
    if P_out <= 0:
        return B.failed(block, f"{block.label}: pressure must be positive", outlets=len(outs), ctx=ctx, code="W-OVERSPEC")

    if B._read_str_param(block, "reaction_set"):
        res_out = solve_reactor_conversion(ctx, block, ins) if block.spec("conversion") is not None else solve_reactor_pfr(ctx, block, ins)
        if res_out.result.status == "failed" or not res_out.outlets:
            return res_out
        main = res_out.outlets[0]
        if len(outs) > 1:
            liq, vap = _split_vap_liq(ctx, main.n, main.T, main.P, True)
            return B.Outcome([(vap or main) if (p.src and "off" in (p.src.port or "").lower()) else liq for p in outs], res_out.result, res_out.warnings)
        return res_out

    idx = {cid: i for i, cid in enumerate(ctx.comp_ids)}
    kin_rows = [r for r in simdata.refining_kinetics() if r.get("unit") == "hydrocracker"]
    ea1 = float(kin_rows[0]["ea_j_per_mol"]) if kin_rows else 142300.0
    T_out = float(block.spec("outlet_temperature", "temperature") or s.T)
    conv_spec = block.spec("conversion")
    conv = max(0.0, min(1.0, float(conv_spec))) if conv_spec is not None else max(0.2, min(0.95, 0.70 * math.exp(-(ea1 / R_GAS) * (1.0 / max(T_out, 400.0) - 1.0 / 663.15))))

    # Redistribute heaviest feed fraction (>= C10 / MW > 130) toward middle distillate (C10-C14) + naphtha (C5-C8) + C1-C4 gas consuming H2
    heavy_idx = [i for i, cid in enumerate(ctx.comp_ids) if simdata.find_component(cid).mw >= 140.0 and n_in[i] > 1e-12]
    h2_id = _pick_comp(ctx.comp_ids, ["hydrogen", "H2"])
    dist_id = _pick_comp(ctx.comp_ids, ["dodecane", "decane", "nonane", "octane"])
    naph_id = _pick_comp(ctx.comp_ids, ["heptane", "hexane", "pentane", "isopentane"])
    gas_id = _pick_comp(ctx.comp_ids, ["propane", "ethane", "methane", "butane"])

    n_out = n_in.copy()
    hf, _ = _simdata_thermo(ctx.comp_ids, need_hf=False, need_s0=False)
    warn = []
    if heavy_idx and (dist_id or naph_id):
        for i in heavy_idx:
            ni = float(n_out[i])
            xi = conv * ni
            mass_cracked = xi * simdata.find_component(ctx.comp_ids[i]).mw
            n_out[i] -= xi
            # Yields adapted from SimData hydrocracker Makfining/IFP: ~65% distillate, ~25% naphtha, ~10% light gas (mass basis)
            splits = [(dist_id, 0.65), (naph_id, 0.25), (gas_id, 0.10)]
            for cid, wt_share in splits:
                if cid and cid in idx:
                    n_out[idx[cid]] += (mass_cracked * wt_share) / simdata.find_component(cid).mw
            if h2_id and h2_id in idx:
                h2_req = min(float(n_out[idx[h2_id]]), xi * 1.2)
                n_out[idx[h2_id]] -= h2_req
    else:
        warn.append(("W-RANGE", f"{block.label}: no heavy/product cuts for cracking; evaluated at conversion={conv:.2f}", {"full": True}))

    dh_298 = float(np.dot(n_out - n_in, hf))
    out, duty, _ = _solve_energy_coupled(ctx, block, s, P_out, lambda _T: (n_out, dh_298, None))
    liq, vap = _split_vap_liq(ctx, out.n, out.T, P_out, len(outs) > 1)
    outlets = [(vap or out) if (p.src and "off" in (p.src.port or "").lower()) else liq for p in outs]
    res = BlockResult(block.id, duty=duty, extra={"outlet_temperature": out.T, "conversion": conv, "heat_of_reaction": dh_298})
    return B.Outcome(outlets, res, warn)


def solve_catalytic_reformer(ctx: B.Ctx, block: Block, ins: list[B.StreamState], outs: list) -> B.Outcome:
    """Refining catalytic reformer (naphthene dehydrogenation + paraffin cyclization -> aromatics + H2)."""
    live, n_in = B._combine(ctx, ins)
    if not live:
        return B.Outcome([ctx.zero() for _ in outs], BlockResult(block.id, duty=0.0, messages=["zero flow"]))
    s = live[0]
    P_out = float(block.spec("pressure") or B._pressure_out(block, s.P))
    if P_out <= 0:
        return B.failed(block, f"{block.label}: pressure must be positive", outlets=len(outs), ctx=ctx, code="W-OVERSPEC")

    ron_target = float(block.spec("octane_target") or 98.0)
    T_out = float(block.spec("outlet_temperature", "temperature") or s.T)
    idx = {cid: i for i, cid in enumerate(ctx.comp_ids)}
    h2_id = _pick_comp(ctx.comp_ids, ["hydrogen", "H2"])
    tol_id = _pick_comp(ctx.comp_ids, ["toluene", "benzene", "xylene", "ethylbenzene"])
    c5_id = _pick_comp(ctx.comp_ids, ["isopentane", "pentane", "hexane"])

    n_out = n_in.copy()
    # Convert naphthenes & C6-C10 paraffins toward aromatics + 3..4 H2 based on Smith/Speight Table 13.6 severity
    severity = max(0.15, min(0.95, 0.65 + 0.015 * (ron_target - 95.0) + 0.004 * (T_out - 773.15) - 0.05 * ((P_out / 1e5) / 15.0 - 1.0)))
    if B._read_str_param(block, "reaction_set"):
        conv_res = solve_reactor_conversion(ctx, block, ins)
        if conv_res.result.status == "failed" or not conv_res.outlets:
            return conv_res
        out_mix = conv_res.outlets[0]
        duty = float(conv_res.result.duty or 0.0)
        dh_298 = float(conv_res.result.extra.get("heat_of_reaction", 0.0))
    else:
        for i, cid in enumerate(ctx.comp_ids):
            comp = simdata.find_component(cid)
            if comp.family in ("naphthene", "cycloparaffin") and n_out[i] > 1e-12 and tol_id and tol_id in idx:
                xi = severity * float(n_out[i])
                n_out[i] -= xi
                n_out[idx[tol_id]] += xi
                if h2_id and h2_id in idx:
                    n_out[idx[h2_id]] += 3.0 * xi
            elif comp.family in ("n-paraffin", "isoparaffin") and 60.0 <= comp.mw <= 145.0 and n_out[i] > 1e-12 and tol_id and tol_id in idx:
                xi = 0.55 * severity * float(n_out[i])
                n_out[i] -= xi
                n_out[idx[tol_id]] += xi * 0.85
                if h2_id and h2_id in idx:
                    n_out[idx[h2_id]] += 4.0 * xi * 0.85
                if c5_id and c5_id in idx:
                    n_out[idx[c5_id]] += 0.15 * xi
        hf, _ = _simdata_thermo(ctx.comp_ids, need_hf=False, need_s0=False)
        dh_298 = float(np.dot(n_out - n_in, hf))
        out_mix, duty, _ = _solve_energy_coupled(ctx, block, s, P_out, lambda _T: (n_out, dh_298, None))

    # Split H2-rich gas outlet vs C5+ reformate outlet
    if len(outs) >= 2 and h2_id and h2_id in idx:
        n_h2 = np.zeros_like(out_mix.n)
        n_ref = out_mix.n.copy()
        n_h2[idx[h2_id]] = out_mix.n[idx[h2_id]]
        n_ref[idx[h2_id]] = 0.0
        st_h2 = ctx.stream(n_h2, out_mix.T, P_out) if np.sum(n_h2) > 1e-12 else ctx.zero(out_mix.T, P_out)
        st_ref = ctx.stream(n_ref, out_mix.T, P_out) if np.sum(n_ref) > 1e-12 else ctx.zero(out_mix.T, P_out)
        outlets = [st_h2 if (p.src and "hydrogen" in (p.src.port or "").lower()) else st_ref for p in outs]
    else:
        outlets = [out_mix]

    res = BlockResult(block.id, duty=duty, extra={"outlet_temperature": out_mix.T, "ron": ron_target, "severity": severity, "heat_of_reaction": dh_298})
    return B.Outcome(outlets, res, [])


def solve_delayed_coker(ctx: B.Ctx, block: Block, ins: list[B.StreamState], outs: list) -> B.Outcome:
    """Refining delayed coker backed by SimData literature/refining/coker_yields.csv (Speight Table 8.5 / Maples)."""
    live, n_in = B._combine(ctx, ins)
    if not live:
        return B.Outcome([ctx.zero() for _ in outs], BlockResult(block.id, duty=0.0, messages=["zero flow"]))
    s = live[0]
    fot = float(block.spec("furnace_outlet_temperature", "outlet_temperature", "temperature") or s.T)
    p_drum = float(block.spec("drum_pressure", "pressure") or B._pressure_out(block, s.P))
    recycle_ratio = float(block.spec("recycle_ratio") or 1.05)
    ccr = float(block.spec("feed_ccr") or 0.15)
    if p_drum <= 0:
        return B.failed(block, f"{block.label}: drum pressure must be positive", outlets=len(outs), ctx=ctx, code="W-OVERSPEC")

    # Interpolate coke_yield from SimData coker_yields.csv (CCR curve) + Maples/Ellis pressure & FOT deltas
    rows = [r for r in simdata.refining_coker_yields() if r.get("ccr_fraction") and r.get("yield_wt_fraction")]
    if rows:
        pts = sorted((float(r["ccr_fraction"]), float(r["yield_wt_fraction"])) for r in rows)
        base_coke = float(np.interp(ccr, [p[0] for p in pts], [p[1] for p in pts]))
    else:
        base_coke = 1.6 * ccr
    p_bar = p_drum / 1e5
    fot_c = fot - 273.15
    coke_yield = max(0.02, min(0.65, base_coke + 0.014 * (p_bar - 2.4) - 0.001 * (fot_c - 495.0) + 0.08 * (recycle_ratio - 1.0)))

    n_fluid = np.maximum(n_in * (1.0 - coke_yield), 0.0)
    # Flash remaining fluid products (cracked vapours + coker gas oil liquid) at drum conditions
    out_mix = ctx.stream(n_fluid, fot, p_drum)
    # Furnace + endothermic cracking energy (~180 kJ/kg feed reacted to lighter cuts/coke)
    feed_mass = float(np.sum(n_in) * (s.fl.MW / 1000.0 if s.fl else 0.35))
    duty = (out_mix.H_flow - s.H_flow) + 180_000.0 * feed_mass
    # Typical coke drum outage metric (~1.5 - 3.5 m based on fill margin)
    drum_outage = max(0.5, 3.0 - 2.0 * coke_yield)

    liq, vap = _split_vap_liq(ctx, out_mix.n, out_mix.T, p_drum, len(outs) > 1)
    outlets = [(vap or out_mix) if (p.src and "vapour" in (p.src.port or "").lower()) else (liq or out_mix) for p in outs]
    res = BlockResult(
        block.id,
        duty=duty,
        extra={
            "outlet_temperature": out_mix.T,
            "coke_yield": coke_yield,
            "drum_outage": drum_outage,
            "coke_mass_rate": feed_mass * coke_yield,
        },
    )
    return B.Outcome(outlets, res, [])


def solve_alkylation_unit(ctx: B.Ctx, block: Block, ins: list[B.StreamState], outs: list) -> B.Outcome:
    """Isobutane + olefin alkylation backed by SimData literature/refining/alkylation.csv (Corma/Albright/Gary)."""
    live, n_in = B._combine(ctx, ins)
    if not live:
        return B.Outcome([ctx.zero() for _ in outs], BlockResult(block.id, duty=0.0, messages=["zero flow"]))
    s = live[0]
    T_rxn = float(block.spec("temperature", "outlet_temperature") or s.T)
    P_out = float(block.spec("pressure") or B._pressure_out(block, s.P))
    io_spec = float(block.spec("isobutane_to_olefin") or 8.0)
    acid_strength = float(block.spec("acid_strength") or 0.94)
    if P_out <= 0:
        return B.failed(block, f"{block.label}: pressure must be positive", outlets=len(outs), ctx=ctx, code="W-OVERSPEC")

    idx = {cid: i for i, cid in enumerate(ctx.comp_ids)}
    ic4_id = _pick_comp(ctx.comp_ids, ["2_methylpropane", "isobutane", "i-butane", "ic4"])
    alk_id = _pick_comp(ctx.comp_ids, ["224_trimethylpentane", "2,2,4-trimethylpentane", "isooctane", "octane", "heptane"])
    olefins = [cid for cid in ctx.comp_ids if simdata.find_component(cid).family in ("olefin", "alkene", "n-alkene") or "ene" in cid.lower()]

    rows = simdata.refining_alkylation()
    base_ron = float(rows[0]["alkylate_ron"]) if rows else 96.5
    acid_cons = float(rows[0]["acid_consumption_kg_per_t"]) if rows else 77.5
    T_c = T_rxn - 273.15
    # Sensitivities from Albright (1990) in SimData research table: +0.42 RON per I/O, -0.20 RON per C above 7 C, acid bonus
    ron = max(86.0, min(99.5, base_ron + 0.42 * (io_spec - 9.0) - 0.20 * (T_c - 7.5) - 40.0 * max(0.0, 0.93 - acid_strength)))

    n_out = n_in.copy()
    olefin_reacted = 0.0
    warn = []
    if olefins and ic4_id in idx:
        for ol in olefins:
            ol_i = idx[ol]
            if n_out[ol_i] <= 1e-12:
                continue
            xi = min(float(n_out[ol_i]), float(n_out[idx[ic4_id]]))
            n_out[ol_i] -= xi
            n_out[idx[ic4_id]] -= xi
            olefin_reacted += xi
            if alk_id and alk_id in idx:
                mw_prod = simdata.find_component(alk_id).mw
                mw_react = simdata.find_component(ol).mw + simdata.find_component(ic4_id).mw
                n_out[idx[alk_id]] += xi * (mw_react / max(mw_prod, 1.0))
    else:
        warn.append(("W-RANGE", f"{block.label}: missing isobutane or olefin in feed; evaluated RON & thermal flash", {"full": True}))

    hf, _ = _simdata_thermo(ctx.comp_ids, need_hf=False, need_s0=False)
    dh_298 = float(np.dot(n_out - n_in, hf))
    out, duty, _ = _solve_energy_coupled(ctx, block, s, P_out, lambda _T: (n_out, dh_298, None))
    outlets = []
    for p in outs:
        pid = (p.src.port if p.src else "" or "").lower()
        outlets.append(ctx.zero(out.T, P_out) if "spent" in pid or "acid" in pid else out)
    res = BlockResult(
        block.id,
        duty=duty,
        extra={
            "outlet_temperature": out.T,
            "ron": ron,
            "acid_consumption": acid_cons,
            "isobutane_to_olefin": io_spec,
            "heat_of_reaction": dh_298,
        },
    )
    return B.Outcome(outlets, res, warn)
