"""R19 / P6 Stream analyses and plots: property/composition, phase envelope (with critical/cricondenbar/
cricondentherm markers), van der Waals-Platteeuw hydrate dissociation curve, RVP/TVP, D86/TBP boiling curve,
CO2 freeze-out temperature, flash curve, and viscosity/density vs T.
"""
from __future__ import annotations

import csv
import functools
import math
from typing import Any

import numpy as np
from scipy.optimize import brentq

from . import blocks as B
from . import contract, simdata, stream_props
from .flowsheet import Engine
from .thermo_pkg import FlashError

K_B = 1.380649e-23
R_GAS = 8.3144626


@functools.lru_cache(maxsize=1)
def _hydrate_params() -> dict[tuple[str, str], dict[str, float]]:
    path = simdata.root() / "templates" / "hydrate_parameters.csv"
    out: dict[tuple[str, str], dict[str, float]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            g = (row.get("guest") or "").strip().lower().replace("-", "_")
            st_k = (row.get("structure") or "").strip()
            par = (row.get("parameter") or "").strip()
            val = (row.get("value") or "").strip()
            if g and st_k and par and val:
                out.setdefault((g, st_k), {})[par] = float(val)
    return out


def _canon_guest(cid: str) -> str:
    k = cid.strip().lower().replace("-", "_").replace(" ", "_")
    return {
        "ch4": "methane", "methane": "methane",
        "c2h6": "ethane", "ethane": "ethane",
        "c3h8": "propane", "propane": "propane",
        "ic4h10": "isobutane", "i_butane": "isobutane", "isobutane": "isobutane",
        "nc4h10": "n_butane", "butane": "n_butane", "n_butane": "n_butane",
        "co2": "co2", "carbon_dioxide": "co2",
        "h2s": "h2s", "hydrogen_sulfide": "h2s",
        "n2": "nitrogen", "nitrogen": "nitrogen",
        "water": "water", "h2o": "water",
    }.get(k, k)


def _kihara_langmuir(T: float, a_A: float, sigma_A: float, eps_k: float, R_cav_A: float, z_coord: int) -> float:
    """vdW-Platteeuw Langmuir constant C_mj(T) in 1/Pa via 24-pt spherical shell integration."""
    r_max = max(R_cav_A - a_A - 0.05, 0.1)
    rs = np.linspace(1e-4, r_max * 0.995, 24)
    dr = float(rs[1] - rs[0])
    integ = 0.0
    for r in rs:
        ratio = r / R_cav_A
        rp = max(1.0 - ratio - a_A / R_cav_A, 1e-4)
        rm = max(1.0 + ratio - a_A / R_cav_A, 1e-4)
        d10 = ((rp ** -10) - (rm ** -10)) / (10.0 * ratio)
        d11 = ((rp ** -11) - (rm ** -11)) / (11.0 * ratio)
        d4 = ((rp ** -4) - (rm ** -4)) / (4.0 * ratio)
        d5 = ((rp ** -5) - (rm ** -5)) / (5.0 * ratio)
        rep = ((sigma_A / R_cav_A) ** 12) * (d10 + (a_A / R_cav_A) * d11)
        att = ((sigma_A / R_cav_A) ** 6) * (d4 + (a_A / R_cav_A) * d5)
        w_over_k = 2.0 * z_coord * eps_k * (rep - att)
        exp_val = math.exp(max(min(-w_over_k / max(T, 1.0), 50.0), -80.0))
        integ += exp_val * (r * r) * dr
    return (4.0 * math.pi / (K_B * max(T, 1.0))) * (integ * 1e-30)


def _hydrate_curve(eng: Engine, st: B.StreamState, pressures: np.ndarray) -> dict[str, Any]:
    ctx = eng.ctx
    assert ctx is not None
    params = _hydrate_params()
    if not params:
        return {"status": "unavailable", "reason": "SimData templates/hydrate_parameters.csv is empty.", "points": []}
    has_water = any(_canon_guest(c) == "water" and zi > 1e-5 for c, zi in zip(ctx.comp_ids, st.z))
    if not has_water:
        return {"status": "unavailable", "reason": "Water is not present in the stream; no aqueous hydrate phase forms.", "points": []}
    guests = [(i, _canon_guest(c)) for i, c in enumerate(ctx.comp_ids) if _canon_guest(c) != "water"]
    formers = [(i, g) for i, g in guests if (g, "sI") in params or (g, "sII") in params]
    if not formers:
        return {"status": "unavailable", "reason": "No hydrate-forming guest species found in stream.", "points": []}

    dry_z = st.z.copy()
    for i, c in enumerate(ctx.comp_ids):
        if _canon_guest(c) == "water":
            dry_z[i] = 0.0
    if float(dry_z.sum()) <= 1e-12:
        return {"status": "unavailable", "reason": "Stream is pure water with no hydrate-forming guest gas.", "points": []}
    dry_z /= float(dry_z.sum())
    water_idx = next(i for i, c in enumerate(ctx.comp_ids) if _canon_guest(c) == "water")
    # Aqueous phase water activity (saturated free water ~1.0 unless inhibitor like MEG/MeOH present)
    inh_frac = sum(float(st.z[i]) for i, c in enumerate(ctx.comp_ids) if _canon_guest(c) in ("methanol", "meg", "deg", "teg", "ethanol"))
    xw_liq = max(1.0 - inh_frac / max(inh_frac + float(st.z[water_idx]), 1e-9), 0.3)

    # Cavity geometries per structure: [(R_A, z_coord, nu_per_water)]
    cavities = {
        "sI": [(3.95, 20, 1.0 / 23.0), (4.33, 24, 3.0 / 23.0)],
        "sII": [(3.91, 20, 2.0 / 17.0), (4.73, 28, 1.0 / 17.0)],
    }

    def mu_diff(T: float, P: float, sk: str) -> float:
        ref = params.get(("water", sk))
        if not ref:
            return 1.0
        T0 = 273.15
        dmu0 = ref["delta_mu0"]
        dh0 = ref["delta_h0"]
        dV0 = ref["delta_V0"]
        dcp = ref["delta_cp"]
        # Delta(mu_w/(RT)) integrated with linear dH(T) = dh0 + dcp*(T - T0)
        term_h = (dh0 - dcp * T0) * (1.0 / T0 - 1.0 / T) / R_GAS + (dcp / R_GAS) * math.log(T / T0)
        term_v = (dV0 * max(P - 101325.0, 0.0)) / (R_GAS * T)
        return dmu0 / (R_GAS * T0) - term_h + term_v

    pts: list[dict[str, Any]] = []
    for p in pressures:
        p_val = float(p)
        best_T: float | None = None
        best_struct = ""
        for sk in ("sI", "sII"):
            if ("water", sk) not in params:
                continue
            valid_guests = [(i, g) for i, g in formers if (g, sk) in params]
            if not valid_guests:
                continue

            def resid(T_val: float) -> float:
                try:
                    lnphi_g, _, _ = ctx.pp.phase_props("g", T_val, p_val, dry_z)
                except Exception:
                    lnphi_g = np.zeros_like(dry_z)
                sum_cav = 0.0
                for r_cav, z_c, nu_c in cavities[sk]:
                    theta_den = 0.0
                    for i, g in valid_guests:
                        gp = params[(g, sk)]
                        c_mj = _kihara_langmuir(T_val, gp["a"], gp["sigma"], gp["epsilon_k"], r_cav, z_c)
                        fj = dry_z[i] * p_val * math.exp(min(float(lnphi_g[i]), 20.0))
                        theta_den += c_mj * fj
                    sum_cav += nu_c * math.log(1.0 + theta_den)
                return mu_diff(T_val, p_val, sk) + math.log(max(xw_liq, 0.1)) - sum_cav

            try:
                f_lo, f_hi = resid(240.0), resid(315.0)
                if f_lo * f_hi <= 0:
                    t_eq = float(brentq(resid, 240.0, 315.0, xtol=1e-4, maxiter=50))
                    if best_T is None or t_eq > best_T:
                        best_T = t_eq
                        best_struct = sk
            except Exception:
                continue
        if best_T is not None:
            pts.append({"P": p_val, "T": best_T, "structure": best_struct})
    return {
        "status": "computed" if pts else "unavailable",
        "reason": "" if pts else "No hydrate formation point found in 240-315 K for this pressure range.",
        "points": pts,
    }


def _resolve_stream_state(model: contract.Model, stream_ident: str) -> tuple[Engine, contract.Stream, B.StreamState]:
    eng = Engine(model)
    eng.run()
    target = next((s for s in model.streams if s.id == stream_ident or s.name == stream_ident), None)
    if target is None:
        raise ValueError(f"stream '{stream_ident}' not found in model")
    st = eng.states.get(target.id)
    if st is None or st.empty or eng.ctx is None:
        raise ValueError(f"stream '{stream_ident}' has no solved state")
    return eng, target, st


def _transport_props(comp_ids: list[str], z: np.ndarray, T: float, P: float) -> dict[str, float | None]:
    return stream_props.transport_props(comp_ids, z, T, P)


def _phase_transport_props(comp_ids: list[str], fl: Any, z: np.ndarray, T: float, P: float) -> dict[str, float | None]:
    """Evaluate liquid and vapour transport properties on equilibrium phase compositions when present."""
    if fl is None:
        return _transport_props(comp_ids, z, T, P)
    out: dict[str, float | None] = {
        "mu_l": None, "mu_v": None, "k_l": None, "k_v": None,
        "cp_l": None, "cp_v": None, "sigma": None, "cp_ig_z": None,
    }
    tp_l = _transport_props(comp_ids, fl.x, T, P) if fl.x is not None else None
    if tp_l is not None:
        out["mu_l"], out["k_l"], out["cp_l"] = tp_l["mu_l"], tp_l["k_l"], tp_l["cp_l"]
        out["sigma"] = tp_l.get("sigma")
        out["cp_ig_z"] = tp_l.get("cp_v")
    if fl.y is not None:
        tp_v = tp_l if (tp_l is not None and fl.x is not None and np.allclose(fl.x, fl.y, atol=1e-12)) else _transport_props(comp_ids, fl.y, T, P)
        out["mu_v"], out["k_v"], out["cp_v"] = tp_v["mu_v"], tp_v["k_v"], tp_v["cp_v"]
        if out["cp_ig_z"] is None:
            out["cp_ig_z"] = tp_v.get("cp_v")
    return out


def _property_analysis(eng: Engine, st: B.StreamState) -> dict[str, Any]:
    ctx = eng.ctx
    assert ctx is not None
    fl = st.fl
    z = st.z
    mws = np.array([simdata.find_component(cid).mw for cid in ctx.comp_ids], dtype=float)
    mass_w = z * mws
    mass_w = mass_w / max(float(mass_w.sum()), 1e-30)

    detail = stream_props.compute_stream_properties(ctx.comp_ids, ctx.pp, st, phase_tp_fn=_phase_transport_props)
    k_vals = {}
    if fl is not None and fl.x is not None and fl.y is not None:
        for cid, xi, yi in zip(ctx.comp_ids, fl.x, fl.y):
            k_vals[cid] = float(yi / xi) if xi > 1e-15 else None

    return {
        "temperature_K": float(st.T),
        "pressure_Pa": float(st.P),
        "molar_flow_mol_s": float(st.total),
        "mass_flow_kg_s": float(st.total * (fl.MW if fl else 0.0) / 1000.0),
        "vapour_fraction": float(fl.VF) if fl else 0.0,
        "molecular_weight_kg_kmol": float(fl.MW) if fl else 0.0,
        "enthalpy_J_mol": float(fl.H) if fl else 0.0,
        "entropy_J_mol_K": float(fl.S) if fl else 0.0,
        "cp_J_mol_K": detail.get("cp_molar"),
        "density_liquid_kg_m3": float(fl.rho_liquid) if (fl and fl.rho_liquid) else None,
        "density_vapour_kg_m3": float(fl.rho_vapour) if (fl and fl.rho_vapour) else None,
        "viscosity_liquid_Pa_s": detail.get("dynamic_viscosity_liquid"),
        "viscosity_vapour_Pa_s": detail.get("dynamic_viscosity_vapour"),
        "thermal_conductivity_liquid_W_m_K": detail.get("thermal_conductivity_liquid"),
        "thermal_conductivity_vapour_W_m_K": detail.get("thermal_conductivity_vapour"),
        "surface_tension_N_m": detail.get("surface_tension"),
        "kinematic_viscosity_liquid_m2_s": detail.get("kinematic_viscosity_liquid"),
        "kinematic_viscosity_vapour_m2_s": detail.get("kinematic_viscosity_vapour"),
        "phase_table": detail.get("phase_table"),
        "speciation": detail.get("speciation"),
        "components": [
            {
                "id": cid,
                "mole_fraction": float(zi),
                "mass_fraction": float(wi),
                "liquid_mole_fraction": float(fl.x[i]) if (fl is not None and fl.x is not None) else None,
                "vapour_mole_fraction": float(fl.y[i]) if (fl is not None and fl.y is not None) else None,
                "k_value": k_vals.get(cid),
            }
            for i, (cid, zi, wi) in enumerate(zip(ctx.comp_ids, z, mass_w))
        ],
    }


def _phase_envelope(eng: Engine, st: B.StreamState, p_min: float | None, p_max: float | None, points: int) -> dict[str, Any]:
    ctx = eng.ctx
    assert ctx is not None
    pcs = [simdata.find_component(cid).pc for cid in ctx.comp_ids]
    pc_mix = float(np.dot(st.z, np.array(pcs)))
    p_lo = float(p_min) if p_min is not None else 1.0e5
    p_hi = float(p_max) if p_max is not None else max(p_lo * 2.0, min(pc_mix * 0.95, 1.2e7))
    pressures = np.linspace(p_lo, p_hi, max(5, int(points)))

    bubble_pts: list[dict[str, float]] = []
    dew_pts: list[dict[str, float]] = []
    for p in pressures:
        try:
            fb = ctx.pp.flash_pvf(float(p), 0.0, st.n)
            bubble_pts.append({"P": float(p), "T": float(fb.T)})
        except FlashError:
            pass
        try:
            fd = ctx.pp.flash_pvf(float(p), 1.0, st.n)
            dew_pts.append({"P": float(p), "T": float(fd.T)})
        except FlashError:
            pass
    markers: dict[str, dict[str, float]] = {}
    all_pts = bubble_pts + dew_pts
    if all_pts:
        cbar = max(all_pts, key=lambda pt: pt["P"])
        ctherm = max(all_pts, key=lambda pt: pt["T"])
        tc_est = float(sum(zi * simdata.find_component(cid).tc for cid, zi in zip(ctx.comp_ids, st.z)))
        pc_est = pc_mix
        markers = {
            "cricondenbar": {"T": float(cbar["T"]), "P": float(cbar["P"])},
            "cricondentherm": {"T": float(ctherm["T"]), "P": float(ctherm["P"])},
            "critical_estimate": {"T": tc_est, "P": pc_est},
        }
    return {
        "bubble": bubble_pts,
        "dew": dew_pts,
        "markers": markers,
        "hydrate_curve": _hydrate_curve(eng, st, pressures),
    }


def _flash_curve(eng: Engine, st: B.StreamState, t_min: float | None, t_max: float | None, points: int) -> dict[str, Any]:
    ctx = eng.ctx
    assert ctx is not None
    t_lo = float(t_min) if t_min is not None else max(120.0, float(st.T) - 60.0)
    t_hi = float(t_max) if t_max is not None else float(st.T) + 80.0
    temps = np.linspace(t_lo, t_hi, max(5, int(points)))
    rows: list[dict[str, float]] = []
    for T in temps:
        try:
            fl = ctx.pp.flash_tp(float(T), float(st.P), st.n)
            rows.append({"T": float(T), "P": float(st.P), "VF": float(fl.VF), "H": float(fl.H), "S": float(fl.S)})
        except FlashError:
            pass
    return {"pressure_Pa": float(st.P), "points": rows}


def _transport_vs_t(eng: Engine, st: B.StreamState, t_min: float | None, t_max: float | None, points: int) -> dict[str, Any]:
    ctx = eng.ctx
    assert ctx is not None
    t_lo = float(t_min) if t_min is not None else max(150.0, float(st.T) - 50.0)
    t_hi = float(t_max) if t_max is not None else float(st.T) + 80.0
    temps = np.linspace(t_lo, t_hi, max(5, int(points)))
    rows: list[dict[str, float | None]] = []
    for T in temps:
        try:
            fl = ctx.pp.flash_tp(float(T), float(st.P), st.n)
            tp = _phase_transport_props(ctx.comp_ids, fl, st.z, float(T), float(st.P))
            rows.append({
                "T": float(T),
                "density_liquid": float(fl.rho_liquid) if fl.rho_liquid else None,
                "density_vapour": float(fl.rho_vapour) if fl.rho_vapour else None,
                "viscosity_liquid": tp["mu_l"],
                "viscosity_vapour": tp["mu_v"],
            })
        except FlashError:
            pass
    return {"pressure_Pa": float(st.P), "points": rows}


def _flow_assurance_extras(eng: Engine, st: B.StreamState) -> dict[str, Any]:
    """Compute RVP/TVP, D86/TBP boiling curve (at 1 atm), and CO2 freeze-out temperature & margin."""
    ctx = eng.ctx
    assert ctx is not None
    # True Vapor Pressure at stream T and Reid Vapor Pressure proxy at 37.8 C (310.93 K) via bubble pressure scan
    def bubble_p_at(T_k: float) -> float | None:
        try:
            lo, hi = 1.0e2, 2.0e7
            if ctx.pp.flash_tp(T_k, lo, st.z).VF < 1e-6 or ctx.pp.flash_tp(T_k, hi, st.z).VF > 1e-6:
                return None
            return float(brentq(lambda p: ctx.pp.flash_tp(T_k, p, st.z).VF - 1e-3, lo, hi, xtol=1.0, maxiter=45))
        except Exception:
            return None

    tvp = bubble_p_at(float(st.T))
    rvp = bubble_p_at(310.9278)

    # D86/TBP atmospheric boiling curve: temperature at VF = [0, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0] at 1 atm
    boiling_curve: list[dict[str, float]] = []
    for vf_pt in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
        try:
            fb = ctx.pp.flash_pvf(101325.0, vf_pt, st.n)
            boiling_curve.append({"vf": vf_pt, "T_K": float(fb.T)})
        except Exception:
            pass

    # CO2 freeze-out (sublimation curve from 130..216.58 K: ln P_sub(Pa) = 26.86 - 3116 / T, Perry / GPSA)
    co2_info: dict[str, Any] = {"present": False}
    co2_idx = next((i for i, c in enumerate(ctx.comp_ids) if _canon_guest(c) == "co2"), None)
    if co2_idx is not None and float(st.z[co2_idx]) > 1e-7:
        y_co2 = float(st.fl.y[co2_idx]) if (st.fl is not None and st.fl.y is not None) else float(st.z[co2_idx])
        p_co2 = max(y_co2 * float(st.P), 1.0)
        t_freeze = min(3116.0 / max(26.86 - math.log(p_co2), 5.0), 216.58)
        co2_info = {
            "present": True,
            "co2_mole_fraction": float(st.z[co2_idx]),
            "freeze_out_T_K": float(t_freeze),
            "margin_K": float(st.T - t_freeze),
            "risk": bool(st.T < t_freeze + 5.0),
        }

    return {
        "tvp_Pa": tvp,
        "rvp_Pa": rvp,
        "boiling_curve_1atm": boiling_curve,
        "co2_freeze_out": co2_info,
    }


def analyze_stream(
    model: contract.Model,
    stream_ident: str,
    kind: str = "all",
    t_min: float | None = None,
    t_max: float | None = None,
    p_min: float | None = None,
    p_max: float | None = None,
    points: int = 20,
) -> dict[str, Any]:
    eng, target, st = _resolve_stream_state(model, stream_ident)
    out: dict[str, Any] = {
        "format": "risol-stream-analysis",
        "version": 1,
        "stream": {"id": target.id, "name": target.name},
        "kind": kind,
    }
    if kind in ("property", "all"):
        out["property"] = _property_analysis(eng, st)
    if kind in ("phase_envelope", "all"):
        out["phase_envelope"] = _phase_envelope(eng, st, p_min, p_max, points)
    if kind in ("flash_curve", "all"):
        out["flash_curve"] = _flash_curve(eng, st, t_min, t_max, points)
    if kind in ("transport_vs_t", "all"):
        out["transport_vs_t"] = _transport_vs_t(eng, st, t_min, t_max, points)
    if kind in ("flow_assurance", "all"):
        out["flow_assurance"] = _flow_assurance_extras(eng, st)
    return out
