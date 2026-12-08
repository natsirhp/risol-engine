"""Detailed Total / Vapour / Liquid stream thermophysical, transport, combustion, and speciation properties."""
from __future__ import annotations

import functools
from typing import Any

import numpy as np
from chemicals import combustion
from chemicals.utils import R
from thermo import Chemical, ChemicalConstantsPackage, Mixture

from . import simdata

# Standard reference condition matching SimData SD-1 std_us & GPA 8173 (60 F, 1 atm).
T_STD = 288.705556
P_STD = 101325.353180
VM_STD_GAS = R * T_STD / P_STD
RHO_WATER_60F = 999.016  # kg/m3 at 60 F


def _safe_corr(fn) -> float | None:
    try:
        v = fn()
        if v is None:
            return None
        f = float(v)
        return f if np.isfinite(f) else None
    except Exception:
        return None


@functools.lru_cache(maxsize=32)
def _cached_correlations(cas_tuple: tuple[str, ...]):
    """Cache PropertyCorrelationsPackage per component-CAS tuple for fast mixture transport evaluations."""
    _, props = ChemicalConstantsPackage.from_IDs(list(cas_tuple))
    return props


@functools.lru_cache(maxsize=256)
def component_heating_values(cas: str) -> tuple[float, float]:
    """Return ``(LHV_J_per_mol, HHV_J_per_mol)`` for ideal-gas combustion at 298.15 K (0 for inerts)."""
    try:
        c = Chemical(cas)
        if not c.atoms or not combustion.is_combustible(cas, c.atoms):
            return 0.0, 0.0
        hhv_mol = 0.0
        if c.Hcg is not None and np.isfinite(c.Hcg):
            hhv_mol = max(0.0, -float(c.Hcg) * float(c.MW) / 1000.0)
        elif c.Hfm is not None and np.isfinite(c.Hfm):
            cd = combustion.combustion_data(c.atoms, Hf=float(c.Hfm))
            hhv_mol = max(0.0, abs(float(cd.HHV)))
        if hhv_mol <= 0.0:
            return 0.0, 0.0
        cd = combustion.combustion_data(c.atoms, Hf=float(c.Hfm)) if c.Hfm is not None else None
        n_h2o = float(cd.stoichiometry.get("H2O", 0.0)) if cd is not None else 0.5 * float(c.atoms.get("H", 0))
        lhv_mol = combustion.LHV_from_HHV(hhv_mol, n_h2o)
        return max(0.0, float(lhv_mol)), float(hhv_mol)
    except Exception:
        return 0.0, 0.0


def transport_props(comp_ids: list[str], z: np.ndarray, T: float, P: float) -> dict[str, float | None]:
    """Evaluate liquid and vapour transport properties, heat capacities, and surface tension at ``(T, P, z)``."""
    comps = [simdata.find_component(cid) for cid in comp_ids]
    cas_tuple = tuple(c.cas for c in comps)
    zs = [float(zi) for zi in z]
    T_f, P_f = float(T), float(P)
    try:
        props = _cached_correlations(cas_tuple)
        mu_l = _safe_corr(lambda: props.ViscosityLiquidMixture(T_f, P_f, zs=zs))
        mu_v = _safe_corr(lambda: props.ViscosityGasMixture(T_f, P_f, zs=zs))
        k_l = _safe_corr(lambda: props.ThermalConductivityLiquidMixture(T_f, P_f, zs=zs))
        k_v = _safe_corr(lambda: props.ThermalConductivityGasMixture(T_f, P_f, zs=zs))
        cp_l = _safe_corr(lambda: props.HeatCapacityLiquidMixture(T_f, P_f, zs=zs))
        cp_v = _safe_corr(lambda: props.HeatCapacityGasMixture(T_f, P_f, zs=zs))
        sigma = _safe_corr(lambda: props.SurfaceTensionMixture(T_f, P_f, zs=zs))
        return {
            "mu_l": mu_l if (mu_l is not None and mu_l > 0.0) else None,
            "mu_v": mu_v if (mu_v is not None and mu_v > 0.0) else None,
            "k_l": k_l if (k_l is not None and k_l > 0.0) else None,
            "k_v": k_v if (k_v is not None and k_v > 0.0) else None,
            "cp_l": cp_l if (cp_l is not None and cp_l > 0.0) else None,
            "cp_v": cp_v if (cp_v is not None and cp_v > 0.0) else None,
            "sigma": sigma if (sigma is not None and sigma >= 0.0) else None,
        }
    except Exception:
        try:
            m = Mixture(list(cas_tuple), zs=zs, T=T_f, P=P_f)
            return {
                "mu_l": float(m.mul) if m.mul is not None else None,
                "mu_v": float(m.mug) if m.mug is not None else None,
                "k_l": float(m.kl) if m.kl is not None else None,
                "k_v": float(m.kg) if m.kg is not None else None,
                "cp_l": float(m.Cplm) if m.Cplm is not None else None,
                "cp_v": float(m.Cpgm) if m.Cpgm is not None else None,
                "sigma": float(m.sigma) if m.sigma is not None else None,
            }
        except Exception:
            return {"mu_l": None, "mu_v": None, "k_l": None, "k_v": None, "cp_l": None, "cp_v": None, "sigma": None}


def _phase_column(
    *,
    T: float,
    P: float,
    molar_fraction: float,
    molar_flow: float,
    mw: float | None,
    rho: float | None,
    Z: float | None,
    h_molar: float | None,
    s_molar: float | None,
    cp_molar: float | None,
    mu: float | None,
    k_th: float | None,
    sigma: float | None,
    std_liq_vm: float | None,
    actual_vol: float | None,
    cp_ig_molar: float | None,
    nhv_molar: float | None,
) -> dict[str, Any]:
    mass_flow = (molar_flow * mw / 1000.0) if mw is not None else None
    sg = ((mw / 1000.0) / std_liq_vm / RHO_WATER_60F) if (mw and std_liq_vm and std_liq_vm > 0) else None
    api = (141.5 / sg - 131.5) if (sg and sg > 0) else None
    std_liq_flow = (molar_flow * std_liq_vm) if std_liq_vm is not None else None
    std_vap_flow = molar_flow * VM_STD_GAS
    mass_h = (h_molar / (mw / 1000.0)) if (h_molar is not None and mw and mw > 0) else None
    mass_s = (s_molar / (mw / 1000.0)) if (s_molar is not None and mw and mw > 0) else None
    mass_cp = (cp_molar / (mw / 1000.0)) if (cp_molar is not None and mw and mw > 0) else None
    nu = (mu / rho) if (mu is not None and rho is not None and rho > 0) else None
    cp_cv = (cp_ig_molar / (cp_ig_molar - R)) if (cp_ig_molar is not None and cp_ig_molar > R) else None
    nhv_vol = (nhv_molar / VM_STD_GAS) if nhv_molar is not None else None
    return {
        "temperature": float(T),
        "pressure": float(P),
        "fraction": float(molar_fraction),
        "molecular_weight": float(mw) if mw is not None else None,
        "mass_density": float(rho) if rho is not None else None,
        "molar_flow": float(molar_flow),
        "mass_flow": float(mass_flow) if mass_flow is not None else None,
        "actual_volume_flow": float(actual_vol) if actual_vol is not None else None,
        "std_vapour_vol_flow": float(std_vap_flow),
        "std_liquid_vol_flow": float(std_liq_flow) if std_liq_flow is not None else None,
        "compressibility": float(Z) if Z is not None else None,
        "specific_gravity": float(sg) if sg is not None else None,
        "api_gravity": float(api) if api is not None else None,
        "enthalpy_flow": float(molar_flow * h_molar) if h_molar is not None else None,
        "enthalpy_molar": float(h_molar) if h_molar is not None else None,
        "mass_enthalpy": float(mass_h) if mass_h is not None else None,
        "entropy_molar": float(s_molar) if s_molar is not None else None,
        "mass_entropy": float(mass_s) if mass_s is not None else None,
        "cp_molar": float(cp_molar) if cp_molar is not None else None,
        "mass_cp": float(mass_cp) if mass_cp is not None else None,
        "ideal_gas_cp_cv_ratio": float(cp_cv) if cp_cv is not None else None,
        "dynamic_viscosity": float(mu) if mu is not None else None,
        "kinematic_viscosity": float(nu) if nu is not None else None,
        "thermal_conductivity": float(k_th) if k_th is not None else None,
        "surface_tension": float(sigma) if sigma is not None else None,
        "net_ideal_gas_heating_value_vol": float(nhv_vol) if nhv_vol is not None else None,
    }


def compute_stream_properties(
    comp_ids: list[str],
    pp: Any,
    st: Any,
    phase_tp_fn=None,
) -> dict[str, Any]:
    """Compute flat SI extras plus Total/Vapour/Liquid phase breakdown for one solved StreamState."""
    fl = st.fl
    if fl is None:
        return {}
    # If water + hydrocarbons/organics coexist in the liquid phase and 3-phase VLLE has not yet run, check LL split
    if (
        fl.x is not None
        and getattr(fl, "x2", None) is None
        and getattr(pp, "flash_tp_vlle", None) is not None
        and len(comp_ids) >= 2
    ):
        has_water = any(c.lower() in ("water", "h2o") and xi > 1e-5 for c, xi in zip(comp_ids, fl.x))
        has_non_aq = any(c.lower() not in ("water", "h2o") and xi > 1e-5 for c, xi in zip(comp_ids, fl.x))
        if has_water and has_non_aq:
            try:
                fl_vlle = pp.flash_tp_vlle(st.T, st.P, st.z)
                if getattr(fl_vlle, "x2", None) is not None:
                    fl = fl_vlle
            except Exception:
                pass
    z = st.z
    vf = float(fl.VF)
    lf = 1.0 - vf
    x2 = getattr(fl, "x2", None)
    lf1 = float(fl.LF1) if (x2 is not None and getattr(fl, "LF1", None) is not None) else lf
    lf2 = float(fl.LF2) if (x2 is not None and getattr(fl, "LF2", None) is not None) else 0.0
    n_tot = float(st.total)
    n_v = n_tot * vf
    n_l = n_tot * lf
    n_l1 = n_tot * lf1
    n_l2 = n_tot * lf2

    if phase_tp_fn is not None:
        tp = phase_tp_fn(comp_ids, fl, z, st.T, st.P)
    else:
        tp = _default_phase_transport(comp_ids, fl, z, st.T, st.P)

    mw_tot = float(fl.MW)
    mw_v = float(fl.MW_vapour) if fl.MW_vapour is not None else (float(np.dot(fl.y, pp.MW)) if fl.y is not None else None)
    mw_l = float(fl.MW_liquid) if fl.MW_liquid is not None else (float(np.dot(fl.x, pp.MW)) if fl.x is not None else None)

    rho_v = float(fl.rho_vapour) if fl.rho_vapour is not None else None
    rho_l = float(fl.rho_liquid) if fl.rho_liquid is not None else None
    m_tot = n_tot * mw_tot / 1000.0
    m_v = (n_v * mw_v / 1000.0) if mw_v is not None else 0.0
    m_l = (n_l * mw_l / 1000.0) if mw_l is not None else 0.0

    v_vol = (m_v / rho_v) if (rho_v and rho_v > 0 and n_v > 0) else 0.0
    l_vol = (m_l / rho_l) if (rho_l and rho_l > 0 and n_l > 0) else 0.0
    act_vol = v_vol + l_vol
    rho_tot = (m_tot / act_vol) if act_vol > 0 else (rho_v if rho_v is not None else rho_l)

    std_vols = pp.std_liquid_molar_volumes()
    std_vm_tot = float(np.dot(z, std_vols))
    std_vm_v = float(np.dot(fl.y, std_vols)) if fl.y is not None else None
    std_vm_l = float(np.dot(fl.x, std_vols)) if fl.x is not None else None

    cp_l_m = float(fl.cp_liquid) if getattr(fl, "cp_liquid", None) is not None else tp.get("cp_l")
    cp_v_m = float(fl.cp_vapour) if getattr(fl, "cp_vapour", None) is not None else tp.get("cp_v")
    if cp_l_m is not None and cp_v_m is not None:
        cp_tot_m = lf * cp_l_m + vf * cp_v_m
    elif vf >= 0.5 and cp_v_m is not None:
        cp_tot_m = cp_v_m
    else:
        cp_tot_m = cp_l_m if cp_l_m is not None else cp_v_m

    # Ideal gas Cp/Cv uses mixture heat capacity of gas (phase-weighted when two-phase or z overall)
    cp_ig_v = tp.get("cp_v")
    cp_ig_l = tp.get("cp_l")  # wait: props.HeatCapacityGasMixture for liquid composition or overall below
    cp_ig_tot = cp_ig_v if (fl.y is not None and vf >= 0.5 and cp_ig_v is not None) else tp.get("cp_ig_z") or cp_ig_v

    cas_list = [simdata.find_component(cid).cas for cid in comp_ids]
    hv_pairs = [component_heating_values(cas) for cas in cas_list]
    lhv_vec = np.array([p[0] for p in hv_pairs], dtype=float)
    hhv_vec = np.array([p[1] for p in hv_pairs], dtype=float)
    nhv_tot_m = float(np.dot(z, lhv_vec))
    ghv_tot_m = float(np.dot(z, hhv_vec))
    nhv_v_m = float(np.dot(fl.y, lhv_vec)) if fl.y is not None else None
    nhv_l_m = float(np.dot(fl.x, lhv_vec)) if fl.x is not None else None

    z_tot = None
    if fl.Z_liquid is not None and fl.Z_vapour is not None:
        z_tot = lf * float(fl.Z_liquid) + vf * float(fl.Z_vapour)
    elif fl.Z_vapour is not None:
        z_tot = float(fl.Z_vapour)
    elif fl.Z_liquid is not None:
        z_tot = float(fl.Z_liquid)

    mu_l, mu_v = tp.get("mu_l"), tp.get("mu_v")
    k_l, k_v = tp.get("k_l"), tp.get("k_v")
    sigma = tp.get("sigma") if fl.x is not None else None

    total_col = _phase_column(
        T=st.T, P=st.P, molar_fraction=1.0, molar_flow=n_tot, mw=mw_tot, rho=rho_tot, Z=z_tot,
        h_molar=fl.H, s_molar=fl.S, cp_molar=cp_tot_m,
        mu=mu_v if vf > 0.5 else mu_l, k_th=k_v if vf > 0.5 else k_l, sigma=sigma,
        std_liq_vm=std_vm_tot, actual_vol=act_vol, cp_ig_molar=cp_ig_tot, nhv_molar=nhv_tot_m,
    )
    vapor_col = _phase_column(
        T=st.T, P=st.P, molar_fraction=vf, molar_flow=n_v, mw=mw_v, rho=rho_v, Z=fl.Z_vapour,
        h_molar=getattr(fl, "H_vapour", None), s_molar=getattr(fl, "S_vapour", None), cp_molar=cp_v_m,
        mu=mu_v, k_th=k_v, sigma=None,
        std_liq_vm=std_vm_v, actual_vol=v_vol, cp_ig_molar=cp_ig_v, nhv_molar=nhv_v_m,
    ) if fl.y is not None else None
    liquid_col = _phase_column(
        T=st.T, P=st.P, molar_fraction=lf1 if x2 is not None else lf, molar_flow=n_l1 if x2 is not None else n_l,
        mw=mw_l, rho=rho_l, Z=fl.Z_liquid,
        h_molar=getattr(fl, "H_liquid", None), s_molar=getattr(fl, "S_liquid", None), cp_molar=cp_l_m,
        mu=mu_l, k_th=k_l, sigma=sigma,
        std_liq_vm=std_vm_l, actual_vol=(n_l1 * (mw_l or mw_tot) / 1000.0 / rho_l) if (x2 is not None and rho_l and rho_l > 0) else l_vol,
        cp_ig_molar=cp_ig_tot if fl.y is None else None, nhv_molar=nhv_l_m,
    ) if fl.x is not None else None

    heavy_liquid_col = None
    mixed_liquid_col = None
    if x2 is not None and lf2 > 1e-12:
        mw_l2 = float(fl.MW_heavy_liquid) if getattr(fl, "MW_heavy_liquid", None) is not None else float(np.dot(x2, pp.MW))
        rho_l2 = float(fl.rho_heavy_liquid) if getattr(fl, "rho_heavy_liquid", None) is not None else None
        m_l2 = n_l2 * mw_l2 / 1000.0
        l2_vol = (m_l2 / rho_l2) if (rho_l2 and rho_l2 > 0) else 0.0
        tp_l2 = transport_props(comp_ids, x2, st.T, st.P)
        std_vm_l2 = float(np.dot(x2, std_vols))
        nhv_l2 = float(np.dot(x2, lhv_vec))
        cp_l2 = float(fl.cp_heavy_liquid) if getattr(fl, "cp_heavy_liquid", None) is not None else tp_l2.get("cp_l")
        heavy_liquid_col = _phase_column(
            T=st.T, P=st.P, molar_fraction=lf2, molar_flow=n_l2, mw=mw_l2, rho=rho_l2, Z=getattr(fl, "Z_heavy_liquid", None),
            h_molar=getattr(fl, "H_heavy_liquid", None), s_molar=getattr(fl, "S_heavy_liquid", None), cp_molar=cp_l2,
            mu=tp_l2.get("mu_l"), k_th=tp_l2.get("k_l"), sigma=tp_l2.get("sigma"),
            std_liq_vm=std_vm_l2, actual_vol=l2_vol, cp_ig_molar=None, nhv_molar=nhv_l2,
        )
        # Combined mixed liquid (L1 + L2)
        x_mix = (lf1 * np.array(fl.x, dtype=float) + lf2 * np.array(x2, dtype=float)) / max(lf, 1e-30)
        mw_mix_l = float(np.dot(x_mix, pp.MW))
        l1_vol = (n_l1 * (mw_l or mw_tot) / 1000.0 / rho_l) if (rho_l and rho_l > 0) else 0.0
        m_mix_l = (n_l1 * (mw_l or mw_tot) / 1000.0) + m_l2
        vol_mix_l = l1_vol + l2_vol
        rho_mix_l = (m_mix_l / vol_mix_l) if vol_mix_l > 0 else rho_l
        h_mix_l = ((lf1 * (getattr(fl, "H_liquid", 0.0) or 0.0) + lf2 * (getattr(fl, "H_heavy_liquid", 0.0) or 0.0)) / max(lf, 1e-30))
        cp_mix_l = ((lf1 * (cp_l_m or 0.0) + lf2 * (cp_l2 or 0.0)) / max(lf, 1e-30)) if (cp_l_m or cp_l2) else None
        mixed_liquid_col = _phase_column(
            T=st.T, P=st.P, molar_fraction=lf, molar_flow=n_l, mw=mw_mix_l, rho=rho_mix_l, Z=fl.Z_liquid,
            h_molar=h_mix_l, s_molar=getattr(fl, "S_liquid", None), cp_molar=cp_mix_l,
            mu=mu_l, k_th=k_l, sigma=sigma,
            std_liq_vm=float(np.dot(x_mix, std_vols)), actual_vol=vol_mix_l, cp_ig_molar=None, nhv_molar=float(np.dot(x_mix, lhv_vec)),
        )

    extra: dict[str, Any] = {
        "enthalpy_molar": float(fl.H),
        "enthalpy_flow": float(st.H_flow),
        "entropy_molar": float(fl.S),
        "molecular_weight": mw_tot,
        "phases": fl.phases,
        "molar_fraction_vapour": vf,
        "molar_fraction_liquid": lf,
        "vapour_molar_flow": n_v,
        "liquid_molar_flow": n_l,
        "vapour_mass_flow": m_v,
        "liquid_mass_flow": m_l,
        "actual_volume_flow": act_vol,
        "vapour_actual_vol_flow": v_vol,
        "liquid_actual_vol_flow": l_vol,
        "std_vapour_vol_flow": total_col["std_vapour_vol_flow"],
        "std_liquid_vol_flow": total_col["std_liquid_vol_flow"],
        "net_ideal_gas_heating_value_molar": nhv_tot_m,
        "net_ideal_gas_heating_value_mass": (nhv_tot_m / (mw_tot / 1000.0)) if mw_tot > 0 else 0.0,
        "net_ideal_gas_heating_value_vol": nhv_tot_m / VM_STD_GAS,
        "gross_ideal_gas_heating_value_molar": ghv_tot_m,
    }
    optional_pairs = (
        ("mass_density", total_col["mass_density"]),
        ("density_liquid", rho_l),
        ("density_vapour", rho_v),
        ("mw_liquid", mw_l),
        ("mw_vapour", mw_v),
        ("compressibility", z_tot),
        ("compressibility_liquid", fl.Z_liquid),
        ("compressibility_vapour", fl.Z_vapour),
        ("specific_gravity", total_col["specific_gravity"]),
        ("api_gravity", total_col["api_gravity"]),
        ("mass_enthalpy", total_col["mass_enthalpy"]),
        ("mass_entropy", total_col["mass_entropy"]),
        ("enthalpy_molar_liquid", getattr(fl, "H_liquid", None)),
        ("enthalpy_molar_vapour", getattr(fl, "H_vapour", None)),
        ("entropy_molar_liquid", getattr(fl, "S_liquid", None)),
        ("entropy_molar_vapour", getattr(fl, "S_vapour", None)),
        ("cp_molar", cp_tot_m),
        ("cp_molar_liquid", cp_l_m),
        ("cp_molar_vapour", cp_v_m),
        ("mass_cp", total_col["mass_cp"]),
        ("ideal_gas_cp_cv_ratio", total_col["ideal_gas_cp_cv_ratio"]),
        ("dynamic_viscosity_liquid", mu_l),
        ("dynamic_viscosity_vapour", mu_v),
        ("kinematic_viscosity_liquid", liquid_col["kinematic_viscosity"] if liquid_col else None),
        ("kinematic_viscosity_vapour", vapor_col["kinematic_viscosity"] if vapor_col else None),
        ("thermal_conductivity_liquid", k_l),
        ("thermal_conductivity_vapour", k_v),
        ("surface_tension", sigma),
    )
    for k, v in optional_pairs:
        if v is not None:
            extra[k] = float(v)

    if fl.x is not None:
        extra["liquid_composition"] = {cid: float(xi) for cid, xi in zip(comp_ids, fl.x)}
    if x2 is not None:
        extra["heavy_liquid_composition"] = {cid: float(xi) for cid, xi in zip(comp_ids, x2)}
        extra["molar_fraction_light_liquid"] = lf1
        extra["molar_fraction_heavy_liquid"] = lf2
    if fl.y is not None:
        extra["vapour_composition"] = {cid: float(yi) for cid, yi in zip(comp_ids, fl.y)}
    if getattr(fl, "speciation", None) is not None:
        extra["speciation"] = dict(fl.speciation)

    phase_table: dict[str, Any] = {"total": {k: v for k, v in total_col.items() if v is not None}}
    if vapor_col is not None:
        phase_table["vapor"] = {k: v for k, v in vapor_col.items() if v is not None}
    if liquid_col is not None:
        phase_table["liquid"] = {k: v for k, v in liquid_col.items() if v is not None}
    if heavy_liquid_col is not None:
        phase_table["heavy_liquid"] = {k: v for k, v in heavy_liquid_col.items() if v is not None}
    if mixed_liquid_col is not None:
        phase_table["mixed_liquid"] = {k: v for k, v in mixed_liquid_col.items() if v is not None}
    extra["phase_table"] = phase_table
    return extra


def _default_phase_transport(comp_ids: list[str], fl: Any, z: np.ndarray, T: float, P: float) -> dict[str, float | None]:
    out: dict[str, float | None] = {
        "mu_l": None, "mu_v": None, "k_l": None, "k_v": None,
        "cp_l": None, "cp_v": None, "sigma": None, "cp_ig_z": None,
    }
    tp_l = transport_props(comp_ids, fl.x, T, P) if fl.x is not None else None
    if tp_l is not None:
        out["mu_l"], out["k_l"], out["cp_l"], out["sigma"] = tp_l["mu_l"], tp_l["k_l"], tp_l["cp_l"], tp_l["sigma"]
        out["cp_ig_z"] = tp_l["cp_v"]
    if fl.y is not None:
        same = tp_l is not None and fl.x is not None and np.allclose(fl.x, fl.y, atol=1e-12)
        tp_v = tp_l if same else transport_props(comp_ids, fl.y, T, P)
        out["mu_v"], out["k_v"], out["cp_v"] = tp_v["mu_v"], tp_v["k_v"], tp_v["cp_v"]
        if out["cp_ig_z"] is None:
            out["cp_ig_z"] = tp_v["cp_v"]
    return out
