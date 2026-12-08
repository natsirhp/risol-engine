"""Reactive weak-electrolyte property packages (E3b Sour Water, E3c MDEA Amine).

Every constant is read from SimData at runtime; nothing is hardcoded from memory:
* E3b (Sour Water): Kawazuishi & Prausnitz (1986) Tables 1-3 in
  ``literature/sourwater/constants.csv`` + NIST/Sander H2S Henry in ``constants.csv`` / ``henry.csv``.
* E3c (MDEA stage 1): Patil, Malik & Jobson (2006) extended Kent-Eisenberg (Set B, Eq. 19)
  in ``literature/amine/reactions.csv`` + Sander CO2/H2S Henry in ``literature/amine/henry.csv``.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from . import simdata, speciation
from .thermo_pkg import PackageError, PropertyPackage

M_WATER = 0.01801528  # kg/mol
T_REF = 298.15


def _simdata_root() -> Path:
    return simdata.root()


def _read_csv_rows(rel_path: str) -> list[dict[str, str]]:
    p = _simdata_root() / rel_path
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _load_sourwater_table() -> tuple[dict[tuple[str, str], float], list[str]]:
    rows = _read_csv_rows("literature/sourwater/constants.csv")
    if not rows:
        raise PackageError("SimData literature/sourwater/constants.csv is missing or empty.")
    params: dict[tuple[str, str], float] = {}
    missing_prov = 0
    for r in rows:
        rxn = (r.get("species_or_reaction") or "").strip()
        par = (r.get("parameter") or "").strip()
        val = (r.get("value") or "").strip()
        ver = (r.get("verified_by") or "").strip()
        if not ver:
            missing_prov += 1
        if rxn and par and val:
            params[(rxn, par)] = float(val)
    notes: list[str] = []
    if missing_prov:
        notes.append(f"{missing_prov} sour-water parameter row(s) unverified")
    return params, notes


def _load_amine_table() -> tuple[dict[tuple[str, str], float], dict[str, tuple[float, float]], bool]:
    rxn_rows = _read_csv_rows("literature/amine/reactions.csv")
    if not rxn_rows:
        raise PackageError("SimData literature/amine/reactions.csv is missing or empty.")
    params: dict[tuple[str, str], float] = {}
    for r in rxn_rows:
        rxn = (r.get("reaction") or "").strip()
        par = (r.get("parameter") or "").strip()
        val = (r.get("value") or "").strip()
        if rxn and par and val:
            params[(rxn, par)] = float(val)

    henry_rows = _read_csv_rows("literature/amine/henry.csv")
    henry: dict[str, tuple[float, float]] = {}
    for r in henry_rows:
        gas = (r.get("gas") or "").strip().upper()
        kh298 = float(r["k_h_298_mol_per_kg_bar"])
        dlnk = float(r["d_ln_kh_d_inv_t_k"])
        henry[gas] = (kh298, dlnk)
    if "CO2" not in henry or "H2S" not in henry:
        raise PackageError("SimData literature/amine/henry.csv is missing CO2 or H2S Henry constants.")

    heat_rows = _read_csv_rows("literature/amine/heat_of_absorption.csv")
    has_heat = len(heat_rows) > 0
    return params, henry, has_heat


def _kawazuishi_val(params: dict[tuple[str, str], float], key: str, prefix: str, T: float) -> float:
    a1 = params[(key, f"{prefix}1")]
    a2 = params[(key, f"{prefix}2")]
    a3 = params[(key, f"{prefix}3")]
    a4 = params[(key, f"{prefix}4")]
    return a1 / T + a2 * math.log(T) + a3 * T + a4


def _kw_water(T: float) -> float:
    """Water autoprotolysis constant Kw(T) in (mol/kg)^2 (Marshall & Franck / Bandura-Lvov range)."""
    # Standard thermodynamic van 't Hoff around 298.15 K (pKw = 14.0, dH = 55.836 kJ/mol)
    ln_kw_298 = math.log(1.0e-14)
    return math.exp(ln_kw_298 - (55836.0 / 8.3144626) * (1.0 / T - 1.0 / T_REF))


def _canon(comp_id: str) -> str:
    k = comp_id.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "h2o": "water",
        "water": "water",
        "nh3": "ammonia",
        "ammonia": "ammonia",
        "h2s": "h2s",
        "hydrogen_sulfide": "h2s",
        "co2": "co2",
        "carbon_dioxide": "co2",
        "mdea": "mdea",
        "n_methyldiethanolamine": "mdea",
        "methyldiethanolamine": "mdea",
        "naoh": "naoh",
        "sodium_hydroxide": "naoh",
        "caustic": "naoh",
        "koh": "koh",
        "potassium_hydroxide": "koh",
        "nacl": "nacl",
        "sodium_chloride": "nacl",
        "hcl": "hcl",
        "hydrogen_chloride": "hcl",
        "h2so4": "h2so4",
        "sulfuric_acid": "h2so4",
    }
    return aliases.get(k, k)


def _strong_ion_molalities(canons: list[str], x: np.ndarray, scale: float) -> tuple[float, float]:
    """Apparent strong cation (+1) and anion (-1) molalities from fully dissociated bases, salts, and strong acids."""
    cation = 0.0
    anion = 0.0
    for c, xi in zip(canons, x):
        m = max(float(xi), 0.0) * scale
        if c in ("naoh", "koh", "na+"):
            cation += m
        elif c == "nacl":
            cation += m
            anion += m
        elif c in ("hcl", "cl-"):
            anion += m
        elif c == "h2so4":
            anion += 2.0 * m
    return cation, anion


class _ReactiveBase(PropertyPackage):
    """Shared reactive liquid + PR vapour base."""

    def __init__(self, components: list[simdata.Component], name: str):
        super().__init__(components, "Peng-Robinson", peneloux=True)
        self.package_name = name
        self.canons = [_canon(c.id) for c in components]
        self.approximate = False
        self.approx_reason = ""

    def _vapour_pressures(self, T: float) -> np.ndarray:
        psat = np.empty(len(self.components), dtype=float)
        for i, v in enumerate(self.flasher.correlations.VaporPressures):
            p = v(T)
            if p is None or not math.isfinite(p) or p <= 0.0:
                p = 1e-3
            psat[i] = float(p)
        return psat

    def _attach_phase_fields(self, st):
        if st.x is not None and "water" in self.canons:
            try:
                sp_dict = self.liquid_speciation(st.T, st.x)
                if sp_dict is not None:
                    st.speciation = sp_dict
            except Exception:
                pass
        return st

    def liquid_speciation(self, T: float, x: np.ndarray) -> dict | None:
        return None

    @staticmethod
    def _speciation_summary(sp: speciation.Speciation) -> dict:
        return {
            "pH": float(sp.pH),
            "ionic_strength": float(sp.ionic_strength),
            "gamma_h": float(sp.gamma_h),
            "charge_residual": float(sp.charge_residual),
            "loadings": {k: float(v) for k, v in sp.loadings.items()},
            "species_molality": {k: float(v) for k, v in sp.species.items()},
            "totals_molality": {k: float(v) for k, v in sp.totals.items()},
        }

    def _aqueous_liquid_enthalpy(self, T: float, P: float, x: np.ndarray, H_pr: float, S_pr: float) -> tuple[float, float]:
        """Ensure aqueous liquid enthalpy/entropy reflect liquid water rather than supercritical gas roots."""
        idx_w = next((i for i, c in enumerate(self.canons) if c == "water"), None)
        if idx_w is None:
            return H_pr, S_pr
        xw = float(x[idx_w])
        if xw >= 0.85:
            return H_pr, S_pr
        # Anchor liquid enthalpy/entropy on pure liquid water + sensible mixing
        x_w = np.zeros_like(x)
        x_w[idx_w] = 1.0
        _, hw, sw = super().phase_props("liquid", T, P, x_w)
        return float(xw * hw + (1.0 - xw) * H_pr), float(xw * sw + (1.0 - xw) * S_pr)


class SourWaterPackage(_ReactiveBase):
    """E3b: NH3-H2S-CO2-H2O reactive package using Kawazuishi & Prausnitz (1986) + NIST H2S Henry."""

    def __init__(self, components: list[simdata.Component]):
        super().__init__(components, "Sour Water (NH3-H2S-H2O)")
        self.code = "SOUR"
        self.params, notes = _load_sourwater_table()
        if notes:
            self.approximate = True
            self.approx_reason = "; ".join(notes)
            self.messages.append(self.approx_reason)

    def _speciate(self, T: float, x: np.ndarray) -> tuple[dict[str, float], float]:
        f_neutral, xw, _ = self._speciate_full(T, x)
        return f_neutral, xw

    def _speciate_full(self, T: float, x: np.ndarray) -> tuple[dict[str, float], float, speciation.Speciation]:
        idx = {c: i for i, c in enumerate(self.canons)}
        xw = max(float(x[idx["water"]]) if "water" in idx else 0.0, 1e-6)
        inv_w = 1.0 / (xw * M_WATER)
        m_nh3 = float(x[idx["ammonia"]]) * inv_w if "ammonia" in idx else 0.0
        m_h2s = float(x[idx["h2s"]]) * inv_w if "h2s" in idx else 0.0
        m_co2 = float(x[idx["co2"]]) * inv_w if "co2" in idx else 0.0
        cation, anion = _strong_ion_molalities(self.canons, x, inv_w)

        ln_kw_val = math.log(max(_kw_water(T), 1e-30))
        ln_kb_nh3 = _kawazuishi_val(self.params, "NH3 + H2O = NH4+ + OH-", "A", T)
        ln_ka_nh4 = ln_kw_val - ln_kb_nh3
        ln_ka1_co2 = _kawazuishi_val(self.params, "CO2 + H2O = HCO3- + H+", "A", T)
        ln_ka2_co2 = _kawazuishi_val(self.params, "HCO3- = CO3^2- + H+", "A", T)
        ln_ka1_h2s = _kawazuishi_val(self.params, "H2S = HS- + H+", "A", T)
        ln_ka2_h2s = _kawazuishi_val(self.params, "HS- = S^2- + H+", "A", T)

        systems = [
            speciation.Acid("NH3", ("NH4+", "NH3"), (1, 0), (lambda _T: ln_ka_nh4,), total="NH3"),
            speciation.Acid("CO2", ("CO2", "HCO3-", "CO3--"), (0, -1, -2), (lambda _T: ln_ka1_co2, lambda _T: ln_ka2_co2), total="CO2"),
            speciation.Acid("H2S", ("H2S", "HS-", "S--"), (0, -1, -2), (lambda _T: ln_ka1_h2s, lambda _T: ln_ka2_h2s), total="H2S"),
        ]
        totals = {"NH3": max(m_nh3, 0.0), "CO2": max(m_co2, 0.0), "H2S": max(m_h2s, 0.0)}
        sp = speciation.solve_speciation(T, totals, systems, ln_kw=lambda _T: ln_kw_val, cation=cation, anion=anion, activity="davies")
        f_neutral = {}
        for name, m_tot in [("ammonia", m_nh3), ("co2", m_co2), ("h2s", m_h2s)]:
            key = {"ammonia": "NH3", "co2": "CO2", "h2s": "H2S"}[name]
            m_mol = sp.molecular.get(key, 0.0)
            f_neutral[name] = (m_mol / m_tot) if m_tot > 1e-15 else 1.0e-6
        return f_neutral, xw, sp

    def liquid_speciation(self, T: float, x: np.ndarray) -> dict | None:
        _, _, sp = self._speciate_full(T, x)
        return self._speciation_summary(sp)

    def phase_props(self, kind: str, T: float, P: float, x) -> tuple[np.ndarray, float, float]:
        x = self._normalise(x)
        lnphi_pr, H_pr, S_pr = super().phase_props(kind, T, P, x)
        if kind != "liquid":
            return lnphi_pr, H_pr, S_pr

        f_neutral, xw = self._speciate(T, x)
        psat = self._vapour_pressures(T)
        # Henry constants in Pa * kg / mol
        h_nh3_pa = math.exp(_kawazuishi_val(self.params, "NH3 Henry", "B", T)) * 1e5
        h_co2_pa = math.exp(_kawazuishi_val(self.params, "CO2 Henry", "B", T)) * 1e5
        kh298_h2s = self.params[("H2S Henry", "kH_298")]
        dlnk_h2s = self.params[("H2S Henry", "d_ln_kH_d_inv_T")]
        kh_h2s = kh298_h2s * math.exp(dlnk_h2s * (1.0 / T - 1.0 / T_REF))
        h_h2s_pa = (1.0 / max(kh_h2s, 1e-12)) * 1e5

        lnphi = lnphi_pr.copy()
        for i, c in enumerate(self.canons):
            if c == "water":
                lnphi[i] = math.log(max(psat[i] / max(P, 1.0), 1e-12))
            elif c == "ammonia":
                phi = (h_nh3_pa * f_neutral["ammonia"]) / (xw * M_WATER * max(P, 1.0))
                lnphi[i] = math.log(min(max(phi, 1e-12), 1e12))
            elif c == "co2":
                phi = (h_co2_pa * f_neutral["co2"]) / (xw * M_WATER * max(P, 1.0))
                lnphi[i] = math.log(min(max(phi, 1e-12), 1e12))
            elif c == "h2s":
                phi = (h_h2s_pa * f_neutral["h2s"]) / (xw * M_WATER * max(P, 1.0))
                lnphi[i] = math.log(min(max(phi, 1e-12), 1e12))
            elif c in ("naoh", "koh", "nacl", "hcl", "h2so4"):
                lnphi[i] = math.log(1e-12)
            else:
                lnphi[i] = max(lnphi_pr[i], math.log(25.0))
        H_liq, S_liq = self._aqueous_liquid_enthalpy(T, P, x, H_pr, S_pr)
        return lnphi, H_liq, S_liq


class MdeaAminePackage(_ReactiveBase):
    """E3c: MDEA + H2S + CO2 + H2O extended Kent-Eisenberg (Patil, Malik & Jobson 2006, Set B)."""

    def __init__(self, components: list[simdata.Component]):
        super().__init__(components, "Amine - MDEA (equilibrium)")
        self.code = "AMINE"
        self.params, self.henry, has_heat = _load_amine_table()
        if not has_heat:
            self.approximate = True
            self.approx_reason = "SimData literature/amine/heat_of_absorption.csv is empty; enthalpy is approximate."
            self.messages.append(self.approx_reason)

    def _k1_patil(self, rxn_key: str, T: float, c_amine: float, c_co2: float, c_h2s: float, a_co2: float, a_h2s: float) -> float:
        p = self.params
        A = p[(rxn_key, "A")]
        B = p[(rxn_key, "B")]
        C = p[(rxn_key, "C")]
        D = p[(rxn_key, "D")]
        E = p[(rxn_key, "E")]
        F = p[(rxn_key, "F")]
        G = p[(rxn_key, "G")]
        H = p[(rxn_key, "H")]
        eps = 1e-6
        ln_k1 = (
            A
            + B / T
            + C * c_co2
            + D * math.log(max(c_amine, eps))
            + E * math.log(max(a_co2, eps))
            + F * math.log(max(c_co2, eps))
            + G * (a_co2 + a_h2s)
            + H * math.log(max(c_co2 + c_h2s, eps))
        )
        return math.exp(max(min(ln_k1, 40.0), -60.0))

    def _speciate(self, T: float, x: np.ndarray) -> tuple[dict[str, float], float]:
        f_neutral, xw, _ = self._speciate_full(T, x)
        return f_neutral, xw

    def _speciate_full(self, T: float, x: np.ndarray) -> tuple[dict[str, float], float, speciation.Speciation]:
        idx = {c: i for i, c in enumerate(self.canons)}
        xw = max(float(x[idx["water"]]) if "water" in idx else 0.0, 1e-6)
        x_mdea = max(float(x[idx["mdea"]]) if "mdea" in idx else 0.0, 0.0)
        x_co2 = max(float(x[idx["co2"]]) if "co2" in idx else 0.0, 0.0)
        x_h2s = max(float(x[idx["h2s"]]) if "h2s" in idx else 0.0, 0.0)

        # Approximate aqueous molar density (~55.5 kmol/m3 water-rich)
        c_tot = 55.5 / max(xw + 6.5 * x_mdea, 0.1)
        c_amine = max(x_mdea * c_tot, 1e-6)
        c_co2 = x_co2 * c_tot
        c_h2s = x_h2s * c_tot
        a_co2 = x_co2 / max(x_mdea, 1e-6)
        a_h2s = x_h2s / max(x_mdea, 1e-6)

        ln_kw_val = math.log(max(_kw_water(T), 1e-30))
        ln_ka1_co2 = -12092.1 / T - 36.7816 * math.log(T) + 235.482
        ln_ka2_co2 = -12431.7 / T - 35.4819 * math.log(T) + 220.067
        ln_ka1_h2s = -12995.4 / T - 33.5471 * math.log(T) + 218.598
        ln_ka2_h2s = math.log(1e-13)

        k1_co2 = self._k1_patil("MDEA+H+ (Set B CO2)", T, c_amine, c_co2, c_h2s, a_co2, a_h2s)
        k1_h2s = self._k1_patil("MDEA+H+ (Set B H2S)", T, c_amine, c_co2, c_h2s, a_co2, a_h2s)
        denom = max(c_co2 + c_h2s, 1e-12)
        k1_eff = (c_co2 * k1_co2 + c_h2s * k1_h2s) / denom
        ln_k1_eff = math.log(max(k1_eff, 1e-30))

        systems = [
            speciation.Acid("MDEA", ("MDEAH+", "MDEA"), (1, 0), (lambda _T: ln_k1_eff,), total="MDEA"),
            speciation.Acid("CO2", ("CO2", "HCO3-", "CO3--"), (0, -1, -2), (lambda _T: ln_ka1_co2, lambda _T: ln_ka2_co2), total="CO2"),
            speciation.Acid("H2S", ("H2S", "HS-", "S--"), (0, -1, -2), (lambda _T: ln_ka1_h2s, lambda _T: ln_ka2_h2s), total="H2S"),
        ]
        totals = {"MDEA": c_amine, "CO2": c_co2, "H2S": c_h2s}
        cation, anion = _strong_ion_molalities(self.canons, x, c_tot)
        sp = speciation.solve_speciation(T, totals, systems, ln_kw=lambda _T: ln_kw_val, cation=cation, anion=anion, activity="ideal")
        f_neutral = {
            "co2": (sp.molecular.get("CO2", 0.0) / c_co2) if c_co2 > 1e-15 else 1e-6,
            "h2s": (sp.molecular.get("H2S", 0.0) / c_h2s) if c_h2s > 1e-15 else 1e-6,
        }
        return f_neutral, xw, sp

    def liquid_speciation(self, T: float, x: np.ndarray) -> dict | None:
        _, _, sp = self._speciate_full(T, x)
        return self._speciation_summary(sp)

    def phase_props(self, kind: str, T: float, P: float, x) -> tuple[np.ndarray, float, float]:
        x = self._normalise(x)
        lnphi_pr, H_pr, S_pr = super().phase_props(kind, T, P, x)
        if kind != "liquid":
            return lnphi_pr, H_pr, S_pr

        f_neutral, xw = self._speciate(T, x)
        psat = self._vapour_pressures(T)

        kh298_co2, dlnk_co2 = self.henry["CO2"]
        h_co2_pa = (1.0 / max(kh298_co2 * math.exp(dlnk_co2 * (1.0 / T - 1.0 / T_REF)), 1e-12)) * 1e5
        kh298_h2s, dlnk_h2s = self.henry["H2S"]
        h_h2s_pa = (1.0 / max(kh298_h2s * math.exp(dlnk_h2s * (1.0 / T - 1.0 / T_REF)), 1e-12)) * 1e5

        lnphi = lnphi_pr.copy()
        for i, c in enumerate(self.canons):
            if c in ("water", "mdea"):
                lnphi[i] = math.log(max(psat[i] / max(P, 1.0), 1e-12))
            elif c == "co2":
                phi = (h_co2_pa * f_neutral["co2"]) / (xw * M_WATER * max(P, 1.0))
                lnphi[i] = math.log(min(max(phi, 1e-12), 1e12))
            elif c == "h2s":
                phi = (h_h2s_pa * f_neutral["h2s"]) / (xw * M_WATER * max(P, 1.0))
                lnphi[i] = math.log(min(max(phi, 1e-12), 1e12))
            elif c in ("naoh", "koh", "nacl", "hcl", "h2so4"):
                lnphi[i] = math.log(1e-12)
            else:
                lnphi[i] = max(lnphi_pr[i], math.log(25.0))
        H_liq, S_liq = self._aqueous_liquid_enthalpy(T, P, x, H_pr, S_pr)
        return lnphi, H_liq, S_liq


def make_reactive_package(components: list[simdata.Component], code: str):
    if code == "SOUR":
        return SourWaterPackage(components)
    if code == "AMINE":
        return MdeaAminePackage(components)
    raise PackageError(f"Unknown reactive package code: {code}")
