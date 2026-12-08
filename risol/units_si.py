"""Units from SimData SD-1 (``units/units.csv``, ``units/unit_sets.yaml``): ``si = value * factor + offset``.

The engine computes in SI only. This module converts a value that arrives with a unit (``to_si``) and builds the
value shown in a result for a unit set (``UnitSet.show``): SI, Metric, US, Field (the SimData sets) or Custom
(SI with per-quantity overrides given in the model).

Calorie. SimData stores the thermochemical calorie (1 cal = 4.184 J). Plant balances and PFD duties are usually in
the International Table calorie (1 cal = 4.1868 J, the one inside the Btu). Which one a ``cal`` / ``kcal`` /
``Gcal`` unit means is an explicit option, ``environment.options.calorie`` in the model (``"IT"`` default, or
``"thermochemical"``). It changes only the factor of calorie-based units; SI numbers inside the engine do not move.
Btu units are IT in SimData already (1 Btu = 1055.056 J) and are not touched.
Sources: BIPM SI Brochure (9th ed., 2019) on the calorie; ISO 80000-5 (thermochemical calorie 4.184 J, IT calorie 4.1868 J).
"""
from __future__ import annotations

import csv
import functools
import re

import yaml

from . import simdata

CALORIE_FACTORS = {"thermochemical": 4.184, "IT": 4.1868}
_CAL = re.compile(r"(?<![A-Za-z])[kMG]?cal(?![a-z])")
_calorie = "IT"


def set_calorie(name: str | None) -> str:
    """Select the calorie used by every calorie-based unit from now on (default ``IT``). Returns the name in force."""
    global _calorie
    name = name or "IT"
    key = {"it": "IT", "international": "IT", "thermochemical": "thermochemical", "thermo": "thermochemical"}.get(name.strip().lower())
    if key is None:
        raise KeyError(f'Unknown calorie convention "{name}" (use "IT" or "thermochemical")')
    _calorie = key
    return key


def calorie() -> str:
    return _calorie


@functools.lru_cache(maxsize=1)
def _table() -> dict[tuple[str, str], tuple[float, float, str, str]]:
    rows = csv.DictReader(open(simdata.root() / "units" / "units.csv", encoding="utf-8"))
    out: dict[tuple[str, str], tuple[float, float, str, str]] = {}
    for r in rows:
        entry = (float(r["factor_to_si"]), float(r["offset_to_si"]), r["quantity"], r["unit"])
        keys = [r["unit"]] + [a for a in (r["aliases"] or "").split(";") if a]
        for k in keys:
            out.setdefault((r["quantity"], k.strip().lower()), entry)
            out.setdefault(("*", k.strip().lower()), entry)
    return out


def _lookup(unit: str, quantity: str | None) -> tuple[float, float, str]:
    t = _table()
    key = (quantity or "*", unit.strip().lower())
    if key not in t:
        raise KeyError(f"Unknown unit \"{unit}\"" + (f" for {quantity}" if quantity else ""))
    f, o, q, symbol = t[key]
    if _calorie == "IT" and _CAL.search(symbol):
        f *= CALORIE_FACTORS["IT"] / CALORIE_FACTORS["thermochemical"]
    return f, o, q


def to_si(value: float, unit: str, quantity: str | None = None) -> float:
    """Value in ``unit`` as SI. ``quantity`` (a SimData quantity id) resolves symbols used by several quantities."""
    f, o, _ = _lookup(unit, quantity)
    return value * f + o


def from_si(value: float, unit: str, quantity: str) -> float:
    """SI value expressed in ``unit``."""
    f, o, _ = _lookup(unit, quantity)
    return (value - o) / f


# The SI symbol per quantity, for result files (SimData quantities.csv, ``si_unit`` column).
@functools.lru_cache(maxsize=1)
def si_symbols() -> dict[str, str]:
    rows = csv.DictReader(open(simdata.root() / "units" / "quantities.csv", encoding="utf-8"))
    return {r["quantity"]: r.get("si_symbol") or r.get("si_unit") or "" for r in rows}


# ---------------------------------------------------------------------------
# Unit sets
# ---------------------------------------------------------------------------

#: the contract's names (risol-model v2 ``unitSet``) -> SimData set ids; "Field" is an extra the library has
SET_IDS = {"SI": "si", "Metric": "metric_engineering", "US": "us_english", "Field": "field_refinery", "Custom": "si"}


@functools.lru_cache(maxsize=1)
def _sets() -> dict:
    return yaml.safe_load(open(simdata.root() / "units" / "unit_sets.yaml", encoding="utf-8"))["sets"]


#: SI-based quantities of the result fields (engine key -> SimData quantity)
RESULT_QUANTITY = {
    "temperature": "temperature", "outlet_temperature": "temperature",
    "pressure": "pressure",
    "molar_flow": "molar_flow", "molar_flow_in": "molar_flow",
    "mass_flow": "mass_flow",
    "vapour_fraction": "fraction", "efficiency": "fraction", "fraction": "fraction",
    "duty": "energy_rate", "enthalpy_flow": "energy_rate", "energy_rate": "energy_rate",
    "power": "power", "hydraulic_power": "power", "isentropic_power": "power",
    "pressure_ratio": "dimensionless", "isentropic_efficiency": "fraction", "polytropic_efficiency": "fraction", "isentropic_head": "specific_energy", "polytropic_head": "specific_energy",
    "enthalpy_molar": "molar_enthalpy", "enthalpy": "molar_enthalpy",
    "entropy_molar": "molar_entropy",
    "molecular_weight": "molecular_weight",
    "density_liquid": "density", "density_vapour": "density", "mass_density": "density",
    "std_vapour_vol_flow": "std_vapour_volume_flow", "std_liquid_vol_flow": "std_liquid_volume_flow",
    "actual_volume_flow": "actual_volume_flow", "vapour_actual_vol_flow": "actual_volume_flow", "liquid_actual_vol_flow": "actual_volume_flow",
    "mass_enthalpy": "mass_enthalpy", "mass_enthalpy_liquid": "mass_enthalpy", "mass_enthalpy_vapour": "mass_enthalpy",
    "enthalpy_molar_liquid": "molar_enthalpy", "enthalpy_molar_vapour": "molar_enthalpy",
    "mass_entropy": "mass_entropy", "entropy_molar_liquid": "molar_entropy", "entropy_molar_vapour": "molar_entropy",
    "cp_molar": "molar_heat_capacity", "cp_molar_liquid": "molar_heat_capacity", "cp_molar_vapour": "molar_heat_capacity",
    "mass_cp": "mass_heat_capacity", "mass_cp_liquid": "mass_heat_capacity", "mass_cp_vapour": "mass_heat_capacity",
    "dynamic_viscosity_liquid": "dynamic_viscosity", "dynamic_viscosity_vapour": "dynamic_viscosity",
    "kinematic_viscosity_liquid": "kinematic_viscosity", "kinematic_viscosity_vapour": "kinematic_viscosity",
    "thermal_conductivity_liquid": "thermal_conductivity", "thermal_conductivity_vapour": "thermal_conductivity",
    "surface_tension": "surface_tension",
    "vapour_molar_flow": "molar_flow", "liquid_molar_flow": "molar_flow",
    "vapour_mass_flow": "mass_flow", "liquid_mass_flow": "mass_flow",
    "net_ideal_gas_heating_value_molar": "molar_enthalpy", "net_ideal_gas_heating_value_mass": "mass_enthalpy",
    "gross_ideal_gas_heating_value_molar": "molar_enthalpy",
    "compressibility": "dimensionless", "compressibility_liquid": "dimensionless", "compressibility_vapour": "dimensionless",
    "specific_gravity": "dimensionless", "api_gravity": "dimensionless", "ideal_gas_cp_cv_ratio": "dimensionless",
    "molar_fraction_vapour": "fraction", "molar_fraction_liquid": "fraction",
    "reflux_ratio": "dimensionless", "boilup_ratio": "dimensionless", "stages": "dimensionless",
    "T": "temperature", "P": "pressure", "L": "molar_flow", "V": "molar_flow",
    "h_liquid": "molar_enthalpy", "H_vapour": "molar_enthalpy",
    "vapour_volume_flow": "actual_volume_flow", "liquid_volume_flow": "actual_volume_flow",
    "rho_liquid": "density", "rho_vapour": "density", "mw_liquid": "molecular_weight", "mw_vapour": "molecular_weight",
    "condenser_duty": "energy_rate", "reboiler_duty": "energy_rate", "pumparound_duty_1": "energy_rate", "pumparound_duty_2": "energy_rate", "pumparound_duty_3": "energy_rate",
    "hot_outlet_temperature": "temperature", "cold_outlet_temperature": "temperature", "hot_duty": "energy_rate", "cold_duty": "energy_rate",
    "ua": "ua", "lmtd": "temperature_difference", "min_approach": "temperature_difference", "approach": "temperature_difference",
    "material_error": "fraction", "energy_error": "fraction", "liquid_flow": "molar_flow", "vapour_flow": "molar_flow",
    "heat_of_reaction": "energy_rate", "residence_time": "time", "extent": "molar_flow",
    "conversion": "fraction", "lhsv": "frequency", "whsv": "frequency", "catalyst_mass": "dimensionless",
    "coke_yield": "fraction", "drum_outage": "length", "ron": "dimensionless", "octane_target": "dimensionless",
    "h2_consumption": "dimensionless", "jacket_duty": "energy_rate",
}


#: a number followed by an SI-ish unit in a solver message (not W/K, J/kg, ...: the unit must end the token)
_MSG_NUMBER = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?) ?(K|Pa|kPa|bar|W|kW|MW|kg/s|mol/s)(?![\w/²³(])")


class UnitSet:
    """Display units for results. ``name`` is one of ``SI``, ``Metric``, ``US``, ``Field``, ``Custom``;
    ``overrides`` maps a SimData quantity to a unit symbol and is applied on top (it is what makes a set ``Custom``)."""

    def __init__(self, name: str = "SI", overrides: dict[str, str] | None = None):
        key = name if name in SET_IDS else {v: k for k, v in SET_IDS.items()}.get(name) or {"si": "SI", "metric": "Metric", "us": "US"}.get(str(name).lower())
        if key is None:
            raise KeyError(f'Unknown unit set "{name}" (use SI, Metric, US, Field or Custom)')
        self.name = key
        self.units: dict[str, str] = dict(_sets()[SET_IDS[key]]["units"])
        for q, u in (overrides or {}).items():
            self.units[q] = u
        self.overrides = dict(overrides or {})
        for q, u in self.units.items():  # fail early on a unit the library does not know
            if q in ("fraction", "dimensionless"):
                continue
            _lookup(u, q)

    def unit(self, quantity: str) -> str:
        """The unit symbol shown for a SimData quantity (``-`` for dimensionless ones unless overridden)."""
        if quantity in ("fraction", "dimensionless") and quantity not in self.overrides:
            return "-"
        return self.units.get(quantity) or si_symbols().get(quantity, "-")

    def show(self, si_value: float, quantity: str) -> tuple[float, str]:
        """``(value in the shown unit, unit symbol)`` for an SI value."""
        unit = self.unit(quantity)
        if unit == "-":
            return float(si_value), "-"
        return float(from_si(si_value, unit, quantity)), unit

    def quantity_of(self, key: str) -> str:
        return RESULT_QUANTITY.get(key, "dimensionless")

    def localise(self, text: str) -> str:
        """A message with its SI numbers shown in this set (R24-A: the Message Log follows the unit set). Solvers write
        ``298.15 K``, ``25 bar``, ``10005 W``, ``1.2 kg/s``; each is rewritten in the set's unit. A pressure next to
        "drop", "rise" or "ΔP" is a difference (no gauge offset); a value in K below 150 is a temperature difference and is
        left as it is. SI keeps the text unchanged."""
        if self.name == "SI" and not self.overrides:
            return text
        return _MSG_NUMBER.sub(lambda m: self._localise_match(m, text), text)

    def _localise_match(self, m: "re.Match[str]", text: str) -> str:
        raw, unit = m.group(1), m.group(2)
        try:
            v = float(raw)
        except ValueError:
            return m.group(0)
        before = text[max(0, m.start() - 30):m.start()].lower()
        try:
            if unit == "K":
                if abs(v) < 150.0:
                    return m.group(0)
                x, u = self.show(v, "temperature")
            elif unit in ("Pa", "kPa", "bar"):
                si = v * {"Pa": 1.0, "kPa": 1e3, "bar": 1e5}[unit]
                u = self.unit("pressure")
                if any(w in before for w in ("drop", "rise", "Δp", "dp ")):
                    # a difference: the unit's factor without its gauge offset, shown without (a)/(g)
                    factor = to_si(1.0, u, "pressure") - to_si(0.0, u, "pressure")
                    x, u = si / factor, re.sub(r"\((a|g)\)$", "", u)
                else:
                    x = from_si(si, u, "pressure")
            elif unit in ("W", "kW", "MW"):
                si = v * {"W": 1.0, "kW": 1e3, "MW": 1e6}[unit]
                x, u = self.show(si, "energy_rate")
            elif unit == "kg/s":
                x, u = self.show(v, "mass_flow")
            elif unit == "mol/s":
                x, u = self.show(v, "molar_flow")
            else:
                return m.group(0)
        except (KeyError, ValueError, ZeroDivisionError):
            return m.group(0)
        if u == unit:
            return m.group(0)
        return f"{x:.4g} {u}"
