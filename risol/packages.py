"""The property packages the engine knows, in one table (spec §10.6, public methods).

Each package has a *status* that stays honest (the same words as SimData ``catalog/correlations.yaml``):

* ``implemented``: the engine performs it and a test or validation row checks it;
* ``declared``: the formula or method is known but parameters or data are missing; the engine does not run it and says why.

``data`` says how far the parameters can be trusted (``sourced``: every number is read from a source named in SimData;
``partly unverified``: some numbers are recalled textbook values flagged ``verified = no`` in SimData; ``fitted``: fitted to
open data in this repository). Any package with unverified parameters makes every result ``approximate``.

``resolve(name)`` takes the name from the model's ``environment.propertyPackage`` (case and spacing free) and returns the entry,
or ``None`` for a name the table does not know (the engine then uses Peng-Robinson and says so).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Package:
    id: str
    family: str  # "eos" | "nrtl" | "amine" | "sour" | "declared"
    code: str  # internal code used by the engine ("PR", "SRK", "NRTL", "AMINE", "SOUR") or "" when declared
    status: str  # implemented | declared
    data: str  # sourced | partly unverified | fitted | missing
    aliases: tuple[str, ...] = ()
    summary: str = ""
    limits: str = ""
    fallback: str = ""  # for a declared package: what the engine runs instead (empty = refuse)


PACKAGES: tuple[Package, ...] = (
    Package(
        "Peng-Robinson", "eos", "PR", "implemented", "sourced",
        aliases=("pr", "peng robinson", "peng-robinson (peneloux)"),
        summary="Peng-Robinson (1976/78) cubic EOS with Peneloux volume translation; SimData Tc, Pc, omega; ChemSep kij.",
        limits="Vapour-liquid only; hydrocarbons and light gases. Polar mixtures (water with organics) are screening results.",
    ),
    Package(
        "SRK", "eos", "SRK", "implemented", "sourced",
        aliases=("soave-redlich-kwong", "soave redlich kwong"),
        summary="Soave-Redlich-Kwong cubic EOS with Peneloux volume translation; kij = 0 (no open table yet).",
        limits="As Peng-Robinson.",
    ),
    Package(
        "NRTL", "nrtl", "NRTL", "implemented", "sourced",
        aliases=("nrtl (chemsep)", "activity nrtl"),
        summary="NRTL activity coefficients (ChemSep binary parameters via thermo) in the liquid, ideal gas, pure-component vapour pressures from thermo/chemicals.",
        limits="Vapour-liquid only. Every pair of components needs ChemSep parameters (water + ethanol, water + phenol and many organic pairs have them; "
               "water + NH3, H2S, CO2 or amines do not and are refused). Not for supercritical gases or electrolytes.",
    ),
    Package(
        "Amine - MDEA (equilibrium)", "amine", "AMINE", "implemented", "partly unverified",
        aliases=("amine", "mdea", "acid gas - chemical solvents", "acid gas chemical solvents", "kent-eisenberg", "amine sweetening - pr"),
        summary="Weak-electrolyte equilibrium (Patil, Malik & Jobson 2006 extended Kent-Eisenberg Set B) for MDEA + H2S + CO2 + H2O with dissolved light gases: "
                "true-species speciation in the liquid, Henry constants (Sander) for the gases, Raoult for water and MDEA, PR vapour.",
        limits="Stage 1 equilibrium. Heat of absorption is not yet sourced in SimData (literature/amine/heat_of_absorption.csv is empty), so enthalpy results are marked approximate.",
    ),
    Package(
        "Sour Water (NH3-H2S-H2O)", "sour", "SOUR", "implemented", "sourced",
        aliases=("sour pr", "sour water", "sour peng-robinson", "sour"),
        summary="Weak-electrolyte equilibrium for NH3 + H2S + CO2 + H2O (Kawazuishi & Prausnitz 1986 Tables 1-3 + NIST/Sander H2S Henry), "
                "true species in the liquid, apparent components outside; PR vapour.",
        limits="Validated for NH3-H2S-CO2-H2O up to 200 C; HCN/SO2/NaOH caustic chemistry not included.",
    ),
    Package(
        "Electrolyte NRTL", "declared", "", "declared", "missing",
        aliases=("elecnrtl", "electrolyte nrtl (chen-evans)", "enrtl"),
        summary="Chen-Evans electrolyte NRTL. Needs binary and ion-pair parameters that no open source in SimData provides.",
        limits="Not available. Use 'Amine - MDEA (equilibrium)' or 'Sour Water (NH3-H2S-H2O)'.",
    ),
    Package(
        "Peng-Robinson Polar", "declared", "", "declared", "missing", aliases=("pr polar",),
        summary="PR with a polar alpha function and Wong-Sandler mixing.", limits="Not implemented.", fallback="Peng-Robinson",
    ),
    Package(
        "GERG-2008", "declared", "", "declared", "missing", aliases=("gerg",),
        summary="Reference natural-gas EOS.", limits="Not implemented.", fallback="Peng-Robinson",
    ),
)


def _norm(name: str) -> str:
    return " ".join(str(name).strip().lower().replace("_", " ").split())


def resolve(name: str | None) -> Package | None:
    """The table entry for a package name, or None when the name is not in the table."""
    if not name:
        return PACKAGES[0]
    key = _norm(name)
    for p in PACKAGES:
        if key == _norm(p.id) or key in (_norm(a) for a in p.aliases):
            return p
    return None


def ids() -> list[str]:
    return [p.id for p in PACKAGES]


def implemented() -> list[Package]:
    return [p for p in PACKAGES if p.status == "implemented"]
