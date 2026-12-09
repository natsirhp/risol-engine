"""Reads the SimData library: components, unit-operation catalogue, warning codes, known issues.

SimData lives outside this program (``C:\\Claude\\05_Code\\SimData`` by default; set ``RISOL_SIMDATA`` to
use another copy). The engine never hard-codes a component constant or a rule that SimData supplies.
"""
from __future__ import annotations

import csv
import functools
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_ROOT = Path(r"C:\Claude\05_Code\SimData")


def root() -> Path:
    p = Path(os.environ.get("RISOL_SIMDATA", DEFAULT_ROOT))
    if not (p / "catalog" / "unitops.yaml").is_file():
        raise FileNotFoundError(f"SimData not found at {p}. Set RISOL_SIMDATA to its folder.")
    return p


@dataclass(frozen=True)
class Component:
    """One component row of ``components/components.csv`` (SI units)."""

    id: str
    name: str
    cas: str
    mw: float  # g/mol
    tc: float  # K
    pc: float  # Pa
    omega: float
    vc: float | None  # m3/mol
    zc: float | None
    tb: float | None
    zra: float | None  # Rackett Z_RA, for the Peneloux shift
    dipole: float  # debye; 0.0 when SimData has no value (see dipole_known)
    family: str
    methods: str
    hf_ig: float | None = None  # J/mol, ideal gas enthalpy of formation at 298.15 K
    s_ig: float | None = None   # J/(mol*K), ideal gas entropy at 298.15 K
    # R26: a pseudo-component's ideal-gas Cp = A + B*T + C*T^2 [J/(mol K)] (Kesler-Lee, SimData pseudo_cp_ig); None = from CAS
    cp_ig_abc: tuple[float, float, float] | None = None
    # R29: False when neither components.csv nor supplement.csv has a dipole moment for this component
    dipole_known: bool = True
    # R29: the common name an engineer knows the component by (components/common_names.csv), else the SimData name
    display_name: str = ""


def _f(v: str) -> float | None:
    v = (v or "").strip()
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        return None


@functools.lru_cache(maxsize=1)
def _component_tables():
    base = root() / "components"
    rows = list(csv.DictReader(open(base / "components.csv", encoding="utf-8")))
    # R29: values for cells components.csv leaves blank (NIST, or Joback proven on relatives), one row per value
    sup_path = base / "supplement.csv"
    if sup_path.exists():
        sup = {(s["id"], s["property"]): s["value"] for s in csv.DictReader(open(sup_path, encoding="utf-8"))}
        for r in rows:
            for prop in ("dipole_debye", "hf_ig_j_per_mol", "s_ig_j_per_mol_k"):
                if not (r.get(prop) or "").strip() and (r["id"], prop) in sup:
                    r[prop] = sup[(r["id"], prop)]
    display: dict[str, str] = {}
    extra_alias: list[tuple[str, str]] = []
    cn_path = base / "common_names.csv"
    if cn_path.exists():
        for n in csv.DictReader(open(cn_path, encoding="utf-8")):
            if n["kind"] == "display":
                display[n["id"]] = n["name"]
            extra_alias.append((n["name"].strip().lower(), n["id"]))
    comps: dict[str, Component] = {}
    for r in rows:
        comps[r["id"]] = Component(
            id=r["id"],
            name=r["name"],
            cas=r["cas"],
            mw=float(r["mw_g_per_mol"]),
            tc=float(r["tc_k"]),
            pc=float(r["pc_pa"]),
            omega=float(r["omega"]),
            vc=_f(r["vc_m3_per_mol"]),
            zc=_f(r["zc"]),
            tb=_f(r["tb_k"]),
            zra=_f(r["rackett_zra"]),
            dipole=_f(r["dipole_debye"]) or 0.0,
            dipole_known=_f(r["dipole_debye"]) is not None,
            display_name=display.get(r["id"], r["name"]),
            family=r["family"],
            methods=r["methods"],
            hf_ig=_f(r.get("hf_ig_j_per_mol", "")),
            s_ig=_f(r.get("s_ig_j_per_mol_k", "")),
        )
    alias: dict[str, str] = {}
    for r in csv.DictReader(open(base / "aliases.csv", encoding="utf-8")):
        alias.setdefault(r["alias"].strip().lower(), r["id"])
    for a, cid in extra_alias:
        alias.setdefault(a, cid)
    for c in comps.values():
        alias.setdefault(c.id.lower(), c.id)
        alias.setdefault(c.cas, c.id)
        alias.setdefault(c.name.lower(), c.id)
    return comps, alias


# R26: pseudo-components of the model being solved (id -> Component), registered by the flowsheet.
_PSEUDO: dict[str, Component] = {}


def pseudo_component(c: dict) -> Component:
    """A pseudo-component from a model entry ``{"id", "name", "pseudo": {...}}``.

    SimData method ``pseudo_proxy`` (catalog/correlations.yaml): the cut carries the Tc, Pc, omega and MW of its
    proxy hydrocarbon from components.csv (sent by the app), and the proxy's identity (CAS) supplies the
    ideal-gas and other temperature-dependent data. Nothing is estimated here."""
    p = c.get("pseudo") or {}
    proxy_id = str(p.get("proxy") or "")
    base = find_component(proxy_id)
    from dataclasses import replace

    def num(key: str, default: float | None) -> float | None:
        v = p.get(key)
        try:
            return float(v) if v is not None else default
        except (TypeError, ValueError):
            return default

    comp = replace(
        base,
        id=str(c.get("id") or ""),
        name=str(c.get("name") or c.get("id") or ""),
        mw=num("mw", base.mw),
        tc=num("tc_k", base.tc),
        pc=num("pc_pa", base.pc),
        omega=num("omega", base.omega),
        tb=num("tb_k", base.tb),
        zra=num("zra", base.zra),
        cp_ig_abc=(float(p["cp_a"]), float(p["cp_b"]), float(p["cp_c"])) if all(p.get(k) is not None for k in ("cp_a", "cp_b", "cp_c")) else None,
        family="pseudo",
        methods=f"pseudo_proxy:{base.id}",
    )
    return comp


def register_pseudo(comps: list[Component]) -> None:
    _PSEUDO.clear()
    for c in comps:
        _PSEUDO[c.id.lower()] = c


def find_component(ident: str) -> Component:
    """A component by SimData id, name, alias or CAS number (or a registered pseudo-component id)."""
    key0 = (ident or "").strip().lower()
    if key0 in _PSEUDO:
        return _PSEUDO[key0]
    comps, alias = _component_tables()
    key = (ident or "").strip().lower()
    variants = [key, key.replace(" ", "_"), key.replace("_", " "), key.replace("-", "")]
    if key.startswith(("n-", "n_", "n ")):  # normal alkanes: "n-butane" is SimData "butane"
        variants.append(key[2:])
    for k in variants:
        if k in alias:
            return comps[alias[k]]
    import difflib  # R29: suggest the nearest SimData names
    near = difflib.get_close_matches(key, list(alias), n=3, cutoff=0.75)
    hint = (" Did you mean " + ", ".join(sorted({comps[alias[n]].display_name or comps[alias[n]].name for n in near})) + "?") if near else ""
    raise KeyError(f"Component \"{ident}\" is not in the SimData component library (components/components.csv).{hint}")


@functools.lru_cache(maxsize=1)
def unitops() -> dict:
    return yaml.safe_load(open(root() / "catalog" / "unitops.yaml", encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def warnings_table() -> dict[str, dict]:
    rows = csv.DictReader(open(root() / "catalog" / "warnings.csv", encoding="utf-8"))
    return {r["code"]: r for r in rows}


@dataclass(frozen=True)
class KnownIssue:
    id: str
    kind: str
    subject: str  # CAS number, or "" when general
    issue: str
    workaround: str


@functools.lru_cache(maxsize=1)
def known_issues() -> list[KnownIssue]:
    """``catalog/known_issues.csv`` (SD-17); empty when the library predates it."""
    p = root() / "catalog" / "known_issues.csv"
    if not p.is_file():
        return []
    return [KnownIssue(r["id"], r["kind"], r["subject"], r["issue"], r["workaround"]) for r in csv.DictReader(open(p, encoding="utf-8"))]


def costald_suspects() -> set[str]:
    """CAS numbers whose COSTALD standard liquid density in SimData is wrong."""
    return {k.subject for k in known_issues() if k.kind == "costald_density" and k.subject}


@functools.lru_cache(maxsize=1)
def correlations() -> dict:
    """``catalog/correlations.yaml`` method registry."""
    return yaml.safe_load(open(root() / "catalog" / "correlations.yaml", encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def refining_kinetics() -> list[dict[str, str]]:
    """Rows of ``literature/refining/kinetics.csv`` (empty list if missing)."""
    p = root() / "literature" / "refining" / "kinetics.csv"
    if not p.is_file():
        return []
    return list(csv.DictReader(open(p, encoding="utf-8")))


@functools.lru_cache(maxsize=1)
def refining_alkylation() -> list[dict[str, str]]:
    """Rows of ``literature/refining/alkylation.csv`` (empty list if missing)."""
    p = root() / "literature" / "refining" / "alkylation.csv"
    if not p.is_file():
        return []
    return list(csv.DictReader(open(p, encoding="utf-8")))


@functools.lru_cache(maxsize=1)
def refining_kinetics_yields() -> list[dict[str, str]]:
    """Rows of ``literature/refining/kinetics_yields.csv`` (empty list if missing)."""
    p = root() / "literature" / "refining" / "kinetics_yields.csv"
    if not p.is_file():
        return []
    return list(csv.DictReader(open(p, encoding="utf-8")))


@functools.lru_cache(maxsize=1)
def refining_coker_yields() -> list[dict[str, str]]:
    """Rows of ``literature/refining/coker_yields.csv`` (empty list if missing)."""
    p = root() / "literature" / "refining" / "coker_yields.csv"
    if not p.is_file():
        return []
    return list(csv.DictReader(open(p, encoding="utf-8")))


@dataclass
class Catalog:
    """The parts of the unit-operation catalogue the engine uses."""

    ops: dict = field(default_factory=dict)

    @classmethod
    def load(cls) -> "Catalog":
        return cls(unitops())

    def op(self, key: str) -> dict | None:
        return self.ops.get(key)
