"""Distillation, absorber and stripper columns: an inside-out solver in the style of Boston and Sullivan.

Method (public, cited in README "Sources"):

* Stage model (MESH). Stage 1 is the top (the condenser when there is one), stage N the bottom (the reboiler when there is
  one). Every stage has a liquid and a vapour leaving it, feeds, optional liquid/vapour side draws, optional pumparound
  returns, an optional duty (condenser, reboiler), and a Murphree vapour efficiency.
* Inside-out structure, W. D. Boston and S. L. Sullivan, Can. J. Chem. Eng. 52 (1974) 52-63:
  - the *outer loop* evaluates the rigorous model (the cubic EOS of the property package: K-values from fugacity
    coefficients, liquid and vapour enthalpies) and fits simple models at each stage: relative volatilities
    ``alpha_ij = K_ij / K_b,j`` (constant), ``ln K_b,j = A_j + B_j (1/T_j - 1/T_ref,j)`` and linear enthalpies
    ``h_j = h0 + c_L (T - T_ref)``, ``H_j = H0 + c_V (T - T_ref)``;
  - the *inner loop* solves the column with those simple models only: component balances (a linear system per component
    in the liquid and vapour component flows, which includes Murphree efficiency and pumparounds exactly), the
    bubble-point condition ``sum_i alpha_ij x_ij K_b,j = 1`` for the temperature of each stage, and the stage energy
    balances, which are *linear* in the total flows (a linear system in L_j, V_j, the duties and the distillate rate for
    flow-type specifications).
* Specifications. Flow-type specifications (reflux ratio / rate, distillate / bottoms rate, boil-up ratio / rate,
  condenser / reboiler duty) are rows of the linear system. Composition-type ones (purity, recovery, a stage
  temperature) are met by Newton iteration on one auxiliary flow-type specification each (distillate rate or reflux
  ratio at the top, boil-up ratio at the bottom), inside the inner loop; this is the "specification loop" of inside-out
  methods.
* The outer loop stops when the rigorous residuals (bubble point and stage energy balance, evaluated with the EOS at the
  inner solution) are below the tolerance and the temperatures have stopped moving.

Everything is SI: K, Pa, mol/s, J/mol, W. Stage numbers in the input are 1-based.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import flash_algo
from .contract import Block
from .thermo_pkg import FlashError, PropertyPackage

FLOW_SPECS = {"reflux_ratio", "reflux_rate", "distillate_rate", "condenser_duty", "boilup_ratio", "boilup_rate", "bottoms_rate", "reboiler_duty"}
COMP_SPECS = {
    "overhead_purity": "top", "distillate_recovery": "top", "top_temperature": "top",
    "bottoms_purity": "bottom", "bottoms_recovery": "bottom", "bottom_temperature": "bottom",
}
ALL_SPECS = FLOW_SPECS | set(COMP_SPECS)
AUX_TOP = ("distillate_rate", "reflux_ratio")
AUX_BOTTOM = ("boilup_ratio", "reboiler_duty")
TOP_ONLY = {"reflux_ratio", "reflux_rate", "distillate_rate", "condenser_duty", "overhead_purity", "distillate_recovery", "top_temperature"}
BOTTOM_ONLY = {"boilup_ratio", "boilup_rate", "bottoms_rate", "reboiler_duty", "bottoms_purity", "bottoms_recovery", "bottom_temperature"}
TINY = 1e-300


class ColumnError(Exception):
    """A column input or convergence problem with a message for the person (reported as E-COLUMN)."""


class Infeasible(ColumnError):
    """The inner loop found no physical solution (negative flows) for the flows asked for."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class FeedIn:
    stage: int  # 0-based
    n: np.ndarray  # mol/s per component
    H: float  # enthalpy flow, W
    label: str = ""
    vf: float = 0.0  # vapour fraction of the feed (used by the constant-molar-overflow start)
    T: float = 0.0  # feed temperature, K (starting profile of an absorber)


@dataclass
class Draw:
    stage: int  # 0-based
    phase: str  # "liquid" | "vapour"
    rate: float  # mol/s
    label: str = ""


@dataclass
class Pumparound:
    src: int  # 0-based stage the liquid is taken from
    dst: int  # 0-based stage it returns to
    rate: float  # mol/s
    T: float | None = None  # return temperature, K
    duty: float | None = None  # heat removed, W (positive)


@dataclass
class Spec:
    kind: str
    value: float
    comp: int | None = None
    basis: str = "mole"  # "mole" | "mass"
    active: bool = True
    op: str = "=="  # "==" | ">" | "<"


@dataclass
class ColumnInternals:
    internals_type: str = "sieve_tray"  # "sieve_tray" | "valve_tray" | "structured_packing" | "random_packing"
    diameter: float = 1.2  # m
    tray_spacing: float = 0.6096  # m (24 in)
    weir_height: float = 0.0508  # m (2 in)
    system_factor: float = 1.0
    hetp: float = 0.5  # m
    pass_count: int = 1


@dataclass
class Config:
    N: int
    condenser: str  # "total" | "partial" | "none"
    reboiler: bool
    P_top: float
    dp_condenser: float = 0.0
    dp_stage: float = 0.0
    P_reboiler: float | None = None
    feeds: list[FeedIn] = field(default_factory=list)
    draws: list[Draw] = field(default_factory=list)
    pumparounds: list[Pumparound] = field(default_factory=list)
    efficiency: np.ndarray | None = None
    specs: list[Spec] = field(default_factory=list)
    monitors: list[Spec] = field(default_factory=list)
    model_type: str = "equilibrium"  # "equilibrium" | "rate_based"
    internals: ColumnInternals | None = None

    @property
    def n_dof(self) -> int:
        return (1 if self.condenser != "none" else 0) + (1 if self.reboiler else 0)


def _num(v, name: str) -> float:
    if v is None:
        raise ColumnError(f"column setting {name} is empty")
    return float(v)


def parse_efficiency(raw, N: int) -> np.ndarray:
    eff = np.ones(N)
    if raw is None:
        return eff
    if isinstance(raw, (int, float)):
        eff[:] = float(raw)
    elif isinstance(raw, list):
        if len(raw) != N:
            raise ColumnError(f"efficiency list has {len(raw)} entries for {N} stages")
        eff = np.array([float(x) for x in raw])
    elif isinstance(raw, dict):
        eff[:] = float(raw.get("default", 1.0))
        for k, v in raw.items():
            if k != "default":
                j = int(k) - 1
                if not 0 <= j < N:
                    raise ColumnError(f"efficiency given for stage {k}, outside 1..{N}")
                eff[j] = float(v)
    else:
        raise ColumnError("efficiency must be a number, a list or an object")
    if np.any(eff <= 0) or np.any(eff > 1.0 + 1e-12):
        raise ColumnError("Murphree efficiencies must be in (0, 1]")
    return eff


def config_from_block(block: Block, comp_ids: list[str], feeds_in: list[tuple[np.ndarray, float, str]]) -> Config:
    """Build the column configuration from a block: the structured ``column`` object (SI, stages 1-based) with the
    catalogue's flat parameters (``stages``, ``feed_stage``, ``reflux_ratio``, ``condenser_pressure``, ``overhead_purity``,
    ``bottoms_purity`` ...) as a fallback. ``feeds_in`` is ``(component flows, enthalpy flow, label, vapour fraction, temperature)`` per connected feed."""
    cfg = dict(getattr(block, "config", None) or {})
    N = cfg.get("stages", block.spec("stages"))
    if N is None:
        raise ColumnError(f"{block.label}: the number of stages is required")
    N = int(round(float(N)))
    if N < 2:
        raise ColumnError(f"{block.label}: a column needs at least 2 stages (the condenser and the reboiler count as stages)")
    condenser = str(cfg.get("condenser", "total")).lower()
    if condenser not in ("total", "partial", "none"):
        raise ColumnError(f'{block.label}: condenser must be "total", "partial" or "none", not "{condenser}"')
    reboiler = bool(cfg.get("reboiler", True))
    pres = cfg.get("pressure") or {}
    P_top = pres.get("condenser", pres.get("top", block.spec("condenser_pressure", "pressure")))
    if P_top is None:
        raise ColumnError(f"{block.label}: the top (condenser) pressure is required")
    c = Config(N, condenser, reboiler, float(P_top))
    c.dp_condenser = float(pres.get("condenser_drop", block.spec("condenser_pressure_drop") or 0.0))
    c.dp_stage = float(pres.get("stage_drop", block.spec("stage_pressure_drop") or 0.0))
    rp = pres.get("reboiler", block.spec("reboiler_pressure"))
    c.P_reboiler = float(rp) if rp is not None else None
    c.efficiency = parse_efficiency(cfg.get("efficiency", block.spec("efficiency")), N)

    # feeds
    feed_cfg = cfg.get("feeds") or []
    default_stage = block.spec("feed_stage")
    for i, (n, H, label, vf, Tf) in enumerate(feeds_in):
        stage = feed_cfg[i].get("stage") if i < len(feed_cfg) else default_stage
        if stage is None:
            raise ColumnError(f"{block.label}: feed {label} has no feed stage (give feed_stage or column.feeds[{i}].stage)")
        j = int(round(float(stage))) - 1
        if not 0 <= j < N:
            raise ColumnError(f"{block.label}: feed stage {int(round(float(stage)))} is outside 1..{N}")
        c.feeds.append(FeedIn(j, np.array(n, dtype=float), float(H), label, float(vf), float(Tf)))
    if not c.feeds:
        raise ColumnError(f"{block.label}: the column has no feed stream")

    # side draws
    for k, d in enumerate(cfg.get("side_draws") or []):
        j = int(d["stage"]) - 1
        if not (0 < j < N - 1 or (j == 0 and condenser == "none") or (j == N - 1 and not reboiler)):
            raise ColumnError(f"{block.label}: side draw {k + 1} is on stage {j + 1}; use stages 2..{N - 1} (the products leave the ends)")
        phase = str(d.get("phase", "liquid")).lower()
        if phase not in ("liquid", "vapour", "vapor"):
            raise ColumnError(f'{block.label}: side draw phase must be "liquid" or "vapour"')
        rate = float(d["rate"])
        if rate < 0:
            raise ColumnError(f"{block.label}: side draw {k + 1} has a negative rate")
        c.draws.append(Draw(j, "vapour" if phase.startswith("vap") else "liquid", rate, d.get("label", f"side draw {k + 1}")))
    # pumparounds (accept both "from"/"to" and "draw_stage"/"return_stage")
    for k, p in enumerate(cfg.get("pumparounds") or []):
        raw_from = p.get("from", p.get("draw_stage"))
        raw_to = p.get("to", p.get("return_stage"))
        if raw_from is None or raw_to is None:
            raise ColumnError(f"{block.label}: pumparound {k + 1} needs draw stage ('from'/'draw_stage') and return stage ('to'/'return_stage')")
        a, b = int(raw_from) - 1, int(raw_to) - 1
        if not (0 <= a < N and 0 <= b < N):
            raise ColumnError(f"{block.label}: pumparound {k + 1} stages are outside 1..{N}")
        if not (0 < a < N - 1 or (a == N - 1 and not reboiler)):
            raise ColumnError(f"{block.label}: pumparound {k + 1} must draw from an inner stage (2..{N - 1})")
        if b >= a:
            raise ColumnError(f"{block.label}: pumparound {k + 1} must return above the draw stage (to < from)")
        if (p.get("temperature") is None) == (p.get("duty") is None):
            raise ColumnError(f"{block.label}: pumparound {k + 1} needs exactly one of temperature and duty")
        c.pumparounds.append(Pumparound(a, b, float(p["rate"]), None if p.get("temperature") is None else float(p["temperature"]),
                                        None if p.get("duty") is None else float(p["duty"])))

    # internals & model_type (equilibrium vs rate_based M&HT)
    c.model_type = str(cfg.get("model_type", "equilibrium")).lower()
    if isinstance(cfg.get("internals"), dict):
        it_raw = cfg["internals"]
        c.internals = ColumnInternals(
            internals_type=str(it_raw.get("type", it_raw.get("internals_type", "sieve_tray"))),
            diameter=max(float(it_raw.get("diameter", 1.2)), 0.05),
            tray_spacing=max(float(it_raw.get("tray_spacing", 0.6096)), 0.1),
            weir_height=max(float(it_raw.get("weir_height", 0.0508)), 0.005),
            system_factor=max(min(float(it_raw.get("system_factor", 1.0)), 1.2), 0.3),
            hetp=max(float(it_raw.get("hetp", 0.5)), 0.05),
            pass_count=max(int(it_raw.get("pass_count", 1)), 1),
        )

    # specifications: structured list, then the flat parameters
    comp_index = {cid: i for i, cid in enumerate(comp_ids)}

    def comp_of(name, where):
        if name is None:
            raise ColumnError(f"{block.label}: specification {where} needs a component")
        if name not in comp_index:
            raise ColumnError(f"{block.label}: specification {where} names {name}, which is not in the component list")
        return comp_index[name]

    specs: list[Spec] = []
    monitors: list[Spec] = []
    for s in cfg.get("specs") or []:
        raw_kind = str(s["kind"])
        basis = str(s.get("basis", "mole")).lower()
        if raw_kind.endswith("_mass"):
            kind = raw_kind[:-5]
            basis = "mass"
        else:
            kind = raw_kind
        if kind not in ALL_SPECS:
            raise ColumnError(f"{block.label}: unknown specification {raw_kind}; known: {', '.join(sorted(ALL_SPECS))}")
        comp = comp_of(s.get("component"), kind) if kind in ("overhead_purity", "bottoms_purity", "distillate_recovery", "bottoms_recovery") else None
        active = bool(s.get("active", not s.get("monitor_only", False)))
        op = str(s.get("op", s.get("rule", "==")))
        sp_obj = Spec(kind, float(s["value"]), comp, basis="mass" if basis == "mass" else "mole", active=active, op=op)
        if active:
            specs.append(sp_obj)
        else:
            monitors.append(sp_obj)
    for kind in sorted(ALL_SPECS):
        p = block.param(kind)
        if p is not None and p.specified and not any(sp.kind == kind for sp in specs):
            comp = comp_of(p.text, kind) if kind in ("overhead_purity", "bottoms_purity", "distillate_recovery", "bottoms_recovery") else None
            specs.append(Spec(kind, float(p.value), comp))
    c.specs = specs
    c.monitors = monitors
    return c


def check_specs(block_label: str, c: Config) -> list[str]:
    """Problems with the specification set (empty list = fine). One message per problem."""
    msgs: list[str] = []
    n = len(c.specs)
    if n < c.n_dof:
        msgs.append(f"{block_label} is under-specified: {c.n_dof} specification(s) needed for a column with "
                    f"{'a ' + c.condenser + ' condenser' if c.condenser != 'none' else 'no condenser'}"
                    f"{' and a reboiler' if c.reboiler else ' and no reboiler'}, {n} given")
    elif n > c.n_dof:
        msgs.append(f"{block_label} is over-specified: {n} specifications given, the degrees of freedom are {c.n_dof}")
    for s in c.specs:
        if s.kind in TOP_ONLY and c.condenser == "none":
            msgs.append(f"{block_label}: specification {s.kind} needs a condenser")
        if s.kind in BOTTOM_ONLY and not c.reboiler:
            msgs.append(f"{block_label}: specification {s.kind} needs a reboiler")
        if s.kind == "overhead_purity" or s.kind == "bottoms_purity" or s.kind.endswith("recovery"):
            if not 0.0 < s.value < 1.0:
                msgs.append(f"{block_label}: {s.kind} must be between 0 and 1 (given {s.value})")
        if s.kind in ("reflux_ratio", "boilup_ratio") and s.value < 0:
            msgs.append(f"{block_label}: {s.kind} must not be negative")
        if s.kind in ("distillate_rate", "bottoms_rate", "boilup_rate", "reflux_rate") and s.value < 0:
            msgs.append(f"{block_label}: {s.kind} must not be negative")
    kinds = [s.kind for s in c.specs]
    for k in set(kinds):
        if kinds.count(k) > 1 and k not in ("overhead_purity", "bottoms_purity"):
            msgs.append(f"{block_label}: specification {k} is given twice")
    if "distillate_rate" in kinds and "bottoms_rate" in kinds:
        msgs.append(f"{block_label}: distillate rate and bottoms rate together are not independent (they add up to the feed minus the side draws)")
    return msgs


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class Product:
    name: str  # overhead | bottoms | side:<n>
    stage: int
    phase: str
    n: np.ndarray  # component flows, mol/s
    T: float
    P: float


@dataclass
class ColumnResult:
    converged: bool
    iterations: int
    residual: float
    messages: list[str]
    T: np.ndarray
    P: np.ndarray
    L: np.ndarray
    V: np.ndarray
    x: np.ndarray
    y: np.ndarray
    ell: np.ndarray  # liquid component flows leaving each stage (mol/s)
    vee: np.ndarray  # vapour component flows leaving each stage
    h: np.ndarray  # J/mol, rigorous
    H: np.ndarray
    rho_l: np.ndarray
    rho_v: np.ndarray
    mw_l: np.ndarray
    mw_v: np.ndarray
    Qc: float  # W, heat removed at the condenser (positive); 0 without one
    Qr: float  # W, heat added at the reboiler
    products: list[Product]
    reflux_ratio: float | None
    boilup_ratio: float | None
    material_error: float
    energy_error: float
    spec_errors: list[tuple[str, float]]
    efficiency: np.ndarray
    pa_duties: list[float] = field(default_factory=list)  # heat removed by each pumparound, W
    flooding_pct: np.ndarray | None = None
    stage_dp_Pa: np.ndarray | None = None
    downcomer_backup_pct: np.ndarray | None = None
    monitor_warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# The solver
# ---------------------------------------------------------------------------

class _Anchor:
    """The simple models of one outer iteration (arrays over stages)."""

    def __init__(self, N: int, C: int):
        self.alpha = np.ones((N, C))
        self.A = np.zeros(N)
        self.B = np.full(N, -3000.0)
        self.Tref = np.full(N, 300.0)
        self.hL0 = np.zeros(N)
        self.cL = np.zeros(N)
        self.HV0 = np.zeros(N)
        self.cV = np.zeros(N)

    def h(self, T):
        return self.hL0 + self.cL * (T - self.Tref)

    def H(self, T):
        return self.HV0 + self.cV * (T - self.Tref)

    def Kb(self, T):
        return np.exp(self.A + self.B * (1.0 / T - 1.0 / self.Tref))


class Column:
    def __init__(self, pp: PropertyPackage, cfg: Config, label: str = "column", tol: float = 1e-8, max_outer: int = 60,
                 max_inner: int = 300, on_iteration: Callable[[int, float, float], None] | None = None, check: Callable[[], None] | None = None):
        self.pp, self.cfg, self.label = pp, cfg, label
        self.N, self.C = cfg.N, pp.N
        self.tol, self.max_outer, self.max_inner = tol, max_outer, max_inner
        self.on_iteration = on_iteration or (lambda it, res, spec: None)
        self.check = check or (lambda: None)
        N, C = self.N, self.C
        self.P = self._pressures()
        self.f = np.zeros((N, C))
        self.FH = np.zeros(N)
        self.FV = np.zeros(N)  # vapour moles in the feeds, for the constant-molar-overflow start
        for fd in cfg.feeds:
            self.f[fd.stage] += fd.n
            self.FH[fd.stage] += fd.H
            self.FV[fd.stage] += fd.vf * float(fd.n.sum())
        self._cmo = False
        self.Ftot_stage = self.f.sum(axis=1)
        self.Ftot = float(self.f.sum())
        if self.Ftot <= 0:
            raise ColumnError(f"{label}: the feed has no flow")
        self.zbar = self.f.sum(axis=0) / self.Ftot
        self.UL = np.zeros(N)  # fixed liquid draws, incl. pumparound draws (mol/s)
        self.WV = np.zeros(N)  # fixed vapour draws
        for d in cfg.draws:
            (self.UL if d.phase == "liquid" else self.WV)[d.stage] += d.rate
        for p in cfg.pumparounds:
            self.UL[p.src] += p.rate
        self.eff = cfg.efficiency.copy()
        self.eff[0] = 1.0
        self.eff[-1] = 1.0  # the end stages (condenser, reboiler, or a stage with an external vapour feed) are equilibrium stages
        if np.any(cfg.efficiency[[0, -1]] < 1.0):
            self.notes = [f"{label}: the efficiency of the first and last stage is taken as 1 (condenser/reboiler are equilibrium stages)"]
        else:
            self.notes = []
        self.messages: list[str] = list(self.notes)
        self.aux: list[tuple[Spec, str]] = []  # (composition-type spec, auxiliary flow-type spec kind)
        self._plan_specs()
        self.flow_specs: dict[str, float] = {}
        self.warm = None
        self.trace: list = []  # (sweep, max temperature change, flow mismatch, clipped) of the last inner loop, for diagnosis
        self.pa_h = np.zeros(len(cfg.pumparounds))  # rigorous enthalpy (J/mol) of each pumparound's returning liquid, T given

    # -- setup ------------------------------------------------------------
    def _pressures(self) -> np.ndarray:
        c, N = self.cfg, self.cfg.N
        P = np.full(N, c.P_top, dtype=float)
        P[1:] = c.P_top + c.dp_condenser + c.dp_stage * np.arange(0, N - 1)
        if c.P_reboiler is not None:
            P[1:] = np.linspace(c.P_top + c.dp_condenser, c.P_reboiler, N - 1)
        if np.any(P <= 0):
            raise ColumnError(f"{self.label}: the pressure profile has a non-positive pressure (check the pressure drops)")
        return P

    def _plan_specs(self) -> None:
        used = {s.kind for s in self.cfg.specs if s.kind in FLOW_SPECS}
        self.direct = {s.kind: s.value for s in self.cfg.specs if s.kind in FLOW_SPECS}
        for s in self.cfg.specs:
            if s.kind in COMP_SPECS:
                prefs = AUX_TOP if COMP_SPECS[s.kind] == "top" else AUX_BOTTOM
                aux = next((k for k in prefs if k not in used), None)
                if aux is None:
                    raise ColumnError(f"{self.label}: specification {s.kind} conflicts with the other specifications (no free flow variable to adjust)")
                used.add(aux)
                self.aux.append((s, aux))
        if "distillate_rate" in used and "bottoms_rate" in used:
            raise ColumnError(f"{self.label}: the specifications fix both the distillate rate and the bottoms rate, which are not independent")

    # -- initial guess -----------------------------------------------------
    def _initial_profile(self) -> np.ndarray:
        z = self.zbar
        N = self.N
        if self.cfg.condenser == "none" and not self.cfg.reboiler and len(self.cfg.feeds) > 0:
            # an absorber: the stage temperatures lie between the feed temperatures (the oil in at the top, the gas in at the bottom)
            fs = sorted(self.cfg.feeds, key=lambda f: f.stage)
            return np.linspace(fs[0].T, fs[-1].T, N) if fs[0].stage != fs[-1].stage else np.full(N, fs[0].T)
        try:
            t_top = self.pp.flash_pvf(float(self.P[0]), 0.0, z).T
        except FlashError:
            try:
                t_top = self.pp.flash_pvf(float(self.P[0]), 0.5, z).T - 20.0
            except FlashError as e:
                if self.cfg.feeds:
                    t_top = min(f.T for f in self.cfg.feeds)
                else:
                    raise ColumnError(f"{self.label}: could not estimate starting temperatures: {e}") from e
        try:
            t_bot = self.pp.flash_pvf(float(self.P[-1]), 1.0, z).T
        except FlashError:
            t_bot = t_top + 20.0
        if t_bot <= t_top:
            t_bot = t_top + 20.0
        return np.linspace(t_top, t_bot, N)

    # -- rigorous evaluation -----------------------------------------------
    def _stage_rig(self, j: int, T: float, x: np.ndarray, y: np.ndarray, ys0: np.ndarray, with_derivative: bool = True):
        pp, P = self.pp, float(self.P[j])
        x = np.maximum(x, 1e-16)
        lnL, hL, rhoL = pp.phase_props("l", T, P, x)
        comps = pp.components
        Kw = flash_algo.wilson_k(T, P, [c.tc for c in comps], [c.pc for c in comps], [c.omega for c in comps])
        starts = [np.maximum(ys0, 1e-16), np.maximum(Kw * x, 1e-16)]
        for y_start in starts:
            # the vapour in equilibrium with x: fixed point y = K(T, P, x, y) x, normalised. Started from the liquid composition itself
            # it can stick to the trivial solution (y = x, K = 1, both EOS roots equal), so it is restarted from Wilson K-values.
            ys = y_start / y_start.sum()
            for _ in range(60):
                lnV, _, _ = pp.phase_props("g", T, P, ys)
                K = np.exp(lnL - lnV)
                yn = K * x
                yn = yn / yn.sum()
                done = float(np.max(np.abs(yn - ys))) < 1e-12
                ys = yn
                if done:
                    break
            if float(np.max(np.abs(ys - x / x.sum()))) > 1e-6:
                break  # a non-trivial vapour composition
        lnV, _, _ = pp.phase_props("g", T, P, ys)
        K = np.exp(lnL - lnV)
        ya = np.maximum(y, 1e-16)
        _, HV, rhoV = pp.phase_props("g", T, P, ya)
        out = {"K": K, "ys": ys, "hL": hL, "HV": HV, "rhoL": rhoL, "rhoV": rhoV}
        if with_derivative:
            d = 0.05
            lnL2, hL2, _ = pp.phase_props("l", T + d, P, x)
            lnV2, _, _ = pp.phase_props("g", T + d, P, ys)
            K2 = np.exp(lnL2 - lnV2)
            _, HV2, _ = pp.phase_props("g", T + d, P, ya)
            out.update(K2=K2, cL=(hL2 - hL) / d, cV=(HV2 - HV) / d, d=d)
        return out

    def _anchor(self, T: np.ndarray, x: np.ndarray, y: np.ndarray, ys: np.ndarray) -> tuple[_Anchor, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Rigorous values at the current profile -> the simple models. Returns (anchor, K, ystar, h, H)."""
        a = _Anchor(self.N, self.C)
        K = np.zeros((self.N, self.C))
        ysn = np.zeros((self.N, self.C))
        h = np.zeros(self.N)
        H = np.zeros(self.N)
        self._rho_l = np.zeros(self.N)
        self._rho_v = np.zeros(self.N)
        for j in range(self.N):
            r = self._stage_rig(j, float(T[j]), x[j], y[j], ys[j])
            xj = np.maximum(x[j], 0.0)
            xj = xj / max(float(xj.sum()), 1e-300)
            lnKb = float(np.sum(xj * np.log(np.maximum(r["K"], 1e-300))))
            lnKb2 = float(np.sum(xj * np.log(np.maximum(r["K2"], 1e-300))))
            Kb = math.exp(lnKb)
            a.alpha[j] = r["K"] / Kb
            a.A[j] = lnKb
            dinv = 1.0 / (T[j] + r["d"]) - 1.0 / T[j]
            a.B[j] = (lnKb2 - lnKb) / dinv
            a.Tref[j] = T[j]
            a.hL0[j], a.cL[j], a.HV0[j], a.cV[j] = r["hL"], r["cL"], r["HV"], r["cV"]
            K[j], ysn[j], h[j], H[j] = r["K"], r["ys"], r["hL"], r["HV"]
            self._rho_l[j], self._rho_v[j] = r["rhoL"], r["rhoV"]
        for k, p in enumerate(self.cfg.pumparounds):
            if p.T is not None:
                _, self.pa_h[k], _ = self.pp.phase_props("l", p.T, float(self.P[p.dst]), np.maximum(x[p.src], 1e-16))
        return a, K, ysn, h, H

    # -- linear flow system -------------------------------------------------
    def _pa_return(self, a: _Anchor, T: np.ndarray, h: np.ndarray):
        """Enthalpy flow (W) returned to each stage by pumparounds (model enthalpies)."""
        ret = np.zeros(self.N)
        for k, p in enumerate(self.cfg.pumparounds):
            if p.duty is not None:
                ret[p.dst] += p.rate * h[p.src] - p.duty
            else:
                ret[p.dst] += p.rate * float(self.pa_h[k])
        return ret

    def _solve_flows(self, h: np.ndarray, H: np.ndarray, pa_ret: np.ndarray, specs: dict[str, float], FH: np.ndarray | None = None):
        N, c = self.N, self.cfg
        FH = self.FH if FH is None else FH
        total = c.condenser == "total"
        nQc = 1 if c.condenser != "none" else 0
        nQr = 1 if c.reboiler else 0
        iD = 2 * N if total else None
        iQc = 2 * N + (1 if total else 0) if nQc else None
        iQr = 2 * N + (1 if total else 0) + nQc if nQr else None
        n_unk = 2 * N + (1 if total else 0) + nQc + nQr
        L = lambda j: j
        V = lambda j: N + j
        rows: list[np.ndarray] = []
        rhs: list[float] = []

        def row():
            return np.zeros(n_unk)

        pa_feed = np.zeros(N)
        for p in c.pumparounds:
            pa_feed[p.dst] += p.rate
        for j in range(N):
            # material balance of stage j
            r = row()
            r[L(j)] -= 1.0
            r[V(j)] -= 1.0
            b = -(self.Ftot_stage[j] + pa_feed[j])
            if j >= 1:
                r[L(j - 1)] += 1.0
                if j - 1 == 0 and total:
                    r[iD] -= 1.0
                else:
                    b += self.UL[j - 1]
            if j <= N - 2:
                r[V(j + 1)] += 1.0
                b += self.WV[j + 1]
            rows.append(r)
            rhs.append(b)
        for j in range(N):
            # energy balance of stage j
            r = row()
            r[L(j)] -= h[j]
            r[V(j)] -= H[j]
            b = -(FH[j] + pa_ret[j])
            if j >= 1:
                r[L(j - 1)] += h[j - 1]
                if j - 1 == 0 and total:
                    r[iD] -= h[0]
                else:
                    b += self.UL[j - 1] * h[j - 1]
            if j <= N - 2:
                r[V(j + 1)] += H[j + 1]
                b += self.WV[j + 1] * H[j + 1]
            if j == 0 and nQc:
                r[iQc] -= 1.0  # heat removed
            if j == N - 1 and nQr:
                r[iQr] += 1.0
            rows.append(r)
            rhs.append(b)
        if total:
            r = row()
            r[V(0)] = 1.0
            rows.append(r)
            rhs.append(0.0)
        for kind, val in specs.items():
            r = row()
            b = val
            if kind == "reflux_ratio":
                if total:
                    r[L(0)], r[iD] = 1.0, -(1.0 + val)
                else:
                    r[L(0)], r[V(0)] = 1.0, -val
                b = 0.0
            elif kind == "reflux_rate":
                r[L(0)] = 1.0
                if total:
                    r[iD] = -1.0
            elif kind == "distillate_rate":
                if total:
                    r[iD] = 1.0
                else:
                    r[V(0)] = 1.0
            elif kind == "condenser_duty":
                r[iQc] = 1.0
            elif kind == "boilup_ratio":
                r[V(N - 1)], r[L(N - 1)] = 1.0, -val
                b = 0.0
            elif kind == "boilup_rate":
                r[V(N - 1)] = 1.0
            elif kind == "bottoms_rate":
                r[L(N - 1)] = 1.0
            elif kind == "reboiler_duty":
                r[iQr] = 1.0
            rows.append(r)
            rhs.append(b)
        A = np.array(rows)
        if A.shape[0] != n_unk:
            raise ColumnError(f"{self.label}: internal error, {A.shape[0]} equations for {n_unk} unknowns (specifications: {sorted(specs)})")
        try:
            sol = np.linalg.solve(A, np.array(rhs))
        except np.linalg.LinAlgError as e:
            raise ColumnError(f"{self.label}: the specifications are linearly dependent or inconsistent ({', '.join(sorted(specs))})") from e
        Lf, Vf = sol[:N].copy(), sol[N:2 * N].copy()
        D = float(sol[iD]) if total else 0.0
        Qc = float(sol[iQc]) if nQc else 0.0
        Qr = float(sol[iQr]) if nQr else 0.0
        return Lf, Vf, D, Qc, Qr

    # -- component balances -------------------------------------------------
    def _solve_components(self, a: _Anchor, T: np.ndarray, L: np.ndarray, V: np.ndarray, D: float):
        N, C, c = self.N, self.C, self.cfg
        total = c.condenser == "total"
        Ls = np.maximum(L, 1e-14 * self.Ftot)
        Vs = np.maximum(V, 0.0)
        sL = self.UL / Ls
        sL[N - 1] = 1.0
        if total:
            sL[0] = D / Ls[0]
        sV = np.where(Vs > 1e-14 * self.Ftot, self.WV / np.maximum(Vs, 1e-300), 0.0)
        if c.condenser != "total":
            sV[0] = 1.0
        Kb = a.Kb(T)
        ell = np.zeros((N, C))
        vee = np.zeros((N, C))
        pa_in: list[list[tuple[int, float]]] = [[] for _ in range(N)]
        for p in c.pumparounds:
            pa_in[p.dst].append((p.src, p.rate / Ls[p.src]))
        has_v = Vs > 1e-14 * self.Ftot
        for i in range(C):
            A = np.zeros((2 * N, 2 * N))
            rhs = np.zeros(2 * N)
            K = a.alpha[:, i] * Kb
            for j in range(N):
                A[j, j] = -1.0
                A[j, N + j] = -1.0
                if j >= 1:
                    A[j, j - 1] += 1.0 - sL[j - 1]
                if j <= N - 2:
                    A[j, N + j + 1] += 1.0 - sV[j + 1]
                for src, frac in pa_in[j]:
                    A[j, src] += frac
                rhs[j] = -self.f[j, i]
                r = N + j
                A[r, r] = 1.0
                if has_v[j] and not (total and j == 0):
                    E = self.eff[j]
                    A[r, j] -= E * K[j] * Vs[j] / Ls[j]
                    if j <= N - 2 and E < 1.0 and has_v[j + 1]:
                        A[r, N + j + 1] -= (1.0 - E) * Vs[j] / Vs[j + 1]
            try:
                sol = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError as e:
                raise Infeasible(f"{self.label}: the component balances are singular for component {self.pp.components[i].id}") from e
            ell[:, i], vee[:, i] = sol[:N], sol[N:]
        return np.maximum(ell, 0.0), np.maximum(vee, 0.0), sL, sV

    # -- inner loop ---------------------------------------------------------
    def _inner(self, a: _Anchor, T0: np.ndarray, specs: dict[str, float], x0: np.ndarray, max_sweeps: int | None = None, soft: bool = False):
        """``soft``: in the first outer iterations the simple models are crude and may have no physical solution; the last
        iterate (negative flows clipped) is returned so that the next outer iteration can anchor the models there."""
        N, C = self.N, self.C
        T = T0.copy()
        x = x0.copy()
        self.trace = []
        # The inner map T -> T_new (flows, component balances and the bubble-point condition at fixed simple models) is a function
        # of the temperature profile only; plain substitution converges linearly with a rate that can be close to 1, so it is
        # accelerated with Anderson mixing (D. G. Anderson, J. ACM 12 (1965) 547-560), depth 6.
        G: list[np.ndarray] = []
        Fh: list[np.ndarray] = []
        best_err = float("inf")
        limit = max_sweeps or self.max_inner
        for it in range(1, limit + 1):
            if self._cmo:
                # constant molar overflow: liquid enthalpy 0, vapour enthalpy lambda on every stage, so the energy balance says
                # "the vapour flow changes by the vapour in the feed"; flows that every first iteration can start from
                lam = 1.0e4
                h, H, pa, FHe = np.zeros(N), np.full(N, lam), np.zeros(N), lam * self.FV
                L, V, D, Qc, Qr = self._solve_flows(h, H, pa, specs, FHe)
            else:
                h, H = a.h(T), a.H(T)
                pa = self._pa_return(a, T, h)
                L, V, D, Qc, Qr = self._solve_flows(h, H, pa, specs)
            if np.any(L < -1e-9 * self.Ftot) or np.any(V < -1e-9 * self.Ftot):
                # transitional (a poor temperature profile gives negative flows): continue with the clipped flows
                L_raw, V_raw = L.copy(), V.copy()
                L, V = np.maximum(L, 1e-12 * self.Ftot), np.maximum(V, 0.0)
                if self.cfg.condenser == "total":
                    V[0] = 0.0
                clipped = True
            else:
                L, V = np.maximum(L, 0.0), np.maximum(V, 0.0)
                clipped = False
            ell, vee, sL, sV = self._solve_components(a, T, L, V, D)
            sl = ell.sum(axis=1)
            sv = vee.sum(axis=1)
            x_new = np.where(sl[:, None] > 0, ell / np.maximum(sl[:, None], 1e-300), x)
            s = np.sum(a.alpha * x_new, axis=1)
            lnKb = -np.log(np.maximum(s, 1e-300))
            with np.errstate(divide="ignore", invalid="ignore"):
                invT = 1.0 / a.Tref + (lnKb - a.A) / a.B
            Tn = np.where(invT > 0, 1.0 / invT, T)
            g = T + np.clip(Tn - T, -25.0, 25.0)
            f = g - T
            err = float(np.max(np.abs(f)))
            x = x_new
            if err > 20.0 * best_err:  # the profile jumped: forget the history
                G, Fh = [], []
            best_err = min(best_err, err)
            G.append(g)
            Fh.append(f)
            G, Fh = G[-7:], Fh[-7:]
            if len(Fh) >= 2:
                dF = np.array([Fh[-1] - Fh[i] for i in range(len(Fh) - 1)]).T
                dG = np.array([G[-1] - G[i] for i in range(len(G) - 1)]).T
                gamma = np.linalg.lstsq(dF, Fh[-1], rcond=1e-10)[0]
                T_next = G[-1] - dG @ gamma
            else:
                T_next = g
            T_next = np.where(np.isfinite(T_next), T_next, T)
            T = np.clip(T + np.clip(T_next - T, -25.0, 25.0), 100.0, 1500.0)  # keep every sweep inside the range the EOS can evaluate
            dflow = float(np.max(np.abs(sl - L) / np.maximum(L, 1e-9 * self.Ftot)))
            self.trace.append((it, err, dflow, clipped))
            if err < 1e-9 and not clipped and dflow < 1e-9:
                break
        else:
            if soft:
                return dict(T=T, x=x, L=L, V=V, D=D, Qc=Qc, Qr=Qr, ell=ell, vee=vee, sL=sL, sV=sV, sweeps=limit, clipped=True)
            if clipped:
                # R26b: say why - a negative reboiler (or condenser) duty means the specs ask the column to remove heat where it
                # can only add it: typically a hot, partly vaporised feed with too little reflux
                why = ""
                feed_stages = [j for j in range(N) if self.f[j].sum() > 0]
                top_feed = min(feed_stages) if feed_stages else 0
                negV = [j for j in range(N) if V_raw[j] < -1e-9 * self.Ftot]
                negL = [j for j in range(N) if L_raw[j] < -1e-9 * self.Ftot]
                if negV and min(negV) > top_feed:
                    why = (f": the vapour below the feed would be negative ({V_raw.min():.3g} mol/s) - the feed brings more vapour and heat "
                           "than the vapour this reflux and distillate need; raise the reflux ratio or the distillate rate, or cool the feed")
                elif negL and max(negL) < top_feed:
                    why = (f": the liquid above the feed would be negative ({L_raw.min():.3g} mol/s) - the feed is too cold or too liquid "
                           "for this boil-up; lower the reflux / raise the distillate, or warm the feed")
                raise Infeasible(f"{self.label}: no physical flow profile exists for these specifications (negative flows){why}")
            raise Infeasible(f"{self.label}: the inner loop did not converge in {limit} sweeps (temperature change {err:.2e} K)")
        return dict(T=T, x=x, L=L, V=V, D=D, Qc=Qc, Qr=Qr, ell=ell, vee=vee, sL=sL, sV=sV, sweeps=it, clipped=clipped)

    # -- specification loop ---------------------------------------------------
    def _measure(self, spec: Spec, st: dict) -> float:
        c, N = self.cfg, self.N
        if spec.kind == "top_temperature":
            return float(st["T"][0]) - spec.value
        if spec.kind == "bottom_temperature":
            return float(st["T"][N - 1]) - spec.value
        mw = self.pp.MW if spec.basis == "mass" else np.ones_like(self.pp.MW)
        if spec.kind in ("overhead_purity", "distillate_recovery"):
            n = st["ell"][0] * (st["D"] / max(st["L"][0], 1e-300)) if c.condenser == "total" else st["vee"][0]
            w = n * mw
            if spec.kind == "overhead_purity":
                return float(w[spec.comp] / max(w.sum(), 1e-300)) - spec.value
            f_w = self.f[:, spec.comp].sum() * mw[spec.comp]
            return float(w[spec.comp] / max(f_w, 1e-300)) - spec.value
        w = st["ell"][N - 1] * mw
        if spec.kind == "bottoms_purity":
            return float(w[spec.comp] / max(w.sum(), 1e-300)) - spec.value
        f_w = self.f[:, spec.comp].sum() * mw[spec.comp]
        return float(w[spec.comp] / max(f_w, 1e-300)) - spec.value  # bottoms_recovery

    def _aux_guess(self) -> np.ndarray:
        g = []
        side = float(self.UL.sum() + self.WV.sum())
        avail = max(self.Ftot - side, 1e-9)
        for s, aux in self.aux:
            if aux == "distillate_rate":
                if s.kind in ("overhead_purity", "distillate_recovery") and s.comp is not None:
                    mw = self.pp.MW if s.basis == "mass" else np.ones_like(self.pp.MW)
                    f_tot_w = float((self.f * mw).sum())
                    fk = float(self.f[:, s.comp].sum())
                    fk_w = fk * float(mw[s.comp])
                    zk = fk_w / max(f_tot_w, 1e-300)
                    if s.kind == "overhead_purity" and s.value < zk * 0.9:
                        # Heavy-key overhead ceiling (e.g. partial-condenser SWS water purity <= 5%): distillate ~ light feed
                        d_est = max((self.Ftot - fk) / max(1.0 - s.value, 0.1), 0.02 * self.Ftot)
                        g.append(min(0.85 * avail, d_est))
                    elif s.kind == "overhead_purity":
                        g.append(min(0.9 * avail, max(fk / max(s.value, 0.05), 0.02 * self.Ftot)))
                    else:
                        g.append(min(0.9 * avail, max(fk * s.value / 0.9, 0.02 * self.Ftot)))
                else:
                    g.append(0.5 * avail)
            elif aux == "reflux_ratio":
                g.append(2.0)
            elif aux == "boilup_ratio":
                g.append(1.5)
            else:
                g.append(1.0e5)
        return np.array(g, dtype=float)

    def _bounds(self, aux: str, m: float) -> float:
        side = float(self.UL.sum() + self.WV.sum())
        if aux == "distillate_rate":
            return min(max(m, 1e-4 * self.Ftot), (1.0 - 1e-4) * (self.Ftot - side))
        if aux in ("reflux_ratio", "boilup_ratio"):
            return min(max(m, 1e-3), 500.0)
        return max(m, 1.0)

    def _solve_specs(self, a: _Anchor, T0: np.ndarray, x0: np.ndarray, m_guess: np.ndarray | None, strict: bool = True):
        """Inner loop plus the specification loop. Returns (state, aux values)."""
        base = dict(self.direct)
        if not self.aux:
            return self._inner(a, T0, base, x0, soft=not strict), np.zeros(0)
        cache: dict[str, np.ndarray] = {"T": T0, "x": x0}

        def run(m, trial=False):
            sp = dict(base)
            m_clamped = np.array([self._bounds(aux, float(v)) for (_, aux), v in zip(self.aux, m)], dtype=float)
            for (_, aux), v in zip(self.aux, m_clamped):
                sp[aux] = float(v)
            try:
                st = self._inner(a, cache["T"], sp, cache["x"], max_sweeps=80 if trial else None, soft=not strict)
            except Infeasible:
                if not trial:
                    raise
                return None, np.full(len(self.aux), 1.0e3)
            cache["T"], cache["x"] = st["T"], st["x"]
            return st, np.array([self._measure(s, st) for s, _ in self.aux])

        m0 = np.array(m_guess if m_guess is not None else self._aux_guess(), dtype=float)
        st = None
        g = None
        m = m0.copy()
        for scale in (1.0, 0.5, 2.0, 0.25, 0.1, 4.0, 0.04):
            cand = np.array([self._bounds(aux, float(v)) for (_, aux), v in zip(self.aux, m0 * scale)], dtype=float)
            cache["T"], cache["x"] = T0, x0
            try:
                st, g = run(cand)
                m = cand
                break
            except Infeasible:
                continue
        if st is None:
            names = ", ".join(f"{s.kind} = {s.value:g}" for s, _ in self.aux)
            raise ColumnError(f"{self.label}: could not meet {names}: no physical column solution was found for the flows that the specification loop starts from; the specification may be unattainable with this number of stages, reflux, feed stage or pressure")
        assert g is not None
        for _ in range(40 if strict else 2):
            self.check()
            if float(np.max(np.abs(g))) < 1e-10:
                break
            n = len(m)
            J = np.zeros((n, n))
            for k in range(n):
                dm = 1e-4 * max(abs(m[k]), 1e-3)
                m2 = m.copy()
                m2[k] += dm
                clamped_p = self._bounds(self.aux[k][1], float(m2[k]))
                if abs(clamped_p - m[k]) < 1e-12 * max(abs(m[k]), 1.0):
                    # At upper bound: perturb downward instead so Jacobian stays non-zero
                    m2[k] = self._bounds(self.aux[k][1], float(m[k] - dm))
                dm_actual = float(m2[k] - m[k])
                stt2, g2 = run(m2, trial=True)
                if stt2 is None:
                    m2[k] = self._bounds(self.aux[k][1], float(m[k] - dm))
                    dm_actual = float(m2[k] - m[k])
                    stt2, g2 = run(m2, trial=True)
                J[:, k] = ((g2 - g) / dm_actual) if (stt2 is not None and abs(dm_actual) > 1e-15) else 0.0
            try:
                step = np.linalg.solve(J, -g)
            except np.linalg.LinAlgError:
                if n == 1:
                    # 1D scan/bisection fallback when sensitivity near initial point vanishes (e.g. partial-condenser overhead purity)
                    aux_name = self.aux[0][1]
                    side = float(self.UL.sum() + self.WV.sum())
                    lo = 1e-3 * self.Ftot if aux_name == "distillate_rate" else (0.05 if aux_name in ("reflux_ratio", "boilup_ratio") else 1e3)
                    hi = 0.95 * max(self.Ftot - side, 1e-9) if aux_name == "distillate_rate" else (80.0 if aux_name in ("reflux_ratio", "boilup_ratio") else max(abs(m[0]) * 10.0, 1e6))
                    samples = []
                    for pt in np.geomspace(lo, hi, 12):
                        s_pt, g_pt = run(np.array([pt]), trial=True)
                        if s_pt is not None:
                            samples.append((float(pt), s_pt, float(g_pt[0])))
                    if samples:
                        samples.sort(key=lambda x: abs(x[2]))
                        m, st, g = np.array([samples[0][0]]), samples[0][1], np.array([samples[0][2]])
                        # If sign change exists among bracket pairs, refine with brentq
                        for (x1, _, y1), (x2, _, y2) in zip(samples, samples[1:]):
                            if y1 * y2 < 0:
                                from scipy.optimize import brentq
                                try:
                                    m_root = float(brentq(lambda val: float(run(np.array([val]), trial=True)[1][0]), min(x1, x2), max(x1, x2), xtol=1e-7, maxiter=40))
                                    st_r, g_r = run(np.array([m_root]))
                                    m, st, g = np.array([m_root]), st_r, g_r
                                except Exception:
                                    pass
                                break
                        continue
                raise ColumnError(f"{self.label}: the specifications cannot be met (the sensitivity of the specification to the adjusted flow is zero)")
            lam = 1.0
            best = None
            for _ in range(8):
                mt = np.array([self._bounds(aux, float(v)) for (s, aux), v in zip(self.aux, m + lam * step)])
                stt, gt = run(mt, trial=True)
                if stt is not None and float(np.max(np.abs(gt))) < float(np.max(np.abs(g))):
                    best = (mt, stt, gt)
                    break
                lam *= 0.5
            if best is None:
                break
            m, st, g = best
        if strict and float(np.max(np.abs(g))) > 1e-7:
            names = ", ".join(f"{s.kind} = {s.value:g} (off by {gi:+.3g})" for (s, _), gi in zip(self.aux, g))
            raise ColumnError(f"{self.label}: could not meet {names}; the specification may be unattainable with this number of stages, feed stage or pressure")
        return st, m

    # -- main -----------------------------------------------------------------
    def solve(self) -> ColumnResult:
        N, C = self.N, self.C
        T = self._initial_profile()
        is_absorber = self.cfg.condenser == "none" and not self.cfg.reboiler
        if is_absorber:
            try:
                fl = self.pp.flash_tp(float(np.mean(T)), float(np.mean(self.P)), self.zbar)
                x = np.tile(fl.x if fl.VF < 1.0 else self.zbar, (N, 1))
                y = np.tile(fl.y if fl.VF > 0.0 else self.zbar, (N, 1))
            except FlashError:
                x = np.tile(self.zbar, (N, 1))
                y = x.copy()
        else:
            x = np.tile(self.zbar, (N, 1))
            y = x.copy()
        ys = y.copy()
        try:
            a, K, ys, h, H = self._anchor(T, x, y, ys)
        except FlashError as e:
            raise ColumnError(f"{self.label}: property calculation failed at the starting profile: {e}") from e
        m = None
        prevT = T.copy()
        residual = float("inf")
        converged = False
        st = None
        for outer in range(1, self.max_outer + 1):
            self.check()
            try:
                self._cmo = (outer <= 3) and not is_absorber  # constant molar overflow while the temperatures and compositions settle
                st, m = self._solve_specs(a, T, x, m, strict=outer > 3)
            except FlashError as e:
                raise ColumnError(f"{self.label}: property calculation failed: {e}") from e
            T_new, x_new = st["T"], st["x"]
            sv = st["vee"].sum(axis=1)
            y_new = np.where(sv[:, None] > 0, st["vee"] / np.maximum(sv[:, None], 1e-300), ys)
            try:
                a_new, K, ys, h, H = self._anchor(T_new, x_new, y_new, ys)
            except FlashError as e:
                raise ColumnError(f"{self.label}: property calculation failed at iteration {outer}: {e}") from e
            # rigorous residuals at the inner solution
            r_bub = float(np.max(np.abs(np.sum(K * x_new, axis=1) - 1.0)))
            L, V = st["L"], st["V"]
            Rs = self._energy_residuals(st, h, H, a_new)
            scale = float(np.sum(V * np.abs(H - h)) + np.sum(np.abs(self.FH)) * 1e-3 + 1.0)
            r_en = float(np.max(np.abs(Rs[1:-1])) / scale) if N > 2 else 0.0
            dT = float(np.max(np.abs(T_new - prevT)))
            residual = max(r_bub, r_en)
            self.on_iteration(outer, residual, dT)
            T, x, y = T_new, x_new, y_new
            prevT = T.copy()
            a = a_new
            # Rate-based M&HT option: update inner stage efficiencies once temperature profile settles
            if self.cfg.model_type == "rate_based" and 2 <= outer <= 5 and N > 2:
                from . import stream_props
                comp_ids = [cmp.id for cmp in self.pp.components]
                start_j = 1 if self.cfg.condenser != "none" else 0
                end_j = N - 1 if self.cfg.reboiler else N
                intl = self.cfg.internals or ColumnInternals()
                for j in range(start_j, end_j):
                    tp = stream_props.transport_props(comp_ids, x[j], float(T[j]), float(self.P[j]))
                    mu_cp = max((tp.get("mu_l") or 0.0005) * 1000.0, 0.05)
                    k_sorted = sorted((float(kv) for kv in K[j] if kv > 0), reverse=True)
                    alpha_eff = (k_sorted[0] / max(k_sorted[-1], 1e-6)) if len(k_sorted) >= 2 else 1.5
                    alpha_eff = min(max(alpha_eff, 1.05), 10.0)
                    if "packing" in intl.internals_type:
                        e_stage = 1.0 - float(np.exp(-intl.tray_spacing / max(intl.hetp, 0.05)))
                    else:
                        # O'Connell tray efficiency correlation: E_0 = 0.492 * (mu_cP * alpha)^(-0.245)
                        e_stage = 0.492 * ((mu_cp * alpha_eff) ** -0.245)
                    self.eff[j] = min(max(float(e_stage), 0.15), 0.98)
            if residual < self.tol and dT < 1e-6 and outer > 3:
                converged = True
                break
        if not converged:
            self.messages.append(f"{self.label}: the outer loop reached {self.max_outer} iterations with residual {residual:.3g}")
        return self._finish(st, T, x, y, ys, h, H, a, outer, residual, converged)

    def _energy_residuals(self, st: dict, h: np.ndarray, H: np.ndarray, a: _Anchor) -> np.ndarray:
        N, c = self.N, self.cfg
        L, V, D = st["L"], st["V"], st["D"]
        total = c.condenser == "total"
        pa_ret = self._pa_return(a, st["T"], h)
        R = np.zeros(N)
        for j in range(N):
            r = self.FH[j] + pa_ret[j] - L[j] * h[j] - V[j] * H[j]
            if j >= 1:
                ul = D if (j - 1 == 0 and total) else self.UL[j - 1]
                r += (L[j - 1] - ul) * h[j - 1]
            if j <= N - 2:
                r += (V[j + 1] - self.WV[j + 1]) * H[j + 1]
            if j == 0 and c.condenser != "none":
                r -= st["Qc"]
            if j == N - 1 and c.reboiler:
                r += st["Qr"]
            R[j] = r
        return R

    def _finish(self, st: dict, T, x, y, ys, h, H, a: _Anchor, iterations: int, residual: float, converged: bool) -> ColumnResult:
        N, C, c = self.N, self.C, self.cfg
        L, V, D = st["L"], st["V"], st["D"]
        ell, vee = st["ell"], st["vee"]
        total = c.condenser == "total"
        # duties from the rigorous balances of the end stages
        Rs = self._energy_residuals(st, h, H, a)
        Qc = st["Qc"]
        Qr = st["Qr"]
        if c.condenser != "none":
            Qc = st["Qc"] + Rs[0]
        if c.reboiler:
            Qr = st["Qr"] - Rs[N - 1]
        MWl = x @ self.pp.MW
        MWv = y @ self.pp.MW
        products: list[Product] = []
        top_n = ell[0] * (D / max(L[0], 1e-300)) if total else vee[0]
        if c.condenser == "none":
            products.append(Product("overhead", 0, "vapour", vee[0].copy(), float(T[0]), float(self.P[0])))
        else:
            products.append(Product("overhead", 0, "liquid" if total else "vapour", top_n.copy(), float(T[0]), float(self.P[0])))
        products.append(Product("bottoms", N - 1, "liquid", ell[N - 1].copy(), float(T[N - 1]), float(self.P[N - 1])))
        for k, d in enumerate(c.draws):
            n = ell[d.stage] * (d.rate / max(L[d.stage], 1e-300)) if d.phase == "liquid" else vee[d.stage] * (d.rate / max(V[d.stage], 1e-300))
            products.append(Product(f"side:{k}", d.stage, d.phase, n, float(T[d.stage]), float(self.P[d.stage])))
        feed_total = self.f.sum(axis=0)
        out_total = sum((p.n for p in products), np.zeros(C))
        material_error = float(np.max(np.abs(out_total - feed_total)) / max(self.Ftot, 1e-300))
        pa_duties = [float(p.duty) if p.duty is not None else float(p.rate * (h[p.src] - self.pa_h[k])) for k, p in enumerate(c.pumparounds)]
        # energy: sum of feed enthalpy + heat in = sum of product enthalpy (rigorous, at product states)
        H_out = 0.0
        for p in products:
            tot = float(p.n.sum())
            if tot <= 0:
                continue
            z = p.n / tot
            _, hh, _ = self.pp.phase_props("l" if p.phase == "liquid" else "g", p.T, p.P, np.maximum(z, 1e-16))
            H_out += tot * hh
        H_in = float(self.FH.sum()) - Qc + Qr - sum(pa_duties)
        energy_error = abs(H_in - H_out) / max(abs(H_out), abs(H_in), 1.0e3)
        spec_errors = [(s.kind, self._measure(s, st)) for s, _ in self.aux]
        refl = None
        if c.condenser == "total" and D > 1e-14:
            refl = float((L[0] - D) / D)
        elif c.condenser == "partial" and V[0] > 1e-14:
            refl = float(L[0] / V[0])
        boil = float(V[N - 1] / L[N - 1]) if c.reboiler and L[N - 1] > 1e-14 else None

        # Hydraulics (Souders-Brown % Flooding, stage pressure drop, downcomer backup)
        flood_pct = None
        dp_stage = None
        dc_pct = None
        if c.internals is not None or c.model_type == "rate_based":
            from . import stream_props
            intl = c.internals or ColumnInternals()
            comp_ids = [cmp.id for cmp in self.pp.components]
            area_col = 0.25 * float(np.pi) * (intl.diameter ** 2)
            dc_frac = 0.0 if "packing" in intl.internals_type else 0.12
            a_net = max(area_col * (1.0 - dc_frac), 1e-4)
            flood_pct = np.zeros(N)
            dp_stage = np.zeros(N)
            dc_pct = np.zeros(N)
            for j in range(N):
                rho_l = max(float(self._rho_l[j]), 50.0)
                rho_v = max(float(self._rho_v[j]), 0.1)
                if rho_l <= rho_v * 1.01:
                    continue
                tp = stream_props.transport_props(comp_ids, x[j], float(T[j]), float(self.P[j]))
                sigma = max(float(tp.get("sigma") or 0.02), 1e-3)
                lm = max(float(L[j]) * float(MWl[j]) / 1000.0, 0.0)
                vm = max(float(V[j]) * float(MWv[j]) / 1000.0, 0.0)
                q_l = lm / rho_l
                q_v = vm / rho_v
                flv = (lm / max(vm, 1e-9)) * ((rho_v / rho_l) ** 0.5) if vm > 1e-9 else 0.1
                flv = min(max(flv, 0.01), 1.5)
                # Fair Souders-Brown C_sb (m/s) correlation wrt tray spacing & Flv
                ts = max(intl.tray_spacing, 0.15)
                c_sb = (0.045 + 0.095 * ts) * (max(1.0 - 0.38 * float(np.log10(max(flv / 0.1, 0.1))), 0.2))
                if "packing" in intl.internals_type:
                    c_sb *= 1.25
                c_sb *= ((sigma / 0.02) ** 0.2) * intl.system_factor
                v_flood = max(c_sb * (((rho_l - rho_v) / rho_v) ** 0.5), 1e-4)
                u_v = q_v / a_net
                flood_pct[j] = min(max(100.0 * u_v / v_flood, 0.0), 300.0)
                # Wet + dry stage pressure drop (Pa) & downcomer backup (%)
                dp_dry = 0.5 * rho_v * (u_v / 0.12) ** 2 * 0.05 if "packing" not in intl.internals_type else 350.0 * (flood_pct[j] / 80.0) ** 1.8
                h_crest = 0.665 * ((q_l / max(intl.diameter * 0.75 * intl.pass_count, 0.05)) ** (2.0 / 3.0))
                h_liq = intl.weir_height + h_crest
                dp_stage[j] = dp_dry + 0.5 * rho_l * 9.81 * h_liq
                h_dc = h_liq + (dp_stage[j] / (rho_l * 9.81)) * 1.5
                dc_pct[j] = min(max(100.0 * h_dc / (ts + intl.weir_height), 0.0), 300.0)

        # Evaluate passive check-only monitor specs
        mon_warns: list[str] = []
        for ms in c.monitors:
            diff = self._measure(ms, st)
            meas_val = ms.value + diff
            ok = (diff >= -1e-6) if ms.op == ">" else ((diff <= 1e-6) if ms.op == "<" else (abs(diff) <= 1e-3 * max(1.0, abs(ms.value))))
            if not ok:
                comp_txt = f" ({self.pp.components[ms.comp].id})" if ms.comp is not None else ""
                mon_warns.append(f"Monitor {ms.kind}{comp_txt} failed: got {meas_val:.4g}, expected {ms.op} {ms.value:.4g}")

        return ColumnResult(
            converged=converged, iterations=iterations, residual=residual, messages=list(self.messages), T=T.copy(), P=self.P.copy(),
            L=L.copy(), V=V.copy(), x=x.copy(), y=y.copy(), ell=ell.copy(), vee=vee.copy(), h=h.copy(), H=H.copy(),
            rho_l=self._rho_l.copy(), rho_v=self._rho_v.copy(), mw_l=MWl, mw_v=MWv, Qc=float(Qc), Qr=float(Qr),
            products=products, reflux_ratio=refl, boilup_ratio=boil, material_error=material_error, energy_error=float(energy_error),
            spec_errors=spec_errors, efficiency=self.eff.copy(), pa_duties=pa_duties,
            flooding_pct=flood_pct, stage_dp_Pa=dp_stage, downcomer_backup_pct=dc_pct, monitor_warnings=mon_warns,
        )
