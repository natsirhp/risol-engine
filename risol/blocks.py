"""Unit-operation solvers for E1: source, sink, mixer, splitter, heater, cooler, pump, valve, flash drum, recycle.

Every solver gets the block, its inlet states and its outlet streams (in the order the flowsheet resolved:
for a flash drum ``[vapour, liquid]``) and returns an ``Outcome``. A solver never raises for a problem with the
user's data: it returns ``status = "failed"`` and messages, so a failure stays inside its block (spec §10.8).

Sources of the models (SimData SD-6 registry, ``catalog/unitops.yaml`` SD-2):

* mixer: adiabatic mixing, ``sum(n_i H_i) = n H_out``, outlet pressure = lowest inlet pressure minus the drop.
* splitter: all outlets share T, P and composition; flows are split by the given fractions (one may be left out).
* heater / cooler: single-sided duty exchanger, one of outlet T, duty, vapour fraction; energy balance
  ``Q = n (H_out - H_in)`` (Q > 0 adds heat to the process fluid).
* two-sided heat exchanger: counter-current, energy balance on both sides, composite-curve check, UA by integration of dQ / dT.
* pump: incompressible hydraulic work ``W = m dP / (rho eta)`` (liquid density from PR + Peneloux), the whole
  shaft power ends up in the fluid: ``H_out = H_in + W``. Pump, rotating-equipment efficiency definition
  from any process-engineering text (e.g. Perry's Chemical Engineers' Handbook, section on pumps).
* compressor: gas compression to a given outlet pressure (or pressure ratio). Isentropic efficiency: the ideal outlet is the
  PS flash at the inlet entropy, ``W = n (H_s - H_in) / eta_s``, ``H_out = H_in + W`` (any thermodynamics text, e.g. Smith, Van Ness
  & Abbott, "Introduction to Chemical Engineering Thermodynamics", ch. 7). Polytropic efficiency: the path is integrated in
  small isentropic steps of equal pressure ratio, each step's actual enthalpy rise being ``dH_s / eta_p`` (``dH = v dP / eta_p``,
  Schultz, J. M., "The polytropic analysis of centrifugal compressors", J. Eng. Power 84 (1962) 69-82); the isentropic efficiency
  that results is reported.
* valve: isenthalpic expansion (Joule-Thomson) to the outlet pressure.
* flash drum: PH flash at the outlet pressure with duty 0 (adiabatic) unless a duty, outlet temperature or
  vapour fraction is given; vapour and liquid leave at the drum T and P.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .contract import Block, BlockResult, Stream
from .thermo_pkg import FlashError, FlashState, PropertyPackage

ZERO_FLOW = 1e-12  # mol/s


@dataclass
class StreamState:
    n: np.ndarray  # component molar flows, mol/s
    T: float
    P: float
    fl: FlashState | None  # None for a zero-flow stream

    @property
    def total(self) -> float:
        return float(self.n.sum())

    @property
    def z(self) -> np.ndarray:
        return self.n / self.n.sum()

    @property
    def H_flow(self) -> float:
        """Enthalpy flow, W (relative to the ideal gas at 298.15 K)."""
        return self.total * self.fl.H if self.fl is not None else 0.0

    @property
    def empty(self) -> bool:
        return self.total <= ZERO_FLOW


@dataclass
class Outcome:
    outlets: list[StreamState]
    result: BlockResult
    warnings: list[tuple[str, str, dict]] = field(default_factory=list)  # (code, property or full message, extras; extras["full"] = it is the message)


class Ctx:
    """What a unit-operation solver needs: the property package and helpers to build stream states."""

    def __init__(self, pp: PropertyPackage, comp_ids: list[str], reaction_sets: dict | None = None):
        self.pp = pp
        self.comp_ids = comp_ids
        self.N = len(comp_ids)
        self.flash_count = 0
        self.reaction_sets: dict = dict(reaction_sets or {})

    def zero(self, T: float = 298.15, P: float = 101325.0) -> StreamState:
        return StreamState(np.zeros(self.N), T, P, None)

    def stream(self, n: np.ndarray, T: float, P: float) -> StreamState:
        if float(np.sum(n)) <= ZERO_FLOW:
            return self.zero(T, P)
        self.flash_count += 1
        return StreamState(np.array(n, dtype=float), T, P, self.pp.flash_tp(T, P, n))

    def stream_ph(self, n: np.ndarray, P: float, H_flow: float, T_guess: float) -> StreamState:
        tot = float(np.sum(n))
        if tot <= ZERO_FLOW:
            return self.zero(T_guess, P)
        self.flash_count += 1
        fl = self.pp.flash_ph(P, H_flow / tot, n, T_guess)
        return StreamState(np.array(n, dtype=float), fl.T, P, fl)

    def stream_pvf(self, n: np.ndarray, P: float, vf: float) -> StreamState:
        tot = float(np.sum(n))
        if tot <= ZERO_FLOW:
            return self.zero(298.15, P)
        self.flash_count += 1
        fl = self.pp.flash_pvf(P, vf, n)
        return StreamState(np.array(n, dtype=float), fl.T, P, fl)

    def phase_stream(self, n: np.ndarray, T: float, P: float, z: np.ndarray, phase: str) -> StreamState:
        """A single-phase outlet of a flash (its own composition, already at equilibrium)."""
        if float(np.sum(n)) <= ZERO_FLOW:
            return self.zero(T, P)
        fl = self.pp._state_phases(T, P, z, 1.0 if phase == "vapour" else 0.0, z, z)
        return StreamState(np.array(n, dtype=float), T, P, fl)


def failed(block: Block, *messages: str, outlets: int = 0, ctx: Ctx | None = None, code: str = "W-MISSPEC") -> Outcome:
    r = BlockResult(block.id, status="failed", messages=list(messages))
    return Outcome([ctx.zero() if ctx else None for _ in range(outlets)], r, [(code, m, {"full": True}) for m in messages])  # type: ignore[list-item]


def _pressure_out(block: Block, P_in: float) -> float:
    p_out = block.spec("outlet_pressure")
    if p_out is not None and block.spec("pressure_drop") is None:
        return p_out
    dp = block.spec("pressure_drop") or 0.0
    return P_in - dp


def _combine(ctx: Ctx, ins: list[StreamState]):
    live = [s for s in ins if not s.empty]
    n = sum((s.n for s in live), np.zeros(ctx.N))
    return live, n


# ---------------------------------------------------------------------------
# Source / sink
# ---------------------------------------------------------------------------

def solve_feed_stream(ctx: Ctx, out: Stream, owner: Block | None = None) -> tuple[StreamState | None, list[str], list[tuple[str, str, dict]], str]:
    """Flash a stream specified directly (by a Source block or a free upstream end, D1).

    Returns ``(state_or_none, info_messages, warnings, error_code)``.
    """
    s = out.spec
    comp_ids = ctx.comp_ids
    label = owner.label if owner is not None else f"Stream {out.label}"
    spec_fn = owner.spec if owner is not None else (lambda _k: None)
    T = spec_fn("temperature") if spec_fn("temperature") is not None else s.temperature
    P = spec_fn("pressure") if spec_fn("pressure") is not None else s.pressure
    mol_flow = spec_fn("molar_flow") if spec_fn("molar_flow") is not None else s.molar_flow
    mass_flow = spec_fn("mass_flow") if spec_fn("mass_flow") is not None else s.mass_flow
    vol_flow = spec_fn("std_liquid_vol_flow") if spec_fn("std_liquid_vol_flow") is not None else s.std_liquid_vol_flow
    vf = s.vapour_fraction
    H_spec = s.enthalpy
    S_spec = s.entropy
    msgs: list[str] = []
    warn: list[tuple[str, str, dict]] = []

    flow_specs = [(k, v) for k, v in (("molar_flow", mol_flow), ("mass_flow", mass_flow), ("std_liquid_vol_flow", vol_flow)) if v is not None]
    if s.component_flows:
        if flow_specs:
            names = ", ".join(k for k, _ in flow_specs)
            return None, msgs, [(f"{label} is over-specified: component_flows and {names} are both given", "flow", {})], "W-OVERSPEC"
        missing = [c for c in s.component_flows if c not in comp_ids]
        if missing:
            return None, msgs, [(f"{label}: component_flows names {', '.join(missing)}, which are not in the component list", "composition", {})], "W-MISSPEC"
        raw = np.array([s.component_flows.get(c, 0.0) for c in comp_ids], dtype=float)
        if np.any(raw < 0):
            return None, msgs, [(f"{label}: component_flows contains a negative flow", "flow", {})], "W-MISSPEC"
        if s.basis == "mass":
            n = raw / (ctx.pp.MW / 1000.0)
        elif s.basis == "std_liquid_volume":
            n = raw / ctx.pp.std_liquid_molar_volumes()
        else:
            n = raw
        if float(n.sum()) <= 0:
            return None, msgs, [(f"{label}: component_flows add up to zero", "flow", {})], "W-MISSPEC"
    else:
        if not s.composition:
            if ctx.N == 1:
                frac = np.array([1.0])
            else:
                return None, msgs, [(f"{label}: the stream has no composition", "composition", {})], "W-MISSPEC"
        else:
            missing = [c for c in s.composition if c not in comp_ids]
            if missing:
                return None, msgs, [(f"{label}: composition names {', '.join(missing)}, which are not in the component list", "composition", {})], "W-MISSPEC"
            frac = np.array([s.composition.get(c, 0.0) for c in comp_ids], dtype=float)
        total = float(frac.sum())
        if total <= 0:
            return None, msgs, [(f"{label}: the composition adds up to zero", "composition", {})], "W-MISSPEC"
        if abs(total - 1.0) > 1e-6:
            msgs.append(f"composition added up to {total:.6g}; it was normalised")
        frac = frac / total
        if s.basis == "mass":  # mass fractions -> mole fractions
            mole = frac / ctx.pp.MW
            frac = mole / mole.sum()
        elif s.basis == "std_liquid_volume":  # std liquid volume fractions -> mole fractions (GPA 8173)
            mole = frac / ctx.pp.std_liquid_molar_volumes()
            frac = mole / mole.sum()
        if len(flow_specs) > 1:
            names = " and ".join(k for k, _ in flow_specs)
            return None, msgs, [(f"{label} is over-specified: {names} are both given", "flow", {})], "W-OVERSPEC"
        if not flow_specs:
            return None, msgs, [(f"{label} is under-specified: a flow (molar_flow, mass_flow, or std_liquid_vol_flow) is required", "flow", {})], "W-MISSPEC"
        MWavg = float(np.dot(frac, ctx.pp.MW))  # g/mol
        if mol_flow is not None:
            n_total = mol_flow
        elif mass_flow is not None:
            n_total = mass_flow / (MWavg / 1000.0)
        else:
            Vml_avg = float(np.dot(frac, ctx.pp.std_liquid_molar_volumes()))  # m3/mol
            n_total = vol_flow / Vml_avg
        n = frac * n_total

    given = [(k, v) for k, v in (("temperature", T), ("pressure", P), ("vapour_fraction", vf), ("enthalpy", H_spec), ("entropy", S_spec)) if v is not None]
    if len(given) > 2:
        names = ", ".join(k for k, _ in given)
        return None, msgs, [(f"{label} is over-specified: {names} are all given (only two intensive specs allowed)", "spec", {})], "W-OVERSPEC"
    if len(given) < 2:
        have = ", ".join(k for k, _ in given) or "none"
        return None, msgs, [(f"{label} is under-specified: two intensive specs are required (got {have})", "spec", {})], "W-MISSPEC"
    try:
        if T is not None and P is not None:
            st = ctx.stream(n, T, P)
        elif P is not None and vf is not None:
            st = ctx.stream_pvf(n, P, vf)
        elif T is not None and vf is not None:
            fl = ctx.pp.flash_tvf(T, vf, n)
            st = StreamState(n, T, fl.P, fl)
        elif P is not None and H_spec is not None:
            fl = ctx.pp.flash_ph(P, H_spec, n)
            st = StreamState(n, fl.T, P, fl)
        elif P is not None and S_spec is not None:
            fl = ctx.pp.flash_ps(P, S_spec, n)
            st = StreamState(n, fl.T, P, fl)
        elif T is not None and H_spec is not None:
            fl = ctx.pp.flash_th(T, H_spec, n)
            st = StreamState(n, T, fl.P, fl)
        elif T is not None and S_spec is not None:
            fl = ctx.pp.flash_ts(T, S_spec, n)
            st = StreamState(n, T, fl.P, fl)
        else:
            names = " and ".join(k for k, _ in given)
            return None, msgs, [(f"{label} is under-specified: {names} is not a valid flash pair (use TP, PVF, TVF, PH, PS, TH, or TS)", "spec", {})], "W-MISSPEC"
    except FlashError as e:
        return None, msgs, [(f"{label}: {e}", "flash", {})], "E-FLASH"
    return st, msgs, warn, ""


def solve_source(ctx: Ctx, block: Block, out: Stream) -> Outcome:
    st, msgs, err_or_warn, code = solve_feed_stream(ctx, out, owner=block)
    if st is None:
        msg = err_or_warn[0][0] if err_or_warn else f"{block.label}: invalid feed specification"
        return failed(block, msg, outlets=1, ctx=ctx, code=code or "W-MISSPEC")
    return Outcome([st], BlockResult(block.id, messages=msgs), [])


def solve_sink(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    live, n = _combine(ctx, ins)
    r = BlockResult(block.id, extra={"molar_flow_in": float(n.sum())})
    return Outcome([], r)


# ---------------------------------------------------------------------------
# Mixer / splitter / recycle
# ---------------------------------------------------------------------------

def solve_mixer(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    live, n = _combine(ctx, ins)
    if not live:
        return Outcome([ctx.zero()], BlockResult(block.id, messages=["all inlet streams have zero flow"]))
    P = min(s.P for s in live) - (block.spec("pressure_drop") or 0.0)
    if P <= 0:
        return failed(block, f"{block.label}: the pressure drop leaves no outlet pressure", outlets=1, ctx=ctx, code="W-OVERSPEC")
    H = sum(s.H_flow for s in live)
    T0 = float(sum(s.T * s.total for s in live) / n.sum())
    try:
        out = ctx.stream_ph(n, P, H, T0)
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=1, ctx=ctx, code="E-FLASH")
    r = BlockResult(block.id, duty=0.0)
    return Outcome([out], r)


def solve_splitter(ctx: Ctx, block: Block, ins: list[StreamState], outs: list[Stream]) -> Outcome:
    live, n = _combine(ctx, ins)
    k = len(outs)
    if k == 0:
        return failed(block, f"{block.label}: no outlet streams", outlets=0, ctx=ctx, code="W-CONN")
    fractions: list[float | None] = []
    for i, o in enumerate(outs):
        f = None
        for key in (f"split_fraction_{o.src.port}" if o.src and o.src.port else "", f"split_fraction_{i + 1}"):
            if key and block.spec(key) is not None:
                f = block.spec(key)
                break
        if f is None and i == 0 and k == 2:
            f = block.spec("split_fraction")  # one parameter: the fraction to the first outlet
        fractions.append(f)
    known = sum(f for f in fractions if f is not None)
    free = [i for i, f in enumerate(fractions) if f is None]
    if len(free) > 1:
        return failed(block, f"{block.label} is under-specified: give a split fraction for all but one outlet", outlets=k, ctx=ctx)
    if len(free) == 1:
        fractions[free[0]] = 1.0 - known
    elif abs(known - 1.0) > 1e-9:
        return failed(block, f"{block.label} is over-specified: the split fractions add up to {known:.6g}, not 1", outlets=k, ctx=ctx, code="W-OVERSPEC")
    if any(f < -1e-12 or f > 1 + 1e-12 for f in fractions):
        return failed(block, f"{block.label}: a split fraction is outside 0..1", outlets=k, ctx=ctx, code="W-OVERSPEC")
    if not live:
        return Outcome([ctx.zero() for _ in range(k)], BlockResult(block.id))
    s = live[0]
    P = s.P - (block.spec("pressure_drop") or 0.0)
    try:
        # same T (or, with a pressure drop, the same enthalpy), P and composition on every outlet
        if block.spec("pressure_drop"):
            base = ctx.stream_ph(n, P, s.H_flow, s.T)
        else:
            base = s
        outs_state = []
        for f in fractions:
            ni = n * max(f, 0.0)
            outs_state.append(ctx.stream(ni, base.T, P) if ni.sum() > ZERO_FLOW else ctx.zero(base.T, P))
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=k, ctx=ctx, code="E-FLASH")
    return Outcome(outs_state, BlockResult(block.id, duty=0.0))


def solve_recycle(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    live, n = _combine(ctx, ins)
    out = live[0] if live else ctx.zero()
    return Outcome([out], BlockResult(block.id))


# ---------------------------------------------------------------------------
# Heater / cooler
# ---------------------------------------------------------------------------

def solve_heater(ctx: Ctx, block: Block, ins: list[StreamState], cooler: bool = False) -> Outcome:
    live, n = _combine(ctx, ins)
    if not live:
        return Outcome([ctx.zero()], BlockResult(block.id, duty=0.0, messages=["zero flow"]))
    s = live[0]
    P = _pressure_out(block, s.P)
    if P <= 0:
        return failed(block, f"{block.label}: the pressure drop is larger than the inlet pressure", outlets=1, ctx=ctx, code="W-OVERSPEC")
    T_out = block.spec("outlet_temperature")
    duty = block.spec("duty")
    vf = block.spec("vapour_fraction", "outlet_vapour_fraction", "vapor_fraction")
    heat_added = None
    if duty is not None:
        heat_added = -abs(duty) if cooler and duty > 0 else duty  # a cooler's duty is the heat removed
    given = [x for x in (T_out, heat_added, vf) if x is not None]
    if len(given) != 1:
        return failed(block, f"{block.label} is {'over' if given else 'under'}-specified: exactly one of outlet temperature, duty and vapour fraction", outlets=1, ctx=ctx, code="W-OVERSPEC" if given else "W-MISSPEC")
    try:
        if T_out is not None:
            out = ctx.stream(n, T_out, P)
            q = out.H_flow - s.H_flow
        elif heat_added is not None:
            out = ctx.stream_ph(n, P, s.H_flow + heat_added, s.T)
            q = heat_added
        else:
            out = ctx.stream_pvf(n, P, vf)
            q = out.H_flow - s.H_flow
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=1, ctx=ctx, code="E-FLASH")
    r = BlockResult(block.id, duty=q, extra={"outlet_temperature": out.T})
    return Outcome([out], r)


# ---------------------------------------------------------------------------
# Two-sided heat exchanger (the lean / rich exchanger of an amine loop, any process-process exchanger)
# ---------------------------------------------------------------------------

def solve_exchanger(ctx: Ctx, block: Block, hot: StreamState, cold: StreamState) -> Outcome:
    """Counter-current exchanger, hot side cooled and cold side heated; outlets ``[hot_out, cold_out]``.

    Exactly one thermal specification (SimData ``heat_exchanger_2side`` rule): cold outlet temperature, duty, approach
    (hot outlet minus cold inlet temperature) or UA. Energy balance on each side, ``Q = n_h (H_h,in - H_h,out) = n_c (H_c,out - H_c,in)``,
    PH flashes with the package (so a side may boil or condense). The temperature profile is checked on the composite curves, at
    equal heat transferred from the cold-inlet end (counter-current): a crossing or a negative temperature difference fails the block.
    UA = integral dQ / (T_hot - T_cold), Simpson's rule on 24 increments of Q; the log-mean temperature difference of the end
    temperatures is reported next to it (it equals the integral when both sides keep constant heat capacities).
    """
    if hot.empty or cold.empty:
        return Outcome([ctx.zero(), ctx.zero()], BlockResult(block.id, duty=0.0, messages=["zero flow on a side"]))
    Ph = hot.P - (block.spec("hot_pressure_drop") or 0.0)
    Pc = cold.P - (block.spec("cold_pressure_drop") or 0.0)
    if Ph <= 0 or Pc <= 0:
        return failed(block, f"{block.label}: a pressure drop is larger than the inlet pressure", outlets=2, ctx=ctx, code="W-OVERSPEC")
    Tc_out, duty, approach, ua = block.spec("cold_outlet_temperature"), block.spec("duty"), block.spec("approach"), block.spec("ua")
    cold_vf = block.spec("cold_vapour_fraction")
    if cold_vf is None:
        cold_vf = block.spec("cold_outlet_vapour_fraction")
    hot_vf = block.spec("hot_vapour_fraction")
    if hot_vf is None:
        hot_vf = block.spec("hot_outlet_vapour_fraction")
    given = [
        k for k, v in (
            ("cold outlet temperature", Tc_out),
            ("duty", duty),
            ("approach", approach),
            ("UA", ua),
            ("cold vapour fraction", cold_vf),
            ("hot vapour fraction", hot_vf),
        ) if v is not None
    ]
    if len(given) != 1:
        return failed(block, f"{block.label} is {'over' if given else 'under'}-specified: exactly one of cold outlet temperature, cold/hot vapour fraction, duty, approach and UA", outlets=2, ctx=ctx,
                      code="W-OVERSPEC" if given else "W-MISSPEC")
    if (cold_vf is not None and not 0.0 <= cold_vf <= 1.0) or (hot_vf is not None and not 0.0 <= hot_vf <= 1.0):
        return failed(block, f"{block.label}: outlet vapour fraction must be in [0, 1]", outlets=2, ctx=ctx, code="W-OVERSPEC")
    if hot.T <= cold.T:
        return failed(block, f"{block.label}: the hot inlet ({hot.T:.2f} K) is not hotter than the cold inlet ({cold.T:.2f} K)", outlets=2, ctx=ctx, code="W-OVERSPEC")
    nh, nc = hot.total, cold.total
    Hh_in, Hc_in = hot.H_flow, cold.H_flow
    cache: dict = {}

    def side_T(side: str, H_flow: float) -> float:
        n, P, T0 = (hot.n, Ph, hot.T) if side == "h" else (cold.n, Pc, cold.T)
        return ctx.pp.flash_ph(P, H_flow / float(n.sum()), n, T0).T

    def H_at(side: str, T: float) -> float:
        n, P = (hot.n, Ph) if side == "h" else (cold.n, Pc)
        return float(n.sum()) * ctx.pp.flash_tp(T, P, n).H

    try:
        Q_max = min(Hh_in - H_at("h", cold.T), H_at("c", hot.T) - Hc_in)  # either side reaches the other inlet temperature
        if Q_max <= 0:
            return failed(block, f"{block.label}: no heat can flow between these streams (the hot side cannot be cooled to the cold inlet temperature)", outlets=2, ctx=ctx, code="W-OVERSPEC")

        def curves(Q: float, N: int = 24):
            """(temperature difference at N+1 points, hot outlet T, cold outlet T) from the cold-inlet end (q = 0) to the hot-inlet end (q = Q)."""
            Hh_out = Hh_in - Q
            dT = []
            for i in range(N + 1):
                q = Q * i / N
                dT.append(side_T("h", Hh_out + q) - side_T("c", Hc_in + q))
            return dT

        def UA_of(Q: float, N: int = 24) -> float:
            dT = curves(Q, N)
            if min(dT) <= 0:
                return float("inf")
            f = [1.0 / d for d in dT]
            h = Q / N
            return h / 3.0 * (f[0] + f[-1] + 4.0 * sum(f[1:-1:2]) + 2.0 * sum(f[2:-1:2]))

        if Tc_out is not None:
            Q = H_at("c", Tc_out) - Hc_in
        elif cold_vf is not None:
            Q = float(cold.n.sum()) * ctx.pp.flash_pvf(Pc, cold_vf, cold.n).H - Hc_in
        elif hot_vf is not None:
            Q = Hh_in - float(hot.n.sum()) * ctx.pp.flash_pvf(Ph, hot_vf, hot.n).H
        elif duty is not None:
            Q = duty
        elif approach is not None:
            Q = Hh_in - H_at("h", cold.T + approach)
        else:
            from scipy.optimize import brentq

            hi = Q_max * (1.0 - 1e-6)
            if UA_of(hi) <= ua:
                return failed(block, f"{block.label}: UA = {ua:.4g} W/K cannot be reached; the temperature profile pinches before (largest UA found {UA_of(hi):.4g} W/K)", outlets=2, ctx=ctx, code="W-OVERSPEC")
            Q = brentq(lambda q: UA_of(q) - ua, 1e-9 * Q_max, hi, xtol=1e-6, rtol=1e-12, maxiter=100)
        if Q <= 0:
            return failed(block, f"{block.label}: the specification asks for heat to flow from cold to hot (duty {Q:.4g} W)", outlets=2, ctx=ctx, code="W-OVERSPEC")
        hot_out = ctx.stream_ph(hot.n, Ph, Hh_in - Q, hot.T)
        cold_out = ctx.stream_ph(cold.n, Pc, Hc_in + Q, cold.T)
        dT = curves(Q)
        UA = UA_of(Q) if min(dT) > 0 else float("nan")
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=2, ctx=ctx, code="E-FLASH")
    if min(dT) < -1e-9:
        return failed(block, f"{block.label}: temperature cross. The hot side is colder than the cold side by {-min(dT):.2f} K somewhere inside the exchanger at a duty of {Q/1000:.1f} kW "
                      f"(the most heat these streams can exchange counter-currently is below {Q_max/1000:.1f} kW)", outlets=2, ctx=ctx, code="W-OVERSPEC")
    d1, d2 = hot.T - cold_out.T, hot_out.T - cold.T
    lmtd = (d1 - d2) / math.log(d1 / d2) if d1 > 0 and d2 > 0 and abs(d1 - d2) > 1e-9 * max(d1, d2) else (d1 if d1 > 0 else float("nan"))
    r = BlockResult(block.id, duty=Q, extra={
        "hot_outlet_temperature": hot_out.T, "cold_outlet_temperature": cold_out.T, "hot_duty": -Q, "cold_duty": Q,
        "ua": UA, "lmtd": lmtd, "min_approach": float(min(dT)), "approach": hot_out.T - cold.T,
    })
    return Outcome([hot_out, cold_out], r)


# ---------------------------------------------------------------------------
# Pump
# ---------------------------------------------------------------------------

def solve_pump(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    live, n = _combine(ctx, ins)
    if not live:
        return Outcome([ctx.zero()], BlockResult(block.id, power=0.0, messages=["zero flow"]))
    s = live[0]
    eta_p = block.param("efficiency")
    msgs: list[str] = []
    eta = eta_p.value if eta_p is not None and eta_p.value is not None else 0.75
    if eta_p is None or eta_p.value is None:
        msgs.append("no efficiency given: the catalogue default 0.75 was used")
    if not 0.0 < eta <= 1.0:
        return failed(block, f"{block.label}: the efficiency must be between 0 and 1 (given {eta})", outlets=1, ctx=ctx, code="W-OVERSPEC")
    warn: list[tuple[str, str, dict]] = []
    fl = s.fl
    if fl.VF > 1e-9 or fl.rho_liquid is None:
        warn.append(("W-TWOPHASE", "vapour fraction", {"value": f"{fl.VF:.3g}"}))
        msgs.append(f"the inlet is not a single liquid (vapour fraction {fl.VF:.3g}); the incompressible pump model is approximate")
    rho = fl.rho_liquid if fl.rho_liquid is not None else fl.rho_vapour
    m_dot = s.total * fl.MW / 1000.0  # kg/s
    q_dot = m_dot / rho  # m3/s
    p_out = block.spec("outlet_pressure")
    dp = block.spec("pressure_rise", "delta_pressure")
    ratio = block.spec("pressure_ratio")
    power = block.spec("power")
    given = [x for x in (p_out, dp, ratio, power) if x is not None]
    if len(given) != 1:
        return failed(block, f"{block.label} is {'over' if given else 'under'}-specified: exactly one of outlet pressure, pressure rise, pressure ratio and power", outlets=1, ctx=ctx, code="W-OVERSPEC" if given else "W-MISSPEC")
    if p_out is not None:
        P = p_out
    elif dp is not None:
        P = s.P + dp
    elif ratio is not None:
        P = s.P * ratio
    else:
        P = s.P + power * eta / q_dot
    if P < s.P - 1e-6:
        return failed(block, f"{block.label}: the outlet pressure {P:.0f} Pa is below the inlet pressure {s.P:.0f} Pa (a pump cannot lower pressure)", outlets=1, ctx=ctx, code="W-OVERSPEC")
    shaft = q_dot * (P - s.P) / eta  # W
    try:
        out = ctx.stream_ph(n, P, s.H_flow + shaft, s.T)
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=1, ctx=ctx, code="E-FLASH")
    r = BlockResult(block.id, power=shaft, extra={"hydraulic_power": q_dot * (P - s.P), "efficiency": eta, "outlet_temperature": out.T}, messages=msgs)
    return Outcome([out], r, warn)


# ---------------------------------------------------------------------------
# Valve
# ---------------------------------------------------------------------------

def solve_valve(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    live, n = _combine(ctx, ins)
    if not live:
        return Outcome([ctx.zero()], BlockResult(block.id, messages=["zero flow"]))
    s = live[0]
    p_out, dp = block.spec("outlet_pressure"), block.spec("pressure_drop")
    given = [x for x in (p_out, dp) if x is not None]
    if len(given) != 1:
        if not given and (block.spec("cv") is not None or block.spec("opening") is not None):
            return failed(block, f"{block.label}: valve sizing from Cv or opening is not implemented in E1; give an outlet pressure or a pressure drop", outlets=1, ctx=ctx, code="E-NOTIMPL")
        return failed(block, f"{block.label} is {'over' if given else 'under'}-specified: exactly one of outlet pressure and pressure drop", outlets=1, ctx=ctx, code="W-OVERSPEC" if given else "W-MISSPEC")
    P = p_out if p_out is not None else s.P - dp
    if P <= 0 or P > s.P + 1e-6:
        return failed(block, f"{block.label}: the outlet pressure {P:.0f} Pa must be between 0 and the inlet pressure {s.P:.0f} Pa", outlets=1, ctx=ctx, code="W-OVERSPEC")
    try:
        out = ctx.stream_ph(n, P, s.H_flow, s.T)  # isenthalpic
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=1, ctx=ctx, code="E-FLASH")
    warn: list[tuple[str, str, dict]] = []
    msgs: list[str] = []
    if out.fl is not None and s.fl is not None and s.fl.VF < 1e-9 and out.fl.VF > 1e-6:
        msgs.append(f"flashing across the valve: vapour fraction {out.fl.VF:.3g} at the outlet")
    return Outcome([out], BlockResult(block.id, messages=msgs, extra={"outlet_temperature": out.T}), warn)


# ---------------------------------------------------------------------------
# Flash drum
# ---------------------------------------------------------------------------

def solve_flash(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    """Outlets are ``[vapour, liquid]``."""
    live, n = _combine(ctx, ins)
    if not live:
        return Outcome([ctx.zero(), ctx.zero()], BlockResult(block.id, duty=0.0, messages=["zero flow"]))
    H_in = sum(s.H_flow for s in live)
    P_in = min(s.P for s in live)
    P = block.spec("pressure", "outlet_pressure")
    if P is None:
        dp = block.spec("pressure_drop")
        if dp is None and block.unit_op in ("separator_2phase_vertical", "separator_2phase_horizontal"):
            dp = 0.0
        P = P_in - dp if dp is not None else None
    if P is None:
        return failed(block, f"{block.label} is under-specified: an outlet pressure or a pressure drop is required", outlets=2, ctx=ctx)
    if P <= 0:
        return failed(block, f"{block.label}: the outlet pressure is not positive", outlets=2, ctx=ctx, code="W-OVERSPEC")
    T_spec = block.spec("temperature", "outlet_temperature")
    duty = block.spec("duty")
    vf = block.spec("vapour_fraction", "vapor_fraction")
    thermal = [x for x in (T_spec, duty, vf) if x is not None]
    if len(thermal) > 1:
        return failed(block, f"{block.label} is over-specified: only one of temperature, duty and vapour fraction can be given", outlets=2, ctx=ctx, code="W-OVERSPEC")
    msgs: list[str] = []
    T0 = float(sum(s.T * s.total for s in live) / n.sum())
    try:
        if T_spec is not None:
            st = ctx.stream(n, T_spec, P)
        elif vf is not None:
            st = ctx.stream_pvf(n, P, vf)
        else:
            q = duty if duty is not None else 0.0
            if duty is None:
                msgs.append("no thermal specification: the drum is adiabatic (duty 0)")
            st = ctx.stream_ph(n, P, H_in + q, T0)
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=2, ctx=ctx, code="E-FLASH")
    fl = st.fl
    duty_out = st.H_flow - H_in
    n_tot = st.total
    if fl.phases == "two-phase":
        nv, nl = n_tot * fl.VF, n_tot * (1.0 - fl.VF)
        vapour = ctx.phase_stream(nv * fl.y, st.T, P, fl.y, "vapour")
        liquid = ctx.phase_stream(nl * fl.x, st.T, P, fl.x, "liquid")
    elif fl.phases == "vapour":
        vapour, liquid = ctx.phase_stream(n, st.T, P, fl.z, "vapour"), ctx.zero(st.T, P)
        msgs.append("single phase vapour: the liquid outlet has zero flow")
    else:
        vapour, liquid = ctx.zero(st.T, P), ctx.phase_stream(n, st.T, P, fl.z, "liquid")
        msgs.append("single phase liquid: the vapour outlet has zero flow")
    r = BlockResult(block.id, duty=duty_out, messages=msgs, extra={"temperature": st.T, "pressure": P, "vapour_fraction": float(fl.VF)})
    return Outcome([vapour, liquid], r)


# ---------------------------------------------------------------------------
# Compressor
# ---------------------------------------------------------------------------

POLYTROPIC_STEPS = 40


def solve_compressor(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    """Gas compressor. One inlet, one outlet; the shaft power is a result (energy port ``power``).

    Specification: exactly one of outlet pressure and pressure ratio; efficiency is the isentropic one (default 0.75, a
    degree-of-freedom placeholder of the catalogue) unless ``polytropic_efficiency`` is given. Results: shaft power, isentropic
    power (work of the ideal path), discharge temperature, pressure ratio, isentropic head (J/kg), isentropic and polytropic
    efficiency, polytropic head. Failures stay in the block: liquid at the inlet, outlet pressure not above the inlet pressure.
    """
    live, n = _combine(ctx, ins)
    if not live:
        return Outcome([ctx.zero()], BlockResult(block.id, power=0.0, messages=["zero flow"]))
    s = live[0]
    P_in = s.P
    p_out, ratio = block.spec("outlet_pressure"), block.spec("pressure_ratio")
    given = [x for x in (p_out, ratio) if x is not None]
    if len(given) != 1:
        return failed(block, f"{block.label} is {'over' if given else 'under'}-specified: exactly one of outlet pressure and pressure ratio", outlets=1, ctx=ctx,
                      code="W-OVERSPEC" if given else "W-MISSPEC")
    P = p_out if p_out is not None else P_in * ratio
    if P <= P_in * (1.0 + 1e-9):
        return failed(block, f"{block.label}: the outlet pressure {P/1e5:.4g} bar is not above the inlet pressure {P_in/1e5:.4g} bar (a compressor raises pressure; use a valve to lower it)",
                      outlets=1, ctx=ctx, code="W-OVERSPEC")
    eta_p_spec = block.param("polytropic_efficiency")
    eta_s_spec = None
    for key in ("isentropic_efficiency", "efficiency", "adiabatic_efficiency"):
        p_ = block.param(key)
        if p_ is not None and p_.value is not None:
            eta_s_spec = p_.value
            break
    poly = eta_p_spec is not None and eta_p_spec.value is not None and eta_p_spec.specified
    msgs: list[str] = []
    eta = eta_p_spec.value if poly else (eta_s_spec if eta_s_spec is not None else 0.75)
    if not poly and eta_s_spec is None:
        msgs.append("no efficiency given: the catalogue default 0.75 (isentropic) was used")
    if not 0.0 < eta <= 1.0:
        return failed(block, f"{block.label}: the {'polytropic' if poly else 'isentropic'} efficiency must be between 0 and 1 (given {eta})", outlets=1, ctx=ctx, code="W-OVERSPEC")
    fl = s.fl
    if fl.VF < 1.0 - 1e-3:
        return failed(block, f"{block.label}: the inlet is not a gas (vapour fraction {fl.VF:.3g}); a compressor needs a vapour inlet. Put a separator before it or raise the inlet temperature",
                      outlets=1, ctx=ctx, code="W-TWOPHASE")
    warn: list[tuple[str, str, dict]] = []
    total = s.total
    try:
        if not poly:
            ideal = ctx.pp.flash_ps(P, fl.S, n, s.T)
            ctx.flash_count += 1
            w_s = total * (ideal.H - fl.H)  # W, isentropic (ideal) work
            shaft = w_s / eta
            out = ctx.stream_ph(n, P, s.H_flow + shaft, s.T)
            eta_s, eta_poly = eta, None
            head_poly = None
        else:
            # small isentropic steps of equal pressure ratio; each actual step takes dH_s / eta_p
            r = P / P_in
            state_H, state_T, p_k = fl.H, s.T, P_in
            w_s_steps = 0.0
            cur = fl
            for k in range(1, POLYTROPIC_STEPS + 1):
                p_next = P_in * r ** (k / POLYTROPIC_STEPS)
                ideal = ctx.pp.flash_ps(p_next, cur.S, n, state_T)
                dh_s = ideal.H - cur.H
                w_s_steps += dh_s
                state_H = cur.H + dh_s / eta
                cur = ctx.pp.flash_ph(p_next, state_H, n, ideal.T)
                state_T, p_k = cur.T, p_next
                ctx.flash_count += 2
            shaft = total * (cur.H - fl.H)
            out = StreamState(np.array(n, dtype=float), cur.T, P, cur)
            ideal_end = ctx.pp.flash_ps(P, fl.S, n, s.T)
            ctx.flash_count += 1
            w_s = total * (ideal_end.H - fl.H)
            eta_s = w_s / shaft if shaft > 0 else float("nan")
            eta_poly = eta
            head_poly = w_s_steps / (fl.MW / 1000.0)  # sum of v dP over the steps, J/kg
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=1, ctx=ctx, code="E-FLASH")
    m_dot = total * fl.MW / 1000.0  # kg/s
    extra = {
        "isentropic_power": w_s, "outlet_temperature": out.T, "pressure_ratio": P / P_in, "isentropic_efficiency": eta_s,
        "isentropic_head": w_s / m_dot, "efficiency": eta_s,
    }
    if eta_poly is not None:
        extra["polytropic_efficiency"] = eta_poly
        extra["polytropic_head"] = head_poly
    if out.fl is not None and out.fl.VF < 1.0 - 1e-6:
        warn.append(("W-TWOPHASE", "vapour fraction", {"value": f"{out.fl.VF:.3g}"}))
        msgs.append(f"the discharge is not a single vapour (vapour fraction {out.fl.VF:.3g})")
    return Outcome([out], BlockResult(block.id, power=shaft, extra=extra, messages=msgs), warn)


# ---------------------------------------------------------------------------
# R16 Equipment blocks
# ---------------------------------------------------------------------------

_KV_TO_CV = 1.1560992283536566


def _colebrook_f(reynolds: float, rel_roughness: float) -> float:
    if reynolds <= 0:
        raise ValueError("Reynolds must be positive")
    if reynolds < 2300.0:
        return 64.0 / reynolds
    f = 0.02
    for _ in range(60):
        f_new = (-2.0 * math.log10(rel_roughness / 3.7 + 2.51 / (reynolds * math.sqrt(f)))) ** -2
        if abs(f_new - f) < 1e-12:
            return f_new
        f = f_new
    return f


def _stream_rho_mu(ctx: Ctx, st: StreamState) -> tuple[float, float]:
    """Return bulk density (kg/m3) and viscosity (Pa.s) for a StreamState."""
    fl = st.fl
    assert fl is not None
    if fl.VF <= 0.5 and fl.rho_liquid is not None:
        return float(fl.rho_liquid), 3.0e-4
    if fl.rho_vapour is not None:
        return float(fl.rho_vapour), 1.2e-5
    return float(fl.rho_liquid or fl.rho_vapour or 500.0), 1.0e-4


def solve_expander(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    """Gas/vapour expander (turbine). Produces shaft power; outlet pressure below inlet."""
    live, n = _combine(ctx, ins)
    if not live:
        return Outcome([ctx.zero()], BlockResult(block.id, power=0.0, messages=["zero flow"]))
    s = live[0]
    P_in = s.P
    p_out, ratio = block.spec("outlet_pressure"), block.spec("pressure_ratio")
    given = [x for x in (p_out, ratio) if x is not None]
    if len(given) != 1:
        return failed(block, f"{block.label} is {'over' if given else 'under'}-specified: give one of outlet_pressure or pressure_ratio", outlets=1, ctx=ctx,
                      code="W-OVERSPEC" if given else "W-MISSPEC")
    P = p_out if p_out is not None else P_in * ratio
    if P >= P_in * (1.0 - 1e-9) or P <= 0:
        return failed(block, f"{block.label}: outlet pressure {P/1e5:.4g} bar must be positive and below inlet pressure {P_in/1e5:.4g} bar", outlets=1, ctx=ctx, code="W-OVERSPEC")
    eta = None
    for key in ("isentropic_efficiency", "efficiency", "adiabatic_efficiency"):
        p_ = block.param(key)
        if p_ is not None and p_.value is not None:
            eta = p_.value
            break
    msgs: list[str] = []
    if eta is None:
        eta = 0.75
        msgs.append("no efficiency given: default 0.75 (isentropic) used")
    if not 0.0 < eta <= 1.0:
        return failed(block, f"{block.label}: efficiency must be in (0, 1] (given {eta})", outlets=1, ctx=ctx, code="W-OVERSPEC")
    fl = s.fl
    try:
        ideal = ctx.pp.flash_ps(P, fl.S, n, s.T)
        ctx.flash_count += 1
        w_s = s.total * (fl.H - ideal.H)  # positive W produced ideally
        w_act = w_s * eta
        out = ctx.stream_ph(n, P, s.H_flow - w_act, ideal.T)
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=1, ctx=ctx, code="E-FLASH")
    extra = {
        "power_produced": w_act,
        "isentropic_power": w_s,
        "outlet_temperature": out.T,
        "pressure_ratio": P / P_in,
        "isentropic_efficiency": eta,
    }
    return Outcome([out], BlockResult(block.id, power=-w_act, extra=extra, messages=msgs))


def solve_multistage_compressor(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    """Multistage gas compressor with optional interstage cooling."""
    live, n = _combine(ctx, ins)
    if not live:
        return Outcome([ctx.zero()], BlockResult(block.id, power=0.0, duty=0.0, messages=["zero flow"]))
    s = live[0]
    fl = s.fl
    if fl.VF < 1.0 - 1e-3:
        return failed(block, f"{block.label}: inlet is not a gas (VF {fl.VF:.3g})", outlets=1, ctx=ctx, code="W-TWOPHASE")
    stages_v = block.spec("stages")
    stages = int(round(stages_v)) if stages_v is not None else 2
    if stages < 1 or stages > 20:
        return failed(block, f"{block.label}: stages must be 1..20 (got {stages})", outlets=1, ctx=ctx, code="W-OVERSPEC")
    stage_r = block.spec("stage_pressure_ratio")
    p_out = block.spec("outlet_pressure")
    ratio = block.spec("pressure_ratio")
    if stage_r is not None:
        r = stage_r
    elif p_out is not None:
        r = (p_out / s.P) ** (1.0 / stages)
    elif ratio is not None:
        r = ratio ** (1.0 / stages)
    else:
        return failed(block, f"{block.label}: specify stage_pressure_ratio, outlet_pressure, or pressure_ratio", outlets=1, ctx=ctx, code="W-MISSPEC")
    if r <= 1.0 + 1e-9:
        return failed(block, f"{block.label}: stage pressure ratio {r:.4g} must exceed 1", outlets=1, ctx=ctx, code="W-OVERSPEC")
    eta = None
    for key in ("isentropic_efficiency", "efficiency", "adiabatic_efficiency"):
        p_ = block.param(key)
        if p_ is not None and p_.value is not None:
            eta = p_.value
            break
    if eta is None:
        eta = 0.75
    t_ic = block.spec("interstage_temperature")
    dp_ic = block.spec("intercooler_dp") or 0.0
    cur = s
    total_power = 0.0
    ic_duty = 0.0
    try:
        for k in range(stages):
            p_next = cur.P * r
            ideal = ctx.pp.flash_ps(p_next, cur.fl.S, n, cur.T)
            ctx.flash_count += 1
            w_s = cur.total * (ideal.H - cur.fl.H)
            w_k = w_s / eta
            total_power += w_k
            cur = ctx.stream_ph(n, p_next, cur.H_flow + w_k, ideal.T)
            if k < stages - 1 and t_ic is not None and cur.T > t_ic:
                p_cool = max(p_next - dp_ic, 1.0)
                cooled = ctx.stream(n, t_ic, p_cool)
                ic_duty += cur.H_flow - cooled.H_flow
                cur = cooled
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=1, ctx=ctx, code="E-FLASH")
    extra = {
        "stages": stages,
        "stage_pressure_ratio": r,
        "outlet_temperature": cur.T,
        "outlet_pressure": cur.P,
        "total_power": total_power,
        "intercooler_duty": ic_duty,
    }
    return Outcome([cur], BlockResult(block.id, power=total_power, duty=-ic_duty if ic_duty else None, extra=extra))


def solve_air_cooler(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    """Air-cooled heat exchanger: cooler thermal balance + air approach & fan power."""
    out = solve_heater(ctx, block, ins, cooler=True)
    if out.result.status == "failed":
        return out
    t_air = block.spec("air_temperature")
    fan = block.spec("fan_power")
    if t_air is not None and out.outlets:
        out.result.extra["air_temperature"] = t_air
        out.result.extra["approach"] = out.outlets[0].T - t_air
    if fan is not None:
        out.result.power = fan
        out.result.extra["fan_power"] = fan
    return out


def solve_component_splitter(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    """Splits inlet stream by component recovery fractions into outlet_a and outlet_b."""
    live, n = _combine(ctx, ins)
    if not live:
        return Outcome([ctx.zero(), ctx.zero()], BlockResult(block.id, duty=0.0, messages=["zero flow"]))
    s = live[0]
    dp = block.spec("pressure_drop") or 0.0
    P = max(s.P - dp, 1.0)
    rec_val = block.spec("recovery")
    raw_splits = block.config.get("split_fractions")
    frac = np.full(len(n), rec_val if rec_val is not None else 0.5, dtype=float)
    if isinstance(raw_splits, dict):
        for i, cid in enumerate(ctx.comp_ids):
            if cid in raw_splits:
                frac[i] = float(raw_splits[cid])
    if np.any((frac < 0.0) | (frac > 1.0)):
        return failed(block, f"{block.label}: component recovery must be in [0, 1]", outlets=2, ctx=ctx, code="W-OVERSPEC")
    n_a = n * frac
    n_b = n - n_a
    try:
        out_a = ctx.stream(n_a, s.T, P) if float(n_a.sum()) > 1e-12 else ctx.zero(s.T, P)
        out_b = ctx.stream(n_b, s.T, P) if float(n_b.sum()) > 1e-12 else ctx.zero(s.T, P)
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=2, ctx=ctx, code="E-FLASH")
    duty = out_a.H_flow + out_b.H_flow - s.H_flow
    return Outcome([out_a, out_b], BlockResult(block.id, duty=duty, extra={"temperature": s.T, "pressure": P}))


def solve_separator_3phase(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    """Three-phase separator (vapour, light_liquid, heavy_liquid) using rigorous 3-phase VLLE."""
    live, n = _combine(ctx, ins)
    if not live:
        return Outcome([ctx.zero(), ctx.zero(), ctx.zero()], BlockResult(block.id, duty=0.0, messages=["zero flow"]))
    s = live[0]
    dp = block.spec("pressure_drop") or 0.0
    P = max(s.P - dp, 1.0)
    try:
        fl = ctx.pp.flash_tp_vlle(s.T, P, n)
        ctx.flash_count += 1
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=3, ctx=ctx, code="E-FLASH")
    total = float(n.sum())
    n_vap = (total * fl.VF * np.array(fl.y, dtype=float)) if (fl.VF > 1e-12 and fl.y is not None) else np.zeros_like(n)
    if fl.x2 is not None and (fl.LF2 or 0.0) > 1e-12:
        lf2 = float(fl.LF2 or 0.0)
        n_heavy = total * lf2 * np.array(fl.x2, dtype=float)
        n_light = np.maximum(n - n_vap - n_heavy, 0.0)
        msg = "3-phase VLLE equilibrium solved"
    else:
        n_liq_tot = np.maximum(n - n_vap, 0.0)
        w_idx = next((i for i, cid in enumerate(ctx.comp_ids) if cid.lower() in ("water", "h2o")), None)
        liq_tot = float(n_liq_tot.sum())
        if w_idx is not None and liq_tot > 1e-12 and (n_liq_tot[w_idx] / liq_tot) > 0.5:
            n_heavy, n_light = n_liq_tot, np.zeros_like(n)
            msg = "Single aqueous liquid phase routed to heavy_liquid (LL stability verified)"
        else:
            n_light, n_heavy = n_liq_tot, np.zeros_like(n)
            msg = "Single organic liquid phase routed to light_liquid (LL stability verified)"
    # Normalize slight numerical excess cleanly if needed
    s_out = n_vap + n_light + n_heavy
    scale = np.where(s_out > 1e-30, n / np.maximum(s_out, 1e-30), 1.0)
    n_vap, n_light, n_heavy = n_vap * scale, n_light * scale, n_heavy * scale

    vap = ctx.phase_stream(n_vap, s.T, P, n_vap / max(float(n_vap.sum()), 1e-30), "vapour") if float(n_vap.sum()) > 1e-9 else ctx.zero(s.T, P)
    light = ctx.phase_stream(n_light, s.T, P, n_light / max(float(n_light.sum()), 1e-30), "liquid") if float(n_light.sum()) > 1e-9 else ctx.zero(s.T, P)
    heavy = ctx.phase_stream(n_heavy, s.T, P, n_heavy / max(float(n_heavy.sum()), 1e-30), "liquid") if float(n_heavy.sum()) > 1e-9 else ctx.zero(s.T, P)
    extra = {
        "temperature": s.T,
        "pressure": P,
        "vapour_fraction": float(fl.VF),
        "light_liquid_fraction": float(fl.LF1 if fl.LF1 is not None else (1.0 - fl.VF)),
        "heavy_liquid_fraction": float(fl.LF2 or 0.0),
        "phases": fl.phases,
    }
    return Outcome([vap, light, heavy], BlockResult(block.id, duty=0.0, messages=[msg], extra=extra))


def solve_multi_stream_exchanger(ctx: Ctx, block: Block, sides: list[tuple[int, StreamState]]) -> Outcome:
    """Multi-stream heat exchanger (2 or 3 sides): closes overall energy balance sum(dH) = 0."""
    if not sides:
        return failed(block, f"{block.label}: no inlet streams connected", outlets=0, ctx=ctx, code="W-CONN")
    t_specs: dict[int, float | None] = {}
    for k, _ in sides:
        t_specs[k] = block.spec(f"side_{k}_outlet_temperature")
    if all(v is None for v in t_specs.values()):
        t_single = block.spec("outlet_temperature")
        if t_single is not None and len(sides) >= 1:
            t_specs[sides[0][0]] = t_single
    known = [k for k, v in t_specs.items() if v is not None]
    unknown = [k for k, v in t_specs.items() if v is None]
    if len(unknown) > 1:
        return failed(block, f"{block.label}: specify outlet temperatures for {len(sides) - 1} of {len(sides)} sides", outlets=len(sides), ctx=ctx, code="W-MISSPEC")
    outs_map: dict[int, StreamState] = {}
    dh_sum = 0.0
    try:
        for k, st in sides:
            dp = block.spec(f"pressure_drop_{k}") or 0.0
            P = max(st.P - dp, 1.0)
            if t_specs[k] is not None:
                o = ctx.stream(st.n, t_specs[k], P)
                outs_map[k] = o
                dh_sum += o.H_flow - st.H_flow
        if len(unknown) == 1:
            ku = unknown[0]
            st_u = dict(sides)[ku]
            dp = block.spec(f"pressure_drop_{ku}") or 0.0
            P = max(st_u.P - dp, 1.0)
            outs_map[ku] = ctx.stream_ph(st_u.n, P, st_u.H_flow - dh_sum, st_u.T)
            dh_sum = 0.0
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=len(sides), ctx=ctx, code="E-FLASH")
    outs = [outs_map[k] for k, _ in sides]
    return Outcome(outs, BlockResult(block.id, duty=dh_sum if unknown == [] else 0.0, extra={"sides": len(sides)}))


def solve_makeup_blowdown(ctx: Ctx, block: Block, process_in: StreamState | None, makeup_in: StreamState | None) -> Outcome:
    """Make-up / blow-down block: mixes process_in + makeup_in and splits blowdown_out."""
    ins = [x for x in (process_in, makeup_in) if x is not None and not x.empty]
    if not ins:
        return Outcome([ctx.zero(), ctx.zero()], BlockResult(block.id, messages=["zero flow"]))
    mixed = solve_mixer(ctx, block, ins)
    if mixed.result.status == "failed":
        return failed(block, *mixed.result.messages, outlets=2, ctx=ctx, code="E-FLASH")
    m = mixed.outlets[0]
    bf = block.spec("blowdown_fraction")
    if bf is None:
        circ = block.spec("circulation_flow")
        bf = max(0.0, min(1.0, 1.0 - circ / m.total)) if (circ is not None and m.total > 0) else 0.0
    if not 0.0 <= bf <= 1.0:
        return failed(block, f"{block.label}: blowdown fraction {bf} must be in [0, 1]", outlets=2, ctx=ctx, code="W-OVERSPEC")
    p_out = ctx.stream(m.n * (1.0 - bf), m.T, m.P) if bf < 1.0 - 1e-12 else ctx.zero(m.T, m.P)
    b_out = ctx.stream(m.n * bf, m.T, m.P) if bf > 1e-12 else ctx.zero(m.T, m.P)
    return Outcome([p_out, b_out], BlockResult(block.id, extra={"blowdown_fraction": bf}))


def solve_pipe_segment(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    """Single-phase Darcy-Weisbach + Colebrook-White pipe hydraulics (SimData/scripts/hydraulics.py)."""
    live, n = _combine(ctx, ins)
    if not live:
        return Outcome([ctx.zero()], BlockResult(block.id, duty=0.0, messages=["zero flow"]))
    s = live[0]
    length = block.spec("length")
    diameter = block.spec("diameter")
    if length is None or diameter is None or diameter <= 0 or length < 0:
        return failed(block, f"{block.label}: specify pipe length (>= 0) and diameter (> 0)", outlets=1, ctx=ctx, code="W-MISSPEC")
    roughness = block.spec("roughness")
    if roughness is None:
        roughness = 4.5e-5
    elev = block.spec("elevation") or 0.0
    q_heat = block.spec("heat_transfer") or 0.0
    rho, mu = _stream_rho_mu(ctx, s)
    m_dot = s.total * s.fl.MW / 1000.0
    area = math.pi * diameter ** 2 / 4.0
    vel = m_dot / (rho * area)
    re = rho * abs(vel) * diameter / mu
    f = _colebrook_f(max(re, 1e-3), roughness / diameter)
    dp_fric = f * (length / diameter) * rho * vel ** 2 / 2.0
    dp_elev = rho * 9.80665 * elev
    dp = dp_fric + dp_elev
    P_out = s.P - dp
    if P_out <= 100.0:
        return failed(block, f"{block.label}: pipe pressure drop {dp/1e5:.4g} bar exceeds inlet pressure {s.P/1e5:.4g} bar", outlets=1, ctx=ctx, code="W-OVERSPEC")
    try:
        out = ctx.stream_ph(n, P_out, s.H_flow + q_heat, s.T)
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=1, ctx=ctx, code="E-FLASH")
    extra = {"velocity": vel, "reynolds": re, "friction_factor": f, "pressure_drop": dp, "outlet_pressure": P_out}
    return Outcome([out], BlockResult(block.id, duty=q_heat if q_heat else None, extra=extra))


def solve_control_valve(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    """Control valve: isenthalpic JT throttling + IEC 60534 liquid Kv/Cv sizing."""
    out = solve_valve(ctx, block, ins)
    if out.result.status == "failed" or not ins or ins[0].empty or not out.outlets:
        return out
    s = ins[0]
    p_out = out.outlets[0].P
    dp_bar = (s.P - p_out) / 1e5
    rho, _ = _stream_rho_mu(ctx, s)
    m_dot = s.total * s.fl.MW / 1000.0
    q_m3_h = (m_dot / max(rho, 1e-6)) * 3600.0
    sg = max(rho / 999.0, 1e-6)
    if dp_bar > 0:
        kv = q_m3_h * math.sqrt(sg / dp_bar)
        cv = kv * _KV_TO_CV
        out.result.extra["kv"] = kv
        out.result.extra["cv"] = cv
        out.result.extra["pressure_drop"] = s.P - p_out
    return out


def solve_orifice_meter(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    """ISO 5167-2 orifice flow meter: permanent pressure loss & beta/Cd calculation."""
    live, n = _combine(ctx, ins)
    if not live:
        return Outcome([ctx.zero()], BlockResult(block.id, messages=["zero flow"]))
    s = live[0]
    beta = block.spec("beta_ratio")
    if beta is None:
        beta = 0.5
    cd = block.spec("discharge_coefficient")
    if cd is None:
        cd = 0.61
    if not (0.0 < beta < 1.0 and 0.0 < cd <= 1.0):
        return failed(block, f"{block.label}: beta_ratio must be in (0,1) and discharge_coefficient in (0,1]", outlets=1, ctx=ctx, code="W-OVERSPEC")
    dp = block.spec("pressure_drop")
    diam = block.spec("diameter") or block.spec("pipe_diameter")
    rho, _ = _stream_rho_mu(ctx, s)
    m_dot = s.total * s.fl.MW / 1000.0
    if dp is None and diam is not None and diam > 0:
        d_t = beta * diam
        a_t = math.pi * d_t ** 2 / 4.0
        dp_tap = (m_dot / (cd * a_t)) ** 2 * (1.0 - beta ** 4) / (2.0 * max(rho, 1e-6))
        dp = dp_tap * (1.0 - beta ** 1.9)
    elif dp is None:
        dp = 0.0
    P_out = max(s.P - dp, 1.0)
    try:
        out = ctx.stream_ph(n, P_out, s.H_flow, s.T)
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=1, ctx=ctx, code="E-FLASH")
    return Outcome([out], BlockResult(block.id, extra={"pressure_drop": dp, "beta_ratio": beta, "discharge_coefficient": cd}))


def solve_saturator(ctx: Ctx, block: Block, gas_in: StreamState | None, liq_in: StreamState | None) -> Outcome:
    """Gas saturator: contacts gas_in with liquid_in at outlet_temperature (or approach) and separates gas_out / liquid_out."""
    ins = [x for x in (gas_in, liq_in) if x is not None and not x.empty]
    if not ins:
        return Outcome([ctx.zero(), ctx.zero()], BlockResult(block.id, messages=["zero flow"]))
    live, n = _combine(ctx, ins)
    s0 = live[0]
    P = min(st.P for st in live)
    t_out = block.spec("outlet_temperature")
    if t_out is None:
        app = block.spec("approach") or 0.0
        t_out = s0.T - app
    try:
        fl = ctx.pp.flash_tp(t_out, P, n)
        ctx.flash_count += 1
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=2, ctx=ctx, code="E-FLASH")
    total = float(n.sum())
    n_g = (total * fl.VF * np.array(fl.y, dtype=float)) if (fl.y is not None and 1e-9 < fl.VF < 1.0 - 1e-9) else (n if fl.VF >= 1.0 - 1e-9 else np.zeros_like(n))
    n_l = np.maximum(n - n_g, 0.0)
    g_out = ctx.phase_stream(n_g, t_out, P, n_g / max(float(n_g.sum()), 1e-30), "vapour") if float(n_g.sum()) > 1e-9 else ctx.zero(t_out, P)
    l_out = ctx.phase_stream(n_l, t_out, P, n_l / max(float(n_l.sum()), 1e-30), "liquid") if float(n_l.sum()) > 1e-9 else ctx.zero(t_out, P)
    duty = g_out.H_flow + l_out.H_flow - sum(st.H_flow for st in live)
    return Outcome([g_out, l_out], BlockResult(block.id, duty=duty, extra={"temperature": t_out, "pressure": P}))


# ---------------------------------------------------------------------------
# R17 Logic & Multi-sheet blocks
# ---------------------------------------------------------------------------

import ast as _ast
import operator as _op

_SAFE_BINOPS = {
    _ast.Add: _op.add,
    _ast.Sub: _op.sub,
    _ast.Mult: _op.mul,
    _ast.Div: _op.truediv,
    _ast.Pow: _op.pow,
    _ast.Mod: _op.mod,
}
_SAFE_UNARY = {_ast.UAdd: _op.pos, _ast.USub: _op.neg}
_SAFE_FUNCS = {
    "abs": abs,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
}


def eval_math_expr(expr: str, env: dict[str, float]) -> float:
    """Safely evaluate a scalar algebraic expression against numeric variables."""
    tree = _ast.parse(expr.strip(), mode="eval")
    constants = {"pi": math.pi, "e": math.e, **env}

    def _eval(node: _ast.AST) -> float:
        if isinstance(node, _ast.Expression):
            return _eval(node.body)
        if isinstance(node, _ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, _ast.Name):
            if node.id in constants:
                return float(constants[node.id])
            raise ValueError(f"unknown variable '{node.id}'")
        if isinstance(node, _ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            return float(_SAFE_BINOPS[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, _ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
            return float(_SAFE_UNARY[type(node.op)](_eval(node.operand)))
        if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) and node.func.id in _SAFE_FUNCS and not node.keywords:
            args = [_eval(a) for a in node.args]
            return float(_SAFE_FUNCS[node.func.id](*args))
        raise ValueError(f"unsupported expression element: {type(node).__name__}")

    return _eval(tree)


def solve_energy_recycle(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    """Energy recycle tear/pass-through block."""
    q = block.spec("duty")
    if q is None:
        q = 0.0
    return Outcome([], BlockResult(block.id, duty=float(q), extra={"energy_recycle": 1.0}))


def solve_loop_closure(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    """Closes a zero-net-feed loop; passes intensive T / VF specs if provided."""
    live, n = _combine(ctx, ins)
    if not live:
        return Outcome([ctx.zero()], BlockResult(block.id, extra={"loop_closure": 1.0}))
    s = live[0]
    t_spec = block.spec("pass_temperature")
    vf_spec = block.spec("pass_vapour_fraction")
    try:
        if t_spec is not None and vf_spec is not None:
            fl = ctx.pp.flash_tp(float(t_spec), s.P, n)
            ctx.flash_count += 1
            out = StreamState(n=n, T=float(t_spec), P=s.P, fl=fl)
        elif t_spec is not None:
            out = ctx.stream(n, float(t_spec), s.P)
        elif vf_spec is not None:
            fl = ctx.pp.flash_pvf(s.P, float(vf_spec), n)
            ctx.flash_count += 1
            out = StreamState(n=n, T=float(fl.T), P=s.P, fl=fl)
        else:
            out = s
    except FlashError as e:
        return failed(block, f"{block.label}: {e}", outlets=1, ctx=ctx, code="E-FLASH")
    return Outcome([out], BlockResult(block.id, extra={"loop_closure": 1.0}))


def _read_str_param(block: Block, *names: str) -> str | None:
    for name in names:
        p = block.params.get(name)
        if p is not None and p.text not in (None, ""):
            return str(p.text).strip()
        if p is not None and p.value not in (None, ""):
            return str(p.value).strip()
    return None


def solve_specifier(ctx: Ctx, block: Block, ins: list[StreamState], env_vars: dict[str, float] | None = None) -> Outcome:
    """Feed-forward algebraic specifier block."""
    expr = _read_str_param(block, "expression")
    target_val = block.spec("target_value")
    env = dict(env_vars or {})
    if target_val is not None:
        env.setdefault("target_value", float(target_val))
        env.setdefault("x", float(target_val))
    if expr:
        try:
            val = eval_math_expr(expr, env)
        except Exception as e:
            return failed(block, f"{block.label}: invalid specifier expression '{expr}': {e}", outlets=0, ctx=ctx, code="W-MISSPEC")
    elif target_val is not None:
        val = float(target_val)
    else:
        return failed(block, f"{block.label}: specify 'expression' or 'target_value'", outlets=0, ctx=ctx, code="W-MISSPEC")
    return Outcome([], BlockResult(block.id, extra={"calculated_value": val}))


def solve_calculator(ctx: Ctx, block: Block, ins: list[StreamState], env_vars: dict[str, float] | None = None) -> Outcome:
    """Multi-variable algebraic calculator block."""
    expr = _read_str_param(block, "expression")
    if not expr:
        return failed(block, f"{block.label}: specify 'expression'", outlets=0, ctx=ctx, code="W-MISSPEC")
    env = dict(env_vars or {})
    for k, p in block.params.items():
        if p.value is not None and k not in env:
            env[k] = float(p.value)
    try:
        val = eval_math_expr(expr, env)
    except Exception as e:
        return failed(block, f"{block.label}: invalid calculator expression '{expr}': {e}", outlets=0, ctx=ctx, code="W-MISSPEC")
    return Outcome([], BlockResult(block.id, extra={"calculated_value": val}))


def solve_sheet_connector(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    """Multi-sheet handoff connector."""
    live, _ = _combine(ctx, ins)
    out = live[0] if live else ctx.zero()
    return Outcome([out], BlockResult(block.id, extra={"sheet_connector": 1.0}))


def solve_solver_block(ctx: Ctx, block: Block, ins: list[StreamState]) -> Outcome:
    """Fallback result for feedback Solver (Adjust) block when no active loop target is wired."""
    return Outcome([], BlockResult(block.id, extra={"residual": 0.0, "iterations": 0.0}))
