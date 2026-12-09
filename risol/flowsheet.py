"""Sequential-modular flowsheet solver (spec §10.8): block order from the stream graph, tear streams for
recycle loops converged with Wegstein acceleration, degree-of-freedom check from the SimData catalogue.

* Strongly connected components of the block graph by Tarjan's algorithm (R. Tarjan, SIAM J. Comput. 1 (1972) 146).
* Tear set: the smallest set of streams whose removal leaves each loop acyclic, searched by size (loops are
  small); streams leaving a ``recycle`` block are preferred.
* Wegstein acceleration per tear variable (J. H. Wegstein, Comm. ACM 1 (1958) 9): ``x' = q x + (1-q) g(x)``,
  ``q = s/(s-1)``, ``s`` the secant slope of ``g``, ``q`` limited to [-5, 0]; the first step is direct substitution.
* Determinism: blocks and streams are always visited in numeric id order.
"""
from __future__ import annotations

import copy
import itertools
import time
from dataclasses import dataclass

import numpy as np

from . import blocks as B
from . import column as col
from . import dof, simdata, stream_props
from . import reactors as RX
from .contract import Block, BlockResult, Model, Param, RunSummary, Stream, StreamResult, Warning
from .events import Aborted, Control, Events
from . import packages
from .package_factory import make_package
from .thermo_pkg import FlashError, PackageError, PropertyPackage, package_code
from .warn import make

SOLVABLE = {
    "source", "sink", "mixer", "splitter", "heater", "cooler", "pump", "compressor", "expander", "compressor_multistage",
    "valve_jt", "control_valve", "flash_tank", "separator_2phase_vertical", "separator_2phase_horizontal",
    "separator_3phase", "recycle", "energy_recycle", "loop_closure", "specifier", "solver", "calculator", "sheet_connector",
    "column", "heat_exchanger_2side", "heat_exchanger_multi",
    "air_cooler", "component_splitter", "makeup_blowdown", "pipe_segment", "flow_meter_orifice", "saturator",
    "reactor", "reactor_conversion", "reactor_equilibrium", "reactor_gibbs", "reactor_cstr", "reactor_pfr",
    "hydrotreater", "hydrocracker", "catalytic_reformer", "delayed_coker", "alkylation_unit",
}

DEFAULT_OPTIONS = {"maxIterations": 100, "tolerance": 1e-6, "recycleAcceleration": "wegstein", "timeoutSeconds": 600}


def _idkey(s: str):
    return (0, int(s), "") if s.isdigit() else (1, 0, s)


@dataclass
class _Edge:
    stream: str
    src: str
    dst: str


def tarjan(nodes: list[str], adj: dict[str, list[str]]) -> list[list[str]]:
    """Strongly connected components, in reverse topological order."""
    index, low, on, stack, out = {}, {}, set(), [], []
    counter = [0]

    def visit(v: str):
        index[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on.add(v)
        for w in adj.get(v, []):
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = []
            while True:
                w = stack.pop()
                on.discard(w)
                comp.append(w)
                if w == v:
                    break
            out.append(sorted(comp, key=_idkey))

    for v in nodes:
        if v not in index:
            visit(v)
    return out


def topo_order(nodes: list[str], edges: list[_Edge]) -> list[str] | None:
    """Kahn's algorithm, ties broken by id; None when the graph has a cycle."""
    indeg = {n: 0 for n in nodes}
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for e in edges:
        if e.src in indeg and e.dst in indeg:
            adj[e.src].append(e.dst)
            indeg[e.dst] += 1
    ready = sorted([n for n, d in indeg.items() if d == 0], key=_idkey)
    out = []
    while ready:
        n = ready.pop(0)
        out.append(n)
        for m in sorted(adj[n], key=_idkey):
            indeg[m] -= 1
            if indeg[m] == 0:
                ready.append(m)
                ready.sort(key=_idkey)
    return out if len(out) == len(nodes) else None


class Engine:
    def __init__(self, model: Model, events: Events | None = None, control: Control | None = None, scope: str = "project", target: str | None = None):
        self.model = model
        self.ev = events or Events(enabled=False)
        self.control = control or Control()
        self.scope = scope
        self.target = target
        self.opts = {**DEFAULT_OPTIONS, **{k: v for k, v in (model.solver_options or {}).items() if v is not None}}
        self.warnings: list[Warning] = []
        self.states: dict[str, B.StreamState] = {}
        self.block_results: dict[str, BlockResult] = {}
        self.stream_results: dict[str, StreamResult] = {}
        self.iterations = 0
        self.max_residual = 0.0
        self.sheet_handoffs: dict[str, B.StreamState] = {}
        self.blocks_by_id: dict[str, Block] = {}
        self.ctx: B.Ctx | None = None
        self.check_only = False
        self._t0 = time.monotonic()

    # -- helpers ----------------------------------------------------------
    def warn(self, code: str, obj: str, property: str = "", value: str = "", limit: str = "", target: str | None = None, message: str | None = None) -> Warning:
        w = make(code, obj, property, value, limit, target, message)
        self.warnings.append(w)
        self.ev.emit("solve.warning", code=w.code, object=w.object, message=w.message, severity=w.severity)
        return w

    def _timeout(self) -> None:
        limit = self.opts.get("timeoutSeconds")
        if limit and time.monotonic() - self._t0 > float(limit):
            raise TimeoutError(f"the run exceeded the {limit} s time limit")

    # -- setup ------------------------------------------------------------
    def _build_package(self) -> bool:
        comps = []
        # R26: assay cuts first, so later lookups by id find them; the model's order is kept
        pseudos = {}
        for c in self.model.components:
            if isinstance(c, dict) and c.get("pseudo"):
                try:
                    pseudos[id(c)] = simdata.pseudo_component(c)
                except KeyError as e:
                    self.warn("E-INPUT", "components", message=f"pseudo-component {c.get('id')}: {e}")
                    return False
        simdata.register_pseudo(list(pseudos.values()))
        for c in self.model.components:
            if id(c) in pseudos:
                comps.append(pseudos[id(c)])
                continue
            ident = c.get("id") or c.get("name") or c.get("cas")
            try:
                comps.append(simdata.find_component(ident))
            except KeyError:
                try:
                    comps.append(simdata.find_component(c.get("name") or c.get("cas") or ""))
                except KeyError as e:
                    self.warn("E-INPUT", "components", message=str(e))
                    return False
        if not comps:
            self.warn("E-INPUT", "components", message="The model has no components.")
            return False
        code, known = package_code(self.model.package)
        info = packages.resolve(self.model.package)
        if info is not None and info.status == "declared":
            msg = f"Property package \"{info.id}\" is declared but not implemented: {info.limits}"
            if info.fallback:
                self.warn("E-PACKAGE", "environment", message=msg + f" {info.fallback} is used instead.")
            else:
                self.warn("E-INPUT", "environment", message=msg)
                return False
        elif not known:
            self.warn("E-PACKAGE", "environment", self.model.package)
        env_opts = (self.model.environment or {}).get("options", {}) or {}
        try:
            pp = make_package(comps, self.model.package, peneloux=env_opts.get("volumeTranslation", True))
        except PackageError as e:
            self.warn("E-INPUT", "environment", message=str(e))
            return False
        for m in pp.messages:
            self.warn("W-RANGE", "environment", "constants", m, "SimData")
        self.ctx = B.Ctx(pp, [c.get("id") for c in self.model.components], reaction_sets=self.model.reaction_sets)
        # Mixed polar systems: cubic EOS with kij = 0 is a screening model (spec §10.6: activity models for polar systems).
        # R29: a component with no dipole in SimData is judged by its family (alcohols, amines, glycols, acids, ...)
        polar_families = ("water", "alcohol", "amine", "glycol", "acid", "ketone", "ester", "oxygenate", "nitrogen", "base")
        polar = [c.id for c in comps if c.dipole >= 1.5 or c.family == "water" or (not c.dipole_known and c.family in polar_families)]
        if polar and len(comps) > 1 and pp.code in ("PR", "SRK"):
            self.warn("W-RANGE", "environment", "package suitability", f"polar components ({', '.join(polar)})", f"{pp.package_name} with ChemSep kij; results are approximate")
        for k in simdata.known_issues():
            if k.kind == "costald_density" and k.subject in {c.cas for c in comps}:
                name = next(c.id for c in comps if c.cas == k.subject)
                # R31: a plain note, no SimData issue ids ("KI-2: same as KI-1" means nothing to a user)
                self.warn("E-KNOWNISSUE", name, k.id, k.workaround,
                          message=f"{name}: the data library's standard liquid density is not reliable for this component; "
                                  "RiSol uses the equation-of-state density at the stream conditions instead.")
        return True

    # -- the check (risol check): components, package, connections and degrees of freedom, no solving -----
    def check(self) -> list[Warning]:
        self.check_only = True
        try:
            if self._build_package():
                self._solve()
        except _InputError:
            pass
        return list(self.warnings)

    # -- the run ----------------------------------------------------------
    def run(self) -> tuple[RunSummary, dict[str, StreamResult], dict[str, BlockResult]]:
        m = self.model
        self.ev.emit("solve.started", runId=f"run-{int(self._t0 * 1000) % 10_000_000}", scope=self.scope, objectCount=len(m.blocks) + len(m.streams))
        converged = True
        aborted = False
        try:
            if not self._build_package():
                raise _InputError()
            self._solve()
        except Aborted:
            aborted, converged = True, False
            self.warn("E-ABORT", "run")
        except _InputError:
            converged = False
        except TimeoutError as e:
            converged = False
            self.warn("E-INPUT", "run", message=f"The run stopped: {e}")
        if not aborted and any(w.severity == "error" or w.code == "W-NOCONV" for w in self.warnings):
            converged = False
        self._collect_stream_results()
        wall = int((time.monotonic() - self._t0) * 1000)
        run = RunSummary(converged=converged, iterations=self.iterations, wall_time_ms=wall, aborted=aborted, residual=self.max_residual, warnings=list(self.warnings))
        self.ev.emit("solve.finished", runId="", converged=converged, totalTimeMs=wall, warningCount=len(self.warnings), aborted=aborted, residual=self.max_residual)
        return run, self.stream_results, self.block_results

    def _solve(self) -> None:
        m = self.model
        blocks = {b.id: b for b in m.blocks}
        self.blocks_by_id = blocks
        self.sheet_handoffs = {}
        streams = [s for s in m.streams if s.role == "material"]
        self.in_streams: dict[str, list[Stream]] = {b: [] for b in blocks}
        self.out_streams: dict[str, list[Stream]] = {b: [] for b in blocks}
        edges: list[_Edge] = []
        self.streams_by_id = {s.id: s for s in streams}
        for s in sorted(streams, key=lambda s: _idkey(s.id)):
            has_src = s.src is not None and s.src.block in blocks
            has_dst = s.dst is not None and s.dst.block in blocks
            if s.src is not None and not has_src:
                self.warn("W-CONN", s.label, "source", target=s.id, message=f"Stream {s.label} refers to an unknown source block")
                continue
            if s.dst is not None and not has_dst:
                self.warn("W-CONN", s.label, "destination", target=s.id, message=f"Stream {s.label} refers to an unknown destination block")
                continue
            if has_src:
                self.out_streams[s.src.block].append(s)
            if has_dst:
                self.in_streams[s.dst.block].append(s)
            if has_src and has_dst:
                edges.append(_Edge(s.id, s.src.block, s.dst.block))
            elif not has_src and not self.check_only:
                # D1: Free upstream end acts as a virtual feed (including lone streams with no blocks).
                assert self.ctx is not None
                st, _msgs, err_warn, code = B.solve_feed_stream(self.ctx, s)
                if st is not None:
                    self.states[s.id] = st
                else:
                    msg = err_warn[0][0] if err_warn else f"Stream {s.label}: incomplete feed specification"
                    prop = err_warn[0][1] if err_warn else "spec"
                    self.warn(code or "W-MISSPEC", f"Stream {s.label}", prop, target=s.id, message=msg)

        # degree-of-freedom and connection check, driven by the catalogue
        ops = simdata.unitops()
        connected = {b: (len(self.in_streams[b]), len(self.out_streams[b])) for b in blocks}
        eff_blocks: dict[str, Block] = {}
        bad: set[str] = set()
        for b in sorted(blocks.values(), key=lambda b: _idkey(b.id)):
            b_eff, eff_hints = self._effective_block(b, self._ordered_outlets(b))
            eff_blocks[b.id] = b_eff
            for h in eff_hints:
                self.warn("W-OVERSPEC", b.label, "spec", target=b.id, message=h)
            op = ops.get(b_eff.unit_op)
            if b_eff.unit_op not in SOLVABLE:
                self.warn("E-NOTIMPL", b_eff.label, b_eff.unit_op, target=b_eff.id)
                self.block_results[b_eff.id] = BlockResult(b_eff.id, status="failed", messages=[f"unit operation {b_eff.unit_op} is not implemented in this engine release"])
                bad.add(b_eff.id)
                continue
            if op is None:
                continue
            i, o = connected[b_eff.id]
            issues = dof.check_block(b_eff, op, i, o)
            for issue in issues:
                self.warn(issue.code, issue.block, issue.property, target=b_eff.id, message=issue.message)
                bad.add(b_eff.id)
            if b_eff.id in bad:
                self.block_results[b_eff.id] = BlockResult(b_eff.id, status="failed", messages=[iss.message for iss in issues])
        blocks = eff_blocks

        # which blocks to solve
        todo = [b for b in blocks if b not in bad]
        if self.scope == "block" and self.target:
            keep = self._ancestors(self.target, edges) | {self.target}
            todo = [b for b in todo if b in keep]
        self.todo = set(todo)
        if self.check_only:
            return
        adj = {b: sorted({e.dst for e in edges if e.src == b and e.dst in self.todo}, key=_idkey) for b in todo}
        # R17: ensure sheet_connector senders precede receivers, and specifier/calculator precede their target_block
        senders: dict[str, list[str]] = {}
        for bid in todo:
            blk = blocks[bid]
            if blk.unit_op == "sheet_connector" and self.in_streams[bid]:
                pk = B._read_str_param(blk, "pair_id", "pair_name") or blk.label
                senders.setdefault(pk, []).append(bid)
            elif blk.unit_op in ("specifier", "calculator"):
                tb = B._read_str_param(blk, "target_block")
                if tb:
                    tgt = next((t for t in todo if t == tb or blocks[t].label == tb), None)
                    if tgt and tgt != bid and tgt not in adj[bid]:
                        adj[bid].append(tgt)
        for bid in todo:
            blk = blocks[bid]
            if blk.unit_op == "sheet_connector" and not self.in_streams[bid]:
                pk = B._read_str_param(blk, "pair_id", "pair_name") or blk.label
                for sb in senders.get(pk, []):
                    if sb != bid and bid not in adj[sb]:
                        adj[sb].append(bid)
        comps = list(reversed(tarjan(sorted(todo, key=_idkey), adj)))
        self.index = 0
        self.tears_active: dict[str, B.StreamState] = {}
        for comp in comps:
            self.control.check()
            self._timeout()
            cyc = len(comp) > 1 or any(e.src == comp[0] and e.dst == comp[0] for e in edges)
            if not cyc:
                self._solve_block(blocks[comp[0]])
            else:
                self._solve_loop(comp, [e for e in edges if e.src in comp and e.dst in comp], blocks)
        self._run_feedback_solvers(comps, edges, blocks)

    def _ancestors(self, target: str, edges: list[_Edge]) -> set[str]:
        seen: set[str] = set()
        stack = [target]
        while stack:
            n = stack.pop()
            for e in edges:
                if e.dst == n and e.src not in seen:
                    seen.add(e.src)
                    stack.append(e.src)
        return seen

    def _effective_block(self, b: Block, outs: list[Stream]) -> tuple[Block, list[str]]:
        """Merge outlet stream P / T / VF specs onto single-outlet blocks (`D9`)."""
        hints: list[str] = []
        if b.unit_op not in (
            "heater", "cooler", "pump", "compressor", "expander", "valve_jt", "control_valve", "air_cooler", "pipe_segment"
        ) or not outs:
            return b, hints
        sp = outs[0].spec
        params = dict(b.params)
        changed = False
        if sp.pressure is not None:
            cur_p = params.get("outlet_pressure")
            if cur_p is None or not cur_p.specified:
                params["outlet_pressure"] = Param("outlet_pressure", float(sp.pressure), "Pa", "user_specified")
                changed = True
        if b.unit_op in ("heater", "cooler", "air_cooler"):
            if sp.temperature is not None:
                cur_t = params.get("outlet_temperature")
                if cur_t is None or not cur_t.specified:
                    params["outlet_temperature"] = Param("outlet_temperature", float(sp.temperature), "K", "user_specified")
                    changed = True
            if sp.vapour_fraction is not None:
                cur_vf = params.get("vapour_fraction")
                if cur_vf is None or not cur_vf.specified:
                    params["vapour_fraction"] = Param("vapour_fraction", float(sp.vapour_fraction), "-", "user_specified")
                    changed = True
        elif b.unit_op in ("compressor", "expander"):
            has_eff = any(
                (p := params.get(k)) is not None and p.specified
                for k in ("isentropic_efficiency", "efficiency", "adiabatic_efficiency", "polytropic_efficiency")
            )
            if sp.temperature is not None and has_eff:
                hints.append(f"{b.label}: both outlet temperature and efficiency are set; solving from pressure and efficiency")
        if not changed:
            return b, hints
        b_eff = copy.copy(b)
        b_eff.params = params
        return b_eff, hints

    # -- one block --------------------------------------------------------
    def _inlet_state(self, s: Stream):
        if s.id in self.tears_active:
            return self.tears_active[s.id]
        return self.states.get(s.id)

    def _ordered_outlets(self, b: Block) -> list[Stream]:
        outs = sorted(self.out_streams[b.id], key=lambda s: _idkey(s.id))
        if b.unit_op == "heat_exchanger_2side":
            return sorted(outs, key=lambda s: (1 if "cold" in ((s.src.port if s.src else "") or "").lower() else 0, _idkey(s.id)))
        if b.unit_op in ("flash_tank", "separator_2phase_vertical", "separator_2phase_horizontal") and len(outs) >= 2:
            def role(s: Stream) -> int:
                text = ((s.src.port or "") if s.src else "").lower()
                port = next((p for p in b.ports if s.src and p.id == s.src.port), None)
                text += " " + (port.label.lower() if port else "")
                if any(k in text for k in ("vap", "gas", "over", "top")):
                    return 0
                if any(k in text for k in ("liq", "bott", "water", "oil")):
                    return 1
                return 2
            ranked = sorted(outs, key=lambda s: (role(s), _idkey(s.id)))
            return ranked
        if b.unit_op == "separator_3phase":
            order_map = {"vapour": 0, "light_liquid": 1, "heavy_liquid": 2}
            return sorted(outs, key=lambda s: (order_map.get(((s.src.port if s.src else "") or "").lower(), 9), _idkey(s.id)))
        if b.unit_op == "component_splitter":
            order_map = {"outlet_a": 0, "outlet_b": 1}
            return sorted(outs, key=lambda s: (order_map.get(((s.src.port if s.src else "") or "").lower(), 9), _idkey(s.id)))
        if b.unit_op == "makeup_blowdown":
            order_map = {"process_out": 0, "blowdown_out": 1}
            return sorted(outs, key=lambda s: (order_map.get(((s.src.port if s.src else "") or "").lower(), 9), _idkey(s.id)))
        if b.unit_op == "saturator":
            order_map = {"gas_out": 0, "liquid_out": 1}
            return sorted(outs, key=lambda s: (order_map.get(((s.src.port if s.src else "") or "").lower(), 9), _idkey(s.id)))
        if b.unit_op == "heat_exchanger_multi":
            order_map = {"side_1_out": 0, "side_2_out": 1, "side_3_out": 2}
            return sorted(outs, key=lambda s: (order_map.get(((s.src.port if s.src else "") or "").lower(), 9), _idkey(s.id)))
        if b.unit_op.startswith("reactor"):
            return sorted(outs, key=lambda s: (1 if "jacket" in ((s.src.port if s.src else "") or "").lower() else 0, _idkey(s.id)))
        return outs

    def _solve_block(self, b: Block, tears: set[str] | None = None, computed: dict[str, B.StreamState] | None = None) -> None:
        """Solve one block. In a recycle pass the states of ``tears`` go to ``computed`` instead of ``self.states``."""
        self.control.check()
        self._timeout()
        ctx = self.ctx
        assert ctx is not None
        idx = self.index
        self.index += 1
        self.ev.emit("solve.block.started", blockId=b.id, index=idx)
        t0 = time.monotonic()
        evals0 = ctx.flash_count
        ins_streams = sorted(self.in_streams[b.id], key=lambda s: _idkey(s.id))
        ins = [self._inlet_state(s) for s in ins_streams]
        outs = self._ordered_outlets(b)
        if any(x is None for x in ins):
            missing = [s.label for s, x in zip(ins_streams, ins) if x is None]
            res = BlockResult(b.id, status="skipped", messages=[f"inlet {', '.join(missing)} has no results (an upstream block failed or was not solved)"])
            self.block_results[b.id] = res
            self.warn("E-SKIPPED", b.label, "an inlet stream has no results", target=b.id)
            self._finish_block(b, res, t0, evals0)
            return
        try:
            out = self._dispatch(ctx, b, ins, outs)
        except FlashError as e:
            out = B.failed(b, str(e), outlets=len(outs), ctx=ctx, code="E-FLASH")
        res = out.result
        for code, prop, extra in out.warnings:
            self.warn(code, b.label, prop, str(extra.get("value", "")), str(extra.get("limit", "")), target=b.id, message=prop if extra.get("full") else None)
        if res.status == "failed":
            for s in outs:
                self.states.pop(s.id, None)
        else:
            for s, st in zip(outs, out.outlets):
                if tears is not None and s.id in tears and computed is not None:
                    computed[s.id] = st
                else:
                    self.states[s.id] = st
                if st.empty:
                    self.warn("W-ZEROFLOW", f"stream {s.label}", "flow", target=s.id)
        self.block_results[b.id] = res
        self._finish_block(b, res, t0, evals0)

    def _finish_block(self, b: Block, res: BlockResult, t0: float, evals0: int) -> None:
        self.ev.emit(
            "solve.block.finished", blockId=b.id, status=res.status, evaluations=(self.ctx.flash_count - evals0) if self.ctx else 0, wallTimeMs=int((time.monotonic() - t0) * 1000)
        )

    def _dispatch(self, ctx: B.Ctx, b: Block, ins: list[B.StreamState], outs: list[Stream]) -> B.Outcome:
        op = b.unit_op
        if op == "source":
            if not outs:
                return B.failed(b, f"{b.label}: the source has no outlet stream", outlets=0, ctx=ctx, code="W-CONN")
            return B.solve_source(ctx, b, outs[0])
        if op == "sink":
            return B.solve_sink(ctx, b, ins)
        if op == "mixer":
            return B.solve_mixer(ctx, b, ins)
        if op == "splitter":
            return B.solve_splitter(ctx, b, ins, outs)
        if op == "heater":
            return B.solve_heater(ctx, b, ins)
        if op == "cooler":
            return B.solve_heater(ctx, b, ins, cooler=True)
        if op == "pump":
            return B.solve_pump(ctx, b, ins)
        if op == "compressor":
            return B.solve_compressor(ctx, b, ins)
        if op == "expander":
            return B.solve_expander(ctx, b, ins)
        if op == "compressor_multistage":
            return B.solve_multistage_compressor(ctx, b, ins)
        if op == "valve_jt":
            return B.solve_valve(ctx, b, ins)
        if op == "control_valve":
            return B.solve_control_valve(ctx, b, ins)
        if op == "air_cooler":
            return B.solve_air_cooler(ctx, b, ins)
        if op == "component_splitter":
            return B.solve_component_splitter(ctx, b, ins)
        if op == "separator_3phase":
            return B.solve_separator_3phase(ctx, b, ins)
        if op == "pipe_segment":
            return B.solve_pipe_segment(ctx, b, ins)
        if op == "flow_meter_orifice":
            return B.solve_orifice_meter(ctx, b, ins)
        if op == "makeup_blowdown":
            ins_streams = sorted(self.in_streams[b.id], key=lambda s: _idkey(s.id))
            by_p = {((s.dst.port if s.dst else "") or "").lower(): st for s, st in zip(ins_streams, ins)}
            return B.solve_makeup_blowdown(ctx, b, by_p.get("process_in"), by_p.get("makeup_in"))
        if op == "saturator":
            ins_streams = sorted(self.in_streams[b.id], key=lambda s: _idkey(s.id))
            by_p = {((s.dst.port if s.dst else "") or "").lower(): st for s, st in zip(ins_streams, ins)}
            return B.solve_saturator(ctx, b, by_p.get("gas_in"), by_p.get("liquid_in"))
        if op == "heat_exchanger_multi":
            ins_streams = sorted(self.in_streams[b.id], key=lambda s: _idkey(s.id))
            sides: list[tuple[int, B.StreamState]] = []
            for s, st in zip(ins_streams, ins):
                p = ((s.dst.port if s.dst else "") or "").lower()
                for k in (1, 2, 3):
                    if f"side_{k}" in p:
                        sides.append((k, st))
                        break
            sides.sort(key=lambda x: x[0])
            return B.solve_multi_stream_exchanger(ctx, b, sides)
        if op in ("flash_tank", "separator_2phase_vertical", "separator_2phase_horizontal"):
            return B.solve_flash(ctx, b, ins)
        if op == "recycle":
            return B.solve_recycle(ctx, b, ins)
        if op == "energy_recycle":
            return B.solve_energy_recycle(ctx, b, ins)
        if op == "loop_closure":
            return B.solve_loop_closure(ctx, b, ins)
        if op == "specifier":
            out = B.solve_specifier(ctx, b, ins, self._logic_env(b))
            self._apply_logic_target(b, out)
            return out
        if op == "calculator":
            out = B.solve_calculator(ctx, b, ins, self._logic_env(b))
            self._apply_logic_target(b, out)
            return out
        if op == "solver":
            return B.solve_solver_block(ctx, b, ins)
        if op == "sheet_connector":
            return self._solve_sheet_connector(ctx, b, ins, outs)
        if op in ("reactor", "reactor_conversion", "reactor_equilibrium", "reactor_gibbs", "reactor_cstr", "reactor_pfr"):
            ins_streams = sorted(self.in_streams[b.id], key=lambda s: _idkey(s.id))
            proc_ins = [st for s, st in zip(ins_streams, ins) if "jacket" not in ((s.dst.port if s.dst else "") or "").lower()]
            jacket_in = next((st for s, st in zip(ins_streams, ins) if "jacket" in ((s.dst.port if s.dst else "") or "").lower()), None)
            has_jacket_out = any("jacket" in ((s.src.port if s.src else "") or "").lower() for s in outs)
            if not proc_ins and ins:
                proc_ins = ins
            if op in ("reactor", "reactor_conversion"):
                return RX.solve_reactor_conversion(ctx, b, proc_ins, jacket_in=jacket_in, has_jacket_out=has_jacket_out)
            if op == "reactor_equilibrium":
                return RX.solve_reactor_equilibrium(ctx, b, proc_ins, jacket_in=jacket_in, has_jacket_out=has_jacket_out)
            if op == "reactor_gibbs":
                return RX.solve_reactor_gibbs(ctx, b, proc_ins, jacket_in=jacket_in, has_jacket_out=has_jacket_out)
            if op == "reactor_cstr":
                return RX.solve_reactor_cstr(ctx, b, proc_ins, jacket_in=jacket_in, has_jacket_out=has_jacket_out)
            return RX.solve_reactor_pfr(ctx, b, proc_ins, jacket_in=jacket_in, has_jacket_out=has_jacket_out)
        if op == "hydrotreater":
            return RX.solve_hydrotreater(ctx, b, ins, outs)
        if op == "hydrocracker":
            return RX.solve_hydrocracker(ctx, b, ins, outs)
        if op == "catalytic_reformer":
            return RX.solve_catalytic_reformer(ctx, b, ins, outs)
        if op == "delayed_coker":
            return RX.solve_delayed_coker(ctx, b, ins, outs)
        if op == "alkylation_unit":
            return RX.solve_alkylation_unit(ctx, b, ins, outs)
        if op == "column":
            return self._solve_column(ctx, b, ins, outs)
        if op == "heat_exchanger_2side":
            return self._solve_exchanger(ctx, b, ins, outs)
        raise FlashError(f"unit operation {op} is not implemented")

    # -- two-sided exchanger ---------------------------------------------
    def _solve_exchanger(self, ctx: B.Ctx, b: Block, ins: list[B.StreamState], outs: list[Stream]) -> B.Outcome:
        ins_streams = sorted(self.in_streams[b.id], key=lambda s: _idkey(s.id))
        side = {}
        for s, st in zip(ins_streams, ins):
            port = ((s.dst.port if s.dst else "") or "").lower()
            key = "hot" if "hot" in port else "cold" if "cold" in port else None
            if key is None or key in side:
                return B.failed(b, f"{b.label}: the two inlets must be connected to the ports hot_in and cold_in (stream {s.label} is on port \"{port}\")", outlets=2, ctx=ctx, code="W-CONN")
            side[key] = st
        if set(side) != {"hot", "cold"}:
            return B.failed(b, f"{b.label}: both hot_in and cold_in need a stream", outlets=2, ctx=ctx, code="W-CONN")
        return B.solve_exchanger(ctx, b, side["hot"], side["cold"])

    # -- columns ----------------------------------------------------------
    def _solve_column(self, ctx: B.Ctx, b: Block, ins: list[B.StreamState], outs: list[Stream]) -> B.Outcome:
        ins_streams = sorted(self.in_streams[b.id], key=lambda s: _idkey(s.id))
        feeds = [(st.n, st.H_flow, s.label, float(st.fl.VF), float(st.T)) for s, st in zip(ins_streams, ins) if not st.empty]
        n_out = len(outs)
        try:
            cfg = col.config_from_block(b, ctx.comp_ids, feeds)
            problems = col.check_specs(b.label, cfg)
        except col.ColumnError as e:
            return B.failed(b, str(e), outlets=n_out, ctx=ctx, code="E-COLUMN")
        if problems:
            code = "W-OVERSPEC" if any("over-specified" in p or "given twice" in p for p in problems) else ("W-MISSPEC" if any("under-specified" in p for p in problems) else "E-COLUMN")
            return B.failed(b, *problems, outlets=n_out, ctx=ctx, code=code)
        keys = self._column_outlet_keys(b, outs, len(cfg.draws))
        if keys is None:
            return B.failed(b, f"{b.label}: {len([k for k in outs])} outlet streams are connected but the column has an overhead, a bottoms and {len(cfg.draws)} side draw(s)", outlets=n_out, ctx=ctx, code="W-CONN")
        tol = min(float(self.opts["tolerance"]) * 1e-2, 1e-8)

        def on_iter(it: int, residual: float, dT: float) -> None:
            self.ev.emit("solve.column.iteration", blockId=b.id, iteration=it, residual=residual, temperatureChange=dT)

        try:
            solver = col.Column(ctx.pp, cfg, b.label, tol=tol, on_iteration=on_iter, check=self.control.check)
            res = solver.solve()
        except col.ColumnError as e:
            return B.failed(b, str(e), outlets=n_out, ctx=ctx, code="E-COLUMN")
        except FlashError as e:
            return B.failed(b, f"{b.label}: {e}", outlets=n_out, ctx=ctx, code="E-FLASH")
        ctx.flash_count += res.iterations * cfg.N
        self.iterations = max(self.iterations, res.iterations)
        by_name = {p.name: p for p in res.products}
        states: list[B.StreamState] = []
        for key in keys:
            p = by_name.get(key)
            tot = float(p.n.sum()) if p is not None else 0.0
            if p is None or tot <= B.ZERO_FLOW:
                states.append(ctx.zero(p.T if p else 298.15, p.P if p else 101325.0))
            else:
                states.append(ctx.phase_stream(p.n, p.T, p.P, p.n / tot, p.phase))
        r = BlockResult(b.id, duty=res.Qr - res.Qc - sum(res.pa_duties), messages=list(res.messages))
        r.extra = {
            "stages": float(cfg.N), "condenser_duty": -res.Qc, "reboiler_duty": res.Qr,
            "material_error": res.material_error, "energy_error": res.energy_error,
            "model_type": cfg.model_type,
        }
        for k, q in enumerate(res.pa_duties):
            r.extra[f"pumparound_duty_{k + 1}"] = -q  # heat added to the process fluid, negative = removed
        if res.reflux_ratio is not None:
            r.extra["reflux_ratio"] = res.reflux_ratio
        if res.boilup_ratio is not None:
            r.extra["boilup_ratio"] = res.boilup_ratio
        if res.flooding_pct is not None and len(res.flooding_pct) > 0:
            r.extra["max_flooding_pct"] = float(np.max(res.flooding_pct))
        r.stages = self._stage_rows(ctx, res)
        warn: list[tuple[str, str, dict]] = []
        if not res.converged:
            warn.append(("W-NOCONV", "column", {"value": str(res.iterations), "limit": f"{res.residual:.3g}"}))
            r.status = "approximate"
        if res.energy_error > 1e-6 or res.material_error > 1e-6:
            warn.append(("W-COLUMN", f"{b.label}: balance closure is {max(res.energy_error, res.material_error):.2e}, worse than 1e-6", {"full": True}))
        for mw_msg in res.monitor_warnings:
            warn.append(("W-MONITOR", f"{b.label}: {mw_msg}", {"full": True}))
            r.messages.append(mw_msg)
        if res.flooding_pct is not None and float(np.max(res.flooding_pct)) > 85.0:
            max_f = float(np.max(res.flooding_pct))
            warn.append(("W-HYDRAULIC", f"{b.label}: peak tray flooding {max_f:.1f}% exceeds 85% design guideline", {"full": True}))
        return B.Outcome(states, r, warn)

    def _column_outlet_keys(self, b: Block, outs: list[Stream], n_draws: int) -> list[str] | None:
        keys: list[str | None] = []
        side = 0
        for s in outs:
            port = ((s.src.port if s.src else "") or "").lower()
            if port.startswith(("overhead", "distillate", "top", "vapour", "vapor")):
                keys.append("overhead")
            elif port.startswith(("bottom", "liquid")):
                keys.append("bottoms")
            elif port.startswith("side"):
                keys.append(f"side:{side}")
                side += 1
            else:
                keys.append(None)
        wanted = ["overhead", "bottoms"] + [f"side:{k}" for k in range(n_draws)]
        free = [k for k in wanted if k not in keys]
        out: list[str] = []
        for k in keys:
            if k is None:
                if not free:
                    return None
                k = free.pop(0)
            out.append(k)
        if len(set(out)) != len(out) or any(k not in wanted for k in out):
            return None
        return out

    def _stage_rows(self, ctx: B.Ctx, res: "col.ColumnResult") -> list[dict]:
        rows = []
        for j in range(len(res.T)):
            Lm, Vm = res.L[j] * res.mw_l[j] / 1000.0, res.V[j] * res.mw_v[j] / 1000.0  # kg/s
            k_map = {c: float(yj / xj) for c, xj, yj in zip(ctx.comp_ids, res.x[j], res.y[j]) if xj > 1e-15}
            row = {
                "stage": j + 1, "T": float(res.T[j]), "P": float(res.P[j]), "L": float(res.L[j]), "V": float(res.V[j]),
                "x": {c: float(v) for c, v in zip(ctx.comp_ids, res.x[j])}, "y": {c: float(v) for c, v in zip(ctx.comp_ids, res.y[j])}, "K": k_map,
                "efficiency": float(res.efficiency[j]), "h_liquid": float(res.h[j]), "H_vapour": float(res.H[j]),
                "rho_liquid": float(res.rho_l[j]), "rho_vapour": float(res.rho_v[j]), "mw_liquid": float(res.mw_l[j]), "mw_vapour": float(res.mw_v[j]),
                "liquid_volume_flow": float(Lm / res.rho_l[j]) if res.rho_l[j] > 0 else 0.0,
                "vapour_volume_flow": float(Vm / res.rho_v[j]) if res.rho_v[j] > 0 else 0.0,
            }
            if res.flooding_pct is not None:
                row["flooding_pct"] = float(res.flooding_pct[j])
            if res.stage_dp_Pa is not None:
                row["stage_dp_Pa"] = float(res.stage_dp_Pa[j])
            if res.downcomer_backup_pct is not None:
                row["downcomer_backup_pct"] = float(res.downcomer_backup_pct[j])
            rows.append(row)
        return rows

    # -- recycle loops ----------------------------------------------------
    def _choose_tears(self, comp: list[str], edges: list[_Edge], blocks: dict[str, Block]) -> list[str]:
        cand = sorted({e.stream for e in edges}, key=_idkey)
        def _tear_rank(e: _Edge) -> tuple[int, float]:
            src_b = blocks[e.src]
            if src_b.unit_op in ("recycle", "loop_closure"):
                prio = src_b.spec("priority")
                return (1, float(prio) if prio is not None else 0.0)
            return (0, 0.0)
        ranks = {e.stream: _tear_rank(e) for e in edges}
        for size in range(1, len(cand) + 1):
            combos = list(itertools.combinations(cand, size))
            combos.sort(key=lambda c: (-sum(ranks[s][0] for s in c), -sum(ranks[s][1] for s in c), [(_idkey(s)) for s in c]))
            for c in combos:
                rest = [e for e in edges if e.stream not in c]
                if topo_order(comp, rest) is not None:
                    return list(c)
        return cand

    def _recycle_loop_opts(self, tears: list[str], edges: list[_Edge], blocks: dict[str, Block]) -> tuple[int, float, str, float]:
        max_iter = int(self.opts["maxIterations"])
        tol = float(self.opts["tolerance"])
        explicit_accel = (self.model.solver_options or {}).get("recycleAcceleration")
        accel = str(explicit_accel).lower() if explicit_accel else "broyden"
        weight = 1.0
        for e in edges:
            if e.stream not in tears:
                continue
            b = blocks[e.src]
            if b.unit_op in ("recycle", "loop_closure"):
                mi = b.spec("max_iterations")
                if mi is not None and mi >= 1:
                    max_iter = int(mi)
                tl = b.spec("tolerance")
                if tl is not None and tl > 0:
                    tol = float(tl)
                wt = b.spec("weight")
                if wt is not None and 0.0 < wt <= 1.0:
                    weight = float(wt)
                acc_p = b.params.get("acceleration")
                if acc_p is not None and (acc_p.text or acc_p.value is not None):
                    accel = str(acc_p.text or acc_p.value).strip().lower()
                break
        return max_iter, tol, accel, weight

    def _solve_loop(self, comp: list[str], edges: list[_Edge], blocks: dict[str, Block]) -> None:
        ctx = self.ctx
        assert ctx is not None
        tears = self._choose_tears(comp, edges, blocks)
        order = topo_order(comp, [e for e in edges if e.stream not in tears]) or comp
        max_iter, tol, accel, weight = self._recycle_loop_opts(tears, edges, blocks)
        # initial guess: zero flow at ambient conditions (the usual "no recycle yet" start)
        guess = {t: ctx.zero() for t in tears}
        u_prev = r_prev = None
        x_prev = g_prev = None
        Hinv: np.ndarray | None = None
        best = float("inf")
        src_of = {e.stream: e.src for e in edges}
        first_index = self.index
        residual = float("inf")
        new: dict[str, B.StreamState] = dict(guess)
        for it in range(1, max_iter + 1):
            self.control.check()
            self.iterations = max(self.iterations, it)
            self.tears_active.update(guess)
            computed: dict[str, B.StreamState] = {}
            self.index = first_index  # a repeated pass reuses the loop's block indices
            for bid in order:
                self._solve_block(blocks[bid], set(tears), computed)
            new = {t: computed.get(t) or ctx.zero() for t in tears}
            x = np.concatenate([self._vec(guess[t]) for t in tears])
            g = np.concatenate([self._vec(new[t]) for t in tears])
            scale = np.maximum(np.abs(x), np.concatenate([self._scale(guess[t], new[t]) for t in tears]))
            residual = float(np.max(np.abs(g - x) / scale)) if len(x) else 0.0
            self.ev.emit("solve.recycle.iteration", blockId=src_of[tears[0]], iteration=it, residual=residual)
            if residual < tol:
                self.max_residual = max(self.max_residual, residual)
                for t in tears:
                    self.states[t] = new[t]
                    self.tears_active.pop(t, None)
                    br = self.block_results.get(src_of[t])
                    if br is not None:
                        br.extra["iterations"] = float(it)
                        br.extra["residual"] = float(residual)
                return
            if it == 1 or accel == "direct":
                nxt = g
            elif accel == "wegstein":
                if x_prev is not None and g_prev is not None:
                    dx = x - x_prev
                    dg = g - g_prev
                    nxt = np.empty_like(g)
                    for i in range(len(g)):
                        if abs(dx[i]) > 1e-14:
                            s = dg[i] / dx[i]
                            if abs(s - 1.0) > 1e-12:
                                q = max(-5.0, min(0.0, s / (s - 1.0)))
                                nxt[i] = q * x[i] + (1.0 - q) * g[i]
                            else:
                                nxt[i] = g[i]
                        else:
                            nxt[i] = g[i]
                else:
                    nxt = g
            else:
                if it == 2:
                    sc = np.maximum(np.maximum(np.abs(x), np.abs(g)), scale)  # fixed scaling of the variables from here on
                u = x / sc
                r = (g - x) / sc
                if it == 2:
                    nxt_u = u + r
                else:
                    if residual > 10.0 * best:  # the model jumped (a phase change): forget the slope and start over
                        Hinv = None
                    elif Hinv is not None and u_prev is not None:
                        du, dr = u - u_prev, r - r_prev
                        Hdr = Hinv @ dr
                        denom = float(du @ Hdr)
                        if abs(denom) > 1e-14 * max(1.0, float(np.linalg.norm(du) * np.linalg.norm(Hdr))):
                            Hinv = Hinv + np.outer(du - Hdr, du @ Hinv) / denom
                    if Hinv is None:
                        Hinv = -np.eye(len(u))
                    step = -Hinv @ r
                    big = float(np.max(np.abs(step), initial=0.0))
                    if big > 5.0:  # trust region: never move a scaled variable by more than 5 of its own sizes
                        step *= 5.0 / big
                    nxt_u = u + step
                u_prev, r_prev = u, r
                nxt = nxt_u * sc
            if weight < 1.0:
                nxt = weight * nxt + (1.0 - weight) * x
            x_prev, g_prev = x, g
            best = min(best, residual) if it > 1 else float("inf")
            guess = self._unvec(nxt, tears, new)
        # not converged
        self.max_residual = max(self.max_residual, residual)
        for t in tears:
            self.states[t] = new[t]
            self.tears_active.pop(t, None)
            br = self.block_results.get(src_of[t])
            if br is not None:
                br.extra["iterations"] = float(max_iter)
                br.extra["residual"] = float(residual)
        self.warn("W-NOCONV", ", ".join(blocks[b].label for b in comp), "recycle", str(max_iter), f"{residual:.3g}")
        for b in comp:
            r = self.block_results.get(b)
            if r is not None and r.status == "solved":
                r.status = "approximate"
                r.messages.append(f"recycle loop did not converge (residual {residual:.3g})")

    def _vec(self, st: B.StreamState) -> np.ndarray:
        return np.concatenate([st.n, [st.T, st.P]])

    def _scale(self, a: B.StreamState, b: B.StreamState) -> np.ndarray:
        big = max(float(np.max(a.n, initial=0.0)), float(np.max(b.n, initial=0.0)), 1e-9)
        return np.concatenate([np.full(len(a.n), 1e-4 * big + 1e-12), [1.0, 1.0]])

    def _unvec(self, v: np.ndarray, tears: list[str], like: dict[str, B.StreamState]) -> dict[str, B.StreamState]:
        ctx = self.ctx
        assert ctx is not None
        out, k = {}, 0
        for t in tears:
            n = np.maximum(v[k : k + ctx.N], 0.0)
            T, P = float(v[k + ctx.N]), float(v[k + ctx.N + 1])
            k += ctx.N + 2
            ref = like[t]
            if n.sum() <= B.ZERO_FLOW:
                out[t] = ctx.zero(ref.T, ref.P)
            else:
                T = min(max(T, 100.0), 1500.0)
                P = max(P, 1000.0)
                try:
                    out[t] = ctx.stream(n, T, P)
                except FlashError:
                    out[t] = ref
        return out

    # -- results ----------------------------------------------------------
    def _collect_stream_results(self) -> None:
        ctx = self.ctx
        for s in self.model.streams:
            if s.role != "material":
                continue
            st = self.states.get(s.id)
            if st is None or ctx is None:
                self.stream_results[s.id] = StreamResult(s.id, status="empty")
                continue
            r = StreamResult(s.id, status="solved", T=st.T, P=st.P, molar_flow=st.total, mass_flow=(st.total * st.fl.MW / 1000.0) if st.fl else 0.0)
            if st.fl is not None:
                z = st.z
                r.vapour_fraction = float(st.fl.VF)
                r.composition = {cid: float(zi) for cid, zi in zip(ctx.comp_ids, z)}
                r.extra = stream_props.compute_stream_properties(ctx.comp_ids, ctx.pp, st)
            else:
                r.vapour_fraction = 0.0
                r.status = "solved"
                r.messages.append("zero flow")
            self.stream_results[s.id] = r
        # block status: approximate when the package is only a screening model for this mixture
        approx = any(w.code == "W-RANGE" for w in self.warnings)
        if approx:
            for br in self.block_results.values():
                if br.status == "solved":
                    br.status = "approximate"
            for sr in self.stream_results.values():
                if sr.status == "solved":
                    sr.status = "approximate"

    # -- R17 logic & sheet connectors ------------------------------------
    def _logic_env(self, b: Block) -> dict[str, float]:
        env: dict[str, float] = {}
        for sid, st in self.states.items():
            s_obj = self.streams_by_id.get(sid)
            prefix = (s_obj.label if s_obj else sid).replace("-", "_").replace(" ", "_")
            env[f"{prefix}_T"] = float(st.T)
            env[f"{prefix}_P"] = float(st.P)
            env[f"{prefix}_F"] = float(st.total)
            env.setdefault("T", float(st.T))
            env.setdefault("P", float(st.P))
            env.setdefault("molar_flow", float(st.total))
        for bid, br in self.block_results.items():
            blk = self.blocks_by_id.get(bid)
            prefix = (blk.label if blk else bid).replace("-", "_").replace(" ", "_")
            if br.duty is not None:
                env[f"{prefix}_duty"] = float(br.duty)
            if br.power is not None:
                env[f"{prefix}_power"] = float(br.power)
        return env

    def _apply_logic_target(self, b: Block, out: B.Outcome) -> None:
        if out.result.status == "failed" or "calculated_value" not in out.result.extra:
            return
        val = float(out.result.extra["calculated_value"])
        t_blk = B._read_str_param(b, "target_block")
        t_par = B._read_str_param(b, "target_param")
        if t_blk and t_par:
            target = next((blk for blk in self.blocks_by_id.values() if blk.id == t_blk or blk.label == t_blk), None)
            if target is not None:
                from .contract import Param
                target.params[t_par] = Param(t_par, val, "", "user_specified")

    def _solve_sheet_connector(self, ctx: B.Ctx, b: Block, ins: list[B.StreamState], outs: list[Stream]) -> B.Outcome:
        pair_key = B._read_str_param(b, "pair_id", "pair_name") or b.label
        if ins:
            self.sheet_handoffs[pair_key] = ins[0]
            return B.solve_sheet_connector(ctx, b, ins)
        handoff = self.sheet_handoffs.get(pair_key)
        if handoff is None:
            return B.Outcome([ctx.zero()] if outs else [], BlockResult(b.id, extra={"sheet_connector": 1.0}))
        thresh = b.spec("mapping_threshold")
        if thresh is None:
            thresh = 1e-6
        cmap_raw = B._read_str_param(b, "component_map")
        warn: list[tuple[str, str, dict]] = []
        if cmap_raw:
            mapped = {x.strip() for x in cmap_raw.split(",") if x.strip()}
            z = handoff.z
            for cid, zi in zip(ctx.comp_ids, z):
                if float(zi) > float(thresh) and cid not in mapped:
                    warn.append(("W-SHEETMAP", f"{b.label}: component '{cid}' ({float(zi):.3g}) exceeds mapping threshold {thresh:.3g} and is unmapped", {"full": True}))
        return B.Outcome([handoff], BlockResult(b.id, extra={"sheet_connector": 1.0}), warn)

    def _measure_target(self, obj_name: str, prop_name: str) -> float | None:
        for sid, st in self.states.items():
            s = self.streams_by_id.get(sid)
            if sid == obj_name or (s and s.label == obj_name):
                if prop_name in ("T", "temperature"):
                    return float(st.T)
                if prop_name in ("P", "pressure"):
                    return float(st.P)
                if prop_name in ("molar_flow", "molarFlow", "flow"):
                    return float(st.total)
                if prop_name in ("vapour_fraction", "vapourFraction", "VF") and st.fl is not None:
                    return float(st.fl.VF)
        for bid, br in self.block_results.items():
            blk = self.blocks_by_id.get(bid)
            if bid == obj_name or (blk and blk.label == obj_name):
                if prop_name == "duty" and br.duty is not None:
                    return float(br.duty)
                if prop_name == "power" and br.power is not None:
                    return float(br.power)
                if prop_name in br.extra:
                    return float(br.extra[prop_name])
        return None

    def _run_feedback_solvers(self, comps: list[list[str]], edges: list[_Edge], blocks: dict[str, Block]) -> None:
        from .contract import Param
        for b in sorted(blocks.values(), key=lambda blk: _idkey(blk.id)):
            if b.unit_op != "solver":
                continue
            adj_blk_name = B._read_str_param(b, "adjusted_block")
            adj_param = B._read_str_param(b, "adjusted_param")
            meas_obj = B._read_str_param(b, "measured_object")
            meas_prop = B._read_str_param(b, "measured_property")
            if not (adj_blk_name and adj_param and meas_obj and meas_prop):
                mon = B._read_str_param(b, "measured_moniker")
                if mon and mon.startswith("risol://"):
                    parts = mon[len("risol://"):].split("/")
                    if len(parts) >= 4:
                        meas_obj = meas_obj or parts[1]
                        meas_prop = meas_prop or parts[3]
            target_val = b.spec("target_value")
            if not (adj_blk_name and adj_param and meas_obj and meas_prop and target_val is not None):
                continue
            adj_blk = next((blk for blk in blocks.values() if blk.id == adj_blk_name or blk.label == adj_blk_name), None)
            if adj_blk is None:
                continue
            lo = b.spec("min_bound")
            hi = b.spec("max_bound")
            max_it = int(b.spec("max_iterations") or 20)
            tol = float(b.spec("tolerance") or 1e-4)
            x0 = adj_blk.spec(adj_param)
            if x0 is None:
                x0 = 0.5 * (lo + hi) if (lo is not None and hi is not None) else 300.0

            def eval_at(x: float) -> float | None:
                if lo is not None:
                    x = max(x, float(lo))
                if hi is not None:
                    x = min(x, float(hi))
                adj_blk.params[adj_param] = Param(adj_param, x, "", "user_specified")
                for comp in comps:
                    cyc = len(comp) > 1 or any(e.src == comp[0] and e.dst == comp[0] for e in edges)
                    if not cyc:
                        self._solve_block(blocks[comp[0]])
                    else:
                        self._solve_loop(comp, [e for e in edges if e.src in comp and e.dst in comp], blocks)
                mv = self._measure_target(meas_obj, meas_prop)
                return None if mv is None else (mv - float(target_val))

            f0 = eval_at(x0)
            if f0 is None:
                continue
            if abs(f0) <= tol:
                self.block_results[b.id] = BlockResult(b.id, extra={"adjusted_value": x0, "measured_value": float(target_val) + f0, "residual": abs(f0), "iterations": 1.0})
                continue
            step = max(abs(x0) * 0.05, 1.0)
            x1 = x0 + step
            if hi is not None and x1 > float(hi):
                x1 = x0 - step
            f1 = eval_at(x1)
            if f1 is None:
                continue
            it_used = 2
            while it_used < max_it and abs(f1) > tol:
                self.control.check()
                if abs(f1 - f0) < 1e-14:
                    break
                x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
                if lo is not None:
                    x2 = max(x2, float(lo))
                if hi is not None:
                    x2 = min(x2, float(hi))
                if abs(x2 - x1) < 1e-12:
                    break
                x0, f0 = x1, f1
                x1 = x2
                f1 = eval_at(x1)
                if f1 is None:
                    break
                it_used += 1
            res_abs = abs(f1) if f1 is not None else abs(f0)
            self.max_residual = max(self.max_residual, res_abs)
            self.iterations = max(self.iterations, it_used)
            self.block_results[b.id] = BlockResult(
                b.id,
                status="solved" if res_abs <= tol else "approximate",
                extra={"adjusted_value": x1, "measured_value": float(target_val) + (f1 or 0.0), "residual": res_abs, "iterations": float(it_used)},
            )


class _InputError(Exception):
    pass
