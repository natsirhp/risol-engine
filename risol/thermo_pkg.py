"""Property package: Peng-Robinson, SRK (with Peneloux volume translation) or NRTL, flashes TP / PH / PVF / TVF.

Methods and sources (SimData SD-6 registry, spec §10.6 / §10.8):

* Peng-Robinson EOS, D.-Y. Peng and D. B. Robinson, Ind. Eng. Chem. Fundam. 15 (1976) 59-64, with the
  1978 acentric-factor polynomial for omega > 0.49 (Robinson and Peng, GPA RR-28, 1978) as implemented in
  ``thermo`` 0.6.1 (MIT, Caleb Bell).
* SRK EOS, G. Soave, Chem. Eng. Sci. 27 (1972) 1197-1203.
* Peneloux volume translation, A. Peneloux, E. Rauzy, R. Freze, Fluid Phase Equilib. 8 (1982) 7-23:
  ``V = V_eos - c`` (so the molar enthalpy shifts by ``-c P``; entropy and K-values do not change). SRK: ``c = 0.40768 (R Tc / Pc) (0.29441 - Z_RA)`` (same paper). PR: the
  Jhaveri-Youngren form ``c = 0.50033 (R Tc / Pc) (0.25969 - Z_RA)`` (SPE 13118, 1984). ``Z_RA`` is the Rackett
  parameter from SimData. The shift changes the liquid density (and the enthalpy by ``-c P``); K-values are unchanged.
* Binary interaction parameters kij: PR uses the ChemSep table bundled with ``thermo`` (open data,
  e.g. CO2-CH4 = 0.0978). No open SRK table is bundled, so SRK uses kij = 0 (SimData SD-8 is schema-only).
* Ideal-gas heat capacity: ``thermo`` / ``chemicals`` library correlations (spec §10.6).
* Pure-component constants (Tc, Pc, omega, MW, Zra) come from SimData ``components.csv``.
* NRTL (stage E3): H. Renon and J. M. Prausnitz, AIChE J. 14 (1968) 135-144, with the ChemSep binary parameters bundled
  with ``thermo`` (``tau_ij = b_ij / T``, ``alpha_ij`` as tabulated; ChemSep database, R. Taylor and H. A. Kooijman).
  Liquid: ``GibbsExcessLiquid`` (Raoult-type with activity coefficients, pure vapour pressures and enthalpies of vaporisation
  from ``chemicals``); vapour: ideal gas. A pair without ChemSep parameters is refused (``PackageError``), never set to zero.

PH, PVF and TVF flashes are bracketed one-dimensional solves on top of the TP flash (spec §10.8), so
the iteration order is fixed and results are repeatable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from chemicals.utils import R
from scipy.optimize import brentq
from thermo import CEOSGas, CEOSLiquid, ChemicalConstantsPackage, FlashVL
from thermo.eos_mix import PRMIXTranslated, SRKMIXTranslated
from thermo.interaction_parameters import IPDB

from . import flash_algo, packages
from .simdata import Component

# 4-significant-figure relative tolerance on the constants thermo ships versus SimData (they share a source).
CONSTANT_DRIFT = 1e-3


class FlashError(RuntimeError):
    """A flash that did not converge or has no solution in the bracket."""


class PackageError(FlashError):
    """A property package that cannot be built for these components (missing parameters, declared-only method)."""


def package_code(name: str) -> tuple[str, bool]:
    """(code, recognised) for a package name from the model's environment: ``PR``, ``SRK``, ``NRTL``, ``AMINE`` or ``SOUR`` for
    the implemented packages of ``packages.PACKAGES``; an unknown or declared-only name gives ``("PR", False)``."""
    p = packages.resolve(name)
    if p is None or p.status != "implemented":
        return ("PR", False)
    return (p.code, True)


@dataclass
class FlashState:
    """The result of a flash of ``z`` (mole fractions) at ``T`` and ``P`` (SI)."""

    T: float
    P: float
    VF: float  # molar vapour fraction (1 = all vapour, 0 = all liquid)
    H: float  # J/mol, relative to the ideal gas at 298.15 K
    S: float  # J/mol/K
    z: np.ndarray
    x: np.ndarray | None  # liquid composition (None if no liquid)
    y: np.ndarray | None  # vapour composition (None if no vapour)
    MW: float  # g/mol, overall
    rho_liquid: float | None  # kg/m3 (with Peneloux shift), None if no liquid
    rho_vapour: float | None
    phases: str  # "vapour" | "liquid" | "two-phase"
    Z_liquid: float | None = None
    Z_vapour: float | None = None
    H_liquid: float | None = None
    H_vapour: float | None = None
    S_liquid: float | None = None
    S_vapour: float | None = None
    MW_liquid: float | None = None
    MW_vapour: float | None = None
    cp_liquid: float | None = None
    cp_vapour: float | None = None
    LF1: float | None = None
    LF2: float | None = None
    x2: np.ndarray | None = None
    rho_heavy_liquid: float | None = None
    Z_heavy_liquid: float | None = None
    H_heavy_liquid: float | None = None
    S_heavy_liquid: float | None = None
    MW_heavy_liquid: float | None = None
    cp_heavy_liquid: float | None = None
    speciation: dict[str, Any] | None = None
    extra: dict = field(default_factory=dict)


class PropertyPackage:
    def __init__(self, components: list[Component], package: str = "Peng-Robinson", peneloux: bool = True):
        self.components = list(components)
        self.N = len(components)
        self.code, self.recognised = package_code(package)
        self.package_name = {"PR": "Peng-Robinson", "SRK": "SRK", "NRTL": "NRTL"}.get(self.code, self.code)
        if self.code not in ("PR", "SRK", "NRTL"):
            raise PackageError(f"{self.code} is a reactive package: build it with reactive.make_package, not PropertyPackage.")
        self.peneloux = peneloux
        self.cas = [c.cas for c in components]
        self.MW = np.array([c.mw for c in components])  # g/mol
        self.messages: list[str] = []

        consts, props = ChemicalConstantsPackage.from_IDs(self.cas)
        self._check_constants(consts)
        # R26: pseudo-components with their own ideal-gas Cp polynomial replace the proxy's (same T limits)
        from thermo import HeatCapacityGas

        for i, c in enumerate(components):
            if c.cp_ig_abc is not None:
                proxy_cp = props.HeatCapacityGases[i]
                tmin = getattr(proxy_cp, "Tmin", None) or 50.0
                tmax = getattr(proxy_cp, "Tmax", None) or 3000.0
                a, b, cc = c.cp_ig_abc
                props.HeatCapacityGases[i] = HeatCapacityGas(poly_fit=(tmin, tmax, [cc, b, a]))
        self.cp_gases = props.HeatCapacityGases
        # SimData is the source of truth for the EOS inputs; thermo's own values are only a drift check.
        Tcs = [c.tc for c in components]
        Pcs = [c.pc for c in components]
        omegas = [c.omega for c in components]
        consts.Tcs, consts.Pcs, consts.omegas = Tcs, Pcs, omegas
        consts.MWs = [c.mw for c in components]
        self.constants = consts

        if self.code == "NRTL":
            liquid, gas = self._nrtl_phases(consts, props)
            self.kijs = np.zeros((self.N, self.N))
            self.cs = None
        else:
            kijs = self._kijs()
            cs = self._peneloux_shifts() if peneloux else None
            eos_kwargs = dict(Tcs=Tcs, Pcs=Pcs, omegas=omegas, kijs=kijs)
            eos_cls = PRMIXTranslated if self.code == "PR" else SRKMIXTranslated
            if cs is None:
                from thermo.eos_mix import PRMIX, SRKMIX

                eos_cls = PRMIX if self.code == "PR" else SRKMIX
            else:
                eos_kwargs["cs"] = cs
            self.kijs = np.array(kijs)
            self.cs = cs
            gas = CEOSGas(eos_cls, eos_kwargs=eos_kwargs, HeatCapacityGases=props.HeatCapacityGases)
            liquid = CEOSLiquid(eos_cls, eos_kwargs=eos_kwargs, HeatCapacityGases=props.HeatCapacityGases)
        self.flasher = FlashVL(consts, props, liquid=liquid, gas=gas)
        self.Tc_min = min(Tcs)

    # -- setup helpers ---------------------------------------------------
    def _nrtl_phases(self, consts, props):
        """NRTL liquid with ChemSep parameters and an ideal-gas vapour. Refuses a pair without parameters."""
        from thermo import GibbsExcessLiquid, IdealGas, NRTL

        N, cas = self.N, self.cas
        missing = [
            f"{self.components[i].id} / {self.components[j].id}"
            for i in range(N) for j in range(i + 1, N)
            if f"{cas[i]} {cas[j]}" not in IPDB.tables["ChemSep NRTL"]
        ]
        if missing:
            raise PackageError(
                "NRTL has no ChemSep binary parameters for: " + ", ".join(missing)
                + ". Parameters are never guessed; use Peng-Robinson for these pairs (screening) or add parameters with a source to SimData."
            )
        b = IPDB.get_ip_asymmetric_matrix("ChemSep NRTL", cas, "bij")
        a = IPDB.get_ip_asymmetric_matrix("ChemSep NRTL", cas, "alphaij")
        tau = [[[0.0, b[i][j], 0.0, 0.0, 0.0, 0.0] for j in range(N)] for i in range(N)]
        alpha = [[[a[i][j], 0.0] for j in range(N)] for i in range(N)]
        ge = NRTL(T=300.0, xs=[1.0 / N] * N, tau_coeffs=tau, alpha_coeffs=alpha)
        liquid = GibbsExcessLiquid(
            VaporPressures=props.VaporPressures, VolumeLiquids=props.VolumeLiquids, HeatCapacityGases=props.HeatCapacityGases,
            EnthalpyVaporizations=props.EnthalpyVaporizations, GibbsExcessModel=ge, equilibrium_basis="Psat", caloric_basis="Psat",
        )
        return liquid, IdealGas(HeatCapacityGases=props.HeatCapacityGases)

    def _check_constants(self, consts) -> None:
        for c, tc, pc, w in zip(self.components, consts.Tcs, consts.Pcs, consts.omegas):
            if c.family == "pseudo":  # R26: cut constants come from the model, the CAS is only the ideal-gas proxy
                continue
            for name, a, b in (("Tc", c.tc, tc), ("Pc", c.pc, pc), ("omega", c.omega, w)):
                if b and abs(a - b) > CONSTANT_DRIFT * abs(b) + 1e-4:
                    self.messages.append(f"{c.id}: SimData {name} = {a} differs from thermo's {b}; SimData is used.")

    def _kijs(self):
        if self.code == "PR":
            return IPDB.get_ip_asymmetric_matrix("ChemSep PR", self.cas, "kij")
        return [[0.0] * self.N for _ in range(self.N)]

    def _peneloux_shifts(self):
        cs = []
        a, b = (0.50033, 0.25969) if self.code == "PR" else (0.40768, 0.29441)
        for c in self.components:
            if c.zra is None:
                self.messages.append(f"{c.id}: no Rackett Z_RA in SimData; no Peneloux shift for this component.")
                cs.append(0.0)
            else:
                cs.append(a * R * c.tc / c.pc * (b - c.zra))
        return cs

    # -- state construction ----------------------------------------------
    @staticmethod
    def _safe_float(fn) -> float | None:
        try:
            v = float(fn())
            return v if np.isfinite(v) else None
        except Exception:
            return None

    def _phase_metrics(self, ph, comp: np.ndarray | None) -> dict[str, float | None]:
        if ph is None or comp is None:
            return {"mw": None, "rho": None, "Z": None, "H": None, "S": None, "Cp": None}
        mw = float(np.dot(comp, self.MW))
        rho_mol = self._safe_float(ph.rho)
        rho = (rho_mol * mw / 1000.0) if rho_mol is not None else None
        return {
            "mw": mw,
            "rho": rho,
            "Z": self._safe_float(ph.Z),
            "H": self._safe_float(ph.H),
            "S": self._safe_float(ph.S),
            "Cp": self._safe_float(ph.Cp),
        }

    def _attach_phase_fields(self, st: FlashState) -> FlashState:
        """Hook for subclasses (e.g. reactive aqueous packages) to enrich converged FlashState."""
        return st

    def _state(self, res, z: np.ndarray) -> FlashState:
        MW = float(np.dot(z, self.MW))
        gas = getattr(res, "gas", None)  # thermo omits the attribute when a phase is absent
        liq = getattr(res, "liquid0", None)
        VF = float(res.VF) if res.VF is not None else (1.0 if gas is not None and liq is None else 0.0)
        if gas is not None and liq is None:
            VF = 1.0
        elif liq is not None and gas is None:
            VF = 0.0
        x = np.array(liq.zs, dtype=float) if liq is not None else None
        y = np.array(gas.zs, dtype=float) if gas is not None else None
        lm = self._phase_metrics(liq, x)
        vm = self._phase_metrics(gas, y)
        phases = "two-phase" if (liq is not None and gas is not None) else ("vapour" if gas is not None else "liquid")
        return self._attach_phase_fields(FlashState(
            T=float(res.T), P=float(res.P), VF=VF, H=float(res.H()), S=float(res.S()), z=np.array(z, dtype=float), x=x, y=y, MW=MW,
            rho_liquid=lm["rho"], rho_vapour=vm["rho"], phases=phases,
            Z_liquid=lm["Z"], Z_vapour=vm["Z"],
            H_liquid=lm["H"], H_vapour=vm["H"],
            S_liquid=lm["S"], S_vapour=vm["S"],
            MW_liquid=lm["mw"], MW_vapour=vm["mw"],
            cp_liquid=lm["Cp"], cp_vapour=vm["Cp"],
        ))

    @staticmethod
    def _normalise(z) -> np.ndarray:
        z = np.array(z, dtype=float)
        s = z.sum()
        if s <= 0:
            raise FlashError("The composition adds up to zero.")
        return z / s

    # -- flashes ---------------------------------------------------------
    def flash_tp(self, T: float, P: float, z) -> FlashState:
        """TP flash. ``thermo``'s flasher first; if it gives up (it can near a bubble point) the engine's own
        Michelsen / Rachford-Rice / successive-substitution flash (flash_algo.py) takes over."""
        z = self._normalise(z)
        try:
            res = self.flasher.flash(T=T, P=P, zs=list(z))
            return self._state(res, z)
        except Exception as first:
            try:
                return self._own_tp(T, P, z)
            except Exception as e:
                raise FlashError(f"TP flash failed at T = {T:.2f} K, P = {P:.0f} Pa: {first}; fallback: {e}") from e

    # -- own flash (fallback and cross-check) -----------------------------
    def _lnphi(self, kind: str, T, P, x):
        ph = (self.flasher.liquid if kind == "l" else self.flasher.gas).to(T=T, P=P, zs=list(x))
        return np.array(ph.lnphis())

    def phase_props(self, kind: str, T: float, P: float, x) -> tuple[np.ndarray, float, float]:
        """One phase of fixed composition, no equilibrium: ``(ln phi_i, molar enthalpy J/mol, mass density kg/m3)``.
        ``kind`` is ``"l"`` (liquid-like EOS root) or ``"g"`` (vapour-like root). Used by the column, where every stage
        has its own liquid and vapour composition. Same enthalpy basis as the flashes (``FlashState.H``)."""
        x = self._normalise(x)
        ph = (self.flasher.liquid if kind in ("l", "liquid") else self.flasher.gas).to(T=T, P=P, zs=list(x))
        return np.array(ph.lnphis()), float(ph.H()), float(ph.rho() * float(np.dot(x, self.MW)) / 1000.0)

    def _lnphi_stable(self, T, P, x):
        """ln phi of the more stable of the liquid-like and vapour-like roots at composition ``x``."""
        ll, lg = self._lnphi("l", T, P, x), self._lnphi("g", T, P, x)
        lx = np.log(np.maximum(x, 1e-300))
        return ll if float(np.dot(x, ll + lx)) <= float(np.dot(x, lg + lx)) else lg

    def own_tp(self, T: float, P: float, z) -> FlashState:
        """The engine's own TP flash (also used by the validation to cross-check ``thermo``)."""
        return self._own_tp(T, P, self._normalise(z))

    def _own_tp(self, T, P, z) -> FlashState:
        Tc = [c.tc for c in self.components]
        Pc = [c.pc for c in self.components]
        om = [c.omega for c in self.components]
        Kw = flash_algo.wilson_k(T, P, Tc, Pc, om)
        zz = np.maximum(z, 1e-300)
        ll, lg = self._lnphi("l", T, P, zz), self._lnphi("g", T, P, zz)
        lz = np.log(zz)
        g_l, g_g = float(np.dot(z, ll + lz)), float(np.dot(z, lg + lz))
        ref_is_liquid = g_l <= g_g
        ref = ll if ref_is_liquid else lg
        # Vapour-liquid equilibrium only: a vapour phase may appear in a liquid and a liquid in a vapour, but a second liquid
        # (a spurious liquid-liquid split that a cubic EOS with kij = 0 predicts for water + organics) is not considered; three-phase
        # flashes are a later step (spec §10.8).
        trial_kind = "g" if ref_is_liquid else "l"
        stable, trial = flash_algo.stability(zz, T, P, ref, lambda y: self._lnphi(trial_kind, T, P, y), Kw)
        if stable:
            return self._state_phases(T, P, z, self._single_phase_vf(T, P, z, g_l, g_g), z, z)
        lnl = lambda x: self._lnphi("l", T, P, x)
        lng = lambda y: self._lnphi("g", T, P, y)
        last = None
        for K0 in (Kw, trial / zz, zz / trial):
            try:
                beta, x, y = flash_algo.two_phase(zz, T, P, lnl, lng, np.maximum(K0, 1e-12))
            except flash_algo.NoConvergence as e:
                last = e
                continue
            if np.max(np.abs(x - y)) < 1e-6:  # trivial solution
                last = flash_algo.NoConvergence("trivial solution")
                continue
            if beta <= 0.0 or beta >= 1.0:  # the two-phase solution is not physical: one phase
                return self._state_phases(T, P, z, self._single_phase_vf(T, P, z, g_l, g_g), z, z)
            return self._state_phases(T, P, z, beta, x, y)
        raise FlashError(f"own flash did not converge: {last}")

    def _single_phase_vf(self, T, P, z, g_l: float, g_g: float) -> float:
        """1.0 (vapour) or 0.0 (liquid) for a mixture that is one phase. With two real EOS roots the lower Gibbs energy
        decides; with a single root the cubic itself says whether it is the vapour-like or the liquid-like one."""
        ph = self.flasher.gas.to(T=T, P=P, zs=list(z))
        ph_l = self.flasher.liquid.to(T=T, P=P, zs=list(z))
        if abs(float(ph.Z()) - float(ph_l.Z())) < 1e-9:  # one root only
            return 0.0 if "l" in str(getattr(ph.eos_mix, "phase", "l")).lower() and "g" not in str(ph.eos_mix.phase).lower() else 1.0
        return 0.0 if g_l <= g_g else 1.0

    def _state_phases(self, T, P, z, beta, x, y) -> FlashState:
        """A state from converged phase compositions (``beta`` = 0 or 1 for a single phase)."""
        x_arr = np.array(x, dtype=float) if beta < 1.0 else None
        y_arr = np.array(y, dtype=float) if beta > 0.0 else None
        liq = self.flasher.liquid.to(T=T, P=P, zs=list(x_arr)) if x_arr is not None else None
        gas = self.flasher.gas.to(T=T, P=P, zs=list(y_arr)) if y_arr is not None else None
        lm = self._phase_metrics(liq, x_arr)
        vm = self._phase_metrics(gas, y_arr)
        H = (beta * (vm["H"] or 0.0)) + ((1.0 - beta) * (lm["H"] or 0.0))
        S = (beta * (vm["S"] or 0.0)) + ((1.0 - beta) * (lm["S"] or 0.0))
        MW = float(np.dot(z, self.MW))
        return self._attach_phase_fields(FlashState(
            T=float(T), P=float(P), VF=float(beta), H=float(H), S=float(S), z=np.array(z, dtype=float),
            x=x_arr, y=y_arr, MW=MW,
            rho_liquid=lm["rho"], rho_vapour=vm["rho"],
            phases="two-phase" if (liq is not None and gas is not None) else ("vapour" if gas is not None else "liquid"),
            Z_liquid=lm["Z"], Z_vapour=vm["Z"],
            H_liquid=lm["H"], H_vapour=vm["H"],
            S_liquid=lm["S"], S_vapour=vm["S"],
            MW_liquid=lm["mw"], MW_vapour=vm["mw"],
            cp_liquid=lm["Cp"], cp_vapour=vm["Cp"],
            extra={"engine": "own"},
        ))

    def flash_ph(self, P: float, H: float, z, T_guess: float = 300.0) -> FlashState:
        """Temperature at which the mixture has molar enthalpy ``H`` (J/mol) at pressure ``P``."""
        z = self._normalise(z)

        def f(T):
            return self.flash_tp(T, P, z).H - H

        lo, hi = self._bracket(f, T_guess)
        T = brentq(f, lo, hi, xtol=1e-9, rtol=1e-12, maxiter=200)
        res = self.flash_tp(T, P, z)
        if abs(res.H - H) > max(1e-6 * abs(H), 1e-3):
            # brentq stopped at a jump of H(T): no vapour-liquid state has this enthalpy (typically a liquid-liquid
            # split that cubic EOS with kij = 0 predict for water + organics; three-phase flashes are a later step).
            raise FlashError(
                f"no vapour-liquid state at P = {P:.0f} Pa has H = {H:.1f} J/mol: the model's enthalpy jumps near T = {T:.2f} K "
                "(the mixture is outside what a two-phase cubic EOS flash can describe)"
            )
        return res

    def _bracket(self, f, T0: float):
        """Expand a temperature interval around ``T0`` until ``f`` changes sign (f increases with T)."""
        T0 = min(max(T0, 120.0), 1500.0)
        lo, hi = T0, T0
        f0 = f(T0)
        if f0 == 0.0:
            return T0 - 1e-6, T0 + 1e-6
        step = 20.0
        for _ in range(40):
            if f0 > 0:  # too hot: go down
                lo = max(lo - step, 60.0)
                fl = self._safe(f, lo)
                if fl is not None and fl < 0:
                    return lo, hi
                hi = min(hi, lo + step) if fl is None else hi
            else:
                hi = min(hi + step, 2500.0)
                fh = self._safe(f, hi)
                if fh is not None and fh > 0:
                    return lo, hi
            step *= 1.6
        raise FlashError("No temperature between 60 K and 2500 K gives the requested enthalpy.")

    @staticmethod
    def _safe(f, T):
        try:
            return f(T)
        except FlashError:
            return None

    def flash_pvf(self, P: float, VF: float, z) -> FlashState:
        z = self._normalise(z)
        try:
            res = self.flasher.flash(P=P, VF=VF, zs=list(z))
            return self._state(res, z)
        except Exception as e:
            try:
                return self._pvf_by_scan(P, VF, z)
            except Exception as e2:
                raise FlashError(f"PVF flash failed at P = {P:.0f} Pa, VF = {VF}: {e}; fallback: {e2}") from e

    def _pvf_by_scan(self, P: float, VF: float, z) -> FlashState:
        """Fallback when ``thermo``'s PVF flash gives up: scan the TP flash over temperature for the bubble point (VF = 0), the dew
        point (VF = 1) or the temperature of the requested vapour fraction, then bisect."""
        Tlo, Thi = max(120.0, 0.35 * self.Tc_min), 1.6 * max(c.tc for c in self.components)
        grid = np.linspace(Tlo, Thi, 90)
        vf = [self.flash_tp(float(T), P, z).VF for T in grid]
        if VF <= 0.0:
            k = next((i for i, v in enumerate(vf) if v > 0.0), None)
            test = lambda T: self.flash_tp(T, P, z).VF > 0.0
        elif VF >= 1.0:
            k = next((i for i, v in enumerate(vf) if v >= 1.0 - 1e-12), None)
            test = lambda T: self.flash_tp(T, P, z).VF >= 1.0 - 1e-12
        else:
            k = next((i for i, v in enumerate(vf) if v >= VF), None)
            test = None
        if k is None or k == 0:
            raise FlashError("no bubble / dew point in the temperature range of the components")
        lo, hi = float(grid[k - 1]), float(grid[k])
        if test is None:
            T = brentq(lambda T: self.flash_tp(T, P, z).VF - VF, lo, hi, xtol=1e-9, rtol=1e-12, maxiter=200)
        else:
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (lo, mid) if test(mid) else (mid, hi)
            T = 0.5 * (lo + hi)
            T += 2e-6 if VF <= 0.0 else -2e-6  # just inside the two-phase region, so the incipient phase has a composition
        return self.flash_tp(T, P, z)

    def flash_tvf(self, T: float, VF: float, z) -> FlashState:
        z = self._normalise(z)
        try:
            res = self.flasher.flash(T=T, VF=VF, zs=list(z))
            return self._state(res, z)
        except Exception as e:
            raise FlashError(f"TVF flash failed at T = {T:.2f} K, VF = {VF}: {e}") from e

    def flash_ps(self, P: float, S: float, z, T_guess: float = 300.0) -> FlashState:
        z = self._normalise(z)

        def f(T):
            return self.flash_tp(T, P, z).S - S

        lo, hi = self._bracket(f, T_guess)
        T = brentq(f, lo, hi, xtol=1e-9, rtol=1e-12, maxiter=200)
        return self.flash_tp(T, P, z)

    def _bracket_p(self, f, P_guess: float) -> tuple[float, float]:
        p0 = min(max(P_guess, 1e3), 2e7)
        pts = sorted({1e3, 1e4, 5e4, 101325.0, 5e5, 1e6, 3e6, 1e7, 3e7, p0, 0.5 * p0, 2.0 * p0})
        vals = []
        for p in pts:
            try:
                vals.append((p, f(p)))
            except FlashError:
                vals.append((p, None))
        for (p1, v1), (p2, v2) in zip(vals, vals[1:]):
            if v1 is not None and v2 is not None and v1 * v2 <= 0:
                return p1, p2
        raise FlashError("target value is outside the 1 kPa..30 MPa pressure range or in a flat two-phase plateau")

    def flash_th(self, T: float, H: float, z, P_guess: float = 101325.0) -> FlashState:
        z = self._normalise(z)

        def f(P):
            return self.flash_tp(T, P, z).H - H

        lo, hi = self._bracket_p(f, P_guess)
        try:
            P = brentq(f, lo, hi, xtol=1e-4, rtol=1e-9, maxiter=200)
        except Exception as e:
            raise FlashError(f"TH flash failed at T = {T:.2f} K, H = {H:.1f} J/mol: {e}") from e
        return self.flash_tp(T, P, z)

    def flash_ts(self, T: float, S: float, z, P_guess: float = 101325.0) -> FlashState:
        z = self._normalise(z)

        def f(P):
            return self.flash_tp(T, P, z).S - S

        lo, hi = self._bracket_p(f, P_guess)
        try:
            P = brentq(f, lo, hi, xtol=1e-4, rtol=1e-9, maxiter=200)
        except Exception as e:
            raise FlashError(f"TS flash failed at T = {T:.2f} K, S = {S:.2f} J/(mol*K): {e}") from e
        return self.flash_tp(T, P, z)

    def std_liquid_molar_volumes(self) -> np.ndarray:
        """Pure-component standard liquid molar volume (m3/mol) at 60 F (288.7056 K), 1 atm (GPA 8173)."""
        cached = getattr(self, "_std_liq_vols", None)
        if cached is not None:
            return cached
        vols = np.zeros(len(self.components), dtype=float)
        stp_vols = getattr(self.constants, "Vml_STPs", None)
        for i, c in enumerate(self.components):
            v = stp_vols[i] if stp_vols is not None and i < len(stp_vols) else None
            if v is None or not np.isfinite(v) or v <= 0.0:
                x_pure = np.zeros(len(self.components), dtype=float)
                x_pure[i] = 1.0
                try:
                    _, _, rho = self.phase_props("l", 288.7056, 101325.0, x_pure)
                    v = (c.mw / 1000.0) / max(rho, 1.0)
                except Exception:
                    v = c.vc if c.vc and c.vc > 0 else (c.mw / 1000.0) / 800.0
            vols[i] = float(v)
        self._std_liq_vols = vols
        return vols

    def std_liquid_molar_volume_mix(self, z) -> float:
        z = self._normalise(z)
        return float(np.dot(z, self.std_liquid_molar_volumes()))

    def flash_tp_vlle(self, T: float, P: float, z) -> FlashState:
        """Three-phase VLLE isothermal flash (Vapour + Light Liquid + Heavy Liquid).

        Tests liquid-liquid stability of the liquid phase via Michelsen TPD, then solves
        3-phase Rachford-Rice / Gibbs dual minimization and sorts liquids by mass density
        (light_liquid rho <= heavy_liquid rho).
        """
        z = self._normalise(z)
        fl2 = self.flash_tp(T, P, z)
        if fl2.x is None or self.N < 2:
            fl2.LF1 = 1.0 - float(fl2.VF) if fl2.x is not None else 0.0
            fl2.LF2 = 0.0
            return fl2

        from scipy.optimize import minimize

        def lnphi_l(xv: np.ndarray) -> np.ndarray:
            arr, _, _ = self.phase_props("l", T, P, np.maximum(xv, 1e-16))
            return arr

        def lnphi_g(yv: np.ndarray) -> np.ndarray:
            arr, _, _ = self.phase_props("g", T, P, np.maximum(yv, 1e-16))
            return arr

        x0 = np.maximum(fl2.x, 1e-16)
        x0 = x0 / x0.sum()
        mu_ref = np.log(x0) + lnphi_l(x0)

        # Smart TPD seed trials: every pure-component edge + aqueous/non-aqueous seeds
        seeds: list[np.ndarray] = []
        for i in range(self.N):
            e = np.full(self.N, 1e-3 / max(self.N - 1, 1), dtype=float)
            e[i] = 1.0 - 1e-3
            seeds.append(e)
        # Aqueous vs non-aqueous seed split when water is present
        aq_mask = np.array([c.id.lower() in ("water", "h2o") or "water" in c.name.lower() for c in self.components], dtype=bool)
        if np.any(aq_mask) and np.any(~aq_mask):
            s_hc = np.where(aq_mask, 1e-4, np.maximum(x0, 1e-4))
            seeds.append(s_hc / s_hc.sum())
            s_aq = np.where(aq_mask, 1.0, 1e-4)
            seeds.append(s_aq / s_aq.sum())

        best_tpd = 0.0
        best_w: np.ndarray | None = None
        for seed in seeds:
            w = seed.copy()
            for _ in range(18):
                lp = lnphi_l(w)
                w_new = np.exp(np.clip(mu_ref - lp, -60.0, 60.0))
                s_w = float(w_new.sum())
                if s_w <= 0:
                    break
                tpd = 1.0 - s_w
                w = w_new / max(s_w, 1e-30)
                if np.max(np.abs(w - seed)) < 1e-8 and _ > 3:
                    break
            # Exact dimensionless TPD: sum(w * (ln w + lnphi(w) - mu_ref))
            lp_f = lnphi_l(w)
            tpd_exact = float(np.dot(w, np.log(np.maximum(w, 1e-300)) + lp_f - mu_ref))
            if tpd_exact < best_tpd and float(np.max(np.abs(w - x0))) > 1e-2:
                best_tpd = tpd_exact
                best_w = w.copy()

        if best_w is None or best_tpd >= -1e-6:
            fl2.LF1 = 1.0 - float(fl2.VF)
            fl2.LF2 = 0.0
            return fl2

        # 3-phase equilibrium: Michelsen convex dual Rachford-Rice + damped SS loop
        x1 = x0.copy()
        x2 = best_w.copy()
        y = np.maximum(fl2.y if fl2.y is not None else z, 1e-16)
        y = y / y.sum()
        bv = max(float(fl2.VF), 0.0)
        bl2 = 0.5 * (1.0 - bv)
        include_v = fl2.VF > 1e-9

        lp1 = lnphi_l(x1)
        lp2 = lnphi_l(x2)
        lpg = lnphi_g(y)
        for _ in range(45):
            K2 = np.exp(np.clip(lp1 - lp2, -40.0, 40.0))
            Kv = np.exp(np.clip(lp1 - lpg, -40.0, 40.0)) if include_v else np.full(self.N, 1e-12)

            if include_v:
                def dual(v):
                    b_v, b_2 = float(v[0]), float(v[1])
                    if b_v < 0.0 or b_2 < 0.0 or b_v + b_2 > 1.0 - 1e-12:
                        return 1e12
                    denom = np.maximum(1.0 + b_v * (Kv - 1.0) + b_2 * (K2 - 1.0), 1e-30)
                    return -float(np.dot(z, np.log(denom)))
                opt = minimize(dual, np.array([bv, bl2]), bounds=[(0.0, 1.0), (0.0, 1.0)], method="L-BFGS-B")
                bv, bl2 = float(opt.x[0]), float(opt.x[1])
                if bv + bl2 > 1.0 - 1e-12:
                    s_b = bv + bl2
                    bv, bl2 = bv / s_b * 0.999999, bl2 / s_b * 0.999999
            else:
                bv = 0.0
                # 1D Rachford-Rice between L1 and L2
                f_rr = lambda b: float(np.sum(z * (K2 - 1.0) / np.maximum(1.0 + b * (K2 - 1.0), 1e-30)))
                f0, f1 = f_rr(0.0), f_rr(1.0)
                if f0 > 0 > f1:
                    bl2 = float(brentq(f_rr, 0.0, 1.0, xtol=1e-11, maxiter=100))
                elif f0 <= 0:
                    bl2 = 0.0
                else:
                    bl2 = 1.0

            denom = np.maximum(1.0 + bv * (Kv - 1.0) + bl2 * (K2 - 1.0), 1e-30)
            x1_new = z / denom
            x2_new = x1_new * K2
            y_new = x1_new * Kv
            x1_new /= max(float(x1_new.sum()), 1e-30)
            x2_new /= max(float(x2_new.sum()), 1e-30)
            y_new /= max(float(y_new.sum()), 1e-30)

            err = max(float(np.max(np.abs(x1_new - x1))), float(np.max(np.abs(x2_new - x2))))
            x1 = 0.65 * x1_new + 0.35 * x1
            x2 = 0.65 * x2_new + 0.35 * x2
            y = 0.65 * y_new + 0.35 * y
            lp1, lp2 = lnphi_l(x1), lnphi_l(x2)
            if include_v:
                lpg = lnphi_g(y)
            if err < 1e-7 and _ > 4:
                break

        bl1 = max(1.0 - bv - bl2, 0.0)
        if bl1 <= 1e-7 or bl2 <= 1e-7 or float(np.max(np.abs(x1 - x2))) < 1e-3:
            fl2.LF1 = 1.0 - float(fl2.VF)
            fl2.LF2 = 0.0
            return fl2

        # Compute metrics for both liquid phases and assign light vs heavy by mass density
        ph1 = self.flasher.liquid.to(T=T, P=P, zs=list(x1))
        ph2 = self.flasher.liquid.to(T=T, P=P, zs=list(x2))
        m1 = self._phase_metrics(ph1, x1)
        m2 = self._phase_metrics(ph2, x2)
        if (m1["rho"] or 0.0) > (m2["rho"] or 0.0):
            x1, x2 = x2, x1
            bl1, bl2 = bl2, bl1
            m1, m2 = m2, m1

        has_v = bv > 1e-9
        gas = self.flasher.gas.to(T=T, P=P, zs=list(y)) if has_v else None
        vm = self._phase_metrics(gas, y if has_v else None)

        H = bv * (vm["H"] or 0.0) + bl1 * (m1["H"] or 0.0) + bl2 * (m2["H"] or 0.0)
        S = bv * (vm["S"] or 0.0) + bl1 * (m1["S"] or 0.0) + bl2 * (m2["S"] or 0.0)
        MW = float(np.dot(z, self.MW))
        res_st = self._attach_phase_fields(FlashState(
            T=float(T), P=float(P), VF=float(bv), H=float(H), S=float(S), z=z,
            x=x1, y=(y if has_v else None), MW=MW,
            rho_liquid=m1["rho"], rho_vapour=vm["rho"],
            phases="three-phase" if has_v else "liquid-liquid",
            Z_liquid=m1["Z"], Z_vapour=vm["Z"],
            H_liquid=m1["H"], H_vapour=vm["H"],
            S_liquid=m1["S"], S_vapour=vm["S"],
            MW_liquid=m1["mw"], MW_vapour=vm["mw"],
            cp_liquid=m1["Cp"], cp_vapour=vm["Cp"],
            LF1=float(bl1), LF2=float(bl2), x2=x2,
            rho_heavy_liquid=m2["rho"], Z_heavy_liquid=m2["Z"],
            H_heavy_liquid=m2["H"], S_heavy_liquid=m2["S"],
            MW_heavy_liquid=m2["mw"], cp_heavy_liquid=m2["Cp"],
            extra={"engine": "own-vlle"},
        ))
        return res_st
