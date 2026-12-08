"""Chemical-equilibrium (speciation) solver for weak electrolytes in water (stage E3-2).

What it does. Given the *apparent* amounts of weak acids and bases dissolved in one kilogram of water (H2S, CO2, NH3, HCN,
an amine ...), it finds the *true* species (H2S, HS-, S2-, NH3, NH4+, MDEA, MDEAH+, CO2, HCO3-, CO3 2-, H+, OH- ...) in
proton-transfer equilibrium, and reports the apparent <-> true bookkeeping, the pH, the ionic strength and the loading.

Method (public, textbook): every dissolved weak electrolyte is a proton-transfer *system* with protonation levels
``HnA^z <-> H+ + H(n-1)A^(z-1)`` and acid constants ``Ka_k(T)``. The unknown is the hydrogen-ion molality ``h``. For a given ``h`` the
species fractions of every system follow from the constants, so the **charge balance** (the only equation left after the mass
balances, which are built in) is a function of ``h`` alone and is strictly increasing in ``log h``: one bracketed root (Brent), with
no starting guess. With activity coefficients the constants become ``K' = K * gamma_HA / (gamma_H gamma_A)`` and the solve is
repeated until the ionic strength stops changing (``activity="davies"``; default ``"ideal"``).

What it does **not** contain: any equilibrium constant. The constants are *data* (``Acid`` objects built from a table with a
source; ``from_table`` reads SimData rows). The solver is exact for whatever constants it is given, which is what its tests check;
whether a package built on it is right depends on the constants' provenance, which SimData records.

Conventions: molality (mol per kg water); ``Ka`` dimensionless on that basis; temperature in K; charge-balance residual is reported.
Davies equation: C. W. Davies, J. Chem. Soc. (1938) 2093 and *Ion Association* (1962): ``log10 gamma = -A z^2 (sqrt(I)/(1+sqrt(I)) - 0.3 I)``
with ``A`` given by the caller (0.509 near 25 C; the temperature dependence of ``A`` is an input, not hidden).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.optimize import brentq

LN10 = math.log(10.0)


@dataclass(frozen=True)
class Acid:
    """One proton-transfer system. ``species`` run from the most protonated level to the least; ``charges`` are their charges;
    ``ln_ka[k](T)`` is ln of the acid constant of the step ``species[k] <-> H+ + species[k+1]`` (molality basis).
    ``total`` is the key of the apparent component whose amount is the sum of all levels."""

    name: str
    species: tuple[str, ...]
    charges: tuple[int, ...]
    ln_ka: tuple[Callable[[float], float], ...]
    total: str = ""

    def __post_init__(self):
        if len(self.species) != len(self.charges) or len(self.ln_ka) != len(self.species) - 1:
            raise ValueError(f"{self.name}: {len(self.species)} species need {len(self.species) - 1} acid constants")
        if any(self.charges[k] - self.charges[k + 1] != 1 for k in range(len(self.charges) - 1)):
            raise ValueError(f"{self.name}: each step must lose one proton (charge drops by one)")

    @property
    def key(self) -> str:
        return self.total or self.name

    def fractions(self, h: float, T: float, gammas: Callable[[int], float] | None = None) -> np.ndarray:
        """Mole fractions of the levels at hydrogen-ion molality ``h`` (levels in the order of ``species``)."""
        g = gammas or (lambda z: 1.0)
        # relative weight of level k against level 0: w_k = prod_{j<k} Ka_j' / h^k, in logs for range
        logw = [0.0]
        for k in range(len(self.ln_ka)):
            kp = self.ln_ka[k](T) + math.log(g(self.charges[k])) - math.log(g(1)) - math.log(g(self.charges[k + 1]))
            logw.append(logw[-1] + kp - math.log(h))
        m = max(logw)
        w = np.exp(np.array(logw) - m)
        return w / w.sum()


@dataclass
class Speciation:
    T: float
    h: float
    pH: float
    ionic_strength: float
    species: dict[str, float]  # true species, molality
    totals: dict[str, float]  # apparent totals in (mol/kg water)
    molecular: dict[str, float]  # the neutral molecular form of each system, molality (the species that sets the vapour pressure)
    charge_residual: float
    gamma_h: float = 1.0
    iterations: int = 0
    loadings: dict[str, float] = field(default_factory=dict)

    def true_fractions(self) -> dict[str, float]:
        tot = sum(self.species.values())
        return {k: v / tot for k, v in self.species.items()}


def davies_gamma(z: int, I: float, A: float = 0.509) -> float:
    """Davies activity coefficient of an ion of charge ``z`` at ionic strength ``I`` (molality)."""
    if z == 0:
        return 1.0
    s = math.sqrt(max(I, 0.0))
    return 10.0 ** (-A * z * z * (s / (1.0 + s) - 0.3 * I))


def solve_speciation(
    T: float,
    totals: dict[str, float],
    systems: list[Acid],
    ln_kw: Callable[[float], float],
    cation: float = 0.0,
    anion: float = 0.0,
    activity: str = "ideal",
    A_davies: float = 0.509,
    tol: float = 1e-12,
    max_activity_iter: int = 60,
) -> Speciation:
    """True species at equilibrium.

    ``totals`` maps each system's key to its apparent total (mol/kg water); keys not given count as zero. ``cation`` / ``anion`` are
    the molalities of strong (fully dissociated, singly charged) counter-ions such as Na+ or Cl-: they enter the charge balance.
    ``ln_kw(T)`` is ln of the ion product of water on the molality basis (``a_H a_OH = Kw``).
    """
    if activity not in ("ideal", "davies"):
        raise ValueError('activity must be "ideal" or "davies"')
    keys = {s.key for s in systems}
    unknown = set(totals) - keys
    if unknown:
        raise ValueError(f"totals for systems that are not defined: {sorted(unknown)}")
    tot = {s.key: max(float(totals.get(s.key, 0.0)), 0.0) for s in systems}
    kw = math.exp(ln_kw(T))
    I = 0.0
    it = 0
    h = math.sqrt(kw)
    gam = lambda z: davies_gamma(z, I, A_davies) if activity == "davies" else 1.0
    for it in range(1, (max_activity_iter if activity == "davies" else 1) + 1):
        g = gam

        def charge(logh: float) -> float:
            hh = 10.0 ** logh
            # molality of H+ is hh; OH- molality = Kw / (a_H gamma_OH) with a_H = gamma_H hh
            c = hh + cation - anion - kw / (hh * g(1) * g(-1))
            for s in systems:
                f = s.fractions(hh, T, g)
                c += tot[s.key] * float(np.dot(f, s.charges))
            return c

        lo, hi = -16.0, 2.0
        flo, fhi = charge(lo), charge(hi)
        if flo > 0 or fhi < 0:
            raise ValueError("the charge balance has no root in pH -2..16 (check the totals and the constants)")
        logh = brentq(charge, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=300)
        h = 10.0 ** logh
        species: dict[str, float] = {"H+": h, "OH-": kw / (h * g(1) * g(-1))}
        if cation > 1e-18:
            species["Na+"] = float(cation)
        if anion > 1e-18:
            species["Cl-"] = float(anion)
        I_new = 0.5 * (h + species["OH-"] + cation + anion)
        for s in systems:
            f = s.fractions(h, T, g)
            for name, z, fk in zip(s.species, s.charges, f):
                species[name] = species.get(name, 0.0) + tot[s.key] * float(fk)
                I_new += 0.5 * z * z * tot[s.key] * float(fk) if z != 0 else 0.0
        if activity != "davies" or abs(I_new - I) < 1e-13 * max(1.0, I_new):
            I = I_new
            break
        I = I_new
    # reported quantities
    g1 = davies_gamma(1, I, A_davies) if activity == "davies" else 1.0
    res = h + cation - anion - species["OH-"]
    molecular: dict[str, float] = {}
    for s in systems:
        f = s.fractions(h, T, (lambda z: davies_gamma(z, I, A_davies)) if activity == "davies" else None)
        res += tot[s.key] * float(np.dot(f, s.charges))
        zero = [k for k, z in enumerate(s.charges) if z == 0]
        molecular[s.key] = tot[s.key] * float(f[zero[0]]) if zero else 0.0
    return Speciation(
        T=T, h=h, pH=-math.log10(h * g1), ionic_strength=I, species=species, totals=tot, molecular=molecular,
        charge_residual=float(res), gamma_h=g1, iterations=it,
    )


def loading(totals: dict[str, float], acid_gases: tuple[str, ...], amine: str) -> float:
    """Acid-gas loading, mol acid gas per mol amine (the usual amine-unit definition, apparent basis)."""
    a = totals.get(amine, 0.0)
    if a <= 0:
        raise ValueError(f"no {amine} in the solution: the loading is not defined")
    return sum(totals.get(g, 0.0) for g in acid_gases) / a


# ---------------------------------------------------------------------------
# Constants from data
# ---------------------------------------------------------------------------

def ln_k_abcd(a: float, b: float, c: float = 0.0, d: float = 0.0) -> Callable[[float], float]:
    """``ln K = a + b / T + c ln T + d T``: the form of SimData ``literature/amine/reactions.csv`` (columns a, b, c, d)."""
    return lambda T: a + b / T + c * math.log(T) + d * T


def van_t_hoff(ln_k_ref: float, dH: float, T_ref: float = 298.15, R: float = 8.31446261815324) -> Callable[[float], float]:
    """ln K at ``T_ref`` and a constant reaction enthalpy ``dH`` (J/mol): ``ln K(T) = ln K_ref - dH/R (1/T - 1/T_ref)``."""
    return lambda T: ln_k_ref - dH / R * (1.0 / T - 1.0 / T_ref)


def reaction_enthalpy(ln_k: Callable[[float], float], T: float, R: float = 8.31446261815324) -> float:
    """``dH = R T^2 d ln K / dT`` (J/mol), by a central difference; the heat of the reaction that the constant implies."""
    h = 1e-3 * T
    return R * T * T * (ln_k(T + h) - ln_k(T - h)) / (2.0 * h)
