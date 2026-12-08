"""Two-phase vapour-liquid TP flash numerics (spec §10.8), independent of any flash driver.

* Rachford-Rice with the Leibovici-Neoschil window: L. Leibovici, J. Neoschil, Fluid Phase Equilib. 74
  (1992) 303-308; the root is searched only between the poles ``1/(1-Kmax)`` and ``1/(1-Kmin)``.
* Rachford-Rice equation: H. H. Rachford, J. D. Rice, J. Pet. Technol. 4 (1952) 19.
* Tangent-plane stability test: M. L. Michelsen, Fluid Phase Equilib. 9 (1982) 1-19 (trial phases from
  Wilson K-values, successive substitution on ``ln Y``).
* Successive substitution on ``ln K`` with a GDEM-style extrapolation every few steps (Crowe-Nishio
  1975 form, acceleration limited to well-behaved eigenvalues).
* Wilson K-values: G. M. Wilson, AIChE 65th Nat. Meeting (1969): ``K = Pc/P exp(5.373 (1+w)(1-Tc/T))``.

The routines only need ``ln phi`` for a phase of given composition, passed in as two callables, so
they work with any equation of state.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.optimize import brentq

LnPhi = Callable[[np.ndarray], np.ndarray]


class NoConvergence(RuntimeError):
    pass


def wilson_k(T: float, P: float, Tc, Pc, omega) -> np.ndarray:
    Tc, Pc, omega = map(np.asarray, (Tc, Pc, omega))
    return Pc / P * np.exp(5.373 * (1.0 + omega) * (1.0 - Tc / T))


def rachford_rice(z: np.ndarray, K: np.ndarray, clip: bool = True) -> float | None:
    """Vapour fraction solving sum z(K-1)/(1+beta(K-1)) = 0.

    With ``clip`` (default) only a root inside (0, 1) is returned; None means single phase (all K < 1: liquid,
    all K > 1: vapour, or the root lies outside 0..1). Without ``clip`` the root anywhere between the two poles
    is returned (the "negative flash" used while iterating); None only when all K lie on one side of 1."""
    Kmax, Kmin = float(np.max(K)), float(np.min(K))
    if Kmin >= 1.0 or Kmax <= 1.0:
        return None
    lo = 1.0 / (1.0 - Kmax)
    hi = 1.0 / (1.0 - Kmin)
    a, b = (max(lo, 0.0), min(hi, 1.0)) if clip else (lo, hi)
    d = K - 1.0

    def f(beta):
        return float(np.sum(z * d / (1.0 + beta * d)))

    eps = 1e-14 * max(1.0, abs(a), abs(b)) if clip else 1e-12 * (b - a)
    fa, fb = f(a + eps), f(b - eps)
    if fa * fb > 0:
        return None
    return brentq(f, a + eps, b - eps, xtol=1e-14, rtol=1e-13, maxiter=300)


def stability(z: np.ndarray, T: float, P: float, lnphi_z: np.ndarray, lnphi_trial: LnPhi, K_wilson: np.ndarray,
              tol: float = 1e-10, max_iter: int = 1500) -> tuple[bool, np.ndarray | None]:
    """Michelsen tangent-plane test. Returns (stable, trial composition of the incipient phase).

    Trial phases start vapour-like, liquid-like and rich in each single component. A trial counts only if it
    converged, is not the trivial solution (y = z) and has sum(Y) > 1 (negative tangent-plane distance)."""
    d = np.log(z) + lnphi_z
    n = len(z)
    rich = [np.full(n, 0.01 / (n - 1)) + np.eye(n)[i] * (0.99 - 0.01 / (n - 1)) for i in range(n)] if n > 1 else []
    best: tuple[np.ndarray | None, float] = (None, 0.0)
    for Y0 in [z * K_wilson, z / K_wilson, *rich]:
        Y = np.asarray(Y0, dtype=float).copy()
        converged = False
        for _ in range(max_iter):
            y = Y / Y.sum()
            Y_new = np.exp(d - lnphi_trial(y))
            if float(np.max(np.abs(np.log(Y_new) - np.log(Y)))) < tol:
                Y = Y_new
                converged = True
                break
            Y = Y_new
        if not converged:
            continue
        y = Y / Y.sum()
        tpd = 1.0 - Y.sum()  # TPD*/(RT) at the stationary point (Michelsen 1982: 1 - sum Y)
        if np.max(np.abs(y - z)) < 1e-5:  # trivial solution
            continue
        if Y.sum() > 1.0 + 1e-6 and (best[0] is None or tpd < best[1]):
            best = (y, tpd)
    if best[0] is None:
        return True, None
    return False, best[0]

def two_phase(z: np.ndarray, T: float, P: float, lnphi_l: LnPhi, lnphi_g: LnPhi, K0: np.ndarray,
              tol: float = 1e-12, max_iter: int = 2000) -> tuple[float, np.ndarray, np.ndarray]:
    """Successive substitution on ln K with a negative flash, so an iterate whose K-values put beta outside 0..1
    does not stop the search. Returns (beta, x, y); a converged beta outside (0, 1) means there is no two-phase
    solution (beta <= 0: liquid, beta >= 1: vapour)."""
    lnK = np.log(K0)
    prev = None
    for it in range(max_iter):
        K = np.exp(lnK)
        beta = rachford_rice(z, K, clip=False)
        if beta is None:
            beta = 0.0 if float(np.max(K)) <= 1.0 else 1.0
        x = z / (1.0 + beta * (K - 1.0))
        y = K * x
        x, y = x / x.sum(), y / y.sum()
        new = lnphi_l(x) - lnphi_g(y)
        err = float(np.max(np.abs(new - lnK)))
        if err < tol:
            return beta, x, y
        step = new - lnK
        # GDEM-style extrapolation every 5 steps when the update is contracting smoothly.
        if prev is not None and it % 5 == 4:
            den = float(np.dot(prev, prev))
            if den > 1e-300:
                lam = float(np.dot(step, prev)) / den  # step_k = lam * step_(k-1) for geometric convergence
                if 0.0 < lam < 0.95:
                    new = lnK + step / (1.0 - lam)
        prev = step
        lnK = new
    raise NoConvergence(f"two-phase successive substitution did not converge in {max_iter} steps")
