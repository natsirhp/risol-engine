"""An independent rigorous column solution: the Naphtali-Sandholm simultaneous-correction method.

Reference: L. M. Naphtali, D. P. Sandholm, "Multicomponent separation calculations by linearization", AIChE J. 17 (1971) 148-153.

It shares nothing with ``risol/column.py`` but the property evaluator (``PropertyPackage.phase_props``: fugacity
coefficients and enthalpies of one phase of given composition) so that the two solutions can be compared to many digits:

* unknowns per stage: the component flows of the liquid and the vapour leaving it and the temperature,
  ``(2C + 1) N`` of them, plus the condenser and reboiler duties;
* equations per stage: C component balances, C equilibrium relations ``v_i = K_i l_i V / L``, one enthalpy balance;
  the condenser and the reboiler are stages; two more equations are the specifications (reflux ratio and distillate rate);
* a total condenser replaces the equilibrium relations of stage 1 by ``v_i = 0`` and adds the bubble-point condition;
* Newton's method on all unknowns at once; the Jacobian is built by finite differences stage by stage (a variable of a
  stage changes only the equations of that stage and its two neighbours), a step is shortened until the residual drops.

Limits (all this check needs): one feed set, no side draws or pumparounds, Murphree efficiency 1, SI units, stages numbered
from the top (index 0).
"""
from __future__ import annotations

import numpy as np


class NSError(RuntimeError):
    pass


class NaphtaliSandholm:
    def __init__(self, pp, P, feeds, condenser: str, D: float, reflux: float, label: str = "column"):
        """``P`` pressure per stage (Pa); ``feeds`` list of ``(stage index, component flows mol/s, enthalpy flow W)``;
        ``condenser`` ``"total"`` or ``"partial"`` (vapour distillate); ``D`` distillate rate; ``reflux`` the reflux ratio
        (total condenser: (L_1 - D) / D; partial: L_1 / V_1)."""
        self.pp, self.P, self.condenser, self.D, self.r, self.label = pp, np.asarray(P, float), condenser, float(D), float(reflux), label
        self.N, self.C = len(self.P), pp.N
        self.f = np.zeros((self.N, self.C))
        self.FH = np.zeros(self.N)
        for stage, n, H in feeds:
            self.f[stage] += n
            self.FH[stage] += H
        self.F = float(self.f.sum())
        self.nu = 2 * self.C + 1  # unknowns / equations per stage
        self.n_unk = self.nu * self.N + 2
        self.total = condenser == "total"
        self.sE = None

    # -- unknown vector <-> stage vectors -------------------------------------
    def split(self, u):
        return [u[j * self.nu:(j + 1) * self.nu] for j in range(self.N)]

    def props(self, j, Uj):
        C = self.C
        ell, v, T = np.maximum(Uj[:C], 1e-14), np.maximum(Uj[C:2 * C], 1e-14), Uj[2 * C]
        x, y = ell / ell.sum(), v / v.sum()
        lnL, h, _ = self.pp.phase_props("l", T, float(self.P[j]), x)
        if j == 0 and self.total:  # no vapour leaves a total condenser: K is that of the vapour in equilibrium with x
            y = x.copy()
            for _ in range(30):
                lnV, H, _ = self.pp.phase_props("g", T, float(self.P[j]), y)
                K = np.exp(lnL - lnV)
                yn = K * x
                yn = yn / yn.sum()
                done = float(np.max(np.abs(yn - y))) < 1e-13
                y = yn
                if done:
                    break
            lnV, H, _ = self.pp.phase_props("g", T, float(self.P[j]), y)
            return np.exp(lnL - lnV), h, H
        lnV, H, _ = self.pp.phase_props("g", T, float(self.P[j]), y)
        return np.exp(lnL - lnV), h, H

    # -- residuals -----------------------------------------------------------------
    def stage_rows(self, j, Um, Uj, Up, pm, pj, pq, Qc, Qr) -> np.ndarray:
        C, N = self.C, self.N
        ell, v = Uj[:C], Uj[C:2 * C]
        L, V = ell.sum(), v.sum()
        K, h, H = pj
        ent_l = np.zeros(C)
        h_m = 0.0
        if Um is not None:
            ellm = Um[:C]
            ent_l = ellm * (1.0 - self.D / ellm.sum()) if (j - 1 == 0 and self.total) else ellm
            h_m = pm[1]
        ent_v = np.zeros(C)
        H_p = 0.0
        if Up is not None:
            ent_v = Up[C:2 * C]
            H_p = pq[2]
        M = (ent_l + ent_v + self.f[j] - ell - v) / self.F
        if j == 0 and self.total:
            E = v / self.F
        else:
            E = (v - K * ell * V / L) / self.F
        Q = (-Qc if j == 0 else 0.0) + (Qr if j == N - 1 else 0.0)
        en = self.FH[j] + ent_l.sum() * h_m + ent_v.sum() * H_p - L * h - V * H + Q
        return np.concatenate([M, E, [en / self.sE]])

    def extra_rows(self, U0, p0) -> np.ndarray:
        C = self.C
        ell, v = U0[:C], U0[C:2 * C]
        L, V = ell.sum(), v.sum()
        if self.total:
            return np.array([float(np.sum(p0[0] * ell / L)) - 1.0, (L - (1.0 + self.r) * self.D) / self.F])
        return np.array([(V - self.D) / self.F, (L - self.r * V) / self.F])

    def residual(self, u) -> np.ndarray:
        U = self.split(u)
        pr = [self.props(j, U[j]) for j in range(self.N)]
        Qc, Qr = u[-2], u[-1]
        rows = [self.stage_rows(j, U[j - 1] if j else None, U[j], U[j + 1] if j < self.N - 1 else None, pr[j - 1] if j else None, pr[j], pr[j + 1] if j < self.N - 1 else None, Qc, Qr) for j in range(self.N)]
        return np.concatenate(rows + [self.extra_rows(U[0], pr[0])])

    def jacobian(self, u, pr_cache=None):
        N, C, nu = self.N, self.C, self.nu
        U = self.split(u)
        pr = [self.props(j, U[j]) for j in range(N)]
        Qc, Qr = u[-2], u[-1]
        n_rows = nu * N + 2
        J = np.zeros((n_rows, self.n_unk))

        def rows_of(k, Ucur, prcur):
            Uk = Ucur[k]
            return self.stage_rows(k, Ucur[k - 1] if k else None, Uk, Ucur[k + 1] if k < N - 1 else None, prcur[k - 1] if k else None, prcur[k], prcur[k + 1] if k < N - 1 else None, Qc, Qr)

        for j in range(N):
            for k in range(nu):
                col = j * nu + k
                base = u[col]
                d = 1e-7 * max(abs(base), 1e-3 * self.F) if k < 2 * C else 1e-5
                Up = [x.copy() for x in U[max(j - 1, 0):min(j + 2, N)]]
                Uc = list(U)
                Uj = U[j].copy()
                Uj[k] += d
                Uc[j] = Uj
                prc = list(pr)
                prc[j] = self.props(j, Uj)
                for s in range(max(j - 1, 0), min(j + 2, N)):
                    J[s * nu:(s + 1) * nu, col] = (rows_of(s, Uc, prc) - rows_of(s, U, pr)) / d
                if j == 0:
                    J[nu * N:, col] = (self.extra_rows(Uj, prc[0]) - self.extra_rows(U[0], pr[0])) / d
        J[0 * nu + nu - 1, nu * N] = -1.0 / self.sE  # energy row of stage 0: -Qc
        J[(N - 1) * nu + nu - 1, nu * N + 1] = 1.0 / self.sE
        return J

    # -- Newton ----------------------------------------------------------------
    def solve(self, T0, ell0, v0, Qc0, Qr0, max_iter: int = 60, tol: float = 1e-10):
        C, N = self.C, self.N
        u = np.zeros(self.n_unk)
        for j in range(N):
            u[j * self.nu:j * self.nu + C] = ell0[j]
            u[j * self.nu + C:j * self.nu + 2 * C] = v0[j]
            u[j * self.nu + 2 * C] = T0[j]
        u[-2], u[-1] = Qc0, Qr0
        U = self.split(u)
        pr0 = [self.props(j, U[j]) for j in range(N)]
        self.sE = float(self.F * np.mean([abs(p[2] - p[1]) for p in pr0])) + 1.0
        F = self.residual(u)
        history = [float(np.max(np.abs(F)))]
        for it in range(1, max_iter + 1):
            J = self.jacobian(u)
            try:
                du = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError as e:
                raise NSError("singular Jacobian") from e
            lam = 1.0
            dT = max(abs(du[k * self.nu + 2 * C]) for k in range(N))
            if dT > 30.0:
                lam = 30.0 / dT
            for _ in range(30):
                un = u + lam * du
                for k in range(N):
                    seg = slice(k * self.nu, k * self.nu + 2 * C)
                    un[seg] = np.maximum(un[seg], 1e-12)
                try:
                    Fn = self.residual(un)
                    if float(np.max(np.abs(Fn))) < float(np.max(np.abs(F))) or lam < 1e-4:
                        break
                except Exception:
                    pass
                lam *= 0.5
            u, F = un, Fn
            history.append(float(np.max(np.abs(F))))
            if history[-1] < tol:
                return self._pack(u), it, history
        raise NSError(f"no convergence in {max_iter} iterations (residual {history[-1]:.2e})")

    def _pack(self, u):
        U = self.split(u)
        C = self.C
        ell = np.array([x[:C] for x in U])
        v = np.array([x[C:2 * C] for x in U])
        T = np.array([x[2 * C] for x in U])
        return {"T": T, "ell": ell, "v": v, "L": ell.sum(axis=1), "V": v.sum(axis=1), "Qc": float(u[-2]), "Qr": float(u[-1])}
