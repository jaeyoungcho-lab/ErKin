"""Phenomenological rate coefficients k(T, P) of one potential energy surface.

Wells are the species of one elemental formula; reservoirs are the bimolecular pairs of that formula,
treated as thermal and pseudo-first-order. The master equation uses the same k(E) as the reactor.
K = Y Lambda Y^-1 from the slowest eigenpairs (Bartis and Widom 1974; Miller and Klippenstein,
J. Phys. Chem. A 110 (2006) 10528), as in MESS.
"""
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg

from .collisions import alpha_for, collision_frequency
from .constants import KB_CM, N_AVOGADRO, number_density
from .geometry import formula_string, parse_formula


@dataclass
class PESResult:
    T: float
    P_atm: float
    states: list                # wells, then reservoirs
    K: np.ndarray               # K[i, j]: j -> i
    eigenvalues: np.ndarray
    separation: float
    C_ex: float
    k_inf: dict = field(default_factory=dict)
    method: str = "eigen"
    pooled: list = field(default_factory=list)
    merged: list = field(default_factory=list)   # NaN rows/columns in K
    loss_ratio: dict = field(default_factory=dict)

    def rate(self, source, target, units="molec"):
        """k(source -> target): s^-1 from a well, cm^3 molecule^-1 s^-1 (mol^-1 with units="mol") from a reservoir."""
        i, j = self.states.index(target), self.states.index(source)
        k = self.K[i, j]
        if " + " in source and units == "mol":
            k *= N_AVOGADRO
        return k


class PES:
    """Master equation of one formula on a Reactor's grid.

    bath: mole fractions. C_ex: excess-partner concentration of the reservoirs (cm^-3); "auto" picks
    the largest value that keeps the pseudo-first-order rates well below energy relaxation.
    """

    def __init__(self, R, formula=None, wells=None, reservoirs=None, bath=None, C_ex="auto"):
        self.R = R
        if bath is None:
            bath = {"N2": 1.0} if "N2" in R.species else {R.names[0]: 1.0}
        self.bath = R._normalized(bath)
        self.C_ex = C_ex if C_ex == "auto" else float(C_ex)
        self._C = 1e12 if C_ex == "auto" else float(C_ex)
        self.pool_tol = 1e-4
        if wells is None or reservoirs is None:
            if formula is None:
                raise ValueError("give a formula, or both wells and reservoirs")
            F = parse_formula(formula)
            self.formula = formula_string(F)
            missing = [nm for nm, s in R.species.items() if not s.formula]
            if missing:
                raise ValueError(f"no elemental formula for {missing}: give a geometry with elements")
            found_w, found_r = self._find(F)
            wells = found_w if wells is None else wells
            reservoirs = found_r if reservoirs is None else reservoirs
        else:
            self.formula = formula_string(parse_formula(formula)) if formula else ""
        self.wells = list(wells)
        self.reservoirs = [self._key(r) for r in reservoirs]
        for w in self.wells:
            s = R.species[w]
            if not s.freqs:
                raise ValueError(f"well {w} must be a molecule")
        if not self.wells:
            raise ValueError(f"no wells with formula {self.formula}")
        self.states = self.wells + [" + ".join(r) for r in self.reservoirs]
        self.channels = [ch for ch in R.channels if ch.active and self._state(ch.reactants) is not None
                         and self._state(ch.products) is not None]
        self.excess_kT = 50.0       # as MESS ExcessEnergyOverTemperature
        tops = [R._side_E0(r) for r in self.reservoirs]
        for i in {ch.reaction for ch in self.channels}:
            rx = R.reactions[i]
            tops.append(R._side_E0(rx.reactants) + rx.dE_ts if not rx.barrierless
                        else max(R._side_E0(rx.reactants), R._side_E0(rx.products)))
        self._E_top = max(tops) if tops else 0.0

    @staticmethod
    def _key(pair):
        if isinstance(pair, str):
            pair = [s.strip() for s in pair.split("+")]
        if len(pair) != 2:
            raise ValueError(f"reservoir {pair!r} must be a pair A + B")
        return tuple(sorted(pair))

    def _find(self, F):
        R = self.R
        wells = [nm for nm, s in R.species.items() if s.formula == F and s.freqs]
        reservoirs = []
        for rx in R.reactions:
            for side in (rx.reactants, rx.products):
                if len(side) == 2 and R.species[side[0]].formula + R.species[side[1]].formula == F:
                    k = self._key(side)
                    if k not in reservoirs:
                        reservoirs.append(k)
        return wells, reservoirs

    def _state(self, side):
        """Index of the state a reaction side belongs to, or None."""
        if len(side) == 1:
            return self.wells.index(side[0]) if side[0] in self.wells else None
        k = self._key(side)
        return len(self.wells) + self.reservoirs.index(k) if k in self.reservoirs else None

    def matrix(self, T, P_atm):
        """Master-equation matrix M (dx/dt = M x): N bins per well, then one entry per reservoir."""
        R, N = self.R, self.R.N
        n_tot = number_density(P_atm, T)
        totals = {nm: x * n_tot for nm, x in self.bath.items()}
        ctx = R.thermal_context(T, totals)
        omega = {w: collision_frequency(R.species, w, totals, T, R.k_coll)
                 for w in self.wells}
        self._omega = omega
        self._totals = totals
        self._T = T
        Nw, NR = len(self.wells), len(self.reservoirs)
        dim = Nw * N + NR
        M = np.zeros((dim, dim))
        off = [i * N for i in range(Nw)] + [Nw * N + r for r in range(NR)]
        for i, w in enumerate(self.wells):
            M[off[i]:off[i] + N, off[i]:off[i] + N] += R.collision_operator(w, totals, T)
        idx = np.arange(N)
        self._threshold = [N - 1] * Nw
        for ch in self.channels:
            k = R._eta() * R._ku(ch)
            src, dst = self._state(ch.reactants), self._state(ch.products)
            born = np.clip(idx - ch.shift, 0, N - 1)
            if src < Nw:
                # reactive threshold: k(E) > 1e-2 omega
                fast = k > 1e-2 * omega[self.wells[src]]
                if np.any(fast):
                    self._threshold[src] = min(self._threshold[src], int(np.argmax(fast)))
                cols = off[src] + idx
                M[cols, cols] -= k
                if dst < Nw:
                    np.add.at(M, (off[dst] + born, cols), k)
                else:
                    M[off[dst], cols] += k
            else:
                a, b = ch.reactants
                h = R._h_eq(ch, ctx)
                flux = self._C * k * h
                M[off[src], off[src]] -= flux.sum()
                if dst < Nw:
                    np.add.at(M[:, off[src]], off[dst] + born, flux)
                else:
                    M[off[dst], off[src]] += flux.sum()
        return M, off, ctx

    def solve(self, T, P_atm, method="eigen", depth=6.0, bound_tol=None, cse_max=0.2,
              cse_reference="collision"):
        """Phenomenological rate matrix at (T, P_atm).

        method='eigen' uses the eigenvalue method, pooling wells whose loss/collision ratio is below
        bound_tol (1e-20, beyond double precision) as thermal deep regions. 'auto' pools below 1e-5;
        'bound' pools every well (steady state; valid while every ratio << 1).
        Free wells without their own chemically significant eigenvalue (below cse_max times the collision
        frequency, or the relaxation rate with cse_reference='relaxation') are merged and dropped from K.
        Off-diagonal entries below 1e-8 of the source's loss rate are at eigensolver noise and set to zero.
        """
        if self.C_ex == "auto":
            self._C = self._auto_C_ex(T, P_atm)
        M, off, ctx = self.matrix(T, P_atm)
        Nw = len(self.wells)
        omega = np.array([self._omega[w] for w in self.wells])
        K_all = self._steady_state(M, off, T, depth, pooled=list(range(Nw)))
        ratio = np.array([-K_all[i, i] for i in range(Nw)]) / omega
        if method == "bound":
            pooled = list(range(Nw))
        elif method in ("eigen", "auto"):
            tol = bound_tol if bound_tol is not None else (1e-20 if method == "eigen" else 1e-5)
            pooled = [i for i in range(Nw) if ratio[i] < tol and self._poolable(i, T, depth)]
        else:
            raise ValueError("method must be 'eigen', 'auto' or 'bound'")
        free = [i for i in range(Nw) if i not in pooled]
        merged = []
        if not free:
            K, lam, sep, used = K_all, np.array([]), np.inf, "bound"
        else:
            while True:
                try:
                    K, lam, sep, n_chem = self._hybrid(M, off, T, depth, pooled, free,
                                                   cse_max * (omega[free + merged].min()
                                                              if cse_reference == "collision" else
                                                              self._relaxation_rate(free + merged)))
                except np.linalg.LinAlgError:
                    warnings.warn(f"{T:.0f} K: eigenvector matrix singular; using pooled solution", stacklevel=2)
                    K, lam, sep, used = K_all, np.array([]), np.inf, "bound"
                    pooled, free, merged = list(range(Nw)), [], []
                    break
                n_slow = len(free) + len(self.reservoirs)
                if n_chem >= n_slow or not free:
                    break
                # too few chemical eigenvalues: merge the shortest-lived well
                worst = max(free, key=lambda i: ratio[i])
                free.remove(worst); merged.append(worst)
                if not free:
                    K, lam, sep = self._steady_state(M, off, T, depth, pooled), np.array([]), np.inf
                    used = "bound"
                    break
            if free:
                used = "eigen" if not pooled else "hybrid"
        K = K.copy()
        k_inf = {}
        for ch in self.channels:
            key = (self.states[self._state(ch.reactants)], self.states[self._state(ch.products)])
            k_inf[key] = k_inf.get(key, 0.0) + self.R.channel_thermal_rate(ch, ctx)
        for i in merged:
            K[i, :] = np.nan; K[:, i] = np.nan
        if merged:
            warnings.warn(f"{T:.0f} K, {P_atm:.3g} atm: wells {[self.wells[i] for i in merged]} have no "
                          f"chemically significant eigenvalue and were merged (rates NaN)", stacklevel=2)
        K[:, Nw:] /= self._C
        return PESResult(T, P_atm, self.states, K, lam, sep, self._C, k_inf, used,
                         pooled=[self.wells[i] for i in pooled], merged=[self.wells[i] for i in merged],
                         loss_ratio=dict(zip(self.wells, ratio)))

    def _auto_C_ex(self, T, P_atm):
        R = self.R
        totals = {nm: x * number_density(P_atm, T) for nm, x in self.bath.items()}
        ctx = R.thermal_context(T, totals)
        Nw = len(self.wells)
        loss = {}
        for ch in self.channels:
            src = self._state(ch.reactants)
            if src >= Nw:
                loss[src] = loss.get(src, 0.0) + R.channel_thermal_rate(ch, ctx)
        omega = min(collision_frequency(R.species, w, totals, T, R.k_coll) for w in self.wells)
        k = max(loss.values(), default=0.0)
        return float(np.clip(1e-4 * omega / k, 1e6, 1e18)) if k > 0 else 1e12

    def _relaxation_rate(self, wells):
        """Slowest energy-relaxation eigenvalue (s^-1) of the given wells, collisions only."""
        out = np.inf
        for i in wells:
            w = self.wells[i]
            G = self.R.collision_operator(w, self._totals, self._T)
            f = np.maximum(self.R._boltzmann(w, self._T), 1e-300)
            keep = f > 1e-25 * f.max()
            s = np.sqrt(f[keep])
            A = G[np.ix_(keep, keep)] / s[:, None] * s[None, :]
            ev = np.sort(np.abs(np.linalg.eigvals(0.5 * (A + A.T)).real))
            out = min(out, ev[1] if len(ev) > 1 else np.inf)
        return out

    def _poolable(self, i, T, depth):
        f = self.R._boltzmann(self.wells[i], T)
        n_deep = len(self._deep(i, T, depth))
        return f[n_deep:].sum() < self.pool_tol

    def _deep(self, i, T, depth):
        """Bins of well i more than depth * max(kT, <dE_down>) below its lowest reactive threshold."""
        R = self.R
        w = self.wells[i]
        kT = KB_CM * T
        # step capped at 3 kT for strong colliders
        step = max(kT, min(max(alpha_for(R.species, w, c, R.alpha)(T) for c in self.bath), 3 * kT))
        depth = int(np.ceil(depth * step / R.dE))
        return np.arange(0, max(self._threshold[i] - depth, 1)) + i * self.R.N

    def _steady_state(self, M, off, T, depth, pooled):
        """Steady-state rates with every well pooled (one LU factorization)."""
        R, N = self.R, self.R.N
        Nw, NR = len(self.wells), len(self.reservoirs)
        deep = {i: self._deep(i, T, depth) for i in pooled}
        is_slow = np.zeros(M.shape[0], bool)
        for d in deep.values():
            is_slow[d] = True
        is_slow[Nw * N:] = True
        act = np.nonzero(~is_slow)[0]
        lu = scipy.linalg.lu_factor(M[np.ix_(act, act)])
        K = np.zeros((Nw + NR, Nw + NR))
        sources = [(i, M[:, deep[i]] @ R._boltzmann(self.wells[i], T)[deep[i] - off[i]]) for i in pooled]
        sources += [(Nw + r, M[:, off[Nw + r]].copy()) for r in range(NR)]
        for j, b in sources:
            gain = M[:, act] @ scipy.linalg.lu_solve(lu, -b[act]) + b
            for i in pooled:
                if i != j:
                    K[i, j] = gain[deep[i]].sum()
            for r in range(NR):
                if Nw + r != j:
                    K[Nw + r, j] = gain[off[Nw + r]]
            K[j, j] = -K[:, j].sum()
        return K

    def _hybrid(self, M, off, T, depth, pooled, free, lam_max):
        """Eigenpairs of the matrix with the pooled deep regions removed."""
        R, N = self.R, self.R.N
        Nw, NR = len(self.wells), len(self.reservoirs)
        deep = {i: self._deep(i, T, depth) for i in pooled}
        in_pool = np.zeros(M.shape[0], bool)
        for d in deep.values():
            in_pool[d] = True
        reach = np.any(M != 0, axis=0) | np.any(M != 0, axis=1)
        for i, w in enumerate(self.wells):
            e_cut = self._E_top - R.Eg[w] + self.excess_kT * KB_CM * T
            reach[off[i] + int(min(N, max(e_cut / R.dE, 1) + 1)):off[i] + N] = False
        reach[Nw * N:] = True
        D = np.nonzero(~in_pool & reach)[0]
        pos = {k: j for j, k in enumerate(D)}
        slow = free + [Nw + r for r in range(NR)]
        n = len(slow)
        s = self._equilibrium_scale(T, off)[D]
        lam, V = scipy.linalg.eig(M[np.ix_(D, D)] * (s[None, :] / s[:, None]))
        order = np.argsort(np.abs(lam.real))
        lam, V = lam.real[order], V[:, order].real
        Vinv = np.linalg.inv(V)
        Vp, Wp = V * s[:, None], Vinv / s[None, :]
        n_chem = int(np.sum(np.abs(lam) < lam_max))
        Y = np.zeros((n, n))
        for a, i in enumerate(slow):
            span = range(off[i], off[i] + N) if i < Nw else [off[i]]
            Y[a] = Vp[[pos[x] for x in span if x in pos], :n].sum(0)
        Yinv = np.linalg.inv(Y)
        Kss = Y @ np.diag(lam[:n]) @ Yinv
        K = np.zeros((Nw + NR, Nw + NR))
        K[np.ix_(slow, slow)] = Kss
        MD = M[:, D]
        # reservoir rows from direct fluxes (non-negative terms keep small rates precise)
        qs = Vp[:, :n] @ Yinv
        for r in range(NR):
            row = MD[Nw * N + r].copy()
            row[pos[Nw * N + r]] = 0.0
            flux = row @ qs
            for a, j in enumerate(slow):
                if j != Nw + r:
                    K[Nw + r, j] = flux[a]
        for j in pooled:
            K[j, slow] = MD[deep[j]].sum(0) @ Vp[:, :n] @ Yinv
        for j in pooled:
            b = M[np.ix_(D, deep[j])] @ R._boltzmann(self.wells[j], T)[deep[j] - off[j]]
            a = Wp[:n] @ b
            K[slow, j] = Y @ a
            # time-integrated fast-mode response
            x_fast = -Vp[:, n:] @ ((Wp[n:] @ b) / lam[n:])
            for l in pooled:
                if l != j:
                    K[l, j] = MD[deep[l]].sum(0) @ x_fast
            K[j, j] = 0.0
            K[j, j] = -K[:, j].sum()
        off_diag = ~np.eye(Nw + NR, dtype=bool)
        floor = 1e-8 * np.abs(np.diag(K))[None, :]
        K[off_diag & (np.abs(K) < floor)] = 0.0
        tiny = off_diag & (K < 0) & (np.abs(K) < 1e-4 * np.abs(np.diag(K))[None, :])
        K[tiny] = 0.0
        if np.any(K[off_diag] < 0):
            warnings.warn(f"negative phenomenological rate at {T:.0f} K (eigenvalue separation too small?)", stacklevel=2)
        sep = abs(lam[n]) / max(abs(lam[n - 1]), 1e-300) if len(lam) > n else np.inf
        return K, lam[:n], sep, n_chem

    def _equilibrium_scale(self, T, off):
        """Symmetrizing scale sqrt(equilibrium populations) for a better-conditioned eigenproblem."""
        R, N = self.R, self.R.N
        s = np.ones(len(self.wells) * N + len(self.reservoirs))
        E_ref = min(R.Eg[w] for w in self.wells)
        for i, w in enumerate(self.wells):
            fw = R.rho[w] * np.exp(-(R.E + R.Eg[w] - E_ref) / (KB_CM * T))
            s[off[i]:off[i] + N] = np.sqrt(np.maximum(fw, 1e-280))
        return s
