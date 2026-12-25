"""Energy-resolved 0-D reactor (constant volume, adiabatic or isothermal).

Each species carries a population on the internal-energy grid E_i = i dE. Collisional energy transfer
(exponential down) and microcanonical chemistry act on these populations together.
"""
import warnings

import numpy as np
from scipy.integrate import solve_ivp

from .collisions import (AlphaModel, alpha_for, collision_frequency, collision_matrix, down_kernel,
                         pair_rate_constant)
from .constants import BOHR_M, CV_TRANS, C_CM, HARTREE_J, K_COLL_DEFAULT, KB_CM, KB_SI, number_density
from .mechanism import Channel, load_mechanism
from .statmech import (apply_electronic_levels, pst_orbital_coefficient, pst_orbital_dos, eckart_bin_mean,
                       hindered_rotor_dos, ped_marginal, q_el, q_hindered, q_rot, q_vib, rot_dos,
                       rovib_dos, thermal_wavelength3, translational_dos, vib_dos)

_trapezoid = getattr(np, "trapezoid", None) or np.trapz   # NumPy < 2.0: np.trapz


class Reactor:
    """Energy-resolved reactor; build it with Reactor.from_yaml."""

    @classmethod
    def from_yaml(cls, path, **override):
        species, reactions, opts = load_mechanism(path)
        opts.update(override)
        return cls(species, reactions, **opts)

    def __init__(self, species, reactions, dE=100.0, Emax=65000.0, alpha=AlphaModel(200.0, 0.85, 300.0),
                 k_coll=K_COLL_DEFAULT):
        self.species = {s.name: s for s in species}
        if len(self.species) != len(species):
            raise ValueError("duplicate species names in the mechanism")
        self.names = [s.name for s in species]
        self.reactions = reactions
        self.dE = float(dE)
        self.N = int(round(Emax / dE)) + 1
        self.E = np.arange(self.N) * self.dE
        self.alpha = AlphaModel.parse(alpha)
        self.k_coll = float(k_coll)
        self.T_fixed = None                             # K; None: adiabatic
        self.U0 = None                                  # cm^-1 cm^-3; set by initial_state
        self.coll_T_tol = 0.01                          # K
        self.T_cache_tol = 0.0                          # K
        self.coll_T_step = 5.0                          # K; None: exact at every T
        self._G_nodes = {}
        for rx in reactions:
            for s in rx.reactants + rx.products:
                if s not in self.species:
                    raise ValueError(f"{rx.label}: unknown species {s!r}")

        # rho_rv: rovibrational DOS (for PST); rho: with electronic levels.
        # All species share one absolute lattice, bin i at Eg + i dE with Eg = floor(E0 / dE) dE; each DOS
        # is split linearly onto it, so reaction energies are whole numbers of bins.
        self.rho, self.rho_rv, self.Eg = {}, {}, {}
        for nm, s in self.species.items():
            rv = self._with_rotors(rovib_dos(s.freqs, s.B, self.dE, self.N, s.symmetry_number), s.hindered_rotors, self.dE, self.N)
            self.Eg[nm] = np.floor(s.E0 / self.dE) * self.dE
            f = (s.E0 - self.Eg[nm]) / self.dE
            self.rho_rv[nm] = self._lattice(rv * s.optical_isomers, f)
            self.rho[nm] = self._lattice(apply_electronic_levels(rv, s.electronic_levels, self.dE, s.optical_isomers), f)

        self.width = {nm: int(np.nonzero(self.rho[nm])[0].max()) + 1 for nm in self.names}
        self._coll_species = [nm for nm in self.names if self.width[nm] > 1]
        for nm, sp in self.species.items():
            unknown = [c for c in sp.energy_transfer if c not in self.species]
            if unknown:
                raise ValueError(f"{nm}: energy_transfer colliders not in the mechanism: {unknown}")
        self.refresh_collisions()

        self.slices = {}
        offset = 0
        for nm in self.names:
            self.slices[nm] = slice(offset, offset + self.width[nm]); offset += self.width[nm]
        self.state_len = offset
        self._pair_idx = np.minimum(np.add.outer(np.arange(self.N), np.arange(self.N)), self.N - 1)

        self.channels = []
        self._channels_of = {}
        for i, rx in enumerate(reactions):
            self._add_channels(i, rx)

    def refresh_collisions(self):
        """Rebuild collider groups and kernels after changing alpha or energy_transfer."""
        # one collision matrix per group of colliders with the same <dE_down>(T)
        self._coll_groups = {}
        for nm in self._coll_species:
            groups = {}
            for c in self.names:
                a = alpha_for(self.species, nm, c, self.alpha)
                groups.setdefault((a.a, a.n, a.T0), (a, []))[1].append(c)
            self._coll_groups[nm] = list(groups.values())
        self._alpha_T_dependent = any(a.n for g in self._coll_groups.values() for a, _ in g)
        self._down = self._bands = None
        if not self._alpha_T_dependent:
            self._build_down(300.0)
        self._G_cache = None
        self._G_nodes = {}

    @staticmethod
    def _with_rotors(rho, rotors, dE, N):
        for levels, sym, _B in rotors:
            rho = np.convolve(rho, hindered_rotor_dos(levels, sym, dE, N))[:N]
        return rho

    def _ts_dos(self, rx, dE, N):
        """States per bin of a tight TS, from its zero-point level."""
        if not rx.B_ts:
            raise ValueError(f"{rx.label}: a tight TS needs rotational constants (geometry_ts or B_ts)")
        r = np.convolve(vib_dos(rx.freqs_ts, dE, N), rot_dos(rx.B_ts, dE, N, rx.symmetry_number_ts))[:N]
        r = self._with_rotors(r, rx.hindered_rotors_ts, dE, N)
        return apply_electronic_levels(r, rx.electronic_levels_ts, dE, rx.optical_isomers_ts)

    def _pst_dos(self, rho_a, rho_b, fragments, levels, n_sym_ts, C, m, dE, N):
        """States per bin of a PST TS: electronic levels x fragment rovibrational DOS x orbital states."""
        r = np.convolve(np.convolve(rho_a, rho_b)[:N], pst_orbital_dos(self._mu(fragments), C, dE, N, m))[:N]
        fa, fb = (self.species[s] for s in fragments)
        return apply_electronic_levels(r, levels, dE) * (fa.symmetry_number * fb.symmetry_number / n_sym_ts)

    def _build_down(self, T):
        self._down, self._bands = {}, {}
        for nm, groups in self._coll_groups.items():
            w = self.width[nm]
            self._down[nm] = [down_kernel(self.E[:w], a(T), self.dE) for a, _ in groups]
            self._bands[nm] = [[np.nonzero(D[j])[0] for j in range(w)] for D in self._down[nm]]

    def _collision_matrices_at(self, T):
        if self._alpha_T_dependent:
            self._build_down(T)
        return {nm: [collision_matrix(D, self.rho[nm][:self.width[nm]], self.E[:self.width[nm]], T, band)
                     for D, band in zip(self._down[nm], self._bands[nm])]
                for nm in self._coll_species}

    def _collision_matrices(self, T):
        """Normalized collision matrices per collider group at T.

        With coll_T_step = h they are built every h K and interpolated, keeping the rhs continuous in T.
        """
        h = self.coll_T_step
        if h is None:
            if self._G_cache is None or abs(self._G_cache[0] - T) > self.coll_T_tol:
                self._G_cache = (T, self._collision_matrices_at(T))
            return self._G_cache[1]
        Ta = np.floor(T / h) * h; w = (T - Ta) / h
        nodes = self._G_nodes
        for Tn in (Ta, Ta + h):
            if Tn not in nodes:
                nodes[Tn] = self._collision_matrices_at(Tn)
        if len(nodes) > 8:
            for k in sorted(nodes, key=lambda x: abs(x - T))[8:]:
                del nodes[k]
        A, B = nodes[Ta], nodes[Ta + h]
        return {nm: [(1 - w) * Ga + w * Gb for Ga, Gb in zip(A[nm], B[nm])] for nm in A}

    def collision_weights(self, nm, totals, T):
        """Collision frequency (s^-1) of nm with each collider group."""
        return [sum(pair_rate_constant(self.species, nm, c, T, self.k_coll) * totals.get(c, 0.0) for c in members)
                for _, members in self._coll_groups[nm]]

    def collision_operator(self, nm, totals, T):
        """Total collision matrix of nm (s^-1)."""
        Gs = self._collision_matrices(T)[nm]
        return sum(w * G for w, G in zip(self.collision_weights(nm, totals, T), Gs))

    def collision_frequencies(self, totals, T):
        return {nm: collision_frequency(self.species, nm, totals, T, self.k_coll) for nm in self._coll_species}

    def _mu(self, pair):
        a, b = (self.species[x] for x in pair)
        return a.mass * b.mass / (a.mass + b.mass)

    def _res_dos(self, pair):
        """Relative translational states per bin per cm^3 of a pair."""
        key = tuple(sorted(pair))
        c = self.__dict__.setdefault('_res_cache', {})
        if key not in c:
            c[key] = translational_dos(self._mu(key), self.dE, self.N)
        return c[key]

    def _side_dos(self, side):
        """DOS of a reaction side: a molecule, or a pair including relative translation."""
        if len(side) == 1:
            return self.rho[side[0]]
        a, b = side
        return np.convolve(np.convolve(self.rho[a], self.rho[b])[:self.N], self._res_dos(side))[:self.N]

    FIT_T = tuple(np.geomspace(500.0, 2500.0, 15))   # K
    PST_M_RANGE = (2.1, 200.0)

    def _pst_setup(self, rx, kind):
        """PST TS of a capture or outer step: (fragments, electronic levels, n_sym, C, m).

        Without given levels, the TS takes the ground-level degeneracy of the adduct (capture) or inner TS (outer).
        """
        spec = getattr(rx, kind)
        if kind == "capture":
            fragments = list(rx.reactants if len(rx.reactants) == 2 else rx.products)
            adduct = (rx.products if len(rx.reactants) == 2 else rx.reactants)[0]
            g = float(self.species[adduct].electronic_levels[0][0])
            n_sym_ts = float(rx.symmetry_number_ts) if rx.symmetry_number_ts is not None else self._pair_symmetry(fragments)
        else:
            fragments = list(rx.reactants if kind == "outer" else rx.products)
            if len(fragments) != 2:
                raise ValueError(f"{rx.label}: an outer TS needs a pair on its side")
            g = float(rx.electronic_levels_ts[0][0])
            n_sym_ts = self._pair_symmetry(fragments)
        if spec.electronic_levels is None:
            levels = ((g, 0.0),)
        else:
            levels = spec.electronic_levels
            self._check_pst_levels(rx, kind, fragments, levels)
        C, m = self._pst_potential(rx, kind, fragments, levels, n_sym_ts)
        return fragments, levels, n_sym_ts, C, m

    PST_LEVEL_TOL = 1.0   # cm^-1

    def _check_pst_levels(self, rx, kind, fragments, levels):
        """Each PST level must sit at a fragment asymptote and not exceed the states there."""
        a, b = (self.species[x] for x in fragments)
        pairs = [(ga * gb, Ea + Eb) for ga, Ea in a.electronic_levels for gb, Eb in b.electronic_levels]
        tol = self.PST_LEVEL_TOL
        for _, E in levels:
            cap = sum(gp for gp, Ep in pairs if abs(Ep - E) <= tol)
            used = sum(gl for gl, El in levels if abs(El - E) <= tol)
            if cap == 0:
                raise ValueError(f"{rx.label} ({kind}): PST level at {E:g} cm-1 is not a fragment asymptote of "
                                 f"{' + '.join(fragments)} (E_A + E_B: {sorted({round(Ep, 3) for _, Ep in pairs})})")
            if used > cap + 1e-9:
                raise ValueError(f"{rx.label} ({kind}): PST levels at {E:g} cm-1 hold g = {used:g}, more than the "
                                 f"{cap:g} fragment states of {' + '.join(fragments)} at that asymptote")

    def _pst_rate(self, fragments, levels, n_sym_ts, C, m, T):
        """Continuum PST capture rate (cm^3 molecule^-1 s^-1) for V = -C / r^m."""
        from math import gamma as Gamma
        from .constants import AMU, H_SI
        a, b = (self.species[s] for s in fragments)
        mu_amu = a.mass * b.mass / (a.mass + b.mass)
        c, p = pst_orbital_coefficient(mu_amu, C, m)
        kT = KB_SI * T
        k = c * Gamma(p + 1.0) * kT ** (p + 1.0) / (H_SI * (2 * np.pi * mu_amu * AMU * kT / H_SI ** 2) ** 1.5) * 1e6
        f_el = q_el(levels, T) / (q_el(a.electronic_levels, T) * q_el(b.electronic_levels, T))
        return k * f_el * a.symmetry_number * b.symmetry_number / n_sym_ts

    def _pst_potential(self, rx, kind, fragments, levels, n_sym_ts):
        """(C, m) of the PST potential: from Lennard-Jones (m = 6), given, or fitted to k = A T^n.

        The fit uses the PST temperature exponent 1/2 - 2/m; m outside PST_M_RANGE is clipped with a warning.
        """
        spec = getattr(rx, kind)
        i_rx = next(i for i, r in enumerate(self.reactions) if r is rx)
        cache = self.__dict__.setdefault("_pst_cache", {})
        if (i_rx, kind) in cache:
            return cache[(i_rx, kind)]["C_au"], cache[(i_rx, kind)]["m"]
        info = {"source": spec.source, "fragments": list(fragments)}
        if spec.capture_rate:
            A, n = spec.capture_rate
            T = np.asarray(self.FIT_T)
            f = np.array([self._pst_rate(fragments, levels, n_sym_ts, 1.0, 6.0, t) for t in T])
            k6 = 1.0 * T ** (1.0 / 6.0)
            y = np.log(A * T ** n) - np.log(f / k6)
            s = np.polyfit(np.log(T), y, 1)[0]
            lo, hi = self.PST_M_RANGE
            m = 2.0 / (0.5 - s) if s < 0.5 else np.inf
            if not lo <= m <= hi:
                mc = float(np.clip(m if np.isfinite(m) else hi, lo, hi))
                warnings.warn(f"{rx.label} ({kind}): capture rate A T^{n:g} needs a PST exponent m = {m:.3g} "
                              f"(T exponent {s:.3f}; PST spans -1/2 < s < 1/2); m set to {mc:g}", stacklevel=3)
                m = mc
            base = np.array([self._pst_rate(fragments, levels, n_sym_ts, 1.0, m, t) for t in T])
            C = float(np.exp(m / 2.0 * np.mean(np.log(A * T ** n) - np.log(base))))
            dev = np.array([self._pst_rate(fragments, levels, n_sym_ts, C, m, t) for t in T]) / (A * T ** n)
            info.update(A=A, n=n, max_dev=float(np.max(np.abs(np.log(dev)))))
        elif spec.C is not None:
            C, m = spec.C, spec.m
        else:
            a, b = (self.species[x] for x in fragments)
            if a.lj is None or b.lj is None:
                raise ValueError(f"{rx.label}: PST for {' + '.join(fragments)} needs Lennard-Jones data of both "
                                 f"fragments, potential_prefactor_au or capture_rate")
            sig = 0.5 * (a.lj.sigma + b.lj.sigma) * 1e-10
            C, m = 4.0 * np.sqrt(a.lj.epsilon * b.lj.epsilon) * KB_SI * sig ** 6 / (HARTREE_J * BOHR_M ** 6), 6.0
        info.update(C_au=float(C), m=float(m))
        cache[(i_rx, kind)] = info
        # report by label; a repeated label (e.g. two surfaces of one reaction) gets a counter: (label, kind, 2), ...
        report = self.__dict__.setdefault("pst_potentials", {})
        key, n = (rx.label, kind), 1
        while key in report:
            n += 1; key = (rx.label, kind, n)
        report[key] = info
        return C, m

    def _side_E0(self, side):
        return sum(self.species[s].E0 for s in side)

    def _side_Eg(self, side):
        return sum(self.Eg[s] for s in side)

    @staticmethod
    def _lattice(rho, f):
        """Shift a DOS by a fraction f of a bin."""
        if f <= 0.0:
            return rho
        out = (1.0 - f) * rho
        out[1:] += f * rho[:-1]
        return out

    def _add_channels(self, i, rx):
        """Two channels per reaction sharing one TS sum of states, k(E) = c dE W#(E) / rho(E).

        Symmetry numbers are in the densities and sums of states, and the two directions obey microcanonical
        detailed balance bin by bin. Nothing is fitted.
        """
        N, dE = self.N, self.dE
        for side in (rx.reactants, rx.products):
            if not 1 <= len(side) <= 2:
                raise ValueError(f"{rx.label}: each side must have 1 or 2 species")
        if rx.barrierless:
            if sorted(map(len, (rx.reactants, rx.products))) != [1, 2]:
                raise ValueError(f"{rx.label}: a barrierless step must be A <=> B + C")
            fragments, levels, n_sym_ts, C, m = self._pst_setup(rx, "capture")
            rho_ts = self._pst_dos(self.rho_rv[fragments[0]], self.rho_rv[fragments[1]], fragments, levels, n_sym_ts,
                                   C, m, dE, N)
            E_ts = self._side_Eg(fragments)
        elif rx.two_ts:
            rho_ts, E_ts = self._two_ts_dos(rx, dE, N)
        else:
            rho_ts = self._ts_dos(rx, dE, N)
            # TS on the absolute lattice, like a species
            E_exact = self._side_E0(rx.reactants) + rx.dE_ts
            E_ts = np.floor(E_exact / dE) * dE
            rho_ts = self._lattice(rho_ts, (E_exact - E_ts) / dE)
        # threshold and reaction energy are whole numbers of bins (exact detailed balance)
        x_fwd = int(round((E_ts - self._side_Eg(rx.reactants)) / dE))
        shift_fwd = int(round((self._side_Eg(rx.products) - self._side_Eg(rx.reactants)) / dE))
        # W# is piecewise linear (states spread uniformly over each bin); bin average
        # Wbar#_m = sum_{j<m} rho#_j + rho#_m / 2, cut below the higher asymptote (submerged TS).
        Wc = np.cumsum(rho_ts)
        W_at = lambda a: np.interp(a, np.arange(-1, N) + 0.5, np.concatenate([[0.0], Wc]), left=0.0, right=Wc[-1])
        a_cut = (max(self._side_E0(rx.reactants), self._side_E0(rx.products)) - E_ts) / dE

        def W_bin(a_mid):
            lo, hi = np.maximum(a_mid - 0.5, a_cut), a_mid + 0.5
            node = np.floor(a_mid - 0.5 - 0.5) + 1.5
            m1 = np.clip(node, lo, hi)
            I = 0.5 * (W_at(lo) + W_at(m1)) * (m1 - lo) + 0.5 * (W_at(m1) + W_at(hi)) * (hi - m1)
            return np.where(hi > lo, I, 0.0)
        idx = np.arange(N)
        # Eckart tunneling: Wbar#_tun(i) = sum_j rho#_j kbar_(i - j), kbar averaged over a bin. V1, V2 are
        # measured from the exact asymptotes, so kappa depends on total energy only (detailed balance).
        n0, W_tun = 0, None
        if rx.tunneling and not rx.barrierless and not rx.two_ts:
            V1 = E_exact - self._side_E0(rx.reactants)
            V2 = E_exact - self._side_E0(rx.products)
            if V1 <= 0 or V2 <= 0:
                raise ValueError(f"{rx.label}: Eckart tunneling needs a barrier above both asymptotes (a submerged TS "
                                 "tunnels from a pre-reactive complex, which would have to be a well)")
            n0 = int(np.floor((max(0.0, V1 - V2) - V1) / dE - 0.5))
            kbar = eckart_bin_mean(np.arange(n0, N), V1, V2, rx.tunneling, dE)
            W_tun = np.convolve(rho_ts, kbar)
        sides = ((rx.reactants, rx.products, x_fwd, shift_fwd, True),
                 (rx.products, rx.reactants, x_fwd - shift_fwd, -shift_fwd, rx.reversible))
        for side, other, x, shift, active in sides:
            k_unit = np.zeros(N); k_classical = None
            rho_side = np.maximum(self._side_dos(side), 1e-300)
            open_ = (idx - shift >= 0) & (idx - shift < N)
            k_unit[open_] = W_bin(idx[open_] - x) / rho_side[open_]
            if W_tun is not None:
                k_classical = k_unit
                k_unit = np.zeros(N)
                open_ = (idx - x >= n0) & (idx - shift >= 0) & (idx - shift < N)
                k_unit[open_] = W_tun[idx[open_] - x - n0] / rho_side[open_]
            ch = Channel(i, list(side), list(other), active, k_unit, shift, self._split_kernels(other), k_classical)
            ch.idx = len(self.channels)
            self.channels.append(ch)
            self._channels_of.setdefault(i, []).append(ch)

    @staticmethod
    def _ku(ch, classical=False):
        """W# / rho of a channel (with tunneling unless classical=True)."""
        k, kc = ch.k_unit, ch.k_unit_classical
        return (k if kc is None else kc) if classical else k

    def _h_eq(self, ch, ctx):
        """Normalized Boltzmann distribution of a channel's reactant side at T."""
        f = ctx['f_eq']
        if len(ch.reactants) == 1:
            return f[ch.reactants[0]]
        a, b = ch.reactants
        return self._conv(self._conv(f[a], f[b]), ctx['p_res'][tuple(sorted((a, b)))])

    def _split_kernels(self, products):
        """Statistical energy distribution of each product given the product-side energy."""
        if len(products) == 1:
            return [None]
        N, E, dE = self.N, self.E, self.dE
        res = self._res_dos(products)
        res = res / res.max()
        kernels = []
        for k, p in enumerate(products):
            rho_co = np.convolve(self.rho[products[1 - k]], res)[:N]
            K = np.zeros((N, N))
            for j in range(N):
                K[:, j] = ped_marginal(self.rho[p], rho_co, E[j], dE)
            kernels.append(K)
        return kernels

    def _q_species(self, s, T):
        return q_vib(s.freqs, T) * q_rot(s.B, s.symmetry_number, T) * q_el(s.electronic_levels, T) \
            * s.optical_isomers * np.prod([q_hindered(l, sy, T) for l, sy, _ in s.hindered_rotors])

    def _q_ts(self, rx, T):
        return q_vib(rx.freqs_ts, T) * q_rot(rx.B_ts, rx.symmetry_number_ts, T) * q_el(rx.electronic_levels_ts, T) \
            * rx.optical_isomers_ts * np.prod([q_hindered(l, sy, T) for l, sy, _ in rx.hindered_rotors_ts])

    def _q_side(self, side, T):
        sp = [self.species[x] for x in side]
        Q = np.prod([self._q_species(x, T) for x in sp])
        if len(sp) == 2:
            Q /= thermal_wavelength3(sp[0].mass, sp[1].mass, T)
        return Q

    def k_tst(self, rx, T, side=None):
        """Canonical TST rate constant from the same molecular data (no tunneling)."""
        side = list(rx.reactants if side is None else side)
        barrier = self._side_E0(rx.reactants) + rx.dE_ts - self._side_E0(side)
        return KB_CM * T * C_CM * self._q_ts(rx, T) / self._q_side(side, T) * np.exp(-barrier / (KB_CM * T))

    def _pair_symmetry(self, fragments):
        fa, fb = (self.species[s] for s in fragments)
        return fa.symmetry_number * fb.symmetry_number * (2.0 if fragments[0] == fragments[1] else 1.0)

    def k_pst(self, rx, T):
        """Continuum PST capture rate of a barrierless reaction (cm^3 molecule^-1 s^-1)."""
        fragments, levels, n_sym_ts, C, m = self._pst_setup(rx, "capture")
        return self._pst_rate(fragments, levels, n_sym_ts, C, m, T)

    def _rv_dos(self, nm, dE, N):
        s = self.species[nm]
        return self._with_rotors(rovib_dos(s.freqs, s.B, dE, N, s.symmetry_number), s.hindered_rotors, dE, N) * s.optical_isomers

    def _components(self, rx, dE, N):
        """TSs in series of a two-TS reaction: inner tight TS and PST outer TS(s)."""
        out = []
        if rx.inner:
            out.append((self._ts_dos(rx, dE, N), self._side_E0(rx.reactants) + rx.dE_ts))
        for kind in ("outer", "outer_products"):
            if getattr(rx, kind) is None:
                continue
            side, levels, sig, C, m = self._pst_setup(rx, kind)
            r = self._pst_dos(self._rv_dos(side[0], dE, N), self._rv_dos(side[1], dE, N), side, levels, sig, C, m, dE, N)
            out.append((r, self._side_E0(side)))
        return out

    def _W_eff_edges(self, rx, edges, dE_c, N_c):
        """Effective sum of states 1 / sum(1 / W_i) of the TSs in series."""
        inv = np.zeros(len(edges)); zero = np.zeros(len(edges), bool)
        for r, E0 in self._components(rx, dE_c, N_c):
            Wc = np.concatenate([[0.0], np.cumsum(r)])
            W = np.interp(edges - E0, (np.arange(N_c + 1) - 0.5) * dE_c, Wc, left=0.0, right=Wc[-1])
            zero |= W <= 0
            inv += 1.0 / np.maximum(W, 1e-300)
        return np.where(zero, 0.0, 1.0 / inv)

    def _two_ts_dos(self, rx, dE, N):
        zeros = [E0 for _, E0 in self._components(rx, dE, 2)]
        Eo = np.floor(min(zeros) / dE) * dE
        edges = Eo + (np.arange(N + 1) - 0.5) * dE
        W = self._W_eff_edges(rx, edges, dE, N)
        return np.diff(W), Eo

    def k_two_ts(self, rx, side, T, dE_fine=None):
        """Continuum-limit thermal rate constant of a two-TS channel."""
        dEf = dE_fine or min(self.dE / 5.0, 10.0)
        Nf = int(np.ceil(self.N * self.dE / dEf))
        key = (rx.label, dEf)
        cache = self.__dict__.setdefault('_two_ts_cache', {})
        if key not in cache:
            top = max(self._side_E0(rx.reactants), self._side_E0(rx.products))
            E = top + np.arange(Nf) * dEf
            cache[key] = (E, self._W_eff_edges(rx, E, dEf, Nf))
        E, W = cache[key]
        kT = KB_CM * T
        E0s = self._side_E0(side)
        integ = _trapezoid(W * np.exp(-(E - E0s) / kT), E)
        return C_CM * integ / self._q_side(side, T)

    def _submerged_factor(self, rx, T, dE_fine=1.0):
        """Correction to canonical TST for a TS below the higher asymptote (1 if not submerged)."""
        # no flux below the higher asymptote in either direction
        top = max(self._side_E0(rx.reactants), self._side_E0(rx.products))
        b = self._side_E0(rx.reactants) + rx.dE_ts - top
        if b >= 0:
            return 1.0
        a = -b; kT = KB_CM * T
        Nf = int(np.ceil(a / dE_fine)) + 2
        rho = self._ts_dos(rx, dE_fine, Nf)
        u = np.arange(Nf) * dE_fine
        inside = u <= a
        W_a = rho[inside].sum()
        part = float(np.sum(rho[inside] * np.exp(-u[inside] / kT)))
        Q = self._q_ts(rx, T)
        return (W_a * np.exp(-a / kT) + Q - part) / Q

    def k_reference(self, ch, T):
        """Continuum (dE -> 0) thermal rate constant of a channel's own model; used only by continuum_ratio."""
        rx = self.reactions[ch.reaction]
        if rx.two_ts:
            return self.k_two_ts(rx, ch.reactants, T)
        if not rx.barrierless:
            return self.k_tst(rx, T, ch.reactants) * self._submerged_factor(rx, T)
        kc = self.k_pst(rx, T)
        if len(ch.reactants) == 2:
            return kc
        frag = rx.reactants if len(rx.reactants) == 2 else rx.products
        return kc / self.K_eq_side(list(frag), list(ch.reactants), T)

    def _eta(self):
        return C_CM * self.dE

    def _conv(self, u, v):
        """Convolution on the grid; the tail is folded into the top bin."""
        w = np.convolve(u, v); out = w[:self.N].copy(); out[-1] += w[self.N:].sum(); return out

    def continuum_ratio(self, ch, T):
        """k_grid / k_reference without tunneling: the discretization error of the grid (diagnostic)."""
        ctx = self.thermal_context(T, {})
        k_grid = float(self._eta() * self._ku(ch, classical=True) @ self._h_eq(ch, ctx))
        with np.errstate(all="ignore"):
            k_ref = self.k_reference(ch, T)
            return k_grid / k_ref if k_ref > 0 else np.nan

    def _Q_analytic(self, nm, T):
        """Molecular partition function per cm^3, zero at E0."""
        s = self.species[nm]
        from .constants import AMU, H_SI, KB_SI
        q_tr = (2 * np.pi * s.mass * AMU * KB_SI * T / H_SI**2) ** 1.5 * 1e-6
        return q_tr * self._q_species(s, T)

    def K_eq_side(self, reac, prod, T):
        """Equilibrium constant (molecule cm^-3 units) from the analytic partition functions."""
        q = lambda side: np.prod([self._Q_analytic(s, T) for s in side])
        dE0 = self._side_E0(prod) - self._side_E0(reac)
        return q(prod) / q(reac) * np.exp(-dE0 / (KB_CM * T))

    def K_eq(self, rx, T):
        return self.K_eq_side(rx.reactants, rx.products, T)

    def thermal_rate_constant(self, label, T):
        """Thermal high-pressure rate constant of the channels with this label, e.g. "H + HO2 -> H2 + O2"."""
        matches = [c for c in self.channels if c.label == label]
        if not matches:
            raise KeyError(f"no channel {label!r}; labels look like 'A + B -> C + D'")
        ctx = self.thermal_context(T, {})
        return sum(self.channel_thermal_rate(c, ctx) for c in matches)

    def channel_thermal_rate(self, ch, ctx):
        k = self._eta() * self._ku(ch)
        return float(k @ self._h_eq(ch, ctx))

    def populations(self, y, nm):
        n = np.zeros(self.N)
        n[:self.width[nm]] = y[self.slices[nm]]
        return n

    def _boltzmann(self, nm, T):
        f = self.rho[nm] * np.exp(-self.E / (KB_CM * T))
        return f / f.sum()

    def _normalized(self, mole_fractions):
        unknown = [s for s in mole_fractions if s not in self.species]
        if unknown:
            raise KeyError(f"species not in the mechanism: {unknown}")
        if any(x < 0 for x in mole_fractions.values()):
            raise ValueError("mole fractions must be non-negative")
        total = float(sum(mole_fractions.values()))
        if total <= 0:
            raise ValueError("mole fractions sum to zero")
        if abs(total - 1.0) > 1e-6:
            warnings.warn(f"mole fractions sum to {total:.6g}; normalized to 1", stacklevel=3)
        return {s: x / total for s, x in mole_fractions.items()}

    def initial_state(self, mole_fractions, T0, P0_atm):
        """Boltzmann populations at T0 for the given mole fractions."""
        X = self._normalized(mole_fractions)
        n_total = number_density(P0_atm, T0)
        y0 = np.zeros(self.state_len)
        for nm, x in X.items():
            y0[self.slices[nm]] = x * n_total * self._boltzmann(nm, T0)[:self.width[nm]]
        self.U0 = self.total_energy(y0, T0)
        return y0

    def _internal_energy(self, y):
        return sum(float((self.Eg[nm] + self.E[:self.width[nm]]) @ y[self.slices[nm]]) for nm in self.names)

    def total_energy(self, y, T):
        return self._internal_energy(y) + CV_TRANS * float(np.sum(y)) * T

    def temperature(self, y):
        """Translational temperature from energy conservation.

        Uses the total energy U0 set by initial_state; for a state from elsewhere set R.U0 = R.total_energy(y, T).
        """
        if self.T_fixed is not None:
            return self.T_fixed
        if self.U0 is None:
            raise RuntimeError("total energy U0 not set: call initial_state, or set R.U0 = R.total_energy(y0, T0)")
        return max((self.U0 - self._internal_energy(y)) / (CV_TRANS * float(np.sum(y))), 250.0)

    def temperature_equilibrated(self, y):
        """Temperature as if every species were Boltzmann at it."""
        if self.U0 is None:
            raise RuntimeError("total energy U0 not set: call initial_state, or set R.U0 = R.total_energy(y0, T0)")
        totals = {nm: max(y[self.slices[nm]].sum(), 1e-30) for nm in self.names}
        def energy(T):
            u = 0.0
            for nm, tot in totals.items():
                u += tot * (self.Eg[nm] + self.E @ self._boltzmann(nm, T) + CV_TRANS * T)
            return u
        return self._bisect(energy, 200.0, 7000.0, 50)

    def _bisect(self, energy, lo, hi, iters):
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if energy(mid) < self.U0 else (lo, mid)
        return 0.5 * (lo + hi)

    def _shapes(self, T):
        bz = np.exp(-self.E / (KB_CM * T))
        f_eq = {nm: self._boltzmann(nm, T) for nm in self.names}
        p_res = {}
        for ch in self.channels:
            if len(ch.reactants) == 2:
                key = tuple(sorted(ch.reactants))
                if key not in p_res:
                    pr = self._res_dos(key) * bz; p_res[key] = pr / pr.sum()
        return dict(T=T, f_eq=f_eq, p_res=p_res)

    def thermal_context(self, T, totals, n=None):
        """Source-term context at T for given totals and, optionally, populations n."""
        c = getattr(self, "_T_cache", None)
        if c is not None and abs(c["T"] - T) <= self.T_cache_tol:
            tc = c
        else:
            tc = self._shapes(T)
            self._T_cache = tc
        f_eq = tc['f_eq']
        totals = {nm: max(totals.get(nm, 0.0), 1e-30) for nm in self.names}
        if n is None:
            n = {nm: totals[nm] * f_eq[nm] for nm in self.names}
        return dict(T=T, n=n, totals=totals, f_eq=f_eq, p_res=tc['p_res'])

    def _context(self, y):
        T = self.temperature(y)
        n = {nm: self.populations(y, nm) for nm in self.names}
        totals = {nm: n[nm].sum() for nm in self.names}
        return self.thermal_context(T, totals, n)

    def _zeros(self):
        return {nm: np.zeros(self.N) for nm in self.names}

    def _pack(self, dn):
        return np.concatenate([dn[nm][:self.width[nm]] for nm in self.names])

    def _add_collisions(self, ctx, dn):
        T = ctx['T']
        for nm, Gs in self._collision_matrices(T).items():
            m = self.width[nm]
            n = ctx['n'][nm][:m]
            for w, G in zip(self.collision_weights(nm, ctx['totals'], T), Gs):
                dn[nm][:m] += w * (G @ n)

    def _add_channel(self, ch, ctx, dn):
        N, n = self.N, ctx['n']
        k = self._eta() * self._ku(ch)
        if len(ch.reactants) == 1:
            a = ch.reactants[0]
            rate = k * n[a]
            dn[a] -= rate
        else:
            a, b = ch.reactants
            p_tr = ctx['p_res'][tuple(sorted(ch.reactants))]
            na, nb = n[a], n[b]
            rate = k * self._conv(self._conv(na, nb), p_tr)
            k_pair = k[self._pair_idx]
            dn[a] -= na * (k_pair @ self._conv(nb, p_tr))
            dn[b] -= nb * (k_pair @ self._conv(na, p_tr))
        born = np.zeros(N)
        j = np.nonzero(rate)[0]
        np.add.at(born, np.clip(j - ch.shift, 0, N - 1), rate[j])
        for p, K in zip(ch.products, ch.splits):
            dn[p] += born if K is None else K @ born

    def rhs(self, t, y):
        ctx = self._context(y)
        dn = self._zeros()
        self._add_collisions(ctx, dn)
        for ch in self.channels:
            if ch.active:
                self._add_channel(ch, ctx, dn)
        return self._pack(dn)

    def _conv_matrix(self, v):
        """C(v) with C(v) @ u == _conv(u, v)."""
        N = self.N
        i, j = np.indices((N, N))
        C = np.where(i >= j, v[np.clip(i - j, 0, N - 1)], 0.0)
        tail = np.cumsum(v[::-1])[::-1]
        C[-1, :] = tail[N - 1 - np.arange(N)]
        return C

    def _rhs_at(self, y, T):
        n = {nm: self.populations(y, nm) for nm in self.names}
        ctx = self.thermal_context(T, {nm: n[nm].sum() for nm in self.names}, n)
        dn = self._zeros()
        self._add_collisions(ctx, dn)
        for ch in self.channels:
            if ch.active:
                self._add_channel(ch, ctx, dn)
        return self._pack(dn)

    def jac(self, t, y):
        """Jacobian for the stiff solver.

        Exact at fixed T; the temperature feedback is a rank-one term with dRHS/dT by central difference.
        """
        T = self.temperature(y)
        N, sl, wd = self.N, self.slices, self.width
        n = {nm: self.populations(y, nm) for nm in self.names}
        totals = {nm: n[nm].sum() for nm in self.names}
        ctx = self.thermal_context(T, totals, n)
        J = np.zeros((self.state_len, self.state_len))

        def put(p, s, M):
            J[sl[p], sl[s]] += M[:wd[p], :wd[s]]

        for nm, Gs in self._collision_matrices(T).items():
            for w, G, (_, members) in zip(self.collision_weights(nm, ctx['totals'], T), Gs,
                                          self._coll_groups[nm]):
                J[sl[nm], sl[nm]] += w * G
                Gn = G @ n[nm][:wd[nm]]         # collision frequencies depend on the colliders' totals
                for c in members:
                    if c in sl:
                        z = pair_rate_constant(self.species, nm, c, T, self.k_coll)
                        J[sl[nm], sl[c]] += z * Gn[:, None]
        idx = np.arange(N)
        for ch in self.channels:
            if not ch.active:
                continue
            k = self._eta() * self._ku(ch)
            S = np.zeros((N, N)); S[np.clip(idx - ch.shift, 0, N - 1), idx] = 1.0
            if len(ch.reactants) == 1:
                a = ch.reactants[0]
                dR = {a: np.diag(k)}
                put(a, a, -dR[a])
            else:
                a, b = ch.reactants
                p_pair = ctx['p_res'][tuple(sorted(ch.reactants))]
                na, nb = n[a], n[b]
                Cp = self._conv_matrix(p_pair)
                kP = k[self._pair_idx]
                dR = {}
                for x, nx, other, no in ((a, na, b, nb), (b, nb, a, na)):
                    dRx = k[:, None] * (Cp @ self._conv_matrix(no))
                    dR[x] = dR.get(x, 0.0) + dRx
                    v_o = Cp @ no
                    put(x, x, np.diag(-(kP @ v_o)))
                    put(x, other, -nx[:, None] * (kP @ Cp))
            for s, M in dR.items():
                born = S @ M
                for p, K in zip(ch.products, ch.splits):
                    put(p, s, born if K is None else K @ born)
        if self.T_fixed is None:
            dT = 1e-4 * T
            f1, f0 = self._rhs_at(y, T + dT), self._rhs_at(y, T - dT)
            self.thermal_context(T, totals, n)
            dfdT = (f1 - f0) / (2 * dT)
            dUdy = np.concatenate([self.Eg[nm] + CV_TRANS * T + self.E[:wd[nm]] for nm in self.names])
            dUdT = CV_TRANS * float(np.sum(y))
            J += np.outer(dfdT, -dUdy / dUdT)
        return J

    def rate_terms(self, y):
        """rhs split by pathway: {"collision": dn, channel label: dn}; the terms sum to rhs(y)."""
        ctx = self._context(y)
        terms = {'collision': self._zeros()}
        self._add_collisions(ctx, terms['collision'])
        for ch in self.channels:
            if ch.active:
                self._add_channel(ch, ctx, terms.setdefault(ch.label, self._zeros()))
        terms = {lab: {nm: d[nm][:self.width[nm]] for nm in self.names} for lab, d in terms.items()}
        return terms, ctx['T']

    def solve(self, y0, t_end, npts=200, stop_dT=None, method='BDF', rtol=1e-4, atol=None,
              blas_threads=1, analytic_jac=True):
        """Integrate with an implicit stiff solver. Returns (t, Y).

        y0 comes from initial_state, which also sets the total energy U0 (or set R.U0 = R.total_energy(y0, T0)).

        stop_dT: stop after |T - T0| reaches stop_dT. atol is per energy bin (default 2e-11 * total density).
        blas_threads limits BLAS threads (multithreaded BLAS is slow for these small dense problems).
        """
        if blas_threads is not None:
            try:
                from threadpoolctl import threadpool_limits
            except ImportError:
                threadpool_limits = None
            if threadpool_limits is not None:
                with threadpool_limits(limits=blas_threads):
                    return self.solve(y0, t_end, npts, stop_dT, method, rtol, atol, None, analytic_jac)
        if atol is None:
            atol = 2e-11 * float(np.sum(y0))
        jac = self.jac if (analytic_jac and method in ('BDF', 'Radau', 'LSODA')) else None
        if stop_dT is None:
            sol = solve_ivp(self.rhs, (0.0, t_end), y0, method=method, rtol=rtol, atol=atol, jac=jac,
                            t_eval=np.linspace(0.0, t_end, npts))
            t, Y = sol.t, sol.y
        else:
            T_start = self.temperature(y0)
            def reached(t, y):
                return abs(self.temperature(y) - T_start) - stop_dT
            reached.terminal, reached.direction = True, 1
            sol = solve_ivp(self.rhs, (0.0, t_end), y0, method=method, rtol=rtol, atol=atol, jac=jac,
                            events=reached, dense_output=True)
            if sol.sol is None or len(sol.t) < 2:
                t, Y = sol.t, sol.y
            else:
                t = np.linspace(0.0, sol.t[-1], npts); Y = sol.sol(t)
        worst = min((Y[self.slices[nm]].sum(0).min(), nm) for nm in self.names)
        if worst[0] < -1e-6 * float(np.sum(y0)):
            warnings.warn(f"{worst[1]} went negative (mole fraction {worst[0] / np.sum(y0):.1e}); "
                          f"tighten atol (used {atol:.1e} per bin)", stacklevel=2)
        return t, Y
