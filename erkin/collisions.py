"""Collisional energy transfer."""
from dataclasses import dataclass

import numpy as np

from .constants import AMU, K_COLL_DEFAULT, KB_CM, KB_SI


@dataclass
class AlphaModel:
    """<dE_down>(T) = a (T/T0)^n in cm^-1."""
    a: float
    n: float = 0.0
    T0: float = 300.0

    def __call__(self, T):
        return self.a if not self.n else self.a * (T / self.T0) ** self.n

    @classmethod
    def parse(cls, value):
        if value is None or isinstance(value, AlphaModel):
            return value
        if isinstance(value, dict):
            extra = set(value) - {"a", "n", "T0"}
            if extra:
                raise ValueError(f"alpha: unknown keys {sorted(extra)} (give a, n, T0)")
            return cls(float(value["a"]), float(value.get("n", 0.0)), float(value.get("T0", 300.0)))
        return cls(float(value))


@dataclass
class LennardJones:
    sigma: float        # Angstrom
    epsilon: float      # K


def omega22(T_star):
    """Omega(2,2)*, Neufeld, Janzen & Aziz (1972)."""
    return (1.16145 * T_star ** -0.14874 + 0.52487 * np.exp(-0.77320 * T_star)
            + 2.16178 * np.exp(-2.43787 * T_star))


def lj_rate_constant(lj1, lj2, m1, m2, T):
    """Lennard-Jones collision rate constant (cm^3 s^-1); masses in amu."""
    sigma = 0.5 * (lj1.sigma + lj2.sigma) * 1e-8
    eps = np.sqrt(lj1.epsilon * lj2.epsilon)
    mu = m1 * m2 / (m1 + m2) * AMU
    v_rel = np.sqrt(8.0 * KB_SI * T / (np.pi * mu)) * 100.0
    return np.pi * sigma ** 2 * omega22(T / eps) * v_rel


def pair_rate_constant(species, name, collider, T, k_default=K_COLL_DEFAULT):
    a, b = species[name], species[collider]
    if a.lj is not None and b.lj is not None:
        return lj_rate_constant(a.lj, b.lj, a.mass, b.mass, T)
    return k_default


def collision_frequency(species, name, totals, T, k_default=K_COLL_DEFAULT):
    """Total collision frequency of `name` (s^-1)."""
    return sum(pair_rate_constant(species, name, m, T, k_default) * n_m for m, n_m in totals.items())


def alpha_for(species, name, collider, default):
    """<dE_down> of `name` with `collider`: pair value, then species value, then default."""
    a = species[name]
    if collider in a.energy_transfer:
        return a.energy_transfer[collider]
    if a.alpha is not None:
        return a.alpha
    return default


def down_kernel(E, alpha, dE, cutoff=15.0):
    """Unnormalized exponential-down kernel, cut at cutoff * alpha."""
    N = len(E); w = int(np.ceil(cutoff * alpha / dE)); D = np.zeros((N, N))
    for j in range(N):
        lo = max(0, j - w)
        D[lo:j, j] = np.exp(-(E[j] - E[lo:j]) / alpha)
    return D


def collision_matrix(down, rho, E, T, band=None):
    """Normalized exponential-down collision matrix G = P - I (columns sum to zero).

    Upward probabilities follow from detailed balance. The normalization C_j depends on the
    bins above j, so it is solved from the top of the grid down.
    """
    N = len(E)
    f_eq = rho * np.exp(-E / (KB_CM * T)); f_eq = np.maximum(f_eq / f_eq.max(), 1e-300)
    down_sum = 1.0 + down.sum(0)
    band = band or [np.nonzero(down[j])[0] for j in range(N)]
    C = np.zeros(N); g = np.zeros(N)
    for j in range(N - 1, -1, -1):
        i = band[j]
        up_sum = float(down[j, i] @ g[i]) / f_eq[j] if i.size else 0.0
        C[j] = down_sum[j] / max(1.0 - up_sum, 0.05)    # keep at least 5 % downward
        g[j] = f_eq[j] / C[j]
    P = down / C[None, :]
    P = P + (P * (f_eq[None, :] / f_eq[:, None])).T
    np.fill_diagonal(P, 0.0)
    np.fill_diagonal(P, -P.sum(0))
    return P
