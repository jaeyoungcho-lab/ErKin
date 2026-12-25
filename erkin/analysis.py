"""Ignition runs and their analysis."""
from dataclasses import dataclass

import numpy as np

from .constants import KB_CM


@dataclass
class Ignition:
    """Result of run_ignition; Y[:, k] is the state at t[k]."""
    reactor: object
    t: np.ndarray               # s
    Y: np.ndarray
    T: np.ndarray               # K, equilibrated temperature
    X: dict                     # {species: mole fraction vs t}
    tau: float                  # s, max dT/dt
    T0: float
    P_atm: float

    def index(self, t):
        return int(np.argmin(np.abs(self.t - t)))

    def state(self, t):
        return self.Y[:, self.index(t)]


def ignition_delay(t, T):
    t, T = np.asarray(t), np.asarray(T)
    return float(t[int(np.argmax(np.gradient(T, t)))])


def species_profiles(R, Y):
    return {nm: Y[R.slices[nm]].sum(0) for nm in R.names}


def run_ignition(R, X, T0, P_atm, t_end, npts=300, stop_dT=None, rtol=1e-4, atol_rel=1e-17):
    """Adiabatic constant-volume ignition from Boltzmann populations at T0 (K), P_atm (atm).

    stop_dT: stop after a temperature rise of stop_dT K. atol_rel: absolute tolerance per bin
    relative to the total density.
    """
    y0 = R.initial_state(X, T0, P_atm)
    t, Y = R.solve(y0, t_end, npts=npts, stop_dT=stop_dT, rtol=rtol, atol=atol_rel * y0.sum())
    T = np.array([R.temperature_equilibrated(Y[:, k]) for k in range(len(t))])
    tot = Y.sum(0)
    X_t = {nm: v / tot for nm, v in species_profiles(R, Y).items()}
    return Ignition(R, t, Y, T, X_t, ignition_delay(t, T), T0, P_atm)


def energy_distribution(R, y, species):
    """Energy distribution of `species` at state y, with the Boltzmann distribution at the same T and total.
    E is measured from the zero-point level."""
    s = R.species[species]
    T = R.temperature(y)
    w = R.width[species]
    n = y[R.slices[species]].copy()
    tot = n.sum()
    fb = R._boltzmann(species, T)[:w] * tot
    E = R.E[:w] + R.Eg[species] - s.E0
    mean = lambda f: float(E @ f / max(f.sum(), 1e-300))
    return dict(E=E, n=n, boltzmann=fb, T=T, total=float(tot), mean_E=mean(n), mean_E_boltzmann=mean(fb))


def thresholds(R, species):
    """{label: threshold energy above the zero-point level} of the unimolecular channels of `species`."""
    out = {}
    s = R.species[species]
    for ch in R.channels:
        if ch.active and ch.reactants == [species]:
            nz = np.nonzero(R._ku(ch, classical=True) > 0)[0]
            if nz.size:
                out[ch.label] = float(R.E[nz[0]] + R.Eg[species] - s.E0)
    return out


def pathways(R, y, species):
    """Energy-resolved production (> 0) and consumption (< 0) of `species` at state y, per channel label
    and 'collision'."""
    s = R.species[species]
    terms, T = R.rate_terms(y)
    out = {lab: d[species] for lab, d in terms.items() if np.any(d[species] != 0.0)}
    E = R.E[:R.width[species]] + R.Eg[species] - s.E0
    net = np.sum(list(out.values()), axis=0) if out else np.zeros(R.width[species])
    return dict(E=E, T=T, terms=out, net=net, rates={lab: float(v.sum()) for lab, v in out.items()})


def boltzmann_temperature_of(R, y, species):
    """Temperature of the Boltzmann distribution with the same mean energy as `species` at y."""
    d = energy_distribution(R, y, species)
    lo, hi = 50.0, 20000.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f = R.rho[species] * np.exp(-R.E / (KB_CM * mid))
        m = float((R.E + R.Eg[species] - R.species[species].E0) @ f / f.sum())
        lo, hi = (mid, hi) if m < d["mean_E"] else (lo, mid)
    return 0.5 * (lo + hi)
