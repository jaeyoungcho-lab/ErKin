"""Densities of states and partition functions on the energy grid."""
import numpy as np

from .constants import AMU, H_SI, KB_CM, KB_SI


def _level_comb(levels, weights, dE, N):
    """States per bin of discrete levels; off-grid levels are split linearly between neighbouring bins."""
    r = np.zeros(N + 1)
    x = np.asarray(levels, float) / dE
    j = np.floor(x).astype(int); w1 = x - j
    ok = j < N
    np.add.at(r, j[ok], np.asarray(weights, float)[ok] * (1.0 - w1[ok]))
    np.add.at(r, j[ok] + 1, np.asarray(weights, float)[ok] * w1[ok])
    return r[:N]


def vib_dos(freqs, dE, N):
    """Harmonic vibrational states per bin (Beyer-Swinehart).

    Each mode's ladder v*f is split linearly between bins instead of rounding f to the grid.
    """
    r = np.zeros(N); r[0] = 1.0
    Emax = (N - 1) * dE
    for f in freqs:
        f = float(f)
        if f <= 0:
            raise ValueError(f"vibrational frequency {f} cm-1 must be positive")
        v = np.arange(int(Emax // f) + 1)
        comb = _level_comb(v * f, np.ones(v.size), dE, N)
        r = np.convolve(r, comb)[:N]
    return r


def rot_dos(B, dE, N, n_sym=1):
    """Classical rigid-rotor states per bin, integrated exactly over each bin.

    The symmetry number enters the density, so no separate reaction-path degeneracy is needed.
    """
    r = np.zeros(N)
    if not B:
        r[0] = 1.0
        return r
    E = np.arange(N) * dE
    lo = np.maximum(E - 0.5 * dE, 0.0); hi = E + 0.5 * dE
    if len(B) == 1:
        r[:] = (hi - lo) / B[0]
    else:
        r[:] = (4.0 / 3.0) * (hi ** 1.5 - lo ** 1.5) / np.sqrt(B[0] * B[1] * (B[2] if len(B) >= 3 else B[1]))
    return r / float(n_sym)


def rovib_dos(freqs, B, dE, N, n_sym=1):
    """Rovibrational states per bin."""
    if not freqs:
        return rot_dos(B, dE, N, n_sym)
    return np.convolve(vib_dos(freqs, dE, N), rot_dos(B, dE, N, n_sym))[:N]


def apply_electronic_levels(rho, levels, dE, multiplier=1.0):
    """Convolve rho with electronic levels [(g, E)]; multiplier counts optical isomers."""
    N = len(rho)
    out = np.zeros(N)
    for g, El in levels:
        x = float(El) / dE
        j0 = int(np.floor(x)); w1 = x - j0
        for j, w in ((j0, 1.0 - w1), (j0 + 1, w1)):
            if w > 0.0 and 0 <= j < N:
                out[j:] += g * w * rho[:N - j]
    return out * multiplier


def q_vib(freqs, T):
    return float(np.prod([1.0 / (1.0 - np.exp(-f / (KB_CM * T))) for f in freqs])) if freqs else 1.0


def q_rot(B, n_sym, T):
    if not B:
        return 1.0
    if len(B) == 1:
        return KB_CM * T / (n_sym * B[0])
    Bprod = B[0] * B[1] * (B[2] if len(B) >= 3 else B[1])
    return np.sqrt(np.pi) / n_sym * (KB_CM * T) ** 1.5 / np.sqrt(Bprod)


def q_el(levels, T):
    return float(sum(g * np.exp(-E / (KB_CM * T)) for g, E in levels))


def thermal_wavelength3(m1, m2, T):
    """Thermal de Broglie wavelength cubed (cm^3) for the reduced mass."""
    mu = m1 * m2 / (m1 + m2) * AMU
    return (H_SI / np.sqrt(2.0 * np.pi * mu * KB_SI * T) * 100.0) ** 3


def ped_marginal(rho_p, rho_co, E_avail, dE):
    """Statistical product energy distribution, P(E_p) ~ rho_p(E_p) rho_co(E_avail - E_p)."""
    N = len(rho_p); ix = min(int(round(E_avail / dE)), N - 1)
    p = np.zeros(N)
    if ix <= 0:
        p[0] = 1.0
        return p
    p[:ix + 1] = rho_p[:ix + 1] * rho_co[ix::-1]
    return p / p.sum() if p.sum() > 0 else p


def eckart_transmission(E, V1, V2, imag_freq):
    """Exact transmission through an unsymmetric Eckart barrier (Johnston and Heicklen 1962).

    V1, V2: barrier heights above reactants and products; E above reactants (all cm^-1).
    """
    E = np.asarray(E, dtype=float)
    out = np.zeros_like(E)
    if V1 <= 0 or V2 <= 0:
        return np.where(E >= max(V1, V1 - V2, 0.0), 1.0, 0.0)
    A, B = V1 - V2, (np.sqrt(V1) + np.sqrt(V2)) ** 2
    # length scale from the barrier curvature: C = (h nu)^2 / (8 |V''|) at l = 1
    pot = lambda x: A * np.exp(x) / (1 + np.exp(x)) + B * np.exp(x) / (1 + np.exp(x)) ** 2
    x0 = np.log((B + A) / (B - A)) if B > abs(A) else 0.0
    h = 1e-3
    c = abs(pot(x0 + h) - 2 * pot(x0) + pot(x0 - h)) / h ** 2
    C = imag_freq ** 2 / (8.0 * c)
    ok = (E > 0.0) & (E > A)
    if not np.any(ok):
        return out
    a = 0.5 * np.sqrt(E[ok] / C)
    b = 0.5 * np.sqrt((E[ok] - A) / C)
    P, M = 2 * np.pi * (a + b), 2 * np.pi * (a - b)
    ex = lambda x: np.exp(np.clip(x, -700.0, 700.0))
    num = 1.0 + ex(-2 * P) - ex(M - P) - ex(-M - P)        # scaled by 2 e^-P to avoid overflow
    if B >= C:
        D = 2 * np.pi * 0.5 * np.sqrt((B - C) / C)
        dd = ex(D - P) + ex(-D - P)
    else:
        dd = 2.0 * np.cos(2 * np.pi * 0.5 * np.sqrt((C - B) / C)) * ex(-P)
    out[ok] = np.clip(num / (1.0 + ex(-2 * P) + dd), 0.0, 1.0)
    return out


def eckart_bin_mean(n, V1, V2, imag_freq, dE, nodes=24):
    """Eckart transmission averaged over one TS bin (Gauss-Legendre)."""
    n = np.asarray(n, dtype=float)
    x, w = np.polynomial.legendre.leggauss(nodes)
    cut = max(0.0, V1 - V2)
    lo = np.maximum(-0.5 * dE, cut - V1 - n * dE)
    hi = np.full_like(n, 0.5 * dE)
    out = np.zeros_like(n)
    ok = hi > lo
    if np.any(ok):
        m, h = 0.5 * (lo[ok] + hi[ok]), 0.5 * (hi[ok] - lo[ok])
        e = m[:, None] + h[:, None] * x[None, :]
        k = eckart_transmission((V1 + n[ok, None] * dE + e).ravel(), V1, V2, imag_freq).reshape(e.shape)
        out[ok] = h * (k @ w) / dE
    return out


def hindered_rotor_levels(potential, n_sym, B, Emax):
    """1-D hindered-rotor levels up to Emax (cm^-1, from the ground level).

    V is given on an even grid over one period 2 pi / n_sym; solved in the free-rotor basis.
    """
    V = np.asarray(potential, dtype=float)
    n = len(V)
    c = np.fft.rfft(V) / n
    M = int(np.sqrt((Emax + V.max() - V.min()) / B)) + 30
    m = np.arange(-M, M + 1)
    H = np.diag(B * m.astype(float) ** 2 + c[0].real).astype(complex)
    for k in range(1, len(c)):
        if n % 2 == 0 and k == n // 2:
            ck = c[k].real                         # Nyquist term
        else:
            ck = c[k]
        s = k * n_sym
        if s > 2 * M:
            break
        idx = np.arange(len(m) - s)
        H[idx + s, idx] += ck
        H[idx, idx + s] += np.conj(ck)
    E = np.linalg.eigvalsh(H)
    E = E - E[0]
    return E[E <= Emax]


def hindered_rotor_dos(levels, n_sym, dE, N):
    """Hindered-rotor states per bin, divided by the rotor symmetry number."""
    lv = np.asarray(levels, float)
    return _level_comb(lv, np.full(lv.size, 1.0 / n_sym), dE, N)


def q_hindered(levels, n_sym, T):
    return float(np.sum(np.exp(-np.asarray(levels) / (KB_CM * T)))) / n_sym


def pst_orbital_coefficient(mu_amu, C_au, m):
    """Phase space theory orbital states W(E) = c E^p for V = -C / r^m (C in atomic units).

    The power of C is taken in atomic units to avoid underflow at large m.
    """
    from .constants import AMU, BOHR_M, H_SI, HARTREE_J
    hbar = H_SI / (2.0 * np.pi)
    mu = mu_amu * AMU
    p = (m - 2.0) / m
    mC = (m * C_au) ** (2.0 / m) * HARTREE_J ** (2.0 / m) * BOHR_M ** 2
    return mu / hbar ** 2 * mC * (2.0 * m / (m - 2.0)) ** p, p


def pst_orbital_dos(mu_amu, C_au, dE, N, m=6.0):
    """Phase space theory orbital states per bin."""
    from .constants import C_CM, H_SI
    c, p = pst_orbital_coefficient(mu_amu, C_au, m)
    cm_to_J = H_SI * C_CM
    edges = np.maximum((np.arange(N + 1) - 0.5) * dE, 0.0) * cm_to_J
    return np.diff(c * edges ** p)


def translational_dos(mu_amu, dE, N):
    """Relative translational states per bin per cm^3; its Boltzmann sum is 1 / Lambda^3."""
    from .constants import AMU, H_SI, C_CM
    cm1_to_J = H_SI * C_CM
    mu = mu_amu * AMU
    pref = 2.0 * np.pi * (2.0 * mu) ** 1.5 / H_SI ** 3 * 1e-6
    E = np.arange(N) * dE
    lo = np.maximum(E - 0.5 * dE, 0.0); hi = E + 0.5 * dE
    return pref * (2.0 / 3.0) * ((hi * cm1_to_J) ** 1.5 - (lo * cm1_to_J) ** 1.5)
