"""Geometry, rotational constants and formulas."""
import re
from collections import Counter

import numpy as np

from .constants import AMU, ATOMIC_MASS, C_CM, H_SI


def principal_moments(geom):
    """Principal moments (amu A^2), ascending. geom: [(mass, x, y, z)] in amu, Angstrom."""
    if len(geom) <= 1:
        return np.zeros(3)
    m = np.array([g[0] for g in geom], dtype=float)
    r = np.array([g[1:4] for g in geom], dtype=float)
    r = r - (m[:, None] * r).sum(0) / m.sum()
    x, y, z = r.T
    inertia = np.array([[(m * (y * y + z * z)).sum(), -(m * x * y).sum(), -(m * x * z).sum()],
                        [-(m * x * y).sum(), (m * (x * x + z * z)).sum(), -(m * y * z).sum()],
                        [-(m * x * z).sum(), -(m * y * z).sum(), (m * (x * x + y * y)).sum()]])
    return np.sort(np.clip(np.linalg.eigvalsh(inertia), 0.0, None))


def rot_const_from_moment(moment):
    """B (cm^-1) from I (amu A^2)."""
    return H_SI / (8.0 * np.pi ** 2 * moment * AMU * 1e-20 * C_CM)


def rot_const_from_geometry(geom, linear_tol=1e-3):
    """(mass, B): B is [] for an atom, [B] if linear, else [B1, B2, B3]."""
    mass = sum(g[0] for g in geom)
    if len(geom) <= 1:
        return mass, []
    i1, i2, i3 = principal_moments(geom)
    if i1 < linear_tol * max(i2, 1e-30):
        return mass, [rot_const_from_moment(0.5 * (i2 + i3))]
    return mass, [rot_const_from_moment(i) for i in (i1, i2, i3)]


def parse_geometry(entries):
    """YAML geometry -> ([(mass, x, y, z)], formula)."""
    geom, formula = [], Counter()
    for atom in entries:
        el = atom.get("element")
        if "mass" in atom:
            mass = float(atom["mass"])
        elif el in ATOMIC_MASS:
            mass = ATOMIC_MASS[el]
        else:
            raise ValueError(f"unknown element {el!r}: add it to ATOMIC_MASS or give 'mass:'")
        if el:
            formula[el] += 1
        geom.append((mass, *map(float, atom["xyz"])))
    return geom, formula


_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_formula(text):
    """'C3H6' or {'C': 3, 'H': 6} -> Counter."""
    if isinstance(text, dict):
        return Counter({k: int(v) for k, v in text.items() if int(v)})
    text = str(text).replace(" ", "")
    if not text or "".join(a + b for a, b in _FORMULA_TOKEN.findall(text)) != text:
        raise ValueError(f"cannot parse formula {text!r}")
    out = Counter()
    for el, n in _FORMULA_TOKEN.findall(text):
        out[el] += int(n) if n else 1
    return out


def formula_string(formula):
    """Hill-ordered formula string."""
    keys = sorted(formula, key=lambda k: (k != "C", k != "H", k)) if "C" in formula else sorted(formula)
    return "".join(f"{k}{formula[k] if formula[k] > 1 else ''}" for k in keys if formula[k])


def reduced_moment(geom, group, axis):
    """Reduced moment (amu A^2) of the top `group` rotating about bond `axis`, I(2,3) definition
    (Kilpatrick and Pitzer): 1 / (G^-1)_tt of the translation-rotation-torsion kinetic matrix."""
    m = np.array([g[0] for g in geom], dtype=float)
    r = np.array([g[1:4] for g in geom], dtype=float)
    com = (m[:, None] * r).sum(0) / m.sum()
    a, b = axis
    e = r[b] - r[a]; e /= np.linalg.norm(e)
    cols = []
    for k in range(3):
        d = np.zeros_like(r); d[:, k] = 1.0; cols.append(d)
    for k in range(3):
        u = np.zeros(3); u[k] = 1.0; cols.append(np.cross(u, r - com))
    d = np.zeros_like(r)
    d[list(group)] = np.cross(e, r[list(group)] - r[a])
    cols.append(d)
    G = np.array([[np.sum(m[:, None] * ci * cj) for cj in cols] for ci in cols])
    return 1.0 / np.linalg.inv(G)[6, 6]
