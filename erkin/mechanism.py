"""Mechanism data structures and YAML reader/writer.

YAML keys (any other key is an error; `note` and `source` are free text):

reactor:   dE, Emax (cm^-1), alpha (<dE_down>: number or {a, n, T0})
species:   name, E0_kcal | E0_cm, freqs, geometry [{element, xyz}], symmetry_number,
           electronic_levels [[g, E_cm, state]], optical_isomers, lj {sigma, epsilon},
           hindered_rotors [{group, axis, symmetry_number, potential_kcal | potential_cm}],
           alpha, energy_transfer {collider: {a, n, T0}}
reactions: equation (<=> or =>), Ea_kcal | Ea_cm, freqs_ts, geometry_ts | B_ts, symmetry_number_ts,
           optical_isomers_ts, electronic_levels_ts, hindered_rotors_ts, tunneling {imaginary_frequency},
           capture (barrierless, PST), outer / outer_products (two-TS model, PST)

A PST block is `pst` (C6 from Lennard-Jones), {potential_prefactor_au, potential_exponent} (as in MESS)
or {capture_rate: {A, n, units}}, each with optional electronic_levels.
"""
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .collisions import AlphaModel, LennardJones
from .constants import KCAL_TO_CM, N_AVOGADRO
from .geometry import parse_geometry, reduced_moment, rot_const_from_geometry, rot_const_from_moment
from .statmech import hindered_rotor_levels

GROUND_STATE = ((1, 0.0),)


@dataclass
class Species:
    name: str
    E0: float                   # cm^-1
    freqs: list                 # cm^-1
    mass: float                 # amu
    B: list                     # cm^-1
    symmetry_number: int = 1
    alpha: AlphaModel = None
    electronic_levels: tuple = GROUND_STATE
    optical_isomers: int = 1
    lj: LennardJones = None
    hindered_rotors: list = field(default_factory=list)   # [(levels, symmetry_number, B)]
    energy_transfer: dict = field(default_factory=dict)
    formula: Counter = field(default_factory=Counter)


@dataclass(frozen=True)
class PSTSpec:
    """Potential V = -C / r^m of a PST capture: from Lennard-Jones, given, or fitted to a capture rate."""
    C: float = None
    m: float = 6.0
    capture_rate: tuple = None
    electronic_levels: tuple = None

    @property
    def source(self):
        return "capture_rate" if self.capture_rate else ("given" if self.C is not None else "LJ")


@dataclass
class Reaction:
    reactants: list
    products: list
    dE_ts: float = 0.0          # cm^-1
    freqs_ts: list = field(default_factory=list)
    B_ts: list = field(default_factory=list)
    symmetry_number_ts: float = 1  # PST: None = product of the fragments
    optical_isomers_ts: int = 1
    reversible: bool = True
    capture: PSTSpec = None
    outer: PSTSpec = None
    outer_products: PSTSpec = None
    inner: bool = True          # False: outer TSs only
    electronic_levels_ts: tuple = GROUND_STATE
    tunneling: float = None     # |imaginary frequency|, cm^-1
    hindered_rotors_ts: list = field(default_factory=list)

    @property
    def barrierless(self):
        return self.capture is not None

    @property
    def two_ts(self):
        return self.outer is not None or self.outer_products is not None

    @property
    def label(self):
        return f"{' + '.join(self.reactants)} {'<=>' if self.reversible else '=>'} {' + '.join(self.products)}"


@dataclass
class Channel:
    """One direction of one reaction."""
    reaction: int
    reactants: list
    products: list
    active: bool                # False: reverse of an irreversible reaction
    k_unit: np.ndarray          # W#(E) / rho(E)
    shift: int                  # reaction energy in bins
    splits: list                # product energy kernels, None for one product
    k_unit_classical: np.ndarray = None   # without tunneling

    @property
    def label(self):
        return f"{' + '.join(self.reactants)} -> {' + '.join(self.products)}"


FREE_TEXT = {"note", "source"}
SPECIES_KEYS = {"name", "E0_kcal", "E0_cm", "freqs", "geometry", "symmetry_number", "alpha", "electronic_levels",
                "optical_isomers", "lj", "hindered_rotors", "energy_transfer"} | FREE_TEXT
REACTION_KEYS = {"equation", "Ea_kcal", "Ea_cm", "freqs_ts", "geometry_ts", "B_ts", "symmetry_number_ts", "optical_isomers_ts",
                 "capture", "outer", "outer_products", "electronic_levels_ts", "tunneling", "hindered_rotors_ts"} | FREE_TEXT
REACTOR_KEYS = {"dE", "Emax", "alpha"}
TOP_KEYS = {"description", "units", "reactor", "species", "reactions"}
HR_EMAX = 1.0e5   # cm^-1


def _check_keys(d, allowed, owner):
    extra = set(d) - allowed
    if extra:
        raise ValueError(f"{owner}: unknown keys {sorted(extra)}")


def _energy(d, prefix):
    if f"{prefix}_kcal" in d:
        return float(d[f"{prefix}_kcal"]) * KCAL_TO_CM
    return float(d.get(f"{prefix}_cm", 0.0))


PST_KEYS = {"potential_prefactor_au", "potential_exponent", "capture_rate", "electronic_levels"}


def _pst_spec(v, key, eq):
    if isinstance(v, str) and v.lower() == "pst":
        return PSTSpec()
    if not isinstance(v, dict):
        raise ValueError(f"{eq}: {key} must be `pst`, {{potential_prefactor_au, potential_exponent}} or "
                         f"{{capture_rate: {{A, n}}}} (each may add electronic_levels)")
    _check_keys(v, PST_KEYS, f"{eq}: {key}")
    levels = _level_rows(v["electronic_levels"], f"{eq}: {key}: electronic_levels") if "electronic_levels" in v else None
    if "capture_rate" in v:
        if "potential_prefactor_au" in v or "potential_exponent" in v:
            raise ValueError(f"{eq}: {key}: give either capture_rate or potential_prefactor_au/potential_exponent, "
                             f"not both (the capture rate sets them)")
        cr = v["capture_rate"]
        if not isinstance(cr, dict):
            raise ValueError(f"{eq}: {key}: capture_rate must be {{A, n, units}}")
        _check_keys(cr, {"A", "n", "units"}, f"{eq}: {key}: capture_rate")
        units = cr.get("units", "molec")
        if units not in ("mol", "molec"):
            raise ValueError(f"{eq}: {key}: capture_rate units must be 'mol' or 'molec'")
        if "A" not in cr or float(cr["A"]) <= 0:
            raise ValueError(f"{eq}: {key}: capture_rate needs A > 0")
        A = float(cr["A"]) / (N_AVOGADRO if units == "mol" else 1.0)
        return PSTSpec(capture_rate=(A, float(cr.get("n", 0.0))), electronic_levels=levels)
    if "potential_prefactor_au" not in v and "potential_exponent" not in v and levels is not None:
        return PSTSpec(electronic_levels=levels)
    if "potential_prefactor_au" not in v:
        raise ValueError(f"{eq}: {key}: give potential_prefactor_au (with potential_exponent) or capture_rate, or "
                         f"write {key}: pst for C6 from the Lennard-Jones parameters")
    m = float(v.get("potential_exponent", 6))
    C = float(v["potential_prefactor_au"])
    if m <= 2:
        raise ValueError(f"{eq}: {key}: potential_exponent must be > 2")
    if C <= 0:
        raise ValueError(f"{eq}: {key}: potential_prefactor_au must be positive")
    return PSTSpec(C=C, m=m, electronic_levels=levels)


def _level_rows(rows, owner):
    if not isinstance(rows, (list, tuple)) or not rows or any(not isinstance(r, (list, tuple)) or len(r) not in (2, 3)
                                                              for r in rows):
        raise ValueError(f"{owner}: give [[g, E_cm], ...] or [[g, E_cm, state], ...]")
    levels = tuple((float(r[0]), float(r[1])) for r in rows)
    if any(g <= 0 for g, _ in levels):
        raise ValueError(f"{owner}: g must be > 0")
    if min(E for _, E in levels) != 0.0:
        raise ValueError(f"{owner}: the lowest level must be at E = 0")
    return levels


def _electronic_levels(d, key, owner):
    """Levels of one electronic state (ground level and fine structure).

    Several levels must all name the same state; another electronic state is a separate species.
    """
    if key not in d:
        return GROUND_STATE
    rows = d[key]
    levels = _level_rows(rows, f"{owner}: {key}")
    if len(rows) > 1:
        states = [str(r[2]) if len(r) == 3 else None for r in rows]
        if None in states:
            raise ValueError(f"{owner}: {key}: with several levels every level names its electronic state "
                             f"([g, E_cm, state]); only fine-structure levels of one state are allowed")
        if len(set(states)) > 1:
            raise ValueError(f"{owner}: {key}: levels of different electronic states {sorted(set(states))}; a level "
                             f"may only be a fine-structure component of the same state (a different electronic "
                             f"state is a separate species, or for a transition state a separate reaction)")
    return levels


def _lennard_jones(d, owner):
    lj = d.get("lj")
    if lj is None:
        return None
    _check_keys(lj, {"sigma", "epsilon"}, f"{owner}: lj")
    return LennardJones(float(lj["sigma"]), float(lj["epsilon"]))


def _tunneling(d):
    t = d.get("tunneling")
    if t is None:
        return None
    if "capture" in d or "outer" in d or "outer_products" in d:
        raise ValueError(f"{d['equation']}: tunneling needs a tight TS")
    _check_keys(t, {"imaginary_frequency"}, f"{d['equation']}: tunneling")
    return abs(float(t["imaginary_frequency"]))


def _hindered_rotors(d, key, geom, owner):
    """MESS conventions: 1-based atom indices, potential over one period 2 pi / symmetry_number."""
    out = []
    for hr in d.get(key, []) or []:
        _check_keys(hr, {"group", "axis", "symmetry_number", "potential_kcal", "potential_cm"}, f"{owner}: hindered rotor")
        if "potential_kcal" in hr:
            V = np.asarray(hr["potential_kcal"], float) * KCAL_TO_CM
        elif "potential_cm" in hr:
            V = np.asarray(hr["potential_cm"], float)
        else:
            raise ValueError(f"{owner}: hindered rotor needs potential_kcal or potential_cm")
        if geom is None:
            raise ValueError(f"{owner}: a hindered rotor needs a geometry")
        sym = int(hr.get("symmetry_number", 1))
        B = float(rot_const_from_moment(reduced_moment(geom, [i - 1 for i in hr["group"]], [i - 1 for i in hr["axis"]])))
        out.append((hindered_rotor_levels(V, sym, B, HR_EMAX), sym, B))
    return out


def load_mechanism(path):
    """Read a YAML mechanism. Returns (species, reactions, reactor_options)."""
    import yaml
    with open(path) as fh:
        doc = yaml.safe_load(fh)
    _check_keys(doc, TOP_KEYS, "mechanism")
    _check_keys(doc.get("reactor") or {}, REACTOR_KEYS, "reactor")

    species = []
    for sp in doc.get("species", []):
        name = sp.get("name")
        _check_keys(sp, SPECIES_KEYS, f"species {name}")
        if "geometry" not in sp:
            raise ValueError(f"species {name}: geometry is required")
        geom, formula = parse_geometry(sp["geometry"])
        mass, B = rot_const_from_geometry(geom)
        et = {}
        for collider, a in (sp.get("energy_transfer") or {}).items():
            et[str(collider)] = AlphaModel.parse(a)
        species.append(Species(name, _energy(sp, "E0"), list(sp.get("freqs", [])), mass, B,
                               symmetry_number=sp.get("symmetry_number", 1), alpha=AlphaModel.parse(sp.get("alpha")),
                               electronic_levels=_electronic_levels(sp, "electronic_levels", f"species {name}"),
                               optical_isomers=int(sp.get("optical_isomers", 1)),
                               lj=_lennard_jones(sp, name), formula=formula,
                               hindered_rotors=_hindered_rotors(sp, "hindered_rotors", geom, name),
                               energy_transfer=et))

    reactions = []
    for rx in doc.get("reactions", []):
        eq = rx["equation"]
        _check_keys(rx, REACTION_KEYS, eq)
        sep = "<=>" if "<=>" in eq else "=>"
        if sep not in eq:
            raise ValueError(f"{eq}: write the equation with <=> or =>")
        lhs, rhs = eq.split(sep)
        reac = [s.strip() for s in lhs.split("+") if s.strip()]
        prod = [s.strip() for s in rhs.split("+") if s.strip()]
        capture, outer, outer_p = (_pst_spec(rx[k], k, eq) if rx.get(k) is not None else None
                                   for k in ("capture", "outer", "outer_products"))
        if capture is not None and "electronic_levels_ts" in rx:
            raise ValueError(f"{eq}: the electronic levels of a PST step go in its block: capture: {{..., "
                             f"electronic_levels: [[g, E_cm], ...]}}")
        if (outer or outer_p) and capture is not None:
            raise ValueError(f"{eq}: outer/outer_products (two-TS model) and capture exclude each other")
        inner = not (outer or outer_p) or bool(rx.get("freqs_ts")) or "Ea_kcal" in rx or "Ea_cm" in rx
        geom_ts = None
        if "geometry_ts" in rx:
            geom_ts, _ = parse_geometry(rx["geometry_ts"])
            _, B_ts = rot_const_from_geometry(geom_ts)
        else:
            B_ts = list(rx.get("B_ts", []))
        reactions.append(Reaction(reac, prod, dE_ts=_energy(rx, "Ea"), freqs_ts=list(rx.get("freqs_ts", [])),
                                  B_ts=B_ts, symmetry_number_ts=rx.get("symmetry_number_ts", None if capture else 1),
                                  optical_isomers_ts=int(rx.get("optical_isomers_ts", 1)),
                                  reversible=(sep == "<=>"), capture=capture,
                                  outer=outer, outer_products=outer_p, inner=inner,
                                  electronic_levels_ts=_electronic_levels(rx, "electronic_levels_ts", eq),
                                  tunneling=_tunneling(rx),
                                  hindered_rotors_ts=_hindered_rotors(rx, "hindered_rotors_ts", geom_ts, eq)))
    return species, reactions, dict(doc.get("reactor") or {})


def dump_mechanism(doc, path):
    """Write a mechanism dict as compact, hand-readable YAML."""
    import yaml

    class _D(yaml.SafeDumper):
        pass

    scalar = (str, int, float, bool, type(None))
    flat = lambda v: isinstance(v, scalar) or (isinstance(v, list) and all(isinstance(x, scalar) for x in v))

    def rep_list(d, data):
        inline = all(isinstance(x, scalar) for x in data) or all(isinstance(x, list) and flat(x) for x in data)
        return d.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=inline)

    def rep_dict(d, data):
        inline = "name" not in data and "equation" not in data and all(flat(v) for v in data.values()) \
            and len(str(data)) < 110 and not any(isinstance(v, str) and len(v) > 40 for v in data.values())
        return d.represent_mapping("tag:yaml.org,2002:map", data.items(), flow_style=inline)

    _D.add_representer(list, rep_list)
    _D.add_representer(dict, rep_dict)
    text = yaml.dump(doc, Dumper=_D, sort_keys=False, width=150, allow_unicode=True, default_flow_style=False)
    out = []
    for ln in text.splitlines():
        if ln.startswith("- ") and out and not out[-1].endswith(":"):
            out.append("")
        out.append(ln)
    with open(path, "w") as fh:
        fh.write("\n".join(out) + "\n")
