"""Constants. Units: cm^-1, cm^-3, s."""

KB_CM = 0.69503476              # Boltzmann constant, cm^-1 / K
C_CM = 2.99792458e10            # speed of light, cm / s
H_SI = 6.62607015e-34           # J s
KB_SI = 1.380649e-23            # J / K
AMU = 1.66053907e-27            # kg
HARTREE_J = 4.3597447222071e-18  # J (CODATA 2018)
BOHR_M = 5.29177210903e-11      # m (CODATA 2018)
R_CAL = 1.987204                # cal / (mol K)
N_AVOGADRO = 6.02214076e23
KCAL_TO_CM = 349.755            # kcal/mol -> cm^-1
ATM_TO_PA = 101325.0
CV_TRANS = 1.5 * KB_CM          # cm^-1 / K

K_COLL_DEFAULT = 1.0e-10        # cm^3 s^-1, used without Lennard-Jones data

ATOMIC_MASS = {
    'H': 1.007825, 'D': 2.014102, 'He': 4.002602,
    'C': 12.000000, 'N': 14.003074, 'O': 15.994915,
    'F': 18.998403, 'Ne': 19.992440,
    'Na': 22.989770, 'Mg': 23.985042, 'Al': 26.981538, 'Si': 27.976927,
    'P': 30.973762, 'S': 31.972071, 'Cl': 34.968853, 'Ar': 39.962383,
}


def number_density(P_atm, T):
    """Ideal-gas number density, cm^-3."""
    return P_atm * ATM_TO_PA / (KB_SI * T) * 1e-6
