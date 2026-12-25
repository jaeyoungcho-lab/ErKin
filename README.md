# ErKin

Energy-resolved chemical kinetics: a constant-volume 0-D reactor in which every species carries a population over
its internal energy. Collisional energy transfer and microcanonical chemistry (RRKM, phase space theory, two
transition states in series) act on these populations together.

## Install and run

```
pip install -r requirements.txt
jupyter notebook example.ipynb
```

The notebook imports `erkin` from this folder; `pip install .` makes it importable from anywhere.

## Files

```
example.ipynb          example: ignition, energy distributions, pathways, k(T, P)
mechanisms/ErKinMech.yaml  H2/O2 mechanism (molecular data only)
erkin/
  reactor.py           grid, densities of states, channels, collisions, solver
  mechanism.py         YAML reader and writer (the key list is in its docstring)
  analysis.py          run_ignition, energy_distribution, pathways, thresholds
  pes.py               master equation of one potential energy surface, k(T, P)
  statmech.py          densities of states, partition functions, hindered rotors, Eckart tunneling
  collisions.py        exponential-down energy transfer, Lennard-Jones collision rates
  geometry.py          masses, rotational constants, formulas
  constants.py         physical constants
```

## Example

```python
import erkin
R = erkin.Reactor.from_yaml("mechanisms/ErKinMech.yaml")
ig = erkin.run_ignition(R, {"H2": 0.0594, "O2": 0.0297, "AR": 0.9109}, T0=1500.0, P_atm=1.0, t_end=1e-4)
print(ig.tau)                      # ignition delay [s]

import matplotlib.pyplot as plt    # results are plain arrays: ig.t, ig.T, ig.X[name]
plt.semilogy(ig.t * 1e6, ig.X["OH"]); plt.xlabel("t [us]"); plt.ylabel("X(OH)"); plt.show()

pes = erkin.PES(R, "HO2", bath={"AR": 1.0})
r = pes.solve(1500.0, 1.0)
print(r.rate("H + O2", "HO2"))     # cm^3 molecule^-1 s^-1
```

Units: cm^-1, cm^-3, s, atm.

## License and citation

MIT License (see `LICENSE`). If you use ErKin, please cite it as given in `CITATION.cff`.
