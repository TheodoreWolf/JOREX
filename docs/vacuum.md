# Model 199 with a resistive STARWALL boundary

`FreeBoundary.advance` couples JOREX's reduced MHD elements to an external vacuum response. The computational mesh stays fixed. The poloidal flux and toroidal current on its outer contour evolve with the plasma, coil sources and induced wall currents. The axis and limiter flux are recomputed from the evolving mean field.

## Run the bundled example

From the repository root, use the same plasma restart as the [direct Model 199 case](../tests/data/trajectories/direct_199). The [test response](../tests/data/vacuum_199) is synthetic. It exercises the binary reader, off-diagonal couplings and current signs. It does not describe a physical device.

```python
from dataclasses import replace
from pathlib import Path

import numpy as np

from jorex import load_namelist, load_restart, volume_integrals
from jorex.io.starwall import read_starwall, write_starwall_boundary
from jorex.stepping.vacuum import FreeBoundary

root = Path("tests/data")
base = root / "trajectories/direct_199"
plasma = load_restart(base / "initial.h5")
config = load_namelist(base / "input", plasma)
physics = replace(config.physics, theta=1.0, zeta=0.5)
response = read_starwall(root / "vacuum_199/starwall-response.dat")
print(response.coil_names)  # PF1, PF2

times = np.array([0, 5, 30, 35, 50])
pf1 = 120000 + 80000 * np.clip(times / 30, 0, 1)
pf2 = -50000 - 60000 * np.clip((times - 5) / 30, 0, 1)
drive = FreeBoundary(
    response, times, np.column_stack((pf1, pf2)),
    central_density=config.central_density, central_mass=config.central_mass,
)
state = drive.initialize(plasma)
for dt in (10, 10, 15, 15):
    old = state.plasma
    state = drive.advance(state, physics=physics, tstep=dt)
    totals = volume_integrals(state.plasma, f0=physics.f0, flux_state=old)
    print(state.plasma.t_now, totals["Ip_tot_t"], state.wall_curr)
```

For a new mesh, call `write_starwall_boundary("boundary.txt", plasma)` before generating a matching response in STARWALL. This writes the version 2 coupling surface with one geometry harmonic. Keep the surface and response together. Equal boundary counts alone cannot establish that the coordinates, orientation and node order agree.

Supply PF source values in the order of `response.coil_names` on a strictly increasing common time grid. The code linearly interpolates at the **start** of each step in normalized JOREK time and rejects samples outside the table. Include a final constant segment if necessary. Use the same numbers as JOREK's `pf_coils(i)%current` for the chosen coil definitions. The Fortran type labels these ampere-turns. The solver multiplies by μ₀ once and applies no additional winding factor. Positive current follows positive JOREK φ for v6. The actual coil currents can lag the source. `response.wall_to_pf @ state.wall_curr` gives the normalized `pf_coil_curr` diagnostic stored in JOREK HDF5.

## Coupling and history

The implementation follows [vacuum_response.f90](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/vacuum/vacuum_response.f90) and [vacuum.f90](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/vacuum/vacuum.f90).

* The reader accepts little-endian STARWALL v6 streams with 32-bit integers and 64-bit reals in Fortran array order. It applies the import factor 2π to `ee` and `ye` only. The two wall transforms are memory mapped and only the PF rows and columns are retained.
* Each boundary node contributes the value and tangent coefficient for each harmonic in file order. Node order follows first encounter in the element list, before edge sorting. Physical slots are 1 for the mean and 2n, 2n+1 for cosine and sine. The plasma spectrum must contain every requested slot. Other slots retain their fixed conditions.
* With central density in 10²⁰ m⁻³ and mass in atomic mass units, the normalized resistivity is `wall_resistivity_fact * eta_thin_w * sqrt(central_density * 1e20 * central_mass * amu / mu0)`. The file supplies thin-wall resistivity in ohms. The scale factor defaults to one. Setting it to zero suppresses resistive relaxation and PF forcing while retaining induction by changing flux.
* Write `K = dt * resistivity * yy` and `S = 1 + zeta + theta * K` elementwise. The wall equation for an increment is

  ```text
  Y0 = pf_to_wall @ (mu0 * I_PF)
  S * ΔY = -(1 + zeta) * (ye @ Δψ) - K * (Y - Y0)
           + zeta * (ΔY_previous + ye @ Δψ_previous)
  ```

  JOREK first updates the stored wall potentials using the last plasma increment and the current source and step length. It skips that update on step one. It then eliminates the next wall increment from the implicit solve. This gives the response tangent `E = ee - ey @ diag((1 + zeta) / S) @ ye`. At a step-length change the wall uses the input ζ and the plasma uses its variable-step Gear coefficient.
* The edge mass matrix M integrates cubic test and trial functions against arc length with four Gauss points and the unnormalized plane sum. The solver adds `-M @ E` to the current rows and flux columns and the corresponding wall and flux load to the current RHS. The dense boundary block can connect distant elements. The host uses a column-scaled sparse LU solve with one residual correction.

`initialize` starts coupling with zero histories and zero wall potentials unless `wall_curr=` supplies normalized mode amplitudes. Pass the returned `VacuumState` through every step. Its `wall_curr`, `dwall_curr` and `old_dpsibnd_vec` follow JOREK's staggered restart convention. Saving only `state.plasma` loses these histories.

## Scope

This Python host path uses unrefined cubic Model 199 meshes. The example uses a smooth limiter, an evolving mean and a STARWALL response with the mean first, at least one PF coil, no other coil types and more wall modes than coils. See [diverted contours](diverted-wall.md) for separate corner tangents and [CARIDDI](cariddi.md) for other coil groups and staggered restart histories. The response and coupled factorization must fit host memory. The free-boundary input below is for the Fortran reference run.

Starting from a fixed equilibrium can produce a transient if the external field is inconsistent with that equilibrium. For a fresh limiter solve, use [free-boundary Grad–Shafranov initialization](free-equilibrium.md) with optional plasma current control. The evolution path excludes automatic coil fitting, feedback, current limits, separate coil-field files and full MHD. The [device checks](device-vacuum.md) cover static vacuum fields. The time-dependent controls use synthetic wall operators.

## Reproduce the comparison

Use [JOREK 638fdb26](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b) Model 199 with cubic elements, `n_tor=5 n_plane=8 n_period=1 n_coord_tor=1 n_coord_period=1 l_pol_domm=0`, FFT, MUMPS and HDF5. Set `JOREK_199` to the absolute executable path. The pinned build reports `638fdb2-dirty` from its generated build settings. The vacuum and Model 199 sources are unchanged.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=tests/data/vacuum_199
runs=$(mktemp -d)
for case in ramp steady; do
    mkdir "$runs/$case"
    cp tests/data/trajectories/direct_199/initial.h5 "$runs/$case/jorek_restart.h5"
    cp "$D/starwall-response.dat" "$D/input" "$runs/$case/"
done
sed -i 's/%pert = .*/%pert = 0./' "$runs/steady/input"
for case in ramp steady; do
    (cd "$runs/$case" && "$JOREK_199" < input > jorek.log)
done
python "$D/capture.py" "$runs/ramp" "$runs/steady" "$runs/reference.npz"
python -m pytest -q tests/test_vacuum.py
```

The two runs share the initial state and first step. Turning off both perturbations changes the final signed plasma current from −118.695 kA to −81.427 kA. The [tests](../tests/test_vacuum.py) compare all four steps of wall and coil histories, signed boundary flux and current including tangent coefficients, harmonic energies, total plasma current and magnetic energy. They check the final change in each of the six plasma fields, the ramp-minus-steady response, the zero-resistance limit and a trial increment against the uneliminated wall equation. These checks test the coupling on supplied matrices. They do not validate the generation of a physical STARWALL response.
