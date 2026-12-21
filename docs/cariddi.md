# Model 199 with a CARIDDI resistive boundary

`read_cariddi` reads the binary response consumed by [JOREK 638fdb26 in CARIDDI mode](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/vacuum/vacuum_response.f90#L521-L775). Supply a response for the exact plasma boundary and a compatible plasma restart. JOREK opens the file as `starwall-response.dat` even with `CARIDDI_mode = .true.`. Choose the reader by the layout of the contents. The CARIDDI and STARWALL layouts differ.

## Run an example

The [test generator](../tests/data/cariddi_199/generate.py) constructs synthetic operators for an eight-node limiter, seven wall modes and four coils. They exercise the interface and have no device provenance. From the repository root, run the following in Python.

```python
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

import numpy as np

from jorex import load_namelist, load_restart, volume_integrals
from jorex.io.cariddi import read_cariddi, wall_current_density, wall_dofs
from jorex.stepping.vacuum import FreeBoundary

data = Path("tests/data")
scratch = TemporaryDirectory()
subprocess.run([sys.executable, data / "cariddi_199/generate.py", scratch.name], check=True)
folder = Path(scratch.name) / "drive"
plasma = load_restart(folder / "jorek_restart.h5")
config = load_namelist(data / "trajectories/direct_199/input", plasma)
physics = replace(config.physics, theta=1.0, zeta=0.5)
response = read_cariddi(folder / "starwall-response.dat")
print(response.coil_names)  # Dia_001, RMP_001, PF_001, PF_002

times = np.array([0, 5, 25, 30, 50])
pf1 = 93000 + 42000 * np.clip((times - 5) / 20, 0, 1)
pf2 = np.full_like(times, -64000)
rmp = -14000 + 46000 * np.clip(times / 30, 0, 1)
drive = FreeBoundary(
    response, times, np.column_stack((pf1, pf2)),
    central_density=config.central_density, central_mass=config.central_mass,
    rmp_currents=rmp[:, None], wall_resistivity_fact=1.3,
)
state = drive.initialize(plasma)
for dt in (10, 10, 15, 15):
    old = state.plasma
    state = drive.advance(state, physics=physics, tstep=dt)
    totals = volume_integrals(state.plasma, f0=physics.f0, flux_state=old)
    print(state.plasma.t_now, totals["Ip_tot_t"], state.wall_curr)

# Optional diagnostics with the matching CARIDDI structure files
print(wall_dofs(folder, state.wall_curr)[response.coil_slice])
print(wall_current_density(folder, state.wall_curr))
```

For a new mesh, `jorex.io.starwall.write_starwall_boundary` writes JOREK's common `boundary.txt` v2 surface for a smooth cubic limiter. Generate the response externally with that surface. Retain its geometry, orientation, indexing and structure files. Matching counts alone cannot identify a surface or a wall basis.

## Currents and history

* Supply PF and RMP tables in their **own group order** on a strictly increasing grid in normalized JOREK time. `drive.currents_at(t)` interpolates linearly and packs both groups into `I_coils` in file order. Diagnostic coils and omitted RMP sources get zero imposed current. For no PF coils, pass `np.empty((len(times), 0))`. A passive response with zero embedded coils uses no external field. Its JOREK counterpart uses `starwall_equil_coils=.true.` and `vacuum_min=.false.`.
* Enter the numbers used for `pf_coils(i)%current` and `rmp_coils(i)%current` in the [Fortran namelist](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/vacuum/vacuum.f90#L146-L166), in ampere-turns. As in the pinned reader, positive current follows positive JOREK φ for v6. Versions 3–5 trigger a warning about the opposite convention. If the inputs are already in JOREK namelist convention, pass them unchanged. To convert values specified along positive JOREK φ to file convention, multiply by `response.phi_sign` once. The solver applies μ₀ once and no winding multiplier.
* Sample the drive at **step start**. `initialize` uses zero histories and accepts optional normalized `wall_curr`. The first step from index zero keeps the stored amplitudes unchanged but includes implicit forcing. Pass the entire returned `VacuumState` through subsequent steps. It holds modal amplitudes, their last increments and the previous boundary flux increment.
* To start a new process from a coupled **JOREK HDF5** snapshot, use `drive, state = drive.restart(path)`. This reads the three histories and shifts each source table by the saved `I_coils` minus its interpolated value at restart time, following [coil_current_source](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/vacuum/vacuum_response.f90#L2429-L2446). Keep the returned drive. A restart partway through a ramp can therefore change the subsequent trajectory. Continuing an uninterrupted run uses `advance` directly. A plasma-only checkpoint omits the wall histories.

## File and equation conventions

The little-endian stream uses 32-bit integers, 64-bit reals, Fortran array order, the 42 and 42.0 markers, a 512-byte comment and tagged parameter and array records. Versions 5 and 6 add `nv` and `n_points`. The CARIDDI branch skips wall Fourier data, coil triangles and explicit coil names. It constructs `PF_001`, `RMP_001`, `Dia_001` and subsequent names from the group counts and one-based group offsets within `I_coils`.

The one-based `ind_start_coils` instead locates the coil block in the real wall basis. After `eta_thin_w`, `yy`, `ye`, `ey` and `ee` comes the **full square** `s_ww_inv`. The reader maps it and retains only its coil columns. All wall modes evolve, including modes outside those column numbers. The normalized source is

```text
Y0 = s_ww_inv[:, response.coil_slice] @ (μ₀ * I_coils)
```

The importer multiplies only `ee` and `ye` by 2π. The shared [resistive wall equations and boundary integral](vacuum.md#coupling-and-history) then apply. Each node contributes value and tangent in file harmonic order. Slot 1 is the mean when included, followed by physical cosine and sine slots 2n and 2n+1 in the supplied order. The plasma must contain all requested slots. Omitted harmonics retain fixed boundary conditions.

The forward transform is absent from the response. The pinned JOREK live coil diagnostics stay zero in CARIDDI mode. To recover currents use the separate, matching `S_mat.bin` stream. `wall_dofs` computes `S @ wall_curr / μ₀` and `wall_current_density` combines these with `ndofel.dat`, `iglobdof.dat` and `gmat.dat` to obtain signed Cartesian components at element centres. The [conversion script](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/util/convert2CARIDDI.sh) runs [CARIDDI_wall_curr](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/diagnostics/CARIDDI_wall_curr.f90#L184-L219) on selected restarts. Its mesh coordinates and connectivity are needed for visualization only.

## Reference checks and limits

Use the [Model 199 build settings](vacuum.md#reproduce-the-comparison) from commit `638fdb26833e6369143ccdd49384cefa8d14027b` and compile `diagnostics/CARIDDI_wall_curr.f90` with HDF5, eight-node elements and the default binary VTK output. The reference executable reported `638fdb2-dirty` for the changes to `models/mod_settings.f90` setting five harmonics and eight planes. No solver or diagnostic patches were used. Set the two executable paths below and run from the repository root.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
runs=$(mktemp -d)
python tests/data/cariddi_199/capture.py "$runs" "$JOREK_199" "$CARIDDI_WALL_CURR"
python -m pytest -q tests/test_cariddi.py tests/test_vacuum.py
```

The [capture script](../tests/data/cariddi_199/capture.py) writes a fresh `reference.npz` under the run directory. [Regression tests](../tests/test_cariddi.py) use the bundled capture. They compare the signed boundary flux and current, source and wall histories, harmonic energies, six field change norms, signed plasma current, magnetic energy and final Cartesian current densities. The restart test pairs the computed step-two plasma with the captured JOREK vacuum vectors to keep the fixture small.

| Pinned JOREK run | Final plasma current (kA) |
| --- | ---: |
| Driven | −99.7655 |
| Reversed numerical sources | +84.5521 |
| Zero sources | −7.5900 |
| New process from driven step two | −85.1539 |
| RMP only with a fixed mean boundary | −126.6072 |

The initial comparison used all 18 steps in these five runs, including a direct restart from JOREK's step-two HDF5 file. Maximum relative errors were below 1.92 × 10⁻¹³ in total plasma current and 6.44 × 10⁻¹⁴ in magnetic energy. Maximum absolute differences in normalized wall amplitudes and increments were both below 3.9 × 10⁻¹⁴. Using JOREK's saved modes, every Cartesian component matched the diagnostic at its float32 output precision.

Using identical matrices and source numbers in the four supported layouts gave identical captured quantities, including full and partial inverse reads. Removing the coil block from the source mapping reproduced the zero-drive solution. The reversed run issued `export_helena` warnings after the final restart was written. The comparison uses the numbered HDF5 snapshots and Cartesian VTK vectors, with no HELENA data.

These checks validate the coupling to supplied matrices. The operators and structure are synthetic. No production CARIDDI response, volumetric conductor model or device geometry was validated. The implementation uses the standalone host Model 199 solver and requires the coupled factorization to fit in memory. The standard namelist loader, CLI and checkpoint writers remain fixed-boundary paths. Separate `coil_field.dat`, driven diagnostic coils, voltage coils, feedback, current limits, full MHD, VTK export and response generation are outside this path.
