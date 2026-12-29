# Running JOREX simulations

[Install JOREX](../README.md#installation) and run the examples from the
repository root. Each output path must be new. Keep the physics namelist
and its profile files with your checkpoints.

## Start from an equilibrium

This Model 303 example builds the mesh, solves the Grad–Shafranov equation,
seeds two toroidal modes and evolves a parallel pressure wave.

```bash
D=tests/data/trajectories
python -m jorex --namelist "$D/wave_303/startup.input" --model 303 \
  --n-tor 5 --n-plane 8 --equilibrium-backend jax \
  --seed vpar=2e-5,0,0,1e-5 --seed rho=0,.005,-.01,0 \
  --seed psi=3e-7,0,0,1e-7 --steps 2 --batch-size 8 --output wave.h5
```

The five stored coefficients are the mean and two cosine/sine pairs. Each
`--seed` supplies the four coefficients after the mean. With `--n-period 2`,
the same five slots represent physical modes 0, 2 and 4.

For modes 0, 2 and 6, replace `--n-tor 5 --n-plane 8` with
`--modes 0 2 6 --n-period 2`. This still stores five coefficients and uses
twelve planes by default. The equivalent entries in `&in1` are `modes=0,2,6`
and `n_period=2`. See the [startup guide](startup.md) for sampling, tabulated
boundaries and external poloidal fields.

## Continue a restart

Use the tearing mode restart with a nonlinear implicit solve.

```bash
D=tests/data/trajectories
python -m jorex "$D/tearing_199/initial.h5" --namelist "$D/newton_199/input" \
  --newton nonlinear --check-linear-residual --steps 2 --batch-size 8 --output tear.h5
```

Read `newton_relative_residual` to check Newton convergence. The separate
linear residual measures the original predictor equation. Use
`--newton jorek` for the [reference iteration](../tests/data/trajectories/README.md#nonlinear-iterations)
or `--newton off` for a single linearized step.

- Add `--adaptive --t-end TIME` to retry failed steps and clip the final step.
- Use `--checkpoint PATH` to update a rolling checkpoint during a run.
- Use `--output-format jorek` to continue in Fortran. Use compact checkpoints
  for sparse mode lists, diverted meshes and locally refined grids.

## Choose the geometry and physics

JOREX can start from an analytic equilibrium, a tabulated boundary or
[the closed core of a G-EQDSK equilibrium](../tests/data/trajectories/README.md#g-eqdsk-cases).
The standard mesh uses axisymmetric cubic Bézier quadrilaterals. Host steps
support [local refinement and hanging nodes](refinement.md). A separate
[quintic stepper](quintic-mhd.md) evolves Model 199 on fixed boundaries.

- [Diverted grids](diverted.md) use analytic single- or double-null Solov'ev
  equilibria. Models 303, 401 and 600 support
  [Mach-one outflow and sheath heat flux](sheath.md). Set
  [nodal outflow and Model 600 recycling](target-recycling.md) separately.
- Model 199 couples to [STARWALL v6](vacuum.md) or [CARIDDI](cariddi.md)
  on the host. STARWALL supports [free-boundary initialization](free-equilibrium.md)
  on smooth limiters and [diverted evolution](diverted-wall.md) on prepared
  meshes. The [device comparisons](device-vacuum.md) cover static fields.
- All six models accept `Fprofile_file`. Reduced models also accept
  `Phi_file`, with positive `nu_phi_source` relaxing the flow toward the
  potential target. See [profiles and species heating](../tests/data/trajectories/PROFILES.md),
  [cold-edge transport](transport-cutoffs.md) and [viscosity and hyperdiffusion](viscosity.md).
- For the [Sauter bootstrap current](../tests/data/trajectories/README.md#bootstrap-current-and-controls)
  on closed flux surfaces, use `--bootstrap sauter` with a namelist.
  Models 303, 401, 600, 710 and single-temperature Model 750 support it.
- For a [fixed-wall resonant magnetic perturbation](../tests/data/trajectories/README.md#driven-boundary-tests),
  supply `RMP` or `RMP_on` and the two JOREK profile files.
- Models [600](impurity600.md) and [750](impurity750.md) support one or two
  temperatures, diffusive neutrals (`--neutrals`) and an evolving impurity
  with ADAS radiation (`--impurities`). Supply atomic tables separately.
  Model 600 also supports [fixed impurity radiation](impurities.md),
  [kinetic neutral charge exchange](kinetic_neutrals.md) and
  [full-orbit runaway tracking](kinetic_runaways.md).

Check the unused namelist keys before interpreting a new run. Diverted
EQDSK reconstruction and native JOREK refinement trees remain outside the
[supported scope](../MISSING_FEATURES.md).

## Choose a linear solver

`--krylov` accepts `gmres` (default), `fgmres` and `bicgstab`. For a wide
graph, try `--dissection-leaf-size 40`. To bound local factor sizes, try
[restricted additive Schwarz](subdomains.md) with
`--subdomain-size 16 --subdomain-overlap 48 --check-linear-residual`.
Larger timesteps may require larger patches. The [solver comparisons](../tests/data/trajectories/README.md#krylov-solvers)
cover accuracy, memory and compilation costs.

On GPUs the Krylov preconditioner for natural radial rings caches the inverse
of each equilibrated diagonal block. JOREX checks the solution against the
original equations and tries up to two corrections with the same factors
before failing the step. The solve result and rollout statistics report
`correction_iterations`. If this is often nonzero, pass
`mode_families=ModeFamilies.default(state.n_tor, cache_inverse=False)`
to `prepare_stepper` to use pivoted LU. Coupled direct solves always use LU.

To split a single fixed-boundary simulation across local devices, use
[`prepare_distributed_stepper`](distributed.md). Each device assembles its
own rows and solves one or more Fourier families. The guide includes a
two-GPU example and a memory and communication benchmark.

## Batch independent trajectories on one GPU

Use `jax.jit(jax.vmap(rollout))` over the leading axis of the initial fields
and increments. Trajectories share the mesh, physics and time schedule.
Each advances its own state and checks convergence independently. Timesteps
within a trajectory remain sequential.

The [rollout benchmark](../tools/benchmark_rollout.py) compares separate and
batched runs after warm-up. It synchronizes device outputs, reports compilation
separately and checks differences across all saved states.

```bash
python tools/benchmark_rollout.py tests/data/trajectories/exchange_750 \
  --batch-size 8 --scales 1.0 1.1 --repeats 3
```

Here `--scales` creates two trajectories by scaling the initial
non-axisymmetric perturbation. `--batch-size` sets how many elements JOREX
assembles together within one simulation. Each trajectory needs its own
matrix and preconditioner, so check available memory before adding more.

Group trajectories with similar convergence histories. If any member needs
factorization or GMRES residual recomputation, the GPU performs that work
for the batch and keeps only the requested results.

## Trace field lines and export to ParaView

Add `--vtk final.vtk` to an evolution command to export a poloidal section
alongside the HDF5 output. Set `--vtk-phi` in radians and
`--vtk-subdivisions` to the number of linear intervals per element edge.
Use `--vtk-planes 64` for a closed torus.

```python
from pathlib import Path

import jorex

case = Path("tests/data/trajectories/wave_303")
state = jorex.load_restart(case / "initial.h5")
f0 = jorex.load_namelist(case / "input", state).physics.f0
lines = jorex.trace_field_lines(
    state, [(10.3, 0.05), (10.6, -0.1)], f0=f0, periods=12, samples_per_period=128
)
print(lines.poincare, lines.length, lines.hit_wall)
jorex.write_field_lines("lines.vtk", lines)
jorex.write_vtk("torus.vtk", state, f0=f0, planes=64)
```

Use `sample_fields` at (R, Z, φ) coordinates in metres and radians. Omit
`f0` for Models 710 and 750, which use the stored equilibrium field. Positive
tracing direction means increasing φ. Poincaré samples are one field period
apart. Increase `samples_per_period` for a smoother 3D curve.

A wall hit records the intersection in `end` and leaves subsequent samples
as NaN. A vanishing toroidal field or passage through singular polar
coordinates can prevent tracing. At a collapsed polar edge the sampler
retains nodal fields and drops terms requiring an inverse Jacobian.

Section vectors use (R, Z, φ) components. Torus and line files use the
JOREK 3D frame (R cos φ, Z, R sin φ). Exported fields use simulation units.
See the [postprocessor checks](../tests/data/trajectories/README.md#magnetic-field-lines-and-vtk-samples).

## Run additional validation

After installing the [test dependencies](../README.md#validation), run
`python -m pytest tests` for the full suite. Optional live comparisons
accept `--jorek-src` and `--restart`. Use `--require-gpu` to fail if JAX
selects the CPU. Install `.[test,imas]` to include real DD4 netCDF round trips.

On Slurm, `bash scripts/test_gpu.sh --public-steps 1` includes a step on
each public mesh and the [single-rank kink comparison](../tests/data/kink_large/README.md).
Set `JOREX_GPUS=2` to include the distributed cases. To run those cases
separately, use `JOREX_GPUS=2 bash scripts/test_gpu.sh -k test_distributed`.
Set `JOREX_TIME`, `JOREX_MEM` and `JOREX_CPUS_PER_TASK` to match the allocation.

For atomic comparisons, set `JOREX_ADAS_DIR` to the directory containing
the [carbon](impurities.md) and [neon](impurity600.md) ADF11 files.
Set `JOREX_CCD_DIR` to the directory containing `ccd96_h.dat` for the
[live hydrogen rate comparison](charge_exchange.md#checks). Tests read
these files locally and never download tables.
