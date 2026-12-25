<!-- Adapted from https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b/docs/assets/jorek_logo -->
<img src="assets/jorex.png" width="288" alt="JOREX">

# JOREX

JOREX runs tokamak simulations in double precision on CPUs and GPUs. It ports the finite elements and MHD equations of [JOREK](https://github.com/iterorganization/JOREK) to JAX. The reference tests compare evolving fields, mode energies, growth rates and solver residuals.

## Quick start

Run these commands from the repository root with Python 3.12 or newer. The first JAX compilation can take several minutes. The examples use the included inputs and write new files.

```bash
python -m pip install -e ".[test]"       # use ".[cuda13,test]" for CUDA 13
D=tests/data/trajectories
python -m jorex --namelist "$D/wave_303/startup.input" --model 303 \
  --n-tor 5 --n-plane 8 --equilibrium-backend jax \
  --seed vpar=2e-5,0,0,1e-5 --seed rho=0,.005,-.01,0 \
  --seed psi=3e-7,0,0,1e-7 --steps 2 --batch-size 8 --output wave.h5
```

This builds the mesh, solves Grad–Shafranov, seeds two toroidal modes and evolves a parallel pressure wave. The seed entries are the cosine and sine coefficients of each successive mode. Five stored coefficients include the mean. With `--n-period 2` they represent physical modes 0, 2 and 4.

To keep selected harmonics, replace `--n-tor 5 --n-plane 8` above with `--modes 0 2 6 --n-period 2`. This selection stores five coefficients and uses twelve planes by default. The equivalent namelist entries are `modes=0,2,6` and `n_period=2` in `&in1`. See the [startup guide](docs/startup.md) for sampling, seed order and tabulated boundaries.

To continue an existing tearing-mode restart with a nonlinear implicit solve, run

```bash
python -m jorex "$D/tearing_199/initial.h5" --namelist "$D/newton_199/input" \
  --newton nonlinear --check-linear-residual --steps 2 --batch-size 8 --output tear.h5
```

The Newton convergence test is `newton_relative_residual`. The separately reported linear residual measures the original predictor equation. Use `--newton jorek` to reproduce the reference iteration, or `--newton off` for a single linearized step. Add `--adaptive --t-end TIME` for recovery and a clipped last step. Use `--output-format jorek` for a restart readable by Fortran. Compact checkpoints store just the state and mesh. Keep the matching physics input with both formats.

## Supported simulations

- Models 199, 303 and 401 cover reduced MHD, parallel flow and separate ion and electron temperatures. [Model 600](tests/data/trajectories/README.md#modular-reduced-mhd) adds conservative momentum, pinch and viscous heating. Models 710 and [750](tests/data/trajectories/README.md#modular-full-mhd) evolve compressible full MHD.
- Models [600](docs/impurity600.md) and [750](docs/impurity750.md) support shared or separate temperatures, diffusive neutrals (`--neutrals`) and an evolving impurity with ADAS radiation (`--impurities`). Supply the atomic tables separately. Model 600 also supports [fixed impurity radiation](docs/impurities.md), [kinetic neutral charge exchange](docs/kinetic_neutrals.md) and [full-orbit runaway tracking](docs/kinetic_runaways.md).
- Start from a JOREK restart, an analytic equilibrium, a tabulated boundary or the closed core of an EQDSK equilibrium. A varying wall flux prescribes an [external poloidal field](docs/startup.md#external-poloidal-fields) on a fixed limiter. Standard timesteppers use axisymmetric cubic Bézier quadrilaterals. Host steps and compact checkpoints support [local refinement and hanging nodes](docs/refinement.md). A separate [quintic stepper](docs/quintic-mhd.md) evolves Model 199 on fixed boundaries.
- Generate [single- or double-null grids](docs/diverted.md) with open and private flux, divertor targets and optional wall layers. These grids use an analytic Solov'ev family. Models 303, 401 and 600 can enable [Mach-one outflow and sheath heat flux](docs/sheath.md) at the targets. [Nodal outflow and Model 600 recycling](docs/target-recycling.md) have separate controls. Field-line tracing reports which physical boundary was hit. Use compact checkpoints for these grids and for sparse mode lists.
- Supply `Fprofile_file` in all six models and `Phi_file` in reduced MHD. Positive `nu_phi_source` relaxes the flow toward the potential target. The [profile guide](tests/data/trajectories/PROFILES.md) covers the reduced-model extensions, species heating and the `with_TiTe` layout flag. See [cold-edge transport](docs/transport-cutoffs.md) and [viscosity and hyperdiffusion](docs/viscosity.md) for the model-specific options.
- Models 303, 401, 600, 710 and single-temperature Model 750 support the Sauter bootstrap current on closed flux surfaces (split-temperature Model 750 remains unsupported). Use `--bootstrap sauter` with a namelist for resolved pitch integrals. See [bootstrap conventions](tests/data/trajectories/README.md#bootstrap-current-and-controls) for replay and the effective radius.
- Apply a fixed-wall resonant perturbation with `RMP` or `RMP_on` and the two JOREK profile files. The [drive guide](tests/data/trajectories/README.md#driven-boundary-tests) covers harmonic order, timing and ramp choices.
- Couple Model 199 to [STARWALL v6](docs/vacuum.md) or [CARIDDI](docs/cariddi.md) on the host. STARWALL supports [free-boundary equilibrium initialization](docs/free-equilibrium.md) on smooth limiters and [diverted evolution](docs/diverted-wall.md) on prepared meshes. The [device comparisons](docs/device-vacuum.md) cover static fields.
- Select `--krylov gmres` (default), `fgmres` or `bicgstab`. For a wide graph, try `--dissection-leaf-size 40`. To bound local factor sizes, try [restricted additive Schwarz](docs/subdomains.md) with `--subdomain-size 16 --subdomain-overlap 48 --check-linear-residual`. Larger timesteps may require larger patches. See the [solver comparisons](tests/data/trajectories/README.md#krylov-solvers) for accuracy, memory and compilation costs.
- `prepare_stepper` provides differentiable steps, adaptive retries and rollouts. `prepare_equilibrium` provides a differentiable equilibrium solve. Mesh construction and file I/O run on the host.
- `modal_energies`, `volume_integrals`, `flux_surfaces` and `compare_trajectory` expose physical diagnostics.

Check the reported unused namelist keys before interpreting a new input. Diverted EQDSK reconstruction, native JOREK refinement trees and distributed multi-GPU runs remain outside the supported scope. See [feature coverage and roadmap](MISSING_FEATURES.md) and [upstream JOREK findings](UPSTREAM_JOREK_ISSUES.md).

## Batch independent trajectories on one GPU

Use `jax.jit(jax.vmap(rollout))` over the leading axis of the initial fields and increments. Trajectories share the prepared mesh, physics and time schedule. Each advances its own state and checks convergence independently. The timesteps within a trajectory remain sequential.

Group trajectories with similar convergence histories. The batch skips factorization and GMRES residual recomputation when no member needs them. If just one member needs the work, the GPU computes it for the batch and keeps only the requested results.

The [rollout benchmark](tools/benchmark_rollout.py) compares separate and batched runs after warm-up. It synchronizes device outputs, reports compilation separately and checks the difference across all saved states.

```bash
python tools/benchmark_rollout.py tests/data/trajectories/exchange_750 \
  --batch-size 8 --scales 1.0 1.1 --repeats 3
```

`--scales` sets the initial non-axisymmetric perturbation for each trajectory. `--batch-size` sets the number of elements assembled together within one simulation. Start with two trajectories and check available memory before increasing the ensemble size. Each member needs its own matrix and preconditioner.

On GPUs the Krylov preconditioner for natural radial rings caches the inverse of each equilibrated diagonal block. Every solve is then checked in the original equations. If it misses the tolerance, up to two further passes correct it with the same factors, and the step fails if that is not enough. `correction_iterations` in the solve result and rollout statistics counts this extra work. If it is often nonzero, pass `mode_families=ModeFamilies.default(state.n_tor, cache_inverse=False)` to `prepare_stepper` to use the more accurate pivoted LU. Coupled direct solves always use LU.

## Trace magnetic lines and export to ParaView

Add `--vtk final.vtk` to an evolution command for a poloidal section. Set `--vtk-phi` in radians, `--vtk-subdivisions` for the number of linear intervals per element edge and `--vtk-planes 64` for a closed torus. Both VTK and HDF5 output may be requested together. Files must be new.

```python
from pathlib import Path
from jorex import load_namelist, load_restart, trace_field_lines, write_field_lines, write_vtk

case = Path("tests/data/trajectories/wave_303")
state = load_restart(case / "initial.h5")
f0 = load_namelist(case / "input", state).physics.f0
lines = trace_field_lines(
    state, [(10.3, 0.05), (10.6, -0.1)], f0=f0, periods=12, samples_per_period=128
)
print(lines.poincare, lines.length, lines.hit_wall)
write_field_lines("lines.vtk", lines)
write_vtk("torus.vtk", state, f0=f0, planes=64)
```

Use `sample_fields` at (R, Z, φ) coordinates in metres and radians. Omit `f0` for Models 710 and 750, which use the stored equilibrium field. Positive tracing direction means increasing φ. Each Poincaré sample is one field period apart. Increase `samples_per_period` for a smooth 3D curve. A wall hit records the intersection in `end` and leaves subsequent samples as NaN. A vanishing toroidal field or passage through singular polar coordinates can prevent tracing. At a collapsed polar edge the sampler retains nodal fields and drops terms requiring an inverse Jacobian.

Vectors use (R, Z, φ) components in a section. The torus and line files use the default JOREK 3D frame (R cos φ, Z, R sin φ). Exported field values are in simulation units. See the [postprocessor checks](tests/data/trajectories/README.md#magnetic-field-lines-and-vtk-samples).

## Validation

```bash
python -m pytest tests/test_reference_runs.py -k 'tear_long or wave_303'
python -m pytest tests
```

The [validation guide](tests/data/trajectories/README.md) covers full Fortran replays, restarts across codes, equilibrium inputs and physics tolerances. The included regression data can be used without a Fortran build. Optional live tests accept `--jorek-src` and `--restart`. Use `--require-gpu` to fail if JAX selects CPU.

For the optional atomic comparisons, set `JOREX_ADAS_DIR` to a directory containing the [carbon](docs/impurities.md) and [neon](docs/impurity600.md) ADF11 files. Set `JOREX_CCD_DIR` to the directory containing `ccd96_h.dat` for the [live hydrogen rate comparison](docs/charge_exchange.md#checks). The tests read local files and never download tables.

## Citations

If you use JOREX in published work, please cite the JOREK overview paper (and see [JOREK's `CITATION.cff`](https://github.com/iterorganization/JOREK/blob/main/CITATION.cff) for additional references):

- M. Hoelzl et al., *"The JOREK non-linear extended MHD code and applications to large-scale instabilities and their control in magnetically confined fusion plasmas,"* Nuclear Fusion **61**(6), 065001 (2021). DOI: [10.1088/1741-4326/abf99f](https://doi.org/10.1088/1741-4326/abf99f)

For the differentiable loop utilities adapted in [`src/jorex/stepping/loops.py`](src/jorex/stepping/loops.py), please also cite TORAX:

- J. Citrin et al., *"TORAX: A Fast and Differentiable Tokamak Transport Simulator in JAX,"* arXiv:[2406.06718](https://arxiv.org/abs/2406.06718) (2024).

## License

Copyright © 2026 Theo Wolf

JOREX is free software: you can redistribute it and/or modify it under the terms of the GNU Lesser General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. JOREX is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [COPYING.LESSER](COPYING.LESSER) for the GNU Lesser General Public License and [COPYING](COPYING) for the GNU General Public License it builds on.

JOREX is a modified version of [JOREK](https://github.com/iterorganization/JOREK), copyright © the JOREK authors and licensed under the GNU LGPL v3.0 or later. In 2026, Theo Wolf ported JOREK revision [`638fdb2`](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b) from Fortran to Python and JAX. The JOREX logo is adapted from the [JOREK logo](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b/docs/assets/jorek_logo).

[`src/jorex/stepping/loops.py`](src/jorex/stepping/loops.py) is adapted from [TORAX](https://github.com/google-deepmind/torax), copyright © 2024 and 2026 DeepMind Technologies Limited, and is licensed under the [Apache License 2.0](LICENSES/Apache-2.0.txt).
