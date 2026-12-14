<!-- Adapted from https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b/docs/assets/jorek_logo -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/jorex-dark.png">
  <img src="assets/jorex.png" width="288" alt="JOREX">
</picture>

# JOREX

Double-precision JAX port of [JOREK](https://github.com/iterorganization/JOREK) MHD timestepping for CPU and GPU.

JOREX advances circular tokamak equilibria loaded from JOREK HDF5 restart files using pure-JAX element integration, sparse BSR assembly, and a GPU-native block-tridiagonal preconditioned GMRES solver. Because CPU and GPU floating-point reductions differ, JOREX targets numerical agreement within physical simulator tolerances rather than bit-for-bit parity with Fortran.

## Supported capabilities

- **Model 199 (reduced MHD):** 6 fields ($\psi, u, j, \omega, \rho, T$), bi-cubic Bézier elements, 3 toroidal harmonics ($n=0,1$) across 4 planes, temperature-dependent resistivity/viscosity with `corr_neg_temp`, Crank-Nicolson and variable timesteps (`tear_circ_199`).
- **Model 710 (compressible full MHD):** 8 fields ($A_3, A_R, A_Z, u_R, u_Z, u_\phi, \rho, T$), equilibrium $F(\psi)$ profile and current drive, isotropic/anisotropic particle & heat transport, Spitzer/temperature-dependent transport, ion-diamagnetic drift ($\tau_{\mathrm{IC}}$), Ohmic heating, 4th-order hyperdiffusion, Gaussian particle/heat sources, Crank-Nicolson and variable-step Gear/BDF2 integration, linear (`linear_run`) and fixed-axis (`fix_axis_nodes`) modes.
- **JAX linear solver & assembly:** Host and device-side sparse BSR assembly (`jorex.assembly`, `jorex.device_assembly`), radial-ring block-tridiagonal preconditioner (`jorex.radial`), left-preconditioned restarted GMRES with JOREK-style factor reuse (`jorex.solver.SolverSession`), and optional compensated iterative refinement (`jorex.refinement`).
- **Diagnostics & guards:** Modal magnetic/kinetic energy diagnostics (`jorex.diagnostics`), mean/first-harmonic/total magnetic field norms with amplitude/phase/shape comparison (`jorex.magnetic`), and continuous cubic positivity bounds for $\rho$ and $T$ (`jorex.positivity`).

For a detailed breakdown of features still missing relative to upstream JOREK and next development priorities, see [MISSING_FEATURES.md](MISSING_FEATURES.md).

## Installation

```bash
pip install -e ".[test]"
# With CUDA 13 GPU support:
pip install -e ".[cuda13,test]"
```

Requires Python $\ge 3.11$. Importing `jorex` enables JAX 64-bit floating-point precision (`jax_enable_x64 = True`).

## Usage

Advance a circular Model 199 tearing restart on CPU or GPU:

```bash
python -m jorex.timestep tests/data/tear_begin.h5 \
  --case tear_circ_199 --steps 3 --iter-precon 22
```

Advance a circular Model 710 full-MHD tearing equilibrium on GPU:

```bash
JAX_PLATFORMS=cuda python -m jorex.timestep tests/data/public_710_tear.h5 \
  --case tear_circ_710_mpi2 --require-gpu --batch-size 32 \
  --iter-precon 10 --steps 5 --require-positive
```

Advance a Model 710 case with custom physics parameters from TOML (for example `tools/kink710/linear.toml` or `tools/kink710/driven.toml`):

```bash
python -m jorex.timestep tests/data/kink_linear0.h5 \
  --case kink_circ_710_mpi2 --physics tools/kink710/linear.toml \
  --batch-size 8 --steps 2 --save-steps out_kink
```

Slurm GPU convenience wrappers are provided in `scripts/step_gpu.sh` and `scripts/test_gpu.sh`.

## Testing

Run the test suite on CPU:

```bash
JAX_PLATFORMS=cpu pytest tests
```

Run on GPU via Slurm (optionally exercising the larger bundled public equilibria with `--public-steps N`):

```bash
scripts/test_gpu.sh --public-steps 2
```

Live single-element comparison against a local JOREK Fortran source tree is available via:

```bash
pytest tests/test_fortran.py --jorek-src /path/to/JOREK
```

## Layout

- `src/jorex/` — core JAX finite-element, physics, assembly, solver, I/O, and diagnostic modules
- `tests/` — unit, physics, solver, and HDF5 regression tests with compact JOREK fixtures in `tests/data/`
- `tools/` — TOML parameter presets and optional Fortran capture/replay helpers
- `scripts/` — Slurm launchers for GPU stepping and testing
