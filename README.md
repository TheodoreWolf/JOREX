<p align="center">
  <img src="assets/jorex.png" alt="JOREX logo" width="420">
</p>

# JOREX: differentiable tokamak simulations in JAX

[![CI](https://github.com/TheodoreWolf/JOREX/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/TheodoreWolf/JOREX/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)

JOREX is a JAX port of [JOREK](https://github.com/iterorganization/JOREK).
It solves the Grad–Shafranov equation and evolves reduced and full
magnetohydrodynamic (MHD) models in double precision on CPUs and GPUs.

You can differentiate through equilibria and implicit timesteps with `jax.grad`
and batch independent simulations on one device with `jax.vmap`.

## Installation

```bash
git clone https://github.com/TheodoreWolf/JOREX
cd JOREX
python -m pip install -e .
```

JOREX requires Python 3.12 or newer. For CUDA 13, use
`python -m pip install -e ".[cuda13]"`.

## Quick start

Track the magnetic energy of the first nonzero toroidal mode in a tearing
mode simulation. Run this from the repository root. The first call to
`advance` compiles the solver, which can take a few minutes.

```python
from pathlib import Path

import jorex

case = Path("tests/data/trajectories/tearing_199")
state = jorex.load_restart(case / "initial.h5")
config = jorex.load_namelist(case / "input", state)
n = state.mode_numbers[1]

for i, dt in enumerate(config.timesteps):
    state, info = jorex.advance(
        state, tstep=dt, restart_history=(i == 0), **config.solver_options
    )
    magnetic, kinetic = jorex.modal_energies(state)
    print(f"t={state.t_now:.0f}  E_mag(n={n})={magnetic[1]:.4e}")
```

The restart contains the mesh and fields. The namelist sets the physics and
timestep schedule. `modal_energies` returns both arrays in `state.mode_numbers`
order, here `(0, 1, 2)`. The magnetic energy of the `n=1` mode falls from
`4.3425e-13` after the first step to `2.1753e-16` after the fourth.

## Differentiating an equilibrium

How does the poloidal flux at the magnetic axis change with pressure?
Reuse the profiles from the tearing case on a circular mesh and differentiate
with respect to the pressure multiplier.

```python
import jax

mesh = jorex.polar_mesh(7, 10, r_geo=10.0, z_geo=0.0, amin=1.0)
solve = jorex.prepare_equilibrium(mesh, config.physics.equilibrium)


def axis_flux(scale):
    return solve(pressure_scale=scale).axis_flux


assert solve().converged
flux, slope = jax.value_and_grad(axis_flux)(1.0)
print(f"{flux:.6f} {slope:.6g}")  # -0.213589 -0.000124353
```

For time-dependent problems, `jorex.prepare_stepper` provides differentiable
`step` and `rollout` methods. The [rollout benchmark](tools/benchmark_rollout.py)
shows how to batch simulations with different initial perturbations.

## Choosing a model

| Model | Physics | Example |
|---|---|---|
| 199 | Reduced MHD | [Tearing mode](tests/data/trajectories/tearing_199/) |
| 303 | Reduced MHD with parallel flow | [Pressure wave](tests/data/trajectories/wave_303/) |
| 401 | Reduced MHD with separate ion and electron temperatures | [Heat exchange](tests/data/trajectories/exchange_401/) |
| 600 | Reduced MHD with conservative momentum | [Plasma transport](tests/data/trajectories/transport_600/) |
| 710 | Compressible full MHD | [Linear kink](tests/data/trajectories/linear_710/) |
| 750 | Full MHD with one or two temperatures | [Neutral transport](tests/data/trajectories/neutral_750/) |

To try another model, change `case` in the quick start to any of the linked
directories. Models 600 and 750 also support diffusive neutrals and impurity
radiation. Check `config.ignored_keys` when using your own JOREK inputs.

See the [simulation guide](docs/simulations.md) for command-line runs,
boundary conditions, GPU batching and ParaView exports. The
[roadmap](MISSING_FEATURES.md) tracks coverage and limitations.

## Additional workflows

* [Stabilization and adaptive integration](docs/stabilization.md) covers
  Model 750 shock capturing and variational multiscale stabilization, local
  error estimates and density and temperature bounds.
* [Distributed timesteps](docs/distributed.md) shows how to advance one
  simulation across multiple devices on a single host.
* [Balances and loads](docs/balances.md) covers volume transfers, strike
  points, target heat flux, scrape-off layer currents and wall forces.
  [Synthetic measurements and IMAS](docs/measurements.md) shows how to
  sample the plasma and exchange profiles and instrument data via netCDF.
* [Actuators](docs/actuators.md) describes pellet, gas and current drive
  sources with feedback. [Guiding centers](docs/guiding_centers.md) covers
  Model 600 particles and coupled checkpoints.
* The [stellarator example](docs/stellarator.md) uses a separate host solver
  for closed surfaces. It starts from a GVEC Fourier export, reconstructs
  the magnetic field with Model 180 and evolves Model 183.

## Validation

The reference tests compare fields, mode energies and growth rates against
Fortran JOREK runs. The repository includes the reference data, so you can
run the 40-step tearing test without building JOREK.

```bash
python -m pip install -e ".[test]"
python -m pytest tests/test_reference_runs.py -k tear_long
```

See the [validation guide](tests/data/trajectories/README.md) for tolerances
and reproduction instructions, and the [upstream notes](UPSTREAM_JOREK_ISSUES.md)
for differences between the two codes.

## License and attribution

Copyright © 2026 Theo Wolf

JOREX is distributed without warranty under the
[GNU LGPL v3.0 or later](COPYING.LESSER), which incorporates the [GNU GPL v3](COPYING).
Theo Wolf ported [JOREK revision `638fdb2`](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b)
from Fortran to Python and JAX in 2026. The JOREK authors hold the copyright
to JOREK and license it under the GNU LGPL v3.0 or later. The JOREX logo is adapted from the
[JOREK logo](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b/docs/assets/jorek_logo).

The loop utilities in [`loops.py`](src/jorex/stepping/loops.py) are adapted
from [TORAX](https://github.com/google-deepmind/torax), © 2024 and 2026
DeepMind Technologies Limited, under the [Apache License 2.0](LICENSES/Apache-2.0.txt).

## Citation

If you use JOREX in published work, please cite
[JOREX](https://github.com/TheodoreWolf/JOREX) by Theo Wolf (2026) and the
[JOREK overview paper](https://doi.org/10.1088/1741-4326/abf99f)
by M. Hoelzl et al. (2021). See also
[JOREK's citation file](https://github.com/iterorganization/JOREK/blob/main/CITATION.cff).
If you use the differentiable loop utilities, please also cite
[TORAX](https://arxiv.org/abs/2406.06718) by J. Citrin et al. (2024).

<details>
<summary>BibTeX</summary>

```bibtex
@misc{wolf2026jorex,
  author = {Theo Wolf},
  title = {JOREX: a differentiable JAX agentic re-implementation of JOREK},
  year = {2026},
  url = {https://github.com/TheodoreWolf/JOREX}
}

@article{hoelzl2021jorek,
  author = {Hoelzl, M. and others},
  title = {The {JOREK} non-linear extended {MHD} code and applications
           to large-scale instabilities and their control in magnetically
           confined fusion plasmas},
  journal = {Nuclear Fusion},
  volume = {61},
  number = {6},
  pages = {065001},
  year = {2021},
  doi = {10.1088/1741-4326/abf99f}
}

@misc{citrin2024torax,
  author = {Citrin, J. and others},
  title = {{TORAX}: A Fast and Differentiable Tokamak Transport Simulator in {JAX}},
  year = {2024},
  eprint = {2406.06718},
  archivePrefix = {arXiv}
}
```

</details>
