# Quintic Model 199 evolution

Use `jorex.stepping.quintic` for a fixed-wall Model 199 solve on a
[quintic Bézier space](refinement.md). The state holds six fields, their
previous increments, the geometry and the constraints. This example
seeds a cosine temperature perturbation, takes a step, splits one leaf
and continues with a different timestep.

```python
import numpy as np

from jorex import ReducedMHD, rectangular_mesh
from jorex.core.refinement import bezier_space
from jorex.stepping.quintic import QuinticState, advance, harmonic_energies

mesh = rectangular_mesh(3, 3, 2.0, 5.0, -1.5, 1.5)
space = bezier_space(mesh, order=5)
values = np.zeros((len(mesh.x), 3, 9, 6))
values[:, 0, 0] = [0.3, 0, 0, 0, 1.1, 0.8]
values[4, 1, 0, 5] = 1e-3
state = QuinticState(
    space, values, np.zeros_like(values), tstep=0.01,
    psi_axis=0.0, psi_bnd=1.0, n_plane=4,
)
physics = ReducedMHD(
    f0=2.3, eta=0.007, visco=0.005, d_perp=0.004, zk_perp=0.008,
    theta=0.75, zeta=0.25, keep_current=False,
    eta_t_dependent=False, visco_t_dependent=False,
)
state = advance(state, physics)
state = state.refine([0])
state = advance(state, physics, tstep=0.015)
print(state.t_now, state.index_now, harmonic_energies(state))
```

## Inputs and step semantics

- Use float64 arrays in `(node, harmonic, degree, field)` order. The
  fields are ψ, u, zj, w, ρ and T. The harmonic slots are the mean and
  successive cosine/sine pairs. Supply `n_period` and `modes` for a
  different period or a sparse Fourier spectrum. For the mean alone,
  use one slot and `n_plane=1`.
- The nine nodal entries are value, s, t, st, ss, tt, sst, stt and sstt.
  Use `space.size` for the fields and `space.mesh.size` for the cubic
  coordinate map. For example, on a uniform rectangular grid the
  stored s and ss entries for a smooth function are its R derivatives
  times 3/5 and 9/20, respectively. This accounts for the grid's
  existing cubic scale of one third of the local width. Multiply the
  two one-dimensional factors for mixed derivatives.
- The caller supplies increasing profile flux limits. They remain fixed
  across steps and subdivision. To update them, use `dataclasses.replace`
  before advancing. Profile values, transport and sources are evaluated
  on the current fields by the same reduced-MHD code as the cubic solver.
- Each call solves one linearly implicit system for all fields. The first
  step uses the requested step length for both time intervals. Start with
  zero deltas. For a continuation supply a positive `index_now`, the last
  accepted step length in `tstep` and its increment in `deltas`. For steps
  of lengths h and h_prev, the Gear weight is 2 ζ h / (h + h_prev) and
  the previous increment is scaled by h / h_prev. The current and
  vorticity equations remain elliptic. A linear run preserves both the
  mean fields and their stored increments.
- `state.refine(elements)` transfers values and increments by exact
  polynomial restriction, preserving the time metadata and spectrum.
  Initial data on an already refined space must satisfy its hanging-node
  constraints. Use `space.expand` to build native arrays from independent
  blocks. Both test and trial functions are constrained during the solve.

## Assembly and diagnostics

`element_system` tabulates 36 quintic field functions and 16 cubic
geometry functions on the same 8 × 8 Gauss grid. It shares the Model 199
point equations, automatic linearization, cylindrical Laplacian for
hyperviscosity and Fourier projection with the cubic path. The local
matrix has 216 times the harmonic count in each dimension.

`assemble(state, physics, tstep=...)` returns the sparse tangent and flat
load in independent degree, field, harmonic order. The wall diagonal is
10¹² for the value and first two tangential derivatives. Off-diagonal
entries and loads remain active. Linear runs use the 10¹⁵ mean penalty.
`advance` uses sparse LU with one residual correction and returns a new
state. Use `batch_size` to limit the number of dense element matrices in
a JAX batch. The default is four. Assembly, constraint reduction, LU and
mesh adaptation run on the host.

`harmonic_energies(state)` returns magnetic and kinetic rows in the
reduced-MHD normalization of JOREK's `diagnostics/energy.f90`. Add the
cosine and sine columns for the energy of a nonzero mode.

## Scope

The dedicated stepper handles matching-frame quadrilaterals and balanced
local subdivisions. It requires a regular positive-radius map and a marked
wall. Polar axes, rotated patches, X-point grids, sheath targets, other
models and automatic axis or limiter searches are outside this path.
Standard cubic restart files, checkpoint I/O, device rollouts and Newton
iterations remain separate. A general piecewise bicubic field can have
two different second derivatives at a shared node, so padding it with
five zeros does not provide a degree elevation.

## Reproducing the checks

Run with gfortran and a clean JOREK tree at
`638fdb26833e6369143ccdd49384cefa8d14027b`.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m pytest -s tests/test_quintic.py tests/test_quintic_mhd.py \
  --jorek-src "$JOREK_SRC"
```

The [live test](../tests/test_quintic_mhd.py) builds in a temporary
directory. It sets `n_order=5` in a temporary settings copy and compiles
with `GAUSS_ORDER=8`. The upstream basis, non-FFT Model 199 element,
wall conditions, `update_values` and energy routines run unchanged.
The fixture supplies fixed transport, zero imposed sources and a fixed
wall. A serial test driver accumulates dense global entries and SciPy's
LAPACK solves the system with one correction. This isolates the physics,
boundary and update routines from JOREK's MPI and sparse solver setup.

Four curved cells share nine nodes. The reference uses the same quadratic
map expressed in quintic coordinates. The two runs start with identical
signed perturbations in all nine degrees, a mean and one Fourier pair,
nonzero prior increments and a preceding timestep of 0.04. Each evolves
independently through 0.03, 0.019 and 0.037. The test compares the first
1,458 × 1,458 global matrix and load, all fields and increments at every
step and all six energy entries. It repeats with ζ reduced from 0.25 to
zero and checks the signed change in the final energies.

On CPU in float64 the largest absolute errors across these runs were
5.68 × 10⁻¹³ in the first tangent and 6.66 × 10⁻¹⁶ in the load. The
largest nodal value or increment discrepancy was 3.31 × 10⁻¹³. Including
all derivative degrees, the largest error divided by the peak for the
same field, harmonic and time level was 2.76 × 10⁻⁸. The largest relative
energy discrepancy was 5.32 × 10⁻¹³. Enabling history changed the final
mean magnetic energy by −3.7184 × 10⁻⁶ and the cosine kinetic energy by
+3.4760 × 10⁻⁵.

An independent spatial check uses the density perturbation
`0.5 J0(R) sin(Z)` between the first two positive roots of J0, with Z
between zero and π. It vanishes on the wall and has cylindrical Laplacian
eigenvalue −2. With T, ψ and u initially zero, the pressure and magnetic
forces vanish. The six-field solve then has the exact backward Euler
amplitude factor `1 / (1 + 2 D h)` per step. After two steps with D = 0.2
and h = 0.25 the R-weighted L² errors were 1.224 × 10⁻⁴, 1.910 × 10⁻⁶
and 3.006 × 10⁻⁸ on 2 × 2, 4 × 4 and 8 × 8 cells. Turning diffusion
off left the state unchanged. A separate time refinement uses the
continuous amplitude `0.5 exp(-2 D t)`. On 4 × 4 cells at t = 0.5
the errors for one, two and four steps were 0.00908, 0.00480 and
0.00247. A signed particle and heat source check also verifies the
integrated loads against the analytic volume of the curved test grid.

The hanging-node comparison transfers the first solution and history to
a locally refined space, checks the constrained residual on the next
step and reverses the sign of the history to isolate the four evolution
rows. This check is internal to JOREX. The live Fortran trajectory uses
a conforming grid.
