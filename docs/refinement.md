# Local refinement and constrained Galerkin solves

Use `bezier_space` on a conforming `CubicMesh` or cubic `Restart`. Select
zero-based leaf numbers for each round. Each selected cell becomes four
children. The algorithm also splits coarser neighbors when needed to keep
at most one hanging midpoint per edge. It preserves the original curved
boundary, cell and edge labels, and periodic connectivity.

```python
from jorex import polar_mesh
from jorex.core.refinement import bezier_space
from jorex.solvers.galerkin import solve_scalar

mesh = polar_mesh(5, 12, 3.0, 0.0, 1.0, ellip=1.2, tria_u=0.15)
base = bezier_space(mesh, polar_axis=True)
fine = base.refine([0, 11, 12])
u = solve_scalar(fine, source=1.0)
finer = fine.refine([1])
transferred = finer.prolong(u)
updated = solve_scalar(finer, source=1.0)
```

The returned space's `mesh` contains the cubic geometry and the
native connectivity. Its `hanging` dictionary maps each pair of coarse
edge endpoints to a midpoint node. Keep the space for scalar fields.
For MHD, `fine.prolong_restart(state)` attaches the constraints to the
transferred state. Call `bezier_space(state)` to recover the current
space from such a state, including after loading a compact checkpoint.

## Exact subdivision and independent coefficients

For leaf `i`, the previous reference coordinates are
`origin[i] + scale[i] * [s, t]` in element `parent[i]`. The scale is 1
for retained leaves and 1/2 for children. Evaluating the parent polynomial
and its nodal derivatives at edge midpoints and the center gives the
child coefficients to floating-point precision. Child sizes supply the
orientation signs and derivative scale factors. Both sides of a shared
edge use the same endpoint to normalize the new derivatives, including
when neighboring cells have different widths.

Two sparse maps serve different purposes.

- `fine.prolong(coefficients)` applies `fine.prolongation` to the previous
  nodal array of shape `(nodes, degrees, ...)`. It preserves the existing
  polynomial, including all trailing components.
- `fine.expand(free)` applies `fine.constraint` and gathers through
  `fine.index`. Its input has one row per independent coefficient.
  The interior of each split cell gains new unknowns. All four cubic or
  nine quintic degrees at a hanging node depend on the coarse edge.
  When the coarse neighbor splits, the same node becomes independent.

For a native matrix and load, `condense(space, matrix, rhs)` returns
`C.T @ matrix @ C` and `C.T @ rhs`. For blocked systems it uses the
Kronecker product of the constraint matrix and the identity within each
block. This transforms both test and trial functions.

With `polar_axis=True`, the cubic space uses one axis value and two shared
physical derivatives, following the non-stellarator `axis_dof=3` case in
JOREK's `grids/mod_axis_treatment.f90`. The last two independent blocks
are the R and Z derivatives. Dotting this gradient with the radial and
mixed geometry offsets gives the corresponding field offsets. The angular
offset is zero. The unused fourth transformed unknown is eliminated.

## Scalar equation and quintic fields

`assemble_scalar` integrates the planar equation
`-div(diffusion * grad(u)) + reaction * u = source` in R,Z with an 8 × 8
Gauss rule. Coefficients and the source can be constants or vectorized
functions of `(r, z)`. Curved geometry uses the cubic Jacobian at the
quadrature points. Quadrature on curved cells generally has integration
error. The rule carries no implicit toroidal weight.

The returned sparse matrix and load use independent degrees before
boundary conditions. `solve_scalar` eliminates the value and tangential
degrees on each marked edge for a zero Dirichlet trace. Set
`dirichlet=False` for natural boundaries with a nonsingular operator.
For example, `diffusion=0, reaction=1` gives a mass projection.

```python
from jorex import rectangular_mesh

grid = rectangular_mesh(4, 4, 1.0, 2.0, 0.0, 1.0)
q5 = bezier_space(grid, order=5).refine([4])
field = solve_scalar(q5, lambda r, z: 2 * ((r - 1) * (2 - r) + z * (1 - z)))
```

The field has shape `(nodes, 9)`. Use `q5.size` for field interpolation
and `q5.mesh.size` for geometry. The order of the nine columns is value,
s, t, st, ss, tt, sst, stt, sstt. The inward first and second differences
are the corresponding reference derivatives divided by 5 and 20 per
coordinate. The field scales for derivative orders `(i,j)` are the
signed cubic s and t sizes raised to powers i and j. This preserves the
tensor-product traces through second order in compatible reference
frames. Physical second derivatives can jump if the geometry is only C¹.

## Cubic evolution and continuation

Start from the repository's axisymmetric Model 199 fixture. This example
changes the step length, keeps Gear history, runs nonlinear corrections
and splits a second time after reloading.

```python
from dataclasses import replace
from pathlib import Path

from jorex import (
    NewtonOptions, advance, load_namelist, load_restart, modal_energies, write_checkpoint,
)
from jorex.core.refinement import bezier_space

case = Path("tests/data/trajectories/axisymmetric_199")
state = load_restart(case / "initial.h5")
physics = replace(load_namelist(case / "input", state).physics, theta=1.0, zeta=0.5)
options = dict(physics=physics, batch_size=8, require_positive=True)
space = bezier_space(state, polar_axis=True).refine([12, 13])
state = space.prolong_restart(state)
state, info = advance(state, tstep=100.0, device_assembly=False, **options)
state, info = advance(state, tstep=150.1, newton=NewtonOptions(), **options)
write_checkpoint("refined.h5", state)  # creates a new file

state = load_restart("refined.h5")
state, info = advance(state, tstep=110.0, **options)
finer = bezier_space(state).refine([13])
state = finer.prolong_restart(state)
state, info = advance(state, tstep=130.0, device_assembly=False, **options)
print(state.index_now, state.t_now, modal_energies(state))
```

`prolong_restart` transfers all harmonics, previous increments and any
equilibrium F profile. It preserves step numbers, times and the initial
flux normalization. In a linear run the mean field and its prior increment
stay frozen. The polar chain rule applies to **increments**. Native
restarts can have nonzero angular offsets on the collapsed edge. Existing
offsets are preserved. If splitting an axis cell would assign different
values to the same axis index, transfer raises an error.

Both `advance` and `advance_adaptive` assemble the native equations,
including boundary penalties, and solve in independent coordinates.
Every Newton tangent, load and residual uses the same reduction. Each
trial expands its increment before evaluating fields or checking
positivity. `Solve.increment` is the usual flat native vector. The optional
`linear_residual` checks the projected predictor equations. Dependent
rows of the native system can carry reactions. For a standalone sparse
LU solve on ordered element batches use
`jorex.solvers.galerkin.solve_increment(space, state, batches)`.

Compact checkpoints store the current leaves and two extra integer
datasets for constrained states. `jorex_polar_axis` selects the axis
transform and `jorex_hanging` has one column of one-based endpoint and
midpoint IDs per split edge. On read, JOREX checks the two half-edges,
their frames, geometry, fields and history and rebuilds the sparse map.
Once all hanging edges on a nonpolar grid disappear, ordinary conforming
connectivity suffices. Parent transfer operators and coarsening history
are not saved.

Use the same physics and timestep schedule after loading. Keep the default
`restart_history=False` for continuous Gear evolution. The separate
`restart_history=True` option emulates a fresh JOREK process. Supply a new
`SolverSession` whenever the mesh changes. Compact files omit solver
factors and diagnostic time series. For bitwise replay, use the same
assembly settings and fresh factors on both paths. Record diagnostics
such as `modal_energies` at each accepted step if needed.

## Limits and verification

- The starting mesh must have marked exterior edges, nonzero tensor-product
  sizes and matching s,t frames. Normal scales must have a constant ratio
  across a shared edge. Rotated patch joins, diverted X-point frames,
  fixed-axis grids with disabled offsets, and quintic polar axes are
  unsupported. Refinement uses midpoint splits in both directions.
- The bases support JAX evaluation. Mesh changes and sparse reduction
  run on the host. With the default `device_assembly=True`, host
  `advance` copies the native blocks to the host for reduction.
  `device_assembly=False` assembles the same blocks on the host. The
  differentiable `DeviceStepper`, free-boundary evolution, native JOREK
  refinement trees and `JorekHistory` output do not support these
  constraints. Use compact checkpoints. For higher order on fixed boundaries, see the [quintic Model 199 stepper](quintic-mhd.md).
- The tests check polynomial restriction, independent fine-grid traces,
  repeated balancing, physical axis gradients, manufactured Poisson
  solutions, convergence, constrained Model 199 Newton trials, exact
  continuation through another split and Model 710 frozen-mean history.
  Pass `--jorek-src` to compile the upstream quintic basis with
  gfortran in a temporary directory and compare all six derivative rows.

```sh
python -m pytest tests/test_quintic.py tests/test_mesh_refinement.py tests/test_refined_advance.py --jorek-src "$JOREK_SRC"
```

## Model 199 refinement study

The [evolution test](../tests/test_refined_advance.py) perturbs the central
flux coefficient of the rectangular fixture by +10⁻⁴ and runs three steps
of length 20 without resetting the fields. The two conforming controls use
unmodified [JOREK 638fdb26](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b)
on 100 and 400 cells. JOREX supplies both starting files by exact restriction
of the same initial polynomial. The locally refined runs use JOREX only.
The Fortran comparison measures convergence toward the uniform solution.
It does not exercise JOREK's own hanging-node implementation.

The table gives relative errors at time 60 against the 400-cell Fortran
run. For each field, subtract its initial values at the original 121 nodes
and compare the signed changes in the Euclidean norm. The last column
compares the integrated kinetic energy. The patch is the central square of
the original 10 × 10 cell array.

| JOREX split | Leaves | Hanging nodes | Δψ | Δu | Δzj | Kinetic energy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 100 | 0 | 67.66% | 51.09% | 41.24% | 43.79% |
| 6 × 6 | 208 | 24 | 32.04% | 19.97% | 6.30% | 11.91% |
| 8 × 8 | 292 | 32 | 13.66% | 5.49% | 2.37% | 0.53% |
| All | 400 | 0 | 3.11e-7% | 1.85e-7% | 3.44e-8% | <1e-6% |

For example, the final central Δψ is −7.85437e-6 in the fine JOREK run
and −7.88677e-6 with the 6 × 6 patch. The larger error across the full
mesh shows why the test also compares the signed changes away from the
center. The test stores three signed probes and kinetic energy at every
time for each Fortran control. It uses the checked uniform JOREX run for
the all-node comparison and exercises factor reuse on each fixed mesh.

To reproduce the controls, use the [trajectory build instructions](../tests/data/trajectories/README.md#build-and-replay-jorek)
for Model 199 with one harmonic, one plane and one period. The capture
used a clean git archive, MUMPS, HDF5, one MPI rank and one OpenMP thread.
The archive build leaves the revision string empty. From the JOREX root,
prepare two fresh directories with the following code.

```python
from dataclasses import replace
from pathlib import Path

from jorex import JorekHistory, load_namelist, load_restart
from jorex.core.refinement import bezier_space

case = Path("tests/data/trajectories/rectangle_199")
old = load_restart(case / "initial.h5")
state = replace(old, n_tor=1, n_plane=1, tstep=20.0,
                values=old.values[:, :1].copy(), deltas=old.deltas[:, :1].copy())
state.values[60, 0, 0, 0] += 1e-4
cfg = load_namelist(case / "input", state)
text = (case / "input").read_text().replace("tstep_n = 250.", "tstep_n = 20.")
text = text.replace("nstep_n = 6", "nstep_n = 3\n axis_srch_radius = 0.5")
fine = bezier_space(state).refine(range(100)).prolong_restart(state)
for name, current in (("coarse", state), ("uniform", fine)):
    folder = Path(name)
    folder.mkdir()
    (folder / "input").write_text(text)
    JorekHistory(current, cfg).write(folder / "jorek_restart.h5")
```

Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpirun -np 1 "$JOREK_199" < input`
in each directory. The search radius excludes stationary wall corners in
Fortran. With a limiter, JOREX keeps the first converged candidate below
the boundary flux. Uniform subdivision can otherwise make a wall corner
rank ahead of the magnetic axis. In the numbered HDF5 outputs, read
`values` via `load_restart` and kinetic energy via `energies[-1, 1, 0]`.
For the local cases, split `np.arange(100).reshape(10, 10)[2:8, 2:8].ravel()`
or use `[1:9, 1:9]` for the larger patch. Use `advance` with the same
physics, `device_assembly=False`, batches of eight and one `SolverSession`
per mesh.
