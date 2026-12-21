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

Keep the returned space. Its `mesh` contains the cubic geometry and the
native connectivity. Its `hanging` dictionary maps each pair of coarse
edge endpoints to a midpoint node. A plain mesh or restart cannot encode
these dependencies. Call `fine.refine(...)` for another round.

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

## Cubic restart increments

The following example uses the repository's axisymmetric Model 199 fixture
and its existing element kernel.

```python
from jorex import load_restart
from jorex.models.reference.planes import ordered_batches
from jorex.solvers.galerkin import solve_increment

state = load_restart("tests/data/trajectories/axisymmetric_199/initial.h5")
space = bezier_space(state, polar_axis=True).refine([12, 13])
child = space.prolong_restart(state)
delta = solve_increment(space, child, ordered_batches(child, batch_size=8))
```

`prolong_restart` transfers all harmonics, previous increments and any
equilibrium F profile. It leaves history and time metadata unchanged.
`solve_increment` accepts native ordered element batches, retains the host
assembler's wall and optional linear-run penalties, and returns the
constrained increment in `(node, harmonic, degree, field)` order. The
axis transform applies to the increment. Existing fields are never
projected onto a different axis convention. Some native restarts have
nonzero angular offsets on the collapsed edge. If subdivision would assign
different values to the shared axis index, `prolong_restart` raises.

## Limits and verification

- The starting mesh must have marked exterior edges, nonzero tensor-product
  sizes and matching s,t frames. Normal scales must have a constant ratio
  across a shared edge. Rotated patch joins, diverted X-point frames,
  fixed-axis grids with disabled offsets, and quintic polar axes are
  unsupported. Refinement uses midpoint splits in both directions.
- The bases support JAX evaluation. Mesh changes, sparse reduction and LU
  solves run on the host. Quintic support covers fields on cubic geometry.
  Restart I/O and the MHD kernels remain cubic. The ordinary `advance`,
  device stepper and checkpoint format do not carry these constraints.
  Keep the space alongside any transferred state and use the constrained
  solver for increments.
- The tests check polynomial restriction, independent fine-grid traces,
  repeated balancing, physical axis gradients, manufactured Poisson
  solutions, convergence, history transfer and a projected Model 199
  residual. Pass `--jorek-src` to compile the upstream quintic basis with
  gfortran in a temporary directory and compare all six derivative rows.

```sh
python -m pytest tests/test_quintic.py tests/test_mesh_refinement.py --jorek-src "$JOREK_SRC"
```
