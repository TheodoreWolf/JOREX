# Matched double-null trajectories

The [regression tests](../tests/test_diverted_validation.py) run Model 600
with [private-flux transport](transport-cutoffs.md) and [integral target
conditions](sheath.md) together. A baseline and ten controls each advance
four Gears steps of length 0.0002 from the same plasma at rest. Both codes
compute their own magnetic geometry, loads, matrices and increments after
startup. The largest relative error in the cumulative change of any field
over all 44 solves was below **3.53 × 10⁻⁸**.

## What the comparison exercises

The [input](../tests/data/diverted/input) uses one toroidal plane, one
temperature and seven fields. The cubic [analytic grid](diverted.md) has
24 core cells, 16 scrape-off layer (SOL) cells and four cells in each
private region. There are two edges on each of four horizontal targets.
Of the 768 volume quadrature points, 152 start below the particle
diffusion threshold and 180 below the perpendicular heat threshold.
The prescribed profiles intentionally drive this coarse grid away from
force balance. JOREX warns about this and initializes current from the
supplied flux.

The reference uses JOREK `638fdb26833e6369143ccdd49384cefa8d14027b`.
A temporary hook in `jorek2_main.f90` enters a [Fortran driver](../tools/diverted_driver.f90)
after the normal namelist and basis setup. JOREX exports the grid, shared
degree indices, boundary tags and initial coefficients once per case.
There are 74 local vertices and 275 independent cubic coefficients per
field. Each subsequent step runs entirely in Fortran.

1. JOREK's `find_axis` and `find_xpoint` locate both nulls and the magnetic
   axis. The driver uses the lesser saddle flux as the boundary flux,
   an axis search radius of 0.5 and vertical search limits of −0.4 and 0.4.
2. JOREK's `element_matrix` evaluates the full Model 600 volume terms,
   including the profile mappings, source terms, maintained current and
   transport cutoffs. The driver calls `boundary_matrix_open` once per
   enabled plate edge in positive orientation. These upstream routines
   are unmodified.
3. The driver scatters the element systems and applies the same boundary
   selection as JOREX. The wall fixes a shared corner value while the
   target tangent is free for density, temperature and parallel flow.
   Fixed rows skip the natural load and receive a diagonal of 10¹².
   Each row is divided by its largest absolute entry before LAPACK
   `DGESV` solves the 1925-variable system. The new increment updates
   every copy of each shared degree and supplies the next Gear history.
4. JOREX independently calls `advance` with host assembly and a batch of
   eight elements. No later Fortran state or geometry enters this solve.

This tests the upstream physics on a common grid. The driver supplies
mesh import, global assembly, boundary selection, solve and step control.
It bypasses JOREK's grid generation, restart reader, global boundary
discovery, parallel solver and production time loop. The four steps
exercise startup and history, with zero initial increments. They do not
establish convergence with resolution, long-time stability or agreement
for other models, temperature layouts, nodal enforcement or recycling.

## Signed responses

All numbers are in JOREK units. Plate order is lower inner, lower outer,
upper inner, upper outer. At step four the reference plate-center
parallel coefficients are −0.0027012, +0.0049592, +0.0027012 and
−0.0049592. Integrating $\rho v_\parallel\,d\psi$ in positive boundary
traversal gives outward particle fluxes of 4.741, 8.782, 4.741 and
8.783 × 10⁻⁵ per radian, respectively. The corresponding integrals
weighted by temperature range from 5.176 to 9.579 × 10⁻⁸. These are
convective diagnostics. Reflection, the minimum angle and sheath heat
transmission enter the implicit solve separately.

The table gives the **enabled minus control** response at step four.
The enabled case is `full` except where indicated. Tests compare the
signed responses at every step to a relative tolerance of 10⁻⁵. The
largest measured relative difference among these responses was
4.12 × 10⁻⁷.

| Control | Change from baseline input | Reference response |
| --- | --- | --- |
| `fixed` | Fix target traces and omit the open-boundary integral | All four particle and temperature-weighted fluxes are positive with the integral. Fixed flux magnitudes stay below 10⁻²⁵. |
| `no_heat` | Set the internal sheath heat coefficient to 1 | Plate temperature drops by 1.29–1.33 × 10⁻⁷. |
| `no_reflection` | Set reflection to zero | Plate density rises by 4.66–8.38 × 10⁻⁷. |
| `zero_angle` | Remove the one-degree minimum angle | Plate density drops by 3.17–3.20 × 10⁻⁵. |
| `no_smoothing` | Disable positive-width Mach smoothing | Smoothing reduces the absolute parallel coefficient by 0.02476 on inner plates and 0.02749 on outer plates. |
| `no_cold` | Set both cold thresholds to zero | Inner plate density rises by 1.93 × 10⁻⁵, outer density drops by 3.25 × 10⁻⁶ and all plate temperatures drop. |
| `flat` | Replace the shaped perpendicular diffusion and conductivity by their base values | Lower and upper private mean density fall by 8.28 and 8.16 × 10⁻⁷. Both private mean temperatures fall. |
| `no_sources` | Disable the volume particle and heat sources | Private mean density rises by 4.48 × 10⁻⁶ below and 1.49 × 10⁻⁵ above. Source coordinates reflect only below the lower null. |
| `vertical_only` | Move the flux cutoff to 3, where its mask is unity across this mesh | SOL mean flux rises by 4.83 × 10⁻⁸. |
| `open_current` | Disable both extra current masks | **Vertical only minus open current** lowers both private mean fluxes by 1.18 × 10⁻⁷. |

### Errors and fixes

Relative field error is the Euclidean norm of the difference divided by
the norm of the reference change, separately at each step and for each
field. The norm counts each shared degree once, including derivatives.
For the baseline the worst errors were 2.06 × 10⁻⁸ for a single increment
and 6.57 × 10⁻⁹ cumulatively. Across all controls the worst single
increment error was 1.17 × 10⁻⁷. Before the fourth solve the two nulls
had moved about 4.48 × 10⁻⁶ toward the midplane. The largest absolute
differences over the baseline were 3.4 × 10⁻¹³ in saddle height and
3.2 × 10⁻¹⁵ in saddle flux. The coarse polar sectors admit several
near-axis roots. JOREX chooses the minimum flux while JOREK accepts a
converged root. The resulting axis flux difference reached 3.80 × 10⁻⁸.

Comparisons of individual loads at identical states exposed three
differences in the reduced equations.

- The maintained current uses vertical tapers on density and FF′ (width
  0.1) and temperature (0.05), including their fixed-height flux
  derivatives. Each edge offset is added back after tapering. These
  factors precede Model 600's optional confinement mask. Correcting this
  reduced the first induction load error from 2.11 × 10⁻² to 7.8 × 10⁻¹⁶.
- The poloidal Gear load uses raw density. Model 600 keeps the continued
  density in the matrix and the parallel and pressure history terms.
- Stationary volume particles deposit kinetic energy in the pressure
  equation. The pressure load now includes the poloidal and parallel
  contributions and their implicit variations.

The last two changes reduced the second-step poloidal and pressure load
errors from 2.93 × 10⁻⁵ and 1.99 × 10⁻⁶ to below 5 × 10⁻¹⁵ on a shared
state. These diagnostic load dumps are separate from the independent
trajectory comparison and are omitted from the repository.

## Reproduction

The checked-in [fixture](../tests/data/diverted/reference.npz) needs
only the normal JOREX test dependencies. Run
`pytest -q tests/test_diverted_validation.py` from the repository root.
It stores the baseline increments and entering geometry, plus four
histories for each case. The [capture tool](../tools/capture_diverted.py)
computes all histories from the Fortran increments using the same
diagnostic operators used in the tests.

- `norms` holds cumulative coefficient norms in field order
  $\psi,u,j,\omega,\rho,T,v_\parallel$.
- `means` holds signed cumulative changes averaged with $R\,dR\,dZ$
  over the core, SOL and lower and upper private regions.
- `targets` holds signed cumulative changes of density, temperature and
  parallel coefficient at the interior vertex of each plate.
- `fluxes` holds both signed convective integrals at each plate. Six-point
  Gauss integration is exact for these degree-eleven or lower traces.
  The upstream boundary equations use their usual four-point rule.

For a fresh capture, use a **disposable** copy of the pinned JOREK tree
with a working local `Makefile.inc` for Model 600. The hook checks the
unmodified main file's SHA-256 before editing it. The capture used
gfortran 13 with `-O1 -ffp-contract=off -fdefault-real-8 -fdefault-double-8`,
MPI, FFTW, HDF5 and OpenBLAS/LAPACK. Use the standard cubic one-temperature
build with density and parallel flow enabled, no neutrals or impurities,
32-bit integers, 64-bit reals and a single MPI process.

```sh
export PYTHONPATH=src:. JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export OMP_STACKSIZE=128M
ulimit -s unlimited
# JOREK points to the disposable source tree with Makefile.inc installed.
python tools/capture_diverted.py instrument "$JOREK"
(cd "$JOREK" && ./util/config.sh n_tor=1 n_plane=1 && make -j2 jorek_model600)
python tools/capture_diverted.py capture "$JOREK/jorek_model600" recaptured.npz
```

The capture checks single-step and cumulative errors in every field against 2 × 10⁻⁶
before writing a new file. Each case has a temporary directory with
identical namelist settings for the two codes. Only the baseline keeps
all increment coefficients in the compact fixture.
