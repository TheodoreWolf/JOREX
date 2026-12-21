# Model 199 vacuum coupling on a diverted grid

The [STARWALL host solver](vacuum.md) accepts [single- and double-null grids](diverted.md) with a scrape-off layer, private flux, horizontal targets and optional wall layers. The mesh stays fixed. The wall, domes and targets all participate in the magnetic coupling. The other four fields retain their usual boundary penalties.

## Prepare the coupling surface

```python
from jorex import diverted_equilibrium, initial_state
from jorex.io.starwall import write_starwall_boundary

eq = diverted_equilibrium(4, 8, 1, 1, 3, xcase=3, n_wall=1)
plasma = initial_state(eq, tstep=0.005, n_tor=3, n_plane=4, seeds={})
write_starwall_boundary("boundary.txt", plasma)
```

Generate a matching response for this surface before following the [PF source and wall history example](vacuum.md). Supply the tagged plasma to `FreeBoundary.initialize`. Pass the entire resulting `VacuumState` to each `advance` call. The compact plasma checkpoint preserves the region labels but omits wall history. An ordinary JOREK v2 restart lacks the JOREX region labels needed to identify diverted topology.

The example has **36 physical edges and 44 STARWALL nodes**. Each of eight corners belongs to two segments. One entry carries the value and the s derivative along the target. The other carries the same value and the t derivative along the wall or dome. With three harmonic slots the response width is 264. Check both `response.n_bnd` and `response.n_bnd_nodes`. Counts alone cannot verify that the response was computed on the same ordered geometry.

[mod_boundary.f90](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/grids/mod_boundary.f90) numbers the entries on first encounter, before sorting the edges. The traversal follows physical vertex IDs across corners and starts each additional closed contour at its first unused edge. Reversing an edge swaps the endpoints together with their signed inward Bézier offsets. The [v2 export](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/communication/export_boundary.f90) retains these signs. Each entry has its own wall history slot for the flux increment. In the plasma solve the two occurrences of a corner value contribute to the same row and column, including both loads in the current equation.

## Which flux defines the last closed surface?

Call `state.fluxes()` on a `VacuumState` to get the axis and boundary flux used at the start of the next step. The axis search ranks Gauss points by the physical flux gradient within the polar patch. The saddle search uses the sectors incident on each null. For an axis minimum, the lower of the two saddle fluxes sets the separatrix. If a non-private wall minimum lies below that flux, contact sets the normalization instead. The search checks vertices and interior extrema of each cubic edge. Each private-region reflection still refers to its own saddle, rescaled to the active flux span.

This follows the free-boundary selection in [equil_info.f90](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/equil_info.f90). Taking the minimum over the whole contour would select the private domes at −0.00784 in the example, even though the initial separatrix flux is zero. The ordinary fixed-boundary diagnostics use their own critical-point search and do not track limiter takeover. Large displacements outside the original axis and null patches, loss of the last closed surface, additional user-defined limiter points and changes of mesh topology are outside this path.

## Reproduce the coupled comparison

Use one rank of [JOREK 638fdb26](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b), Model 199 with cubic elements, the stock three toroidal slots, four planes, unit periodicity, one coordinate harmonic, FFTW, HDF5 and MUMPS. Set `JOREK_199` to the executable path. Run from the repository root with JOREX installed or `PYTHONPATH=src`.

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
runs=$(mktemp -d)
python tests/data/diverted_wall/capture.py "$JOREK_199" "$runs" "$runs/reference.npz"
python - "$runs/reference.npz" <<'PY'
import sys
import numpy as np

with np.load(sys.argv[1]) as run, np.load("tests/data/diverted_wall/reference.npz") as ref:
    for key in ref:
        np.testing.assert_allclose(run[key], ref[key], rtol=1e-7, atol=2e-12, err_msg=key)
PY
python -m pytest -q tests/test_diverted_wall.py tests/test_vacuum.py
```

The [capture script](../tests/data/diverted_wall/capture.py) writes a step-zero copy for Fortran without the two JOREX region arrays. It preserves the 64 elements, 92 nodes, signed sizes, shared X-point degrees and plasma fields. It supplies `xpoint=.true.`, `xcase=3` and an axis search radius of 0.5 m so the Fortran axis search stays away from the nulls. The synthetic v6 response reuses the [limiter case](../tests/data/vacuum_199) coil and wall records and supplies dense, nonsymmetric plasma operators. A wall resistivity multiplier of 10,000 makes the induction and PF response visible on this short interval. The heat source depends on normalized flux. Both runs use Gear steps of 0.005, 0.005, 0.0075 and 0.0075.

| Final quantity | Ramped PF sources | Steady PF sources |
| --- | ---: | ---: |
| Imposed PF1 / PF2 (A-turns) | 200,000 / −110,000 | 120,000 / −50,000 |
| Total signed plasma current (A) | 53,993.018 | 55,404.941 |
| Normalized PF1 / PF2 currents | 0.197716 / −0.060217 | 0.130635 / −0.034377 |
| Active flux at start of step four | 3.29493e−9 | 3.91764e−9 |

The [tests](../tests/test_diverted_wall.py) compare the exported geometry, signed values and tangents in Fortran order, wall and PF histories, active flux, harmonic energies, total current, magnetic energy and changes of all six mean fields against the [pinned results](../tests/data/diverted_wall/reference.npz). The two initial saddle fluxes coincide. After the first step JOREK reports a fallback for the inactive lower null. The upper null sets the active flux in both runs. The comparison checks its height after the tie breaks.

All 721 numeric entries of the exported surface matched JOREK. On CPU the largest relative L2 error in the signed boundary changes was below 2.85e−13, taking the maximum over steps, drives, fields, slots and value or tangent. The error in the final ramp-minus-steady difference was below 1.11e−12 by the same measure. Absolute differences stayed below 1.29e−9 A for total plasma current and 2.78e−17 for the normalized wall potentials.

These runs test the coupling to supplied matrices. They do not validate a device response or the initial force balance with an external field. A separate JOREX-only lower-null test reverses and disables the PF drive with the polar axis constraints enabled. Single-null traversal, disconnected contours, edge reversal and limiter contact have separate geometry or analytic tests.
