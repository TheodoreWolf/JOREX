# Diverted grids and field lines

`diverted_equilibrium` generates a flux-aligned grid for an analytic Solov'ev equilibrium. The mesh contains a periodic core, open field lines in the scrape-off layer (SOL), a private flux region at each null, and optional layers extending the SOL to a fixed wall. Each divertor has an inner target, an outer target and a private-flux boundary called the dome.

## Trace a line to each target

```python
from jorex import BoundaryRegion, diverted_equilibrium, initial_state, trace_field_lines

eq = diverted_equilibrium(6, 16, 2, 2, 4, xcase=3, n_wall=1)
state = initial_state(eq, model=199, tstep=1e-4, seeds={})
for direction in (1, -1):
    lines = trace_field_lines(
        state, [(10.5, 0.0), (11.0, 0.0)],
        f0=eq.profiles.f0, direction=direction, periods=8,
    )
    for hit, label, length, end in zip(lines.hit_wall, lines.hit_region, lines.length, lines.end):
        print(BoundaryRegion(label).name if hit else "still inside", length, end)
```

The first seed remains on a closed surface. The second, in the wall extension, reaches the lower outer target in increasing toroidal angle and the upper outer target in decreasing angle. Both plates are at `abs(Z) = 1.875` m. Add the two connection lengths for the distance between the plates along this field line. Tracing a private line in both directions instead reaches the two targets of a single divertor.

`state.regions[e]` is a `CellRegion` value for each element. `state.boundary_regions[e, i]` is a `BoundaryRegion` value for the edge from corner `i` to corner `(i + 1) % 4`. The node bit mask `state.boundary` continues to select the value and tangential derivatives held fixed during a step. The two region arrays persist in compact checkpoints. In ParaView, color the exported grid by `cell_region` or the traced lines by `hit_region`. A zero hit label means the trace ended inside the grid.

## Start a calculation

Save this as `diverted.input` and run `python -m jorex --namelist diverted.input --model 199 --batch-size 8 --output diverted.h5` for a small CPU check.

```fortran
&in1
 xpoint=.true., xcase=3, grid_to_wall=.true.
 n_flux=4, n_tht=8, n_open=1, n_private=1, n_leg=3
 n_tor=1, n_plane=1
 tstep=1d-4, nstep=1
/
```

The input above has 64 elements. For a resolution study increase the number of elements both along and across the flux surfaces. Use the same namelist when continuing a compact checkpoint so the analytic source and evolution coefficients match.

| Input | Meaning |
| --- | --- |
| `xcase` | 1 for a lower null, 2 for an upper null, 3 for a balanced double null |
| `n_flux`, `n_tht` | Number of closed radial nodes including axis and separatrix (at least 3), and number of poloidal elements around the core (at least 8) |
| `n_open`, `n_private` | Positive counts of layers in the SOL and in each private cap |
| `n_leg`, `leg_length` | At least two nodes from each null to its plate. The default 0.25 places the plate one quarter of the axis-to-null height beyond the null |
| `dpsi_open`, `dpsi_private` | Widths in the square root of normalized flux, both 0.04 by default |
| `n_wall`, `wall_width` | Extra open layers and their combined width in the same coordinate. The default width is 0.04. With `grid_to_wall=.true.` the default is one extra layer, otherwise zero |
| `R_geo`, `Z_geo`, `amin`, `ellip` | Axis coordinates, radial scale and elongation factor. Defaults are 10 m, 0 m, 1 m and 1.5 |
| `flux_width`, `F0` | Flux span from axis to separatrix and signed toroidal field function at the edge. Defaults are 0.1 and 10 |

## Continue a sparse spectrum

In the input above, replace the line `n_tor=1, n_plane=1` with `modes=0,1,3`. These commands perturb both nonzero [physical modes](startup.md), take a step with the [subdomain solver](subdomains.md) and continue from a compact checkpoint.

```sh
python -m jorex --namelist diverted.input --model 199 --batch-size 8 \
  --seed psi=1e-8,-1e-8,2e-8,2e-8 --subdomain-size 32 --subdomain-overlap 64 \
  --gmres-restart 40 --gmres-rtol 1e-11 --check-linear-residual --output null_1.h5
python -m jorex null_1.h5 --namelist diverted.input --batch-size 8 \
  --subdomain-size 32 --subdomain-overlap 64 --gmres-restart 40 \
  --gmres-rtol 1e-11 --check-linear-residual --output null_2.h5
```

On CPU with JAX 0.12.1 both steps took 17 GMRES iterations. The recomputed relative residuals were 8.48e-13 and 1.59e-15. Grid sizes appear in the unused inputs on the second run because the checkpoint already contains the mesh.

## Equilibrium and normalization

Write $a=\mathrm{amin}$, $b=a\,\mathrm{ellip}$, $q=(R^2-R_0^2)/(2R_0a)$, $y=(Z-Z_0)/b$ and $W=\mathrm{flux\_width}$. The poloidal flux is

$$
\psi = W\left[q^2 + 2q(cy^2+dy) + A y^2 - 1\right], \qquad A=3-c^2+d^2.
$$

The double null uses $(c,d)=(1,0)$. The lower and upper single nulls use $c=0.8$ and $d=-0.45$ and $+0.45$ respectively. The minimum at the magnetic axis is $-W$. At the requested nulls $y=\pm 1$, $q=-cy^2-dy$, the gradient vanishes and the Hessian has opposite-sign eigenvalues. The separatrix has zero flux.

The Grad–Shafranov source takes the form $\Delta^*\psi=C+D R^2$, where

$$
C=2W(A-cR_0/a)/b^2, \qquad D=2W\left[(R_0a)^{-2}+c/(R_0ab^2)\right].
$$

The default scalar profiles have density one, pressure $DW(2-\psi_N)$ and signed magnetic drive $-F\,dF/d\psi=C$. In two-temperature inputs the temperatures share the pressure equally. Prescribed profiles override the defaults. The mesh, flux and toroidal current continue to follow the analytic solution. Startup warns when a supplied pressure or current drive gives a different force balance. Harmonic seeds taper to zero, with zero slope, at the separatrix and stay out of both private and open patches.

Each null has four local cubic frames covering eight sectors. They share one value, two radial derivative degrees and two poloidal derivative degrees. The X-point derivatives remain active when `fix_axis_nodes` locks the polar axis. During a step JOREX searches the incident elements for the magnetic axis and active saddle. For two unequal saddle fluxes, the smaller one defines the last closed surface. When a displaced saddle falls on a sector seam where 2D Newton clips against the edge, JOREX refines the 1D saddle root along the incident edges before falling back to the shared vertex value. Sampling uses $\psi_N=(\psi-\psi_{axis})/(\psi_{sep}-\psi_{axis})$. Private flux also satisfies $\psi_N<1$, so use the cell label to identify it. Whole-domain integrals include private plasma, while core integrals exclude it.

Transport profiles use both X-point locations to distinguish private
flux from the core. See [cold-edge transport](transport-cutoffs.md)
for the separate rules for sources, diffusivities and current drive.

## Scope and numerical checks

- The branch uses fixed, analytic flux boundaries and horizontal plates. It requires positive major radius throughout the divertor and a plate beyond the innermost private surface. Very narrow layers can require more angular and leg panels. Geometry checks cover the Gauss points and a denser set of probes around each null.
- The flux is sampled into cubic elements. `eq.relative_residual` measures the discrete Grad–Shafranov imbalance before stepping. Coarse grids can give substantial current corrections near a null on the first step. Check convergence in resolution and timestep. The [tests](../tests/test_diverted.py) verify shared edges, the analytic drive and core area, convergence under refinement, both tracing directions, a reduced-MHD step and compact continuation data.
- Region labels describe the initial mesh. The critical-point search assumes each extremum stays among its incident sectors. Large axis or X-point displacements, reconnection that changes the topology, measured diverted EQDSK equilibria, arbitrary wall blocks and JOREK v2 export of these tagged grids are outside this implementation.
- Target values remain fixed by default. Models 303, 401 and 600 can enable [Mach-one outflow, parallel velocity smoothing and sheath heat flux](sheath.md). The [matched Model 600 trajectories](diverted-validation.md) cover a double-null grid with four targets.
- The Sauter bootstrap calculation uses the evolving X-point saddles to trace closed core surfaces, applies the same vertical taper as the reduced-MHD equilibrium current drive to its reference profiles in reduced models, and masks out private-flux current (without upstream's 5% geometric X-point distance mask). An RMP drive uses the nodes on all physical edges in the order returned by `boundary_nodes(state)` (or skips target traces when `exclude_targets=True`), and `RMPBasis` combines multiple coil profiles for dynamic control.
