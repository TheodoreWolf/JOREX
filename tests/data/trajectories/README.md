# Reproducing the trajectory tests

The Fortran reference is [JOREK 638fdb26833e6369143ccdd49384cefa8d14027b](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b). These runs use cubic finite elements, one geometry harmonic, FFT assembly, HDF5, Open MPI, MUMPS and one OpenMP thread per rank. The build configurations can give the revision a `-dirty` suffix. References use unmodified sources except for explicitly marked controls. The [upstream report](../../../UPSTREAM_JOREK_ISSUES.md) explains each source change and its effect.

## What the checks measure

Advance freely from a single initial state, with no resets between steps. Energy arrays in the files retain the original JOREK harmonic slots. Combine the cosine and sine **energies** to compare a physical mode. Test the mean and each nonzero mode separately. A match on total energy alone can hide both a phase reversal and a missing weak mode.

The physical comparison includes the relative volume-weighted L² error of each magnetic field, including phase, and thermal and density errors. It fits a straight line to log(√energy) against physical time for each mode with a defined fit. The difference in slopes times the interval length is the disagreement in amplitude e-folds. A transient fit describes only that interval. The reduced kinetic diagnostic excludes parallel flow, so the wave tests also compare signed parallel velocity. Model 401 tests check both species perturbations and their difference.

The following maxima come from full numbered Fortran histories and free-running JOREX on an H200 in FP64. They describe these runs only.

| Case | Steps | Magnetic energy | Kinetic energy | Magnetic field | Growth difference in e-folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| tear_long | 40 | 1.94e-8 | 1.87e-8 | 3.88e-8 | 2.80e-9 |
| kink_long | 30 | 2.31e-7 | 6.19e-7 | 9.32e-7 | 1.92e-8 |
| wave_303 | 36 | 9.95e-7 | 1.31e-6 | 6.70e-7 | 5.56e-7 |
| exchange_401 | 16 | 1.14e-8 | 3.13e-8 | 5.59e-8 | 5.73e-9 |
| rmp_303 | 14 | 1.48e-9 | 2.19e-9 | 2.06e-8 | 9.75e-10 |
| rmp_401 | 14 | 8.43e-9 | 1.72e-8 | 8.20e-8 | 3.64e-9 |
| rmp_710 (namelist edit) | 14 | 1.45e-8 | 2.70e-8 | 1.06e-7 | 6.89e-9 |
| bootstrap_303 | 6 | 8.22e-7 | 2.59e-5 | 2.22e-5 | 5.13e-6 |
| bootstrap_401 | 6 | 3.72e-4 | 3.87e-3 | 1.41e-3 | 1.09e-3 |
| bootstrap_circle_401 (analytic radius) | 6 | 1.32e-8 | 3.82e-8 | 5.93e-8 | 1.13e-8 |
| bootstrap_710 (initialized flux) | 6 | 8.04e-9 | 4.75e-7 | 6.68e-8 | 1.49e-7 |

The compact regression fixtures retain all times and harmonic energies, plus every state or only the final one. Reduced models with flow also retain parallel velocity throughout, and Model 401 retains both temperatures. The standard restart regression allows 1e-3 relative error. Independent equilibrium tests have case-specific mesh and field tolerances. The square–polar startup allows 1% because its mean kinetic energy is very small. Optional postprocessing checks use the saved `surfaces.npz` curves.

## Run the tests

From the repository root, install the test extra as in the [quick start](../../../README.md). Set `D=tests/data/trajectories` in your shell.

```bash
python -m pytest tests/test_reference_runs.py tests/test_trajectory.py -v
python -m pytest tests/test_output.py tests/test_surfaces.py tests/test_newton.py -v
python -m pytest tests/test_rmp.py tests/test_bootstrap.py -v
python -m pytest tests/test_eqdsk.py --jorek-src "$JOREK_SRC" -v
```

Use `--require-gpu` for a GPU-only run, or set `JAX_PLATFORMS=cpu` for the CPU implementation. Use a pinned source checkout for `JOREK_SRC`. Omit that flag to skip comparisons that read upstream data or compile Fortran. The older public tearing regression also accepts `--restart /path/to/begin.h5` with `--jorek-src`.

## Build and replay JOREK

In a separate JOREK checkout with an appropriate `Makefile.inc`, configure and build each model. For Model 303 the commands are

```bash
./util/config.sh model=303 n_tor=5 n_plane=8 n_period=1 n_coord_tor=1 n_coord_period=1 l_pol_domm=0
make -j4 jorek_model303 jorek2_postproc
```

Use a clean build for each configuration. Most cases use five stored harmonics, eight planes and three ranks. Use one period for Models 199, 303, 401 and 600, and two for Models 710 and 750. The table also identifies cases that share an initial HDF5 file.

| Input directory or directories | Directory containing initial.h5 | Ranks |
| --- | --- | ---: |
| tearing_199, tear_long, newton_199 | tearing_199 | 3 |
| aligned_199, rectangle_199, shaped_199, square_polar_199, eqdsk_199, poloidal_199 | each case itself | 3 |
| direct_199 | direct_199 | 1 |
| axisymmetric_199 | axisymmetric_199, built with one harmonic and one plane | 1 |
| wave_303, gear_303, bicg_303, angular_303, drift_303, neo_303, newton_303, rmp_303, rmp_second_303, undriven_303 | wave_303 | 3 |
| exchange_401, control_401, gear_401, drift_401, rotation_401, newton_401, rmp_401, undriven_401 | exchange_401 | 3 |
| transport_600, pinch_600, pinch_table_600, cutoffs_600, confined_600 | transport_600 | 3 |
| species_600, heat_table_600, viscous_600, parallel_heat_600, old_viscosity_600 | species_600 | 3 |
| bootstrap_303, nobootstrap_303 | bootstrap_303 | 3 |
| bootstrap_401, nobootstrap_401, bootstrap_circle_401 (analytic radius) | bootstrap_401 | 3 |
| bootstrap_710, nobootstrap_710 (initialized flux build) | bootstrap_710 | 1 |
| taylor_303, unstabilized_303 | taylor_303 | 3 |
| taylor_401, unstabilized_401 | taylor_401 | 3 |
| single_750 (one T) | single_750 | 3 |
| kink_750 (Ti and Te) | kink_750 | 3 |
| exchange_750, control_750, conductivity_750, transport_750, nonlinear_750, drift_750, resistivity_750, ohmic_750, positive_750, negative_750, hyper_750 | exchange_750 | 3 |
| linear_710, kink_long | linear_710 | 3 |
| polar_710 | polar_710 | 3 |
| nonlinear_710, constant_710, drift_710, friction_710, neo_710, rotation_710, newton_710, rmp_710 (namelist edit) | nonlinear_710 | 1 |

Set `JOREK_303` to the absolute executable path. From the JOREX root, choose an empty parent directory for the new runs. The replay tool stages the restart and local profiles and checks the resulting histories. Start each command with a new output path.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=tests/data/trajectories
runs=$(mktemp -d)
python tools/replay_trajectory.py --initial "$D/wave_303/initial.h5" \
  "$D/gear_303" "$runs/gear" -- mpirun -np 3 "$JOREK_303"
python -m jorex "$D/wave_303/initial.h5" --namelist "$D/gear_303/input" \
  --steps 2 --batch-size 8 --output-format jorek --output "$runs/first.h5"
python tools/replay_trajectory.py --initial "$D/wave_303/initial.h5" \
  --resume "$runs/first.h5" "$D/gear_303" "$runs/continued" -- mpirun -np 3 "$JOREK_303"
```

This continuation starts with two JOREX steps. Fortran then takes the remaining two steps of length 120 and four of length 160. The tool checks the prefix and shortens the schedule. Use the original history when exporting a nonzero restart. A compact checkpoint alone cannot recreate earlier diagnostic samples. Time histories preserve the Fortran convention of pre-update axis and limiter values alongside post-update integrals. Unavailable balance channels are NaN, and normalized beta uses a wall-based minor radius estimate.

For a new run, keep the initial file among the numbered `jorekNNNNNN.h5` files, write every step, and keep the input and its local profile tables together. Use `python tools/capture_trajectory.py RUN NEW_CASE --final-only` to pack it. Omit `--final-only` to retain every field. `--shared-initial PATH` verifies the complete initial HDF5 contents. For safety factors and flux averages, run `python tools/capture_surfaces.py RUN NEW_CASE/surfaces.npz /absolute/path/to/jorek2_postproc` with a matching build.

## Driven boundary tests

The cosine and sine files contain one row per limiter node in `boundary_nodes(state)` order. The columns are flux, ∂ψ/∂R and ∂ψ/∂Z. Stack successive harmonic blocks vertically. `Number_RMP_harmonics` counts pairs. The one-based slots (2, 3) drive the physical toroidal number `n_period`, (4, 5) drive `2*n_period` and so on. Supply consecutive pairs, with a zero profile for any gaps. The solver projects the derivatives onto the physical boundary tangents. In Model 710 the prescribed field is A₃. The other two vector potential components remain free on the driven pairs.

Use `RMP(cosine, sine, first_mode=1, start_time=0, ramp_up_time=800)` for an endpoint-normalized sigmoid. The linear and sigmoid ramps integrate exactly over each accepted time interval. They add the specified perturbation relative to the initial wall. Namelist replay selects the upstream rate and cutoff, including its sensitivity to the first cosine value. Use `--rmp-ramp sigmoid` or `--rmp-ramp linear` for bounded forcing. A namelist uses `RMP_start_time.dat` in the input directory, defaulting to the restart time. Retain the original start time for continuation. Device rollouts start from the prepared state's physical time with a drive. Set `t0` explicitly for a later segment, or `time` for a single step.

`rmp_303` drives two pairs. `rmp_second_303` drives only the second. `rmp_401` drives the first. The relative L² change in the final nonaxisymmetric nodal flux values compared with `undriven_303` and `undriven_401` is 36.0 and 23.4 respectively. The device test measures the applied fractions on the entire wall through the cutoff. An unmodified build also reproduces the delayed-start and sine-only behaviors in the [upstream report](../../../UPSTREAM_JOREK_ISSUES.md#the-rmp-ramp-depends-on-the-first-cosine-value).

For `rmp_710` only, expose the following controls in `models/model710/initialise_parameters.f90` in a separate build of the pinned revision. Insert these lines directly before `psi_offset_freeb, diag_coils, rmp_coils,` in `&in1` and rebuild `jorek_model710`. No physics source changes were made. Use a single MPI rank and the `nonlinear_710` initial file. Model 199 supports the prescribed JOREX load, but its upstream switch leaves all fields unchanged, so it has no driven reference fixture.

```fortran
                RMP_on, RMP_har_cos, RMP_har_sin,                   &
                RMP_growth_rate, RMP_ramp_up_time,                  &
                RMP_psi_cos_file, RMP_psi_sin_file,                 &
```

## Bootstrap current and controls

`Bootstrap` implements the singly charged Sauter model. The mean poloidal flux defines the surfaces, safety factor, mean field and trapped fraction at each step. The reduced models resolve the evolving pressure and temperature gradients separately on every toroidal plane. Model 303 splits its temperature equally between the species. Model 401 evolves them separately. Model 710 uses first-plane thermodynamic fields and the axisymmetric poloidal flux gradient. The solver subtracts the bootstrap source of the initial profiles to avoid double counting the current already in the equilibrium.

- `--bootstrap sauter` integrates pitch with a change of variable near the bounce point and evaluates q on every nonzero surface. `Bootstrap()` selects this path in Python.
- `bootstrap=.true.` in a namelist selects `--bootstrap jorek` for the reference quadrature, taper, skipped first q sample and spline conventions. Both implementations determine the minor radius from the outboard wall at the current axis height. `--bootstrap-radius` specifies a fixed effective value. `--bootstrap off` disables the term.
- `central_density` follows the Fortran rule. Values below 10¹⁷ are multiples of 10²⁰ m⁻³. Larger values and 10¹⁷ itself are in m⁻³. For example, use 0.0002 for 2 × 10¹⁶ m⁻³. The `bootstrap_psin_cutoff` default is 0.9995. The reference inputs use 0.96.

The three controls start at the same time and with identical fields as their enabled partners. From `wave_303` and `exchange_401` multiply the mean density by 1.3 and T or Ti by 1.6. In Model 401 also multiply Te by 0.8. For `nonlinear_710` multiply the mean density by 1.05 and temperature by 1.2. These adjustments include the derivative coefficients and make the departure from the initial profiles measurable. Only the bootstrap switch changes between paired inputs.

The test subtracts the control at step six and compares signed n=0 coefficients in L². Model 303's current response differed by 0.23%. Model 401's differed by 4.68% from stock JOREK. Resolving the circular wall consistently in the reference reduced that difference to 0.00089% with the same JOREX prediction. Model 710's A₃ response differed by 0.15%, and both poloidal components by less than 0.26%. These differences are relative to the small change between two simulations. They are distinct from the full-field errors in the main table.

For `bootstrap_circle_401` only, use [the analytic radius](../../../UPSTREAM_JOREK_ISSUES.md#limiter-bootstrap-radius-can-switch-between-three-estimates) in the limiter branch of `bootstrap_find_minRad` and return after assigning it. For `bootstrap_710` and its control use a separate build with [the two bootstrap edits](../../../UPSTREAM_JOREK_ISSUES.md#bootstrap-switches-in-models-199-and-710). The other bootstrap trajectories use the unmodified executables. The auxiliary `bootstrap_303/bootstrap.npz` contains the 30 spline knots for each of six steps, captured using diagnostic writes verified against the unmodified run.

## Starting perturbations and small signals

The `initial.h5` files are a common starting condition. JOREX never reads later states to correct its evolution. The startup tests also build the mesh, Grad–Shafranov equilibrium and perturbations from `startup.input` without using the initial checkpoint. The mesh test compares the coordinates before allowing a small coordinate tolerance for diagnostics. In particular, curved surfaces found independently need not have identical floating-point vertices.

The stored harmonics are the mean followed by cosine and sine pairs. For step-zero Model 199 starts, rescale the original 1e-10 vorticity perturbation to `1e-5 * [1, -0.35, 0.45, 0.8]`. For `poloidal_199` use `1e-4 * [1, -0.35, 0.45, 0.8]` on the same spatial seed, scaling the nonzero slots of both values and deltas. For `linear_710` and `polar_710` rescale the 1e-12 A₃ perturbation to `1e-6 * [1, -0.35, 0.45, 0.8]`. The `tearing_199` family instead continues from step one. Multiply both fields and differences of its nonzero slots by `1e4 * [1, -0.35, 0.45, 0.8]` to preserve Gear history. The equilibrium is unchanged.

For the wave and exchange starts, use the original step-zero vorticity cosine divided by 1e-12 as the spatial shape, including all derivative coefficients. Zero all perturbed slots, then give that shape the amplitudes below. The two thermal seeds are only for Model 401. For Taylor–Galerkin, multiply the parallel perturbation by 32 in Model 303 and 128 in Model 401. The stronger 401 seed resolves the change in kinetic energy on both CPU and GPU.

| Field | First cosine | First sine | Second cosine | Second sine |
| --- | ---: | ---: | ---: | ---: |
| vpar | 2e-5 | 0 | 0 | 1e-5 |
| rho | 0 | 0.005 | −0.01 | 0 |
| psi | 3e-7 | 0 | 0 | 1e-7 |
| Ti | 8e-8 | 0 | −2e-8 | 0 |
| Te | −6e-8 | 0 | 3e-8 | 0 |

The wave changes sign at different times for the two mode pairs. The `exchange_401` run also relaxes the species difference. At node 40 the first cosine of Ti − Te falls to about 48% of its initial magnitude, compared with about 99% in the control. Testing only total pressure would miss this transfer.

**Precision limit.** For the original 1e-12 polar Model 710 perturbation the maximum JOREX to JOREK magnetic-field difference was 14% of the perturbation. A separate linearity check with JOREK itself, scaling the perturbation by 65,536 and dividing the result back down, gave differences of 1.62% in magnetic energy, 5.53% in kinetic energy and 10.62% in magnetic field. Comparing factors 256 and 65,536 instead reduced these to 0.0035%, 0.0025% and 0.049%. The stronger seeds are intentional. The trajectory tolerances do not establish accuracy for perturbations near cancellation noise.

## G-EQDSK cases

`eqdsk_199` starts with a JOREX reconstruction of the closed core of the JET example at normalized flux 0.85. Both codes start from that same mesh and field. The replay supplies 257-point temperature and FF′ tables and a flat density. The raw equilibrium comes from the pinned JOREK tree. To generate the initial file and six steps, run

```bash
python -m jorex --namelist "$D/eqdsk_199/startup.input" --model 199 --n-tor 5 --n-plane 8 \
  --eqdsk "$JOREK_SRC/namelist/model333/eqdsk_jet.dat" --eqdsk-edge 0.85 \
  --seed w=1e-5,-3.5e-6,4.5e-6,8e-6 --steps 6 --batch-size 8 --output-format jorek --output jet.h5
```

The maximum relative magnetic-field difference for those steps was 4.1e-9. This checks evolution from a shared reconstruction. The independent check on initialization compares the flux span after solving force balance to the input span. On a 17 × 32 aligned grid, the ITER example at edge 0.98 had a 9.6% mismatch with the supplied pressure. Integrating the supplied derivatives (`--eqdsk-derivatives`) reduced it to 0.27%. Choose the profiles consistent with the intended equilibrium.

The `converter.npz` arrays are samples from the Fortran `eqdsk2jorek` tool using double-precision spline routines. The JET conversion used `pres_bnd=1e-8`. Rewrap the MAST poloidal flux and boundary records in continuous groups of five `E16.9` values. Use smoothing 0.001 for the ITER conversion. See the [file-specific observations](../../../UPSTREAM_JOREK_ISSUES.md#reading-the-bundled-mast-and-iter-equilibria).

## Nonlinear iterations

The four `newton_*` cases exercise the JOREK iteration and stopping test. Their maximum magnetic-field difference was below 1.7e-7. The nonlinear endpoint formulation evaluates a different residual. For the Model 199 Gear test it reached a relative defect below 7e-11, with a magnetic-field difference of 6.4e-4 and a kinetic-energy difference of 0.0021. Reducing a coarse first step while retaining the saved history did not give monotone convergence. A separate study to time 1080 compared both methods with fresh JOREK runs using the same number of steps and the same history.

| Step size | Steps | Crank–Nicolson magnetic error | Gear magnetic error |
| ---: | ---: | ---: | ---: |
| 20 | 4 | 5.29e-5 | 2.97e-5 |
| 10 | 8 | 2.59e-5 | 2.63e-5 |
| 5 | 16 | 8.95e-6 | 1.26e-5 |

These are differences between time discretizations, so reducing the iterative linear solver tolerance alone cannot eliminate them.

## Magnetic field lines and VTK samples

Build `jorek2_poincare` and `jorek2vtk` alongside the solver. After replaying one of the nine cases with a `postprocess.npz` file, use the run directory containing the numbered states, input and any profile tables.

```bash
python tools/capture_field_lines.py "$runs/wave" "$runs/postprocess.npz" "$JOREK_BUILD" --volume
python -m pytest tests/test_field_lines.py tests/test_surfaces.py
```

`--volume` also needs `jorek2vtk_3d`. Use it with `wave_303` and `exchange_401`. The other cases only use the 2D VTK tool. The [upstream findings](../../../UPSTREAM_JOREK_ISSUES.md#the-3d-vtk-writer-indexes-the-absent-parallel-velocity) explain the model and coordinate restrictions. All original 2D samples are retained, including repeated corner and polar values. The tests check the scalar variables, normalized flux and each vector component separately at nine points per element. They also read the exported 3D binary file and compare the vectors at all cell centres on 12 toroidal planes to JOREK. The 3D samples are centres of the original cubic elements, before linear subdivision.

Each case uses five seeds and 12 successive Poincaré crossings per seed. Starting angles vary. A period is 2π divided by `n_period`. The reference uses the final field, including nonaxisymmetric coefficients. This isolates diagnostics from the accumulated trajectory errors. Independent analytic checks consider a circular q = 1 orbit, a known limiter intersection, path length, the signs of the toroidal derivatives in the full curl and reverse tracing.

The unmodified midpoint reference takes 1,500 angular steps per period. For four cases we also rebuilt just the postprocessor with `n_phi` in `diagnostics/jorek2_poincare.f90` set to 6,000 and 24,000. Add `--refined /path/to/poincare6000 /path/to/poincare24000` to retain both results alongside the original. Here are the maximum Euclidean crossing differences in micrometres. JOREX used the same adaptive integration settings throughout.

| Case | 1,500 | 6,000 | 24,000 |
| --- | ---: | ---: | ---: |
| kink_long | 3,024 | 171 | 7.57 |
| rectangle_199 | 176 | 10.4 | 0.77 |
| square_polar_199 | 82.7 | 5.55 | 0.51 |
| shaped_199 | 2.30 | 0.56 | 0.49 |

The other five cases were within 1 µm of the original output. The decimal output alone rounds the larger R coordinates to about half a micrometre. The regression tests require the differences to decrease with angular refinement on the four cases above.

For a separate safety-factor check, run `tools/capture_surfaces.py` with the matching `jorek2_postproc`. The rectangular limiter needs special attention near corners. At normalized flux 0.98, q differs by 2.77% from the upstream cubic contour estimate. Up through 0.96 the difference stays below 0.1%. Differentiating toroidal flux independently reproduces the JOREX value at 0.98 within 2e-10 relative error.

## Krylov solvers

`bicg_303` uses the same starting fields and eight variable-step Gear updates as `gear_303`. Make a clean Model 303 build with `USE_BICGSTAB=1` in `Makefile.inc`. Check for `USE_BICGSTAB :  on` in the log before interpreting the result. The replay uses three MPI ranks.

```bash
python tools/replay_trajectory.py --initial "$D/wave_303/initial.h5" \
  "$D/bicg_303" "$runs/bicg" -- mpirun -np 3 "$JOREK_303_BICG"
python -m jorex "$D/wave_303/initial.h5" --namelist "$D/bicg_303/input" \
  --steps 8 --batch-size 8 --krylov bicgstab --check-linear-residual \
  --reference "$runs/bicg"/run/jorek00000[1-8].h5 --physics-rtol 1e-5
```

The maximum magnetic field error for that CPU replay was 1.37e-6 and the kinetic energy error was 3.26e-6. The [upstream report](../../../UPSTREAM_JOREK_ISSUES.md#bicgstab-can-accept-an-inaccurate-interior-solve-with-a-driven-boundary) includes a case where the raw relative residual can be misleading.

Use `krylov=` with `advance` or `prepare_stepper`. All three methods solve the left-preconditioned system. `gmres` uses a restarted orthogonal basis. `fgmres` stores each search direction and uses an additional residual-minimizing correction that changes with the direction. `bicgstab` uses a fixed number of vectors. With both alternatives the maximum magnetic field errors against JOREK GMRES on the H200 were below 3.8e-8 for `tear_long`, 1.33e-6 for `kink_long`, 6.8e-7 for `wave_303` and 5.7e-8 for `exchange_401`. The iteration counts and convergence tests can differ.

As in JOREK, the iteration stops on an estimate of the preconditioned residual. Its roundoff can exceed the tolerance on fine meshes, so JOREX then checks the original equations with each row divided by its largest entry. It accepts a relative residual below `max(rtol, 1e-8)`, or a recomputed preconditioned residual that confirms the estimate. Otherwise it solves again for the remaining residual, at most twice. The CLI prints `verified_relative_residual`, and `automatic_corrections` if there were any. These iterations are not part of `iterations`.

## Sparse LU

The default uses radial or reordered block bands. `--dissection-leaf-size 40` selects nested dissection. The Python equivalent is `mode_families=ModeFamilies.default(state.n_tor).with_dissection(40)`. The target counts block rows. Recursive graph separators can leave larger indivisible fronts. Symbolic planning uses the host graph. The numerical factorization and triangular solves use JAX, with independent fronts grouped by size. Pivoting is local, so check the residual for an ill-conditioned case.

We compared two six-step continuations of a 4,050-element nonlinear Model 710 trajectory, starting from JOREK steps 120 and 150. The archived reference used two ranks, three harmonics, four planes and one period. The test used the matching legacy current drive, FP64, batch size 32, GMRES with a 200-iteration limit, `SolverSession(10)`, a linear residual check and an H200. Each solver ran in its own process. The first window reused one factorization and the second needed six.

| Measured quantity | Bands | Nested dissection, target 40 |
| --- | ---: | ---: |
| Stored factors, GiB | 42.19 | 26.33 |
| Peak bytes in use reported by the device allocator, GiB | 56.08 | 48.82 |
| First step including compilation, s | 21.88 | 60.46 |
| Median time for steps 122–126, s | 2.85 | 1.94 |
| Median time for steps 152–156, s | 8.02 | 5.66 |
| Maximum magnetic field error at steps 121–126 | 4.75e-7 | 4.93e-7 |
| Maximum magnetic field error at steps 151–156 | 2.24e-7 | 2.14e-7 |

These timings include advancement and the residual check, excluding trajectory comparison and input. The larger compile cost matters for short runs. On the smaller `square_polar_199` case, a target of 32 cut stored factors from 1,347 to 422 MiB but increased step time. That six-step comparison is included in the repository tests.

## Modular reduced MHD

Separate comparisons cover [evolving impurity mass](../../../docs/impurity600.md), [kinetic neutral charge exchange](../../../docs/kinetic_neutrals.md), [full-orbit runaway electrons](../../../docs/kinetic_runaways.md) and [diverted transport and target conditions](../../../docs/diverted-validation.md). Each guide describes its initial data and disabled controls.

The pure-plasma Model 600 controls here use parallel flow and either seven fields (T) or eight (Ti and Te). For each build, use `model=600` in the configuration command above and set `with_TiTe=.false.` or `with_TiTe=.true.`. Keep `with_neutrals`, `with_impurities` and `with_refluid` off. A JOREK v2 restart records its width but omits these build switches. Only use restarts from the specified configurations. For an unmarked eight-field restart with T and neutral density, pass `neutrals=True` to `load_restart`. See [Model 600 neutrals](../../../docs/neutral600.md) for both neutral builds and their separate controls. A fresh JOREX start infers Ti and Te from species profiles or accepts `--two-temperature` with `--model 600`.

In Python, `ReducedMHD(parallel=ParallelFlow(), modular=ModularTransport(...))` selects Model 600. Add `two_temperature=TwoTemperature(...)` for separate species. Use the same central density in both settings. The species normalization supplies it for the split equations. The namelist reader sets both from `central_density`. Viscous heat goes into the combined pressure or the ions. Its two coefficients are independent of the momentum viscosities. The Coulomb logarithm scales resistivity relative to the center. A nonpositive logarithm makes an enabled step invalid. The [upstream notes](../../../UPSTREAM_JOREK_ISSUES.md#the-coulomb-log-correction-rescales-the-resistivity-slopes-twice) describe the coefficient derivatives and the density factor in collisional exchange.

Use `transport_600/startup.input` or `species_600/startup.input` for a native equilibrium. To reproduce the reference starts, use the same spatial seed and amplitudes as the wave and exchange cases above. For `species_600` multiply Vpar by 32, set u = 0.013 Vpar and set ω = −40 u for the perturbed slots. The larger signal makes the viscous work measurable. Advance without reseeding. These captures use unmodified Fortran builds.

```bash
python tools/replay_trajectory.py --initial "$D/transport_600/initial.h5" \
  "$D/pinch_600" "$runs/pinch" -- mpirun -np 3 "$JOREK_600"
python -m jorex "$D/transport_600/initial.h5" --namelist "$D/pinch_600/input" \
  --steps 6 --reference "$runs/pinch"/run/jorek00000[1-6].h5 --physics-rtol 5e-4
python -m pytest tests/test_modular.py tests/test_reference_runs.py -k '600 or modular'
```

The following comparisons use six free steps and subtract a matched control from the terminal state in each code. The reported response error is the norm of the difference in **signed changes** divided by the norm of the JOREK change, over all nodes, degrees and Fourier slots.

| Case | Control | Observable | Relative response error on H200 |
| --- | --- | --- | ---: |
| pinch_600 | transport_600 | ρ | 2.85e-6 |
| pinch_600 | transport_600 | Vpar | 1.21e-2 |
| pinch_table_600 | transport_600 | ρ | 1.3e-6 |
| pinch_table_600 | transport_600 | Vpar | 1.04e-2 |
| viscous_600 | species_600 | Ti | 1.06e-7 |
| parallel_heat_600 | species_600 | Ti | 3.21e-9 |
| old_viscosity_600 | species_600 | u | 7.90e-8 |
| old_viscosity_600 | species_600 | ω | 3.52e-7 |

The Gaussian and the signed table transfer particles across the profile. The maximum error in the full parallel field was 2.35e-4. The [sign test and timestep study](../../../UPSTREAM_JOREK_ISSUES.md#model-600-parallel-pinch-has-the-opposite-sign-in-the-implicit-matrix) explain the larger error in the isolated pinch response. After two JOREX steps, the corresponding Fortran builds also continued both `pinch_600` and `parallel_heat_600` for four more steps with maximum modal energy errors of 2.0e-5 and 6.95e-7.

The `heat_table_600` run reads two distinct conductivity tables from `ZK_i_perp_file` and `ZK_e_perp_file`. Their coordinates are normalized flux. Each table replaces the corresponding perpendicular conductivity. In the six-step CPU replay the largest relative magnetic-field difference was 1.45e-8. The signed final ion and electron responses are compared separately to `species_600`. JOREX also accepts these two tables in the two-temperature 401 and 750 layouts.

## Modular full MHD

For the three-step [impurity transport and ADAS comparison](../../../docs/impurity750.md), enable `with_impurities` and use the separate [signed response fixture](impurity_750.txt). The six-step controls below use the original plasma and neutral layouts.

Use a separate Model 750 build for each temperature and neutral layout. Keep `with_impurities` disabled. Switch `with_TiTe` off for `single_750` and `neutral_single_750`, and switch `with_neutrals` on for the neutral cases (`neutral_750`, `neutral_single_750`, `neutral_diffusion_750`, `ionization_cost_750`, `neutral_gear_750` and `recombination_750`). JOREK restarts store the number of variables and omit the build switches, so a raw nine-field file without the JOREX `jorex_neutrals` attribute is ambiguous between `Ti, Te` and `T, rhon`; pass `neutrals=True` / `--neutrals` when loading an unmarked single-temperature neutral restart.

```bash
./util/config.sh model=750 n_tor=5 n_plane=8 n_period=2 n_coord_tor=1 n_coord_period=1     l_pol_domm=0 with_TiTe=.true. with_neutrals=.false. with_impurities=.false.
make -j4 jorek_model750
```

For a fresh JOREX run, pass `--two-temperature` or specify the species profiles. A restart supplies the layout. In Python use `FullMHD(modular=FullTransport(...))` and optionally `two_temperature=TwoTemperature(...)`. Scalar `eta_num` in the Python API is a dissipative magnitude. The Model 750 namelist reader honors the [sign used by that model](../../../UPSTREAM_JOREK_ISSUES.md#magnetic-hyperdiffusion-has-the-opposite-sign-in-model-750) and warns on anti-diffusion. The eight-field layout uses the residual linearization by default to maintain consistency with 710. Use `--linearization jorek` for the [pinned single-temperature matrix](../../../UPSTREAM_JOREK_ISSUES.md#model-750-halves-the-radial-density-advection-term-in-the-single-temperature-matrix).

From the JOREX root, with `JOREK_750` pointing to the two-temperature executable, run

```bash
D=tests/data/trajectories
runs=$(mktemp -d)
python tools/replay_trajectory.py --initial "$D/exchange_750/initial.h5"     "$D/conductivity_750" "$runs/reference" -- mpirun -np 3 "$JOREK_750"
python -m jorex "$D/exchange_750/initial.h5" --namelist "$D/conductivity_750/input"     --steps 2 --batch-size 8 --output-format jorek --output "$runs/two.h5"
python tools/replay_trajectory.py --initial "$D/exchange_750/initial.h5"     --resume "$runs/two.h5" "$D/conductivity_750" "$runs/continued" -- mpirun -np 3 "$JOREK_750"
python -m pytest tests/test_model750.py tests/test_modular.py tests/test_reference_runs.py -k 750
```

For the three starts, use the corresponding `startup.input`. Divide the original first A₃ cosine by 1e-12 and use this spatial shape for every perturbation, including derivative coefficients. The four A₃ amplitudes are 1e-6 × (1, −0.35, 0.45, 0.8). For `exchange_750` also add Ti amplitudes (1.5e-4, 0, −3e-5, 0) and Te amplitudes (−1.2e-4, 0, 4e-5, 0). The signed temperature checks include Ti − Te. The equal-temperature kink instead checks that the two species remain equal relative to each species’ perturbation.

Every fixture here is a six-step unmodified JOREK trajectory. Across the thirteen H200 replays the maximum relative errors were 5.96e-5 in magnetic energy, 3.14e-5 in kinetic energy and 1.75e-4 in the perturbed magnetic field. The maximum difference in fitted growth over the window was 1.73e-5 amplitude e-folds. The largest field discrepancy came from `resistivity_750`. See the [MPI control run](../../../UPSTREAM_JOREK_ISSUES.md#model-710-ranks-can-disagree-about-the-equilibrium-current-drive). Four-step Fortran continuations after two JOREX steps had maximum modal-energy differences of 2.06e-8 for `single_750` and 3.55e-9 for `conductivity_750`.

The table compares the change in the specified final field coefficients after subtracting the corresponding control. Each entry is the norm of the difference between JOREX and JOREK changes divided by the norm of the JOREK change. The control is `control_750` except for ohmic heating, where it is `resistivity_750`.

| Case | First field | Relative error | Second field | Relative error |
| --- | --- | ---: | --- | ---: |
| exchange_750 | Ti | 4.64e-12 | Te | 4.66e-12 |
| conductivity_750 | Ti | 7.23e-11 | Te | 1.96e-11 |
| drift_750 | A₃ | 1.12e-9 | uᵣ | 1.58e-8 |
| positive_750 | A₃ | 7.17e-7 | Aᶻ | 1.56e-6 |
| negative_750 | A₃ | 6.90e-7 | Aᶻ | 1.86e-6 |
| hyper_750 | Ti | 5.45e-10 | Te | 4.55e-10 |
| ohmic_750 | Te | 2.72e-5 | | |

The six diffusive-neutral fixtures (`neutral_750`, `neutral_single_750`, `neutral_diffusion_750`, `ionization_cost_750`, `neutral_gear_750` and `recombination_750`) exercise ionization, recombination, radiative cooling, anisotropic neutral diffusion, fourth-order neutral hyperdiffusion, single- vs. two-temperature layouts and variable-step Gear integration. Run `python -m pytest tests/test_neutrals.py tests/test_reference_runs.py -k 'neutral or recombination'` to verify both standalone balances and signed neutral/plasma responses against `neutral_750`.


## Prescribed poloidal field and cold transport controls

`poloidal_199` uses a 9 by 16 polar grid and a periodic table of 65
boundary points including the repeated endpoint. The input imposes
$\psi=0.002\cos(t)+0.001\sin(2t)$ on
$(R,Z)=(10+\cos(t),1.12\sin(t))$. Generate the initial state using
`startup.input`, rescale as above and take six steps of length 80 with
`input`. Both initializations and the shared-restart replay are tested.
With the usual 1e-5 seed, the first-step mean kinetic energy was about
6e-19 and differed by 1.32% between independent starts. Increasing the
seed tenfold makes the response measurable at the standard tolerance.

`cutoffs_600` shares the initial restart of `transport_600`. The six
steps of length 180 activate a parallel temperature floor, a perpendicular
heat replacement and a particle diffusivity replacement. The test compares
the signed change in the final density and temperature coefficients against
the control in addition to checking the mode energies and velocity history.

`confined_600` uses the same control. Setting `keep_current_prof_open=.false.`
with a cutoff at 0.94 and a width of 0.03 changes the final current
coefficients by 3.06% in relative norm. Check both the signed current
and poloidal flux changes. As this is a limiter, the vertical masks stay
inactive. See [cold-edge transport](../../../docs/transport-cutoffs.md)
for the model-dependent switches and diverted-grid checks.
