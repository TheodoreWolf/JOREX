# Issues reproduced in upstream JOREK

All observations below refer to [JOREK revision 638fdb26833e6369143ccdd49384cefa8d14027b](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b). The runs used GNU Fortran, Open MPI, MUMPS, one OpenMP thread per rank and cubic elements. The links pin the source used in each test. These are local reports. No issues have been filed upstream.

## Model 710 ranks can disagree about the equilibrium current drive

**Impact.** With an internally integrated F profile, different MPI ranks use different flux normalization. This changes the implicit update even when the input and restart are identical.

**Reproducer.** Build Model 710 with `n_tor=3`, `n_plane=4` and `n_period=1`. Copy [step 21](tests/data/kink_begin.h5) to `jorek_restart.h5` and use [this input](tests/data/trajectories/kink_710_mpi2.input) for one step of length 300 on two MPI ranks. Print `my_id, num_Fprofile` immediately before the broadcast of `num_Fprofile_len`. Rank 0 printed false and rank 1 printed true. The input supplies no F-profile file.

**Cause.** Only rank 0 sets the defaults and reads the [namelist](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model710/initialise_parameters.f90#L137-L234). All ranks call [read_num_profiles](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/read_num_profiles.f90#L80-L100) before [broadcast_phys](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/initialise_and_broadcast_parameters.f90#L18-L48). The flag is computed from a filename that has yet to be broadcast. The [profile broadcast](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/communication/broadcast_num_profiles.f90#L113-L131) sends the length and arrays but omits this flag. [F_profile](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/mod_F_profile.f90#L166-L189) uses it to select the direct table or the width-normalized field and derivative.

**Controlled check.** Repeating the two-rank run with only the following line added before the length broadcast changed the step-22 increment by 0.397% in Euclidean norm, relative to the corrected run. The largest absolute change in a field coefficient was 1.45 × 10⁻⁶. A regression can check that the flag and the computed current agree across ranks for the same quadrature point.

```fortran
call MPI_BCAST(num_Fprofile,1,MPI_LOGICAL,0,MPI_COMM_WORLD,ierr)
```

**Model 750 confirmation.** In [resistivity_750](tests/data/trajectories/resistivity_750/input), run three ranks with the [nine-field start](tests/data/trajectories/exchange_750/initial.h5) and five slots, eight planes and two periods. The poloidal current sources at the sampled quadrature points agreed with the consistently normalized values on rank 0. On ranks 1 and 2 the maximum absolute differences were 2.26e-5 and 7.29e-6. The toroidal source agreed within 1.4e-15 on all ranks. Repeating the same one-line broadcast change reduced the maximum relative error across the three final perturbed vector potentials against JOREX from 3.16e-4 to 8.3e-9. In [transport_750](tests/data/trajectories/transport_750/input) it fell from 1.75e-4 to 7.1e-9. The checked-in references retain the original behavior.

## Custom mode-family weights all take the last value

**Reproducer.** Use the [Model 199 trajectory](tests/data/trajectories/tearing_199/) with five Fourier slots, eight planes, one period and three ranks. Add these settings inside `&in1`.

```fortran
autodistribute_modes = .false.
n_mode_families = 3
modes_per_family = 1, 2, 2
mode_families_modes(1,1) = 1
mode_families_modes(2,1:2) = 2, 3
mode_families_modes(3,1:2) = 4, 5
weights_per_family = 0.25, 0.50, 0.75
```

The log showed 0.75 for all three families. Changing only the final value to 1.00 made all three print 1.00. The effect is easiest to isolate during preconditioner setup, before the first solve.

**Cause and suggested fix.** [distribute_modes](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/solvers/mod_preconditioner.f90#L125-L136) overwrites scalar `pc%row_factor` on every loop iteration. The same scalar is used in both the [log](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/solvers/mod_preconditioner.f90#L55-L58) and the [solution gather](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/solvers/mod_preconditioner.f90#L274-L283). Set the local factor from `weights_per_family(pc%family_id)` and print the individual configured weights. Check a weighted preconditioner application directly, since a converged GMRES solution can hide this error.

## A two-row density profile reads past the end of the table

**Reproducer.** In the same Model 199 case, replace the density file with these two rows. Compile `datatypes/profiles.f90` with GNU Fortran's `-fcheck=bounds` and relink.

```text
0.0 1.0
1.0 0.5
```

JOREK warned about the small number of points, then the bounds check stopped in `derivProf` at line 247. It tried to access `y(3)` in an array of length 2.

**Cause and suggested fix.** [check_num_prof](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/read_num_profiles.f90#L213-L250) accepts two rows. [derive_num_profiles](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/derive_num_profiles.f90#L12-L22) calls a [three-point stencil](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/datatypes/profiles.f90#L241-L261) even at the endpoints. Require three points for differentiated profiles or use the secant at both ends for two points. Two rows suffice for tables used only for linear interpolation.

## Too few MPI ranks produce an invalid communicator

**Reproducer.** Run the five-slot Model 199 case on one rank with the default three mode families. Open MPI reported `MPI_ERR_RANK` in `MPI_Group_incl`. Three ranks worked. A single custom family containing all five slots also permits a one-rank run.

**Cause and suggested fix.** [distribute_ranks](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/solvers/mod_preconditioner.f90#L190-L216) can assign zero ranks to some families while satisfying the check on the total. [create_communicators](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/solvers/mod_preconditioner.f90#L92-L99) then supplies a zero-initialized master entry for each empty family, duplicating rank 0. Reject empty families before constructing the MPI group and report the required rank count.

## MPI ranks race to write the initial equilibrium restart

**Reproducer.** Use [the polar input](tests/data/trajectories/upstream/equilibrium_mpi.input), a fresh directory, three ranks, Model 199, five real Fourier slots, eight planes, one period and the serial HDF5 writer. The executable printed three attempts to create `jorek_equil_rz.h5`. Two failed with HDF5 file lock errors. This run produced 189 HDF5 diagnostics in total. Failure counts and file contents may depend on scheduling. The numbered simulation restarts are written separately.

[The equilibrium export](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/jorek2_main.f90#L425-L429) runs on every rank. [The initial numbered export](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/jorek2_main.f90#L631-L635) runs on rank zero. The [HDF5 writer](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/communication/mod_export_restart.f90#L569-L578) continues after an unsuccessful create. The workers passed zero local lengths for the `axis_node` and `constrained` character arrays. [The string writer](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/diagnostics/hdf5_io_module.f90#L461-L480) passed a zero type size to HDF5.

**Controlled checks.** Rerunning with just the HDF5 type length clamped to at least one removed four size errors but left 185 diagnostics. Starting from clean sources and guarding only line 428 with `if (my_id == 0)` produced one create and zero HDF5 diagnostics. The numbered initial and first-step field arrays agreed exactly across all three builds. The serial writer should use the owning rank and return immediately on an invalid file handle. A collective writer would need separate handling.

## Rectangular equilibrium and HELENA output on a coarse grid

**Reproducer.** Use [the 9 by 8 input](tests/data/trajectories/upstream/rectangle.input) with the same Model 199 build and three ranks. This is a numerical sensitivity case. The source of the axis choice has not been isolated.

- The iteration log changed from an axis flux of −0.372777 to 7.27 × 10⁻¹³, with a boundary flux of 2.96 × 10⁻¹². The next axis flux was −1.23 × 10⁷. The [source evaluation](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/element_matrix_GS_perturbation.f90#L108-L127) uses the current flux span. The [fixed-boundary solve](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/equilibrium.f90#L171-L189) subsequently reported convergence after 28 iterations. With zero prescribed wall flux, the largest absolute boundary-node flux in the initial restart was 3.38 × 10⁻⁴.
- Changing only `psi_axis_init` to −1.7 still produced a near-zero span and a maximum wall flux magnitude of 2.58 × 10⁻⁴. A separate 11 by 11 run with `psi_axis_init=-1.7` and `equil_accuracy=1.d-11` reached a wall flux of order 10⁻¹¹. A regression should check the boundary residual and reject nearly collapsed spans before normalizing the profiles.
- After the time loop, [export_helena](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/communication/export_helena.f90#L188-L293) reported `sum_dl==0` on 30 of 200 requested surfaces. It substituted a denominator of 10⁹⁹. Thirty rows of `equilibrium.txt` had zero pressure gradient, current density and safety factor. A missing contour should be marked as unavailable in the output. This observation concerns the text export. The HDF5 steps were readable and the time evolution from that saved initial state agreed with an independent solver.

## Square–polar grids with unequal core dimensions

**Reproducer.** Use [this input](tests/data/trajectories/upstream/square_polar.input) with Model 199, five real Fourier slots, eight planes, one period and three ranks. Compile the [square–polar generator](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/grids/grid_bezier_square_polar.f90#L239-L369) with GNU Fortran's `-fcheck=bounds`. The grid has 5 points in R and 6 in Z. The 5 by 5 control with 16 poloidal points completed four steps.

1. At line 358 the last west-side element reads element −4. Its row offset uses `i*(nZ-1)` in a table with a row stride of `nR-1`. Replacing the stride with the one on line 343 removes the bounds error.
2. With only that change, the Jacobian changes sign in element 29 near (10.2575, 0.2557). Lines 254 and 269 take horizontal tangent lengths from the first few core elements for the east edge. Here ΔR is 0.10 and ΔZ is 0.08. The wrong sign can also be selected when the loop crosses a row boundary.
3. Taking the east edge from core element `i*(nR-1)`, using its `size(2,3)` and `size(3,3)`, in addition to the west-side correction, allowed all four timesteps to complete. The 196 nodes and 164 elements then agreed with an independent construction, with maximum coordinate and scale errors below 4 × 10⁻¹⁵.

These diagnostic builds also guarded the separate serial equilibrium output as described above. The affected grid construction runs before that output. The regression trajectory in this repository uses the unmodified 5 by 5 case.

## Sensitivity of shaped flux surfaces to the initial poloidal grid

[The shaped input](tests/data/trajectories/upstream/shaped.input) uses 51 radial points, elongation 1.32, triangularity 0.18 and a fixed 11 by 12 remapped grid. Run the same Model 199 build with `n_pol` equal to 16, 32 and 64 and an equilibrium tolerance of 10⁻¹¹. For each node in the numbered initial restart, measure its perpendicular distance from its prescribed ray using the first node as the origin. For poloidal index j starting at zero, use θ = 2πj / 12 and distance |(Z − Z₀) cos θ − (R − R₀) sin θ|.

| Initial poloidal points | Maximum distance in grid units |
| ---: | ---: |
| 16 | 5.47 × 10⁻⁴ |
| 32 | 1.94 × 10⁻⁴ |
| 64 | 3.81 × 10⁻⁶ |

The [remapping routine](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/grids/grid_flux_surface.f90#L185-L225) approximates intersections using cubic fits before evaluating the curved element geometry. The initial flux coefficients before remapping agreed with an independent solve within 3.4 × 10⁻¹¹. Solving both the ray and flux constraints on the curved element gave distances below 10⁻¹³. This is a resolution sensitivity. It can matter for small axisymmetric flows when comparing runs initialized independently. The higher resolution case is used for that test.

## The initial vorticity perturbation does not generate its stream function in Models 303 and 401

Run the [Model 303 input](tests/data/trajectories/upstream/seed303.input) or the [Model 401 input](tests/data/trajectories/upstream/seed401.input) with five Fourier slots, eight planes, one period and three ranks. Inspect the nonaxisymmetric coefficients of `w` and `u` in the numbered step-zero HDF5 output.

Both [Model 303](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model303/initial_conditions.f90#L173-L208) and [Model 401](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model401/initial_conditions.f90#L190-L225) seed vorticity in slot `in` but pass slot `1` to the Poisson solve inside the loop. [Model 199](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model199/initial_conditions.f90#L94-L131) passes `in`.

In a separate build of each model, changing only that argument from `1` to `in` gave the following results. Both models agreed to the figures shown. The kinetic energy is the sum of the sine and cosine slots for n = 1.

| Poisson slot | Maximum initial abs(w) for n > 0 | Maximum initial abs(u) for n > 0 | Kinetic energy after one step |
| --- | ---: | ---: | ---: |
| 1 (original) | 2.499 × 10⁻¹³ | 0 | 3.76 × 10⁻³⁸ |
| in (diagnostic build) | 2.499 × 10⁻¹³ | 3.843 × 10⁻¹⁴ | 1.22 × 10⁻²³ |

The original perturbation is almost entirely lost when the vorticity constraint is imposed. For reproducible wave dynamics, the regression inputs apply explicit perturbations to the initial fields and evolve with the original executables. The diagnostic builds are excluded from the reference set.

## Model 303 omits a field factor in two neoclassical matrix entries

**Reproducer.** Build Model 303 with five Fourier slots, eight planes and one period. Copy the [wave restart](tests/data/trajectories/wave_303/initial.h5) to `jorek_restart.h5` and run the [constant friction input](tests/data/trajectories/upstream/neo303.input) on three ranks. It takes eight steps of length 200. Use a fresh copy of the restart for each run.

In the [poloidal](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model303/mod_elt_matrix_fft.f90#L865-L871) and [parallel](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model303/mod_elt_matrix_fft.f90#L1009-L1014) momentum residuals the velocity term is proportional to `-r0*Vpar0*Btheta2`. The denominators are respectively `(Btheta2+epsil)**2` and `Btheta2+epsil`, with `epsil=1e-3`. Differentiating these expressions with respect to parallel velocity gives an additional multiplier `Btheta2/(Btheta2+epsil)` on the neoclassical contributions to [amat_27](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model303/mod_elt_matrix_fft.f90#L1327-L1331) and [amat_77](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model303/mod_elt_matrix_fft.f90#L1800-L1802). The difference is largest near the axis.

On 25 element/rank samples from the first step, the largest absolute discrepancy in the local right-hand side was below 9 × 10⁻¹⁶. For vertices (73, 81, 82, 74) on rank 2, local matrix entry (146, 171) in one-based indexing was 3.34597027. Differentiating the weak form gave 1.30312793.

The table compares three separate JOREK builds with the same JOREX trajectory. Errors are the largest relative differences over the eight steps and all resolved modes. The field comparison uses a volume-weighted norm and preserves the mode phase.

| Multiplier applied to | Magnetic energy | Kinetic energy | Magnetic field |
| --- | ---: | ---: | ---: |
| Neither entry, original source | 7.58% | 6.70% | 6.01% |
| Only the friction contribution to (2,7) | 0.160% | 0.000899% | 0.112% |
| Friction contributions to both entries | 0.00137% | 0.000527% | 0.00181% |

## Model 401 accumulates the previous neoclassical velocity coupling

**Reproducer.** Use the same spectrum and rank count with Model 401. Copy [this restart](tests/data/trajectories/upstream/neo401.h5) to `jorek_restart.h5`, place [neo.dat](tests/data/trajectories/neo_710/neo.dat) beside it and run the [tabulated friction input](tests/data/trajectories/upstream/neo401.input) for eight steps of length 80. This restart uses a 51 by 16 initial equilibrium grid.

The [local matrix is cleared](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model401/mod_elt_matrix_fft.f90#L194-L195) before the nested element integration loops. The only [assignment to amat(7,2)](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model401/mod_elt_matrix_fft.f90#L1763-L1765) subtracts a contribution from the previous value. This carries a coupling between parallel momentum and stream function from one basis pair into the next.

On 25 element/rank samples, the largest absolute discrepancy in the local right-hand side was below 6 × 10⁻¹⁶. For vertices (44, 52, 53, 45) on rank 1, local matrix entry (511, 366) was −516.855048. The independently differentiated value was +0.868066.

For a controlled test, replacing just the right-hand `amat(7,2)` in this assignment with `0.d0` gave the following maximum relative differences over the trajectory, using the same definitions as for Model 303.

| JOREK build | Magnetic energy | Kinetic energy | Magnetic field | Parallel velocity |
| --- | ---: | ---: | ---: | ---: |
| Original source | 60.6% | 77.7% | 79.0% | 72.4% |
| Reset (7,2) for each contribution | 0.00183% | 0.000705% | 0.00161% | 3.88 × 10⁻⁸% |

These two investigations used diagnostic builds in separate directories. Neither changes the pinned source or supplies the reference data for regression tests.

### Timestep refinement with the original executables

For each of the two preceding inputs, change only `tstep_n` and `nstep_n` so that the total time interval is 8. Start each run from the same supplied fields and compare every step with a free-running JOREX solve. No source changes were used for this check.

| Step size | Steps | Model 303 field error | Model 401 field error | Model 401 parallel velocity error |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 2 | 0.0298% | 0.708% | 9.73% |
| 1 | 8 | 0.0139% | 0.449% | 2.85% |
| 0.25 | 32 | 0.00354% | 0.126% | 0.728% |

The decreasing errors at a fixed end time agree with the element checks. The discrepancy enters the implicit matrix and becomes less important as the timestep decreases. Checking magnetic energy alone would miss the Model 401 velocity error. For the coarsest step the magnetic energy difference was only 0.0375%.

## Two rotation controls are absent from the model namelists

These runs used five Fourier slots and eight planes. Start each one from a fresh copy of the listed file named `jorek_restart.h5`.

| Model | Input and files | Result from the original executable |
| --- | --- | --- |
| 401, one period, three ranks | [Angular velocity input](tests/data/trajectories/upstream/angular401.input), [restart](tests/data/trajectories/exchange_401/initial.h5) | Cannot match namelist object name `normalized_velocity_profile` |
| 710, two periods, one rank | [Tabulated rotation input](tests/data/trajectories/upstream/rotation710.input), [restart and density, temperature and FF′ tables](tests/data/trajectories/nonlinear_710), [rot.dat](tests/data/trajectories/rotation_401/rot.dat) | Cannot match namelist object name `rot_file` |

The [401 velocity source](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model401/mod_elt_matrix_fft.f90#L1075-L1081) branches on the missing flag. The [710 source](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model710/mod_sources.f90#L119-L141) interpolates the rotation table when supplied. Adding the single missing name after `V_coef` to the [401 namelist](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model401/initialise_parameters.f90#L107) or [710 namelist](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model710/initialise_parameters.f90#L62) allowed both steps to complete. The maximum relative magnetic-field differences from JOREX were 5.18 × 10⁻⁸ and 2.41 × 10⁻⁸, respectively. The unmodified executables supplied the separate normalized 401 and analytic 710 rotation regressions.

## Mixed derivative of the initial parallel flow in angular-frequency mode

Use [this input](tests/data/trajectories/upstream/angular303.input) with the five-slot, eight-plane, one-period Model 303 build and three ranks. Read the axisymmetric fourth degree of freedom of `Vpar` in the numbered step-zero output. For `normalized_velocity_profile=.false.` the initial parallel velocity coefficient is 2π R² Ω / F₀. For element coordinates s and t the mixed derivative of R² is 2(Rₛ Rₜ + R Rₛₜ).

[Model 303](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model303/initial_conditions.f90#L115-L143) uses Rₛ² in place of Rₛ Rₜ. [Model 401](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model401/initial_conditions.f90#L139) contains the same expression. The numerical check here is for Model 303.

On the exact JOREK mesh and flux coefficients, changing only `x(1,2,1)**2` to the product of `x(1,2,1)` and `x(1,3,1)` at line 125 reduced the maximum absolute discrepancy in the mixed derivative from 4.29 × 10⁻⁸ to 8.49 × 10⁻¹⁴. Values and first derivatives stayed unchanged. The case is axisymmetric in the coordinates and has no X-point, so this check does not exercise terms depending explicitly on vertical position.

## Loss of contour accuracy near the corners of a coarse rectangular mesh

In the last file of [rectangle_199](tests/data/trajectories/rectangle_199/input) (step 6, 10 × 10 cells), run the matching Model 199 `jorek2_postproc` on one process. Use `namelist input`, `jorek-units`, `set surfaces 51`, then `qprofile` and `fluxsurface 0.98` inside `for step 6 do` and `done`.

The reported signed safety factor at normalized flux 0.98 is −5.76154395. Evaluating the original bicubic flux at the 180 points written by `fluxsurface` gives a maximum deviation from the requested level of 0.00519324, near (R, Z) = (10.900781, 1.0807896). The RMS deviation is 0.00096328. At that corner the contour passes well inside the requested surface. [find_flux_surfaces](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/diagnostics/find_flux_surfaces.f90) constructs individual contour pieces. [determine_q_profile](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/diagnostics/determine_q_profile.f90#L50-L110) integrates along their cubic interpolants.

Solving for the level directly on radial rays gives −5.92092154 at 128 angles and −5.92091684 at 2,048. An independent integral on those same contours, the finite difference of toroidal flux divided by −2π, agrees within 2 × 10⁻¹⁰ at 2,048 angles. The 2.77% difference concerns the diagnostic on this coarse grid. Through normalized flux 0.96 the two q profiles agree within 0.1%. The trajectory files retain the original postprocessor output.

## Field-line integration step near the Model 710 limiter

On [nonlinear_710](tests/data/trajectories/nonlinear_710/input) step 4 and [kink_long](tests/data/trajectories/kink_long/input) step 30, use the five-slot, eight-plane, two-period Model 710 postprocessor. Request `expressions Psi_N rho T`, `mark_coords 1` and `average` with 51 surfaces. With the default `deltaphi=0.3`, `nsmallsteps=3` and upper limit 0.999, [trace_fieldlines](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/diagnostics/new_diag/mod_straight_field_line.f90#L429-L466) aborts the average at `find_RZ (2)`. The process can still exit successfully, so check the output file.

Reducing the upper limit to 0.98 succeeds for both states. To keep 0.999, use `set deltaphi 0.035`, `set nsmallsteps 6` and `set nmaxsteps 14000`. The latter allows a full turn with the finer step. These controls isolate a tracing-resolution limitation. Both original trajectories and the separate `qprofile` command complete.

## The Newton loop checks the original linear residual and skips the check with one iteration

[mod_newton_solver.f90, lines 58–115](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/solvers/mod_newton_solver.f90#L58-L115) computes `rhs_vec - a_mat * deln` before each solve. It reassembles a different matrix, `a_matk`, for later corrections and discards the new load vector, `dum_vec`. The [matrix assignment](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/datatypes/mod_sparse_matrix.f90#L96-L150) copies the data. A small reported residual therefore measures a solution of the original linear system. It gives no bound on the force imbalance at the updated state.

The limit check is inside the branch for iterations greater than one. With `maxNewton=1` the loop ends after the predictor, leaving the inner solver's success flag and tolerance in place. JOREK writes a restart without checking the new residual. With `maxNewton=2` it checks the same predictor and can reject it.

To reproduce, build Model 199 with five Fourier slots, eight planes and one period. Copy [the tearing restart and five profile tables](tests/data/trajectories/tearing_199/) to a clean directory for each run, name the HDF5 file `jorek_restart.h5` and use three ranks. Feed [limit one](tests/data/trajectories/upstream/newton_limit_1.input), [limit two](tests/data/trajectories/upstream/newton_limit_2.input) or [the default of twenty](tests/data/trajectories/newton_199/input) on standard input. All three request four steps of length 100 with relative tolerance 10⁻⁸.

| Limit | Outcome on the third step (restart index 4) |
| --- | --- |
| 1 | No residual check. All four steps were written. |
| 2 | Aborted with a relative residual of 1.83856 × 10⁻⁸ after the predictor. |
| 20 | Two corrections gave 9.26595 × 10⁻¹². All four steps were written. |

At the last step, the largest relative change in a harmonic energy compared with the same input with `use_newton=.false.` was 1.39 × 10⁻⁵ for limit one and 8.75 × 10⁻⁷ for limit twenty. A check after each correction, with solver tolerances and scratch state restored on every return path, would make the limit consistent. A nonlinear convergence test would additionally need to evaluate the time-discrete residual at the trial state.

## Default analytic density divides by zero and a failed factorization can reach GMRES

Use Model 199 with five Fourier coefficients, eight planes, one period and three MPI ranks. Use the [JET case](tests/data/trajectories/eqdsk_199/) as the working directory, copy `initial.h5` to `jorek_restart.h5` and run once per clean directory.

* [The failing input](tests/data/trajectories/upstream/zero_density_width.input) sets both density endpoints to 1. It omits the density taper. MUMPS returned `INFO(1)=-9` during factorization, followed by `-3` on solves. GMRES ran for 200 iterations with NaN residuals. The same failure occurred at time steps 0.01, 1, 10, 50 and 100. An isolated build with greater MUMPS workspace returned `-10` instead. Changing the ordering did not resolve it.
* [The passing input](tests/data/trajectories/eqdsk_199/input) adds only `rho_coef(4)=1.`. It completed six steps on the unmodified binary. Setting only the taper location, or changing only the temperature or FF′ coefficients, did not help.

[The preset](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/preset_parameters.f90#L550) initializes the taper width to zero. [The density routine](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/density.f90#L44-L70) divides by that width and its powers even when the polynomial amplitude vanishes. Returning the constant directly or validating the width would avoid this case. Independently, [mumps_factorize](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/solvers/mod_mumps.f90#L112-L137) returns after calling DMUMPS without propagating its failure. Rejecting the step there would preserve the actionable error.

## The GEQDSK converter can generate negative pressure and temperature

Build [eqdsk2jorek](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/communication/eqdsk2jorek.f90#L533-L556) with double-precision Dierckx. In a fresh directory put `&eqdsk2jorek_params tokamak_name='JET' /` in `eqdsk2jorek.nml` and supply [the bundled JET file](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/namelist/model333/eqdsk_jet.dat) on standard input.

The edge pressure is 3.9163 × 10⁻⁸ Pa, well below the converter's default `pres_bnd=10` Pa. The negative edge slope gives a negative tanh width. All 128 extrapolated temperatures were negative and the last pressure was −9.99999992 Pa. Setting `pres_bnd=1.e-8` Pa produced nonnegative values throughout. The converter could reject incompatible endpoint pressure and slope or require a choice of extrapolation before writing tables.

## Reading the bundled MAST and ITER equilibria

**MAST record packing.** Feeding [eqdsk_mast.dat](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/namelist/model333/eqdsk_mast.dat) to the same converter fails with “Bad integer for item 1” [at the boundary count](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/communication/eqdsk2jorek.f90#L124-L146). This file restarts the five-number format after each 129-point row of the flux grid. The Fortran read treats the short final record in each row as a full one, so the count read reaches floating-point samples. Packing the same 16,641 fluxes continuously in groups of five and likewise repacking the boundary and limiter arrays allowed conversion. The counts were 287 and 1. The conversion used `tokamak_name='USER_DEFINED', r0_in=0.9, a0_in=0.6, ellip_in=1.5, smth=0.001`. There is also a disagreement in the repeated header fluxes. The second pair (axis 0.078711, boundary 0.012601) matches the flux at the stated axis.

**ITER input consistency.** These are properties of [the bundled DINA example](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/namelist/model303/ITER_dome/eqdsk.dat). With `tokamak_name='ITER'`, default smoothing gave Dierckx status 1 at the converter's knot limit. Setting `smth=0.001` allowed conversion. The file's tabulated gradients and values also disagree. Trapezoidal integration of p′ over the dimensional flux from the last pressure sample inward gives 625,083 Pa on axis. The file supplies 365,466 Pa. Integrating 2FF′ gives an axis F of 34.56 T m versus the tabulated 32.99 T m. Check the intended profiles before interpreting this equilibrium.

On a 17 × 32 grid with a fixed wall at normalized flux 0.98, solving for balance with the supplied pressure and FF′ gave 90.41% of the original core flux span. Using profiles integrated from the derivatives gave 100.27%. Both solves converged. This comparison diagnoses inconsistent physical inputs and is independent of the converter's spline workspace.

## Magnetic drive controls differ across the model namelists

**Model 199.** [The namelist](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model199/initialise_parameters.f90#L96-L98) accepts the RMP switch and both profile files. [The boundary assembly](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model199/mod_boundary_conditions.f90) has no matching drive. Start from [tearing_199](tests/data/trajectories/tearing_199), set a single block of three steps of length 100, copy the eight-row magnetic profiles and RMP settings from [rmp_401](tests/data/trajectories/rmp_401), and set the start time file to 0. The log showed the active switch and nonzero profiles. Every field coefficient at all three updates was unchanged from the drive-off control.

**Models 303 and 401.** The [presets](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/preset_parameters.f90#L742-L746) copy slots 2 and 3 into the spectrum before reading user input. Setting `RMP_har_cos=4, RMP_har_sin=5` left the drive on slots 2 and 3. For Model 303, take [rmp_second_303](tests/data/trajectories/rmp_second_303) and replace the explicit spectrum line with those two scalar assignments. The result is identical to removing the line, while the explicit spectrum changes the final perturbed flux coefficients by 140% in relative L². For [rmp_401](tests/data/trajectories/rmp_401), adding the scalar settings similarly changed no field at any of 14 steps. [Model 303 exposes the arrays](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model303/initialise_parameters.f90#L119-L120). [Model 401 exposes only the scalars](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model401/initialise_parameters.f90#L128-L130).

**Model 710.** Feeding [rmp_710/input](tests/data/trajectories/rmp_710/input) to the stock executable stops at `Cannot match namelist object name rmp_on`. The [boundary implementation](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model710/mod_boundary_conditions.f90#L307-L408) is present. Exposing the seven inputs from [Model 303 lines 107–109](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model303/initialise_parameters.f90#L107-L109) in the [Model 710 namelist](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model710/initialise_parameters.f90#L109-L114) allowed the 14-step comparison. Only that reference requires this edit. The boundary implementation prescribes A₃ and its tangent on the driven pair and leaves Aᵣ, Aᶻ and the other A₃ derivatives free there.

## The RMP ramp depends on the first cosine value

[Model 303](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model303/mod_boundary_conditions.f90#L124-L136) and [Model 401](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model401/mod_boundary_conditions.f90#L124-L136) test the previous first cosine coefficient at the first wall node against its target. While it passes, the code adds the time step multiplied by a shifted sigmoid rate with a small offset. The same increment factor drives the entire spectrum. This makes the outcome sensitive to step size, starting time and the phase at a single node.

Use [rmp_303](tests/data/trajectories/rmp_303) with [the wave restart](tests/data/trajectories/wave_303/initial.h5), three ranks, `dt=100`, growth rate 0.015 and ramp time 800. Divide the first sine coefficient at zero-based node 80 by the first flux in `rmp_sin.dat`.

- With the supplied data this ratio was 0.991304 at time 800 and 1.003409 at time 1000. It stayed there through time 1400.
- Keep only the first eight rows in each file and remove the spectrum line. With `RMP_start_time.dat` set to 300 the ratio reached −0.009794 at time 300, before the first forward step starting at the requested time.
- With the same single pair, restore time 0 and zero all three columns of the cosine file. The sine ratio reached 0.0001 on the first step and stayed there for the next 13. A small nonzero wall residual in the cosine channel is enough to stop the drive.

A normalized ramp evaluated at both step endpoints would bound the applied change and allow sine-only perturbations.

## The first nonzero safety-factor sample is skipped in the bootstrap tables

For a limiter, [the bootstrap routine](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/mod_bootstrap_functions.f90#L712-L734) samples 30 surfaces starting at `bootstrap_psin_cutoff/30`. [The safety-factor diagnostic](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/diagnostics/determine_q_profile.f90#L43-L48) zeros the output and starts its loop at 2. When [the bootstrap routine inserts the axis](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/mod_bootstrap_functions.f90#L926-L941), it duplicates this zero. The first two knots therefore have zero q. Both collisionalities depend on |q|.

Reproduce with [bootstrap_303](tests/data/trajectories/bootstrap_303) and [its control](tests/data/trajectories/nobootstrap_303) on three ranks. Print `psi_knots, q_knots, B_knots, ft_knots` immediately after the three spline calls. The first pairs are (0, 0), (0.032, 0) and (0.064, −1.75877). In an isolated build changing the first index to 1 for this diagnostic gave −1.72963 at 0.032. Integrating on polar rays confirmed that value. A general fix should still handle callers whose first point represents the singular axis.

At step six define the current response as the signed n=0 current coefficients in the enabled run minus the coefficients of the matched control. The relative change is the L² norm of the difference between responses divided by the norm of the stock response.

| central_density | Stock response norm | Relative change from including surface 1 |
| ---: | ---: | ---: |
| 0.0002 | 4.226e-4 | 1.56% |
| 0.009 | 3.158e-6 | 99.29% |

The second run changes only the density unit in both inputs. Its relative change is large because the absolute bootstrap response is small. `bootstrap_303/bootstrap.npz` retains the original knot values at all six assemblies. Adding the diagnostic writes left every evolved coefficient unchanged.

## Limiter bootstrap radius can switch between three estimates

[The limiter branch](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/mod_bootstrap_functions.f90#L266-L287) looks for a midplane intersection at the boundary flux, then at 99% of the flux span, then uses `amin`. The first two estimates are distances from the magnetic axis, while `amin` is a geometric input radius. The result enters both collisionalities to the power −3/2.

Replay [bootstrap_401](tests/data/trajectories/bootstrap_401) and print `minRad` after `bootstrap_find_minRad`. The six assemblies used 1.000000, 1.000000, 0.982553, 0.974974, 0.982573 and 1.000000. For this circular case the analytic outboard radius `R_geo + sqrt(amin**2 - (Z_axis - Z_geo)**2) - R_axis` remained between 0.982553 and 0.982584. The wall is stationary. Logging the values alone reproduced the stock fields.

Using the same inputs in a scratch build with the analytic radius gave [bootstrap_circle_401](tests/data/trajectories/bootstrap_circle_401). The JOREX current response differed by 4.68% from stock and 0.00089% from the circular control. At the first step, passing the stock fallback radius to the local source calculation reduced its relative error from 1.11% to 0.00138%. A direct intersection with the actual limiter curve would give a consistent definition for noncircular grids.

## Bootstrap switches in Models 199 and 710

**Model 199.** [The namelist](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model199/initialise_parameters.f90#L26-L27) accepts `bootstrap=.true., bootstrap_psin_cutoff=.96`. The model's element equations do not use the bootstrap source. On [tearing_199](tests/data/trajectories/tearing_199) with a single block of three updates of length 100, enabling the switch changed no field coefficient at any saved step. This is a missing capability in that model.

**Model 710.** [The namelist](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model710/initialise_parameters.f90#L65-L74) omits both controls. Exposing them uncovers a separate problem. In [the source assembly](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model710/mod_elt_matrix_fft.f90#L605-L699) the local `psi_norm` is passed into both bootstrap calls before assignment at that quadrature point. The neoclassical branch can set it afterwards.

To isolate this, add `bootstrap, bootstrap_psin_cutoff,` to the namelist in a scratch build. Run [bootstrap_710](tests/data/trajectories/bootstrap_710) and [nobootstrap_710](tests/data/trajectories/nobootstrap_710) with one rank. Then assign `psi_norm = get_psi_n(psi_axisym(ms,mt), Z)` immediately inside the bootstrap branch at line 637, rebuild and repeat. With this compiler the change between the two A₃ responses was 75.34% of the norm of the initialized response. The peak absolute A₃ changes from the drive-off state were 5.26e-6 and 6.87e-6. The value before assignment is undefined and may vary by compiler. Only the result with initialized flux is used as a numerical reference.

## The 3D VTK writer indexes the absent parallel velocity

**Reproducer.** Rebuild `diagnostics/jorek2vtk_3d.f90` with GNU Fortran `-fcheck=bounds`. Use the final `tear_long` or `kink_long` file as `jorek_restart.h5` beside the matching `input`. Set `&vtk_params nsub=3, n_toroidal=12, periodic=.true. /` in `vtk.nml` and run `jorek2vtk_3d < input`. Both models stop at [line 256](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/diagnostics/jorek2vtk_3d.f90#L251-L256) with index 0 below the lower bound of 1 in dimension 2 of `scalars`. The same build for `wave_303` completes.

`var_Vpar` is 0 for Models 199 and 710. The code sets the interpolated value to zero when `with_Vpar` is false, then unconditionally uses the absent variable as a column index. [Line 280](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/diagnostics/jorek2vtk_3d.f90#L276-L284) reads that column again. Unchecked output included nonfinite velocities for the full-MHD run. Guard both references and store the parallel velocity in an explicit output slot with a zero default.

## The 3D VTK writer assumes reduced MHD

`jorek2vtk_3d` uses a fixed [seven-scalar layout](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/diagnostics/jorek2vtk_3d.f90#L79-L106). It [interpolates the stream function](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/diagnostics/jorek2vtk_3d.f90#L219-L259) and assumes `F0/R` in the tokamak vector formulas. Model 710 has `var_u=0`, three velocity components and three components of vector potential. Model 401 has two temperatures.

For the preceding `kink_long` case without bounds checks, at the centre of the first element at zero toroidal angle, the exported magnetic field was (0.00390465, −0.00950968, 0.98997575). Evaluating the full curl and equilibrium F profile gives (0.00384065, −0.00954507, 0.99462866). The relative L² difference over element centres on the 12 planes was 0.00252. The separate 2D `jorek2vtk` utility evaluates the full-MHD components correctly on the tested planes. Reuse that model-dependent calculation or reject models outside the supported set.

## The alternate 3D coordinates reverse the toroidal vector

**Reproducer.** Use the bounds-checked `wave_303` case above. Repeat with `RphiZ_coords=.true.`. At φ = 0 the [position map](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/diagnostics/jorek2vtk_3d.f90#L192-L203) changes from (R cos φ, Z, R sin φ) to (R cos φ, −R sin φ, Z). Its unit tangent for increasing φ changes from +z to −y. A positive toroidal field of 0.99446326 at the first element centre becomes **positive** y in the second file. The [vector rotation](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/diagnostics/jorek2vtk_3d.f90#L263-L284) should apply the same basis change to every component of both vectors. Rotating the default file by mapping (x,y,z) to (x,−z,y) is a workaround. The default file agrees with the independent magnetic field to 2.4e-8 in relative L².

## The 3D writer includes unused points and collapsed cells

On the same `wave_303` grid, [the allocation](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/diagnostics/jorek2vtk_3d.f90#L100-L126) uses the number of mesh nodes, whereas the loop samples every element. The file reports 9,504 points but uses only 12 × 9 × 80 = 8,640. The 864 trailing coordinates were all (0,0,0) in this run. This can affect automatic data ranges. The connectivity also encodes cells touching the polar axis as hexahedra with coincident vertices. Allocate and write the number of sampled points and convert collapsed faces to triangles or wedges for downstream geometric operations.

## BiCGSTAB can accept an inaccurate interior solve with a driven boundary

**Reproducer.** Build Model 303 as in the [reference guide](tests/data/trajectories/README.md#build-and-replay-jorek) with `USE_BICGSTAB=1` in `Makefile.inc`. Use the unmodified [rmp_303](tests/data/trajectories/rmp_303/input) input and the `wave_303` starting state on three MPI ranks. Compare all 14 steps with the default GMRES run. Check the log for `USE_BICGSTAB :  on`.

[The convergence test](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/solvers/mod_bicgstab.f90#L76-L91) divides the raw residual by the norm of the right-hand side. At step one the boundary contribution has norm 183.216 and the remaining load has norm 0.45048. The initial relative residual of 6.89523e-11 passes the requested 1e-8 tolerance, so there is no BiCG update despite the log reporting one iteration. Reapplying the independently assembled operator to the saved increment gave 6.89523e-11 overall and 2.80438e-8 excluding the driven boundary rows.

Only the tolerance changed between the following BiCGSTAB runs. Errors are maxima over time relative to the default JOREK GMRES run. Compare the mean and nonzero harmonics of parallel velocity separately in L². The initial mean response is small, with a coefficient norm of 3.82e-11 at step one.

| `gmres_tol` | Mean flow | Perturbed flow | Modal energy |
| ---: | ---: | ---: | ---: |
| 1e-8 | 5.04e-3 | 1.00e-4 | 1.09e-3 |
| 1e-13 | 3.32e-3 | 4.30e-5 | 4.79e-4 |
| 1e-16 | 2.42e-8 | 4.29e-11 | 1.85e-9 |
| 1e-19 | 2.06e-8 | 3.36e-11 | 1.64e-9 |

This is a scaling problem for this test. The smaller raw tolerances serve as controls. More portable diagnostics would monitor the scaled equation and the interior equations separately. The [JOREX Krylov comparisons](tests/data/trajectories/README.md#krylov-solvers) use the same left scaling across all methods.

## Model 600 parallel pinch has the opposite sign in the implicit matrix

**Reproducer.** Use the unmodified single-temperature build, three ranks and [pinch_600](tests/data/trajectories/pinch_600/input) starting from [transport_600](tests/data/trajectories/transport_600/initial.h5). Use the same build and starting fields without the pinch for the control. The [trajectory guide](tests/data/trajectories/README.md#modular-reduced-mhd) gives the setup. These are fixed-boundary runs with no diamagnetic drift.

The [parallel RHS](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model600/mod_elt_matrix_fft.f90#L1766-L1770) contains a positive term proportional to ρ (∇ψ · ∇V∥) / |∇ψ|. With the direction frozen, the matrix for the increment should contain **minus** θ Δt times its derivative. Both the [density column](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model600/mod_elt_matrix_fft.f90#L3006-L3008) and the [velocity column](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model600/mod_elt_matrix_fft.f90#L3142-L3144) use a plus sign. The density equation itself has the expected opposing signs.

**Controlled check.** In a separate build change only the two leading `+ V_prof_pinch` signs at lines 3007 and 3143 to minus. Keep the physical RHS unchanged. The table reports the maximum relative volume L² error in parallel velocity against a free-running JOREX trajectory using the derivative of the physical force. All runs end at time 1,080.

| Pinch | Steps × Δt | Stock JOREK | Two signs changed |
| --- | ---: | ---: | ---: |
| Gaussian | 6 × 180 | 2.35e-4 | 5.36e-14 |
| Gaussian | 12 × 90 | 1.17e-4 | 2.92e-14 |
| [Signed table](tests/data/trajectories/pinch_table_600/vpinch.dat) | 6 × 180 | 1.93e-4 | 1.55e-13 |

Subtracting the control isolates the change caused by the Gaussian pinch. The final coefficient norm of the error divided by that of the change was 1.21% at Δt = 180 and 0.61% at Δt = 90. With both signs changed the error at Δt = 180 fell to 3.3e-12. The committed captures use stock JOREK.

## The Coulomb-log correction rescales the resistivity slopes twice

Run the [standalone Fortran probe](tests/data/trajectories/upstream/eta_probe.f90) against the objects of the single-temperature Model 600 build. From the JOREK build root, with `PROBE` pointing to that file, run

```bash
mpifort -I.mod "$PROBE" .obj/mod_plasma_functions.o .obj/phys_module.o .obj/constants.o -o eta_probe
./eta_probe
```

At normalized T = 3e-7 and ρ = 1.2, set `central_density=0.001`, `T_0=1e-6`, `eta=1e-6` and both resistivity switches on. The logarithms are 13.257 locally and 14.6993 at the center. The probe calls the compiled routines directly and uses centered differences with a relative step of 1e-5.

| Derivative | Returned slope | Finite difference of returned η |
| --- | ---: | ---: |
| ∂η/∂T | −25.5763254 | −25.3732052 |
| ∂η/∂ρ | −1.55581673e-7 | −1.72508358e-7 |

In [resistivity](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/mod_plasma_functions.f90#L216-L230), let a be the resistivity before the correction, L the local logarithm and C the reference logarithm. Differentiating aL/C gives (a′L + aL′)/C. The routine overwrites a with aL/C first and uses that new value in the second term. Retaining the original value and slopes until after the product rule also lets the second derivative use the original first derivative. The second derivative of η was 2.11295e8, compared with 2.01092e8 from a centered second difference of η.

The [logarithm curvature](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/mod_plasma_functions.f90#L109-L121) also loses a conversion factor. For T in code units and x = T/c in eV, differentiating a log(x) twice gives −a(dx/dT)²/x². Both branches use just one factor of dx/dT. The same probe gave −6.71118e5 from the routine and −1.66667e13 by differencing the first derivative. The exact result for this case is −1.5/T². This affects the implicit magnetic-field equations in Model 750 through the variation of ∇η.

## Very cold inputs can give negative resistivity

This is an input-domain problem. The collision formula is being evaluated outside its useful range. With `central_density=1`, `T_0=1e-6`, `T=2.08e-7` and ρ = 1, the same probe returns a positive core logarithm of 1.339, a local logarithm of −1.017 and η = −8.007e-6. The [logarithm routine](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/mod_plasma_functions.f90#L94-L125) bounds the density but allows the sign reversal.

Use the [single-temperature input](tests/data/trajectories/transport_600/input) with `central_density=1`, `tstep_n=400` and `eta_coul_log_dep=.true.`. In the exploratory restart with the wave fields, GMRES reached its 200-iteration limit at the sixth step. Disabling only the Coulomb-log dependence completed the six steps. The instability alone would not identify the cause. The direct probe demonstrates the negative coefficient independently. A diagnostic for nonpositive logarithms would help reject unsuitable inputs before evolution.

## Model 600 uses a different density factor in collisional heat exchange

The pure-plasma [Model 600 exchange](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model600/mod_elt_matrix_fft.f90#L5600-L5636) uses ν(Ti − Te) directly in the pressure equations. [Model 401](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model401/mod_elt_matrix_fft.f90#L727-L747) and [Model 750](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model750/mod_elt_matrix_fft.f90#L1366-L1389) use ρν(Ti − Te). The frequency itself already scales with density in all three. The Model 600 impurity branch includes a density multiplier even as the impurity fraction goes to zero.

**Controlled check.** Use the same initial equilibrium for Models 401 and 600 with Ti and Te, five slots, eight planes and one period. Starting from [the exchange case](tests/data/trajectories/exchange_401/input), zero all non-axisymmetric slots. Set density uniformly to 1 or 2, including zero derivatives, and set `rho_0` and `rho_1` to match. Multiply all axisymmetric Ti coefficients by 1.2 and Te by 0.8. Keep `central_density=0.009` and set `eta`, `visco`, `D_perp` and both species’ parallel and perpendicular heat conductivities to zero. Advance one step of 0.25 with and without thermalization, using three MPI ranks and the model number of each build in its initial restart.

The combined L² norm of the Ti and Te nodal response, subtracting the run without exchange, was identical at ρ = 1. At ρ = 2 the Model 401 response was 1.99967 times the Model 600 response. The maximum nodal changes were 3.50e-11 and 1.75e-11. The discrepancy affects the relaxation time even though both implementations transfer equal and opposite heat between species. The intended density normalization merits confirmation.

## Model 750 halves the radial density-advection term in the single-temperature matrix

Run [single_750](tests/data/trajectories/single_750/) with three ranks, five Fourier slots, eight planes and two periods. Disable neutrals, impurities and separate temperatures in the build. Compare with [linear_710](tests/data/trajectories/linear_710/) at the same six times. These starts have the same fields and no species-specific physics. A third run, [kink_750](tests/data/trajectories/kink_750/), enables separate temperatures and starts each species at half of the single temperature.

| Comparison with Model 710 | Maximum relative magnetic-energy difference | Maximum relative kinetic-energy difference |
| --- | ---: | ---: |
| Model 750, single temperature | 9.00e-4 | 1.473 |
| Model 750, Ti = Te | 7.16e-9 | 4.58e-9 |
| Model 750, single temperature with the one-line change below | 4.45e-16 | 0 |

The largest kinetic difference was at step two in the second nonzero mode. The [radial velocity column](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model750/mod_elt_matrix_fft.f90#L4158-L4166) uses `-Te0 * UgradRho_UR`. The [temperature residual](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model750/mod_elt_matrix_fft.f90#L1989-L1994) and vertical velocity column both use T0. In this layout [Te0 is T0/2](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model750/mod_elt_matrix_fft.f90#L1138-L1155).

The controlled build changed only `Te0` to `T0` in that term on line 4159. The stored Model 750 references use the unmodified executable. JOREX uses the residual derivative by default for this layout. `--linearization jorek` selects the original column.

## Magnetic hyperdiffusion has the opposite sign in Model 750

From the [shared initial state](tests/data/trajectories/exchange_750/initial.h5), run the [zero](tests/data/trajectories/control_750/input), [positive](tests/data/trajectories/positive_750/input) and [negative](tests/data/trajectories/negative_750/input) controls. Only `eta_num` changes. The two-temperature Model 750 executable used the same resolution and MPI configuration as above.

| `eta_num` | Change in n = 2 magnetic energy at step one | Change at step six |
| ---: | ---: | ---: |
| +1e-10 | +0.00401% | +0.2983% |
| −1e-10 | −0.00295% | −0.1562% |

These are changes relative to the zero control at the corresponding step. The sign follows from [the Model 750 force](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model750/mod_elt_matrix_fft.f90#L1752-L1786) and the AR, AZ and A3 matrix terms at lines 2833, 2908 and 2985. With a positive coefficient the weak form adds +η_num ∫(Δv)(ΔA) to the right hand side. Testing with v = A gives a nonnegative contribution. [Model 710](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model710/mod_elt_matrix_fft.f90#L1415-L1450) subtracts this term. The velocity, density and temperature hyperdiffusion terms in Model 750 also use the negative sign. Changing the six magnetic signs together would restore the dissipative convention for positive inputs.

## Model 750 freezes parallel heat conductivity and species exchange in its implicit solve

This is a linearization difference. The intended degree of implicitness needs confirmation. With separate temperatures, [the derivatives of the temperature corrections](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model750/mod_elt_matrix_fft.f90#L1046-L1071) are zero even for positive temperatures. [The conductivity routine](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/mod_plasma_functions.f90#L296-L315) multiplies its derivative by those zeros. [The heat transfer](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model750/mod_elt_matrix_fft.f90#L1379-L1389) also explicitly sets its derivatives to zero.

In [conductivity_750](tests/data/trajectories/conductivity_750/input), the maximum relative kinetic-energy difference over six steps was 0.832% using a differentiated conductivity. Using the frozen coefficient reduced it below 2e-12. In a diagnostic build, sampling the first assembly at 376 points showed the differences in the Ti and Te diagonal columns of the poloidal and test-function toroidal terms. The force values agreed. The two choices can be compared in JOREX with `--linearization residual` and `--linearization jorek`.

## IMAS exporter negates the reduced-MHD electrostatic potential

In [mod_jorek2IMAS.f90](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/communication/IMAS/mod_jorek2IMAS.f90#L166), the reduced-MHD exporter sets `fact_phi = -1.d0 / sqrt_mu0_rho0 * F0`, attributing the minus sign to the COCOS toroidal-angle reversal. However, the electrostatic potential $\Phi$ is a physical scalar: reversing $\phi$ reverses both $B_\phi$ and the orientation of $\nabla u \times \mathbf{e}_\phi$, leaving $\mathbf{E}_{\rm es} = -\mathbf{v}\times\mathbf{B} = -(F_0/\tau)\nabla u = -\nabla\Phi$ unchanged. Thus $\Phi = +(F_0/\tau) u$. Negating it reverses $E_r$ and the $\mathbf{E}\times\mathbf{B}$ drift for any external IMAS consumer. JOREX exports `+F0 * u / t_norm` and records `phi_potential_sign="physical"` in `code.parameters`.

## ASDEX MGI branch mixes neon mass, molecular count and an inverted exponent

In [mod_neutral_source.f90](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/mod_neutral_source.f90#L123-L144), the `ASDEX_MGI` branch hardcodes `mnum = 20.2` (neon) even for deuterium, omits the diatomic factor of two that `JET_MGI` applies on line 117 (`P V / (k_B T)` rather than `2 P V / (k_B T)`, delivering half the physical D₂ atom count), and evaluates the post-opening factor as `exp(-dt_open / (2 * gam))` instead of `exp(-dt_open * gam / 2)`. The inverted exponent has dimensions of $\mathrm{s}^2$, produces an upward jump at $t = \Delta t_{\rm open}$, and makes the uncapped time integral exceed the reservoir inventory by up to about 100% depending on $\gamma\,\Delta t_{\rm open}$ (for example, ~97% excess for the test valve `area=0.0177 m²`, `volume=9.75e-4 m³`, or ~30% for a 0.7 cm radius, 80 cm³ valve). JOREX's `asdex_rate` reproduces the pinned Fortran formula verbatim for parity and caps `Gas.evolve` at the matching `P V / (k_B T)` inventory.
