# JOREX feature coverage and roadmap

The reference is [JOREK revision 638fdb26](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b). A check means a working implementation for the stated scope. Open items include the boundaries of that scope. The [trajectory guide](tests/data/trajectories/README.md) explains the comparisons, tolerances and reproduction steps. [Upstream observations and reproducers](UPSTREAM_JOREK_ISSUES.md) are separate.

## P0 · Generality and startup

- [x] **Fourier spectrum.** Models 199, 303, 401, 600, 710 and 750 use packed real harmonics, FFT synthesis and analysis, toroidal derivatives, configurable planes and periodicity. Energy, field comparisons and positivity checks handle multiple sine and cosine pairs. The reference cases exercise one, three and five coefficients, including physical modes 0, 2 and 4.
- [x] **Mesh connectivity.** Assemble unrefined cubic Bézier quadrilaterals using their global index map. Locate the magnetic axis and exterior limiter edges independently of radial node ordering. Generate rectangular, shaped polar, square–polar and closed flux-aligned grids.
- [x] **Sparse solves.** Assemble BSR blocks on device or host. Use radial bands when available. For a general sparse graph, compare the native and reverse Cuthill–McKee bandwidths and factor the narrower block bands in JAX. For wider graphs, optionally order by nested dissection and eliminate sparse fronts in batches. Support default, user-specified and weighted overlapping mode families, restarted GMRES, FGMRES, BiCGSTAB and a coupled direct LU solve. Factor reuse and compensated iterative refinement are optional.
- [x] **Fixed-boundary equilibrium.** Solve Grad–Shafranov by Picard or moving-axis Newton iteration. The CPU setup uses SciPy. The differentiable JAX solve supports profile-scale sensitivities. Project fields and seed individual harmonics by field, optionally randomizing phases.
- [x] **EQDSK.** Read G-EQDSK flux grids, contours and profiles. Trace a closed core, re-solve for force balance and initialize evolution. Users can choose the measured pressure or reconstruct profiles from the supplied derivatives. Check consistency before interpreting a reconstructed equilibrium.
- [x] **Namelists and profiles.** Read the supported subset of `&in1`, scalar or multi-block time schedules, solver options and numerical profiles. Evaluate analytic profiles and tables for density, total or species temperature, FF′, ion and electron diffusivity, rotation and neoclassical terms. See `RunConfiguration.ignored_keys` for unused names.
- [x] **Model 710 references.** Replaced the affected MPI fixtures with single-rank JOREK captures and removed `two_rank`, the archived CLI presets and the rank-dependent current drive. Every row uses the same flux normalization. Explicit rounding protects small perturbations.
- [x] **Diverted topology.** [Analytic single- and double-null grids](docs/diverted.md) include the closed core, open field lines, private flux, wall extensions and labeled wall, dome and target edges. The active saddle sets the flux normalization. Compact restart and field-line diagnostics retain region labels. Arbitrary diverted EQDSK reconstruction remains open. See P1 for target conditions.
- [x] **Sparse scalability.** [Restricted additive Schwarz](docs/subdomains.md) bounds the size of local solves and caches only the owned inverse rows. Evaluated on Model 710 meshes with 4,096 and 9,216 elements and checked against a JOREK Gear step. Convergence depends on patch size and timestep. The [nested dissection benchmark](tests/data/trajectories/README.md#sparse-lu) remains available for comparison.
- [x] **Configuration coverage.** Support [sparse physical modes and tabulated polar grids](docs/startup.md), grid-only namelists, modular temperature layouts, Model 600 species heating, and [external F and reduced potential profiles](tests/data/trajectories/PROFILES.md). Sparse and diverted states use compact output. Unsupported active profile tables raise an error.

## P1 · Tokamak physics and boundaries

| Model | Evolving fields and constraints | Features exercised |
| --- | --- | --- |
| 199 | ψ, u, j, ω, ρ, T | Nonlinear tearing, current drive, transport, Ohmic heating, linear evolution, hyperdiffusion and variable-step Gear |
| 303 | 199 plus parallel velocity | Pressure waves, parallel momentum, toroidal rotation, diamagnetic terms, neoclassical friction and Taylor–Galerkin stabilization |
| 401 | 303 with separate Ti and Te | Ion–electron heat exchange, separate conduction and heating, drift, rotation and stabilization |
| 600 | ψ, u, j, ω, ρ, T or Ti and Te, parallel velocity, optional ρₙ | Conservative momentum, local Coulomb logarithm, pinch, viscous heating, collisional exchange, diffusive neutrals, fixed impurity radiation and prescribed runaway moments |
| 710 | A₃, Aᵣ, Aᶻ, uᵣ, uᶻ, uφ, ρ, T | Linear kink and nonlinear evolution, anisotropic transport, thermal coefficients, current drive, induction switches, ion drift, rotation, neoclassical friction and hyperdiffusion |
| 750 | A₃, Aᵣ, Aᶻ, uᵣ, uᶻ, uφ, ρ, T or Ti and Te, optional ρₙ | Pure plasma or diffusive hydrogenic neutrals, species pressure, anisotropic conduction, heat transfer, ionization, recombination, radiation cooling, temperature-dependent resistivity and viscosity, ion drift and fourth-order diffusion |

- [x] Compose the reduced models with `ReducedMHD`, `ParallelFlow` and `TwoTemperature`. Control the full-MHD induction terms with `eta_araz_on`, `eta_araz_simple`, `eta_araz_const` and `tau_ic_araz_on`.
- [x] Evolve separate ion and electron temperatures and diffusive hydrogenic neutrals (ionization, recombination, line/bremsstrahlung/background radiative cooling and anisotropic neutral diffusion) in [full MHD](tests/data/trajectories/README.md#modular-full-mhd). Check signed species and neutral responses, magnetic growth and continuation through JOREK.
- [x] Couple [stationary diffusive deuterium](docs/neutral600.md) to Model 600 in both temperature layouts. Verify particle transfer and ionization energy against three-step JOREK controls.
- [x] Apply [fixed impurity cooling](docs/impurities.md) in Model 600 with OPEN-ADAS ADF11 tables or the analytic argon fit. Compare carbon and argon against matched controls. Atomic tables are supplied separately.
- [x] Couple [prescribed runaway pressure and current](docs/runaways.md) to Model 600. Compare both temperature layouts. With local Coulomb-log corrections the weak second harmonic differs by up to 0.47%.
- [ ] Evolve impurity transport in Models 600 and 750 and enable the corresponding Model 750 ADAS radiation. Evolve runaway particles or a runaway fluid. The pinned 750 equations have no active runaway coupling.
- [ ] Connect [kinetic charge exchange](docs/charge_exchange.md) to particle tracking and projection onto Model 600 fields. Hydrogenic CCD rates, individual events and feedback weights have Fortran checks. The Model 600 solver accepts projected momentum and energy fields. Neither pinned modular fluid model has a fluid charge-exchange term.
- [x] Calculate Sauter bootstrap current in Models 303, 401 and 710 for singly charged plasmas, with the surface-dependent trapped fraction and the equilibrium contribution subtracted. Verify the signed current or magnetic-potential response against matched controls. Model 710 needs the upstream changes described in the [reference guide](tests/data/trajectories/README.md#bootstrap-current-and-controls).
- [x] Add Gaussian and tabulated inward pinch, cylindrical viscous stress, viscous heating and temperature limits in the pure-plasma [Model 600](tests/data/trajectories/README.md#modular-reduced-mhd) builds.
- [x] Prescribe [external poloidal fields](docs/startup.md#external-poloidal-fields) on a fixed limiter through polar wall tables, a rectangular vertical field or flux and gradient data. Compare both independent startup and shared-restart evolution against JOREK in `poloidal_199`.
- [x] Apply [cold-edge transport limits](docs/transport-cutoffs.md) and the Model 600 confined-current mask. Compare the signed density, temperature, current and flux responses to six-step JOREK limiter controls.
- [x] Match [viscosity and hyperdiffusion profiles](docs/viscosity.md) in Models 303, 401 and 600. Check six signed responses from ten JOREK limiter runs. The other three models use constant hyperdiffusion in the pinned equations.
- [ ] Validate X-point transport on a matched diverted trajectory. The private-region mappings, vertical drive masks and cold branches have element and analytic-grid checks.
- [x] Drive fixed-boundary magnetic harmonics with flux and derivative tables, scheduled ramps, adaptive timesteps and device rollouts. The driven-slot boundary constraints depend on the model. See [reference coverage](tests/data/trajectories/README.md#driven-boundary-tests).
- [ ] Validate [integral Mach-one outflow and sheath heat flux](docs/sheath.md) against a matched diverted trajectory. Models 303, 401 and 600 support target integrals, velocity smoothing and density reflection. Tests cover individual Fortran edge terms and diverted steps. Nodal enforcement and recycling remain open.
- [x] Couple Model 199 to [STARWALL v6](docs/vacuum.md) with time-dependent PF currents and resistive-wall history on the host. Compare four JOREK steps with ramped and steady coils on a small limiter using synthetic response matrices.
- [ ] Validate a device-specific vacuum response and add free-boundary equilibrium initialization, CARIDDI and diverted wall coupling.
- [ ] Carry [local refinement and hanging-node constraints](docs/refinement.md) through standard timesteps and restarts. Separate host solves support balanced subdivision, constrained cubic MHD increments, cubic polar-axis transforms and quintic scalar fields. Higher-order MHD evolution remains open.

## P2 · Time integration, stabilization and scale

- [x] Crank–Nicolson, implicit Euler and variable-step Gear history. `advance_adaptive` and `DeviceStepper` retry failed steps from the accepted state. Successful rollouts can regrow the step and clip it to a final time.
- [x] Inexact Newton iterations, decreasing-residual line search, iteration limits, step rejection and implicit derivatives of the converged root. The nonlinear option keeps inertia at the start of the step and evaluates forces at both endpoints. The JOREK option uses its original linear residual.
- [x] Device stepping, fixed and bounded rollouts, factor reuse, JIT, JVP, reverse derivatives and batching on a single device.
- [x] Fourth-order diffusion, thermal and density safeguards for the implemented model terms, continuous cubic positivity checks on the host and Taylor–Galerkin terms in Models 303 and 401.
- [ ] Add variational multiscale stabilization, shock capturing, more extensive positivity control and error-based adaptive integration. Current retry logic detects numerical failure and inadmissible states. It does not estimate local truncation error.
- [ ] Shard assembly, Fourier transforms and mode-family solves across GPUs. Profile memory and communication on production meshes.

## P3 · Diagnostics, coupling and other models

- [x] Read JOREK restart versions 0–2 and write compact checkpoints or JOREK v2 restarts with time histories. Verify continuation by the Fortran solver. Balance channels without a JOREX measurement are marked missing.
- [x] Compute harmonic and modal energies, magnetic amplitude and phase, fitted growth rates, density, temperature and parallel-flow errors, volume integrals, signed safety factors, closed contours and flux-surface averages. Compare profiles against JOREK postprocessing.
- [x] Sample fields in physical coordinates, trace magnetic lines in both toroidal directions, record Poincaré crossings, connection lengths and limiter intersections. Export sections, periodic toroidal volumes and field lines as binary VTK for ParaView.
- [ ] Complete 3D balances, strike-point heat flux, SOL currents, wall forces, synthetic diagnostics and IMAS IDS exchange.
- [ ] Add pellet ablation, SPI, massive gas injection, ECCD, actuator waveforms and feedback control.
- [ ] Implement full-orbit and guiding-center particles, initialization, collisions, radiation and fluid coupling.
- [ ] Add 3D geometry harmonics, GVEC import and stellarator equations.

## How to check a new item

Use a nontrivial JOREK trajectory with the same initial state and physical parameters. Advance JOREX freely through the schedule. Compare the time histories, mode growth, signed field structure and relevant conservation or transfer diagnostics. Include a control with the term disabled or a refinement study when a small difference could hide an inactive term. Check sensitivity to seed amplitude and timestep before attributing a discrepancy to either code.
