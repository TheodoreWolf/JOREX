# Kinetic runaway electrons in Model 600

`RunawayTracker` advances one collisionless group of relativistic electrons on a fixed cubic plasma mesh. It gathers fields from the current plasma, deposits the three [REP moments](runaways.md) throughout each orbit interval, then calls the existing implicit plasma step. The updated plasma supplies the fields for the next interval. There are no extra fluid degrees of freedom. Both single and separate ion and electron temperatures use the same particle equations.

## Run and continue

From the repository root, use the fluid control namelist for the base physics and supply the kinetic settings explicitly. The example reads a small, reproducible JOREK electron group and advances it together with the plasma.

```python
from pathlib import Path
from jorex import RunawayParticles, RunawayTracker, load_namelist, load_restart

case = Path("tests/data/kinetic_runaways")
plasma = load_restart(case.parent / "trajectories/transport_600/initial.h5")
physics = load_namelist(case / "control", plasma).physics
electrons = RunawayParticles.from_jorek(case / "particles.h5", group="REs")
tracker = RunawayTracker(
    plasma, physics=physics, tstep_particles=1e-12,
    filter_perp=1e-4, filter_hyper=1e-9, filter_par=0.5,
)
step = tracker.advance(plasma, electrons, tstep=0.004, batch_size=8)
print(step.substeps, step.particles.active.sum(), step.moments.j_phi.shape)
tracker.write_checkpoint("beam.h5", step.plasma, step.particles)

tracker, plasma, electrons = RunawayTracker.from_checkpoint("beam.h5", physics=physics)
step = tracker.advance(plasma, electrons, batch_size=8)
```

The checkpoint is created exclusively. It includes the ordinary JOREX plasma checkpoint, marker state, particle controls and initial mean flux used for smoothing. Keep the base physics and fluid solver settings with the run. Reloading checks the time normalization and F₀. Each step returns the plasma, particles, moments, substep count and fluid solve. Keep the returned states together. Neither input changes if the solve fails.

* For a passive control use `tracker.advance(..., feedback=False)`. This still tracks the electrons and returns their moments. The plasma advances without REP terms.
* To push in prescribed plasma fields use `electrons, moments, count = tracker.track(plasma, electrons, tstep=...)`. This skips the plasma solve.
* For custom markers use `RunawayParticles(x, p, weight)`. Arrays `x` and `p` have shape `(N, 3)`. Positions are (R, Z, φ) in metres and radians. Cartesian coordinates are (R cos φ, −R sin φ, Z). Momentum is Cartesian in atomic mass units times m/s, as stored in JOREK's relativistic `groups/REs/v` dataset. The optional group `mass` defaults to 0.000548579870184805 atomic mass units. Charge is −e. Each entry in `weight` counts physical electrons over the full torus. The optional boolean `active` mask and weights have shape `(N,)`. The reader treats nonpositive element IDs as inactive and relocates live markers by position.

## Equations and controls

Following [kinetic_main](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/particles/kinetic_main.f90#L280-L345), `tstep` is in fluid units and defaults to the plasma state's step. One unit is τ = √(μ₀ mᵤ central_mass central_density 10²⁰) seconds. Each fluid step has N = ceil(τ tstep / tstep_particles) equal substeps. For split temperatures the tracker uses the species normalization. The default maximum substep is 1 ps. Resolve the gyroperiod and the spatial scale of field variation, and check convergence by reducing this limit. The number of pushes can be large for ordinary MHD timesteps.

[The field gather](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/particles/mod_fields.f90#L166-L205) evaluates cubic Bézier functions and real Fourier harmonics at each marker. In (R, Z, φ) components,

* B = (∂Z ψ, −∂R ψ, F₀) / R.
* E = −(F₀ / τ) (∂R u, ∂Z u, ∂φ u / R) − (0, 0, Δψ / (R τ Δtψ)).

The fields stay fixed over a fluid step. Δtψ is the normalized duration of
the step that produced the stored flux increment. Both charged-particle
pushers use `state.restart_tstep` when the saved timestamps give a different
interval, otherwise `state.tstep`. At `index_now == 0` no previous step is
available, so Δtψ is the requested interval. When the step size changes,
this differs from JOREK's [static restart branch](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/particles/mod_fields_linear.f90#L64-L90),
which uses the [upcoming step](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/particles/kinetic_main.f90#L280-L282).

The [volume-preserving pusher](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/particles/pushers/mod_kinetic_relativistic.f90#L29-L151) drifts half a step, gathers E and B at the midpoint, applies an electric half kick, the full relativistic Cayley rotation and the second kick, then completes the drift.

[Before each push](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/particles/mod_particle_evolution.f90#L189-L250), each live marker contributes its weight times μ₀ times the following quantities, multiplied by the cubic and Fourier test functions.

| Moment | Quantity |
| --- | --- |
| P_par | γm v∥² |
| P_perp | γm v⊥² / 2 |
| j_Phi | +e R vφ |

The pressure factor γm is √(mₑ² + ‖p_SI‖² / c²) using the pinned electron mass constant. The velocity uses the group's mass. The summed load is divided by N, including for markers lost partway through. The [projection](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/particles/diagnostics/mod_uncoupled_projection.f90#L510-L610) solves a consistent R-weighted mass matrix with 4 × 4 Gauss integration, shared axis indices and Fourier norms 2π for the mean and π for each cosine or sine. It adds the following bilinear terms with the same volume measure.

| Setting | Default | Product of test and trial derivatives |
| --- | ---: | --- |
| `filter_perp` | 0 | Poloidal gradient dot product |
| `filter_hyper` | 1e-10 | Product of cylindrical poloidal Laplacians |
| `filter_par` | 0 | Product of derivatives along the initial mean magnetic field, including toroidal derivatives |

Filters apply equally to the mean and nonzero harmonics. The parallel operator couples each cosine/sine pair. Reuse the tracker to keep this operator fixed while the fields used for the particle orbits change. The plasma solve holds the resulting `RunawayMoments` fixed through Newton corrections. Supply base physics without prescribed moments. Use `keep_current=False` to include the signed induction response. Pressure and Ohmic heating retain their usual [Model 600 controls](runaways.md).

## Scope

The JAX subcycle uses local Newton inversions with a host search at element crossings. Active markers must start on the mesh. A failed midpoint or endpoint location marks a loss and stops later deposits. A midpoint loss keeps the previous physical momentum and position. An endpoint loss keeps the completed push. This approximates an absorbing mesh boundary. It does not trace wall intersections, assign wall loads or reproduce lost-marker bookkeeping. Avoid singular coordinates on a collapsed polar edge. The sparse projection and fluid driver run on the host. The projection requires a mesh without hanging nodes. This path has no end-to-end automatic differentiation or distributed particle decomposition.

For seeded energy and gyrophase initialization use `RunawayParticles.from_energy`. The [mixed particle tracker](guiding_centers.md) supports guiding centers with Coulomb scattering and synchrotron losses alongside these collisionless full orbits. The full-orbit path excludes spatial source sampling, avalanche, separate mean filters, Dirichlet projection, fluid neutral coupling and runaway fluid. The fluid namelist reader rejects particle groups. The tracker uses the plasma's physical mode numbers, including sparse spectra. The pinned particle routines assume consecutive multiples of the period. Only consecutive modes are compared to JOREK. Model 750 has no active REP terms in the pinned equations.

## Independent reference and replay

The [test](../tests/test_kinetic_runaways.py) uses three consecutive steps of the unmodified JOREK `kinetic_main` at `638fdb26833e6369143ccdd49384cefa8d14027b` and a matched fluid-only `jorek_model600` control. Both start at the same seven-field plasma state, with one temperature, five Fourier slots, eight planes, one period, `keep_current_prof=.false.`, `eta_ohmic=1e-7` and `eta_coul_log_dep=.false.`. The [input](../tests/data/kinetic_runaways/input) enables all three projection filters. The [particle file](../tests/data/kinetic_runaways/particles.h5) is a fixed realization from JOREK's `re_gaussian` initializer with 24 markers representing 3 × 10¹⁵ electrons, mean kinetic energy 2.1 MeV, standard deviation 0.1 MeV and pitch −0.76. Each fluid step of 0.004 takes 83 pushes of about 0.988 ps. All markers remained confined.

JOREX evolved the driven and passive states independently from the same start. The CPU comparison used separate relative L² errors for each moment and each signed driven-minus-control nodal response, over the mean and each of the two mode pairs. The table reports the maximum across all three steps. The full comparison used every node and derivative coefficient for the moments. The compact regression retains every fifth node for the moments and every nodal value for the fluid response.

| Quantity | Maximum error |
| --- | ---: |
| Marker coordinate, absolute in m or rad | 3.20e-14 |
| Cartesian momentum, relative L² | 3.39e-14 |
| Three projected moments, relative L² | 3.13e-12 |
| Signed ψ, u, T responses, relative L² | 2.47e-11 |
| Magnetic and kinetic energies by mode, relative | 5.43e-13 |

At step three the first mode pair's signed differences had norms 1.41e-8 for ψ, 3.34e-9 for u and 2.64e-11 for T. These metrics isolate the feedback. The relative L² errors in the full seven-field increment, including derivatives, reached 4.15e-7 in the driven run and 5.86e-5 in the control. Separate analytic checks cover second-order gyro-orbit refinement, conservation of kinetic energy in a static magnetic field, signed current reversal, sparse-mode electric acceleration and loss during a subcycle. The external coupled comparison covers one temperature and this short trajectory only.

**Clock convention.** Compare equal completed step indices for these autonomous runs. In the pinned code [the particle loop](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/particles/kinetic_main.f90#L280-L282) first advances `sim%time`. The [fluid stepper](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/core/mod_jorek_timestepping.f90#L333-L338) initializes `t_now` from that time and [increments it again](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/core/mod_jorek_timestepping.f90#L425-L427). The recorded kinetic fluid times are 0.008, 0.012 and 0.016. JOREX advances the common clock once per step to 0.004, 0.008 and 0.012, consistent with the particle times and the fluid control. This comparison does not establish parity for time-dependent forcing.

Build [Model 600](../tests/data/trajectories/README.md#modular-reduced-mhd) with parallel flow, shared temperature and MUMPS projection. Run `make kinetic_main jorek_model600` in the configured JOREK tree. Set `J` to its absolute path. From the JOREX root, with an MPI launcher on PATH, run the following.

```bash
case_dir="$PWD/tests/data/kinetic_runaways"
initial="$PWD/tests/data/trajectories/transport_600/initial.h5"
work=$(mktemp -d)
mkdir "$work/on" "$work/off"
cp "$initial" "$work/on/jorek_restart.h5"
cp "$initial" "$work/off/jorek_restart.h5"
cp "$case_dir/particles.h5" "$work/on/part_restart.h5"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(cd "$work/on" && mpirun -np 3 "$J/kinetic_main" < "$case_dir/input")
(cd "$work/off" && mpirun -np 3 "$J/jorek_model600" < "$case_dir/control")
python tools/capture_kinetic_runaways.py "$work/on" "$work/off" "$work/reference.npz"
python -m pytest -s tests/test_kinetic_runaways.py
```

The capture uses the logged indices 1, 2 and 3 for P_par, P_perp and j_Phi. It writes a new archive in the temporary directory. The test uses the checked-in archive and exercises continuation from a combined checkpoint after the first solve. To generate a fresh marker realization set `restart_particles=.false.` and `init_particles_only=.true.` in the kinetic input and take `part_restart_init.h5` from that run. Changing the realization requires a new driven reference.
