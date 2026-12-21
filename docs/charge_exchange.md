# Charge exchange in modular JOREK

JOREK revision `638fdb26833e6369143ccdd49384cefa8d14027b` implements
hydrogenic charge exchange in the kinetic neutral coupling scheme (NCS).
JOREX can evaluate an individual event and its Model 600 feedback weights.
The MHD stepper does not yet evolve kinetic particles or project their
feedback. Neither modular fluid-neutral build has a charge-exchange term.

## What the fluid models solve

* In `models/model750/mod_elt_matrix_fft.f90`, `neutrals_modeling`
  (4860–4976) supplies diffusion, ionization, recombination, radiation and
  injection terms. The velocity rows (1802–1806, 1825–1829, 1855–1859)
  use the same ionization and recombination rates as the plasma density
  row (1879–1883). Their momentum transfer follows the net production of
  plasma. The kinetic heating in the ion row (1917–1919) multiplies the
  external neutral source. The electron and shared pressure rows
  (1946–1953, 2001–2009) contain ionization costs and radiation. There is
  no independent charge-exchange rate, drag, heat source or implicit
  column. Model 750's `initialise_parameters.f90` omits `part_group_configs`.
* In `models/model600/mod_elt_matrix_fft.f90` (1348–1427), fluid neutrals
  use `models/mod_atomic_coeff_deuterium.f90` for ionization,
  recombination and radiation. The alternative kinetic branch receives
  auxiliary fields (742–754). The parameter `delta_n_convection` changes
  neutral advection and momentum loading (1739–1743, 2141–2161).
  It does not select charge exchange.
* Model 600 reads `part_group_configs` in `initialise_parameters.f90` (217).
  The actual switch is `part_group_configs(i)%use_kin_cx`, default false
  in `models/preset_parameters.f90` (936). The NCS checks in
  `particles/mod_coupling_settings.f90` (82–103, 227–231) require
  leapfrog particles and exclude fluid neutrals and fluid impurities.

For both models, `load_namelist` rejects an enabled kinetic charge-exchange
request before stepping. An explicitly deselected particle group or a
disabled switch leaves the fluid equations unchanged. Particle settings
remain visible in `RunConfiguration.ignored_keys`.

## Model 600 event and integration points

`jorex.physics.charge_exchange.kinetic_charge_exchange` implements the local
event in `particles/mod_particle_evolution.f90` (389–401, 462–512). The
caller supplies post-ionization weight, local fields, the interpolated
ADAS coefficient `CCD(q+1, log10(ne), log10(Te))` and uniform draws. The
table uses density in m⁻³ and temperature in kelvin. The function accepts
species temperatures in eV. For shared T, pass the electron half. The
upstream reader in `tools/mod_openadas.f90` (90) warns that CCD support is
incomplete. The function assumes a supplied rate in m³/s.

For positive surviving weight, raw density above 10¹⁴ m⁻³ and raw species
temperatures above 1 eV, the event probability is
`1 − exp(−CCD ne Δt_particle)`. Corrected density enters the probability.
JOREK draws eight uniforms and uses the first for acceptance and the next
four for two Box–Muller pairs. The last three normals give the new velocity
around the fluid flow with thermal width `sqrt(kB Ti / m)`. Return that
velocity to the particle before the orbit push (689–695). At fixed draws
the sampled event is discontinuous at the acceptance threshold.

The plasma receives `M = w m B · (v_old − v_new)` and
`E = w m (|v_old|² − |v_new|²) / 2`. The projection uses the full magnetic
field. Charge exchange leaves the particle count unchanged and has zero
direct electron heating.

1. Call `event.projection_weights` with the full fluid timestep in seconds.
   It uses the upstream time, momentum and energy units (324–329, 527–534,
   94–104). Multiply each weight by the spatial basis, element size and
   Fourier basis, accumulate over particle substeps, and solve the feedback
   projection. JOREX still needs that projection and particle tracking.
2. At a fluid quadrature point, form `ChargeExchangeFeedback` from the
   projected momentum and energy. Add `v * radius * jac * aux.momentum`
   to the parallel row and `v * radius * jac * aux.pressure(vpar, gamma)`
   to the shared or ion pressure row in `_point_system` in
   `src/jorex/models/model199.py`. These are the terms in the Model 600
   matrix source at 1748, 1858–1860 and 2075–2077.
3. Hold the projected fields fixed in the implicit matrix. The pressure
   derivative is `−(gamma − 1) * aux.momentum` with respect to `vpar`.
   The left-hand side has the opposite sign (3467, 4328).

## Checks

`tests/test_charge_exchange.py` records two isolated Fortran evaluations
with and without `WITH_TiTe`. They use the pinned Box–Muller function
(`tools/mod_sampling.f90`, 89–100), event, normalization and weak terms
listed above, compiled with gfortran and contraction disabled. The test
supplies fixed draws and CCD, zeros the other reactions, and uses unit
basis, geometry and implicit factors. It compares the signed velocity,
probability, plasma transfers, projection weights, pressure and matrix
entry. These are local checks. A coupled kinetic trajectory remains
unverified.

Run `python -m pytest tests/test_charge_exchange.py --jorek-src=/path/to/JOREK`
to also check the upstream `particle_imp_xpoint_600` input. The fluid
controls live in `tests/test_neutrals.py` and `tests/test_reference_runs.py`.
