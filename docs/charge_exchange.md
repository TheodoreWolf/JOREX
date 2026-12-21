# Charge exchange in modular JOREK

JOREK revision `638fdb26833e6369143ccdd49384cefa8d14027b` implements
hydrogenic charge exchange in the kinetic neutral coupling scheme (NCS).
JOREX reads hydrogenic CCD rates and evaluates individual events and
their Model 600 feedback weights.
The [kinetic neutral step](kinetic_neutrals.md) tracks markers, projects
momentum and energy, and advances the plasma with those sources.
Neither modular fluid-neutral build has a charge-exchange term.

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

## Rate lookup

Supply a local unresolved hydrogen [OPEN-ADAS ADF11](https://open.adas.ac.uk/adf11)
CCD table. Use the same table for the JOREK and JOREX runs. The atomic
data are distributed separately.

```python
from jorex import read_ccd

ccd = read_ccd("adas/ccd96_h.dat")
rate = ccd(4.0e19, 12.0)  # m³/s at 4 × 10¹⁹ m⁻³ and 12 eV
```

Read the file once on the host. The returned callable supports JIT,
broadcasting and derivatives. It selects charge block 1 for a neutral
hydrogen isotope. The log₁₀ rate is a natural cubic spline in log₁₀
electron temperature and linear in log₁₀ electron density. Outside either
grid, the two nearest points define a linear extrapolation on that axis.
Nonpositive inputs return zero. The density and coefficient are converted
from cm-based units to SI. Temperature stays in eV because using kelvin
shifts the log grid and the query by the same constant.

The upstream reader in `tools/mod_openadas.f90` (90) warns that CCD support
is incomplete. Agreement with the reader checks numerical compatibility.
It does not establish the physical validity of a table for a particular plasma.

## Model 600 event and integration points

`jorex.physics.charge_exchange.kinetic_charge_exchange` implements the local
event in `particles/mod_particle_evolution.f90` (389–401, 462–512). The
caller supplies post-ionization weight, local fields, the interpolated
ADAS coefficient `ccd=ccd(ne, te)` in m³/s and uniform draws. Use corrected
electron fields for this lookup. The function accepts species temperatures
in eV. For shared T, pass the electron half.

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
   projection. `evolve_neutrals` performs these operations for a marker group.
2. Supply the two projected fields as `ChargeExchangeFeedback` on
   `ReducedMHD.charge_exchange`. Each array has the shape
   `(nodes, harmonics, 4)` and dtype `float64`. The solver samples both on
   each toroidal plane. This requires Model 600 without fluid neutrals or evolving fluid impurities.

```python
from dataclasses import replace
from jorex import ChargeExchangeFeedback, advance

feedback = ChargeExchangeFeedback(momentum, energy)
physics = replace(config.physics, charge_exchange=feedback)
updated, solve = advance(state, physics=physics)
```

Here `config` and `state` describe the plasma and the two arrays already
contain normalized source coefficients on that mesh. The parallel row
receives `v * R * jac * momentum`. The shared or ion pressure row receives
`v * R * jac * (energy - (gamma - 1) * vpar * momentum)`. The implicit
matrix varies `vpar` while keeping the projected sources fixed. See
`models/model600/mod_elt_matrix_fft.f90` lines 1748, 1858–1860, 2075–2077,
3467 and 4328. Supply updated feedback for each new set of particle data.

## Checks

Run `python -m pytest tests/test_ccd.py --jorek-src=/path/to/JOREK` with
gfortran to compare rates and both derivatives with the upstream reader
and spline routines. The test uses 512 seeded points, including
extrapolation, on a synthetic density-dependent table. Set `JOREX_CCD_DIR`
to a directory containing `ccd96_h.dat` to repeat it on hydrogen data.

`tests/test_charge_exchange.py` records two isolated Fortran evaluations
with and without `WITH_TiTe`. They use the pinned Box–Muller function
(`tools/mod_sampling.f90`, 89–100), event, normalization and weak terms
listed above, compiled with gfortran and contraction disabled. The test
supplies fixed draws and CCD, zeros the other reactions, and uses unit
basis, geometry and implicit factors. It compares the signed velocity,
probability, plasma transfers, projection weights, pressure and matrix
entry. Separate tests compare the pressure and momentum rows and implicit
matrix against direct quadrature, and the host and device steps against
a zero-feedback control. [The coupled comparison](kinetic_neutrals.md#pinned-comparison)
also checks trajectories, projected coefficients and the signed response
of the fluid against the pinned shared-temperature Fortran build.

Run `python -m pytest tests/test_charge_exchange.py --jorek-src=/path/to/JOREK`
to also check the upstream `particle_imp_xpoint_600` input. The fluid
controls live in `tests/test_neutrals.py` and `tests/test_reference_runs.py`.
