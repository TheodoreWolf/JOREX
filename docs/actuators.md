# Pellet, gas and ECCD feedback in reduced MHD

`jorex.stepping.actuators.advance_actuators` samples the current plasma, prepares
the sources for one interval and calls `jorex.advance`. Models 199, 303, 401 and
600 use the same quadrature and implicit solve as a run without actuators.
Commands, inventories and trajectories are host-side Python state. The frozen
sources passed into the JAX element assembly are arrays.

## Example

Run from the repository root. This uses a Model 600 deuterium neutral fluid,
two shards, a valve controlled by peak neutral density, and a pulsed current drive.

```python
import math

from jorex import initialize_from_namelist
from jorex.stepping.actuators import (
    Actuators, ECCD, Gas, PID, Pellet, Waveform, advance_actuators,
)

state, config = initialize_from_namelist(
    "tests/data/neutral600/1t.input", 600, neutrals=True, n_tor=3, n_plane=4
)

def peak_neutral(s):
    return float(s.values[:, 0, 0, s.layout.rhon].max())

target = Waveform((0.0,), (peak_neutral(state) + 0.001,))
controller = PID(peak_neutral, target, kp=500.0, ki=20.0)
pellet = Pellet((10.5, 0.0, 0.0), (-500.0, 0.0, 100.0), 0.001, 0.21, 1.0)
memory = Actuators(
    pellets=pellet.shatter([1, 2], [(0, 20, 0), (0, -10, 0)]),
    gas=(Gas((10.5, 0.1, math.pi / 2), 0.2, 1.0, 1e24, command=controller),),
    eccd=(ECCD(10.0, 0.4, 0.2, 0.1, command=Waveform((0., .02, .04), (0., 1., 0.))),),
)
for _ in range(4):
    result = advance_actuators(state, memory, physics=config.physics, tstep=0.01, batch_size=4)
    state, memory = result.plasma, result.actuators
    print(state.t_now, result.ablated, result.injected, peak_neutral(state))
```

Always carry both returned states into the next step. For a failed solve,
retry from the original pair. A plasma checkpoint alone omits the controller
and injector memory. For channels without current transport, call
`prepare_actuators` without a solve to inspect the next memory, frozen
sources and per-channel atom counts. Supply
the original physics on every call. Configure the channels here in Python,
outside the base plasma namelist.

## Units and coupling

- All absolute times, steps, waveform knots, PID gains and ECCD rates use JOREK
  time. One unit in seconds is √(μ₀ mᵢ n₀). `central_density` is in 10²⁰ m⁻³ and
  `central_mass` in atomic mass units. The species or modular transport settings
  determine both when present. For Models 199 and 303 set them on `Actuators`
  if they differ from 1 and 2.01410177811.
- Positions are (R, Z, φ) in metres and radians. The Gaussian cloud widths are
  e-folding distances in metres and radians. `Pellet.radius` is the solid radius
  in metres, independent of the plasma cloud radius. The latter is the larger of
  `width` and `width_ratio * radius`. Velocity components (R, Z, φ) are in m/s.
  The solid density is atoms/m³. Supply the effective solid density of a mixture.
- For one intact pellet pass a one-element tuple. `shatter` accepts relative
  volumes and velocity offsets, removing the weighted mean offset to conserve
  momentum. Alternatively provide measured shards with independent launch times.
  Motion follows straight Cartesian paths. The ablation rate uses cubic and
  Fourier interpolation at the midpoint of the active flight interval, sampled
  from the incoming plasma. A midpoint outside the mesh gives zero ablation.
  Resolve crossings and changes of temperature with sufficiently small steps.
  Lost atoms are capped at the available inventory and the new radius follows
  from the remaining volume.
- `model="parks"` uses the D ablation scaling from `pellet_source2`.
  Models 1, 2 and 3 use the corresponding `update_spi` scalings. Model 3 takes
  an optional magnetic reduction field in tesla. The fitted laws sample Te
  or half the shared T. `fraction` is the shard's atomic fraction of the
  transported Model 600 impurity. Models 1 and 3 allow mixed D and Ne.
  Model 2 and the Ar fits require separate pure shards. The Parks option
  uses the same Gaussian deposition and centre sampling as SPI. Upstream
  Model 303 instead integrates a local rate over a tanh-shaped pellet.
- `Gas.rate` accepts a constant atom rate in s⁻¹ or a `Valve`, for example
  `Valve("JET", pressure=1.1, area=0.0177, volume=9.75e-4, length=2.4)`.
  Pressure is in bar, area in m², volume in m³ and length in m. The JET tube
  model includes the propagation shift. ASDEX mirrors JOREK's upstream opening
  ramp, post-opening exponential `exp(-opening / (2 * gamma))`, `mnum = 20.2`
  for D₂ and `1× P V / (k_B T)` particle count (delivering half the physical
  deuterium atom count of an ideal D₂ reservoir; see [upstream issues](../UPSTREAM_JOREK_ISSUES.md)).
  Valve delivery is integrated over each command segment and capped at the
  matching initial ideal-gas inventory at 293 K (`2×` for JET D₂, `1×` for
  ASDEX and monoatomic gases). `remaining` overrides the available atom count.
  Use `species="Ne"` or `"Ar"` only with a matching evolving impurity.
- The default uses the actual toroidal planes and 4×4 element rule to normalize
  the source. A periodic sector repeats the cloud and divides the total among
  its copies. `Gas(…, analytic_volume=True)` uses the upstream full-torus
  Gaussian integral instead. Truncation at the wall and under-resolution can
  then change the deposited fraction. `ablated` and `injected` report atoms
  released in this step, before any boundary loss or reaction.
- Deuterium enters the neutral equation when present. Otherwise the source
  enters plasma density, including the existing flow loading and pressure
  dilution in the flow models. Model 199 evolves temperature independently.
  Ne and Ar enter impurity and total mass through the existing Model 600
  coronal closure and mass ratio.
- `ECCD(r_geo, radius, width, amplitude)` adds an annular current to the
  resistive drive as η(j − j₀ − jEC). Its radial width is a Gaussian standard
  deviation. By default the amplitude is the prescribed peak current in
  normalized zj units. With `decay=(nu,)` it is the source in dj/dt = S − νj.
  With `decay=(fast, slow)` the two source signs are negative and positive
  as in Model 306. With the default `parallel_velocity=None` the exact local
  ramp response supplies endpoint memory and interval-mean current. Optional `heat`
  adds a normalized pressure source to the shared or electron equation.
- Waveforms interpolate linearly and hold endpoint values. Give zero endpoints
  for isolated pulses. A PID samples a user-supplied scalar diagnostic once per
  step, computes target minus measurement, and holds a bounded command until
  the next sample. Its integral freezes for increments that deepen saturation.
  The derivative uses the actual time between measurements. Feedback and
  pellet evolution are explicit in time even when the fluid uses Newton solves.

## Field-aligned ECCD

Set `parallel_velocity` to the signed JOREK `JJ_par` in metres per JOREK time
unit. A numeric zero retains the finite-element current equations with zero
transport. Each branch obeys

\[
\partial_t j_i = s_i S - \nu_i j_i +
J\!J_{\parallel}\,
\frac{\psi_Z\,\partial_R j_i - \psi_R\,\partial_Z j_i
+ (F_0/R)\,\partial_\phi j_i}
{\sqrt{F_0^2+\psi_R^2+\psi_Z^2}}.
\]

The source is the annular Gaussian times the interval-mean command and
amplitude. Model 305 uses one positive source. For Model 306 the first branch
has a negative source and the second a positive source. Both contribute to
induction through their sum. This example follows the Model 306 reference.

```python
from jorex import initialize_from_namelist
from jorex.stepping.actuators import Actuators, ECCD, advance_actuators

state, cfg = initialize_from_namelist(
    "tests/data/eccd/plasma.input", 303, n_tor=3, n_plane=4,
    seeds={"psi": (1e-4, -2e-4), "vpar": (3e-4, 1e-4), "rho": (0.001, 0.002)},
)
drive = ECCD(10.0, 0.45, 0.13, 0.3, decay=(1.8, 0.25), parallel_velocity=25.0)
memory = Actuators(eccd=(drive,))
for dt in cfg.timesteps:
    step = advance_actuators(
        state, memory, tstep=dt, batch_size=8, device_assembly=False, **cfg.solver_options
    )
    state, memory = step.plasma, step.actuators
    net_current = memory.eccd[0].fields.values.sum(axis=0)
```

`fields` defaults to zero initial currents. To resume, supply a
`jorex.stepping.eccd.CurrentState` with float64 `values` and previous
`deltas` in (branch, node, harmonic, degree) order on the same mesh and
spectrum. The plasma layout remains Model 303 in this example. The caller
must save the current and controller memory separately from the plasma restart.

The current rows use cubic elements, Fourier planes, the plasma theta and Gear
weights, and no current wall penalty. They include the flux derivative of the
normalized magnetic field. Each step factors the sparse current blocks on the
CPU and alternates current and plasma solves from the same initial state.
The command is sampled once. A relative change in each channel's current
increment above 1e-11 after 12 iterations raises `LinearSolveError`. The
returned solve describes the last fluid solve. A supplied solver session sees
each fluid solve. This path requires nonzero F0 and the standard linearized
step on a mesh without hanging nodes. Newton corrections are unsupported.

## Reference checks

Run `python -m pytest -q tests/test_actuators.py tests/test_eccd.py`.
The local source probes used
[JOREK 638fdb2](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b)
with gfortran, default real and double precision both eight bytes. The test
compares the three D rates in `pellet_module.update_spi` and the rate from
`pellet_source2` for 1.7 mm, 8.3×10¹⁹ m⁻³ and 670 eV. For Parks the reference
density was 1.2×10²⁰ m⁻³. The valve samples use `mod_neutral_source` at the
source centre with unit volume, converted back to atoms/s at 1 and 2 ms.
The ECCD probe uses `model305/mod_elt_matrix.f90` at R = 10.3 and Z = 0.4.

The signed trajectory reference in `tests/data/impurity600/injection.npz`
comes from two CPU JOREK Model 600 runs with Vpar, Rho, Impurities, FFTW and
MUMPS, one rank and one thread. To reproduce it, use the synthetic ADF11
tables and seeded one-temperature restart from the test's `_case` helper
and write the initial state with `JorekHistory`. Use the same input with
`restart=.true.` and add these settings.

```fortran
n_inj=1, t_ns(1)=-1.d0, ns_amplitude(1)=1.d23,
ns_R(1)=10.5d0, ns_Z(1)=0.1d0, ns_phi(1)=1.5707963267948966d0,
ns_radius=0.2d0, ns_deltaphi=7.d0
```

Repeat from the same initial state with zero `ns_amplitude`. Each archive
entry (`on`, `off`) stacks `values[:, :, 0]` from the three numbered restarts.
The tests advance freely, check each field against the initial-state change,
and compare the signed mean and nonaxisymmetric injection responses in density,
temperature and impurity mass. This checks a prescribed neon gas source.
SPI coverage includes local laws, conservation and refinement. A complete
shattered-pellet disruption trajectory remains unverified.

### ECCD trajectory provenance

`tests/data/eccd/history.npz` contains six four-step JOREK histories from
the same revision. Each model ran on one CPU rank and thread with gfortran
(`-fdefault-real-8 -fdefault-double-8 -O1 -ffp-contract=off`), FFTW and
MUMPS. The archived sources required two build fixes in temporary copies.
In both `initial_conditions.f90` files, declare `Omega`, `dOmega_dpsi`,
`dOmega_dz`, `dOmega_dpsi2`, `dOmega_dz2` and `dOmega_dpsi_dz` as real*8
as in Model 303. In Model 306 add the unused optional
`type(type_node) :: aux_nodes(n_vertex_max)` after `i_tor_max` in the
element routine interfaces in `mod_elt_matrix.f90` and
`mod_elt_matrix_fft.f90`, matching Model 305. The runs used the direct
element equations unchanged and bypassed initialization via restart.

1. Use three toroidal coefficients, four planes, one period, one coordinate
   harmonic and one coordinate period, with `l_pol_domm=0`. Write the
   initial state from the example with `JorekHistory(state, cfg).write`
   to `jorek_restart.h5`. In h5py set `jorek_model` to 305 or 306 and
   `n_var` to 8 or 9 respectively. Append one or two zero fields along the
   first HDF5 dimension of `values` and `deltas`.
2. Run from this restart with `tests/data/eccd/plasma.input`, setting
   `restart=.true.`, `n_tor_fft_thresh=99`, `JJ_par=25.`, `jecamp=0.3`,
   `jec_width=0.13`, `jec_pos1=0.45` and either `nu_jec_fast=0.55` (305)
   or `nu_jec1_fast=1.8, nu_jec2_fast=0.25` (306). Repeat from the initial
   restart with only `JJ_par=0.` changed, then with only `jecamp=0.` changed.
3. For each case stack `f["values"][:].T[:, :, 0]` from the four numbered
   HDF5 restarts under `m305_on`, `m305_static`, `m305_off` or their 306
   equivalents. For each active case also stack `f["deltas"][:].T` restricted
   to flux and current-drive fields on the last axis under `m305_increments`
   or `m306_increments`. These include all spatial derivatives.

With reference flux increments the current rows agreed to within 2e-13
in relative L2 norm. In the freely evolving example the signed n=1 branch
currents agreed within 2e-10. The flux difference between transport enabled
and disabled agreed within 7e-9, and the difference between source enabled
and disabled within 2e-10. The largest relative error in any plasma field's
change from its initial value was 1.11e-7. Secondary responses are weaker.
For Model 306 the transport-induced density and temperature signals had norms
7.77e-13 and 1.26e-16 with absolute errors 9.16e-16 and 1.30e-19, respectively.
These comparisons cover the small seeded Model 303 plasma with constant
resistivity and a fixed source. Other plasma layouts and feedback waveforms
have no corresponding field-aligned JOREK trajectory comparison here.
