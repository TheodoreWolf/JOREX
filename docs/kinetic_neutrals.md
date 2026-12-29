# Kinetic neutral transport in Model 600

Use `jorex.stepping.neutrals` (or top-level `jorex`) to advance one group of hydrogenic
neutrals and a Model 600 plasma with shared T or separate Ti and Te. This
implements the charge-exchange part of JOREK's neutral coupling scheme
(NCS). For the local collision law and the fluid residual see
[Charge exchange](charge_exchange.md).

Use [ParticleTracker](guiding_centers.md) to advance several neutral groups together with charged markers on the same plasma interval.

## Coupling one step

Start with a plasma restart `state` and matching `physics` from a fluid
configuration without fluid neutrals, evolving fluid impurities or prescribed charge exchange. Particle projection requires a mesh without hanging nodes.
The example positions must lie in the mesh. The constant rate below is
a synthetic test value.

```python
from jorex.physics.kinetic_neutrals import NeutralParticles
from jorex.stepping.neutrals import (
    advance_kinetic_neutrals,
    load_kinetic_checkpoint,
    write_kinetic_checkpoint,
)

markers = NeutralParticles(
    position=[[9.995, 0.32, -0.74]],
    velocity=[[80000., 10000., -55000.]],
    weight=[2e16],
    mass=2.,
    seed=17,
)
options = {"physics": physics, "ccd": 6e-14, "particle_dt": 2e-7}
updated, solve, step = advance_kinetic_neutrals(state, markers, **options)
write_kinetic_checkpoint("coupled.h5", updated, step.particles)
state, markers = load_kinetic_checkpoint("coupled.h5")
updated, solve, step = advance_kinetic_neutrals(state, markers, **options)
```

* Each row gives `(R, Z, phi)` in m, m, rad and physical velocity components
  in the corresponding local frame in m/s. Mass is in atomic mass units.
  Weight counts atoms. An optional boolean `active` vector excludes lost
  markers. The input arrays are left unchanged.
* To use a local hydrogenic [CCD table](charge_exchange.md#rate-lookup),
  set `options["ccd"] = jorex.read_ccd("adas/ccd96_h.dat")` after importing
  `jorex`. The callable uses SI density and electron temperature in eV.
* Supply a scalar coefficient in m³/s or a callable `ccd(ne_m3, te_ev)`
  accepting two vectors and returning a scalar or one value per eligible
  marker in m³/s. The callback receives corrected electron density in m⁻³
  and electron temperature in eV. A table using kelvin needs a conversion
  inside the callback. `ccd=None` disables exchange and random draws while
  retaining free flight.
* `particle_dt` is a maximum in seconds. The optional `tstep` overrides the
  normalized fluid step for both advances. With no particle limit there
  is one substep. Otherwise the code divides the full SI interval
  `step.fluid_dt` into `ceil(fluid_dt / particle_dt)` equal substeps.
* `step.exchanges`, `step.momentum` and `step.energy` give counts and signed
  transfers to the plasma per marker, summed over substeps. Momentum
  includes the local magnetic field dot product (T kg m/s). Energy is in J.
  `step.feedback` contains normalized `ChargeExchangeFeedback` coefficients.
  To obtain the orbit and feedback alone, call `evolve_neutrals` with
  the same physical arguments. The coupled call forwards solver options
  to `advance` and returns its fluid state and solve information first.
* The checkpoint is a new JOREX HDF5 file at a fluid step boundary. It
  stores the plasma, position, velocity, mass, weight, active mask and
  PCG32 state. Supply the same physical controls and solver settings when
  resuming. External callback state, solver caches and explicit draws
  are outside the checkpoint.

## Order of operations

The plasma is frozen for the particle interval. Each substep samples the
cubic fields and their derivatives at the current position, including the
real Fourier harmonics at the actual angle. The reconstructed flow is
converted to SI. Raw electron density must exceed 10¹⁴ m⁻³ and each raw
species temperature must exceed 1 eV. For shared T the species temperature
is half of T. Only positive weights enter the collision law. The corrected
ion temperature sets the thermal speed.

The event updates velocity and deposits the signed momentum and energy
at the **pre-push** position. Each load is normalized using the full fluid
interval. A zero-charge cylindrical Boris push gives straight flight in
Cartesian coordinates and rotates the velocity into the new local frame.
A Newton iteration follows neighbouring elements, with a fresh inverse
map at collapsed polar edges. Crossing an open edge deactivates the
marker and retains its last pushed state, including transfers already made.
These coordinates are the substep endpoint. Exact wall-hit times, reflection,
recycling and wall geometry separate from the mesh are unsupported. Reduce
the substep for large jumps. An unresolved inverse map or a drift through
the cylindrical axis raises an error.

The projection scatters each event onto the 16 scaled cubic basis functions
and the constant, cosine and sine tests. It assembles the cylindrical mass
matrix using 4 × 4 Gauss points, the measure `R jac ds dt` and shared mesh
indices, including polar-axis ties. The default `filter_hyper=1e-10` adds
the integral of the product of poloidal cylindrical Laplacians, as in
`particles/diagnostics/mod_uncoupled_projection.f90`. Use zero for the
pure mass matrix. The same sparse factorization serves both fields and
all harmonics, with toroidal norms 2π for the constant and π otherwise.
The projection has natural boundaries. The subsequent implicit plasma
step uses the projected fields in the parallel momentum and shared or ion
pressure rows. Charge exchange preserves marker weight and gives no
direct density or electron energy source.

## Scope and randomness

This host-side path uses JAX for the local event and SciPy for the
projection. It does not run a full kinetic namelist, read JOREK particle
restart files or implement injection, ionization, recombination, radiation,
charged trajectories or neutral-neutral scattering. In particular, there is
no ionization weight loss, binding-energy cost or particle source in this
step. Supply surviving neutral weights. The existing fluid namelist guard
still rejects enabled kinetic groups. Model 750, linear evolution, independent
filters per harmonic and parallel projection filters are unsupported.

The PCG32 stream consumes eight draws per eligible marker, including rejected
events. This agrees with JOREK's stream 1 for the single-marker comparison.
For multiple markers JOREX draws in substep order, then input row order.
JOREK can loop over substeps within each marker and assign separate streams
to OpenMP threads. Do not expect identical random assignments across those
schedules. For deterministic event controls, pass `uniforms` of shape
`(substeps, markers, 5)` or `(substeps, markers, 8)` in [0, 1]. This bypasses
the generator. The first five values control acceptance and thermal sampling.

## Pinned comparison

[The standalone driver](../tools/capture_kinetic_neutrals.f90) calls
`evolve_particle_group`, `project_only` and `jorek_timestep_action%do`
from JOREK `638fdb26833e6369143ccdd49384cefa8d14027b`. It constructs four
rectangular elements, seven plasma fields, a mean and two signed first
harmonics. It sets fixed fluid boundaries on all sides and a synthetic
constant CCD spline in memory. One rank owns a particle. Both MPI ranks
solve the projection and the fluid system with MUMPS. The comparison uses
the unmodified upstream routines. No atomic data file is needed.

In four substeps over 7.2479337813 × 10⁻⁷ s the marker exchanges three
times and gives the plasma −4.87188351 × 10⁻⁶ T kg m/s and +0.29552389 J.
At the central node the enabled-minus-disabled mean temperature increment
is +1.11847425 × 10⁻⁸ and the mean parallel-flow increment is
−1.55961762 × 10⁻⁷ in normalized units. On CPU the largest absolute error
divided by the corresponding field peak was below 1.6 × 10⁻¹³ for both
projections and 2.4 × 10⁻¹³ for the fluid response. These comparisons cover
all nodes, derivatives and harmonics. The separate-temperature and polar
tests check local sampling and integrated loads independently. The full
Fortran comparison uses shared T on the rectangle.

To regenerate the [fixture](../tests/data/kinetic_neutrals.npz), prepare
a clean pinned JOREK checkout with `Makefile.inc` for Model 600, MUMPS,
FFTW and HDF5. Keep the pinned defaults for rho, vpar, shared T,
`n_tor=3`, `n_period=1`, `n_plane=4` and no fluid neutrals. The capture
used GNU Fortran, Open MPI, default real and double precision of eight
bytes, `-O1 -ffp-contract=off` and floating-point traps for invalid
operations, division by zero and overflow on the driver. From the JOREX
root with an absolute `JOREK` path, run

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -s unlimited
jorex=$PWD
cp tools/capture_kinetic_neutrals.f90 "$JOREK/"
make -C "$JOREK" -j2 capture_kinetic_neutrals
work=$(mktemp -d)
cd "$work"
for case in on off mass
do
    mkdir "$case-r"
    (cd "$case-r" && mpirun -np 2 "$JOREK/capture_kinetic_neutrals" "$case" \
        < "$jorex/tests/data/kinetic_neutrals.input" >log 2>&1)
done
```

Run this extraction in the same temporary directory. The `off` control
retains the drift. The `mass` control disables projection smoothing.

```python
from pathlib import Path
import numpy as np

data = {}
for case in ("on", "off", "mass"):
    log = Path(case + "-r/log").read_text()
    assert not any(flag in log for flag in ("ERROR RETURN", "NaN", "Infinity", "SIGFPE"))
    for tag in ("PARTICLE", "SOURCE", "FLUID"):
        rows = [line.split()[-6:] for line in log.splitlines() if line.startswith(tag + " ")]
        a = np.array(rows, float)
        assert np.isfinite(a).all()
        if tag == "PARTICLE":
            out = a.reshape(6)
        else:
            out = a.reshape(9, 4, 2, 3).transpose(2, 0, 3, 1)
        if case != "mass" or tag == "SOURCE":
            data[case + "_" + tag.lower()] = out
np.savez_compressed("kinetic_neutrals.npz", **data)
```

Compare the resulting arrays with the saved fixture. Run
`python -m pytest tests/test_kinetic_neutrals.py tests/test_charge_exchange.py`
from the JOREX root. The coupled test also continues a second fluid step
both directly and from the checkpoint, including another exchange.
