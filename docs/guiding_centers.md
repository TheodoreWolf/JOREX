# Model 600 guiding centers and mixed particle groups

`ParticleTracker` advances named populations through the same frozen plasma
interval. It sums the electron loads before one REP projection, adds neutral
charge-exchange rates, and takes one implicit fluid step. The next interval
uses the resulting fields. A group can contain relativistic electron or ion
guiding centers, [full-orbit electrons](kinetic_runaways.md) or
[hydrogenic neutrals](kinetic_neutrals.md).

## Start a run

This example uses the shared-temperature Model 600 restart included in the
repository. The electron guiding centers contribute to the plasma solve. The
helium ions are test particles.

```python
from pathlib import Path
from jorex import GuidingCenters, ParticleTracker, load_namelist, load_restart

data = Path("tests/data")
state = load_restart(data / "trajectories/transport_600/initial.h5")
physics = load_namelist(data / "kinetic_runaways/control", state).physics
groups = {
    "beam": GuidingCenters.from_energy(
        state, [[9.95, 0.32, -0.74]], f0=physics.f0,
        kinetic_ev=2.1e6, pitch=0.76, weight=2e14,
        collisions=True, radiation=True, rep=True, seed=7,
    ),
    "helium": GuidingCenters.from_energy(
        state, [[10.13, 0.41, -0.34]], f0=physics.f0,
        mass=4.0, charge=2, kinetic_ev=20000, pitch=-0.5,
        weight=2e14, collisions=True, seed=17,
    ),
}
tracker = ParticleTracker(state, physics=physics, tstep_particles=5e-11)
state, solve, step = tracker.advance(state, groups, tstep=0.004, batch_size=8)
print(step.groups["beam"].p, step.substeps)
tracker.write_checkpoint("groups.h5", state, step.groups)
tracker, state, groups = ParticleTracker.from_checkpoint("groups.h5", physics=physics)
```

* Use `tracker.track(state, groups, ...)` to get only a `ParticleStep`. Use
  `feedback=False` in `advance` for an independent fluid control. The latter
  still returns the marker evolution, `moments`, `charge_exchange` and the
  per-group `neutrals` diagnostics. Inputs stay unchanged on failure.
* The fluid `tstep` is normalized. The `tstep_particles` limit is in seconds.
  Override individual limits at each call with e.g.
  `particle_dt={"full": 1e-12, "helium": 1e-9}`. Use small enough steps to
  resolve the fastest active process, including gyromotion for full orbits.
  A group's substep count is the ceiling of the SI interval divided by its limit.
* For neutrals pass a mapping such as `ccd={"fuel": read_ccd(path)}` to
  `track` or `advance`. Omitted neutral groups free stream. The projection
  uses the shared `filter_hyper` setting. The extra perpendicular and
  parallel filters only affect electron moments.
* The checkpoint stores the common mesh, group names, states, RNG streams,
  projection flux and tracker defaults. Supply the same fluid physics,
  per-call step limits, CCD rates and solver options when resuming.
  The file must be new. Loading only the plasma requires `allow_particles=True`.

## Initialization and units

Each position is (R, Z, φ) in metres and radians. The toroidal angle increases
clockwise as seen from +Z. Weights count particles over the whole torus.
`GuidingCenters.from_energy` accepts a scalar or one value per marker for
kinetic energy in eV, pitch cosine p∥/|p| and weight. Mass is in atomic mass
units, and charge is a signed, nonzero integer in units of e. The default
species is the electron. For a presampled group, `GuidingCenters(x, p, weight)`
uses two momentum columns, p∥ in u m/s and μ = p⊥²/(2m|B|) in u m²/(s² T).
`GuidingCenters.from_jorek(path, group="fast")` reads the corresponding
`particle_gc_relativistic` restart group. Each group has one mass and charge.

`RunawayParticles.from_energy` accepts the same position, kinetic energy, pitch
and weight inputs for electrons. The optional `std_ev` specifies a Gaussian
energy spread. The seed controls these draws and uniform gyro angles. Supply
`gyrophase` in radians to fix them. The initializer rejects negative energy draws
and returns Cartesian momentum at the supplied **particle** positions. Specify
the spatial distribution and weights explicitly in both initializers.

## Dynamics and scope

The six-stage, fifth-order Cash–Karp step uses the relativistic
[Cary–Brizard equations](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/particles/pushers/mod_gc_relativistic.f90#L570-L600).
Each stage reconstructs the electric field, B, ∇|B|, curl of the unit
field b and ∂b/∂t on the cubic mesh using the physical Fourier modes. The
second derivatives include the curvature of the element map. Both the
inductive electric field and ∂b/∂t use the flux increment divided by the
duration of the step that produced it. At startup they use the requested
interval, following the [full-orbit convention](kinetic_runaways.md).
Avoid the collapsed polar edge. If an intermediate stage leaves the mesh,
the marker becomes inactive at its last accepted position. Its pre-push
deposit is retained.

* `radiation=True` adds JOREK's zeroth-order synchrotron reaction to the
  p∥ and μ equations at each stage. Without this term or collisions, μ is
  invariant. The radiation operator omits field-gradient corrections.
* `collisions=True` applies a relativistic Euler–Maruyama Coulomb kick after
  each successful guiding-center push. The ambient Maxwellian electrons and
  singly charged ions use the local corrected density and temperatures. The
  shared temperature is split equally. Ti and Te are gathered separately
  for split-temperature states. The code integrates JOREK's L0 and L1
  functions on a thermal scale instead of interpolating a table. It follows
  the pinned code's signed test charge in the impact parameter and its
  reflection at normalized momentum 0.0001 and pitch ±1. Excessive pitch
  overshoot (`|ξ| > 2`) emits a `RuntimeWarning` and deactivates only the
  offending marker(s), matching JOREK instead of aborting the other groups.
* Each scattering marker consumes one eight-draw PCG32 block per successful
  substep. The first two uniforms give independent signs. Give independent
  groups distinct seeds. The stream replays exactly in JOREX. The upstream
  intrinsic random stream differs.
* `rep=True` opts electrons into gyrophase-averaged pressure and current
  feedback. The deposited toroidal velocity is (p∥/γm)bφ. This lowest-order
  model omits finite gyro-radius displacement and drift currents. The
  pressure components are p∥²/(γm) and μ|B|/γ per particle in SI units.
  Full-orbit groups always contribute their [usual REP loads](kinetic_runaways.md).

This host path uses a fixed cubic Model 600 mesh without hanging nodes or
fluid neutrals. The scattering law assumes one fully ionized hydrogenic
background and parallel flow. It excludes partial screening, fluid impurities,
neutral collisions and inter-marker collisions. Ion guiding centers have
no pressure feedback. Synchrotron and Coulomb energy exchanges have no
separate plasma source. The full-orbit pusher remains collisionless.
Use the Python API for kinetic settings.

## Independent JOREK comparison

The [driver](../tools/capture_guiding_centers.f90) uses JOREK revision
`638fdb26833e6369143ccdd49384cefa8d14027b` with three real Fourier slots,
four planes, one period and a shared temperature. The 2.1 MeV electron at
pitch 0.76 crosses an element edge in the first 4 ns. A nonzero stored
flux increment drives both ∂b/∂t and the inductive electric field.
The [tests](../tests/test_guiding_centers.py) compare the following.

1. The 16-step orbit with and without radiation agrees within 2e-15 relative
   error in all five coordinates on the reference CPU.
2. An explicit Coulomb kick at p/(mc) = 4, Te = 1000 eV, Ti = 500 eV and
   n = 1.25e20 m⁻³, with signs (+1, −1), agrees to 2e-13 relative tolerance.
   This probes the upstream scaled-Bessel branch.
3. Three coupled steps and a separate feedback-off trajectory advance freely.
   JOREK's REP deposition takes full orbits. The driver supplies two
   colocated, equally weighted samples with opposite perpendicular momenta
   at the guiding center before each push, then discards their full-orbit
   endpoints. Their three moments integrate the gyro angle exactly. The
   upstream projection and fluid timestep use those loads. The GC itself
   uses the upstream radiating pusher. The control zeros the assembled
   loads. Across all steps, nodes, harmonics and spatial derivatives, peak
   errors divided by the peak of each reference field were below 1.4e-13
   for the three moments, 9.8e-11 for the signed driven-minus-control ψ
   increment and 2.4e-13 for the signed u increment.

An independent refinement test tracks both signs of parallel momentum over
40 ns. Halving the substep reduces the trajectory error by about a factor of
32, consistent with fifth-order convergence. The mixed-group restart, ion
scattering and full-orbit initialization checks are separate JOREX controls.
They do not establish JOREK parity for a multi-species run with stochastic events.

### Regenerate the archive

Use the [Model 600 build](kinetic_neutrals.md#pinned-comparison) with MUMPS
and set `JOREK` to its absolute directory. Use **two ranks** for the two
Fourier families. Allocate the time history for at least four scheduled
steps before initialization. The driver takes three of these steps.

```bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ulimit -s unlimited
cp tools/capture_guiding_centers.f90 "$JOREK/"
make -C "$JOREK" -j2 capture_guiding_centers
work=$(mktemp -d)
sed 's/nstep_n=2/nstep_n=4/' tests/data/kinetic_neutrals.input > "$work/input"
cd "$work"
for run in on off
do
    mkdir "$run"
    (cd "$run" && mpirun -np 2 "$JOREK/capture_guiding_centers" "$run" < ../input > log 2>&1)
done
```

Run this in the same temporary directory and compare the arrays with
[the fixture](../tests/data/guiding_centers.npz).

```python
from pathlib import Path
import numpy as np

data = {}
for case in ("on", "off"):
    lines = Path(case, "gc.dat").read_text().splitlines()

    def rows(tag, width):
        return np.array([r.split()[-width:] for r in lines if r.startswith(tag + " ")], float)

    data[case + "_orbit"] = rows("COUPLED", 5)
    data[case + "_fluid"] = rows("FLUID", 6).reshape(3, 9, 4, 2, 3).transpose(0, 3, 1, 4, 2)
    if case == "on":
        data["moments"] = rows("MOMENT", 9).reshape(3, 9, 4, 3, 3).transpose(0, 3, 1, 4, 2)
        data["orbit"] = rows("ORBIT", 5).reshape(2, 17, 5)
        data["collision"] = rows("COLLISION", 2).reshape(2)
np.savez_compressed("guiding_centers.npz", **data)
```
