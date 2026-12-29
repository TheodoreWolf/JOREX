# Closed-surface stellarator reduced MHD

The [host solver](../src/jorex/stepping/stellarator.py) starts from a formatted
GVEC export, reconstructs a reduced magnetic field following JOREK Model 180
and advances the single-temperature equations of Model 183. It uses JOREX
cubic Bézier elements, real Fourier bases and JAX differentiation of the weak
form. Use small meshes for this coupled SciPy direct solve.

## Run the included five-period case

Run from the checkout with NumPy, SciPy and JAX installed. The example uses
a prescribed signed F0 of −2.4 T m so the background toroidal field is
positive in JOREK's convention. Only the plasma spectrum is truncated to
physical modes 0 and 5. The geometry retains 0, 5 and 10.

```bash
PYTHONPATH=src JAX_PLATFORMS=cpu python - <<'PY'
import numpy as np
from jorex.core.fourier import Spectrum
from jorex.io.gvec import read_gvec
from jorex.models.model183 import StellaratorPhysics
from jorex.stepping.stellarator import Stellarator

gvec = read_gvec("tests/data/stellarator/helical.dat")
sim = Stellarator(gvec, f0=-2.4, spectrum=Spectrum(3, 5), n_plane=9)
p = StellaratorPhysics(eta=1e-5, eta_ohmic=8e-6, visco=2e-6, k_par=1e-3)
state = sim.initial
print("volume", sim.grid.weight.sum())
for dt in (0.001, 0.0012, 0.0008):
    state = sim.step(state, dt, p, gear=True)
    magnetic, velocity = sim.fields(state)
    kinetic = 0.5 * sim.sample(state.values)[:, 0, 4] * (velocity**2).sum(axis=1)
    print(state.time, sim.grid.weight @ kinetic, np.max(np.linalg.norm(magnetic, axis=1)))
PY
```

The full volume is about 1.55285 m³. By time 0.003 the integrated
kinetic energy is about 5.28 × 10⁻¹³ in normalized units.

Time and transport coefficients use the normalized equation units. The
initial density defaults to one. Temperature is μ₀ times pressure in Pa
divided by normalized density. The state holds the global degree and then
harmonic in its first index. Use `sim.nodal(state.values)` to expand to
`[node, harmonic, degree, variable]`. Fields are Ψ, Φ, zj, w, ρ, T and
optionally vpar. Set `with_vpar=False` for the six-field reduction.
Ψ and zj use the **equation** normalization. JOREK divides its restart Ψ
and zj by F0 before evaluating the equations.

## Data and geometry

[read_gvec](../src/jorex/io/gvec.py) reads the 48 named Fourier blocks of
`convert_gvec_to_jorek` plus an optional complete set of 12 B_vac blocks.
Use the converter's default Fourier output. Native spline states, VMEC
NetCDF and converter 3D test output require conversion first. Supply the
converter's radial extent as `bloating_factor` when it differs from one.

* The file varies fastest in poloidal index, then radius and harmonic. Each
  scalar has value, s, θ and mixed derivatives. The importer multiplies
  first derivatives by Δs/3 or Δθ/3 and the mixed derivative by Δs Δθ/9.
  It retains A, B and J in cylindrical R, Z, φ order, and the mean pressure.
* File harmonics are sine 1…N then cosine 0…N. Coordinate data evaluate
  with **negative** sine. Evolving fields have positive sine. Both use the
  packed order mean, cosine 1, sine 1, … in memory. `n_coord_tor` can
  truncate the import to an odd number of coefficients.
* [HarmonicMesh](../src/jorex/core/geometry3d.py) supplies `section(phi)` as
  a CubicMesh. ToroidalQuadrature maps gradients and second derivatives
  on the moving sections. In particular the physical third component is
  (fφ − Rφ fR − Zφ fZ)/R. Quadrature uses four Gauss points per local
  direction and uniform planes, with weights normalized to a full torus.
  The simulation period count must divide the field period count. Explicit
  sparse physical modes are supported. Increase planes to check aliasing.
* At the magnetic axis the importer averages the coordinate values and
  zeros the poloidal tangent. By default the solve shares the axis value, suppresses
  the angular derivative and keeps separate radial and mixed coefficients.
  `fix_axis_nodes=True` also suppresses the mixed offsets in the element map.

## Physics and limits

With B_vac data the solver interpolates that field and differentiates its
squared magnitude. Otherwise give the signed `f0` (VMEC rbtor for a device
case). A Neumann Laplace solve for χ = −F0 φ + periodic correction enforces
weak tangency and zero divergence. The constant gauge is pinned. The
solver integrates the GVEC magnetic field by parts to recover
zj = −∇χ·curl(B)/|∇χ|² and solves the weighted perpendicular elliptic
equation for Ψ. It assumes a closed boundary with no current cutoff.
A reduced projection can leave a finite force imbalance.

The [weak equations](../src/jorex/models/model183.py) use
B = ∇χ + ∇Ψ × ∇χ and v = ∇Φ × ∇χ/|∇χ|² + vpar B. They include induction,
projected perpendicular and parallel momentum, current and vorticity
constraints, continuity and pressure. Constant coefficients control
resistivity, Ohmic heating, anisotropic particle and thermal transport,
viscosity and hyperdiffusion. `subtract_equilibrium=True` subtracts the
initial ρ and T in transport. A linearized theta step defaults to implicit
Euler. `gear=True` uses the previous accepted increment and timestep after
the first step. Wall values and poloidal tangents are fixed for all fields.
The solver rejects nonpositive density or temperature at quadrature.

This path has no two-temperature exchange, prescribed sources, temperature
dependent coefficients, Dommaschk fit, open-field or sheath boundaries,
native stellarator restart, CLI or device rollout. It keeps the full
cylindrical Laplacian and scales all history derivatives for variable dt.
The pinned Model 183 FFT assembly omits the second φ derivative in
stabilization and leaves the raw φ history derivative unscaled. The full
executable comparison below uses constant timesteps and no hyperdiffusion.
Variable Gear and hyperdiffusion have equation-level checks only. A W7-A
device case remains unverified.

## Reference and reproduction

The [input](../tests/data/stellarator/helical.ini) describes a small rotating
elliptical boundary. GVEC 1.5.1 (PyPI source distribution, GNU Fortran 13.3,
serial BLAS and LAPACK) reached the requested tolerance after 2,630 iterations.
The [converter output](../tests/data/stellarator/helical.dat) retains all
numeric records. Trailing whitespace was stripped. The deliberately coarse
3 × 8 export is an interface and evolution test. It is unsuitable for mode
growth predictions. To regenerate from the fixture directory with GVEC and
its JOREK converter on PATH, run

```bash
gvec helical.ini
convert_gvec_to_jorek -r 3 -p 8 helical_State_0000_00002630.dat helical.dat
```

Use the final state from your build if the stopping iteration differs.
The [capture script](../tools/capture_stellarator.py) compiles the unmodified
importer and equation sources from JOREK revision
`638fdb26833e6369143ccdd49384cefa8d14027b`. From the repository root run

```bash
PYTHONPATH=src JAX_PLATFORMS=cpu python tools/capture_stellarator.py /path/to/JOREK
PYTHONPATH=src JAX_PLATFORMS=cpu python -m pytest -q tests/test_stellarator.py
```

The [import driver](../tools/gvec_driver.f90) supplies storage to
`communication/mod_import_gvec.f90`. The [equation driver](../tools/stellarator_driver.f90)
evaluates the expanded trees of `models/model183/mod_equations.f90`
and `models/mod_semianalytical.f90` on independent test and trial values,
three physical derivatives and a Laplacian. It uses unit R with the metric
already included in those five inputs. The [capture](../tests/data/stellarator/model183.npz)
contains the import, two general point systems and all signed increments for
three variable Gear steps with transport enabled and disabled. JOREX
supplies the vacuum and initial solves, physical derivatives, assembly,
constraints and linear solve for both trajectories. Each run advances freely.
[Tests](../tests/test_stellarator.py) also verify analytic derivatives on a
moving grid and fourth-order volume convergence under poloidal refinement.
In the fixture the reduced projection leaves about 9.6% of the vacuum-only
squared magnetic-field error against the GVEC field, with the residual
orthogonal to the recovered plasma field under volume quadrature.

## Independent Model 180 and 183 executable comparison

Use `Stellarator(gvec, f0=-2.4, spectrum=Spectrum(3, 5), n_plane=12,
jorek_compatibility=True)` with the default `read_gvec` settings to match
the reference discretization. This retains angular field offsets at the
collapsed axis just as JOREK does with `force_central_node=.true.`,
`fix_axis_nodes=.false.` and `treat_axis=.false.`. Those offsets allow
angular variation along an edge of zero physical length. The default
JOREX constraint avoids that ambiguity. Compatibility mode also integrates
the Neumann load on the wall using four Gauss points per edge. Integration
by parts gives the default volume formulation in the continuum, but finite
quadrature changes the result.

The [independent capture](../tests/data/stellarator/model183_run.npz)
uses the full JOREK executables at the revision above. JOREK imports the
converter output, computes χ, density, temperature, Ψ and zj, then writes
a restart using the [Model 180 input](../tests/data/stellarator/model180.in). Two fresh
Model 183 processes load that restart and take three implicit Euler steps
of 0.001 each. The [transport run](../tests/data/stellarator/model183.in)
and [ideal control](../tests/data/stellarator/model183_ideal.in) both
disable the default heat and particle sources. JOREX starts independently
from the converter file, using its own startup, assembly and direct solve.
The test uses the captured χ only to check the vacuum field and its gradient.

Over both runs, the largest relative L2 error of a signed nodal increment,
measured separately for every step and field, was 2.76 × 10⁻⁵ in density.
Splitting each field into mean, cosine and sine gave a maximum of
2.56 × 10⁻⁴ in the small ideal mean temperature increment. The corresponding
maximum for the transport-minus-ideal difference was 4.66 × 10⁻⁶.
The initial Ψ and zj agreed to within 4 × 10⁻¹³ in absolute nodal units.
These short runs test the coupled evolution on one coarse mesh.

### Reproduce the independent capture

Build each model in its own clean copy of the pinned source. The reference
used GNU Fortran 13.3, Open MPI 4.1.6, double precision, MUMPS, FFTW, HDF5,
OpenBLAS and `USE_BLOCK = 1` in a site-specific `Makefile.inc`. The GNU
build used `-O0 -ffp-contract=off -fallow-argument-mismatch -fdefault-real-8
-fdefault-double-8 -DFUNNELED -DWORLDWAR2` and removed the Intel-only
`-heap-arrays` flag. With `model` set to 180 or 183, run

```bash
./util/config.sh model="$model" n_tor=3 n_coord_tor=5 l_pol_domm=0 n_plane=12 \
    n_period=5 n_coord_period=5 with_TiTe=.false. with_vpar=.true.
sed -i 's/ -heap-arrays//g' defaults.mk
if [ "$model" = 180 ]; then
    sed -i '/node_list%node(idx)%boundary = 0/a\    node_list%node(idx)%axis_node = .false.\n    node_list%node(idx)%chi_correction = 0.d0' communication/mod_import_gvec.f90
fi
make USE_DOMM=0 "jorek_model$model"
```

The two explicit initializations in the Model 180 importer are important.
The pinned code can leave axis flags undefined and add the Poisson solution
to uninitialized χ storage. In this build that caused an R-tree crash or
invalid restart. The extra assignments leave the imported coordinates and
equations unchanged. Model 180 also logged a nonfatal error opening the text
diagnostic `special_equilibrium_points.dat`. The comparison uses HDF5.
The Model 183 physics and importer sources are unmodified.

From the JOREX checkout with NumPy, h5py and the MPI runtime available, use
the [capture tool](../tools/capture_stellarator_run.py) with a fresh output
directory, the pinned source checkout and both binaries. It records binary
hashes, inspects the solver logs and checks each
increment against the successive restart values before saving the fixture.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_STACKSIZE=128M \
    python tools/capture_stellarator_run.py /tmp/new-stellarator-run \
    /path/to/JOREK /path/to/jorek_model180 /path/to/jorek_model183
PYTHONPATH=src JAX_PLATFORMS=cpu python -m pytest -q tests/test_stellarator.py
```
