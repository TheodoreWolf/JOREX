# Synthetic measurements and IMAS exchange

## Sample a discharge

The example uses the reduced Model 303 wave case and the normalization in
its namelist. It reads a checkpoint and calculates a local Thomson sample,
an interferometer line density and the signed Faraday rotation along a ray.

```python
from pathlib import Path
import jorex

case = Path("tests/data/trajectories/wave_303")
state = jorex.load_restart(case / "initial.h5")
config = jorex.load_namelist(case / "input", state)
units = jorex.ProfileUnits(config.central_density, config.central_mass, config.physics.f0)
first, second = (9.7, 0.2, 0.08), (10.5, 0.25, 0.1)
ne, te = jorex.thomson_profiles(
    state, [first], central_density=units.central_density, f0=units.f0
)
signal = jorex.synthetic_chord(
    state, first, second, central_density=units.central_density, f0=units.f0,
    wavelength=1e-4,
)
print(ne, te, signal.line_density, signal.rotation)
```

Positions use (R, Z, φ) in metres and JOREK radians. Central density is in
10²⁰ m⁻³ and mass in atomic mass units. Omit F₀ for full MHD. Ideal point
measurements report electron density in m⁻³ and temperature in eV. Single-T
states assume equal ion and electron temperatures. The default conversion
assumes a singly charged main ion. For evolving impurities, pass an explicit
`electron_density(sample)` that incorporates the charge state and returns
m⁻³. A negative or nonfinite measurement raises a value error.

The optical path is straight in Cartesian space. Intersections with the
toroidally swept cubic edges divide the ray into integration intervals.
Gauss quadrature evaluates the complete Fourier series inside each element.
Increase `order` to check convergence. A chord through the hole of a torus
can cross plasma twice. Only in-mesh segments contribute to the path length.
Line density has units m⁻². Positive rotation corresponds to a magnetic field
along the ray in the high-frequency cold-plasma approximation. Reversing
the endpoints flips that sign. Refraction and finite beam width are omitted.

For an optically thin, isotropic radiator, supply `emissivity(sample)` in
W m⁻³. The brightness is the path integral divided by 4π, in W m⁻² sr⁻¹.
Both callbacks receive a [FieldSample](../src/jorex/core/sampling.py).
The caller supplies the radiation model or calibrated emissivity.

## Exchange profiles and instrument data

Install `python -m pip install -e ".[imas]"`. The
[IMAS-Python netCDF backend](https://imas-python.readthedocs.io/en/stable/netcdf.html)
reads and writes local data entries. The code targets Data Dictionary 4.1.1.
IMAS remains optional for simulation and the sampling functions above.

```python
states = [state]
diagnostics = jorex.synthetic_ids(
    states, units, chords={"view": (first, second)}, points={"core": first},
    wavelength=1e-4,
)
jorex.write_imas_profiles("pulse.nc", states, units, diagnostics=diagnostics)
initial, = jorex.read_imas_profiles("pulse.nc", state, units)

import imas

with imas.DBEntry("pulse.nc", "r", dd_version="4.1.1") as entry:
    print(entry.get("interferometer").channel[0].n_e_line.data)
```

Give a sequence of states on one fixed mesh with strictly increasing times.
The output contains the plasma_profiles IDS and any requested instrument
IDSs. Chords enable interferometry. Supply a wavelength in metres for
polarimetry and a total emissivity callback plus `etendue` in m² sr for
bolometer powers in W. Points enable Thomson scattering. Individual
`plasma_profiles_ids`, `profiles_from_ids` and `synthetic_ids` calls work
with in-memory IDSs. The writer refuses to overwrite an existing file.

The [pinned JOREK exporter](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/communication/IMAS/mod_jorek2IMAS.f90)
defines the combined RZ and Fourier grid and DD4 sign conventions. The
first coefficient index runs over nodes within each harmonic. The second
index holds the value and three Bézier derivatives. The DD4 conversion
reverses the sine coefficients and transforms poloidal flux by −2π.
Reduced MHD writes the scalar electrostatic potential as `phi_potential = +F0 * u / t_norm`
so that `E = -∇Φ = -v × B` holds physically (unlike upstream `mod_jorek2IMAS.f90`,
which negates `fact_phi`; see [upstream issues](../UPSTREAM_JOREK_ISSUES.md)).
Full MHD additionally maps the physical velocity and vector potential.
The toroidal potential uses −A3/R with the derivative product rule at the
nodes. The equilibrium F profile comes from the template. For a single
impurity fluid specify `impurity=(A, Z)` in ProfileUnits.

The reader checks grid geometry, normalization metadata for JOREX files,
species and coefficient shapes. For reduced-MHD files not written by JOREX,
pass `phi_potential_sign="jorek"` (pinned `mod_jorek2IMAS.f90` sign) or
`phi_potential_sign="physical"` (`Φ = +F0 * u / t_norm`) to `read_imas_profiles`
or `profiles_from_ids`. It initializes fresh integration history
on a matching template. Use a JOREX checkpoint to continue a Gear history
or particle simulation. The bridge assumes consecutive toroidal harmonics,
axisymmetric cubic geometry and a conforming grid. It does not reconstruct
an arbitrary IMAS mesh, infer a temperature closure, or convert a DD3 file.

[Measurement tests](../tests/test_synthetic.py) compare both temperature
layouts against JOREK postprocessing and exercise signed paths, analytic
integrals, refinement and a disabled sine mode. [Exchange tests](../tests/test_imas.py)
read back all six model families through the real netCDF backend, check SI
values and signs independently, and verify all four instrument IDSs.
