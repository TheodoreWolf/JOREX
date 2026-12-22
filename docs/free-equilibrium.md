# Free-boundary Grad–Shafranov initialization for Model 199

`initialize_free_boundary` starts from a mesh, equilibrium profiles and a
[resistive STARWALL drive](vacuum.md). It solves for the mean poloidal flux
throughout the plasma, including the values and tangent coefficients on the
coupling contour. The mesh stays fixed. Use the returned plasma and wall
histories together for evolution.

## Run a limiter case

This example uses the [synthetic v6 response](../tests/data/vacuum_199/starwall-response.dat).
For a physical case, generate the response for the same oriented mesh contour
and node ordering. A matching node count alone cannot establish correspondence.

```python
from jorex import EquilibriumProfiles, FluxProfile, ReducedMHD, polar_mesh, volume_integrals
from jorex.io.starwall import read_starwall
from jorex.stepping.free_boundary import CurrentFeedback, initialize_free_boundary
from jorex.stepping.vacuum import FreeBoundary

mesh = polar_mesh(9, 8, 10.0, 0.0, 1.0)
shape = (-1.2, 0.0, 0.0, 0.05, 0.8)
profiles = EquilibriumProfiles(
    10.0,
    FluxProfile(1.0, 0.1, shape),
    FluxProfile(1e-6, 1e-8, shape),
    FluxProfile(1.173, 0.0, shape, (1.0, 10.0, 1.0, False)),
)
physics = ReducedMHD(equilibrium=profiles, theta=1.0, zeta=0.5)
response = read_starwall("tests/data/vacuum_199/starwall-response.dat")
drive = FreeBoundary(response, [0, 4], [[20000, -10000], [32000, -10000]])
start = initialize_free_boundary(
    mesh, physics, drive, tstep=2.0, n_tor=5, n_plane=8, tolerance=1e-11
)
eq = start.equilibrium
print(eq.axis_flux, eq.boundary_flux, eq.relative_residual, start.integrated_current)
state = start.state
for _ in range(3):
    old = state.plasma
    state = drive.advance(state, physics=start.physics)
    totals = volume_integrals(state.plasma, f0=start.physics.f0, flux_state=old)
    print(state.plasma.t_now, totals["Ip_tot_t"], totals["Wmag_tot_t"])
```

The PF columns follow `response.coil_names`. Supply signed JOREK v6 ampere-turns
in the positive φ convention. The static solve samples the table at time zero.
The three steps sample the PF source at times 0, 2 and 4. Calling
`drive.initialize` again without the solved wall potentials would discard the
initial coil field.

The profiles in `physics.equilibrium` supply F0, the two temperature scales,
the temperature slope and the FF′ core value in `start.physics`. For other
meshes, choose the Fourier layout and optional perturbations as for
[`initial_state`](startup.md). Include every physical slot in the response.

To target the equilibrium plasma current, pass
`feedback=CurrentFeedback(130000.0, proportional=0.5, integral=0.1, interval=4)`
and `relaxation=0.15` to the initializer. It returns a new `start.physics` with
the adjusted profiles and temperature scales. The input physics is unchanged.
Current control ends when the equilibrium converges.

## Static coupling

The implementation follows the pinned
[Grad–Shafranov element](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/element_matrix_GS_perturbation.f90),
[vacuum equilibrium](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/vacuum/vacuum_equilibrium.f90)
and [equilibrium iteration](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/equilibrium.f90).

Let T gather the mean boundary values and tangents in STARWALL order. M is the
cubic edge mass integrated against arc length with four Gauss points. The
evolution plane sum divides out. K integrates the two poloidal gradient products
with weight 1/R. The residual in the physical flux gauge is

```text
Y = pf_to_wall @ (μ₀ I_PF)
j = FF′ − R² d(ρT_plasma)/dψ
L_i = ∫ v_i j/R dR dZ
r = K ψ + L − Tᵀ M (EE₀₀ T ψ + EY₀ Y)
```

The reader already applies the STARWALL import factor 2π to EE. Each coil
current gets one factor of μ₀. The static solve uses the mean EE block and
the mean rows of EY. Wall decay and induction enter during evolution. The
returned `wall_curr` equals Y, with zero `dwall_curr` and `old_dpsibnd_vec`.
For the default vorticity seed the last Fourier slot retains the negative
projected stream function in the plasma increment, following
[initial_conditions.f90](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model199/initial_conditions.f90)
and [mod_poiss.f90](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/mod_poiss.f90).

A fixed-boundary Picard solution seeds the solve. The free iteration factors
`K − Tᵀ M EE₀₀ T` once, then subtracts the solution for r times
`relaxation = 1 − amix_freeb`. It recomputes the magnetic axis, cubic limiter
minimum and normalized profiles at each iteration. `psi_offset` corresponds to
`psi_offset_freeb`. With the offset removed from the seed's value degrees,
the boundary flux is the smaller of the limiter minimum and `-psi_offset`.
If the cap still sets the flux at convergence, the initializer raises an
error because evolution needs an actual limiter contact. A smaller offset
can place the cap above the limiter flux.

The reported error is ‖r‖₂ / ‖L‖₂ on all active rows including the contour.
JOREK stops on a mean absolute correction, so iteration counts can differ.
Failure to meet the tolerance within `max_iterations` raises an error.

### Current convention and feedback

`integrated_current` follows
[integral_current.f90](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/diagnostics/integral_current.f90)
and integrates the profile source j/R over the full mesh, divided by μ₀.
A minimum-flux axis gives a positive target in amperes. The time history
`Ip_tot_t` integrates the interpolated nodal current with the opposite sign.
On a coarse mesh the magnitudes can differ too.

With feedback enabled, accumulate the relative current error every iteration.
Every `interval` iterations multiply the existing factor by
`1 − proportional * error − integral * accumulated_error`. The factor scales
the original FF′ and temperature endpoints together, leaving the additive
FF′ perturbation unchanged. The solver also checks the relative current
error and the proposed fractional change against the tolerance. With
`feedback=None` the profiles remain prescribed, corresponding to zero gains
in the Fortran input.

## Reproduce the comparison

The [input](../tests/data/free_equilibrium_199/input) takes its profiles
and the feedback control case from
[freebound_equil_limiter_starwallcoils](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b/reg_tests/testcases/freebound_equil_limiter_starwallcoils).
It uses a 9 by 8 circular polar grid and the bundled two-coil synthetic
response. The upstream four-coil response is supplied separately from the
pinned source tree. These runs check the coupling on supplied operators.
They do not establish the accuracy of a physical device response.

Set `JOREK_199` to the absolute path of a one-rank build of JOREK
`638fdb26833e6369143ccdd49384cefa8d14027b` with Model 199, cubic elements,
`n_tor=5 n_plane=8 n_period=1 n_coord_tor=1 n_coord_period=1 l_pol_domm=0`,
FFTW, MUMPS and HDF5. The capture used unchanged physics and vacuum sources.
The generated build settings account for the `638fdb2-dirty` version label.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=tests/data/free_equilibrium_199
runs=$(mktemp -d)
for case in on off feedback; do
    mkdir "$runs/$case"
    cp "$D/input" tests/data/vacuum_199/starwall-response.dat "$runs/$case/"
done
sed -i 's/nstep = 3/nstep = 0/; s/%current = .*/%current = 0./; s/%pert=.*/%pert=0./' "$runs/off/input"
sed -i 's/nstep = 3/nstep = 0/; s/%pert=.*/%pert=0./; s/amix_freeb=0.50/amix_freeb=0.85/
s/FB_Ip_position=0./FB_Ip_position=0.5/
s/FB_Ip_integral=0./FB_Ip_integral=0.10\n n_feedback_current=4\n current_ref=0.13d6/' "$runs/feedback/input"
for case in on off feedback; do
    (cd "$runs/$case" && "$JOREK_199" < input > log)
done
python "$D/capture.py" "$runs" "$runs/reference.npz"
python -m pytest -q tests/test_free_equilibrium.py
```

The [tests](../tests/test_free_equilibrium.py) use the checked-in capture.
They compare the signed mean fields including derivative coefficients, the
change with PF power, axis location, flux span, current, wall initialization
and the three-step PF ramp. The reference results are

| Case | Axis ψ | Limiter ψ | Equilibrium current (A) | Profile factor |
| --- | ---: | ---: | ---: | ---: |
| PF off | −0.21397593 | −0.04248362 | 88638.834 | 1 |
| PF on | −0.20093118 | −0.03135210 | 87655.487 | 1 |
| PF on with feedback | −0.30300075 | −0.05149117 | 130000.000 | 1.47652225 |

At normalized time 6 the powered case reaches −89083.167 A and 33208.473 J
of poloidal magnetic energy. The synthetic response couples different
harmonics, so a balanced mean can still excite nonaxisymmetric fields.

## Scope

This Python host path assumes a smooth, single-contour, unrefined cubic
limiter with one minimum-flux axis and no private regions. It uses explicit
single-temperature Model 199 profiles and PF-only v6 matrices. Current
feedback requires analytic temperature and FF′ profiles. There is no axis
position controller, current fitting for individual coils, additional
limiter point, X-point search, area constraint, separate coil-field file
or free-boundary Newton iteration here. The standard namelist loader and
CLI remain unchanged. The Fortran input above is for reference generation.
