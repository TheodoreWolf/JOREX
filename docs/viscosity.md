# Viscosity and hyperdiffusion

JOREX follows the active FFT element equations at JOREK revision
`638fdb26833e6369143ccdd49384cefa8d14027b`. Coefficients and temperatures
use JOREK units. The two temperature switches below default to false and
work independently of `eta_T_dependent` and `visco_T_dependent`.

| Model | `eta_num_T_dependent` and `visco_num_T_dependent` | Implicit temperature column from hyperdiffusion |
| --- | --- | --- |
| 199 | Constant coefficients only | None |
| 303 | Multiply by `(min(Tcorr, T_max_eta) / T_0)^(-3/2)` | None |
| 401 | Multiply by `(Tecorr / Te_0)^(-3)` | Hyper-resistivity in the Te column |
| 600, combined T | Multiply by `(Tcorr / T_0)^(-3)` | Hyper-resistivity in the T column |
| 600, separate Ti and Te | Multiply by `(Tecorr / Te_0)^(-3)` | Hyper-resistivity in the Te column |
| 710 and 750 | Constant coefficients only | None |

In Python, set `eta_num` and `visco_num` on `ReducedMHD` and enable the
switches on `ParallelFlow`. The namelist reader rejects enabled switches
in models that use constants. The full MHD models retain their existing
sign conventions for magnetic hyperdiffusion.

## Model 600 flux profiles

For a single-temperature restart, these entries add density and heat
diffusion in the core, restrict hyper-resistivity to the core and scale
hyperviscosity with temperature.

```fortran
&in1
  restart = .true., nstep_n = 2, tstep_n = 180.
  eta_num = 1.d-10, eta_num_psin_dependent = .true.
  eta_num_prof = 0.65, 0.12
  visco_num = 2.d-10, visco_num_T_dependent = .true.
  D_perp_num_tanh = 3.d-9, D_perp_num_tanh_psin = 0.45
  ZK_perp_num_tanh = 2.d-9
/
```

Let `s` be the local normalized poloidal flux and
`H(s,c,w) = (1 - tanh((s-c)/w))/2`. JOREX samples the fields on every
toroidal plane at each Gauss point.

- `eta_num_psin_dependent` selects `eta_num * H` and takes precedence over
  `eta_num_T_dependent`. The first two entries of `eta_num_prof` give the
  center and width, defaulting to 0.8 and 0.03. The Fortran array has ten
  slots and the equation reads only two. In Python, supply the pair as
  `ModularTransport(eta_num_prof=(0.65, 0.12))` to enable the profile.
- For each quantity `X`, the coefficient is `X + X_tanh * H`.
  `X_tanh_psin` and `X_tanh_sig` default to 0.3 and 0.1. Active widths
  must be positive. A negative amplitude reduces core diffusion and can
  reverse its sign if its magnitude exceeds the base value.
  In Python, supply `X_tanh=(amplitude, center, width)` in lower case on
  `ModularTransport`.
- Use `D_perp_num` for density and `ZK_perp_num` for combined temperature.
  Their Python base values live on `ParallelFlow`. For split Model 600
  use `ZK_i_perp_num` and `ZK_e_perp_num` and their own profile keys.
  Their Python bases live on `ModularTransport`. Model 401 retains one
  `ZK_perp_num` for both species.

## Equations and limits

The reduced induction load contains `+eta_num * grad(v)·grad(j)`. The
momentum load contains `-visco_num * lap(v) * lap(w)`. Density, temperature
and parallel flow use `-R * coefficient * lap(v) * lap(field)`, with the
cylindrical poloidal Laplacian. Each load includes the element Jacobian
and time step. The corresponding implicit block is the negative trial
variation times theta. The flux profiles and hyperviscosity stay fixed in
that variation. The temperature-dependent hyper-resistivity slope in 401
and 600 is `-3 * eta_num_effective / Tcorr`, using Te where appropriate.
Outer JAX derivatives still see the background dependence of all profiles.

Model 600 uses `corr_neg_temp(T)` or `corr_neg_temp(2*Te)/2` and replaces
the temperature by `T_min` when the raw value is smaller. The prescribed
slope vanishes below this limit. The upper limit `T_max_visco` applies to
ordinary viscosity and viscous heating. Neither numerical coefficient
uses this cap. Model 750 compares the raw temperature to the viscosity
limits before applying its `1e-12` continuation inside the interval.
The prescribed viscosity slope stays active at equality and is zero
outside. In full MHD, the physical derivative through the continuation
is separate from the prescribed implicit slope.

The reference branches are in `models/model303/mod_elt_matrix_fft.f90`
(lines 680–701), `models/model401/mod_elt_matrix_fft.f90` (672–695, 1298),
`models/model600/mod_elt_matrix_fft.f90` (1171–1291, 2415–2424) and
`models/mod_plasma_functions.f90` (243–270, 333–395). The Model 750
viscosity routine accepts a cap, but the pinned Model 750 namelist omits
`T_max_visco`. JOREX also exposes it as a Python setting.

## Reference checks and scope

Run `python -m pytest -q -s tests/test_viscosity.py` to check the
coefficients, element variations, limits and signed responses. Each
response subtracts a constant-coefficient control from the profiled
solution after two steps, separately in JOREK and JOREX. The test bounds
the relative Euclidean error for each listed field over every node,
degree and Fourier slot. It uses ten upstream runs, including two
single-switch comparisons.

| Restart under `tests/data/trajectories` | Profile changes | Signed fields | Largest relative error on CPU |
| --- | --- | --- | ---: |
| `wave_303` | Both temperature switches | ψ, ω | 7.04e-10 |
| `exchange_401` | Both temperature switches | ψ, ω | 6.86e-11 |
| `transport_600` | Only temperature-dependent hyper-resistivity | ψ, j | 1.94e-7 |
| `transport_600` | Both switches, flux override, density and heat profiles | ψ, ρ, T | 5.45e-8 |
| `species_600` | Only temperature-dependent hyperviscosity | u, ω | 6.77e-7 |
| `species_600` | Both switches and separate heat profiles | ψ, ω, Ti, Te | 3.33e-7 |

To regenerate `tests/data/hyperdiffusion.npz`, build the corresponding
pure-plasma models with five Fourier slots, eight planes and one period.
Use three MPI ranks, one OpenMP thread and MUMPS. For each run, copy the
listed `initial.h5` to a fresh directory as `jorek_restart.h5`. Start with
the adjacent `input`, set `nstep_n=2`, `eta_num=1e-10` and `visco_num=2e-10`,
and retain the original step size. Set `T_max_eta=6e-7` for `wave_303`.
For `species_600` set `ZK_i_perp_num=1e-10` and `ZK_e_perp_num=3e-10`.
These are the controls. Repeat from the same initial file with each set
of overrides in `_CASES` in the test. Read `values[()].T` from each
`jorek000002.h5`. Save `(profiled - control)[..., indices]` for the
specified field indices under each `{base}_{name}` key.

These comparisons cover fixed-boundary limiter plasmas. The flux profiles
use the [private-region mapping](transport-cutoffs.md) on diverted grids.
Model 401 uses `T_min` for both numerical coefficients below the X-point
temperature threshold and sets the implicit slope to zero. These branches
have analytic checks. Loss of the magnetic axis remains unsupported. The ordinary full MHD
viscosity limit tests use manufactured point states. Model 750 also supports
[pressure-based shock capturing](stabilization.md) without neutrals or impurities.
Alternate viscous tensors remain unsupported.
