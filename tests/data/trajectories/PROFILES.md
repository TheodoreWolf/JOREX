# External field, potential and species heat profiles

Table paths are relative to the namelist. Each row gives normalized poloidal flux
$s=(\psi-\psi_{axis})/(\psi_{bnd}-\psi_{axis})$ and one value in simulation units.
Use increasing flux samples. Keep the same tables and physics input for continuation.

## Toroidal field

All six models accept `Fprofile_file` for the signed field function $F=R B_\phi$.
The table must cover $0\leq s\leq 1$. Choose one magnetic input from a direct
$F$ table, an `FFprime_file` table or an EQDSK. A direct table takes precedence
over the analytic `FF_coef` settings. Unless explicitly supplied, `F0` comes
from the value at $s=1$.

JOREX differentiates a cubic Hermite interpolant of $F(s)$ and divides by the
flux span to obtain $dF/d\psi$. The Grad–Shafranov source and maintained
toroidal current use $-F\,dF/d\psi-R^2\,dp/d\psi$. Set
`keep_current_prof=.false.` to turn off current maintenance. In Models 710 and
750 the initial field is also projected into `fprof_eq`, which a restart retains.
In the reduced models the guide field remains $F_0/R$. Direct $F$ input for
these models is a JOREX extension.

## Reduced electric potential

Models 199, 303, 401 and 600 can initialize an axisymmetric flow and optionally
relax it toward a prescribed potential. This example supplies a linear target
on the same normalized flux coordinate as the magnetic field.

```fortran
&in1
  n_r=5 n_z=5 r_begin=9. r_end=11. z_begin=-1. z_end=1.
  nstep=1 tstep=1.d-3 n_tor=1 n_plane=1
  Fprofile_file='F.dat' Phi_file='Phi.dat' nu_phi_source=500.
  eta=1.d-3 visco=0. d_perp=0. zk_perp=0. zk_par=0.
  eta_t_dependent=.false. visco_t_dependent=.false.
  T_0=1.d-6 T_1=1.d-6 particlesource=0. heatsource=0.
/
```

| F.dat | Phi.dat |
| --- | --- |
| `0 10.03` | `0 5.d-4` |
| `1 10.00` | `1 0` |

Use `Phi_0`, `Phi_1` and `Phi_coef(1:5)` for an analytic cubic with a tanh
taper. A table overrides these settings. It uses separate linear lookups of
values and three-point derivatives. A nonzero `F0` is required.

Startup sets $u=\Phi/F_0$ and solves the weak cylindrical Laplacian for the
initial vorticity $w$. The static magnetic equilibrium omits flow contributions.
A restart keeps its existing $u$ and $w$. The default `nu_phi_source=0`
leaves the flow unforced after initialization. A positive value in inverse
simulation time adds the following term to the poloidal momentum right-hand
side for test function $v$.

$$
\int R^3\rho\,\nu_\Phi\,\nabla_{pol} v\cdot
       \left(\nabla_{pol} u - \nabla_{pol}(\Phi_{target}/F_0)\right)\,dR\,dZ
$$

The sign follows the negative weak inertia of $u$. The target follows the
toroidal mean of $\psi$ and stays fixed within the linearization, which varies
both $u$ and $\rho$. Because the operator acts on the full 3D $\nabla_{pol} u$
against the axisymmetric target, non-axisymmetric flow harmonics are damped
toward zero in multi-mode runs. The term is adapted from
[JOREK Model 183](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model183/mod_equations.f90#L265-L306)
using the [tokamak potential convention](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/docs/physics/base_fluid_models/RMHD/rmhd_model.md#electric-potential).
The pinned tokamak models lack this input, so the reduced relaxation is a
JOREX extension with an analytic control.

## Species heating

The `with_TiTe` logical explicitly selects the one- or two-temperature
layout in Models 600 and 750. It must agree with any restart and explicit
Python selection. Species-specific heat sources also imply a split layout.

For Model 600 with separate temperatures, set `heatsource_i_psin` and
`heatsource_i_sig` for the center and width of the ion heating taper. Use
`heatsource_gauss_i_psin` and `heatsource_gauss_i_sig` for up to five Gaussian
peaks. Replace `_i_` with `_e_` for electrons. Missing entries use the JOREK
defaults (`1.0`, `0.1`, `0.9` and `0.1`), independently of the
single-temperature `heatsource_*` keys.

## Checks

Run the [profile tests](../../test_external_profiles.py) and the
[Model 710 trajectory comparison](../../test_reference_runs.py) from the repository root.

```bash
python -m pytest tests/test_external_profiles.py tests/test_namelist.py \
  tests/test_reference_runs.py::test_prescribed_toroidal_field_against_integrated_710
```

The reduced control starts from rest on a flat-pressure equilibrium. With
$\nu_\Phi\Delta t=0.5$ and $\theta=0.5$, the expected linear relaxation fraction
is $0.5/(1+0.5\theta)=0.4$. The test checks the signed velocity and vorticity
responses and separately disables potential relaxation and current maintenance.
The full-MHD check compares the [tabulated input](linear_710/fprofile.input)
against a JOREK trajectory generated from an equivalent integrated field.
