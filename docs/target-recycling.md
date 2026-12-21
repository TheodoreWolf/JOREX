# Nodal Mach one and neutral recycling at divertor targets

Use `bc_natural_open=.true., mach_one_bnd_integral=.false.` on a
[labeled diverted grid](diverted.md) to impose Mach one on the nodal values
and tangents in Models 303, 401 and 600. The natural density and heat
integrals remain active. Omitting `mach_one_bnd_integral` selects the
[integral constraint](sheath.md) in JOREX. Without `bc_natural_open` the
targets retain fixed wall conditions.

With [Model 600 fluid neutrals](neutral600.md), set `neutral_reflection`
between zero and one to open the neutral target trace in either Mach branch.
An explicit zero provides a control with the same free rows and no recycling.
Omitting both reflection and line sources preserves the fixed neutral wall
used by older inputs.

## Run a double null

Save this as `targets.input` and run
`python -m jorex --namelist targets.input --model 600 --batch-size 8 --check-linear-residual --output targets.h5`.

```fortran
&in1
 xpoint=.true., xcase=3, n_flux=4, n_tht=8, n_open=1, n_private=1, n_leg=3,
 n_tor=1, n_plane=1, nstep=2, tstep=1d-5,
 bc_natural_open=.true., mach_one_bnd_integral=.false.,
 with_neutrals=.true., neutral_reflection=0.73, rhon_0=0.02, rhon_1=0.02,
 with_TiTe=.true.
/
```

Set `with_TiTe=.false.` for a shared temperature. In Python use
`Sheath(mach_one_bnd_integral=False, neutral_reflection=0.73)` with
`ReducedMHD`, `ParallelFlow`, `ModularTransport` and `FluidNeutrals`.
Rebuild a prepared stepper when switching Mach branches or opening or
closing the neutral rows.
You can vary the return fraction down to zero on an open trace.

## Nodal equations

The reference is `mod_boundary_conditions.f90` at JOREK
`638fdb26833e6369143ccdd49384cefa8d14027b`. Let subscript $b$ denote
the derivative in the increasing reference coordinate along the plate,
including the signed cubic element size. Use the axisymmetric field
$B=\sqrt{F_0^2+|\nabla\psi|^2}/R$, outward incidence
$q=\mathbf B\cdot\mathbf n/B$ and $d=\operatorname{sign}(q)$ with
positive sign at zero. Floor each temperature at `T_min` before forming
$c=\sqrt{\gamma T}$ with $T=T_i+T_e$ for a split build. The two loads
before multiplication by $10^{12}$ are

$$
L=-v_\parallel+\frac{d f c}{B}
    +\frac{f R^2}{B}\frac{u_b}{\psi_b},\qquad
L_b=-(v_\parallel)_b+\frac{d}{B}
\left[f c_T T_b + (f R_b/R + f_b)c\right].
$$

The cubic tangent equation has no $u_{bb}$ term. At exactly zero
$\psi_b$ the upstream ratio is undefined. JOREX omits the stream correction
and its column at that node. The implicit entries are minus the variations
of these loads in velocity, temperatures and the stream tangent, with
$c_T=\gamma/(2c)$ and $c_{TT}=-\gamma^2/(4c^3)$. The field and incidence
are held fixed and the slopes use the floored temperature.

With smoothing off, or if the two endpoint incidences do not have opposite
signs, $f=1$ and $f_b=0$. Otherwise `vpar_smoothing=.true.` with
`vpar_smoothing_coef=c1,c2,c3` selects
the following rules.

* For zero width use $f=\tanh(q/c_1)$ and set $d=1$ in both equations.
* For positive width use $f=(1+\tanh((|q|-c_1)/c_2))^2/4-c_3$ with
  the original $d$. The nodal formula retains the signed offset, so choose
  $c_3$ carefully near grazing incidence.

In both cases $f_b=f'(q)q_b$ with the prescribed
$q_b=(\psi_{bb}-\psi_b l_b/l)/(R B l)$ and $l=|(R_b,Z_b)|$.
The second derivatives use all four cubic trace coefficients.

The matrix overwrites only these entries for each harmonic. The residual
overwrites the mean velocity RHS and is zero in all other harmonics.
There is no timestep or theta factor. When two edges visit a node, the
last element supplies its size and smoothing stencil. The nodal velocity
condition includes plate endpoints at wall and dome junctions. At these
marker-3 nodes the nodal branch fixes both the values and tangents of
density and temperature. The integral branch keeps its free plasma
tangents along the plate. Both branches fix the neutral value and tangent
at junctions. All other wall edges retain their previous constraints.

Raw host and device assembly retain the $10^{12}$ entries. During
timestepping, JOREX divides each complete nodal velocity equation,
including its remaining volume columns and RHS, by $10^{12}$ before
column equilibration. This keeps the temperature columns in the Mach
constraint from dominating the free thermal equations. Pass
`scale_nodal=True` to either assembler to obtain the system used for the
solve.

## Neutral flux and particle balance

For the counterclockwise edge coordinate $\xi$ let
$F=v_\parallel\psi_\xi$ and $A=R l c_s\alpha$, where $\alpha$ is
`min_sheath_angle` in radians after conversion from degrees. It defaults
to one degree. The natural flux uses the same continued temperatures as
the heat integral. With neutral return fraction $r_n$ and imposed flux
$S$, the additional neutral load before testing and integration is

$$
\Delta t\,[r_n\rho(F+A)+R l S].
$$

The matrix is minus theta times the load variation, including the
tangential magnetic flux derivative, density, velocity and each
temperature. Neutral diffusion stays in the volume. There is no new
neutral self-coupling. The signed term reverses with the flow. For
`density_reflection=0`, `neutral_reflection=1` and $S=0$, this return
balances the convective plasma loss plus the minimum-angle sink.
JOREK treats plasma reflection independently. With both coefficients
nonzero, the reflected plasma fraction does not reduce the neutral source.

Up to ten `neutral_line_source` amplitudes may be supplied, with matching
`neutral_line_R_start`, `neutral_line_Z_start`, `neutral_line_R_end` and
`neutral_line_Z_end` arrays. A quadrature point must lie strictly between
the two R coordinates and strictly between the two Z coordinates. Reversing
either pair is allowed, and overlapping windows add. For example, to
cover the lower outer target of the example use
`neutral_line_source(1)=0.018, neutral_line_R_start(1)=8.5, neutral_line_R_end(1)=9.5, neutral_line_Z_start(1)=-2., neutral_line_Z_end(1)=-1.8`.
In Python the equivalent is `neutral_line_sources=((0.018, 8.5, -2., 9.5, -1.8),)`.
Only labeled target edges receive these sources.

## Reproduce the comparisons

Run `python -m pytest tests/test_target_recycling.py tests/test_sheath.py`.
To recreate the [captured rows](../tests/data/target_recycling/rows.npz), use
four clean source trees at the revision above with the stock cubic basis,
three Fourier coefficients, four planes and one period. Copy
[the probe](../tests/data/target_recycling/target_probe.f90) into each
JOREK source root. Set `MODEL` in `Makefile.inc` to `model303`, `model401`
or `model600`. For the two Model 600 builds set `with_rho`, `with_vpar` and
`with_neutrals` in `models/model600/mod_model_settings.f90` to true, once
with `with_TiTe` off and once with it on. The captures used GNU Fortran
with `-O1 -ffp-contract=off -fdefault-real-8 -fdefault-double-8`.
Run `make -j2 target_probe` and redirect
`./target_probe` to `303.dat`, `401.dat`, `shared.dat` and `split.dat`
respectively. In the shared-temperature Model 600 build run
`./target_probe reverse > reversed.dat` to check the same physical edge
with both element coordinates reversed. From the directory containing
all five files run

```python
import numpy as np

keys = ("303", "401", "shared", "split", "reversed")
np.savez_compressed("rows.npz", **{key: np.loadtxt(key + ".dat") for key in keys})
```

The probe calls the unmodified boundary routines on a curved plate with
opposite incidence at the ends, nonzero stream and temperature slopes,
a density cosine and a velocity sine. It records all four trace rows,
each harmonic, the RHS and all trace columns. The first three groups
cover unsmoothed, signed tanh and offset smoothing. The four additional
Model 600 groups cover zero return, signed return alone, the one-degree
minimum flux and a localized source. The maximum relative error in nonzero
nodal entries was $1.70\times10^{-15}$. The maximum absolute error in the
neutral rows was $1.74\times10^{-18}$.

The 48-element two-step example above gave the following results using
JAX on CPU.
The first step starts from rest. The neutral response is the change in
neutral density relative to an otherwise identical run with zero return,
at the four interior plate nodes. The Mach check includes the junctions.
The last column compares all second-step increments from host assembly
and a compiled device stepper.

| Model 600 temperatures | Max signed Mach error | Neutral response at 73% return | Max host/device difference |
|---|---:|---:|---:|
| Shared | 1.44e-12 | 6.875e-7 to 7.122e-7 | 3.05e-16 |
| Separate ions and electrons | 5.13e-14 | 7.811e-7 to 8.060e-7 | 1.25e-16 |

An independent SuperLU solve of the first step with each row divided by
its largest entry agreed within 5.3e-12 in density, temperatures, parallel
velocity and neutral density. The signed straight-plate test closes the
integrated particle balance to 1e-17 for both flow directions. The
upstream comparison covers the boundary equations. The double-null
steps use the analytic JOREX mesh without a matched upstream trajectory.
