# Mach-one outflow and sheath heat flux

On [diverted grids](diverted.md), Models 303, 401 and both plasma builds of Model 600 can evolve density, temperature and parallel velocity at all labeled inner and outer targets. By default the targets keep the same fixed values and tangential derivatives as the wall. Enable the coupled boundary conditions with `bc_natural_open=.true.`.

## Run a double-null case

Save this input as `sheath.input` and run `python -m jorex --namelist sheath.input --model 303 --batch-size 8 --check-linear-residual --output sheath.h5`.

```fortran
&in1
 xpoint=.true., xcase=3,
 n_flux=4, n_tht=8, n_open=1, n_private=1, n_leg=3,
 n_tor=1, n_plane=1, nstep=1, tstep=1d-5,
 bc_natural_open=.true., mach_one_bnd_integral=.true.,
 gamma_stangeby=8.
/
```

The first solve imposes the outflow on the initialized state. The mean `vpar` at the interior target nodes is negative on the lower inner and upper outer plates, positive on the lower outer and upper inner plates. Use the same namelist when continuing the checkpoint. It supplies the physics settings while the checkpoint supplies the labeled mesh and state.

In Python pass a `Sheath` instance to `ReducedMHD`. This example adds grazing-angle smoothing to the input above.

```python
from dataclasses import replace
from jorex import advance, initialize_from_namelist

state, config = initialize_from_namelist("sheath.input", model=303)
p = config.physics
bc = replace(p.sheath, vpar_smoothing_coef=(0.02, 0.016, 0.005754))
updated, solve = advance(state, physics=replace(p, sheath=bc), batch_size=8)
```

Both host and device assembly include the target terms. `prepare_stepper` fixes which rows are free. Rebuild the stepper when switching the sheath on or off. Coefficients can change between calls with the same boundary selection.

## Boundary equations

The positive element traversal runs counterclockwise. Along a target edge parameterized by $\xi$, put $l=|\partial_\xi(R,Z)|$ and $\mathbf n=(Z_\xi,-R_\xi)/l$. In the reduced model $\mathbf B=(\psi_Z,F_0,-\psi_R)/R$ in $(R,\phi,Z)$ components. Thus

$$
R l\,\mathbf B\cdot\mathbf n=\psi_\xi,\qquad
b_n=\frac{\psi_\xi}{R l |\mathbf B|},\qquad
F=v_\parallel\psi_\xi.
$$

The stored $v_\parallel$ multiplies $\mathbf B$. Outflow gives $F>0$ on **both** legs even though $v_\parallel$ changes sign. Reversing the flow alone reverses the signed heat and reflection terms. The test functions use four Gauss points per edge and a sum over toroidal planes. Each target plasma row receives the volume contributions plus the following boundary terms.

- **Mach one.** The penalty residual is $10^{12} l\,\operatorname{sgn}(b_n) (|\mathbf B|v_\parallel - c_s M(b_n))$, with the leading sign taken positive at zero. Here $c_s=\sqrt{\gamma T}$, $\gamma=5/3$, and $T=T_i+T_e$ in a two-temperature build. Model 303 floors the temperature at $10^{-6}$ in the sound speed. Models 401 and 600 use the same exponential continuation as the transport coefficients. The matrix freezes the magnetic field in this constraint and couples the velocity to each temperature through $\gamma/(2c_s)$. There is no timestep or theta multiplier on the constraint.
- **Particle reflection.** The load is $\Delta t\,\rho(r F-A)$, with `density_reflection` $r$ between zero and one, initially zero. The volume equation already contains the advective divergence.
- **Heat.** For each temperature $T_a$, the load is $-\Delta t\,(g_a-1)\rho T_a(F+A)$. Setting $g_a=1$ removes this term. Model 600 also adds $-\Delta t\,(\gamma-1)R l\,\mu_\parallel v_\parallel\partial_n v_\parallel$ to the ion or combined heat load, with $\mu_\parallel$ from `visco_par_heating`.
- **Minimum flux.** Only Model 600 uses $A=R l c_s\,\alpha$. The angle $\alpha$ is `min_sheath_angle` converted from degrees to radians. Its default is one degree. Set it to zero for purely signed convective fluxes.

The particle and heat matrix is minus theta times the load variation, including the tangential flux derivative, density, velocity and temperature columns. As in JOREK, Model 401 uses continued density in the reflection load and continued densities and temperatures in the matrix, with raw pressure in the heat load. The prescribed slopes omit derivatives of the continuation.

The magnetic and poloidal-flow wall constraints remain fixed. With Model 600 fluid neutrals, the neutral density remains fixed unless [target recycling or a line source](target-recycling.md) opens its trace. At a target junction with a wall or dome the common value stays fixed and the target tangent is released. Mach one holds weakly against the free trace functions. On a coarse target, sampled velocities can differ appreciably from $c_s/|\mathbf B|$ near those endpoints. Refine `n_open`, `n_private` and any wall extension to resolve this variation. The large penalty also makes the first global relative residual a poor measure of thermal accuracy on its own.

## Coefficients and smoothing

Use either the internal JOREK coefficient $g_a$ or the corresponding Stangeby input $G_a$ for each row. The Python `Sheath` fields use the internal names.

| Temperature | Internal input and default | Stangeby input | Conversion to $g_a$ |
| --- | --- | --- | --- |
| Combined | `gamma_sheath` = 4.5 | `gamma_stangeby` | $(\gamma-1)(G/2-1-\gamma/2)$ |
| Ions | `gamma_sheath_i` = −0.111 | `gamma_i_stangeby` | $(\gamma-1)(G_i-1-\gamma)$ |
| Electrons | `gamma_sheath_e` = 3 | `gamma_e_stangeby` | $(\gamma-1)(G_e-1)$ |

For Model 401 or Model 600 with `with_TiTe=.true.`, replace `gamma_stangeby=8.` in the example with `gamma_i_stangeby=3., gamma_e_stangeby=5.`. The ion contribution may have the opposite sign from the electron contribution because the internal coefficient accounts for the advective and kinetic energy fluxes.

Normally $M(b_n)=\operatorname{sgn}(b_n)$, with zero at exact grazing incidence. Set `vpar_smoothing=.true.` and supply `vpar_smoothing_coef=c1,c2,c3` to taper the transition.

- The default tuple `0.01,0,0` selects $M=\tanh(b_n/c_1)$.
- A positive width $c_2$ selects $M=\operatorname{sgn}(b_n)\max(0, (1+\tanh((|b_n|-c_1)/c_2))^2/4-c_3)$. The lower bound prevents an excessive offset from reversing the flow. For example, use `0.02,0.016,0.005754` for a transition near $|b_n|=0.02$.

## Scope and checks

Enabling `bc_natural_open` selects the integral branch of `mod_boundary_matrix_open.f90` by default. Set `mach_one_bnd_integral=.false.` for [nodal Mach one](target-recycling.md). Disabling Mach one while using the natural fluxes, per-boundary `bcs` overrides, linear runs with a frozen axisymmetric background and Newton corrections are unsupported. Diverted Sauter bootstrap current and prescribed or dynamic RMP drives are supported alongside sheath targets (`RMP(..., exclude_targets=True)` keeps target flux fixed). The prescribed target set excludes domes and side walls. The integral uses no nodal stream-function correction. JOREX applies either smoothing profile at every target quadrature point. Upstream 303 and 401 leave integral outflow unsmoothed, while 600 uses the positive-width profile. The signed tanh is adapted from the nodal routines.

[Tests](../tests/test_sheath.py) include values from JOREK commit `638fdb26833e6369143ccdd49384cefa8d14027b`. A standalone gfortran probe used the unmodified boundary routines, cubic basis and four-point Gauss rule with one toroidal plane, warm positive states and identity continuation. The test defines the skew affine edge, trace coefficients, step length and physics. The complete four-function trace loads and matrices agreed to roundoff for 303, 401 and single-temperature 600, and for two-temperature 600 at zero minimum angle. At one degree, upstream omits the two cross-temperature derivatives of the minimum heat flux. JOREX includes both and checks them with finite differences. For parallel viscous heating JOREX varies the true normal derivative including normal and mixed trial degrees. The probe used zero viscous heating. This probe covers the edge equations only. The [matched Model 600 trajectories](diverted-validation.md) exercise the integral conditions together with volume transport on a double-null mesh.
