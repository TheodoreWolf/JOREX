# Stabilization and adaptive integration

## Running the two Model 750 schemes

The [pulse tests](../tests/test_stabilization.py) start from a localized pressure and velocity disturbance. A control, a shock-capturing run and a variational multiscale (VMS) run use the same restart and time schedule. The [capture notes](../tests/data/stabilization_750/README.md) describe the JOREK reference runs, solver limitations and timestep sensitivity. To run both schemes and the control on CPU, use

```sh
JAX_PLATFORMS=cpu python -m pytest -q tests/test_stabilization.py
```

Use `load_namelist` with a Model 750 restart. The [shock input](../tests/data/stabilization_750/sc.input) enables `use_sc` and the [VMS input](../tests/data/stabilization_750/vms.input) enables `use_vms`. To select a scheme in Python, start with the matching full MHD parameters.

```python
from dataclasses import replace
from pathlib import Path
import jorex

case = Path("tests/data/stabilization_750")
initial = jorex.load_restart("tests/data/trajectories/exchange_750/initial.h5")
p = jorex.load_namelist(case / "control.input", initial).physics
shock = jorex.Stabilization(d_perp_sc_num=0.2, zk_i_perp_sc_num=0.1, zk_e_par_sc_num=0.2)
vms = jorex.Stabilization(vms=(0.001,) * len(initial.fields))
for scheme in (shock, vms):
    state, info = jorex.advance(initial, physics=replace(p, stabilization=scheme), tstep=0.1)
```

Each run here uses the original equilibrium perturbation. The regression test adds a larger pulse to distinguish each scheme from the disabled control.

### Shock capturing

For density and temperature above the correction floors, let $p=\rho T$ with $T=T_i+T_e$ in a split-temperature run. The pressure sensor uses the physical gradient, including the toroidal derivative divided by radius. The length $h$ is the smaller spacing between opposite edge midpoints. The local numerical diffusivity is

$$
\tau_{sc} =
 h^3\frac{|\boldsymbol u\cdot\nabla p+\gamma p\nabla\cdot\boldsymbol u|\,
             \lVert\nabla p\rVert}{p_{\rm corr}^2}.
$$

The corrected pressure floors density and each temperature at `1e-12` in the denominator. The advected temperature term uses the same density floor. With `add_sources_in_sc`, the numerator's absolute rate also includes the magnitude of the particle and heat contribution. Each nonnegative multiplier adds its own multiple of this diffusivity to viscosity, particle diffusion or heat conduction. Parallel and perpendicular transport are independently adjustable. JOREK linearization freezes the sensor in the inner solve. The outer trajectory derivative includes its dependence on the background state.

### VMS

Each coefficient multiplies the corresponding equation in restart field order. The characteristic time is the element length divided by the maximum flow plus magnetosonic speed over all its Gauss points and planes. The strong residual includes cylindrical pressure, advection, compression, resistivity, perpendicular diffusion and source terms. The stabilization operator uses first derivatives of the test function and projects the third momentum equation along the magnetic field. This approximation omits time derivatives, the Lorentz force and parallel diffusion from the strong residual.

JOREK revision `638fdb26` gates the VMS load on `use_vms` and its matrix correction on `use_sc` in `models/model750/mod_elt_matrix_fft.f90`. JOREX therefore treats standalone VMS as an explicit load in the linearized step. The scheme needs second spatial derivatives. Lower-level callers of `kink_inputs` must request `second=True`. The stepping API does this automatically.

Both schemes support single or separate temperatures in Model 750 without evolving neutrals or impurities. The reference exercise uses separate temperatures. The parser rejects combined SC and VMS, unsupported species, other models and enabled schemes without active coefficients. Model 600 shock capturing and the combined implicit VMS matrix remain outside this implementation.

## Controlling local error

The following policy requests step doubling on every otherwise successful attempt.

```python
control = jorex.AdaptiveTime(
    error_rtol=1e-3, error_atol=1e-8, max_retries=8,
    density_floor=1e-8, temperature_floor=1e-10,
)
state, solve, attempts = jorex.advance_adaptive(initial, physics=p, tstep=0.1, control=control)
print(state.tstep, attempts, solve.local_error_ratio)
```

On CPU this example accepted `0.003125` on the sixth attempt with a normalized error of about `0.782`.

The CLI accepts `--error-rtol`, `--error-atol`, `--density-floor` and `--temperature-floor`. A tolerance or a nonzero floor enables adaptive retries. Either tolerance activates the error check. The missing tolerance defaults to zero relative or `1e-10` absolute. Omitting both preserves the original retry policy and cost.

For a proposal of length $h$, compute one full step and two half steps from the same accepted state. The error indicator is

$$
 E=\max_j \frac{|y_{h,j}-y_{h/2,h/2,j}|}
 {\mathrm{atol}+\mathrm{rtol}\max(|y_{0,j}|, |y_{h/2,h/2,j}|)}.
$$

The maximum covers all stored field, derivative and Fourier coefficients. This is a local defect estimate. No Richardson order or global accuracy bound is assumed. The full step is accepted when $E\le1$ and every trial satisfies the configured checks. A failed attempt reduces the proposal by `backoff`. A successful sequence can grow back toward the requested ceiling by `growth`. The two probe solves carry the correct intermediate time, flux width and Gear increment. Their state and preconditioner are discarded. The accepted step advances the time index once.

The defect can increase over a range of shorter steps on stiff problems. For example, a Model 710 run from [the kink restart](../tests/data/kink_begin.h5) with `FullMHD()` had a maximum absolute difference of `2.31e-5` at a timestep of 20 and `5.73e-5` at 1.25. With `error_atol=1.85e-5` and four retries the policy rejected all five attempts. The host raises `StepRejected` with the last failure as its cause. The device returns a failed convergence flag and the last accepted state.

Pass the same policy to `DeviceStepper.adaptive_step(control=...)` or `rollout_until(adaptive=..., return_stats=True)`. The latter returns `stats["local_error_ratio"]` for each proposal's final attempt when the check is enabled. As with solve-failure retries, derivatives follow the accepted discrete branch.

Host positivity checks use outward-rounded cubic Bernstein bounds, with subdivision when needed. Floors apply to density and every evolved plasma temperature. On device the default checks Gauss points on the sampled planes. Set `bernstein=True` for a stricter device test using the mean of every Bernstein control minus the sum of its Fourier amplitudes and a conservative FP64 rounding margin. This catches dips between samples and avoids floating-point false acceptance near the floor, though it can reject a positive field when the envelope is loose and lacks host subdivision.
