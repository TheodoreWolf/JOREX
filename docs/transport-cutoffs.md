# Cold-edge transport in the tokamak models

The switches below act at each quadrature point on each toroidal plane.
A threshold selects a local transport coefficient. It leaves the evolved
density and temperature unchanged. The implicit slope of a replacement
coefficient is zero. At equality the ordinary branch still applies.

## Diverted cases

For Models 199, 303, 401 and 710, the namelist reader enables these rules
on an X-point grid or when continuing a tagged diverted restart. In a
Python configuration, pass `cutoffs=TransportCutoffs(...)` explicitly.

| Models | Quantity | Rule below the threshold |
| --- | --- | --- |
| 199, 303, 401 | Density | Use `D_prof_neg` for perpendicular diffusion below `D_prof_neg_thresh`. Keep `D_par`. |
| 199, 303, 401 | Temperature | Use `ZK_prof_neg` for perpendicular heat transport below `ZK_prof_neg_thresh`. Model 401 tests each species separately. |
| 303, 401, 710 | Temperature-dependent resistivity and viscosity | Evaluate the power law at `T_min`. Model 401 uses electron temperature. Only Model 710 applies this same limit to Ohmic heating. |
| 303, 401, 710 | Temperature-dependent parallel conductivity | Use the value at `T_min_ZKpar`, or the separate `Ti_min_ZKpar` and `Te_min_ZKpar` in 401. This replacement follows the upper cap. |

Model 199 takes the magnitudes of its background density and temperature.
The other models use signed inputs for threshold comparisons. Conduction
floors default to `T_min` when omitted or set below −1e10. Temperature
and density inputs are in normalized code units.

## Modular cases

Models 600 and 750 apply parallel heat limits on both closed and diverted
meshes. Each channel can replace even a constant parallel conductivity
below `ZK_par_neg_thresh` with `ZK_par_neg`. For separate temperatures use
the corresponding `ZK_i_par_neg` and `ZK_e_par_neg` keys and thresholds.
These replacements follow the temperature floor. The modular transport
object supplies `t_min`.

Model 600 also replaces **both** particle diffusion coefficients below
the density threshold. With no evolved impurity density the main and total
densities coincide, so the larger of `D_prof_neg_thresh` and
`D_prof_tot_neg_thresh` applies. Separate temperatures have separate
`ZK_i_prof_neg` and `ZK_e_prof_neg` values and thresholds. These rules
cover the ordinary perpendicular conductivity. Density-weighted heat
conductivity and transport of a separate impurity fluid are outside this
comparison.

The [element tests](../tests/test_cutoffs.py) compare activated cold
branches to fixed-coefficient controls, check signed slopes and exercise
species independently. The [six-step reference](../tests/data/trajectories/cutoffs_600/input)
uses the same initial state and timestep as
[transport_600](../tests/data/trajectories/transport_600/input). Both are
limiter runs. No diverted Fortran trajectory is implied by this comparison.

Run `pytest tests/test_fortran.py -k xpoint --jorek-src=/path/to/JOREK`
with the default cubic settings to compile the pinned Model 199 element.
This compares the residual and all 288 × 288 matrix entries on a curved
element whose density and temperature cross their thresholds at different
points. The same element with the X-point switch off supplies the control.

## Private flux and current drive

A point beyond an X-point can have the same normalized flux as one in
the core. When evaluating a diffusivity profile, JOREX reflects a value
$s<s_X$ to $2s_X-s$ below the lower null or above the upper null.
Each null uses its own $s_X$, including the inactive null in an unbalanced
configuration. The magnetic axis and active separatrix still define the
normalization. As in JOREK's `mod_sources`, particle and heat sources
reflect only below the lower null, using $2-s$ for $s<1$. Stored flux
and diagnostic coordinates stay unchanged.

The reduced maintained current evaluates its pressure gradient at fixed
height. On a diverted mesh the density and FF′ profiles taper vertically
past each X-point with width 0.1, and temperature with width 0.05.
The taper acts on the flux derivative and the departure from the edge
value. This also applies when the extra current masks are disabled.

In Model 600, `keep_current_prof_open=.false.` multiplies the maintained
current by a smooth step centered at `keep_current_psin_cutoff` (0.98)
with width `keep_current_psin_sig` (0.01). Each X-point adds a vertical
step of width `keep_current_z_sig` (0.02) on its private side. The
default keeps the drive on open field lines. The [confined-current
case](../tests/data/trajectories/confined_600/input) checks the flux
step against JOREK. The [matched double-null trajectories](diverted-validation.md)
test the vertical masks, private-flux mappings and cold branches with
integral sheath conditions enabled.
