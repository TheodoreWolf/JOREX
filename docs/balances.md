# Three-dimensional balances and reduced-MHD loads

These host diagnostics use cubic JOREX states and the real Fourier spectrum. Angles are in radians and lengths in metres. Give the physics and normalization used to evolve the state. A restart alone does not specify the sources, temperature dependence or all the sheath settings.

## Example on a double-null grid

Run from the repository root. The analytic equilibrium has zero flow. Its four strike locations are visible immediately, and the sheath heat load is zero. Substitute an evolved state and its physics for a flow calculation.

```python
import numpy as np
from jorex import ParallelFlow, ReducedMHD, diverted_equilibrium, initial_state, volume_integrals
from jorex.diagnostics.targets import strike_points, target_heat_flux
from jorex.diagnostics.sol import sol_currents
from jorex.diagnostics.wall import wall_forces

eq = diverted_equilibrium(6, 16, 2, 2, 4, xcase=3, n_wall=1)
state = initial_state(eq, model=303, tstep=1e-4, seeds={})
p = ReducedMHD(parallel=ParallelFlow(), equilibrium=eq.profiles,
               f0=eq.profiles.f0, t_0=eq.profiles.t0, t_1=eq.profiles.t1)
row = volume_integrals(state, f0=p.f0, physics=p, balances=True)
print(row["mag_ener_src_tot"], row["flux_qperp_t"])  # W

hits = strike_points(state, p, phi=[0, np.pi / 2])
print(hits.points, hits.region, hits.surface_heat_flux)
target = target_heat_flux(state, p)
print(target.surface_heat_flux @ target.area)  # W across all target edges
sol = sol_currents(state, p, target.points[:1], area=target.area[:1], periods=10)
print(sol.connected, sol.length, sol.current)

# One test patch above the plasma. Supply the actual external fields
# and a closed, outward-oriented surface for a device calculation.
triangles = np.array([[[10., 0., 3.], [11., 0., 3.], [10., 1., 3.]]])
loads = wall_forces(state, triangles, f0=p.f0, coil_field=np.zeros(3),
                    wall_field=np.zeros(3), planes=128)
print(loads.total)  # Cartesian force in N on this patch
```

## Histories

Pass `flux_state=previous` to use the same lagged equilibrium search as JOREK after an advance. For a namelist run pass `central_density=config.central_density` in units of 10²⁰ m⁻³ and `central_mass=config.central_mass` in atomic mass units. Defaults come from the split or modular settings when present, otherwise 1 and 2.01410177811.

`JorekHistory(initial, config, source=...)` and `JorekHistory(initial, physics=p, source=...)` enable balances on supported states. Pass `balances=False` to skip the extra derivative and boundary quadrature and retain the original volume histories. Append consecutive accepted states. The writer retains JOREK's HDF5 layout and fills centered rates after the next sample arrives. The last rate remains NaN. Without explicit physics or configuration the old Model 199 fallback leaves these optional channels missing. Diverted or refined meshes still use compact checkpoints. Evaluate their diagnostics directly.

The volume and boundary quadrature follow JOREK's `diagnostics/mod_integrals3D.f90` on all stored planes, using four Gauss points in each local dimension.

| Channels | Meaning |
| --- | --- |
| `Magwork_tot_t`, `thmwork_tot_t`, `mag_ener_src_tot` | Magnetic and pressure work and the maintained-current contribution in W |
| `ohmic_tot_t`, `visco_dissip_tot_t`, `viscopar_dissip_tot_t`, `friction_dissip_tot_t` | Ohmic heating, viscous terms and ionization friction in W |
| `heat_src_*`, `part_src_*` | Prescribed sources inside, outside and across the domain in W and particles/s |
| `flux_Pvn_t`, `flux_kinpar_t`, `flux_qpar_t`, `flux_qperp_t`, `viscopar_flux_t`, `flux_poynting_t` | Boundary powers in W with the Fortran signs. Poynting uses the stored flux increment divided by the accepted step |
| `part_flux_*`, `npart_flux_t`, `npart_tot_t` | Parallel and perpendicular diffusion and convection, neutral diffusion in particles/s and the neutral plus impurity count |
| `Px_t`, `Py_t` | Normalized Cartesian momentum over one field period, zero for a single harmonic, as stored by JOREK |
| `xtime_P_ei` | Electron heating in W from the split-temperature exchange closure |

Models 199, 303, 401 and 600 use the reduced-flow balances. For split temperatures the pressure flux uses the sum of both temperatures. Without evolving impurities the exchange uses the JOREX thermalization setting. The balances follow the diagnostic definitions, including the Coulomb logarithm in resistivity, the poloidal gradient in boundary conduction and the old-viscosity switch. They do not form an exact discrete energy theorem. Numerical diffusion, bootstrap and runaway corrections to current drive, kinetic feedback and external injection are outside these terms. Treat very small net boundary fluxes with an absolute tolerance because opposing contributions cancel.

### Full MHD

For Models 710 and 750 use the profile field normalization. This example loads the first state of the nonlinear trajectory. For an evolved state, pass the preceding state as `flux_state`.

```python
from pathlib import Path
from jorex import load_namelist, load_restart, volume_integrals

folder = Path("tests/data/trajectories/nonlinear_710")
state = load_restart(folder / "initial.h5")
config = load_namelist(folder / "input", state)
p = config.physics
row = volume_integrals(state, f0=p.profile.f0, physics=p, balances=True,
                       central_density=config.central_density, central_mass=config.central_mass)
print(row["mag_ener_src_tot"], row["flux_qperp_t"])
```

The toroidal current used for ohmic heating and current maintenance is evaluated on each plane before integration. In JOREK coordinates it is Δ* A₃ − ∂R∂φ A_R − ∂Z∂φ A_Z + (∂φ A_R)/R. Prescribed heat, fueling and the equilibrium current use the mean A₃. The maintained current uses the same integrated F table as the full-MHD stepper with the sign in `models/current.f90`. The boundary diffusion, conduction and Poynting channels follow the A₃ and F₀ convention in `mod_integrals3D.f90`. They omit the other potential components at the boundary.

The pinned full-MHD builds have no reduced u, ω or vpar. Their work, viscous and friction terms, convective fluxes and Cartesian momentum channels are NaN. The older `kin_perp_tot_t` and `kin_par_tot_t` remain zero and `Wmag_tot_t` still uses the poloidal flux gradient. Use `harmonic_energies` for vector magnetic and kinetic energies. The full-MHD exchange diagnostic is available only with split temperatures and evolving impurities.

### Evolving mixtures

Supply the same atomic tables as the simulation and the correct restart flags when the file lacks layout metadata, for example `load_restart(path, impurities=True, neutrals=True)` for a combined run. Models 600 and 750 use coronal charge moments at 10²⁰ m⁻³, the diagnostic mass ratio and corrected electron density in the resistivity. Model 600 pressure work includes the charge gradients. If Model 750 has several atomic tables, the main species supplies the charge moments and the first table sets the upper limit on effective charge. `npart_tot_t` adds impurity particle number to any neutral count. `npart_flux_t` measures neutral diffusion alone. The split impurity diagnostic `xtime_P_ei` sums the background and impurity collision terms even when thermalization is switched off in the evolution. Existing pressure, ionization and radiation histories keep their original definitions.

## Targets and SOL currents

`strike_points` solves the cubic trace equation ψ(R,Z,φ) = ψ_sep on each eligible edge, merging shared vertices. It uses the mean-field separatrix or limiter by default. Supply `psi_sep` for a prescribed flux. Flat, coincident edges have no isolated crossing. These are local flux crossings, which need not coincide with the footprint of a traced 3D separatrix. Tagged meshes select physical targets by default. Set `targets_only=False` for the complete wall.

`target_heat_flux` returns the same quantities at Gauss samples with full-torus area weights. For parallel-flow states the sheath estimate follows `jorek2_strikes_ordered.f90`. With H = γ_s ρ T / (μ₀ t_norm), the parallel flux is H |vpar| |B| and the outward surface flux is 1.5 H vpar B·n, both in W/m². JOREX evaluates the actual ψ gradient and outward normal on each side. The reference routine initializes the gradient to zero without accumulating it. The split extension uses γ_i T_i + γ_e T_e. The coefficients follow the [sheath settings](sheath.md). This estimate excludes minimum-angle smoothing, reflected particles and conductive heat, which is measured separately in the boundary balances.

`sol_currents` implements the single-temperature, impurity-free thermoelectric closure in `jorek2_SOLcurrent.f90`. Each non-grazing boundary seed launches inward, using the existing adaptive field tracer. The resistance and pressure integrals use trapezoidal quadrature including the wall endpoint. Increase `samples_per_period` until the currents converge. The pressure integral uses dT_e + T_e d ln n_e along the corrected profiles. This differs from the raw-gradient rule when a continuation is active. The Stangeby equation is solved between its two logarithmic singularities. Parallel current density is signed hot to cold. Wall current density is positive out of the starting wall and includes the mean-radius correction. Multiply by the represented area, or pass `area` for amperes. A missed connection has `connected=False` and NaN current. Check connectivity before integrating. This is a postprocessor and does not feed current back into the state.

## Wall forces

`wall_forces` follows `models/mod_plasma_response.f90` and `vacuum/mod_vacuum_fields.f90`. It integrates the reduced toroidal current by Biot–Savart in Cartesian coordinates (R cos φ, −R sin φ, Z), adds F₀/R and the supplied coil and wall vectors in tesla, then evaluates Maxwell stress at each triangle centroid. Vertex order sets the area vector. The result is the stress integral over the supplied surface, including all enclosed sources. A single patch gives a patch force. This routine does not reconstruct STARWALL triangles, induced currents or PF coil fields from a restart. Supply a surface outside the wall and the plasma. Refine both surface triangles and `planes`, especially close to current sources. The angle rule covers a full turn with physical Fourier mode numbers even for multiple field periods.

## Verification

[The tests](../tests/test_balances.py) freely advance the four-step [tearing case](../tests/data/trajectories/README.md) across the timestep change. [The reference columns](../tests/data/trajectories/tearing_199/balances.txt) are the named HDF5 arrays from the unmodified JOREK replay, entries 2–5 of `jorek000005.h5` in one-based indexing. The nine channels agreed within 5×10⁻⁹ relative error in a CPU run. A separate comparison uses the final Model 303 pressure-wave state and signed work, heat and viscous terms from `jorek000036.h5`. Controls disable current maintenance, heating, fueling, viscosity, parallel flow or exchange.

[The full-MHD and mixture tests](../tests/test_multifluid_balances.py) compare [selected HDF5 columns](../tests/data/balances/) at every accepted step of seven CPU trajectories. The largest relative error across the selected columns and 25 steps was 8.6×10⁻⁹ or less, in the Model 750 Poynting flux. The nonlinear Model 710 and ohmic Model 750 histories come from `jorek000004.h5` and `jorek000006.h5` of the existing [trajectory cases](../tests/data/trajectories/README.md). The five impurity cases use the pinned JOREK 638fdb26 builds, one MPI rank for Model 600 and three for Model 750. Each file contains all three entries from `jorek000003.h5`. The tests reconstruct the starting fields and [synthetic atomic tables](../tests/test_impurity600.py) locally. For JOREK, write this starting state as `jorek_restart.h5`, set `restart=.true.` and run the matching shared or split temperature build with the generated input. The combined case enables both neutrals and impurities. These tests check the implementation with synthetic rates and do not establish accuracy for a particular physical species.

The target, SOL and force checks use analytic fields and refinement. They test four distinct double-null contacts, a toroidally displaced footprint, signed area-integrated heat, opposite-end current cancellation, the zero temperature-drop control, the elliptic-integral field of circular loops, helical phase rotation and triangle reversal. There is no end-to-end comparison with a device SOL or STARWALL force history.
