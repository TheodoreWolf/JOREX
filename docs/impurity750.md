# Model 750 evolving impurity

Model 750 can evolve one impurity mass density with either shared temperature or separate ion and electron temperatures. The charge distribution is in local coronal equilibrium. The impurity contributes to total mass, pressure, momentum, resistivity and radiative cooling. Other ADAS species can supply uniform background cooling.

## Use the model

Add the following settings to an existing Model 750 `&in1` group. This example uses neon.

```fortran
    imp_type = 'Ne'
    adas_dir = 'atomic-data/'
    index_main_imp = 1
    d_perp_imp = 1.d-4
    d_par_imp = 1.d-2
    te_ev_min = 5.
```

Select the JOREK build with `with_impurities=true`. In JOREX use `impurities=True`, the CLI switch `--impurities` or the JOREX input extension `with_impurities=.true.`. Supply the four unresolved ADF11 files `scd96_ne.dat`, `acd96_ne.dat`, `plt96_ne.dat` and `prb96_ne.dat` under the provider's terms. JOREX resolves a relative directory from the input file. See [the ADAS reader and species list](impurities.md) for other suffixes. No rate tables are distributed with these tests.

```python
import jorex as jx

state = jx.load_restart("jorek_restart.h5", impurities=True)
run = jx.load_namelist("input", state)
session = jx.SolverSession(run.iter_precon, run.max_steps_no_update)
for i, dt in enumerate(run.timesteps):
    state, solve = jx.advance(
        state, tstep=dt, restart_history=i == 0, solver_session=session,
        **run.solver_options,
    )
jx.write_checkpoint("continued.h5", state)
```

- For fresh startup, use `initialize_from_namelist(path, 750, impurities=True, ...)`. The equilibrium starts with zero impurity. A `seeds={"rhoimp": amplitude}` argument perturbs the nonzero Fourier slots. A finite mean can come from an initial restart or a uniform source.
- A Python configuration can use `FullMHD(impurity=Impurity750(read_adas(directory, "Ne", ionization=True)))`. Add `two_temperature=TwoTemperature(...)` for separate temperatures. `physics.impurity` holds the active species settings. A prescribed density alone does not enable a transport equation.
- The final field is `rhoimp`, after `rhon` if neutrals are enabled. The layout exposes `impurities` and the zero-based `rhoimp` index. Raw JOREK files omit the build switches. Pass `impurities=True` explicitly when opening them. Also pass `neutrals=True` for shared T with both extra fields. Compact checkpoints and JOREX history files record these selections.
- Use `n_adas=2, imp_type='Ne','C', nimp_bg=0.,1.d16` for a carbon background of 10¹⁶ m⁻³. One to five tables are allowed. `index_main_imp` is one-based and defaults to one. The ADAS background sum skips this entry. All listed species need their tables, even at zero background density.
- `d_perp_imp` uses the full-MHD perpendicular diffusivity profile convention. `d_par_imp` sets parallel diffusion. `dn_perp_num` supplies the numerical perpendicular hyperdiffusion coefficient, also used by fluid neutrals when present. JOREX also accepts `d_perp_imp_file`, `ne_si_min`, `constant_imp_source` and `use_imp_adas` for the corresponding model quantities. The optional analytic argon background still requires the active Ar table.

## Equations and conventions

The implementation follows [the pinned Model 750 element matrix](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model750/mod_elt_matrix_fft.f90) and [mod_impurity](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/mod_impurity.f90).

Write `r = rhoimp` and `a = central_mass / impurity_mass`. The impurity follows the bulk velocity and diffuses with the tensor `D_perp_imp I + (D_par_imp - D_perp_imp) b bᵀ` for unit magnetic field direction `b`. The total density equation diffuses `rho - r` with the plasma tensor and `r` with the impurity tensor. A constant source enters both continuity equations with momentum dilution and kinetic heating.

The normalized ion and electron densities are `rho + (a - 1) r` and `rho + (a <Z> - 1) r`. Each multiplies its temperature in the split pressures. Their average multiplies the shared `T = Ti + Te`. The same factors enter the time matrix and Gear history. The element matrix computes charge moments at 10²⁰ m⁻³ from the **first** table. The selected main table sets the mass ratio and radiative loss. The pinned mass rule uses 20 u for Ne, 40 u for Ar and a 2 u fallback for every other label, including carbon. Put the transported species first for consistent charge and radiation data.

The electron pressure sink uses the local electron density and the shared-temperature equation uses half of T for the lookup. The main loss is enabled only for `rhoimp > 0`, `ne_SI > ne_si_min` and raw `Te_eV > te_ev_min`. Defaults are 10¹⁸ m⁻³ and 5 eV. Positive background densities use the same electron cutoffs. The implicit matrix freezes the density dependence of the lookup, uses the prescribed charge and radiation slopes for shared T and suppresses the main-species temperature slopes for split Ti and Te. The shared-T charge slope uses the upstream full conversion factor. These trial coefficients can differ from the derivative of the interpolated force.

An optional `ion96_ne.dat` or `ion_ne.dat` supplies ionization energies as successive zero-based stages and transition energies in eV. JOREX includes the cumulative charge-weighted potential and the 13.6 eV hydrogen term when present. Both terms vanish without this file. The other species follow the corresponding filename convention.

`JorekHistory` uses the main table for diagnostic charge moments, as in `mod_integrals3D`. It records the main-particle count, charge-corrected thermal energies, radiated power in watts, cumulative radiation in joules and ionization energy. The power diagnostic has a separate `rhoimp > 1e-8` threshold and uses the default smooth edge corrections. With simultaneous neutrals the combined radiation and ionization history channels remain unavailable and are marked NaN. Transport of individual charge states, multiple evolving impurity fluids, SPI/MGI injection, shock capturing and VMS stabilization are outside this implementation.

## Three-step comparison

Two clean JOREK 638fdb26 builds used the original Model 750 equations with impurities, without neutrals, switching `with_TiTe` off and on. Both used five Fourier slots, eight planes, two periods, one geometry harmonic, FFT assembly, three MPI ranks, one OpenMP thread per rank and MUMPS. JOREX ran in CPU FP64 with batch size eight. Each trajectory advanced freely for three nonlinear steps of 1.5 normalized time units.

The shared case uses `tests/data/trajectories/single_750` for both input and initial state. The split case uses the `control_750` input and the `exchange_750` initial state. Append one field to both values and deltas, using 0.03 times rho in the mean slot and 5000 times A3 in all nonzero slots, including the derivative degrees of freedom. Increase the restart variable count by one. Override `linear_run=.false.`, `tstep_n=1.5`, `nstep_n=3` and the neon settings above. Use the four neon tables without an ionization file.

1. The control sets both impurity diffusivities to zero and the temperature threshold to 10⁸ eV.
2. The transport case restores both diffusivities with cooling still suppressed.
3. The cooling case restores the 5 eV threshold.
4. An additional live check adds the carbon background described above.

The table gives relative Euclidean errors at step three for JOREX minus JOREK on each signed case difference. Each field includes all nodes, all four local degrees of freedom and all real Fourier slots. The last column excludes the mean slot.

| Temperatures | Difference | Field | All slots | Nonzero slots |
| --- | --- | --- | ---: | ---: |
| T | transport − control | rhoimp | 1.59e-5 | 1.83e-6 |
| Ti, Te | transport − control | rhoimp | 1.59e-5 | 1.83e-6 |
| T | cooling − transport | T | 3.30e-8 | 3.03e-8 |
| Ti, Te | cooling − transport | Te | 3.57e-8 | 8.69e-8 |
| T | carbon + neon − neon | T | 2.18e-9 | 1.46e-6 |
| Ti, Te | carbon + neon − neon | Te | 2.38e-9 | 9.90e-9 |

The paired errors isolate the individual terms. For the unpaired change from the initial state, the step-three rhoimp error reached 3.11e-3 in the small control response and 1.78e-5 with cooling and diffusion. The freely evolving JOREX cooling runs matched reported power to within 1.68e-9 relative across both builds and all three steps. Recomputing power on the six JOREK states alone gave a maximum relative error of 4.5e-15.

For a separate restart check, JOREX loaded the first two JOREK cooling states and rewrote the second with `JorekHistory`. Both Fortran builds resumed that file for one step. The maximum absolute difference over all saved field coefficients compared with uninterrupted JOREK was 9.25e-16 for T and 1.74e-16 for Ti and Te.

Run `python -m pytest -q tests/test_impurity750.py`. Local tests construct small synthetic ADF11 tables. Set `JOREX_ADAS_DIR` to the folder with the four neon files to replay the first three cases in each layout. The [compact fixture](../tests/data/trajectories/impurity_750.txt) stores signed mean and individual harmonic responses plus the reported power at every step. Probe indices are zero-based, with the value degree of freedom. The live carbon comparison uses additional external data.
