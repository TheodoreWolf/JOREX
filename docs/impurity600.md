# Evolving impurity mass in Model 600

Model 600 can advance one impurity mass density, `rhoimp`, with a shared temperature or separate ion and electron temperatures. The total mass density `rho` includes this impurity. Up to four [fixed ADAS backgrounds](impurities.md) can radiate alongside it. Those backgrounds contribute no mass.

## Starting and resuming a run

For a neon case, add these entries to `&in1` and select the impurity build with `impurities=True` or `--impurities`. JOREX also recognizes `with_impurities=.true.` as a build selector in the input. JOREK sets this switch at compile time.

```fortran
 n_adas=1, imp_type='Ne', index_main_imp=1, adas_dir='adas/'
 D_perp_imp=0.003, D_par_imp=0.08, Dn_perp_num=1.d-8
 constant_imp_source=0.001
 ne_SI_min=1.d18, Te_eV_min=1.d0
```

Put the unresolved ADF11 files `scd96_ne.dat`, `acd96_ne.dat`, `plt96_ne.dat` and `prb96_ne.dat` in the local `adas/` directory next to the input. Obtain the files separately under the provider's terms. With evolving impurities JOREK always uses ADAS. The active species must be first because the charge calculation reads `imp_cor(1)`. The background loop skips this slot, including any `nimp_bg(1)`. For example, set `n_adas=2, imp_type='Ne','D', nimp_bg=0.,2.d16` for an additional deuterium background.

```python
from jorex import initialize_from_namelist, load_namelist, load_restart

state, run = initialize_from_namelist(
    "input", 600, impurities=True, n_tor=3, n_plane=4,
    seeds={"rhoimp": (0.012, -0.006)},
)
active = run.physics.impurity
backgrounds = run.physics.modular.impurities
column = state.layout.rhoimp

# Resume a raw JOREK impurity restart without fluid neutrals.
state = load_restart("jorek_restart.h5", impurities=True, neutrals=False)
run = load_namelist("input", state)
```

The initial axisymmetric impurity density is zero. Supply a restart for a pre-existing population. The final field is `rhoimp`, following `rhon` if present. JOREX histories and compact checkpoints record both switches. For unmarked JOREK files specify `impurities=True`, and also `neutrals=True` for a combined build. Field count alone cannot distinguish shared T plus one density from separate Ti and Te. Unmarked files retain the previous interpretation by default.

For direct construction, set `ReducedMHD.impurity` to an `Impurity600` instance and supply `ParallelFlow` and `ModularTransport`. Use `Impurity600(read_adas("adas", "Ne", ionization=True), d_perp=0.003, d_par=0.08, constant_source=0.001)`. The default `impurity=None` leaves the field layout and pure-plasma physics unchanged.

## Transport and energy

* The main-ion diffusive flux acts on `rho - rhoimp`. The separate impurity flux enters both continuity equations, as does `constant_imp_source`. Both species follow the poloidal and parallel flow. The pressure and momentum equations include the resulting changes in composition, compression, inertia and heating.
* `D_perp_imp` accepts a constant or the flux-dependent diffusivity coefficients. `D_perp_imp_file` supplies a flux table. `D_par_imp` sets parallel diffusion. The negative-density controls use `D_prof_neg_thresh`, `D_prof_tot_neg_thresh`, `D_prof_imp_neg_thresh` and the replacement `D_prof_neg`. `Dn_perp_num` sets the biharmonic term for the impurity and, when present, fluid neutrals. The last `tgnum` entry or `tgnum_rhoimp` selects Taylor–Galerkin stabilization.
* Let r and s be the continued total and impurity densities, and a the main-ion to impurity mass ratio. The normalized ion and electron densities are r + (a − 1)s and r + (a〈Z〉 − 1)s. The charge fractions and their temperature derivatives use the coronal table at 10²⁰ m⁻³. The effective charge uses 〈Z²〉 and the local electron density. It affects temperature-dependent resistivity, Ohmic heating and electron–ion exchange.
* **Mass convention.** The pinned JOREK routine uses 20 u for neon and 40 u for argon, with a factor 2/2.01455279245 in a. It falls back to 2 u and a = `central_mass`/2 for every other supported ADAS species, including carbon. JOREX follows that fallback. Use Ne or Ar when the mass is important.
* Radiation uses the local electron density and the continued electron temperature, T/2 in the shared layout or Te in the split layout. It requires positive raw `rhoimp`, electron density above `ne_SI_min`, and raw electron temperature above `Te_eV_min`. With n₀ = 10²⁰ × `central_density`, main-ion mass m in kg, normalized electron density n and ADAS coefficient L in W m³, the pressure source is −(2/3) μ₀^(3/2) √m n₀^(5/2) n a s L. It cools the shared pressure or the electron pressure. The implicit slopes follow the prescribed JOREK matrix, including its extra half factor on the shared-temperature radiation slope.
* With Ti and Te, `thermalization=.true.` transfers heat from the hotter species to the colder one. The electron and ion pressure rows receive opposite sources and opposite matrix entries. Setting it false removes that exchange.
* An optional `ion96_ne.dat` or `ion_ne.dat` supplies one zero-based charge index and the cost in eV of the next ionization per row. The mean cumulative cost and the main-ion 13.6 eV potential enter the pressure mass matrix, history and advected and diffusive energy fluxes. Both potential terms vanish when the file is absent.

The supported scope is fixed walls, `tauIC=0`, γ = 5/3, with density and parallel velocity enabled. Charge states are in local equilibrium. Individual charge-state transport, time-dependent injection, pellets, sheath conditions and diamagnetic drift with evolving impurities are outside this path.

## Pinned comparisons

[The test](../tests/test_impurity600.py) uses [small input and response files](../tests/data/impurity600) from JOREK [638fdb26](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model600/mod_elt_matrix_fft.f90). Run `python -m pytest -q tests/test_impurity600.py`. The combined neutral/impurity test generates synthetic rates and ionization energies. Set `JOREX_ADAS_DIR` to a directory with the four 96_ne files to run both additional neon trajectories and their controls. The repository contains no ADAS tables.

To reproduce the references, build Model 600 with `with_rho`, `with_vpar` and `with_impurities`. Set `with_TiTe` to match the chosen input and enable `with_neutrals` only for the combined case. Generate the starting state with the test's `_case` helper. It sets the mean nodal `rhoimp` to 0.025 and seeds the first sine and cosine harmonics. Write `JorekHistory(state, cfg).write("jorek_restart.h5")`, set `restart=.true.` in the input and run each variant from this same restart. The comparisons used one MPI rank, one OpenMP thread, MUMPS, 24 elements, three real Fourier slots, four planes, one period and three Crank–Nicolson steps of 0.2.

The measured relative errors below are ‖JOREX − JOREK‖₂ / ‖JOREK‖₂ for each **signed change**, across all nodes, cubic degrees of freedom and harmonics. Changes from the initial state stack all three times. Control responses subtract the independent control run at step three. The compact fixtures retain all harmonics of the nodal values of the fields from `rho` onward, excluding derivative degrees of freedom.

| Change or response | Shared T | Separate Ti, Te |
| --- | ---: | ---: |
| Input to trajectory, rhoimp | 1.58e−14 | 1.43e−14 |
| Input to trajectory, T or Te | 9.08e−13 | 7.21e−13 |
| Radiating minus Te_eV_min = 10¹⁰, T or Te | 5.28e−12 | 1.99e−12 |
| Transport minus D_perp_imp = D_par_imp = 0, rhoimp | 1.01e−13 | 7.80e−14 |
| Source minus constant_imp_source = 0, rhoimp | 1.58e−14 | 1.26e−14 |
| Exchange minus thermalization off, Ti and Te | — | 5.01e−13 and 3.98e−13 |

At the first node the final mean cooling responses were −1.25272e−8 for T and −1.24088e−8 for Te. Exchange changed Ti by −2.76608e−8 and Te by +2.71797e−8. The combined split-temperature run also includes a fixed D radiator, fluid neutrals and synthetic ionization energies. Its three-step relative errors were 1.32e−14 for rhon, 1.60e−14 for rhoimp and 2.35e−13 for Te.
