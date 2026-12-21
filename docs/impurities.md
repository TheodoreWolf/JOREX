# Fixed background radiation in Model 600

Model 600 can cool the shared pressure or the electron pressure using one to five prescribed impurity densities. The charge distribution is in local coronal equilibrium. The background changes the energy equation only. It adds no evolving field, mass, particles or resistivity correction.

## Input

Add the following to `&in1` for a uniform carbon background. The default density and temperature cutoffs are shown explicitly.

```fortran
 n_adas = 1
 imp_type = 'C'
 nimp_bg = 1.d16
 use_imp_adas = .true.
 adas_dir = 'adas/'
 ne_SI_min = 1.d18
 Te_eV_min = 5.d0
```

`nimp_bg` is a number density in m⁻³. The first entry must be positive to initialize an active mixture in JOREK. All-zero densities disable the term without opening any atomic files. Leave `index_main_imp=0` and `with_impurities=.false.` for prescribed backgrounds.

Place the unresolved [OPEN-ADAS ADF11 files](https://open.adas.ac.uk/adf11) in `adas_dir`, relative to the input file or absolute. For carbon the required files are `scd96_c.dat`, `acd96_c.dat`, `plt96_c.dat` and `prb96_c.dat`. JOREX reads local files only. Obtain the data separately under the provider's terms. The species and suffixes follow [JOREK mod_impurity](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/mod_impurity.f90).

| imp_type | H, D | Be | C | N | O | Ne | Ar | Ni | W |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Suffix | 12_h | 96_be | 96_c | 96_n | 96_o | 96_ne | 89_ar | 89_ni | 50_w |

Each file must give the atomic number, density and temperature counts and the complete charge range 1 through Z. The two increasing axes are log₁₀ density in cm⁻³ and log₁₀ temperature in eV. Each `Z1=` block stores log₁₀ coefficients with density varying fastest. SCD and PLT use the lower source charge, ACD and PRB the upper. File grids can differ. A PRC file, if present, receives JOREK's default neutral density of 10⁻⁹⁹ m⁻³. This calculation does not couple to the fluid neutral population.

For a mixture with one uniform species and one shaped density, set for example

```fortran
 n_adas = 2
 imp_type = 'C', 'Ne'
 nimp_bg = 1.d16, 2.d15
 nimp_bg_file = 'background.dat'
 nimp_bg_profile_type = 0, 1
```

The file needs at least three rows of normalized flux and two nonnegative multipliers. Type 0 selects a uniform density. Types 1 and 2 multiply the corresponding density by the first or second profile. The end intervals extend linearly. The calculation uses the local normalized flux, without JOREK's special reflection of flux in private diverted regions.

A uniform argon background can instead use JOREK's analytic fit by specifying `imp_type='Ar'`, `use_imp_adas=.false.` and a positive `nimp_bg`. It has no ADAS cutoffs. Missing or invalid atomic files never select this fit.

The Python API exposes both the atomic coefficient and the model settings.

```python
from jorex import BackgroundImpurity, ModularTransport, ParallelFlow, ReducedMHD, read_adas

carbon = read_adas("adas", "C")
loss, slope = carbon.coefficient(1.0e20, 27.0)  # W m³, W m³/eV
physics = ReducedMHD(
    parallel=ParallelFlow(),
    modular=ModularTransport(impurities=(BackgroundImpurity(1.0e16, carbon),)),
)
```

## Normalization and matrix

Let n₀ = 10²⁰ × `central_density` in m⁻³, m = `central_mass` in atomic mass units converted to kg, and U = e μ₀ n₀. The local electron density is nₑ = ρcorr n₀. For a shared temperature the lookup uses corr(T)/(2U) in eV. For separate species it uses corr(2Te)/(2U). ADAS requires nₑ and the **uncorrected** electron temperature to be strictly above their respective cutoffs.

JOREX follows [mod_coronal](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/tools/mod_coronal.f90) to build a 10 × 1000 table on log-spaced densities from 10¹⁸ to 10²¹ m⁻³ and temperatures from 1 to 40,000 eV. Natural cubic splines in log temperature and linear interpolation in log density give the log rates. Adjacent charge fractions satisfy p[z+1]/p[z] = SCD[z]/ACD[z+1]. The runtime lookup bilinearly interpolates power per atom, clamps to this grid and divides by the actual nₑ to obtain L in W m³.

For each species the pressure source in JOREK units is

```text
−ρcorr (nimp / n₀) (γ − 1) μ₀^(3/2) √m n₀^(5/2) L
```

The reduced model uses γ = 5/3. With separate temperatures only the electron equation receives this source. The [Model 600 matrix](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model600/mod_elt_matrix_fft.f90) freezes density dependence in L and varies the explicit ρ prefactor. Its single-temperature slope uses interpolated charge fractions, their spline derivatives and the raw log-bilinear PLT and PRB slopes. The separate-temperature ADAS slope is zero because the upstream background term multiplies by `dT0_corr_dT`, initialized to zero in that build. The analytic argon fit keeps the same half-temperature slope in both builds. JAX differentiation of the physical source still follows the actual lookup.

## Checks and limits

Run `python -m pytest tests/test_impurities.py` for the local checks. Set `JOREX_ADAS_DIR` to a folder containing the four carbon files to also check coefficients and slopes against `radiation_function_linear` and both carbon trajectories. The small polynomial files generated in the tests exercise interpolation only.

The trajectory controls use JOREK 638fdb26, three MPI ranks, five harmonics, eight planes and one period. Start from [transport_600](../tests/data/trajectories/transport_600) or [species_600](../tests/data/trajectories/species_600) with its own initial restart and input. Change `central_density` to 0.0025, `tstep_n` to 20 and `nstep_n` to 3. Compare each run to the same input with zero background. Use 1.5 × 10¹⁵ m⁻³ for the analytic argon fit or carbon with the 96_c files, `ne_SI_min=1.d16` and `Te_eV_min=1.d0`. Tests check the signed change in the mean nodal temperature and a non-axisymmetric coefficient at the final time.

For the three-step comparison, the relative error is the norm of the difference between the JOREX and JOREK signed responses divided by the norm of the JOREK response. Each response subtracts a separate zero-background run. The full-field column uses all nodal coefficients of T or Te. The final column excludes the axisymmetric mode.

| Initial state | Radiator | Full field | Non-axisymmetric field |
| --- | --- | ---: | ---: |
| transport_600 | Ar fit | 1.14e−11 | 3.68e−7 |
| transport_600 | C | 5.21e−12 | 2.13e−9 |
| species_600 | Ar fit | 1.85e−9 | 3.72e−8 |
| species_600 | C | 8.49e−10 | 1.33e−8 |

For evolving mass and radiation, see [Model 600](impurity600.md) and [Model 750](impurity750.md). Model 750 calls the ADAS radiation constructor from `impurities_modeling`, which requires an evolving impurity. Its upstream neutral-only path resets the temporary background fit before assembly. JOREX retains the existing optional neutral-fluid fit for compatibility. Neither model transports individual charge states.
