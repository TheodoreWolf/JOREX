# Model 600 diffusive fluid neutrals

Enable `with_neutrals=.true.` in a JOREX input or pass `neutrals=True` to
`initialize_from_namelist`. The CLI switch is `--neutrals`. A Python
configuration uses `ReducedMHD(parallel=ParallelFlow(), modular=ModularTransport(),
neutrals=FluidNeutrals())`. Add `two_temperature=TwoTemperature()` for separate
ion and electron temperatures. In this case the species settings supply
`central_density` and `central_mass`. The namelist sets both normalizations.

| Thermal model | Fields in restart order | Width |
| --- | --- | --- |
| Shared temperature | ψ, u, j, ω, ρ, T, Vpar, ρₙ | 8 |
| Separate temperatures | ψ, u, j, ω, ρ, Ti, Vpar, Te, ρₙ | 9 |

Both builds require plasma density and parallel velocity. JOREX writes
`jorex_neutrals` on compact checkpoints and full HDF5 output. Raw JOREK
files omit these switches. **Pass `neutrals=True` to `load_restart` for
an unmarked eight-field shared-temperature neutral file.** The default
interpretation is a pure plasma with separate temperatures. Nine fields
select separate temperatures and neutrals among the builds covered here.
Check the originating build before loading a file with other species.

For a fresh start, `rhon_0`, `rhon_1` and `rhon_coef(1:5)` set the neutral
density as a function of normalized flux. The upstream defaults give zero
density and a narrow taper centered at zero. For a uniform nonzero density
set both endpoints to the same value. JOREX also accepts a two-column
`rhon_file` in the same format as `rho_file`. The initial profile contributes
no equilibrium pressure. Use the field name `rhon` for Fourier seeds.

## Volume terms

The reference is JOREK revision `638fdb26833e6369143ccdd49384cefa8d14027b`,
particularly `models/mod_atomic_coeff_deuterium.f90` and
`models/model600/mod_elt_matrix_fft.f90`. The fixed-density polynomial fits
use Te in eV, with Te = T/2 for a shared temperature. Above 10 keV the
coefficients stay at their endpoint values. Below 0.2 eV only recombination
remains active. Below `rho_min` both particle processes stop. Below
`rn0_min` only ionization stops, allowing neutrals to form from zero.

The net plasma source is S = ρ ρₙ Sion − ρ² Srec. The neutral equation
receives −S, cylindrical diffusion with `D_neutral_x`, `D_neutral_y` and
`D_neutral_p` in R, Z and φ, and poloidal fourth-order diffusion with
`Dn_perp_num`. Both momentum equations include S. Ionization converts
kinetic energy into ion heat. The electron pressure equation accounts for
ionization energy (`ksi_ion` times the reference number density), line
radiation and continuum radiation with the recombination cascade energy
removed. With or without neutrals, `nimp_bg` goes through the same
[background radiation](impurities.md) settings. For the fixed argon fit
use `imp_type='Ar'` and `use_imp_adas=.false.`.

The split ion pressure loses Ti ρ² Srec, with the recombination coefficient
held fixed in the implicit Te column. The shared pressure receives both
species' contributions and uses (γ − 1) T ρ² Srec / 2 for the ion thermal
loss. Radiation and thermal recombination use the continued densities from
the reference implementation. Neutral mass and Gear history are independent
of the plasma pressure rows.

The scope is stationary, diffusive neutrals with γ = 5/3 and fixed wall
values by default. Diverted targets support [recycling and prescribed line
sources](target-recycling.md). Neutral convection, volumetric injection,
kinetic neutrals, evolving neutral velocity or temperature,
diverted Z-dependent profile shaping,
the legacy atomic fits and external deuterium ADAS tables are outside this
closure. The plasma positivity check covers ρ and the temperatures. It
does not guarantee nonnegative ρₙ.

## Reproducing the checks

Run `python -m pytest tests/test_neutral600.py`. The atomic coefficient
and derivative references came from the Fortran routine with
`central_density=0.9` and `central_mass=2.3`.

The two [reference inputs](../tests/data/neutral600) use three real Fourier
coefficients, four planes, one period, 24 cubic elements and three steps
of 0.1. For each input the test builds the initial state with the seeds
in the `case` fixture. To regenerate the references, write that state with
`JorekHistory(state, cfg).write("jorek_restart.h5")` and set
`restart=.true.` in a copy of the input. Use separate clean Model 600 builds,
with `with_rho`, `with_vpar` and `with_neutrals` on and `with_TiTe` matching
the input. Use a single MPI rank, one OpenMP thread and the coupled MUMPS
solve. Repeat from the identical initial file with `ksi_ion=0`.

The compressed files retain signed nodal values for all harmonics from ρ
through ρₙ. The `delta` array stores each active state minus the initial
state. The `response` array stores the final active state minus the final
zero-cost control. The test checks each field independently. In both runs
the ionization cost lowered the central electron or shared temperature by
about 4.0 × 10⁻⁹ and increased the remaining neutral density. The CPU replay
agreed with JOREK to within 5 × 10⁻¹³ in relative L² change from startup
for each density, temperature and parallel velocity, including all cubic
degrees of freedom. These short trajectories use positive, ionizing plasmas.
The point tests also exercise recombination from zero neutral density.
