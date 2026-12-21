# Prescribed runaway electrons in Model 600

JOREX implements the fluid side of JOREK's kinetic runaway pressure coupling (`rep`) for Model 600 with either T or Ti and Te. Supply three already projected fields on the fluid mesh. Each stays fixed through assembly, the implicit solve and any Newton iterations. No new fluid unknown or time history is added.

## Supply the moments

Run this example from the repository root with JOREX installed. It uses a synthetic pressure gradient in the first cosine harmonic and a signed current with a mean and a sine component.

```python
from dataclasses import replace
from pathlib import Path

import numpy as np
from jorex import RunawayMoments, advance, load_namelist, load_restart

case = Path("tests/data/trajectories/transport_600")
state = load_restart(case / "initial.h5")
base = load_namelist(case / "input", state).physics
p_par, p_perp, j_phi = np.zeros((3, *state.values.shape[:3]))
p_par[:, 0, 0] = 3e-7
p_perp[:, 0, 0] = 1e-7
p_par[:, 1] = 2e-7 * state.x[..., 1]
p_perp[:, 1] = -6e-8 * state.x[..., 1]
j_phi[:, 0, 0] = 0.25
j_phi[:, 2, 0] = 0.10
physics = replace(
    base,
    runaways=RunawayMoments(p_par, p_perp, j_phi),
    keep_current=False,
    eta_ohmic=1e-7,
    modular=replace(base.modular, eta_coul_log_dep=False),
)
updated, solve = advance(state, physics=physics, tstep=2.5, batch_size=8)
```

Each array must be finite float64 with shape `(node, harmonic, 4)` in the same order as `state.values[..., 0]`. This includes the three derivative coefficients at each node. Use the same mesh, tangent frames, toroidal period and physical mode numbers. Only the array dimensions can be checked automatically. The pressure inputs are the normalized parallel and perpendicular components. The current input is JOREK's signed `j_Phi` in the same units as `zj`. Upstream [particle deposition](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/particles/mod_particle_evolution.f90#L214-L229) already includes the current sign, radius and normalization factors and the factor of one half in the perpendicular pressure.

For a JOREK HDF5 restart with exported `aux_values`, use `RunawayMoments.from_restart(path, indices=(1, 2, 3))` **only if** the original run logged these one-based indices for `P_par`, `P_perp` and `j_Phi`, respectively. The [coupling setup](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/particles/mod_coupling_settings.f90#L405-L502) assigns indices dynamically. The file omits the variable names. Supply the indices in that order even when other coupling schemes precede them.

Use `replace(physics, runaways=new_moments)` between calls to `advance` or pass the updated physics to `DeviceStepper.step`. A rollout with one set of inputs uses those fields throughout. Pass `runaways=None` to disable all three terms. JOREX checkpoints store the evolving plasma state. Save or reload the prescribed moments separately for continuation.

## Equations and limits

The [Model 600 element](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model600/mod_elt_matrix_fft.f90#L756-L766) interpolates the moments on each plane. For test function v, omitting the common timestep, signed poloidal Jacobian and quadrature weights, the terms are

| Equation | Contribution |
| --- | --- |
| Perpendicular momentum, line 1620 | −v R ∂Z(P_par + P_perp) |
| Induction, line 1562 | −v η j_Phi / R when `keep_current=False`, zero otherwise |
| Ohmic heating, lines 1907 and 2025 | v (γ − 1) η_ohmic (zj − j_Phi)² / R replaces the ordinary Ohmic term in T or Te |

The default `keep_current=True` corresponds to `keep_current_prof=.true.`. Pressure and heating still respond to the moments. The implicit matrix varies the thermal current and the resistivities with the fluid fields. The total current in the magnetic constraint and Lorentz force is unchanged. No heat goes directly into Ti.

For self-consistent particle evolution, see [Kinetic runaway electrons](kinetic_runaways.md). The separate `RunawayTracker` advances a collisionless electron group, deposits and smooths the three moments, and calls the same fluid step. Use a fluid input for the base parameters. The fluid namelist reader rejects active runaway groups. Groups omitted from an explicit `part_groups_in_use` list stay inactive. Both modular builds disable `with_refluid` at the pinned revision. The [Model 750 settings](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model750/mod_model_settings.f90#L84) set `var_nre=0`, and the [750 element](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/model750/mod_elt_matrix_fft.f90#L35) declares `aux_nodes` without using it. JOREX therefore supports no runaway coupling in Model 750.

## Verification

[The tests](../tests/test_runaways.py) compare the element load and implicit matrix with direct quadrature on a curved cell, including the signs, the `keep_current` switch, sparse toroidal modes, and the density, temperature and current derivatives. The solver test uses [three-step reference data](../tests/data/runaways.npz) from matched runs of the pinned Fortran Model 600. The [test adapter](../tests/fortran/rep_fixture.f90) supplies the example's prescribed moments at the element call. JOREK's unmodified element calculates their effect. The control uses the normal fluid executable with no adapter. Both start from identical plasma fields and evolve freely. This comparison tests the fluid response to given moments, without testing kinetic evolution.

To reproduce the reference, build [both Model 600 layouts](../tests/data/trajectories/README.md#modular-reduced-mhd) at JOREK revision `638fdb26833e6369143ccdd49384cefa8d14027b` with five slots, eight planes and one period. For each build keep a copy of the ordinary executable. With the GNU Fortran build directory in `J`, compile the adapter from this repository and relink the same JOREK objects and libraries. In this example `LIBS` contains the library flags from the original link command.

```bash
symbol=__mod_elt_matrix_fft_MOD_element_matrix_fft
mpifort -fopenmp -fdefault-real-8 -fdefault-double-8 -I"$J/.mod" \
  -c tests/fortran/rep_fixture.f90 -o rep.o
objcopy --redefine-sym "rep_fixture_=__wrap_$symbol" \
  --redefine-sym "$symbol=__real_$symbol" rep.o wrapped.o
mpifort -fopenmp -Wl,--wrap="$symbol" -o prescribed_600 wrapped.o \
  $(find "$J/.obj" -name '*.o' ! -name algexpr2fort.o) $LIBS
```

Use separate run directories with three MPI ranks and one OpenMP thread per rank. Copy `initial.h5` to `jorek_restart.h5` and use the accompanying `input` from [transport_600](../tests/data/trajectories/transport_600) for T and [species_600](../tests/data/trajectories/species_600) for Ti and Te. Set `tstep_n=2.5`, `nstep_n=3`, `keep_current_prof=.false.`, `eta_ohmic=1.d-7` and `eta_coul_log_dep=.false.`. Disabling the logarithmic correction isolates the coupling from a [known difference in the resistivity derivatives](../UPSTREAM_JOREK_ISSUES.md#the-coulomb-log-correction-rescales-the-resistivity-slopes-twice).

For each step the fixture stores the driven minus control nodal values of ψ, u and T or Te, including the mean and first cosine/sine pair. It also stores the driven JOREK magnetic and kinetic energies summed over each Fourier pair, including the second harmonic. Run `python -m pytest tests/test_runaways.py` to replay the checks.

The CPU replay took separate relative L² errors over nodes for the mean and the first mode pair of each field. The table reports the largest errors over three steps. Modal energy errors include the mean and both nonzero modes.

| Temperature layout | Signed response | Modal energy |
| --- | ---: | ---: |
| T | 8.37e-11 | 4.72e-10 |
| Ti and Te | 2.20e-10 | 5.85e-11 |

A second comparison with `eta_coul_log_dep=.true.` gave maximum signed response errors of 1.61e-5 for T and 7.94e-5 for Ti and Te. The largest relative modal energy difference was 0.47% in the single-temperature second harmonic, whose magnetic energy at that step was about 9e-16. The stored regression uses the isolated comparison above.
