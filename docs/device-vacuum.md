# Device vacuum response

This comparison checks the **static, axisymmetric vacuum field** on three JOREK coupling surfaces. It also builds a free-space exterior response on the ITER contour and checks the signed boundary load against fields evaluated independently in Fortran. The reference uses device geometries from regression cases. There are no experimental measurements in this comparison.

## Run the checks

From a JOREX checkout with its dependencies installed, the bundled data need no Fortran compiler or network access.

```bash
export PYTHONPATH=src:. JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python tools/device_vacuum.py
python -m pytest -q tests/test_device_vacuum.py
```

The [validation tool](../tools/device_vacuum.py) reports relative Euclidean errors. The first comparison checks every coil separately, then checks the signed sum with the input currents. It compares each component across all boundary nodes before taking the maximum. The last column includes differences from the steady field for ITER.

| JOREK case | Filament file under `EXTRA_INFO` | Coils | Filaments | Nodes | Worst unit column | Worst driven trace |
|---|---|---:|---:|---:|---:|---:|
| [NSTX double null](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b/reg_tests/testcases/freebound_equil_NSTX_db_Xp_grid) | `coils_CF.txt` | 9 | 667 | 74 | 5.01e-7 | 8.76e-8 |
| [ASDEX Upgrade](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b/reg_tests/testcases/freebound_equil_aug) | `polcoils_cliste` | 13 | 896 | 36 | 4.70e-7 | 2.83e-8 |
| [ITER VDE input](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b/reg_tests/testcases/freebound_vde_iter_199) | `polcoils_iter` | 12 | 438 | 64 | 6.83e-8 | 4.05e-8 |

For ITER the input perturbation adds −30,000 ampere-turns on PF1 and +30,000 on PF6. The steady drive disables both perturbations. A third drive reverses both. At full perturbation the radial field change ranges from −1.581 to −0.297 mT across the 64 nodes and flips sign everywhere under reversal. These are static evaluations at the specified amplitudes.

## Evaluate PF fields

[read_pf_coils and pf_response](../src/jorex/physics/pf_coils.py) accept the JOREK filament format. The response has axes (point, component, coil) with components ψ in Wb/rad, B_R and B_Z in tesla after applying currents. Coil order follows the file. Each filament weight is its winding count divided by the declared coil total. For example, the ASDEX Upgrade IOH weights sum to 1.00051261. Renormalizing the sum would change the reference.

```python
from pathlib import Path
import f90nml
import numpy as np
from jorex.physics.pf_coils import pf_response, read_pf_coils

case = Path("JOREK/reg_tests/testcases/freebound_vde_iter_199")
coils = read_pf_coils(case / "EXTRA_INFO/polcoils_iter")
currents = np.array([c["current"] for c in f90nml.read(case / "input")["in1"]["pf_coils"]])
psi, br, bz = (pf_response([[6.5, 0.6]], coils) @ currents)[0]
```

JOREX integrates the vector potential and Biot–Savart field directly around each circular filament. It uses reflection symmetry and 64 Gauss–Legendre points on a half turn. The tests require the worst unit-column error to improve by at least 100× over an eight-point rule. Points on a filament are singular. Check convergence near a filament. The field signs follow JOREK's `B_R = ψ_Z/R` and `B_Z = −ψ_R/R`. Supply **total ampere-turns** with this filament format. STARWALL coil namelists can encode winding factors separately.

## ITER exterior map

The 64 counterclockwise cubic edges give 128 flux coefficients, alternating values and Bézier offsets. The tool forms dense 128 × 128 flux and 128 × 12 coil operators. Their sum after applying the inputs gives the weak load in the mean current equation. For outward normal n and unit tangent t define `q = ∂ψ/∂n / R = −B·t`. A test ring y inside the contour gives the exterior Green identity

```text
∮ G(x,y) q(x) ds = ∮ q_G(x,y) ψ(x) ds + ψ_PF(y).
```

Here `G = ψ_ring/(μ₀ I_ring)` and q_G is its normal derivative divided by R. Two test rings per edge lie half a local tangent length inward from the two Gauss points. The tool solves for the coefficients of q and applies the four-point edge mass matrix. It uses JOREX's cubic basis, with offset signs (+1, −1) for this contour.

The Fortran reference supplies the input flux and its offsets `R (B_R ΔZ − B_Z ΔR)` at nodes. Independently, the [driver](../tests/data/device_vacuum/probe.f90) evaluates the field at four Gaussian points per edge and integrates `−B·t` against each basis function using JOREK's geometry, basis and weights. The control with all PF sources off uses a single **test** ring of 1 MA-turn at the input geometric centre (6.5, 0.6) m. This exercises the flux operator alone.

| Signed load | 4 points per edge in Green identity | 8 points per edge |
|---|---:|---:|
| Steady PF | 5.33e-3 | 6.77e-4 |
| Perturbed minus steady | 5.47e-3 | 4.81e-4 |
| Reversed minus steady | 5.47e-3 | 4.81e-4 |
| Interior ring only | 5.05e-3 | 3.95e-4 |

Both columns use the same four-point mass matrix and compare all 128 entries. The smaller offset rows also pass a separate 2% relative error bound. The source-free flux map has a negative definite symmetric part and a relative transpose mismatch below 0.2%, as expected from vacuum energy and reciprocity. As an Ampère-law check, minus the sum over value rows divided by μ₀ recovers 1,000,010 A for the ring. The largest residual enclosed current with external coils alone is 156 A.

## Regenerate from JOREK

Use the clean [JOREK 638fdb26 tree](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b) and gfortran (tested with 13.3). With the environment above, run

```bash
out=$(mktemp -d)
python tools/capture_device_vacuum.py /path/to/JOREK "$out"
python tools/device_vacuum.py --data "$out"
python -m pytest -q tests/test_device_vacuum.py --jorek-src=/path/to/JOREK
```

The [capture script](../tools/capture_device_vacuum.py) verifies [source and input hashes](../tests/data/device_vacuum/pinned.sha256). It reads `pf_coils` from each `input` and both endpoints of every edge in `EXTRA_INFO/boundary.txt`, preserving node IDs including the separate corner frames of NSTX. The compressed fixtures contain the geometry, currents and Fortran outputs.

The temporary build extracts the original coil types and six procedure bodies from [mod_plasma_response.f90](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/models/mod_plasma_response.f90). It calls `read_coils`, `psi_coils`, `B_coil_unit` and `Greens_functions` with JOREK's elliptic integrals. The harness supplies cubic order, a placeholder for the unused default current array, and an empty version header. It compiles the original constants, Gauss and basis modules. No JOREK checkout edits or MPI build are needed. JOREK and its regression inputs are copyright the JOREK authors, LGPL-3.0-or-later. The extracted `comelp` routine is copyright Shanjie Zhang and Jianming Jin, used under the [upstream permission](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/THIRD_PARTY_LICENSES.md). The temporary build preserves its notice. The fixtures contain only data.

## Scope

The device checks omit conducting walls, feedback, plasma evolution and equilibrium fitting. The NSTX [wall input](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/reg_tests/testcases/freebound_equil_NSTX_db_Xp_grid/EXTRA_INFO/input_starwall) explicitly warns that the wall intersects the boundary. The pinned [case settings](https://github.com/iterorganization/JOREK/blob/638fdb26833e6369143ccdd49384cefa8d14027b/reg_tests/testcases/freebound_vde_iter_199/settings.sh) list the actual response files as remote data. No device STARWALL response was available for this comparison. The [resistive time-step test](vacuum.md) still uses synthetic matrices. Validating a full device STARWALL matrix and induced wall histories remains open.
