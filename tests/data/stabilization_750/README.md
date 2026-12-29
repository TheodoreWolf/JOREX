# Model 750 pulse references

These arrays were captured from [JOREK 638fdb26](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b) with unmodified evolution equations. The build used gfortran with `-O3 -march=native -fopenmp -fdefault-real-8 -fdefault-double-8`, FFTW, MUMPS, one MPI rank and one OpenMP thread. Set `n_tor=5`, `n_plane=8`, `n_period=2`, `n_order=3`, `with_TiTe=.true.`, `with_neutrals=.false.` and `with_impurities=.false.`. The capture executable had SHA-256 `7c2224e19475dd3108702abb63b44f195a5f6bb4ba9b6b290befb1c444fd4c20`.

Use a fresh run directory for each input file. Start from the [exchange restart](../trajectories/exchange_750/initial.h5) with the following changes in HDF5 order, using zero-based indexing.

```python
import h5py
from shutil import copyfile

copyfile("tests/data/trajectories/exchange_750/initial.h5", "jorek_restart.h5")
with h5py.File("jorek_restart.h5", "r+") as f:
    v = f["values"]
    v[3, 0, 0, 19:22] = 0.025
    v[4, 0, 1, 19:22] = -0.008
    v[6, 0, 0, 19:22] += 0.25
    v[7, 0, 1, 19:22] += 0.00012
```

Feed the corresponding `.input` to JOREK. The VMS and control references are continuous runs. For the SC reference, change `nstep_n` to 1 and run three successive processes, leaving each one's `jorek_restart.h5` in place as the next input. A continuous SC run with the pinned executable reported MUMPS errors −9 and −3 from step two. Its affected outputs were discarded. The chained run completed all three factorizations successfully. The supplied SC input retains the full three-step schedule for JOREX. It advances freely without reading any intermediate reference states.

For each case, the archive stores the following arrays from the three consecutive numbered HDF5 files.

```python
import numpy as np

times, values, energies = [], [], []
for i in (1, 2, 3):
    with h5py.File(f"jorek{i:06d}.h5") as f:
        assert f["index_now"][0] == i
        times.append(f["t_now"][0])
        values.append(f["values"][()].T)
        energies.append(f["energies"][-1])
np.savez_compressed("reference.npz", times=times, values=values, energies=energies)
```

The [regression](../../test_stabilization.py) checks complete signed coefficients, modal energies, growth and field errors using JOREX's mode-family GMRES solver with relative tolerance `1e-10`. Across the three CPU steps the largest absolute coefficient differences were `1.81e-13` for the control, `1.84e-13` for SC and `1.81e-13` for VMS. The corresponding peak SC and VMS responses relative to the disabled JOREK control were `1.51e-2` and `2.24e-4`.

Two additional sets of one-step runs tested sensitivity. Halving only the timestep gave peak SC and VMS responses of `5.13e-3` and `7.44e-5`. Halving only the four added pulse amplitudes gave `2.55e-3` and `4.29e-5`. In both studies the largest absolute JOREX coefficient discrepancy across all three cases stayed below `1.41e-13`.
