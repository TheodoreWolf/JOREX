# Circular Model 710 kink at step 22

The 580-element step starts from the archived step-21 restart at time 6300.
To reproduce it, copy `kink21.h5` to `jorek_restart.h5` in a fresh directory
and copy the supplied `input` there. Run JOREK
[638fdb26](https://github.com/iterorganization/JOREK/tree/638fdb26833e6369143ccdd49384cefa8d14027b)
built for cubic Model 710 with FFTW, HDF5 and MUMPS.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 mpiexec -n 1 ./jorek_model710 < input
```

The December 22 capture logged one MPI process and one OpenMP thread.
The SHA-256 of the original `jorek000022.h5` was
`68cc59773b6b316377d9485ddb1b5fde4ee6fe9ff3b1e8d7a20f867142e37cd0`.
The copy here adds root attributes for the revision, rank and thread counts,
input and step-21 digests. Use `sha256sum -c SHA256SUMS` for this copy.
Independent runs can change HDF5 metadata. Compare the field and increment
arrays using [the replay](../../test_kink_large.py).

The former two-rank output differs by up to 3.36e-6 due to the
[upstream equilibrium current drive issue](../../../UPSTREAM_JOREK_ISSUES.md#model-710-ranks-can-disagree-about-the-equilibrium-current-drive).
The GPU suite runs the bundled comparison automatically. To run just this
comparison on a CPU from the repository root, use
`JOREX_KINK_LARGE_DIR=tests/data/kink_large python -m pytest tests/test_kink_large.py`.
