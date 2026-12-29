# Distributed implicit timesteps

Use `prepare_distributed_stepper` to split **one simulation** across devices
visible to a single JAX process. The following example advances the bundled
Model 710 restart through the entire six-step namelist schedule.

```python
from pathlib import Path

import jax
from jorex import load_namelist, load_restart, prepare_distributed_stepper

case = Path("tests/data/trajectories/polar_710")
state = load_restart(case / "initial.h5")
cfg = load_namelist(case / "input", state)
devices = jax.local_devices()[:2]
solver = prepare_distributed_stepper(
    state, devices=devices, batch_size=8, **cfg.solver_options
)


@jax.jit
def step(values, deltas, dt, history):
    return solver.step(
        values, deltas, dt, history=history, return_history=True, return_info=True
    )


values, deltas = state.values, state.deltas
history = solver.initial_history(restart_history=cfg.restart)
for dt in cfg.timesteps:
    values, deltas, history, info = step(values, deltas, dt, history)
    if int(info["status"]):
        raise RuntimeError(info)
    print(float(history.time), float(info["verified_residual"]))
```

By default the stepper uses as many local devices as there are families,
up to the number available. With the default groups, three
Fourier slots give two families, the mean and the coupled cosine/sine pair.
The five slots in this example give three families. Weighted overlapping
families are also supported. The distributed solve refactors on every step.
It accepts the fixed-boundary linearized step, including Gear history and
prescribed RMP loads. Sheath targets, Newton corrections, adaptive retries,
factor reuse and multi-host execution are outside this interface.

## Data distribution

* Each rank owns a contiguous set of block rows. It evaluates the incident
  elements, including those shared with a neighbor. At each interface each
  test row has exactly one owner. Ordered reductions retain the original
  element order even for coincident axis vertices.
* The magnetic flux limits and the nodal fields are global. Each rank
  performs Fourier synthesis and weak projection for its own batch of
  elements. Each transform spans a complete toroidal period locally.
* One all-to-all exchanges the principal blocks requested by each mode
  family. Off-family couplings remain in the distributed BSR operator.
  The family solver retains the original spatial partition, using natural
  rings, reordered bands, nested dissection or restricted Schwarz.
  Smaller families are padded with decoupled unit equations. This can
  increase storage when family sizes vary widely.
* Krylov vectors are replicated. All-gathers assemble the load, the rows of
  each matrix-vector product and the weighted family solutions. The solver
  also verifies residuals in the original equations across harmonics.
  A nonzero status returns NaN fields.
* The reverse pass exchanges the off-rank blocks of the transposed
  operator. It solves the adjoint equations with the same row partition
  and family assignment. Reverse differentiation bypasses the iterations
  and factorization using `jax.lax.custom_linear_solve`.

## Validation and profiling

Run the [regressions](../tests/test_distributed.py) on two GPUs or exercise the
same JAX collectives with two logical CPU devices.

```sh
JAX_NUM_CPU_DEVICES=2 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 \
  python -m pytest -q tests/test_distributed.py
```

With JAX 0.12.1 on two logical CPU devices, the four-step `tearing_199`
trajectory had a maximum relative magnetic field error of 3.87e-8 against
JOREK. The six-step `polar_710` run had a final relative magnetic field
error of 1.89e-7. Both tests compare magnetic and kinetic modal energies
at every step. Separate tests compare weighted overlapping families with
a dense solve, including an uneven row split, derivatives with respect to
matrix entries and loads and a singular control.

For the first `polar_710` step with cached ring inverses, all increments
agreed bit for bit with the single-device CPU calculation. With the
default CPU pivoted LU, the two-device timestep derivative of
`1e12 * (values[:, 1:, 0, 0] ** 2).sum()` at 150 was 5.3462893e-5
in reverse mode. The single-device result was 5.3462930e-5. A centered
difference with offsets of 2 gave 5.3463067e-5. Offsets of 0.01 were
too small to resolve the derivative accurately on this problem.

The [benchmark](../tools/benchmark_distributed.py) uses a nonlinear Model 710
polar grid with 4,096 elements, three Fourier slots, eight planes, an A3 seed
of 1e-6 per nonconstant slot and a timestep of 0.01. The command below
requests two GPUs on one Slurm node. Set `PYTHONPATH=src` for an uninstalled
checkout.

```sh
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false \
  srun --nodes=1 --gpus=2 --cpus-per-task=12 --mem=120G \
  python tools/benchmark_distributed.py --devices 2 --cells 64 --n-tor 3 \
  --batch-size 16 --steps 2 --trace-dir "$HOME/jorex-trace"
```

Compilation and warm-up are excluded from synchronized timestep timings.
The trace covers an additional step. Open it in XProf to inspect device
collectives. The allocator peak, when reported by the backend, includes
setup and warm-up. The compiled temporary size counts compiler-planned
workspace. The BSR size counts only the spatial shard of FP64 blocks.

For this mesh, the ranks touch 2,089 and 2,074 elements respectively, with
67 elements shared. Each device stores 1,362,037,248 bytes of operator
blocks including padding. Each factorization sends 605,349,888 bytes per
device. Each matrix-vector product gathers 1,591,488 bytes from its peer
and each family application gathers 2,121,856 bytes. These are logical
payloads derived from buffer shapes, excluding local copies and protocol
overhead. Execution time and physical link traffic depend on the backend.

On two logical CPU devices in a 12-CPU Slurm allocation, JAX 0.12.1 spent
9.12 s compiling the 4,096-element step. The process peaked at 30.14 GiB
resident memory across both shards. The first and second timed steps took
530.48 s and 525.43 s. Both needed two GMRES iterations. Their verified
relative residuals were 2.51e-16 and 2.50e-16 respectively. To reproduce
the CPU check, use the same benchmark arguments through `--steps 2` with
`JAX_PLATFORMS=cpu`, `JAX_NUM_CPU_DEVICES=2`, `OMP_NUM_THREADS=1` and
`OPENBLAS_NUM_THREADS=4`.

On two NVIDIA H200 GPUs on one Slurm node (`h200-2`, JAX 0.12.1), compilation
took 16.865 s with 11,978,334,800 bytes (~11.16 GiB) of compiled temporary
workspace. The first and second timed steps took 3.6052 s and 3.6200 s
respectively, each converging in two GMRES iterations with verified relative
residuals of 2.307e-16 and 2.306e-16 (increment norms 6.068040e-5 and
6.081626e-5). Peak GPU allocator usage was 12,233,683,456 bytes (11.39 GiB)
on `cuda:0` and 12,173,682,944 bytes (11.34 GiB) on `cuda:1`. In the XProf
trace of the third step, each GPU executed one `ncclDevKernel_SendRecv`
(1.818 ms on GPU 0, 2.704 ms on GPU 1 for the 605.3 MB family exchange) and
nine `ncclDevKernel_AllGather_RING` kernels (0.490 ms total on GPU 0,
0.025–0.200 ms each; 147.450 ms total on GPU 1, dominated by 135.778 ms
initial arrival skew and 11.268 ms mid-solve wait while the remaining seven
gathers took 0.025–0.141 ms). The full seven-test
[distributed regression suite](../tests/test_distributed.py) also passed on
2× H200 (`tearing_199` max relative magnetic-field error 3.83e-8, `polar_710`
final relative magnetic-field error 2.00e-7).
