# Restricted additive Schwarz

For a wide mesh graph, try `--subdomain-size 16 --subdomain-overlap 48 --check-linear-residual`. In Python, pass the resulting mode families to `advance`, `prepare_stepper` or the linear solver.

```python
from jorex import ModeFamilies, advance

groups = ModeFamilies.default(state.n_tor).with_subdomains(size=16, overlap=48)
updated, result = advance(
    state, physics=physics, mode_families=groups,
    gmres_restart=40, gmres_rtol=1e-11, check_linear_residual=True,
)
print(result.iterations, result.linear_residual.relative)
```

The two limits count field-block rows. A block contains the fields and Fourier coefficients for one global Bézier degree of freedom. Each patch owns at most `size` rows. It also includes up to `overlap` adjacent rows for its local solve. The default overlap equals the size. Zero overlap gives block Jacobi. These choices apply to Krylov solves, including custom mode families. Direct solves and nested dissection are separate options.

The host recursively bisects the undirected graph in reverse Cuthill–McKee order. When a patch has too many neighbors, the nearest layer is ranked by the number of edges back to the patch. JAX equilibrates and factors the local principal matrices with partial pivoting. It solves against a subset of the identity to cache only the owned rows of each inverse. Application gathers each local right-hand side and writes every owned solution row exactly once. The outer Krylov iteration still uses the full sparse matrix. Reverse differentiation uses the same patches on the transposed system.

For `N` block rows, `p = ceil(N / size)` patches and a family of width `m`, the cached inverses use at most `8 p size (size + overlap) m²` bytes in FP64. This grows linearly in `N` at fixed patch sizes. BSR storage, integer index tables, Krylov vectors and temporary workspaces also contribute to peak memory.

## Validation and limits

Run the [benchmark](../tools/benchmark_subdomains.py) from the repository root after installing JOREX.

```sh
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python tools/benchmark_subdomains.py
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python tools/benchmark_subdomains.py --n-tor 3 --steps 1
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python tools/benchmark_subdomains.py --cells 96 --steps 1
python -m pytest tests/test_subdomains.py
```

The benchmark starts a nonlinear Model 710 equilibrium on a rectangular grid with the [polar test profiles](../tests/data/trajectories/polar_710/startup.input), a heat source of amplitude 1e-4 centered at normalized flux 0.5, and a timestep of 0.01. The 64 × 64 grid has 1,057 patches and the 96 × 96 grid has 2,353. Each patch has up to 16 owned and 48 adjacent rows. The three-slot run seeds the cosine and sine components of A3 with amplitude 1e-6 each. All cases used JAX 0.12.1 on CPU.

| Elements | Fourier slots | Unknowns | GMRES iterations per step | Recomputed relative residual | Cached Schwarz rows, MiB | Dissection estimate, MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 1 | 135,200 | 31, 31 | 4.36e-16, 4.30e-16 | 528.50 | 5,351.94 |
| 4,096 | 3 | 405,600 | 31 | 4.50e-16 | 2,642.50 | 26,759.69 |
| 9,216 | 1 | 301,088 | 29 | 6.48e-16 | 1,176.50 | 14,080.08 |

The two steps on the smaller axisymmetric grid shared one factorization. Schwarz storage counts the FP64 inverse rows held in the solver session. The symbolic nested dissection plan with target leaf size 40 predicts the FP64 factor and residual blocks on the same matrix. Both figures exclude temporary storage and the operator shared by both methods.

The [regression test](../tests/test_subdomains.py) also advances the three-slot Model 710 Gear restart at step 17. Using 16 owned and up to 64 neighboring rows, the step 18 increment agreed with the JOREK fixture to 3.88e-13 in relative norm on CPU.

A single level of local solves can converge slowly for global couplings. On the five-slot `polar_710` first step at its original timestep of 150, a 32-row core with 32 neighbors reached the 200-iteration limit. Increasing both limits to 128 converged in 142 iterations with GMRES restart 100 and tolerance 1e-10. A singular patch can also prevent a solve. Check the recomputed residual and physical diagnostics, and increase the patch sizes or use a global factorization if convergence is poor.
