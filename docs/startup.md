# Fourier modes and fixed boundaries

## Selecting physical toroidal modes

The same selection works in Python, on the command line and in a JOREX namelist.
For example, these commands initialize a pressure wave with physical modes 0, 2
and 6, then advance one step from a compact checkpoint.

```sh
D=tests/data/trajectories/wave_303
python -m jorex --namelist "$D/startup.input" --model 303 \
  --modes 0 2 6 --n-period 2 --seed vpar=2e-5,0,0,1e-5 \
  --seed rho=0,.005,-.01,0 --seed psi=3e-7,0,0,1e-7 \
  --equilibrium-only --output wave_sparse.h5
python -m jorex wave_sparse.h5 --namelist "$D/input" --steps 1 \
  --tstep 0.1 --batch-size 8 --check-linear-residual --output wave_sparse_1.h5
```

For Python, pass `modes=(0, 2, 6), n_period=2` to `initial_state` or
`initialize_from_namelist`. For a namelist, add the following entries to `&in1`.

```fortran
  modes = 0, 2, 6
  n_period = 2
```

- List the mean first, then strictly increasing positive integer multiples of
  `n_period`. The default period count is one. Omit `modes` for consecutive
  multiples. A single zero gives an axisymmetric state.
- With these three modes, `n_tor=5` counts the stored real coefficients.
  Their order is mean, cos(2φ), sin(2φ), cos(6φ), sin(6φ). Seeds omit the mean.
  Mode families and RMP tables continue to address stored slots or pairs.
  Use `state.mode_numbers` to look up the physical numbers.
- The highest FFT bin is the largest mode divided by `n_period`.
  The default plane count is four times that bin, or one for a mean alone.
  An explicit `n_plane` must exceed twice the highest bin to resolve both
  components. JOREK's projection drops sum frequencies above the Nyquist bin,
  so fewer planes can change the tangent. Check convergence in plane count
  for nonlinear runs.
- Compact checkpoints store nonconsecutive mode numbers. A conflicting
  namelist is rejected on restart. The pinned Fortran reader interprets
  coefficients as consecutive multiples, so JOREX disables JOREK-format output
  for sparse lists.

The [spectrum tests](../tests/test_sparse_modes.py) check signed derivatives,
projection, positivity between planes, host and device solves, and field samples
against zero-padded coefficients. The four-step nonlinear Model 710 replay
uses the JOREK capture at modes 0, 2 and 4 on eight planes in a half torus.
JOREX advances the same state on sixteen full-torus planes with all odd
modes omitted, checking magnetic errors, energies and the recomputed residual
at every step.

## Tabulated polar boundaries

A polar grid can use a constant-flux contour supplied as ordered rows of
R, Z and ψ. Set `R_geo` and `Z_geo` inside the contour. The contour must be
single-valued in geometric angle around this point. Both winding directions
are accepted. The closing point may repeat the first point.

```fortran
&in1
  n_radial=9 n_pol=32 R_geo=10. Z_geo=0.
  n_boundary=64 R_Z_psi_bnd_file='surface.dat'
  nstep=0 tstep=0.1
/
```

The file path is relative to the namelist. Alternatively supply
`R_boundary`, `Z_boundary` and `psi_boundary` arrays of length `n_boundary`
in the namelist. A periodic spline of the radius supplies the polar mesh's
Fourier shaping. The solver uses zero wall flux internally and restores the
specified constant on the mean potential after projection. For a direct
mesh construction use `polar_mesh(9, 32, 10.0, 0.0, contour=rz)` with an
array of R,Z pairs. These inputs describe a closed wall. Use the separate
[diverted grid generator](diverted.md) for X-points and targets.

With `nstep=0`, use `--equilibrium-only --output initial.h5`. The restart
retains the scalar `tstep` (default 1) and no evolution step is taken.
The [boundary tests](../tests/test_boundary_table.py) compare file and inline
inputs, a nonzero flux shift and compact restart metadata.
