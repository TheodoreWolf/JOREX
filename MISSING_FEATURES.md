# Missing Features Relative to JOREK (Roadmap & TODO)

This document compares **JOREX** (our pure-JAX port) against upstream [JOREK](https://github.com/iterorganization/JOREK) (pinned reference commit `638fdb26`) and provides a prioritized engineering TODO list for turning JOREX into a general, GPU-native tokamak MHD simulator.

Design principle: JOREX targets **physical / simulator-level agreement** with JOREK (growth rates, energies, mode amplitudes/shapes, and solver tolerances), **not** bit-for-bit CPU/GPU parity.

---

## 1. What JOREX Implements Today

| Area | Currently Implemented in JOREX |
|---|---|
| **Physics models** | Reduced MHD **Model 199** ($\psi, u, j, \omega, \rho, T$) and single-temperature compressible full MHD **Model 710** ($A_3, A_R, A_Z, u_R, u_Z, u_\phi, \rho, T$). |
| **Model 710 physics** | Equilibrium $F(\psi)$ current drive (hardcoded `kink` and `tear` circular profiles), isotropic & anisotropic viscosity / particle / heat transport, temperature-dependent $\eta(T)$, $\mu(T)$, $\kappa_\parallel(T)$, ion-diamagnetic drift ($\tau_{\mathrm{IC}}$), Ohmic heating, 4th-order hyperdiffusion, constant + Gaussian particle/heat sources, `linear_run`, `fix_axis_nodes`. |
| **Spatial discretization** | Axisymmetric 2D bi-cubic ($G^1$, `n_order=3`) Bézier finite elements on **unrefined circular fixed-boundary grids** with **3 toroidal harmonics ($n=0,1$)** and **4 toroidal planes** (`n_period=1`). |
| **Time integration** | Linearized single-step implicit Crank-Nicolson ($\theta=0.5, \zeta=0$) and variable-step Gear/BDF2 ($\theta=1, \zeta=0.5$). |
| **Assembly & linear solver** | Host (`scipy.sparse.bsr_matrix`) and device (`jorex.device_assembly`) BSR assembly; pure-JAX **radial-ring block-tridiagonal preconditioner** (`jorex.radial`) + left-preconditioned restarted GMRES (`jorex.solver`) with JOREK-style factor reuse (`SolverSession`) and optional compensated iterative refinement (`jorex.refinement`). |
| **I/O & diagnostics** | Loading JOREK HDF5 restarts (`rst_hdf5_version` 0–2) and writing compact JOREX HDF5 checkpoints; modal magnetic/kinetic energies (`jorex.diagnostics`); mean/$n=1$/total magnetic norms + amplitude/phase/coherence fit (`jorex.magnetic`); continuous cubic positivity bounds for $\rho, T$ (`jorex.positivity`). |

---

## 2. Prioritized Missing Features & TODO List

### P0 — Core Generality & Standalone Usability (Next Up)

These are the biggest structural gaps preventing JOREX from running general tokamak MHD simulations end-to-end on GPU.

- [ ] **Arbitrary toroidal harmonics & plane counts ($n_{\mathrm{tor}} > 3$, $n_{\mathrm{plane}} > 4$, $n_{\mathrm{period}} > 1$)**
  - *Gap:* `fourier.py`, `planes.py`, `kink.py`, `model710.py`, `diagnostics.py`, `magnetic.py`, `positivity.py`, `radial.py`, and `timestep.py` are hardcoded to 3 harmonics ($n=0,1$), 4 planes, and 1 period. (Only `model199.py` generalizes $n_{\mathrm{tor}}$.)
  - *TODO:* Replace 4-plane formulas with batched real FFTs (`jnp.fft.rfft` / `irfft`) over arbitrary $n_{\mathrm{plane}}$ and mode lists (`det_modes`), generalize diagnostics and positivity bounds to arbitrary harmonic spectra, and generalize the preconditioner to arbitrary mode-family partitions (`autodistribute_modes`, custom and overlapping mode families with `weights_per_family`).

- [ ] **General / non-circular mesh topologies & X-point geometries**
  - *Gap:* `timestep.py` and `radial.py` require a circular mesh with a single outer boundary ring (`boundary == 2`) ordered strictly by radial rings. Diverted (single-null, double-null), SOL, private-flux, and wall-extended meshes are unsupported.
  - *TODO:* Remove circular-ring assumptions from assembly, boundary indexing, and diagnostics; support arbitrary unstructured quad Bézier connectivity and multi-region boundary markers.

- [ ] **General GPU-native sparse solver & preconditioner (beyond circular ring-tridiagonal)**
  - *Gap:* `radial.py` relies on a strict block-tridiagonal ring structure that fails on X-point, double-null, and refined meshes. JOREK relies on sparse direct solvers per toroidal mode family (MUMPS, PaStiX, STRUMPACK) inside GMRES (or standalone direct solve when `gmres = .false.`).
  - *TODO:* Add a general sparse preconditioner/solver backend per mode family that runs on GPU for arbitrary mesh graphs (e.g., JAX FFI to cuDSS / batched sparse LU, block-ILU/AMG, or domain-decomposition / nested-dissection preconditioners), plus optional direct solve and BiCGSTAB/FGMRES.

- [ ] **Grid generation & Grad-Shafranov equilibrium solver (start without Fortran restarts)**
  - *Gap:* JOREX cannot initialize a simulation from scratch; every run currently requires a pre-built Fortran HDF5 restart file.
  - *TODO:* Port JOREK's equilibrium pipeline:
    - Initial grids (`grid_polar_bezier`, `grid_bezier_square`, `grid_bezier_square_polar`)
    - Fixed-boundary (and later free-boundary) Grad-Shafranov solver (`models/equilibrium.f90`, Picard & Newton GS)
    - Flux-surface aligned mesh generators (`grid_flux_surface`, `grid_xpoint`, `grid_double_xpoint`, `grid_xpoint_wall`)
    - Initial condition & perturbation setup (`initial_conditions.f90`: equilibrium field projection + deterministic/random/mode-targeted seeds, EQDSK/g-file import)

- [ ] **General namelist / configuration & numerical profile ingestion**
  - *Gap:* Model 199 in `timestep.py` is tied to hardcoded `tear_circ_199` parameters (`planes.py`), and Model 710 only supports two hardcoded `CircularProfile` presets (`KINK`, `TEAR`) with analytical $FF'$ and $T(\psi)$.
  - *TODO:*
    - Wire `model199.py` into `timestep.py` with configurable parameters (eliminating the hardcoded `tear_circ_199` path in `planes.py`).
    - Add a JOREK namelist (`input`) / structured TOML/YAML parser covering time blocks (`nstep_n`, `tstep_n`), transport profiles, sources, and solver controls.
    - Support 1D tabulated numerical profiles from disk (`rho_file`, `T_file`, `Te_file`, `Ti_file`, `ffprime_file`, `Fprofile_file`, `d_perp_file`, `zk_perp_file`, `v_pinch_file`, `rot_file`, `neo_file`, `Phi_file`) with spline/cubic-derivative evaluation (`read_num_profiles.f90`).

- [ ] **Refactor legacy bit-matching host code into pure vectorized JAX**
  - *Gap:* `ordered_inputs.py`, `kink.py`, `diagnostics.py`, `planes.py`, and `model710_tangents.py` still contain scalar Python/libm loops (`_scalar_map`, `math.pow`), host-side preprocessing, `jax.lax.optimization_barrier` fences, and a `two_rank` flag that reproduces an MPI broadcast bug from a pinned Fortran revision.
  - *TODO:* Vectorize Gauss-point geometry, axis finding, and profile evaluation directly on the JAX device; remove unnecessary `optimization_barrier`s; make `--device-assembly` the default on GPU so an entire multi-step trajectory can stay device-resident (enabling `jax.lax.scan` and end-to-end `jax.grad`).

---

### P1 — Core Tokamak Physics & Boundary Conditions

- [ ] **Modular Reduced MHD (`model600`) & Full MHD (`model750`) families**
  - *Gap:* Upstream JOREK unifies production models into composable families (`model600` for reduced MHD, `model750` for full MHD). JOREX currently only covers legacy `model199` (no $v_\parallel$, single $T$) and `model710` (single $T$, no neutrals/impurities).
  - *TODO:* Implement composable JAX physics extensions:
    - Parallel velocity $v_\parallel$ in reduced MHD (`model303`/`model600` `with_vpar`) — essential for sound waves, SOL flows, and ELMs
    - Two-temperature ($T_e, T_i$) evolution with electron–ion equilibration $P_{ei}$ and separate $\kappa_{e/i,\parallel,\perp}$ (`model401`/`model600` `with_TiTe`, `model711`/`model750`)
    - Fluid neutrals ($\rho_n$) with ionization/recombination/charge-exchange (`model500`/`model600`/`model712`/`model750`, `mod_atomic_coeff_deuterium`)
    - Fluid impurities ($\rho_{\mathrm{imp}}$) with coronal/ADAS radiation cooling (`mod_impurity`, `adas`)
    - Runaway electron fluid extension (`with_refluid`)

- [ ] **Missing physics terms inside Models 199 & 710**
  - *Model 199 gaps (in `timestep.py` / `planes.py` / `model199.py`):* Configurable `dt`/`theta`/`zeta` (Gear/BDF2), `eta_num`, `visco_num`, `eta_ohmic`, `d_par`, particle/heat sources, `linear_run`, temperature caps (`T_max_eta`, `T_max_eta_ohm`), and X-point negative-threshold guards.
  - *Model 710 gaps:* Bootstrap current (`mod_bootstrap_functions` with $q(\psi)$ and trapped-particle fraction $f_t$ splines), neoclassical poloidal viscosity / friction (`NEO`, `neo_coef`), equilibrium toroidal rotation (`V_0`, `num_rot`), diamagnetic drift (`diamag`, `wdia`), inward particle pinch (`v_pinch`), viscous heating, external poloidal field (`use_epf`), X-point temperature cuts (`T_min`, `T_min_ZKpar`), and switches (`eta_ARAZ_on`, `eta_ARAZ_simple`, `tauIC_ARAZ_on`).

- [ ] **Open field-line, divertor sheath & RMP boundary conditions**
  - *Gap:* `assembly.py` only enforces fixed-boundary Dirichlet wall penalties (`1e12`) for markers `0–3`.
  - *TODO:* Port `mod_boundary_matrix_open.f90` and `mod_boundary_conditions.f90` features:
    - Bohm / Mach-1 parallel flow boundary conditions at divertor targets (`Mach1_openBC`, `mach_one_bnd_integral`, `Vpar_smoothing`)
    - Sheath heat-flux transmission boundary conditions (`sheath_heatflux_bc`)
    - Time-dependent external Resonant Magnetic Perturbations (`RMP_on`, `read_RMP_profiles`, harmonic spectra and ramp waveforms)

- [ ] **Free-boundary MHD & resistive wall coupling (`vacuum/`)**
  - *Gap:* Fixed ideal-wall boundary only; no vacuum domain, external coils, or resistive wall.
  - *TODO:* Implement STARWALL / CARIDDI response-matrix interface (`vacuum.f90`, `vacuum_response.f90`, `vacuum_equilibrium.f90`), wall eddy-current potential evolution ($Y_k$), external PF coil current waveforms (`coil_field.dat`), and free-boundary boundary-condition coupling for VDEs, RWMs, and disruptions.

- [ ] **Higher-order $G^m$ Bézier elements, axis transformation & local mesh refinement**
  - *Gap:* Fixed bi-cubic (`n_order=3`, 4 DOFs/node) elements, unrefined meshes only, no polar axis coordinate transformation.
  - *TODO:*
    - Generalize Bézier basis construction (`elements.py`) to arbitrary odd polynomial order ($G^m$ continuity, e.g., quintic `n_order=5`)
    - Polar magnetic-axis coordinate treatment (`grids/mod_axis_treatment.f90`)
    - Local element $h$-refinement with constrained/hanging nodes (`refinement/`)

---

### P2 — Numerics, Stabilization & Multi-GPU Scaling

- [ ] **Nonlinear Newton / Inexact-Newton iterations**
  - *Gap:* Only a single linearized implicit step is performed per timestep.
  - *TODO:* Add optional nonlinear Newton / Picard sub-iterations (`solvers/mod_newton_solver.f90`) with residual tolerance checks and line search / damping for strongly nonlinear transients.

- [ ] **Adaptive timestepping & automatic step recovery**
  - *Gap:* Fixed or manually listed `--tstep` values; non-convergence or negative $\rho/T$ aborts the run.
  - *TODO:* Automatic timestep halving/retry on GMRES failure or `PositivityError`, and gradual timestep growth when solves converge quickly.

- [ ] **Numerical stabilization schemes**
  - *Gap:* Only 4th-order hyperdiffusion (`*_num`) and `corr_neg_temp` are implemented.
  - *TODO:* Variational Multiscale Stabilization (VMS), shock capturing (`shock_capturing`), Taylor-Galerkin stabilization (`tgnum`), and density floor/positivity stabilization (`corr_neg`).

- [ ] **Multi-GPU scaling & differentiable simulation**
  - *Gap:* Single-device execution with host-side assembly/preprocessing.
  - *TODO:*
    - Sharded multi-GPU execution via `jax.sharding` / `shard_map` across elements and toroidal mode families for production-scale 3D meshes.
    - Clean end-to-end autodiff compatibility (`jax.grad` / `jax.vjp` through `advance`) for inverse modeling, control optimization, and sensitivity studies.

---

### P3 — Disruption Mitigation, Kinetic Particles, 3D Geometry & Ecosystem

- [ ] **Actuators, fuelling & feedback controllers**
  - *Gap:* Only static constant/Gaussian volumetric sources in Model 710.
  - *TODO:* Pellet ablation (`pellet_module.f90`), Shattered Pellet Injection (SPI), Massive Gas Injection (MGI, `mod_injection_source.f90`), ECCD current drive (`model305`/`306`), and feedback control loops (`controllers_and_actuators`).

- [ ] **Kinetic particle module (`particles/`)**
  - *Gap:* Fluid-only today.
  - *TODO:* GPU-vectorized particle pushers (Boris full-orbit, relativistic guiding-center, variational GC), Coulomb collisions, synchrotron radiation reaction, marker initialization, and fluid–kinetic coupling (energetic ions, runaway electrons, kinetic neutrals/impurities).

- [ ] **3D / Stellarator geometry (`n_coord_tor > 1`, `model180`/`183`)**
  - *Gap:* Axisymmetric geometry (`n_coord_tor == 1`) is strictly enforced in `restart.py` and element kernels.
  - *TODO:* Non-axisymmetric 3D toroidal coordinate Fourier harmonics (`x` with `n_coord_tor > 1`), GVEC equilibrium import, and stellarator MHD equations.

- [ ] **Diagnostics, Post-processing & I/O Ecosystem**
  - *Gap:* Only modal energy (`diagnostics.py`), magnetic field norms (`magnetic.py`), and compact HDF5 checkpoints (`checkpoint.py`).
  - *TODO:*
    - Full JOREK-compatible HDF5 output (`xtime`, `energies`, `psi_axis_t`, `psi_bnd_t`, live diagnostic time series) readable by existing JOREK tools and ParaView/VTK exporters (`jorek2vtk`, `jorek2vtk_3d`)
    - IMAS IDS I/O
    - Core tokamak diagnostics: $q$-profile (`q_fmhd`, `determine_q_profile`), flux-surface tracing & flux-surface averages (`find_flux_surfaces`), Poincaré field-line integration (`jorek2_poincare`), strike-point heat fluxes & wall electromagnetic forces (`find_strike`, `jorek2_wall_forces`, `jorek2_SOLcurrent`), 3D volume/surface integrals (`integrals_3D`), synthetic fast camera
    - "Same-simulator" validation suite: automated physical benchmarks comparing linear growth rates, nonlinear saturation amplitudes, energy histories, and phase-aligned mode shapes against JOREK reference runs across CPU and GPU

---

## 3. Suggested Next Milestones

1. **Milestone 1 — Generalize circular JAX simulator (P0):** Vectorize preprocessing on GPU (removing `ordered_inputs` scalar loops & `two_rank` hacks), support arbitrary $n_{\mathrm{tor}} / n_{\mathrm{plane}}$ via `jnp.fft.rfft`, wire general `model199.py` + TOML/namelist & 1D profile ingestion into `timestep.py`.
2. **Milestone 2 — Standalone equilibrium & X-point meshes (P0):** Implement polar/flux-aligned/X-point grid generation, a JAX Grad-Shafranov solver, and a general GPU sparse preconditioner per mode family (removing the circular-ring restriction in `radial.py`).
3. **Milestone 3 — Production tokamak physics (P1):** Add $v_\parallel$ and two-temperature ($T_e, T_i$) reduced/full MHD (`model600`/`model750` core), open-field-line Mach-1 / sheath boundary conditions, and adaptive timestepping.
4. **Milestone 4 — Free-boundary, mitigation & multi-GPU (P1–P3):** Add STARWALL/CARIDDI vacuum-wall coupling, fluid impurities/neutrals & SPI/MGI sources, multi-GPU sharding, and VTK/Poincaré/q-profile diagnostics.
