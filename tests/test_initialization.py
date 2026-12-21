"""Independent grids, equilibria and MHD initial states from JOREK inputs."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    EquilibriumProfiles,
    FluxProfile,
    GridSpacing,
    compare_physics,
    fixed_boundary_fluxes,
    flux_aligned_mesh,
    initial_state,
    initialize_from_namelist,
    load_namelist,
    load_restart,
    polar_mesh,
    rectangular_mesh,
    solve_equilibrium,
    square_polar_mesh,
)
from jorex.cli import main
from jorex.core.flux import limiter_edges

DATA = Path(__file__).parent / "data/trajectories"


def test_uniform_current_and_axis_extremum():
    constant = FluxProfile(1.0, 1.0, (0.0, 0.0, 0.0, 1.0, 5.0))
    profiles = EquilibriumProfiles(10.0, constant, constant, constant)
    mesh = rectangular_mesh(7, 6, 9.0, 11.0, -1.0, 1.0)
    edges = limiter_edges(mesh)
    np.testing.assert_array_equal(edges.sum(axis=0), [6, 5, 6, 5])
    # Even when every vertex is marked, shared edges must be excluded.
    all_marked = replace(mesh, boundary=np.full_like(mesh.boundary, 3))
    np.testing.assert_array_equal(limiter_edges(all_marked), edges)
    eq = solve_equilibrium(mesh, profiles)
    assert eq.iterations == 1 and eq.relative_residual < 1.0e-12
    np.testing.assert_allclose(eq.current[:, 0], 1.0, atol=1.0e-12)
    np.testing.assert_allclose(eq.current[:, 1:], 0.0, atol=2.0e-10)
    state = initial_state(eq, n_tor=1, n_plane=1, tstep=10.0)
    np.testing.assert_allclose(fixed_boundary_fluxes(state), [eq.axis_flux, 0.0], atol=1.0e-11)
    assert eq.axis_flux < 0 and np.all(state.deltas == 0)


@pytest.mark.parametrize(
    "name", ["rectangle_199", "poloidal_199", "polar_710", "shaped_199", "square_polar_199"]
)
def test_generated_equilibrium_against_fortran(name):
    root = DATA / name
    expected = load_restart(root / "initial.h5")
    model = expected.model
    amplitudes = np.array([1.0, -0.35, 0.45, 0.8]) * (1.0e-6 if model == 710 else 1.0e-5)
    if name == "poloidal_199":
        amplitudes *= 10  # Resolve the otherwise tiny mean kinetic energy.
    state, config = initialize_from_namelist(
        root / "startup.input",
        model,
        n_tor=5,
        n_plane=8,
        n_period=expected.n_period,
        amplitudes=amplitudes,
    )
    assert config.steps == 6 and state.index_now == state.t_now == 0
    assert config.blocks[0].dt == state.tstep
    for key in ("vertex", "index", "boundary"):
        np.testing.assert_array_equal(getattr(state, key), getattr(expected, key))
    # JOREK interpolates a fitted contour, JOREX solves the isoflux equation
    # directly. The initial shaped grid has equal topology and slightly
    # different nodal locations after flux-surface alignment.
    tol = 3.0e-6 if name == "shaped_199" else 1.0e-11
    np.testing.assert_allclose(state.size, expected.size, rtol=0, atol=1.0e-12)
    np.testing.assert_allclose(state.x, expected.x, rtol=0, atol=tol)
    sample = compare_physics(state, expected, mesh_atol=tol)
    assert sample.magnetic_error.max() < 5.0e-4
    assert sample.thermal_error.max() < 5.0e-4
    for i in range(len(state.fields)):
        diff = np.linalg.norm(state.values[..., i] - expected.values[..., i])
        assert diff <= 1.0e-3 * np.linalg.norm(expected.values[..., i])
    if model == 710:
        np.testing.assert_allclose(state.fprof_eq, expected.fprof_eq, atol=1.0e-6)


def test_moving_axis_newton_and_profile_curvature():
    p = load_namelist(DATA / "tearing_199/input", 199, n_tor=5).physics.equilibrium
    mesh = polar_mesh(9, 12, 10.0, 0.0, 1.0, ellip=1.2, tria_u=0.15, tria_l=0.15)
    picard = solve_equilibrium(mesh, p)
    newton = solve_equilibrium(mesh, p, method="newton")
    assert newton.iterations < picard.iterations
    np.testing.assert_allclose(newton.psi, picard.psi, atol=1.0e-9)
    profile = FluxProfile(1.0, 0.15, (-0.4, 0.2, 0.1, 0.7, 0.65), (0.05, 0.5, 0.1, False))
    width = 0.42
    x = jnp.float64(0.47)
    d2 = jax.grad(lambda z: profile.evaluate(z, width)[1])(x) / width
    np.testing.assert_allclose(profile.evaluate(x, width, curvature=True)[2], d2, rtol=2.0e-13)
    d3 = jax.grad(lambda z: profile.evaluate(z, width, curvature=True)[2])(x) / width
    np.testing.assert_allclose(profile.evaluate(x, width, third=True)[3], d3, rtol=2.0e-13)
    with pytest.raises(RuntimeError, match="residual"):
        solve_equilibrium(mesh, p, max_iterations=1)


def test_flux_mesh_accumulation_and_inverted_grid():
    mesh = polar_mesh(7, 10, 10.0, 0.0, 1.0)
    profiles = load_namelist(DATA / "aligned_199/input", 199, n_tor=5).physics.equilibrium
    eq = solve_equilibrium(mesh, profiles)
    spacing = GridSpacing((0.65, 0.86), (0.13, 0.09), 0.75)
    grid = flux_aligned_mesh(eq, 9, 12, spacing=spacing, fix_axis_nodes=True)
    assert grid.vertex.shape == (96, 4)
    assert np.all(grid.size[grid.vertex < 12, 2:] == 0)
    assert np.all(grid.index[:12, 0] == 0)
    rz = grid.x[:, 0] - grid.x[0, 0]
    radius = np.linalg.norm(rz, axis=1).reshape(9, 12)
    assert np.all(np.diff(radius, axis=0) > 0.0)
    with pytest.raises(ValueError, match="Jacobian"):
        solve_equilibrium(replace(mesh, x=mesh.x * [1.0, -1.0]), profiles)
    with pytest.raises(ValueError, match="widths"):
        GridSpacing(widths=(0.0, 0.01))


def test_initial_checkpoint_cli(tmp_path, monkeypatch):
    output = tmp_path / "initial.h5"
    monkeypatch.setattr(
        "sys.argv",
        [
            "jorex",
            "--namelist",
            str(DATA / "polar_710/startup.input"),
            "--model",
            "710",
            "--n-tor",
            "5",
            "--n-plane",
            "8",
            "--n-period",
            "2",
            "--amplitudes",
            "1e-6",
            "--equilibrium-only",
            "--output",
            str(output),
        ],
    )
    main()
    state = load_restart(output)
    assert (state.model, state.n_tor, state.n_period, state.index_now) == (710, 5, 2, 0)
    np.testing.assert_array_equal(state.values[:, 1], state.values[:, 2])
    assert state.fprof_eq is not None
    with pytest.raises(ValueError, match="restart file"):
        initialize_from_namelist(DATA / "polar_710/input", 710, n_tor=5)


def test_unequal_square_polar_core():
    # The tangent on the vertical interfaces must have length ΔZ/3.
    # The analogous horizontal tangent uses ΔR/3.
    mesh = square_polar_mesh(5, 6, 8, 9.8, 10.2, -0.2, 0.2, 1.0)
    assert mesh.x.shape == (196, 4, 2)
    assert mesh.vertex.shape == (164, 4)
    assert mesh.index.max() == 699
    assert np.count_nonzero(mesh.boundary) == 18
    assert limiter_edges(mesh).sum() == 18
    expected = np.tile(np.repeat([0.10, 0.08], [4, 5]), 2) / 3
    lengths = abs(mesh.size[20:38, [0, 3], 2])
    np.testing.assert_allclose(lengths, np.broadcast_to(expected[:, None], lengths.shape))
    # Each corner has two descriptions of the same outward derivative.
    np.testing.assert_array_equal(mesh.index[[30, 35, 41, 46], 1], mesh.index[[51, 34, 40, 45], 1])
    profiles = load_namelist(DATA / "square_polar_199/input", 199, n_tor=5).physics.equilibrium
    eq = solve_equilibrium(mesh, profiles, method="newton")
    assert eq.relative_residual < 1.0e-10
    np.testing.assert_allclose(eq.axis_flux, -0.202665295, atol=1.0e-9, rtol=0.0)
    with pytest.raises(ValueError, match="fit"):
        square_polar_mesh(5, 5, 4, 9.0, 11.0, -1.0, 1.0, 1.0)
