"""Analytic nulls, connected separatrix patches, targets and startup."""

from dataclasses import replace

import jax
import numpy as np
import pytest

from jorex import (
    BoundaryRegion,
    CellRegion,
    Diffusivity,
    advance,
    diverted_equilibrium,
    fixed_boundary_fluxes,
    flux_aligned_mesh,
    flux_surfaces,
    initial_state,
    initialize_from_namelist,
    load_namelist,
    load_restart,
    prepare_stepper,
    sample_fields,
    solve_equilibrium,
    trace_field_lines,
    volume_integrals,
    write_checkpoint,
)
from jorex.core.flux import limiter_edges
from jorex.core.ordered_inputs import _basis, interpolate_planes
from jorex.diagnostics.field_lines import _neighbours
from jorex.solvers.assembly import _layout


@pytest.mark.parametrize("xcase", (1, 2, 3))
def test_flux_patches_and_nulls(xcase):
    eq = diverted_equilibrium(6, 16, 2, 2, 4, xcase=xcase, n_wall=1)
    mesh = eq.mesh
    nulls = 2 if xcase == 3 else 1
    np.testing.assert_array_equal(
        np.bincount(mesh.regions, minlength=6),
        [
            0,
            5 * 16,
            2 * (16 + 6 * nulls),
            0 if xcase == 2 else 12,
            0 if xcase == 1 else 12,
            16 + 6 * nulls,
        ],
    )
    # Every unpaired non-collapsed edge must have one physical label.
    values = mesh.index[mesh.vertex, 0]
    adjacency = _neighbours(values)
    external = (adjacency[..., 0] < 0) & (values != np.roll(values, -1, axis=1))
    np.testing.assert_array_equal(mesh.boundary_regions != 0, external)
    np.testing.assert_array_equal(limiter_edges(mesh), external)
    # A common value at a seam alone does not guarantee an unbroken
    # cubic edge. Compare orientation and tangents away from the endpoints.
    p = np.array([0.17, 0.5, 0.83])
    s = np.stack((p, np.ones_like(p), 1 - p, np.zeros_like(p)))
    t = np.stack((np.zeros_like(p), p, np.ones_like(p), 1 - p))
    fields = np.concatenate((mesh.x, eq.psi[..., None]), axis=-1)
    patch = (fields[mesh.vertex] * mesh.size[..., None]).reshape(-1, 16, 3)
    basis = _basis(s.ravel(), t.ravel())[0].reshape(4, len(p), 16)
    cell, side = np.where(adjacency[..., 0] >= 0)
    neighbour, face = adjacency[cell, side].T
    np.testing.assert_allclose(
        basis[side] @ patch[cell], basis[face, ::-1] @ patch[neighbour], atol=1e-13, rtol=0.0
    )

    # X-point frames share a value, two radial spokes and two tangents.
    ids, count = np.unique(mesh.index[:, 0], return_counts=True)
    assert sum(count == 4) == nulls
    for key in ids[count == 4]:
        rows = mesh.index[:, 0] == key
        assert [len(np.unique(col)) for col in mesh.index[rows].T] == [1, 2, 2, 4]
        np.testing.assert_allclose(eq.psi[rows, :3], 0, atol=1e-14)
        assert np.all(eq.psi[rows, 3] != 0)
        assert np.sum(values == key) == 8
    radius = mesh.x[:, 0, 0]
    # Compare the independent force-balance profile drive with Δ*ψ.
    source = eq.profiles.current(radius, 1 + eq.psi[:, 0] / eq.width, eq.width, xp=np)
    np.testing.assert_allclose(source, eq.current[:, 0], atol=1e-14)


def test_double_null_normalizes_to_the_active_saddle_and_excludes_private_flux():
    eq = diverted_equilibrium(6, 16, 2, 2, 4, xcase=3, n_wall=1)
    state = initial_state(eq, model=199, tstep=1e-4, seeds={})
    assert state.values[state.boundary != 0, 0, 0, 0].min() < 0
    np.testing.assert_allclose(fixed_boundary_fluxes(state), [-0.1, 0.0], atol=1e-14)
    data = interpolate_planes(state)
    np.testing.assert_allclose([data["psi_axis"], data["psi_bnd"]], [-0.1, 0.0], atol=1e-14)

    # The two branches of ψ_N = 1 have q = -1 and q = 1-2y². Integrate
    # the cross section independently. The two private lobes are excluded.
    y, w = np.polynomial.legendre.leggauss(40)
    area = 1.5 * w @ (np.sqrt(100 + 20 * (1 - 2 * y * y)) - np.sqrt(80.0))
    actual = volume_integrals(state, f0=10.0)
    np.testing.assert_allclose(actual["area_t"], area, rtol=0.005)
    np.testing.assert_allclose(actual["R_bnd_t"], np.sqrt(80.0), atol=1e-12)
    q = flux_surfaces(state, [0.25, 0.95], f0=10.0).q
    assert q[1] < q[0] < 0
    values = state.values.copy()
    upper = np.isclose(state.x[:, 0, 1], 1.5) & np.isclose(state.x[:, 0, 0], np.sqrt(80.0))
    values[upper, 0, 0, 0] -= 1e-4
    np.testing.assert_allclose(fixed_boundary_fluxes(replace(state, values=values)), [-0.1, -1e-4])


@pytest.mark.parametrize(
    "xcase,forward,backward",
    [
        (1, BoundaryRegion.LOWER_OUTER_TARGET, BoundaryRegion.LOWER_INNER_TARGET),
        (2, BoundaryRegion.UPPER_INNER_TARGET, BoundaryRegion.UPPER_OUTER_TARGET),
        (3, BoundaryRegion.LOWER_OUTER_TARGET, BoundaryRegion.UPPER_OUTER_TARGET),
    ],
)
def test_open_private_and_closed_lines(xcase, forward, backward):
    eq = diverted_equilibrium(6, 16, 2, 2, 4, xcase=xcase, n_wall=1)
    state = initial_state(eq, tstep=1e-4, seeds={}, n_tor=1, n_plane=1)
    private = CellRegion.UPPER_PRIVATE if xcase == 2 else CellRegion.LOWER_PRIVATE
    leg = state.x[state.vertex[state.regions == private][0], 0].mean(axis=0)
    points = [(10.5, 0.0), (11.0, 0.0), leg]
    f0 = eq.profiles.f0
    psi = sample_fields(state, points, f0=f0).psi_n
    assert 0 < psi[0] < psi[2] < 1 < psi[1]
    for direction, target in ((1, forward), (-1, backward)):
        lines = trace_field_lines(state, points, f0=f0, periods=8, direction=direction)
        np.testing.assert_array_equal(lines.hit_wall, [False, True, True])
        assert lines.hit_region[0] == BoundaryRegion.INTERIOR
        assert lines.hit_region[1] == target
        # A private line returns to the same divertor in both directions.
        assert np.sign(lines.end[2, 1]) == np.sign(leg[1])
        np.testing.assert_allclose(abs(lines.end[1:, 1]), 1.875, atol=1e-11)
        np.testing.assert_allclose(sample_fields(state, lines.end, f0=f0).psi_n, psi, atol=2e-7)


def test_diverted_namelist_step_and_checkpoint(tmp_path):
    path = tmp_path / "input"
    path.write_text("""&in1
 xpoint=.true., xcase=3, grid_to_wall=.true.,
 n_flux=4, n_tht=8, n_open=1, n_private=1, n_leg=3,
 n_tor=1, n_plane=1, nstep=1, tstep=1d-4
/
""")
    state, config = initialize_from_namelist(path)
    assert config.ignored_keys == ()
    assert state.regions.shape == (64,)
    result, solve = advance(
        state, **config.solver_options, batch_size=8, check_linear_residual=True
    )
    assert result.index_now == 1
    assert np.isfinite(result.values).all()
    assert 0 < solve.linear_residual.rhs_norm
    assert solve.linear_residual.residual_norm < 1e-8 * solve.linear_residual.rhs_norm
    target = tmp_path / "state.h5"
    write_checkpoint(target, result)
    loaded = load_restart(target)
    np.testing.assert_array_equal(loaded.regions, state.regions)
    np.testing.assert_array_equal(loaded.boundary_regions, state.boundary_regions)
    np.testing.assert_allclose(fixed_boundary_fluxes(loaded), [-0.1, 0.0], atol=1e-6)
    assert load_namelist(path, loaded).physics == config.physics
    path.write_text("&in1 nstep=1 tstep=1d-4 /")
    continuation = load_namelist(path, loaded)
    assert continuation.physics == config.physics
    # Check a second step with nonconstant profiles after the nulls have moved.
    options = continuation.solver_options
    options["physics"] = replace(
        continuation.physics,
        heat=1e-4,
        heat_center=1.0,
        heat_width=0.03,
        zk_perp=0.01,
        heat_diffusivity=Diffusivity(fraction=0.8, center=1.0, width=0.04),
    )
    expected, _ = advance(result, **options, batch_size=8, device_assembly=False)
    stepper = prepare_stepper(loaded, **options, batch_size=8)
    values, delta = jax.jit(stepper.step)(loaded.values, loaded.deltas)
    np.testing.assert_allclose(delta, expected.deltas, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(values, expected.values, rtol=1e-7, atol=1e-10)
    path.write_text("&in1 xcase=1 /")
    with pytest.raises(ValueError, match="xcase disagrees"):
        load_namelist(path, loaded)


@pytest.mark.parametrize("wall", ["wall_file='wall.dat'", "n_limiter=4", "n_wall_blocks=1"])
def test_diverted_external_wall_rejected(tmp_path, wall):
    path = tmp_path / "input"
    path.write_text(f"&in1 xpoint=.true. n_open=2 n_private=2 n_leg=4 {wall} /")
    with pytest.raises(ValueError, match="external walls"):
        load_namelist(path, 199)
    with pytest.raises(ValueError, match="external walls"):
        initialize_from_namelist(path)


def test_diverted_disabled_wall_file_and_continuation_keys(tmp_path):
    path = tmp_path / "input"
    path.write_text("""&in1
 xpoint=.true., xcase=1, amin=1.1, ellip=1.4, flux_width=0.12,
 wall_file='none', n_limiter=0, n_wall_blocks=0,
 n_flux=4, n_tht=8, n_open=1, n_private=1, n_leg=3,
 n_tor=1, n_plane=1, nstep=0, tstep=1d-4
/
""")
    state, config = initialize_from_namelist(path)
    assert config.ignored_keys == ()
    continuation = load_namelist(path, state)
    assert continuation.physics == config.physics
    assert not {"amin", "ellip", "flux_width", "wall_file"}.intersection(continuation.ignored_keys)


def test_fixed_polar_axis_leaves_full_mhd_xpoint_derivatives_active():
    eq = diverted_equilibrium(6, 16, 2, 2, 4, fix_axis_nodes=True)
    state = initial_state(eq, model=710, tstep=1e-4, seeds={})
    _layout(state, linear_run=False, fix_axis_nodes=True)
    np.testing.assert_allclose(fixed_boundary_fluxes(state), [-0.1, 0], atol=1e-14)
    assert np.isfinite(state.fprof_eq).all()


def test_refined_analytic_grid_reduces_discrete_force_imbalance():
    coarse = diverted_equilibrium(4, 8, 1, 1, 3, xcase=3, n_wall=1)
    fine = diverted_equilibrium(10, 32, 3, 3, 6, xcase=3, n_wall=1)
    assert 0 < fine.relative_residual < 0.3 * coarse.relative_residual
    with pytest.raises(ValueError, match="isoflux"):
        solve_equilibrium(fine.mesh, fine.profiles)
    with pytest.raises(ValueError, match="diverted_equilibrium"):
        flux_aligned_mesh(fine, 6, 16)
    with pytest.raises(ValueError, match="target"):
        diverted_equilibrium(6, 16, 2, 2, 4, leg_length=0.01)
    with pytest.raises(ValueError, match="R=0"):
        diverted_equilibrium(6, 16, 2, 2, 4, r_geo=2.5)


def test_custom_profiles_and_core_seeding_do_not_confuse_private_patches(tmp_path):
    path = tmp_path / "input"
    path.write_text("""&in1
 xpoint=.true., xcase=2, n_flux=6, n_tht=19, n_open=2, n_private=2, n_leg=4,
 T_0=0.01, T_1=0.009, nstep=0, tstep=1d-4
/
""")
    with pytest.warns(RuntimeWarning, match="do not balance"):
        state, config = initialize_from_namelist(path, seeds={"psi": [1e-5, 0]})
    assert config.steps == 0 and config.physics.equilibrium.t0 == 0.01
    core = state.regions == CellRegion.CORE
    assert np.count_nonzero(core) == 5 * 19
    assert np.any(state.values[state.vertex[core], 1, 0, 0])
    assert not np.any(state.values[state.vertex[~core], 1:, :, 0])


def test_diverted_full_mhd_continues_toroidal_field_into_sol():
    from jorex import FullMHD, NumericalProfile
    from jorex.core.flux import flux_search
    from jorex.stepping.timestep import _step_system

    eq = diverted_equilibrium(6, 16, 2, 2, 4, xcase=3, n_wall=1)
    state = initial_state(eq, model=710, tstep=1e-4, seeds={})
    grid = np.linspace(0.0, 2.0, 401)
    f_exact = np.sqrt(eq.profiles.f0**2 - 2.0 * eq.profiles.ffprime.core * eq.width * (grid - 1.0))
    exact_profiles = replace(eq.profiles, fprofile=NumericalProfile(grid, f_exact))
    state_exact = initial_state(
        replace(eq, profiles=exact_profiles), model=710, tstep=1e-4, seeds={}
    )

    sol_nodes = np.unique(state.vertex[state.regions == CellRegion.SOL])
    np.testing.assert_allclose(
        state.fprof_eq[sol_nodes, 0], state_exact.fprof_eq[sol_nodes, 0], atol=1e-8, rtol=0.0
    )
    edges = flux_search(state)
    inner_sol = np.setdiff1d(sol_nodes, np.flatnonzero(state.boundary))
    dofs = state.index[inner_sol, 0]
    n_dof = int(state.index.max()) + 1
    for device in (True, False):
        _, _, rhs = _step_system(
            state, FullMHD(eta=1e-3, profile=eq.profiles), edges, state.tstep, 16, device
        )
        _, _, rhs_exact = _step_system(
            state_exact, FullMHD(eta=1e-3, profile=exact_profiles), edges, state.tstep, 16, device
        )
        r = np.asarray(rhs).reshape(n_dof, 8, 3)
        r_ex = np.asarray(rhs_exact).reshape(n_dof, 8, 3)
        np.testing.assert_allclose(r[dofs, 3:5, 0], r_ex[dofs, 3:5, 0], rtol=1e-4, atol=1e-12)
        np.testing.assert_allclose(r[dofs, 0, 0], r_ex[dofs, 0, 0], rtol=1e-4, atol=1e-12)


def test_diverted_xpoint_tracks_vertical_seam_displacement_and_shifted_surfaces():
    import jax.numpy as jnp

    from jorex.core.flux import _diverted_locations, flux_search

    eq = diverted_equilibrium(6, 16, 2, 2, 4, xcase=1, n_wall=1)
    state = initial_state(eq, model=199, tstep=1e-4, seeds={})
    seeds = jnp.asarray(flux_search(state))
    rz = jnp.asarray(state.x[state.vertex] * state.size[..., None])
    for sign, expected_psi in ((1.0, -0.0014984518), (-1.0, 0.0015015425)):
        vals = state.values.copy()
        vals[:, 0, :, 0] += sign * 1e-3 * state.x[..., 1]
        psi = jnp.asarray(vals[state.vertex, 0, :, 0] * state.size)
        loc = _diverted_locations(psi, rz, seeds)
        np.testing.assert_allclose(float(loc[3]), expected_psi, atol=1e-7)
        assert abs(float(loc[5]) - (-1.5)) > 2e-3
        grad = jax.grad(lambda p: _diverted_locations(p, rz, seeds)[3])(psi)
        assert np.all(np.isfinite(grad))

    # A vertical shift moves outer closed flux surfaces slightly into initial SOL cells.
    vals = state.values.copy()
    vals[:, 0, :, 0] -= 5e-3 * state.x[..., 1]
    surfaces = flux_surfaces(replace(state, values=vals), [0.5, 0.95], f0=10.0)
    assert surfaces.q[1] < surfaces.q[0] < 0
