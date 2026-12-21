"""Device equilibrium recovery and implicit derivatives at fixed geometry."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    load_namelist,
    polar_mesh,
    prepare_equilibrium,
    rectangular_mesh,
    solve_equilibrium,
    square_polar_mesh,
)

DATA = Path(__file__).parent / "data/trajectories"


@pytest.mark.parametrize(
    "mesh,method",
    [
        (rectangular_mesh(7, 6, 9.0, 11.0, -1.0, 1.0), "picard"),
        (square_polar_mesh(5, 5, 5, 9.8, 10.2, -0.2, 0.2, 1.0), "newton"),
        (polar_mesh(7, 8, 10.0, 0.0, 1.0, fix_axis_nodes=True), "newton"),
    ],
)
def test_device_solution_against_sparse_host(mesh, method):
    profiles = load_namelist(DATA / "aligned_199/input", 199, n_tor=5).physics.equilibrium
    host = solve_equilibrium(mesh, profiles, tolerance=1.0e-11)
    result = solve_equilibrium(mesh, profiles, method=method, tolerance=1.0e-11, backend="jax")
    assert result.relative_residual < 1.0e-11
    np.testing.assert_allclose(result.psi, host.psi, atol=1.0e-10, rtol=0)
    np.testing.assert_allclose(result.current, host.current, atol=1.0e-9, rtol=0)


def test_device_equilibrium_implicit_gradients():
    mesh = polar_mesh(7, 10, 10.0, 0.0, 1.0, ellip=1.2, tria_l=0.13, tria_u=0.13)
    profile = load_namelist(DATA / "polar_710/input", 710, n_tor=5).physics.profile
    run = prepare_equilibrium(mesh, profile, method="newton", tolerance=1.0e-11)

    def objective(scales):
        solution = run(*scales)
        # Probe nodal flux as well as the motion of the axis extremum.
        return solution.axis_flux + jnp.mean(solution.psi[:, 0])

    scales = jnp.array([1.1, 0.92])
    y, gradient = jax.value_and_grad(objective)(scales)
    assert np.isfinite(y)
    np.testing.assert_allclose(gradient, jax.jacfwd(objective)(scales), rtol=1.0e-10, atol=1.0e-12)
    h = 1.0e-4
    eye = jnp.eye(2)
    numeric = jax.vmap(lambda d: (objective(scales + h * d) - objective(scales - h * d)) / (2 * h))(
        eye
    )
    np.testing.assert_allclose(gradient, numeric, rtol=2.0e-7, atol=1.0e-9)
    assert np.all(abs(gradient) > 1.0e-4)


def test_device_equilibrium_failure_status():
    mesh = polar_mesh(4, 6, 10.0, 0.0, 1.0)
    profile = load_namelist(DATA / "aligned_199/input", 199, n_tor=5).physics.equilibrium
    run = prepare_equilibrium(mesh, profile, max_iterations=1)
    assert not bool(run().converged)
    with pytest.raises(RuntimeError, match="residual"):
        solve_equilibrium(mesh, profile, max_iterations=1, backend="jax")
    with pytest.raises(ValueError, match="backend"):
        solve_equilibrium(mesh, profile, backend="missing")


def test_direct_fprofile_device_equilibrium():
    mesh = polar_mesh(7, 8, 10.0, 0.0, 1.0, fix_axis_nodes=True)
    profiles = load_namelist(DATA / "linear_710/fprofile.input", 710).physics.profile
    host = solve_equilibrium(mesh, profiles, method="newton")
    device = solve_equilibrium(mesh, profiles, method="newton", backend="jax")
    np.testing.assert_allclose(device.psi, host.psi, atol=2.0e-10, rtol=0)
    np.testing.assert_allclose(device.current, host.current, atol=1.0e-8, rtol=0)


def test_prescribed_flux_and_implicit_gradient():
    from jorex import boundary_nodes

    mesh = polar_mesh(7, 10, 10.0, 0.0, 1.0, fix_axis_nodes=True)
    profile = load_namelist(DATA / "aligned_199/input", 199).physics.equilibrium
    nodes = boundary_nodes(mesh)
    r = mesh.x[nodes, 0, 0]
    table = np.column_stack((0.3 + 0.0003 * r**2, 0.0006 * r, np.zeros_like(r)))
    host = solve_equilibrium(mesh, profile, method="newton", external_flux=table)
    run = prepare_equilibrium(mesh, profile, external_flux=table)
    device = run()
    assert device.converged
    np.testing.assert_allclose(host.psi[nodes, 0], table[:, 0], atol=1e-14)
    np.testing.assert_allclose(host.boundary_flux, table[:, 0].min(), atol=1e-12)
    np.testing.assert_allclose(device.psi, host.psi, atol=1e-10)
    np.testing.assert_allclose(device.axis_flux, host.axis_flux, atol=1e-10)

    def observable(scale):
        eq = run(scale)
        return eq.axis_flux + jnp.mean(eq.psi[:, 0])

    h = 1e-4
    numeric = (observable(1 + h) - observable(1 - h)) / (2 * h)
    np.testing.assert_allclose(jax.grad(observable)(1.0), numeric, rtol=1e-7)

    with pytest.raises(ValueError, match="finite rows"):
        solve_equilibrium(mesh, profile, external_flux=table[:-1])
