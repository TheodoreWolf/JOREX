"""Quintic Model 199 evolution, including an independent live JOREK trajectory."""

import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg.lapack import dgesv, dgetrs
from scipy.special import j0, jn_zeros, jvp

from jorex import ParallelFlow, ReducedMHD, rectangular_mesh
from jorex.core.refinement import bezier_space
from jorex.solvers.galerkin import _rule
from jorex.stepping.quintic import QuinticState, advance, assemble, harmonic_energies

_STEPS = (0.03, 0.019, 0.037)


def _case(params):
    mesh = rectangular_mesh(3, 3, 2.0, 5.0, -1.5, 1.5)
    # The same quadratic mapping expressed in the two endpoint conventions.
    # JOREX takes cubic coordinates. JOREK consumes degree-elevated coordinates.
    r, z = mesh.x[:, 0].T.copy()
    c = r - 3.5
    mesh.x[:, 0, 0] += 0.05 * c * z
    mesh.x[:, 0, 1] += 0.04 * c**2
    mesh.x[:, 1, 0] += 0.05 * z
    mesh.x[:, 1, 1] = 0.08 * c
    mesh.x[:, 2, 0] = 0.05 * c
    mesh.x[:, 3, 0] = 0.05
    elevated = np.zeros((len(r), 9, 2))
    elevated[:, :4] = mesh.x * np.array([1, 3 / 5, 3 / 5, 9 / 25])[None, :, None]
    elevated[:, 4, 1] = 0.08 * 9 / 20

    rng = np.random.default_rng(5199)
    values = rng.uniform(-0.003, 0.003, (len(r), 3, 9, 6))
    values[:, 0, 0] += [0.3, 0.02, -0.4, 0.05, 1.1, 0.8]
    deltas = rng.uniform(-0.0002, 0.0002, values.shape)
    space = bezier_space(mesh, order=5)
    state = QuinticState(space, values, deltas, params.dt_prev, 0.0, 1.0, t_now=0.04, index_now=1)
    options = params._asdict()
    del options["dt"], options["dt_prev"]
    physics = ReducedMHD(
        **options,
        keep_current=False,
        eta_t_dependent=False,
        visco_t_dependent=False,
        visco_num=2e-5,
    )
    return state, physics, elevated


def _upstream(work, initial, elevated, params, visco_num):
    """Free run with Fortran assembly, wall, update and energies. No JOREX feedback."""
    mesh = initial.space.mesh
    fields = (initial.values, initial.deltas)
    delta = None
    prev = initial.tstep
    for dt in (*_STEPS, 0.0):
        with (work / "input.bin").open("wb") as stream:
            np.array([len(mesh.vertex), len(mesh.x), delta is not None], np.int32).tofile(stream)
            np.array([dt, prev, *params[2:], visco_num]).tofile(stream)
            for i, flag in enumerate(mesh.boundary):
                np.int32(flag).tofile(stream)
                for data in (elevated, *fields):
                    data[i].ravel(order="F").tofile(stream)
            for v, sizes in zip(mesh.vertex, initial.space.size, strict=True):
                (v + 1).astype(np.int32).tofile(stream)
                sizes.ravel(order="F").tofile(stream)
            if delta is not None:
                delta.tofile(stream)
        subprocess.run([work / "probe"], cwd=work, check=True)
        n = initial.values.size
        with (work / "reference.bin").open("rb") as stream:
            raw = np.fromfile(stream, count=2 * n)
            fields = raw.reshape(len(mesh.x), 2, 6, 9, 3).transpose(1, 0, 4, 3, 2)
            energy = np.fromfile(stream, count=6).reshape(2, 3)
            if dt:
                rhs = np.fromfile(stream, count=n)
                matrix = np.fromfile(stream, count=n * n).reshape(n, n, order="F")
                lu, piv, delta, info = dgesv(matrix, rhs)
                assert info == 0
                # Correct the dense solve once. The wall diagonal is 1e12
                # while the highest mixed derivatives have tiny mass entries.
                correction, info = dgetrs(lu, piv, rhs - matrix @ delta)
                assert info == 0
                delta += correction
                prev = dt
            else:
                matrix = rhs = None
            assert not stream.read(1)
        yield fields, energy, matrix, rhs


def _check_blocks(actual, expected):
    # Compare against the peak of each of the 36 equation/trial blocks.
    # Check penalties separately so they cannot hide physical matrix errors.
    wall = expected == 1.0e12
    np.testing.assert_array_equal(actual[wall], expected[wall])
    shape = (81, 6, 3) * expected.ndim
    axes = tuple(i for i in range(len(shape)) if i % 3 != 1)
    peak = np.where(wall, 0.0, abs(expected)).reshape(shape).max(axis=axes)
    error = abs(actual - expected).reshape(shape).max(axis=axes)
    relative = np.divide(error, peak, out=np.zeros_like(error), where=peak != 0)
    print(f"max absolute={error.max():.3e} block-relative={relative.max():.3e}")
    np.testing.assert_array_equal(error[peak == 0], 0.0)
    assert np.max(relative) < 5.0e-13


def test_live_quintic_mhd(pytestconfig, tmp_path, synthetic_element):
    src = pytestconfig.getoption("--jorek-src")
    if src is None:
        pytest.skip("pass --jorek-src to compile the quintic Model 199 trajectory")
    build = Path(__file__).parent / "fortran" / "build_quintic_mhd.sh"
    subprocess.run(["bash", build, src.resolve()], cwd=tmp_path, check=True)
    base = synthetic_element[-1]
    final = []
    for params in (base, base._replace(zeta=0.0)):
        state, physics, elevated = _case(params)
        reference = _upstream(tmp_path, state, elevated, params, physics.visco_num)
        for i, (fields, energy, matrix, rhs) in enumerate(reference):
            # Bound the error separately for every harmonic and equation,
            # in both the fields and the increments. Also check nodal values
            # without any scaling by the large fourth-order offsets.
            error = abs(np.stack((state.values, state.deltas)) - fields)
            scale = np.max(abs(fields), axis=(1, 3))
            worst = np.max(np.max(error, axis=(1, 3)) / scale)
            nodal = np.max(error[:, :, :, 0])
            actual = harmonic_energies(state)
            relative = np.max(abs(actual / energy - 1))
            print(
                f"zeta={params.zeta} step={i} peak-relative={worst:.3e} "
                f"nodal={nodal:.3e} energy-relative={relative:.3e}"
            )
            assert worst < 5e-7
            assert nodal < 5e-11
            np.testing.assert_allclose(actual, energy, rtol=5e-11, atol=0.0)
            if i == 0:
                a, b = assemble(state, physics, tstep=_STEPS[0])
                _check_blocks(a.toarray(), matrix)
                _check_blocks(b, rhs)
                first_energy = energy
            if i < len(_STEPS):
                state = advance(state, physics, tstep=_STEPS[i])
        assert energy[0, 0] > 1.5 * first_energy[0, 0]
        final.append((actual, energy))
    response, expected = np.subtract(*final)
    print("Gear energy response", expected)
    assert np.max(abs(expected)) > 1.0e-7
    np.testing.assert_allclose(response, expected, rtol=1.0e-5, atol=1.0e-13)


def _diffusion(n):
    # J0(R) sin(Z) is a cylindrical Laplacian eigenfunction with eigenvalue
    # -2 and zero trace on this annulus. Zero T leaves pressure undriven.
    grid = rectangular_mesh(n, n, *jn_zeros(0, 2), 0.0, np.pi)
    space = bezier_space(grid, order=5)
    r, z = grid.x[:, 0].T
    orders = ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2), (2, 2))
    scale = (1, 3 / 5, 9 / 20)
    v = np.zeros((len(r), 1, 9, 6))
    for k, (i, j) in enumerate(orders):
        v[:, 0, k, 4] = 0.5 * scale[i] * scale[j] * jvp(0, r, i) * np.sin(z + j * np.pi / 2)
    v[:, 0, 0, 4] += 1
    return QuinticState(space, v, np.zeros_like(v), 0.25, 0.0, 1.0, n_plane=1)


def _density_error(state, amplitude):
    w, geometry, field = _rule(5)
    mesh = state.space.mesh
    error = 0.0
    for e, v in enumerate(mesh.vertex):
        pos, ds, dt = geometry @ (mesh.x[v] * mesh.size[e, ..., None]).reshape(16, 2)
        r, z = pos.T
        jac = ds[:, 0] * dt[:, 1] - ds[:, 1] * dt[:, 0]
        rho = field[0] @ (state.values[v, 0, :, 4] * state.space.size[e]).ravel()
        error += (w * r * jac) @ (rho - 1 - amplitude * j0(r) * np.sin(z)) ** 2
    return np.sqrt(error)


def test_cylindrical_diffusion():
    physics = ReducedMHD(
        d_par=0.2,
        d_perp=0.2,
        theta=1.0,
        eta_t_dependent=False,
        visco_t_dependent=False,
        keep_current=False,
    )
    errors = []
    for n in (3, 5, 9):
        state = _diffusion(n)
        if n == 3:
            off = advance(state, replace(physics, d_par=0.0, d_perp=0.0))
            np.testing.assert_array_equal(off.deltas, 0.0)
        state = advance(advance(state, physics), physics)
        exact = 0.5 / (1 + 2 * physics.d_perp * state.tstep) ** 2
        errors.append(_density_error(state, exact))
        np.testing.assert_allclose(state.values[:, :, :, [0, 1, 2, 3, 5]], 0.0, atol=1e-13)
    print("weighted density L2 errors", errors)
    assert errors[2] < 4e-8
    assert np.all(np.array(errors[:-1]) > 50 * np.array(errors[1:]))

    # At fixed mesh and final time, compare to the continuous-time mode.
    # Halving the step should reduce backward Euler's leading error by two.
    errors = []
    for count in (1, 2, 4):
        state = _diffusion(5)
        for _ in range(count):
            state = advance(state, physics, tstep=0.5 / count)
        errors.append(_density_error(state, 0.5 * np.exp(-2 * physics.d_perp * 0.5)))
    print("temporal errors", errors)
    assert np.all(np.array(errors[:-1]) > 1.8 * np.array(errors[1:]))


def test_constrained_steps_and_gear_history(synthetic_element):
    initial, physics, _ = _case(synthetic_element[-1])
    first = advance(initial, physics, tstep=_STEPS[0])
    fine = first.refine([0])
    space = fine.space
    assert len(space.hanging) == 2
    # The polynomial transfer is exact, the curved energy quadrature is approximate.
    np.testing.assert_allclose(harmonic_energies(fine), harmonic_energies(first), rtol=1e-6)
    for before, after in ((first.values, fine.values), (first.deltas, fine.deltas)):
        expected = space.prolong(before.swapaxes(1, 2))
        np.testing.assert_array_equal(after.swapaxes(1, 2), expected)
    # Changing the sign of just the previous increment must change the
    # history load linearly, leaving the two elliptic equations untouched.
    dt = _STEPS[1]
    a, b = assemble(fine, physics, tstep=dt)
    without = replace(fine, deltas=np.zeros_like(fine.deltas))
    opposite = replace(fine, deltas=-fine.deltas)
    _, zero = assemble(without, physics, tstep=dt)
    _, minus = assemble(opposite, physics, tstep=dt)
    np.testing.assert_allclose(b - zero, zero - minus, atol=2e-15)
    history = (b - zero).reshape(-1, 6, 3)
    np.testing.assert_array_equal(history[:, 2:4], 0.0)
    assert np.all(np.max(abs(history), axis=(0, 2))[[0, 1, 4, 5]] > 1e-8)

    second = advance(fine, physics, tstep=dt)
    assert second.t_now == first.t_now + dt
    assert second.index_now == initial.index_now + 2 and second.tstep == dt
    np.testing.assert_array_equal(second.values, fine.values + second.deltas)
    # Check every constrained equation, including the padded last batch.
    active = np.ones(len(space.mesh.x), bool)
    active[list(space.hanging.values())] = False
    free = second.deltas[active].transpose(0, 2, 3, 1).reshape(-1, 6, 3)
    np.testing.assert_allclose(space.expand(free), second.deltas.transpose(0, 2, 3, 1))
    residual = a @ free.ravel() - b
    print(
        "max residual",
        np.max(abs(residual)),
        "max wall",
        np.max(abs(free[space.wall])),
        "motion",
        np.max(abs(second.deltas[:, :, 4:]), axis=(0, 1, 2)),
    )
    np.testing.assert_allclose(residual, 0.0, atol=1e-12)
    assert np.max(abs(free[space.wall])) < 1.0e-12
    assert np.all(np.max(abs(second.deltas[:, :, 4:]), axis=(0, 1, 2)) > 1.0e-6)
    bad = fine.deltas.copy()
    bad[next(iter(space.hanging.values())), 1, 8, 5] += 1e-5
    with pytest.raises(ValueError, match="hanging"):
        replace(fine, deltas=bad)


def test_signed_volume_sources(synthetic_element):
    state, physics, _ = _case(synthetic_element[-1])
    # The source profiles saturate throughout the domain. The sum over the
    # value tests is one. For this map the Jacobian with respect to the
    # original rectangular coordinates is 1 + .05 z - .004 (r - 3.5)^2.
    integral_r = 3.5 * 9 * (1 - 0.004 * 1.5**2 / 3)
    rates = np.array([0.08, -0.03])
    _, baseline = assemble(state, physics)
    for sign in (1, -1):
        forced = replace(
            physics, particles=sign * rates[0], heat=sign * rates[1], heat_center=100.0
        )
        _, rhs = assemble(state, forced)
        change = (rhs - baseline).reshape(9, 9, 6, 3)
        expected = sign * rates * integral_r * state.tstep * state.n_plane
        np.testing.assert_allclose(change[:, 0, 4:, 0].sum(axis=0), expected, rtol=2e-13)
        np.testing.assert_allclose(change[:, :, :4], 0.0, atol=1e-14)
        np.testing.assert_allclose(change[:, :, :, 1:], 0.0, atol=1e-14)


def test_linear_freeze_and_validation(synthetic_element):
    initial, physics, _ = _case(synthetic_element[-1])
    updated = advance(initial, replace(physics, linear_run=True))
    for new, old in ((updated.values, initial.values), (updated.deltas, initial.deltas)):
        np.testing.assert_array_equal(new[:, 0], old[:, 0])
        assert np.linalg.norm(new[:, 1:] - old[:, 1:]) > 1e-3
    with pytest.raises(ValueError, match="Model 199"):
        advance(initial, ReducedMHD(parallel=ParallelFlow()))
    with pytest.raises(ValueError, match="fixed-boundary quintic"):
        replace(initial, space=bezier_space(initial.space.mesh))
    with pytest.raises(ValueError, match="values and deltas"):
        replace(initial, deltas=initial.deltas[:, :, :4])
    with pytest.raises(ValueError, match="flux limits"):
        replace(initial, psi_axis=1.0)
    with pytest.raises(ValueError, match="positive timestep"):
        advance(initial, physics, tstep=0.0)
    with pytest.raises(ValueError, match="batch size"):
        advance(initial, physics, batch_size=-1)
    with pytest.raises(ValueError, match="n_plane"):
        replace(initial, n_plane=1)
    initial.space.mesh.x[..., 1] *= -1
    with pytest.raises(ValueError, match="geometry"):
        advance(initial, physics)
