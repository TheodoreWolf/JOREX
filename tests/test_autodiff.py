"""End-to-end autodiff tests for bounded loops, linear solves, and Models 199 & 710."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import bsr_matrix

from jorex.core.flux import _boundary_flux_device
from jorex.core.restart import load_restart
from jorex.models.model710 import FullMHD
from jorex.solvers.device_assembly import _assemble, _groups
from jorex.solvers.linear import (
    SolverSession,
    _operator,
    solve_linear_device,
    solve_linear_device_with_info,
)
from jorex.solvers.radial import _build_families, _build_transpose_families, apply, partition
from jorex.stepping.loops import while_loop_bounded, whilei_loop
from jorex.stepping.timestep import advance, prepare_stepper

DATA = Path(__file__).parent / "data"


def test_while_loop_bounded_matches_scan_for_grad_jvp_and_vmap():
    def run(x0, scale, limit, impl):
        def cond(s):
            return s < limit

        def body(s):
            return scale * s + 0.1

        return while_loop_bounded(cond, body, x0, max_steps=10, implementation=impl)

    x0 = jnp.float64(1.0)
    scale = jnp.float64(1.5)
    limit = jnp.float64(5.0)

    final_w, n_w, hist_w = jax.jit(lambda x, a: run(x, a, limit, "while_loop"))(x0, scale)
    final_s, n_s, hist_s = jax.jit(lambda x, a: run(x, a, limit, "scan"))(x0, scale)
    assert int(n_w) == int(n_s) == 4
    np.testing.assert_allclose(final_w, final_s, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(hist_w[:4], hist_s[:4], rtol=1e-14, atol=1e-15)
    assert bool(jnp.all(jnp.isnan(hist_w[4:])))

    # Reverse-mode grad w.r.t. carry AND closed-over body constant
    g_w = jax.jit(jax.grad(lambda x, a: run(x, a, limit, "while_loop")[0], argnums=(0, 1)))(
        x0, scale
    )
    g_s = jax.jit(jax.grad(lambda x, a: run(x, a, limit, "scan")[0], argnums=(0, 1)))(x0, scale)
    np.testing.assert_allclose(g_w, g_s, rtol=1e-14, atol=1e-15)

    # Loss depending on executed history entries (masked against trailing NaNs)
    def hist_loss(x, a, impl):
        _, n, h = run(x, a, limit, impl)
        valid = jnp.arange(10) < n
        return jnp.sum(jnp.where(valid, h, 0.0) ** 2)

    gh_w = jax.jit(jax.grad(lambda x, a: hist_loss(x, a, "while_loop"), argnums=(0, 1)))(x0, scale)
    gh_s = jax.jit(jax.grad(lambda x, a: hist_loss(x, a, "scan"), argnums=(0, 1)))(x0, scale)
    np.testing.assert_allclose(gh_w, gh_s, rtol=1e-14, atol=1e-15)

    # Zero-iteration edge case
    zero_v, zero_n, _ = run(jnp.float64(6.0), scale, limit, "while_loop")
    assert int(zero_n) == 0
    np.testing.assert_allclose(zero_v, 6.0)
    gz_x, gz_a = jax.grad(lambda x, a: run(x, a, limit, "while_loop")[0], argnums=(0, 1))(
        jnp.float64(6.0), scale
    )
    np.testing.assert_allclose((gz_x, gz_a), (1.0, 0.0), atol=1e-15)

    # Forward-mode JVP
    _, jvp_w = jax.jvp(lambda x, a: run(x, a, limit, "while_loop")[0], (x0, scale), (1.0, 0.5))
    _, jvp_s = jax.jvp(lambda x, a: run(x, a, limit, "scan")[0], (x0, scale), (1.0, 0.5))
    np.testing.assert_allclose(jvp_w, jvp_s, rtol=1e-14, atol=1e-15)

    # vmap + grad with heterogeneous trip counts across batch elements
    xs = jnp.array([0.5, 1.0, 2.0])
    scales = jnp.array([1.4, 1.5, 1.6])
    gv_w = jax.jit(
        jax.vmap(jax.grad(lambda x, a: run(x, a, limit, "while_loop")[0], argnums=(0, 1)))
    )(xs, scales)
    gv_s = jax.jit(jax.vmap(jax.grad(lambda x, a: run(x, a, limit, "scan")[0], argnums=(0, 1))))(
        xs, scales
    )
    np.testing.assert_allclose(gv_w, gv_s, rtol=1e-14, atol=1e-15)


def test_whilei_loop_differentiates_winning_attempt_only():
    def retry(x):
        out = whilei_loop(
            lambda state, val: state > 1.0,
            lambda i, stats, val: (val / (2.0**i), stats + jnp.int32(1)),
            (jnp.float64(10.0), jnp.int32(0)),
            x,
        )
        return out.state

    # i=0 -> 3.0, i=1 -> 1.5, i=2 -> 0.75 (wins, derivative is 1/4)
    np.testing.assert_allclose(jax.grad(retry)(jnp.float64(3.0)), 0.25, rtol=1e-14, atol=1e-15)


def test_boundary_flux_device_has_finite_gradient_on_flat_boundary():
    psi = jnp.zeros((2, 4, 4), dtype=jnp.float64)
    boundary = jnp.array([[0, 2, 2, 0], [0, 0, 0, 0]], dtype=jnp.int32)
    grad = jax.grad(lambda p: _boundary_flux_device(p, boundary)[0])(psi)
    assert bool(jnp.isfinite(grad).all())


def test_device_assembly_preserves_gradients_at_zero_entries():
    # Minimal 1-element BSR assembly where all primal entries start at exact 0.0.
    width = 3
    ids = np.arange(16, dtype=np.int32)[None]
    pairs = ids[:, :, None] * 16 + ids[:, None, :]
    _, slots = np.unique(pairs, return_inverse=True)
    slots = slots.reshape(1, 16, 16)
    blocks = jax.device_put(_groups(slots))
    rows = jax.device_put(_groups(ids))
    empty_pen = (
        jnp.zeros(0, dtype=jnp.int32),
        jnp.zeros(0, dtype=jnp.int32),
        jnp.zeros(0, dtype=jnp.float64),
    )

    elem = jnp.full((1, 16 * width, 16 * width), -0.0, dtype=jnp.float64)
    load = jnp.full((1, 16 * width), -0.0, dtype=jnp.float64)

    def loss(e, l):
        a, b, _, _ = _assemble(e, l, blocks, rows, empty_pen, None, linear_stride=0)
        return jnp.sum(a) + jnp.sum(b)

    a_val, b_val, _, _ = _assemble(elem, load, blocks, rows, empty_pen, None, linear_stride=0)
    assert not bool(np.signbit(np.asarray(a_val)).any())
    assert not bool(np.signbit(np.asarray(b_val)).any())

    ge, gl = jax.grad(loss, argnums=(0, 1))(elem, load)
    np.testing.assert_allclose(ge, 1.0, atol=1e-15)
    np.testing.assert_allclose(gl, 1.0, atol=1e-15)


def test_solve_linear_device_matches_dense_ad():
    rng = np.random.default_rng(199)
    a = rng.normal(size=(90, 90))
    ring = (np.arange(90) // 18 + 1) // 2
    a[np.abs(ring[:, None] - ring[None, :]) > 1] = 0
    a += 40 * np.eye(90)
    mat = bsr_matrix(a, blocksize=(18, 18))
    b = jnp.asarray(rng.normal(size=90))
    w = jnp.asarray(rng.normal(size=90))

    data, cols, gather = _operator(mat)
    rings, pad, slots = partition(mat, 2)
    slots = jax.device_put(slots)

    # Exact transpose radial preconditioner
    factors_t = _build_transpose_families(
        data, slots, rings=rings, pad=pad, ring_blocks=2, block_width=18
    )
    projected = a.copy()
    harmonic = np.arange(90) % 3 == 0
    projected[harmonic[:, None] != harmonic[None, :]] = 0
    np.testing.assert_allclose(
        apply(factors_t, b), np.linalg.solve(projected.T, b), rtol=1e-13, atol=1e-15
    )

    rows = np.repeat(np.arange(5), np.diff(mat.indptr))

    def solve_bsr(d, rhs):
        return solve_linear_device(
            d,
            cols,
            gather,
            rhs,
            slots,
            rings=rings,
            pad=pad,
            ring_blocks=2,
            block_width=18,
            restart=8,
            max_iter=64,
            rtol=1e-12,
        )

    def solve_dense(d, rhs):
        dense = jnp.zeros((5, 5, 18, 18), dtype=jnp.float64).at[rows, mat.indices].set(d)
        return jnp.linalg.solve(dense.swapaxes(1, 2).reshape(90, 90), rhs)

    gd_bsr, gb_bsr = jax.jit(jax.grad(lambda d, rhs: jnp.dot(w, solve_bsr(d, rhs)), (0, 1)))(
        data, b
    )
    gd_den, gb_den = jax.jit(jax.grad(lambda d, rhs: jnp.dot(w, solve_dense(d, rhs)), (0, 1)))(
        data, b
    )
    np.testing.assert_allclose(gd_bsr, gd_den, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(gb_bsr, gb_den, rtol=1e-11, atol=1e-13)

    # Scale-invariance for tiny cotangents and exact zeros
    tiny_w = w * 1e-45
    gd_tiny, gb_tiny = jax.jit(jax.grad(lambda d, rhs: jnp.dot(tiny_w, solve_bsr(d, rhs)), (0, 1)))(
        data, b
    )
    np.testing.assert_allclose(gd_tiny, gd_den * 1e-45, rtol=1e-11, atol=1e-58)
    np.testing.assert_allclose(gb_tiny, gb_den * 1e-45, rtol=1e-11, atol=1e-58)
    gd_zero, gb_zero = jax.jit(
        jax.grad(lambda d, rhs: jnp.dot(jnp.zeros_like(w), solve_bsr(d, rhs)), (0, 1))
    )(data, b)
    np.testing.assert_array_equal(gd_zero, np.zeros_like(data))
    np.testing.assert_array_equal(gb_zero, np.zeros_like(b))

    # JVP and vmap + grad
    td = jnp.asarray(rng.normal(size=data.shape))
    tb = jnp.asarray(rng.normal(size=b.shape))
    _, jvp_bsr = jax.jvp(solve_bsr, (data, b), (td, tb))
    _, jvp_den = jax.jvp(solve_dense, (data, b), (td, tb))
    np.testing.assert_allclose(jvp_bsr, jvp_den, rtol=1e-11, atol=1e-13)

    b_batch = jnp.stack([b, b * 2.0 + 0.1])
    gv_bsr = jax.jit(
        jax.grad(lambda d, bb: jnp.sum(jax.vmap(solve_bsr, in_axes=(None, 0))(d, bb) * w))
    )(data, b_batch)
    gv_den = jax.jit(
        jax.grad(lambda d, bb: jnp.sum(jax.vmap(solve_dense, in_axes=(None, 0))(d, bb) * w))
    )(data, b_batch)
    np.testing.assert_allclose(gv_bsr, gv_den, rtol=1e-11, atol=1e-13)


def test_model710_stepper_single_and_bounded_rollout_grad():
    state = load_restart(DATA / "kink_begin.h5")
    physics = FullMHD()
    stepper = prepare_stepper(state, physics=physics, batch_size=32, gmres_rtol=1e-11)
    values = jnp.asarray(state.values)
    deltas = jnp.asarray(state.deltas)

    # Bit-exact primal parity against advance(..., device_assembly=True)
    ref, _ = advance(state, physics=physics, device_assembly=True, gmres_rtol=1e-11)
    next_v, next_d = jax.jit(stepper.step)(values, deltas, state.tstep)
    np.testing.assert_array_equal(np.asarray(next_v), ref.values)
    np.testing.assert_array_equal(np.asarray(next_d), ref.deltas)

    # Multi-step bounded while-loop rollout (early exit at 3 of 6 steps)
    rng = np.random.default_rng(710)
    weights = jnp.asarray(rng.standard_normal(values.shape))
    direction = jnp.asarray(rng.standard_normal(values.shape))
    direction = direction / jnp.linalg.norm(direction)
    dt0 = jnp.float64(state.tstep)
    t_end0 = jnp.float64(2.5 * state.tstep)

    @jax.jit
    def rollout_loss(vals, dt, t_end):
        fv, _fd, ft, n_steps, _hist = stepper.rollout_until(
            vals, deltas, t0=0.0, t_end=t_end, dt=dt, max_steps=6, implementation="while_loop"
        )
        return jnp.sum((fv - vals) * weights), (ft, n_steps)

    (_, (ft, n_steps)), (g_v, g_dt, g_tend) = jax.jit(
        jax.value_and_grad(rollout_loss, argnums=(0, 1, 2), has_aux=True)
    )(values, dt0, t_end0)
    assert int(n_steps) == 3
    np.testing.assert_allclose(ft, t_end0, rtol=0, atol=1e-14)
    assert bool(jnp.isfinite(g_v).all())

    eps_v = 1e-6
    ad_v = float(jnp.sum(g_v * direction))
    fd_v = float(
        (
            rollout_loss(values + eps_v * direction, dt0, t_end0)[0]
            - rollout_loss(values - eps_v * direction, dt0, t_end0)[0]
        )
        / (2 * eps_v)
    )
    np.testing.assert_allclose(ad_v, fd_v, rtol=1e-4, atol=0)

    eps_dt = 0.1
    fd_dt = float(
        (
            rollout_loss(values, dt0 + eps_dt, t_end0)[0]
            - rollout_loss(values, dt0 - eps_dt, t_end0)[0]
        )
        / (2 * eps_dt)
    )
    np.testing.assert_allclose(float(g_dt), fd_dt, rtol=5e-3, atol=0)

    eps_tend = 0.5
    fd_tend = float(
        (
            rollout_loss(values, dt0, t_end0 + eps_tend)[0]
            - rollout_loss(values, dt0, t_end0 - eps_tend)[0]
        )
        / (2 * eps_tend)
    )
    np.testing.assert_allclose(float(g_tend), fd_tend, rtol=5e-3, atol=0)

    # Fixed-step scan rollout with checkpointing matches rollout_until for integer steps
    scan_v, _, _ = jax.jit(lambda v: stepper.rollout(v, deltas, steps=2, dt=dt0, checkpoint=True))(
        values
    )
    while_v, _, _, n2, _ = jax.jit(
        lambda v: stepper.rollout_until(v, deltas, t0=0.0, t_end=2.0 * dt0, dt=dt0, max_steps=5)
    )(values)
    assert int(n2) == 2
    np.testing.assert_array_equal(np.asarray(scan_v), np.asarray(while_v))


def test_model199_stepper_parity_and_grad():
    state = load_restart(DATA / "tear_begin.h5")
    stepper = prepare_stepper(state, batch_size=32, gmres_rtol=1e-11)
    values = jnp.asarray(state.values)
    deltas = jnp.asarray(state.deltas)

    ref, _ = advance(state, device_assembly=True, gmres_rtol=1e-11)
    next_v, next_d = jax.jit(stepper.step)(values, deltas, state.tstep)
    np.testing.assert_allclose(np.asarray(next_v), ref.values, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(next_d), ref.deltas, rtol=1e-12, atol=1e-14)

    rng = np.random.default_rng(199)
    weights = jnp.asarray(rng.standard_normal(values.shape))
    scale = jnp.maximum(jnp.abs(values), 1e-10)
    direction = jnp.asarray(rng.standard_normal(values.shape)) * scale
    direction = direction / jnp.linalg.norm(direction)

    @jax.jit
    def loss(vals, dt):
        nv, _ = stepper.step(vals, deltas, dt)
        return jnp.sum(nv * weights)

    g_v, g_dt = jax.jit(jax.grad(loss, argnums=(0, 1)))(values, jnp.float64(state.tstep))
    assert bool(jnp.isfinite(g_v).all())
    assert bool(jnp.isfinite(g_dt))

    eps_v = 1e-6
    ad_v = float(jnp.sum(g_v * direction))
    fd_v = float(
        (
            loss(values + eps_v * direction, state.tstep)
            - loss(values - eps_v * direction, state.tstep)
        )
        / (2 * eps_v)
    )
    np.testing.assert_allclose(ad_v, fd_v, rtol=5e-3, atol=0)

    eps_dt = 1e-2
    fd_dt = float(
        (loss(values, state.tstep + eps_dt) - loss(values, state.tstep - eps_dt)) / (2 * eps_dt)
    )
    np.testing.assert_allclose(float(g_dt), fd_dt, rtol=1e-6, atol=0)


def test_solve_linear_device_nonconvergence_and_with_info():
    rng = np.random.default_rng(199)
    a = rng.normal(size=(90, 90))
    ring = (np.arange(90) // 18 + 1) // 2
    a[np.abs(ring[:, None] - ring[None, :]) > 1] = 0
    a += 40 * np.eye(90)
    mat = bsr_matrix(a, blocksize=(18, 18))
    b = jnp.asarray(rng.normal(size=90))
    w = jnp.asarray(rng.normal(size=90))

    data, cols, gather = _operator(mat)
    rings, pad, slots = partition(mat, 2)
    slots = jax.device_put(slots)
    rows = np.repeat(np.arange(5), np.diff(mat.indptr))
    kw = {"rings": rings, "pad": pad, "ring_blocks": 2, "block_width": 18}

    def solve_dense(d, rhs):
        dense = jnp.zeros((5, 5, 18, 18), dtype=jnp.float64).at[rows, mat.indices].set(d)
        return jnp.linalg.solve(dense.swapaxes(1, 2).reshape(90, 90), rhs)

    # Precomputed factors + with_info forward, grad, jvp, and vmap+grad
    fac = _build_families(data, slots, **kw)
    x_info, iters, status = jax.jit(
        lambda d, rhs: solve_linear_device_with_info(
            d, cols, gather, rhs, slots, restart=8, max_iter=64, rtol=1e-12, factors=fac, **kw
        )
    )(data, b)
    assert int(status) == 0 and int(iters) > 0
    np.testing.assert_allclose(x_info, solve_dense(data, b), rtol=1e-11, atol=1e-13)

    gd_i, gb_i = jax.jit(
        jax.grad(
            lambda d, rhs: jnp.dot(
                w,
                solve_linear_device_with_info(
                    d,
                    cols,
                    gather,
                    rhs,
                    slots,
                    restart=8,
                    max_iter=64,
                    rtol=1e-12,
                    factors=fac,
                    **kw,
                )[0],
            ),
            (0, 1),
        )
    )(data, b)
    gd_d, gb_d = jax.jit(jax.grad(lambda d, rhs: jnp.dot(w, solve_dense(d, rhs)), (0, 1)))(data, b)
    np.testing.assert_allclose(gd_i, gd_d, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(gb_i, gb_d, rtol=1e-11, atol=1e-13)

    td = jnp.asarray(rng.normal(size=data.shape))
    tb = jnp.asarray(rng.normal(size=b.shape))
    _, jvp_i = jax.jvp(
        lambda d, rhs: solve_linear_device_with_info(
            d, cols, gather, rhs, slots, restart=8, max_iter=64, rtol=1e-12, **kw
        )[0],
        (data, b),
        (td, tb),
    )
    _, jvp_d = jax.jvp(solve_dense, (data, b), (td, tb))
    np.testing.assert_allclose(jvp_i, jvp_d, rtol=1e-11, atol=1e-13)

    b_batch = jnp.stack([b, b * 2.0 + 0.1])
    gv_i = jax.jit(
        jax.grad(
            lambda d, bb: jnp.sum(
                jax.vmap(
                    lambda rhs: solve_linear_device_with_info(
                        d, cols, gather, rhs, slots, restart=8, max_iter=64, rtol=1e-12, **kw
                    )[0]
                )(bb)
                * w
            )
        )
    )(data, b_batch)
    gv_d = jax.jit(
        jax.grad(lambda d, bb: jnp.sum(jax.vmap(lambda rhs: solve_dense(d, rhs))(bb) * w))
    )(data, b_batch)
    np.testing.assert_allclose(gv_i, gv_d, rtol=1e-11, atol=1e-13)

    # Non-convergence returns NaN rather than silent unconverged increments/gradients
    x_fail = solve_linear_device(
        data, cols, gather, b, slots, restart=2, max_iter=2, rtol=1e-14, **kw
    )
    assert bool(jnp.all(jnp.isnan(x_fail)))
    x_fi, _, st_fi = solve_linear_device_with_info(
        data, cols, gather, b, slots, restart=2, max_iter=2, rtol=1e-14, **kw
    )
    assert int(st_fi) == 3 and bool(jnp.all(jnp.isnan(x_fi)))

    g_tfail = jax.grad(
        lambda rhs: jnp.dot(
            w,
            solve_linear_device(
                data,
                cols,
                gather,
                rhs,
                slots,
                restart=8,
                max_iter=2,
                rtol=1e-1,
                transpose_rtol=1e-14,
                **kw,
            ),
        )
    )(b)
    assert bool(jnp.all(jnp.isnan(g_tfail)))

    g_nan = jax.grad(
        lambda rhs: jnp.dot(
            jnp.full_like(w, jnp.nan),
            solve_linear_device(
                data, cols, gather, rhs, slots, restart=8, max_iter=64, rtol=1e-12, **kw
            ),
        )
    )(b)
    assert bool(jnp.all(jnp.isnan(g_nan)))


def test_model710_differentiable_physics_parameters():
    state = load_restart(DATA / "kink_begin.h5")
    base = FullMHD(
        eta=1e-5,
        viscosity=1e-7,
        k_parallel=1e-4,
        k_perp=1e-7,
        particles=2e-7,
        heat=3e-10,
        heat_gaussians=((1e-10, 0.4, 0.15),),
    )
    # Pytree round-trip must support negative cotangents without failing __post_init__
    leaves, treedef = jax.tree_util.tree_flatten(base)
    neg = jax.tree_util.tree_unflatten(treedef, [-1.0 for _ in leaves])
    assert neg.eta == -1.0 and neg.profile is base.profile

    stepper = prepare_stepper(state, physics=base, batch_size=32, gmres_rtol=1e-11)
    values = jnp.asarray(state.values)
    deltas = jnp.asarray(state.deltas)
    rng = np.random.default_rng(711)
    weights = jnp.asarray(rng.standard_normal(values.shape))

    @jax.jit
    def loss_params(eta, viscosity, heat, g_amp, g_center):
        phys = replace(
            base,
            eta=eta,
            viscosity=viscosity,
            heat=heat,
            heat_gaussians=((g_amp, g_center, base.heat_gaussians[0][2]),),
        )
        _, increment = stepper.step(values, deltas, state.tstep, physics=phys)
        return jnp.sum(increment * weights)

    p0 = (
        jnp.float64(base.eta),
        jnp.float64(base.viscosity),
        jnp.float64(base.heat),
        jnp.float64(base.heat_gaussians[0][0]),
        jnp.float64(base.heat_gaussians[0][1]),
    )
    grads = jax.jit(jax.grad(loss_params, argnums=(0, 1, 2, 3, 4)))(*p0)
    assert all(bool(jnp.isfinite(g)) for g in grads)

    # Work with the increment directly to avoid subtracting the much
    # larger equilibrium. The position derivative of this 1e-10 source is
    # tiny. A shift of 0.27% of its width resolves the response on CPU.
    steps = (1e-8, 1e-10, 1e-11, 1e-11, 4e-4)
    for idx, (g_ad, eps) in enumerate(zip(grads, steps, strict=True)):
        plus = list(p0)
        minus = list(p0)
        plus[idx] = p0[idx] + eps
        minus[idx] = p0[idx] - eps
        g_fd = float((loss_params(*plus) - loss_params(*minus)) / (2 * eps))
        np.testing.assert_allclose(float(g_ad), g_fd, rtol=1e-4, atol=1e-10)

    # Differentiating directly w.r.t. the FullMHD pytree object
    @jax.jit
    def loss_pytree(phys):
        _, increment = stepper.step(values, deltas, state.tstep, physics=phys)
        return jnp.sum(increment * weights)

    g_phys = jax.jit(jax.grad(loss_pytree))(base)
    assert isinstance(g_phys, FullMHD)
    np.testing.assert_allclose(float(g_phys.eta), float(grads[0]), rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(float(g_phys.heat), float(grads[2]), rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(
        float(g_phys.heat_gaussians[0][0]), float(grads[3]), rtol=1e-6, atol=1e-10
    )


def test_stepper_factor_reuse_matches_solver_session_and_differentiates():
    state = load_restart(DATA / "kink_begin.h5")
    physics = FullMHD()
    stepper = prepare_stepper(
        state, physics=physics, batch_size=32, gmres_rtol=1e-11, iter_precon=10
    )
    stepper_fresh = prepare_stepper(state, physics=physics, batch_size=32, gmres_rtol=1e-11)
    values = jnp.asarray(state.values)
    deltas = jnp.asarray(state.deltas)

    # Compare 3-step rollout with factor reuse against SolverSession(iter_precon=10)
    ref = state
    session = SolverSession(iter_precon=10)
    for _ in range(3):
        ref, _ = advance(ref, physics=physics, solver_session=session, gmres_rtol=1e-11)

    fv, fd, hist, stats = jax.jit(lambda v, d: stepper.rollout(v, d, steps=3, return_stats=True))(
        values, deltas
    )
    assert hist.shape == (3, *values.shape)
    assert int(stats["factorizations"]) == session.factorizations == 1
    assert bool(jnp.all(stats["status"] == 0))
    np.testing.assert_allclose(np.asarray(fv), ref.values, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(fd), ref.deltas, rtol=1e-12, atol=1e-14)

    # Reverse-mode grad with factor reuse matches fresh-factor grad (within GMRES rtol)
    rng = np.random.default_rng(712)
    weights = jnp.asarray(rng.standard_normal(values.shape))
    g_reuse = jax.jit(
        jax.grad(lambda dt: jnp.sum((stepper.rollout(values, deltas, steps=2, dt=dt)[0]) * weights))
    )(jnp.float64(state.tstep))
    g_fresh = jax.jit(
        jax.grad(
            lambda dt: jnp.sum((stepper_fresh.rollout(values, deltas, steps=2, dt=dt)[0]) * weights)
        )
    )(jnp.float64(state.tstep))
    np.testing.assert_allclose(float(g_reuse), float(g_fresh), rtol=1e-5, atol=0)


def test_stepper_adaptive_step_backoff_and_grad():
    state = load_restart(DATA / "kink_begin.h5")
    physics = FullMHD()
    # With max_iter=3 and tight rtol, large dt fails GMRES while smaller backed-off dt converges.
    stepper = prepare_stepper(
        state, physics=physics, batch_size=32, gmres_restart=4, max_iter=3, gmres_rtol=1e-10
    )
    values = jnp.asarray(state.values)
    deltas = jnp.asarray(state.deltas)
    dt0 = jnp.float64(1200.0)

    # Verify dt0 fails directly while backoff succeeds
    direct_fail, _ = jax.jit(stepper.step)(values, deltas, dt0)
    assert bool(jnp.all(jnp.isnan(direct_fail)))

    nv, nd, dt_used, attempts, converged = jax.jit(
        lambda v, d, dt: stepper.adaptive_step(
            v, d, dt, max_retries=6, backoff=0.5, require_positive=True
        )
    )(values, deltas, dt0)
    assert bool(converged)
    assert int(attempts) >= 2
    expected_dt = float(dt0) * (0.5 ** (int(attempts) - 1))
    np.testing.assert_allclose(float(dt_used), expected_dt, rtol=0, atol=0)
    ref_v, ref_d = jax.jit(stepper.step)(values, deltas, dt_used)
    np.testing.assert_array_equal(np.asarray(nv), np.asarray(ref_v))
    np.testing.assert_array_equal(np.asarray(nd), np.asarray(ref_d))

    # Both JVP and grad differentiate only the winning attempt (chain rule scales by backoff**(k-1))
    rng = np.random.default_rng(713)
    weights = jnp.asarray(rng.standard_normal(values.shape))
    scale = 0.5 ** (int(attempts) - 1)

    def adapt_loss(dt):
        out_v, *_ = stepper.adaptive_step(
            values, deltas, dt, max_retries=6, backoff=0.5, require_positive=True
        )
        return jnp.sum(out_v * weights)

    def direct_loss(dt):
        out_v, _ = stepper.step(values, deltas, dt)
        return jnp.sum(out_v * weights)

    _, jvp_adapt = jax.jvp(adapt_loss, (dt0,), (jnp.float64(1.0),))
    _, jvp_direct = jax.jvp(direct_loss, (jnp.float64(expected_dt),), (jnp.float64(scale),))
    np.testing.assert_allclose(float(jvp_adapt), float(jvp_direct), rtol=1e-10, atol=0)

    g_adapt = jax.jit(jax.grad(adapt_loss))(dt0)
    g_direct = jax.jit(jax.grad(direct_loss))(jnp.float64(expected_dt)) * scale
    np.testing.assert_allclose(float(g_adapt), float(g_direct), rtol=1e-10, atol=0)


def test_stepper_step0_gear_matches_advance():
    state = load_restart(DATA / "tear710_initial.h5")
    assert state.index_now == 0
    physics = FullMHD.tearing(theta=1.0, zeta=0.5)
    dt_new = 500.0  # differs from state.tstep == 1000.0

    # Sequential advance() skips Gear rescaling on step 0, then uses dt_prev=500 on step 1
    ref1, _ = advance(state, physics=physics, tstep=dt_new, batch_size=8, gmres_rtol=1e-11)
    ref2, _ = advance(ref1, physics=physics, tstep=dt_new, batch_size=8, gmres_rtol=1e-11)
    ref3, _ = advance(ref2, physics=physics, tstep=250.0, batch_size=8, gmres_rtol=1e-11)

    stepper = prepare_stepper(state, physics=physics, batch_size=8, gmres_rtol=1e-11)
    values = jnp.asarray(state.values)
    deltas = jnp.asarray(state.deltas)

    # Pass physics as a dynamic JIT argument (matching advance()) for exact parity.
    fv, fd, _ = jax.jit(lambda v, d, p: stepper.rollout(v, d, steps=2, dt=dt_new, physics=p))(
        values, deltas, physics
    )
    np.testing.assert_allclose(np.asarray(fv), ref2.values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(fd), ref2.deltas, rtol=1e-12, atol=1e-12)

    fv3, fd3, ft3, n3, _ = jax.jit(
        lambda v, d, p: stepper.rollout_until(
            v, d, t0=0.0, t_end=1250.0, dt=dt_new, max_steps=5, physics=p
        )
    )(values, deltas, physics)
    assert int(n3) == 3
    np.testing.assert_allclose(float(ft3), 1250.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.asarray(fv3), ref3.values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(fd3), ref3.deltas, rtol=1e-12, atol=1e-12)

    # Static-closure check: capturing physics statically allows XLA constant folding
    # of tiny transport coefficients (d_perp=1e-8), so allow for rounding. Changing the
    # input by one ulp moves n=0 by up to 6e-10 after three steps and n>0 by up to 1e-11.
    # The n>0 fields are smaller than that here, so the stronger seed below tests them.
    static_rollout = jax.jit(
        lambda v, d: stepper.rollout_until(v, d, t0=0.0, t_end=1250.0, dt=dt_new, max_steps=5)
    )
    fv3_static, fd3_static, ft3_static, n3_static, _ = static_rollout(values, deltas)
    assert int(n3_static) == 3
    np.testing.assert_allclose(float(ft3_static), 1250.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(fv3_static, ref3.values, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(fd3_static, ref3.deltas, rtol=1e-9, atol=1e-9)

    # Stronger-seed Gear parity check so n>0 harmonics sit well above the rounding floor,
    # and chained step() + rollout() + rollout_until() with StepperHistory matches advance().
    seeded_vals = state.values.copy()
    seeded_vals[:, 1:] *= 1e7
    assert np.max(np.abs(seeded_vals[:, 1:])) > 1e-6
    seeded = replace(state, values=seeded_vals)
    sref1, _ = advance(seeded, physics=physics, tstep=dt_new, batch_size=8, gmres_rtol=1e-11)
    sref2, _ = advance(sref1, physics=physics, tstep=dt_new, batch_size=8, gmres_rtol=1e-11)
    sref3, _ = advance(sref2, physics=physics, tstep=250.0, batch_size=8, gmres_rtol=1e-11)
    assert np.linalg.norm(sref3.deltas[:, 1:]) > 1e-7

    s_values = jnp.asarray(seeded.values)
    s_deltas = jnp.asarray(seeded.deltas)
    sv3_static, sd3_static, *_ = static_rollout(s_values, s_deltas)
    np.testing.assert_allclose(sv3_static[:, 1:], sref3.values[:, 1:], rtol=0, atol=1e-10)
    np.testing.assert_allclose(sd3_static[:, 1:], sref3.deltas[:, 1:], rtol=0, atol=1e-10)
    sv1, sd1, h1 = jax.jit(
        lambda v, d, p: stepper.step(v, d, dt_new, physics=p, return_history=True)
    )(s_values, s_deltas, physics)
    assert bool(h1.has_previous)
    np.testing.assert_allclose(float(h1.previous_dt), dt_new, rtol=0, atol=0)
    np.testing.assert_allclose(float(h1.initial_flux_width), sref1.initial_flux_width, rtol=1e-14)
    np.testing.assert_allclose(float(h1.time), dt_new, rtol=0, atol=1e-14)

    sv2, sd2, _, h2 = jax.jit(
        lambda v, d, h, p: stepper.rollout(
            v, d, steps=1, dt=dt_new, history=h, physics=p, return_history=True
        )
    )(sv1, sd1, h1, physics)
    sv3, sd3, st3, sn3, _, h3 = jax.jit(
        lambda v, d, h, p: stepper.rollout_until(
            v, d, t_end=1250.0, dt=dt_new, max_steps=3, history=h, physics=p, return_history=True
        )
    )(sv2, sd2, h2, physics)
    assert int(sn3) == 1
    np.testing.assert_allclose(float(st3), 1250.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(float(h3.previous_dt), 250.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(float(h3.initial_flux_width), sref3.initial_flux_width, rtol=1e-14)
    np.testing.assert_allclose(np.asarray(sv3), sref3.values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(sd3), sref3.deltas, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(sv3)[:, 1:], sref3.values[:, 1:], rtol=1e-11, atol=0)
    np.testing.assert_allclose(np.asarray(sd3)[:, 1:], sref3.deltas[:, 1:], rtol=1e-11, atol=0)
