"""Closed-loop control, detached preconditioner state and time-dependent physics."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex.core.restart import load_restart
from jorex.models.model199 import ReducedMHD
from jorex.models.model710 import FullMHD
from jorex.solvers.linear import SolverSession
from jorex.solvers.newton import NewtonOptions
from jorex.solvers.radial import ModeFamilies
from jorex.stepping.stepper import AdaptiveTime, FactorCache, prepare_stepper
from jorex.stepping.timestep import advance

DATA = Path(__file__).parent / "data"
LIMIT = 22
DT = 25.0


@pytest.fixture(scope="module")
def reduced():
    # A single harmonic keeps the real assembly, LU and Krylov solves small.
    state = load_restart(DATA / "trajectories/axisymmetric_199/initial.h5")
    stepper = prepare_stepper(
        state,
        physics=ReducedMHD(heat=1e-10, zeta=0.5),
        batch_size=8,
        gmres_rtol=1e-11,
        iter_precon=LIMIT,
        max_steps_no_update=1,
    )

    @jax.jit
    def step(v, d, h, cache, dt, physics):
        return stepper.step(
            v,
            d,
            dt,
            physics=physics,
            history=h,
            factor_cache=cache,
            return_history=True,
            return_factor_cache=True,
            return_info=True,
        )

    return state, stepper, step


@pytest.fixture(scope="module")
def warm(reduced):
    state, stepper, step = reduced
    v, d, h, cache, info = step(
        state.values,
        state.deltas,
        stepper.initial_history(),
        stepper.initial_factor_cache(),
        DT,
        stepper.physics,
    )
    assert info["status"] == 0 and info["refreshed"]
    return v, d, h, cache


def _assert_same_tree(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(a, b)


def test_factor_cache_initialization_and_validation(reduced):
    state, stepper, _ = reduced
    cache = stepper.initial_factor_cache()
    assert isinstance(cache, FactorCache)
    assert not cache.has_factors and cache.has_factors.dtype == jnp.bool_
    assert cache.last_iters == LIMIT and cache.prev_iters == cache.steps_since == 0
    assert all(x.dtype == jnp.int32 for x in cache[2:5])
    assert cache.last_dt == state.tstep and cache.last_dt.dtype == jnp.float64
    assert stepper.initial_factor_cache(iter_precon=7).last_iters == 7
    assert replace(stepper, iter_precon=None).initial_factor_cache().last_iters == 0
    direct = prepare_stepper(state, mode_families=ModeFamilies.coupled(1), iter_precon=LIMIT)
    assert direct.initial_factor_cache().last_iters == 0
    for bad in (-1, 0.5, True):
        with pytest.raises(ValueError, match="iter_precon"):
            stepper.initial_factor_cache(iter_precon=bad)
        with pytest.raises(ValueError, match="iter_precon"):
            stepper.step(state.values, state.deltas, iter_precon=bad)
    with pytest.raises(TypeError, match="FactorCache"):
        stepper.adaptive_step(state.values, state.deltas, factor_cache=stepper.initial_history())


def test_chained_steps_match_rollout_and_solver_session(reduced):
    state, stepper, step = reduced
    schedule = (DT, DT, DT, 2 * DT, 2 * DT)
    session = SolverSession(iter_precon=LIMIT, max_steps_no_update=1)
    ref = state
    v, d = state.values, state.deltas
    h, cache = stepper.initial_history(), stepper.initial_factor_cache()
    trajectory, infos = [], []
    for dt in schedule:
        v, d, h, cache, info = step(v, d, h, cache, dt, stepper.physics)
        before = session.factorizations
        ref, solved = advance(
            ref,
            physics=stepper.physics,
            tstep=dt,
            batch_size=stepper.batch_size,
            gmres_rtol=stepper.gmres_rtol,
            solver_session=session,
        )
        assert info.keys() == {"status", "iterations", "correction_iterations", "refreshed"}
        assert info["status"] == 0 and info["iterations"] == solved.iterations
        assert info["correction_iterations"] == sum(solved.correction_iterations)
        assert info["refreshed"] == (session.factorizations > before)
        assert info["refreshed"].dtype == jnp.bool_
        assert all(x.dtype == jnp.int32 for key, x in info.items() if key != "refreshed")
        counters = session.reuse_history()
        assert cache.last_iters == counters["last"] and cache.prev_iters == counters["previous"]
        assert cache.steps_since == counters["steps_since_update"] and cache.last_dt == dt
        assert cache.has_factors
        np.testing.assert_allclose(v, ref.values, rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(d, ref.deltas, rtol=1e-11, atol=1e-13)
        trajectory.append(v)
        infos.append(info)

    @jax.jit
    def rollout(v, d, p):
        return stepper.rollout(v, d, dt=schedule, steps=len(schedule), physics=p, return_stats=True)

    final_v, final_d, traj, stats = rollout(state.values, state.deltas, stepper.physics)
    np.testing.assert_allclose(final_v, v, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(final_d, d, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(traj, trajectory, rtol=1e-12, atol=1e-14)
    _assert_same_tree(stats["history"], h)
    for key in infos[0]:
        np.testing.assert_array_equal(stats[key], [item[key] for item in infos])
    np.testing.assert_array_equal(stats["refreshed"], [True, False, True, True, False])
    assert stats["factorizations"] == session.factorizations == 3


def test_failed_step_preserves_accepted_factors(reduced, warm):
    _, stepper, step = reduced
    v, d, h, cache = warm
    failed_v, failed_d, failed_history, unchanged, info = step(*warm, 0.0, stepper.physics)
    assert info["status"] != 0
    assert np.isnan(failed_v).all() and np.isnan(failed_d).all()
    assert np.isnan(failed_history.time) and np.isnan(failed_history.previous_dt)
    _assert_same_tree(unchanged, cache)
    # A real GMRES failure at a different dt must also roll back a refresh.
    strict = replace(stepper, max_iter=1)
    bad_v, bad_d, unchanged, info = jax.jit(
        lambda v, d, h, c: strict.step(
            v, d, 2 * DT, history=h, factor_cache=c, return_factor_cache=True, return_info=True
        )
    )(v, d, h, cache)
    assert info["status"] != 0 and info["refreshed"]
    assert np.isnan(bad_v).all() and np.isnan(bad_d).all()
    _assert_same_tree(unchanged, cache)
    *_, retry = step(v, d, h, unchanged, DT, stepper.physics)
    assert retry["status"] == 0 and not retry["refreshed"]

    # A reused-factor solve failure must clear has_factors so retrying at the
    # same dt refreshes and recovers instead of staying stuck on stale factors.
    stiff = replace(
        stepper.physics,
        eta=stepper.physics.eta * 1000.0,
        zk_perp=stepper.physics.zk_perp * 1000.0,
        visco=stepper.physics.visco * 1000.0,
    )
    limited = replace(stepper, max_iter=100)
    run_limited = jax.jit(
        lambda v_, d_, h_, c_, p_: limited.step(
            v_,
            d_,
            DT,
            physics=p_,
            history=h_,
            factor_cache=c_,
            return_factor_cache=True,
            return_info=True,
        )
    )
    stale_v, stale_d, invalidated, stale_info = run_limited(v, d, h, cache, stiff)
    assert stale_info["status"] != 0 and not stale_info["refreshed"]
    assert np.isnan(stale_v).all() and np.isnan(stale_d).all()
    assert not invalidated.has_factors
    rec_v, rec_d, recovered_cache, rec_info = run_limited(v, d, h, invalidated, stiff)
    assert rec_info["status"] == 0 and rec_info["refreshed"] and recovered_cache.has_factors
    assert np.isfinite(rec_v).all() and np.isfinite(rec_d).all()

    # Passing a cache created for another stepper instance gives a clear error.
    other = prepare_stepper(
        reduced[0],
        physics=stepper.physics,
        batch_size=stepper.batch_size,
        gmres_rtol=stepper.gmres_rtol,
        iter_precon=LIMIT,
    )
    with pytest.raises(ValueError, match="FactorCache does not match"):
        other.step(v, d, DT, factor_cache=cache)


def test_vmap_mixed_refresh_keeps_reused_factors(reduced, warm):
    state, stepper, step = reduced
    v, d, h, cache = warm
    batch = jax.jit(jax.vmap(step, in_axes=(0, 0, None, None, 0, None)))
    vs = jnp.stack((v, state.values))
    ds = jnp.stack((d, state.deltas))
    lengths = jnp.array([DT, 2 * DT])
    next_v, next_d, _, caches, info = batch(vs, ds, h, cache, lengths, stepper.physics)
    np.testing.assert_array_equal(info["refreshed"], [False, True])
    np.testing.assert_array_equal(info["status"], 0)
    np.testing.assert_array_equal(caches.steps_since, [1, 0])
    _assert_same_tree(jax.tree.map(lambda x: x[0], caches.factors), cache.factors)
    for i in range(2):
        sv, sd, _, _, si = step(vs[i], ds[i], h, cache, lengths[i], stepper.physics)
        np.testing.assert_allclose(next_v[i], sv, rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(next_d[i], sd, rtol=1e-11, atol=1e-13)
        _assert_same_tree({key: x[i] for key, x in info.items()}, si)


def _temperature(v):
    return jnp.sum(v[:, 0, 0, -1])


def test_adaptive_cache_rollback_backoff_and_derivatives(reduced, warm):
    _, stepper, step = reduced
    v, d, h, cache = warm
    # Cooling makes the 50-unit trial non-positive despite a successful
    # solve. The winning 25-unit trial can reuse the original factors.
    cooling = replace(stepper.physics, heat=-1.5e-8)

    @jax.jit
    def adaptive(dt, v, d, h, c, p):
        return stepper.adaptive_step(
            v,
            d,
            dt,
            physics=p,
            history=h,
            factor_cache=c,
            require_positive=True,
            max_retries=1,
            return_history=True,
            return_factor_cache=True,
            return_info=True,
        )

    rejected_v, rejected_d, used, attempts, ok, old_h, old_c, info = adaptive(
        4 * DT, *warm, cooling
    )
    assert not ok and attempts == 2 and used == 0
    assert info["status"] == 0 and info["refreshed"]
    _assert_same_tree((rejected_v, rejected_d, old_h, old_c), warm)

    @jax.jit
    def forward(dt, *args):
        return jax.jvp(lambda x: adaptive(x, *args), (dt,), (jnp.float64(1.0),))

    result, tangent = forward(2 * DT, *warm, cooling)
    nv, nd, used, attempts, ok, nh, updated, info = result
    assert ok and attempts == 2 and used == DT and tangent[2] == 0.5
    assert info["status"] == 0 and not info["refreshed"]
    assert updated.steps_since == 1 and updated.last_dt == DT
    expected = step(*warm, DT, cooling)
    np.testing.assert_allclose(nv, expected[0], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(nd, expected[1], rtol=1e-12, atol=1e-14)
    _assert_same_tree((nh, updated, info), expected[2:])
    for leaf in jax.tree.leaves(tangent[6:]):
        if leaf.dtype != jax.dtypes.float0:
            np.testing.assert_array_equal(leaf, 0)

    def loss(dt, *args):
        return _temperature(adaptive(dt, *args)[0])

    grad = jax.jit(jax.grad(loss))(2 * DT, v, d, h, cache, cooling)
    assert np.isfinite(grad) and grad != 0
    np.testing.assert_allclose(grad, _temperature(tangent[0]), rtol=1e-7)
    eps = 1e-3
    plus = _temperature(adaptive(2 * DT + eps, *warm, cooling)[0])
    minus = _temperature(adaptive(2 * DT - eps, *warm, cooling)[0])
    np.testing.assert_allclose(grad, (plus - minus) / (2 * eps), rtol=1e-5)


def test_adaptive_backoff_to_stale_factors_invalidates_cache(reduced, warm):
    _, stepper, _ = reduced
    v, d, h, cache = warm
    stiff = replace(
        stepper.physics,
        eta=stepper.physics.eta * 300.0,
        zk_perp=stepper.physics.zk_perp * 300.0,
        visco=stepper.physics.visco * 300.0,
    )
    limited = replace(stepper, max_iter=100)

    @jax.jit
    def adaptive(c):
        return limited.adaptive_step(
            v,
            d,
            8 * DT,
            physics=stiff,
            history=h,
            factor_cache=c,
            control=AdaptiveTime(
                max_retries=1,
                backoff=0.125,
                error_rtol=2.9,
                error_atol=2.9e-7,
                require_positive=False,
            ),
            return_factor_cache=True,
            return_info=True,
        )

    # Trial 0 (8*DT) refreshes and is rejected by error control; trial 1 backs
    # off to DT == cache.last_dt, reuses stale factors and fails with status != 0.
    _, _, used, attempts, ok, invalidated, info = adaptive(cache)
    assert not ok and attempts == 2 and used == 0
    assert info["status"] != 0 and not info["refreshed"]
    assert not invalidated.has_factors
    # Repeating the exact same call now refreshes on trial 1 and succeeds.
    nv, nd, used2, attempts2, ok2, recovered, info2 = adaptive(invalidated)
    assert ok2 and attempts2 == 2 and used2 == DT
    assert info2["status"] == 0 and info2["refreshed"] and recovered.has_factors
    assert np.isfinite(nv).all() and np.isfinite(nd).all()


def test_newton_step_info_and_predictor_cache(reduced):
    state, stepper, _ = reduced
    stepper = replace(stepper, newton=NewtonOptions())

    @jax.jit
    def solve(v, d, cache):
        return stepper.step(
            v, d, DT, factor_cache=cache, return_factor_cache=True, return_info=True
        )

    v, d, cache, info = solve(state.values, state.deltas, stepper.initial_factor_cache())
    assert np.isfinite(v).all() and np.isfinite(d).all()
    assert info["status"] == 0 and info["refreshed"] and cache.has_factors
    assert info["newton_iterations"].dtype == jnp.int32
    assert info["newton_relative_residual"].dtype == jnp.float64
    assert info["newton_iterations"] >= 1
    assert info["newton_relative_residual"] <= stepper.newton.rtol
    assert info["iterations"] >= cache.last_iters > 0
    assert info["correction_iterations"] >= 0 and cache.prev_iters == LIMIT
    _, _, reused, following = solve(v, d, cache)
    assert following["status"] == 0 and not following["refreshed"]
    assert reused.prev_iters == cache.last_iters and reused.steps_since == 1


def test_scan_physics_validates_all_axes_and_static_settings(reduced):
    state, stepper, _ = reduced

    def rollout(p):
        return stepper.rollout(state.values, state.deltas, steps=3, physics=p, scan_physics=True)

    with pytest.raises(ValueError, match="explicit physics"):
        rollout(None)
    with pytest.raises(ValueError, match="leading axis"):
        rollout(stepper.physics)

    def stack(p):
        return jax.tree.map(lambda x: jnp.stack([x] * 3), p)

    with pytest.raises(ValueError, match="leading axis"):
        rollout(replace(stack(stepper.physics), heat=jnp.ones(2)))
    with pytest.raises(ValueError, match="fix_axis_nodes"):
        rollout(stack(replace(stepper.physics, fix_axis_nodes=True)))
    with pytest.raises(TypeError, match="ReducedMHD"):
        rollout(stack(FullMHD()))


def _physics_sequence(base, controls):
    return jax.vmap(lambda heat: replace(base, heat=heat))(controls)


@pytest.mark.parametrize("reuse", [False, True])
def test_scanned_physics_matches_manual_steps(reduced, reuse):
    state, stepper, step = reduced
    controls = jnp.array([1.0e-10, 2.5e-10, 0.5e-10])
    sequence = _physics_sequence(stepper.physics, controls)
    v, d = state.values, state.deltas
    h, cache = stepper.initial_history(), stepper.initial_factor_cache()
    trajectory = []
    for heat in controls:
        v, d, h, cache, info = step(
            v, d, h, cache if reuse else None, DT, replace(stepper.physics, heat=heat)
        )
        assert info["status"] == 0
        trajectory.append(v)

    # Exercise the per-call override independently of the prepared limit.
    fresh = replace(stepper, iter_precon=None)

    @jax.jit
    def rollout(v, d, p):
        return fresh.rollout(
            v,
            d,
            steps=len(controls),
            dt=DT,
            physics=p,
            scan_physics=True,
            checkpoint=reuse,
            iter_precon=LIMIT if reuse else None,
            return_stats=reuse,
        )

    final_v, final_d, traj, *extra = rollout(state.values, state.deltas, sequence)
    np.testing.assert_allclose(traj, trajectory, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(final_v, v, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(final_d, d, rtol=1e-11, atol=1e-13)
    if reuse:
        (stats,) = extra
        np.testing.assert_array_equal(stats["refreshed"], [True, False, True])
        np.testing.assert_array_equal(stats["status"], 0)
    else:
        assert not extra


def test_control_gradients_through_chained_steps_and_checkpointed_rollout(reduced):
    state, stepper, _ = reduced
    controls = jnp.array([1.0e-10, 2.5e-10, 0.5e-10])

    def chained(controls, v, d):
        def body(carry, heat):
            v, d, h, cache = carry
            v, d, h, cache, info = stepper.step(
                v,
                d,
                DT,
                physics=replace(stepper.physics, heat=heat),
                history=h,
                factor_cache=cache,
                return_history=True,
                return_factor_cache=True,
                return_info=True,
            )
            return (v, d, h, cache), info["refreshed"]

        initial = v, d, stepper.initial_history(), stepper.initial_factor_cache()
        final, refreshed = jax.lax.scan(body, initial, controls)
        return _temperature(final[0]), refreshed

    def loss(controls, v, d, *, reuse):
        solver = stepper if reuse else replace(stepper, iter_precon=None)
        nv, *_ = solver.rollout(
            v,
            d,
            dt=DT,
            steps=controls.shape[0],
            physics=_physics_sequence(solver.physics, controls),
            scan_physics=True,
            checkpoint=True,
            return_stats=reuse,
        )
        return _temperature(nv)

    args = (controls, state.values, state.deltas)
    grad_chain, refreshed = jax.jit(jax.grad(chained, has_aux=True))(*args)
    np.testing.assert_array_equal(refreshed, [True, False, True])
    grad = jax.jit(jax.grad(loss), static_argnames=("reuse",))
    fresh = grad(*args, reuse=False)
    cached = grad(*args, reuse=True)
    assert np.all(np.isfinite(grad_chain)) and np.all(grad_chain != 0)
    np.testing.assert_allclose(grad_chain, fresh, rtol=1e-6)
    np.testing.assert_allclose(cached, fresh, rtol=1e-6)

    @jax.jit
    def pair(perturbed, v, d):
        return jax.vmap(lambda u: loss(u, v, d, reuse=True))(perturbed)

    eps = 1e-11
    for i, shift in enumerate(jnp.eye(len(controls)) * eps):
        inputs = jnp.stack((controls + shift, controls - shift))
        plus, minus = pair(inputs, state.values, state.deltas)
        np.testing.assert_allclose(cached[i], (plus - minus) / (2 * eps), rtol=1e-5)
