"""End-to-end closed-loop integration of Milestones 1 and 2 in pure JAX."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from jorex import (
    ActuatorSources,
    EquilibriumProfiles,
    FluxProfile,
    ParallelFlow,
    PelletBuffer,
    ReducedMHD,
    Sheath,
    diverted_equilibrium,
    initial_state,
    launch_pellet,
    prepare_device_actuators,
    prepare_modal_energies,
    prepare_point_probes,
    prepare_stepper,
    prepare_target_heat_flux,
    prepare_volume_summary,
    step_pellets,
)


def _diverted_pedestal_setup():
    shape = (0.0, 0.0, 0.0, 0.05, 0.93)
    t0 = 1.0e-4
    profiles = EquilibriumProfiles(
        10.0,
        FluxProfile(1.0, 0.5, shape),
        FluxProfile(t0, 0.15 * t0, shape),
        FluxProfile(0.35, 0.35, (0.0, 0.0, 0.0, 1.0, 99.0), (0.015, 0.95, 0.04, True)),
    )
    eq = diverted_equilibrium(
        5,
        12,
        1,
        1,
        3,
        xcase=1,
        dpsi_private=0.1,
        n_wall=1,
        profiles=profiles,
        solve_balance=True,
    )
    assert eq.relative_residual < 1.0e-10
    state = initial_state(
        eq,
        model=303,
        tstep=1.0e-4,
        n_tor=3,
        n_plane=4,
        n_period=3,
        modes=(0, 3),
        seeds={"w": [1.0e-8, 0.0]},
    )
    base_physics = ReducedMHD(
        f0=profiles.f0,
        eta=1.0e-5,
        visco=1.0e-5,
        d_perp=1.0e-6,
        zk_perp=1.0e-6,
        zk_par=1.0e-2,
        equilibrium=profiles,
        parallel=ParallelFlow(),
        sheath=Sheath(),
    )
    return state, base_physics


def test_diverted_closed_loop_pellet_sheath_cache_and_grad():
    state, base_physics = _diverted_pedestal_setup()
    ctx = prepare_device_actuators(state, physics=base_physics)
    # Prepare stepper with a zero-load cloud template so actuation pytree structure stays fixed.
    empty_buf = PelletBuffer.empty(capacity=2, width=0.18, delta_phi=1.0)
    _, template_clouds, _ = step_pellets(ctx, jnp.asarray(state.values), empty_buf, state.tstep)
    template_physics = replace(base_physics, actuation=ActuatorSources(template_clouds, None))

    stepper = prepare_stepper(
        state,
        physics=template_physics,
        batch_size=8,
        gmres_rtol=1.0e-11,
        iter_precon=10,
    )
    energies_fn = prepare_modal_energies(state)
    targets_fn = prepare_target_heat_flux(state, base_physics, targets_only=True)
    probes_fn = prepare_point_probes(
        state,
        [(10.0, 0.0, 0.0), (10.7, 0.0, 0.0)],
        f0=base_physics.f0,
        central_density=1.0,
    )
    volume_fn = prepare_volume_summary(
        state,
        f0=base_physics.f0,
        central_density=1.0,
        core_mask="smooth",
        core_width=0.04,
    )

    values0 = jnp.asarray(state.values)
    deltas0 = jnp.asarray(state.deltas)
    hist0 = stepper.initial_history()
    cache0 = stepper.initial_factor_cache()
    dt = jnp.float64(state.tstep)
    probes0 = probes_fn(values0)
    volume0 = volume_fn(values0)

    @jax.jit
    def closed_loop_rollout(pellet_radius):
        buf = launch_pellet(
            empty_buf,
            0,
            jnp.array([10.5, 0.0, 0.0]),
            jnp.array([-300.0, 0.0, 0.0]),
            pellet_radius,
        )

        def step_body(carry, _):
            vals, dlts, hist, cache, pellets = carry
            next_pellets, clouds, ablated = step_pellets(ctx, vals, pellets, dt, model="parks")
            phys = replace(base_physics, actuation=ActuatorSources(clouds, None))
            nv, nd, nh, nc, info = stepper.step(
                vals,
                dlts,
                dt,
                history=hist,
                physics=phys,
                factor_cache=cache,
                return_history=True,
                return_factor_cache=True,
                return_info=True,
            )
            obs = (
                energies_fn(nv),
                targets_fn(nv),
                probes_fn(nv),
                volume_fn(nv),
                ablated,
                info,
            )
            return (nv, nd, nh, nc, next_pellets), obs

        final_carry, outs = jax.lax.scan(
            step_body, (values0, deltas0, hist0, cache0, buf), length=2
        )
        energies, targets, probes, volume, ablated, info = outs
        loss = (
            (volume.thermal_core[-1] - volume0.thermal_core) * 1.0e-6
            + targets.total_power[-1] * 1.0e-9
            + jnp.sum(energies[-1, 0, 1:])
            + jnp.sum(probes.ne[-1] - probes0.ne) * 1.0e-20
        )
        return loss, (final_carry[4], ablated, info, targets.peak_surface, volume.thermal_core)

    r0 = jnp.float64(8.0e-4)
    (loss_val, (final_pellets, ablated, info, peak_q, w_core)), grad_r = jax.jit(
        jax.value_and_grad(closed_loop_rollout, has_aux=True)
    )(r0)

    assert np.isfinite(float(loss_val))
    assert np.isfinite(float(grad_r)) and float(grad_r) != 0.0
    assert np.all(np.asarray(info["status"]) == 0)
    # First step builds factors, second step reuses them.
    assert bool(info["refreshed"][0]) and not bool(info["refreshed"][1])
    assert float(ablated[0, 0]) > 0.0 and float(ablated[0, 1]) == 0.0
    assert float(final_pellets.radius[0]) < float(r0)
    assert np.all(np.isfinite(np.asarray(peak_q)))
    assert np.all(np.asarray(w_core) > 0.0)

    eps = 1.0e-5
    loss_plus = float(closed_loop_rollout(r0 + eps)[0])
    loss_minus = float(closed_loop_rollout(r0 - eps)[0])
    fd = (loss_plus - loss_minus) / (2.0 * eps)
    np.testing.assert_allclose(float(grad_r), fd, rtol=1.0e-3, atol=0.0)
