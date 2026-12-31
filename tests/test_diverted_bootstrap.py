"""Closed-surface Sauter drive with moving nulls and open sheath targets."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    Bootstrap,
    CellRegion,
    EquilibriumProfiles,
    FluxProfile,
    FullMHD,
    ParallelFlow,
    ReducedMHD,
    Sheath,
    TwoTemperature,
    advance,
    bootstrap_surfaces,
    diverted_equilibrium,
    flux_surfaces,
    initial_state,
    prepare_stepper,
)
from jorex.core.flux import _diverted_locations, _profile_geometry, flux_search
from jorex.core.layout import StateGeometryError
from jorex.models.model199 import reduced_element_system
from jorex.models.reference.kink import kink_inputs
from jorex.physics.bootstrap import _bootstrap_surfaces, _segments


def _pedestal(split=False):
    shape = (0.0, 0.0, 0.0, 0.05, 0.93)
    t0 = 5e-5 if split else 1e-4
    temperature = FluxProfile(t0, 0.15 * t0, shape)
    return EquilibriumProfiles(
        10.0,
        FluxProfile(1.0, 0.5, shape),
        temperature,
        FluxProfile(0.35, 0.35, (0.0, 0.0, 0.0, 1.0, 99.0), (0.015, 0.95, 0.04, True)),
        electron_temperature=temperature if split else None,
    )


def _state(eq, model=303):
    return initial_state(eq, model=model, n_tor=1, n_plane=1, tstep=1e-5, seeds={})


@pytest.mark.parametrize(
    "xcase,wall,balanced,n_tht",
    [
        (1, 0, False, 16),
        (1, 1, False, 16),
        (2, 0, False, 16),
        (3, 1, False, 64),
        (1, 0, True, 16),
        (3, 0, True, 16),
    ],
)
def test_diverted_surfaces(xcase, wall, balanced, n_tht):
    eq = diverted_equilibrium(
        6,
        n_tht,
        2,
        2,
        4,
        xcase=xcase,
        n_wall=wall,
        solve_balance=balanced,
        profiles=_pedestal() if balanced else None,
        dpsi_private=0.1,
    )
    state = _state(eq)
    for jorek in (False, True):
        options = Bootstrap(jorek=jorek)
        table = bootstrap_surfaces(state, f0=eq.profiles.f0, options=options)
        assert all(np.isfinite(field).all() for field in table)
        assert table.minor_radius > 0
        ft = np.asarray(table.trapped_fraction)
        assert ft[0] == 0 and np.all((ft >= 0) & (ft < 1))
        # The large dl/B_pol near a null can reverse this trend at the edge.
        assert np.all(np.diff(ft[table.psi_n <= 0.7]) > 0)
        knots = [6, 15, 24]
        levels = np.asarray(table.psi_n)[knots]
        ref = flux_surfaces(state, levels, f0=eq.profiles.f0, n_theta=options.n_theta)
        np.testing.assert_allclose(np.asarray(table.q)[knots], ref.q, rtol=3e-3 if jorek else 1e-9)


def test_shifted_saddle_switches_to_radial_quadrature():
    state = _state(diverted_equilibrium(4, 16, 1, 1, 3))
    edges = flux_search(state)
    rz = state.x[state.vertex] * state.size[..., None]
    options = Bootstrap(jorek=True)

    @jax.jit
    def available(psi):
        locations, saddles = _diverted_locations(psi, rz, edges, include_saddles=True)
        axis = locations[0]
        width = locations[3] - axis
        targets = axis + width * options.cutoff * jnp.arange(1, 30) / 30
        patches = jnp.concatenate((rz, psi[..., None]), axis=-1)
        return _segments(patches, targets, axis=axis, width=width, saddles=saddles)[0]

    psi = state.values[state.vertex, 0, :, 0] * state.size
    assert available(psi)
    # Subtract 0.016 Z² to put both branches in the same patch without
    # moving the axis. Include the mixed derivative of the squared height.
    z, zs, zt, zst = state.x[..., 1].T
    z2 = np.column_stack((z**2, 2 * z * zs, 2 * z * zt, 2 * (zs * zt + z * zst)))
    # The linear tilt also moves the axis beyond the first inner contour.
    for perturbation in (-0.016 * z2, 0.035 * state.x[..., 1]):
        values = state.values.copy()
        values[:, 0, :, 0] += perturbation
        assert not available(values[state.vertex, 0, :, 0] * state.size)
        table = bootstrap_surfaces(replace(state, values=values), f0=10.0, options=options)
        assert all(np.isfinite(field).all() for field in table)


@pytest.mark.parametrize("model", [303, 710])
def test_drive_only_inside_separatrix(model):
    eq = diverted_equilibrium(6, 16, 2, 2, 4, xcase=3, n_wall=1)
    state = _state(eq, model)
    # Break cancellation with the reference temperature on *both* private legs.
    state.values[..., 7 if model == 710 else 5] *= 1.2
    opts = Bootstrap()
    if model == 710:
        data, _ = kink_inputs(state, profile=eq.profiles, bootstrap=opts, keep_current=False)
        drive = data["source"][..., 2]
        first_plane = (data["q"][:, :, 0, 0, 0] - eq.axis_flux) / eq.width
        assert np.isfinite(eq.profiles.temperature.evaluate(first_plane, eq.width)).all()
    else:
        physics = ReducedMHD(
            equilibrium=eq.profiles, parallel=ParallelFlow(), bootstrap=opts, eta_t_dependent=False
        )
        table = bootstrap_surfaces(state, f0=physics.f0, options=opts)
        axis, bound, saddles = _profile_geometry(state)

        def element_drive(values, deltas, x, size):
            def load(p):
                return reduced_element_system(
                    values,
                    deltas,
                    x,
                    size,
                    axis,
                    bound,
                    state.tstep,
                    state.tstep,
                    p,
                    bootstrap_table=table,
                    saddles=saddles,
                    n_plane=1,
                    modes=(0,),
                )[1]

            return load(physics) - load(replace(physics, bootstrap=None))

        v = state.vertex
        drive = jax.jit(jax.vmap(element_drive))(
            state.values[v], state.deltas[v], state.x[v], state.size
        )
    assert np.isfinite(drive).all()
    for region in CellRegion:
        cells = np.asarray(drive)[state.regions == region]
        assert len(cells) > 0
        if region == CellRegion.CORE:
            assert np.all(np.any(cells.reshape(len(cells), -1) != 0, axis=1))
        else:
            np.testing.assert_array_equal(cells, 0.0)


@pytest.mark.parametrize("jorek", [False, True])
def test_moving_surface_derivative(jorek):
    state = _state(
        diverted_equilibrium(
            6, 16, 2, 2, 4, profiles=_pedestal(), solve_balance=True, dpsi_private=0.1
        )
    )
    psi = jnp.asarray(state.values[state.vertex, 0, :, 0] * state.size)
    rz = jnp.asarray(state.x[state.vertex] * state.size[..., None])
    edges = flux_search(state)
    options = Bootstrap(jorek=jorek, n_theta=32)

    def quantity(tilt):
        table = _bootstrap_surfaces(psi + tilt * rz[..., 1], rz, edges, 10.0, options)
        q, ft, field = table.sample(jnp.float64(0.5), jorek=jorek)
        return q + ft + field + table.minor_radius

    evaluate = jax.jit(jax.value_and_grad(quantity))
    value, derivative = evaluate(0.0)
    assert np.isfinite(value) and np.isfinite(derivative) and derivative != 0
    eps = 1e-7
    fd = (evaluate(eps)[0] - evaluate(-eps)[0]) / (2 * eps)
    np.testing.assert_allclose(derivative, fd, rtol=1e-5)


@pytest.mark.parametrize("model", [303, 401])
def test_bootstrap_with_sheath_step(model):
    profiles = _pedestal(split=model == 401)
    eq = diverted_equilibrium(
        4, 8, 1, 1, 3, dpsi_private=0.1, profiles=profiles, solve_balance=True
    )
    state = _state(eq, model)
    physics = ReducedMHD(
        equilibrium=profiles,
        parallel=ParallelFlow(),
        two_temperature=TwoTemperature() if model == 401 else None,
        bootstrap=Bootstrap(n_theta=32, cutoff=0.96),
        sheath=Sheath(),
        eta=1e-3,
        eta_t_dependent=False,
        visco_t_dependent=False,
        t_0=profiles.t0,
        t_1=profiles.t1,
    )

    def host_step(p):
        result, solve = advance(
            state, physics=p, batch_size=8, device_assembly=False, check_linear_residual=True
        )
        assert solve.linear_residual.relative < 1e-10
        return result

    host = host_step(physics)
    baseline = host_step(replace(physics, bootstrap=None))
    assert np.linalg.norm(host.deltas[..., 2] - baseline.deltas[..., 2]) > 1e-9
    stepper = prepare_stepper(state, physics=physics, batch_size=8)
    if model == 303:

        def response(scale, values):
            v, d = stepper.step(values.at[..., 5].multiply(scale), state.deltas)
            return jnp.linalg.norm(d[..., 0]), (v, d)

        evaluate = jax.jit(jax.value_and_grad(response, has_aux=True))
        (_, (values, delta)), grad = evaluate(1.0, state.values)
        eps = 1e-4
        plus = evaluate(1.0 + eps, state.values)[0][0]
        minus = evaluate(1.0 - eps, state.values)[0][0]
        assert np.isfinite(grad) and grad != 0
        np.testing.assert_allclose(grad, (plus - minus) / (2 * eps), rtol=1e-4)
    else:
        values, delta = jax.jit(stepper.step)(state.values, state.deltas)

    np.testing.assert_allclose(values, host.values, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(delta, host.deltas, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(delta[..., 0], host.deltas[..., 0], rtol=1e-7, atol=1e-19)


def test_untapered_balanced_grids_tilts_and_stage2_derivative():
    # Exercises both Mechanism A (X-point saddle cycle on untapered balanced grids)
    # and Mechanism B (displaced axis near collapsed polar edge on fine/DN grids).
    profiles = _pedestal()
    eq_untapered = diverted_equilibrium(
        6,
        16,
        2,
        2,
        4,
        xcase=1,
        profiles=profiles,
        solve_balance=True,
        taper_private=False,
        dpsi_private=0.1,
    )
    st303 = _state(eq_untapered, 303)
    tab = bootstrap_surfaces(st303, f0=profiles.f0, options=Bootstrap())
    assert all(np.isfinite(field).all() for field in tab) and tab.minor_radius > 0
    # Model 710 untapered startup with default Bootstrap() must succeed cleanly.
    st710 = _state(eq_untapered, 710)
    phys710 = FullMHD(profile=profiles, bootstrap=Bootstrap(), eta=1e-3, eta_t_dependent=False)
    adv710, solve710 = advance(st710, physics=phys710, batch_size=8, check_linear_residual=True)
    assert solve710.linear_residual.relative < 1e-8 and np.isfinite(adv710.values).all()

    # Exact implicit derivative must match FD even when Stage 2 fires (untapered cutoff=0.9995).
    psi = jnp.asarray(st303.values[st303.vertex, 0, :, 0] * st303.size)
    rz = jnp.asarray(st303.x[st303.vertex] * st303.size[..., None])
    edges = flux_search(st303)
    opts = Bootstrap(cutoff=0.9995, n_theta=64)

    def quantity(tilt):
        table = _bootstrap_surfaces(psi + tilt * rz[..., 1], rz, edges, 10.0, opts)
        q, ft, field = table.sample(jnp.float64(0.95), jorek=False)
        return q + ft + field + table.minor_radius

    evaluate = jax.jit(jax.value_and_grad(quantity))
    val, grad = evaluate(0.0)
    assert np.isfinite(val) and np.isfinite(grad) and grad != 0
    eps = 1e-7
    fd = (evaluate(eps)[0] - evaluate(-eps)[0]) / (2 * eps)
    np.testing.assert_allclose(grad, fd, rtol=1e-4)

    # Displaced-axis 8x24 double-null tilt where crossing lies ~1 mm from old polar axis.
    eq_dn = diverted_equilibrium(
        8, 24, 2, 2, 4, xcase=3, profiles=profiles, solve_balance=True, dpsi_private=0.1
    )
    st_dn = _state(eq_dn, 303)
    x0 = st_dn.x[..., 0] - 10.0 * np.array([1.0, 0.0, 0.0, 0.0])
    tilted_vals = st_dn.values.copy()
    tilted_vals[:, 0, :, 0] += eq_dn.width * (0.0196 * x0 + 0.0231 * st_dn.x[..., 1])
    tab_dn = bootstrap_surfaces(
        replace(st_dn, values=tilted_vals), f0=profiles.f0, options=Bootstrap(cutoff=0.96)
    )
    assert all(np.isfinite(field).all() for field in tab_dn) and tab_dn.minor_radius > 0

    # Mixed vmap batch (clean + Stage-2-firing member): exact serial parity for
    # values and reverse-mode gradients, and Stage 2 only loops over failing rays.
    psi_dn = jnp.asarray(st_dn.values[st_dn.vertex, 0, :, 0] * st_dn.size)
    rz_dn = jnp.asarray(st_dn.x[st_dn.vertex] * st_dn.size[..., None])
    ed_dn = flux_search(st_dn)
    x0_dn = rz_dn[..., 0] - 10.0 * jnp.array([1.0, 0.0, 0.0, 0.0])
    opts_dn = Bootstrap(cutoff=0.96, n_theta=64)

    def dn_quantity(shift):
        p = psi_dn + eq_dn.width * (shift[0] * x0_dn + shift[1] * rz_dn[..., 1])
        table = _bootstrap_surfaces(p, rz_dn, ed_dn, 10.0, opts_dn)
        q, ft, field = table.sample(jnp.float64(0.5), jorek=False)
        return q + ft + field + table.minor_radius

    shifts = jnp.array([[0.0, 1.0e-3], [0.0196, 0.0231]], dtype=jnp.float64)
    vmap_vg = jax.jit(jax.vmap(jax.value_and_grad(dn_quantity)))
    serial_vg = jax.jit(jax.value_and_grad(dn_quantity))
    batch_vals, batch_grads = vmap_vg(shifts)
    for idx in range(2):
        sv, sg = serial_vg(shifts[idx])
        np.testing.assert_allclose(batch_vals[idx], sv, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(batch_grads[idx], sg, rtol=1e-10, atol=1e-10)
    # Verify Stage 2 lowers to a dynamic while_loop (not an unconditional 1984-ray scan).
    jaxpr = jax.make_jaxpr(jax.vmap(dn_quantity))(shifts)
    assert any(eqn.primitive.name == "while" for eqn in jaxpr.jaxpr.eqns)


def test_jorek_segments_reject_open_wall_limited_contours():
    eq = diverted_equilibrium(
        6, 16, 2, 2, 4, xcase=1, profiles=_pedestal(), solve_balance=True, dpsi_private=0.1
    )
    state = _state(eq, 303)
    # Tilt strongly so the outer wall flux drops below the outermost bootstrap knot.
    values = state.values.copy()
    x0 = state.x[..., 0] - 10.0 * np.array([1.0, 0.0, 0.0, 0.0])
    values[:, 0, :, 0] -= 0.12 * eq.width * x0
    limited = replace(state, values=values)
    for opts in (
        Bootstrap(jorek=False),
        Bootstrap(jorek=True),
        Bootstrap(jorek=True, minor_radius=0.9),
    ):
        with pytest.raises(StateGeometryError, match="nested bootstrap surfaces"):
            bootstrap_surfaces(limited, f0=10.0, options=opts)
