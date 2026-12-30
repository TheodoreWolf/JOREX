"""Host parity, inventory and differentiated device actuator responses."""

from dataclasses import replace
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    CellRegion,
    ReducedMHD,
    Restart,
    diverted_equilibrium,
    initial_state,
    initialize_from_namelist,
    prepare_stepper,
    rectangular_mesh,
)
from jorex.models.model199 import Profiles
from jorex.physics.actuators import ActuatorSources, Annuli, parks_rate, spi_rate
from jorex.physics.impurity600 import mass_factors
from jorex.physics.two_temperature import _CHARGE, _MU_ZERO
from jorex.stepping.actuators import ECCD, Actuators, Gas, Pellet, prepare_actuators
from jorex.stepping.device_actuators import (
    PelletBuffer,
    eccd_annuli,
    fly_pellets,
    gas_clouds,
    launch_pellet,
    merge_clouds,
    prepare_device_actuators,
    sample_plasma_device,
    step_pellets,
)

DATA = Path(__file__).parent / "data"
SHARD = Pellet((10.51, -0.12, 0.31), (-500.0, 70.0, 120.0), 0.0017, 0.21, 1.2)
DT = 0.01
_step = jax.jit(step_pellets, static_argnames=("model", "species"))


@pytest.fixture(scope="module")
def circular():
    state, cfg = initialize_from_namelist(
        DATA / "neutral600/1t.input", 600, neutrals=True, n_tor=3, n_plane=4, seeds={}
    )
    return state, cfg.physics, prepare_device_actuators(state, physics=cfg.physics)


@pytest.fixture(scope="module")
def diverted():
    eq = diverted_equilibrium(6, 16, 2, 2, 4, xcase=3, n_wall=1)
    state = initial_state(eq, tstep=DT, seeds={}, n_tor=3, n_plane=4)
    physics = ReducedMHD(equilibrium=eq.profiles)
    return state, physics, prepare_device_actuators(state, physics=physics)


@pytest.fixture(scope="module")
def stepper(circular):
    state, physics, _ = circular
    return prepare_stepper(state, physics=physics, batch_size=4, gmres_rtol=1e-11)


@pytest.mark.parametrize(
    "rate,expected",
    [
        (partial(parks_rate, central_density=1.2), 1.4666958894229613e24),
        (partial(spi_rate, model=1), 1.572598360012419e24),
        (partial(spi_rate, model=2), 3.5442790968455134e24),
        (partial(spi_rate, model=3), 1.4258900382853039e24),
    ],
)
def test_fortran_rates_and_vacuum_gradients(rate, expected):
    args = (0.0017, 8.3e19, 670.0)
    assert isinstance(rate(*args), float)
    assert rate(*args) == pytest.approx(expected, rel=5e-14)
    # Deplete each input in turn. Check every partial at each zero.
    cases = jnp.vstack((jnp.ones(3), 1 - jnp.eye(3))) * jnp.asarray(args)
    run = jax.jit(jax.vmap(jax.value_and_grad(rate, argnums=(0, 1, 2))))
    values, grads = run(*cases.T)
    np.testing.assert_allclose(values, [expected, 0, 0, 0], rtol=5e-14)
    assert np.all(np.asarray(grads)[:, 0] > 0)
    np.testing.assert_array_equal(np.asarray(grads)[:, 1:], 0)


@pytest.mark.parametrize("model,species", [(2, "Ne"), (2, "Ar"), (3, "Ne"), (3, "Ar")])
def test_dynamic_shard_mixtures_and_field(model, species):
    rate = partial(spi_rate, 0.0017, 8.3e19, 670.0, model=model, species=species)
    fractions = [0.0, 0.3 if (model, species) == (3, "Ne") else 1.0, 1.0]
    fields = [0.0, -5.0, 2.0]
    expected = [rate(fraction=x, field=b) for x, b in zip(fractions, fields, strict=True)]

    def run(x, b):
        return rate(fraction=x, field=b)

    actual, grads = jax.jit(jax.vmap(jax.value_and_grad(run, argnums=(0, 1))))(
        jnp.array(fractions), jnp.array(fields)
    )
    np.testing.assert_allclose(actual, expected, rtol=5e-14)
    assert np.isfinite(grads).all()
    assert grads[1][0] == 0
    if model == 3:
        assert grads[1][1] > 0
    with pytest.raises(ValueError, match="fraction"):
        rate(fraction=1.1)
    with pytest.raises(ValueError, match="Unsupported"):
        spi_rate(0.001, 1e20, 100, model=2, species="Ne", fraction=0.5)


@pytest.mark.parametrize("mesh", ["circular", "diverted"])
@pytest.mark.parametrize("model", ["parks", 1, 2, 3])
def test_pellet_and_gas_host_parity(request, mesh, model):
    state, physics, ctx = request.getfixturevalue(mesh)
    positions = [SHARD.position, (10.3, 0.2, -0.15)]
    if mesh == "diverted":
        for region in (CellRegion.SOL, CellRegion.LOWER_PRIVATE, CellRegion.UPPER_PRIVATE):
            cell = np.flatnonzero(state.regions == region)[0]
            positions.append((*np.asarray(ctx.elem_centers[cell]), 6.4))
    pellets = tuple(
        replace(SHARD, position=xyz, model=model, field=-5.0, width_ratio=150.0)
        for xyz in positions
    )
    gas = (Gas((10.4, -0.2, -0.12), 0.22, 0.6, 1.3e24), Gas((10.1, 0.3, 1.4), 0.1, 0.2, 0.0))
    updated, sources, lost, supplied = prepare_actuators(
        state, Actuators(pellets=pellets, gas=gas), physics=physics, tstep=DT
    )
    buf = PelletBuffer.from_pellets(pellets)
    new, shards, ablated = _step(ctx, state.values, buf, DT, model=model, field=-5.0)
    ports = jax.jit(gas_clouds)(
        ctx,
        *(
            jnp.array([getattr(g, name) for g in gas])
            for name in ("position", "width", "delta_phi", "rate")
        ),
        DT,
    )
    assert np.all(ablated > 0)
    np.testing.assert_allclose(ablated, lost, rtol=5e-14)
    for name in ("radius", "position", "velocity"):
        ref = [getattr(p, name) for p in updated.pellets]
        np.testing.assert_allclose(getattr(new, name), ref, rtol=5e-14, atol=1e-17)
    clouds = jax.jit(merge_clouds)(shards, None, ports)
    for actual, expected in zip(clouds, sources.clouds, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=5e-14, atol=1e-17)
    main, impurity = clouds.sample(ctx.r_q, ctx.z_q)
    np.testing.assert_array_equal(impurity, 0.0)
    deposited = ctx.vol_q @ main.mean(axis=1) * DT * ctx.n0
    np.testing.assert_allclose(deposited, sum(lost) + sum(supplied), rtol=5e-14)


def test_two_temperature_neon_shard(tmp_path):
    from test_impurity600 import _case, _polynomial_tables

    _polynomial_tables(tmp_path / "adas")
    state, cfg = _case(tmp_path, 2, combined=True)
    ctx = prepare_device_actuators(state, physics=cfg.physics)
    pellet = replace(SHARD, model=3, field=5.0, fraction=0.3)
    _, sources, lost, _ = prepare_actuators(
        state, Actuators(pellets=(pellet,)), physics=cfg.physics, tstep=DT
    )
    assert ctx.species == "Ne"
    assert ctx.mass_ratio == pytest.approx(mass_factors("Ne", ctx.central_mass)[1])
    # Omitting species and mass_ratio inherits both from the prepared context.
    _, clouds, atoms = _step(
        ctx,
        state.values,
        PelletBuffer.from_pellets([pellet]),
        DT,
        model=3,
        field=pellet.field,
    )
    np.testing.assert_allclose(atoms, lost, rtol=5e-14)
    np.testing.assert_allclose(clouds.background, sources.clouds.background, rtol=5e-14)
    np.testing.assert_allclose(clouds.impurity, sources.clouds.impurity, rtol=5e-14)
    # Impure gas inherits mass_ratio from the context too.
    port_pos = jnp.array([SHARD.position])
    ne_gas = gas_clouds(
        ctx,
        port_pos,
        jnp.array([0.2]),
        jnp.array([1.0]),
        jnp.array([1e22]),
        DT,
        fractions=jnp.array([1.0]),
    )
    _, host_gas, _, _ = prepare_actuators(
        state,
        Actuators(gas=(Gas(SHARD.position, 0.2, 1.0, 1e22, species="Ne"),)),
        physics=cfg.physics,
        tstep=DT,
    )
    np.testing.assert_allclose(ne_gas.impurity, host_gas.clouds.impurity, rtol=5e-14)
    # Concrete nonzero fraction with species="D2" raises; traced D2 never falls through to Ar.
    with pytest.raises(ValueError, match="Unsupported shard mixture"):
        spi_rate(
            jnp.float64(1e-3),
            jnp.float64(1e20),
            jnp.float64(500.0),
            model=3,
            species="D2",
            fraction=jnp.float64(0.3),
        )
    traced_d2 = jax.jit(lambda f: spi_rate(1e-3, 1e20, 500.0, model=3, species="D2", fraction=f))(
        jnp.float64(0.3)
    )
    pure_d2 = spi_rate(1e-3, 1e20, 500.0, model=3, species="D2", fraction=0.0)
    np.testing.assert_allclose(traced_d2, pure_d2, rtol=1e-14)


def test_stepper_pellet_radius_gradient(circular, stepper):
    state, physics, ctx = circular
    buffer = PelletBuffer.from_pellets((SHARD,), capacity=2)

    def loss(radius):
        pellets = buffer._replace(radius=radius)
        _, clouds, _ = step_pellets(ctx, state.values, pellets, DT)
        driven = replace(physics, actuation=ActuatorSources(clouds, None))
        _, delta = stepper.step(state.values, state.deltas, DT, physics=driven)
        return delta[:, 1, 0, state.layout.rhon].sum()

    evaluate = jax.jit(jax.value_and_grad(loss))
    value, gradient = evaluate(buffer.radius)
    assert np.isfinite(value) and value != 0
    assert np.isfinite(gradient).all() and gradient[0] != 0 and gradient[1] == 0
    eps = 1e-7
    plus, _ = evaluate(buffer.radius.at[0].add(eps))
    minus, _ = evaluate(buffer.radius.at[0].add(-eps))
    np.testing.assert_allclose(gradient[0], (plus - minus) / (2 * eps), rtol=1e-5)


def test_stepper_eccd_modulation_gradients(circular, stepper):
    state, physics, ctx = circular

    @jax.jit
    def response(annuli):
        driven = replace(physics, actuation=ActuatorSources(None, annuli))
        _, delta = stepper.step(state.values, state.deltas, DT, physics=driven)
        return delta[:, 1:, 0, 0]

    def loss(amplitude, angle, helical):
        mode = {"harmonic": 1, "phase": angle} if helical else {"phi0": angle, "delta_phi": 0.85}
        annuli = eccd_annuli(ctx, 10.0, 0.4, 0.18, amplitude, **mode)
        flux = response(annuli)
        return flux[:, 0].sum(), flux

    # No perturbed seed. Both modulations must excite nonzero n=1 flux.
    axis = eccd_annuli(ctx, 10.0, 0.4, 0.18, 0.2)
    np.testing.assert_allclose(response(axis), 0.0, atol=1e-15)
    evaluate = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)
    for helical in (False, True):
        (value, flux), (amplitude, phase) = evaluate(0.2, 0.41, helical)
        assert np.linalg.norm(flux) > 1e-10
        assert np.isfinite([amplitude, phase]).all() and phase != 0
        np.testing.assert_allclose(amplitude * 0.2, value, rtol=1e-5)
        eps = 1e-4
        plus = loss(0.2, 0.41 + eps, helical)[0]
        minus = loss(0.2, 0.41 - eps, helical)[0]
        np.testing.assert_allclose(phase, (plus - minus) / (2 * eps), rtol=1e-5)


def test_diverted_lookup_at_every_quadrature_point(diverted):
    # Includes thin cells immediately below and above the X-points, where
    # more than 12 other centers can be closer than the containing center.
    state, _, ctx = diverted
    points = jnp.stack((ctx.r_q, ctx.z_q, jnp.zeros_like(ctx.r_q)), axis=1)
    rho, te, inside = jax.jit(sample_plasma_device)(ctx, state.values, points)
    assert inside.all() and (te > 0).all()
    np.testing.assert_allclose(rho, 1.0, rtol=5e-14)


def test_rectangular_inverse_map_and_sparse_modes():
    mesh = rectangular_mesh(3, 3, 2.0, 3.0, -0.5, 0.5)
    values = np.zeros((len(mesh.x), 3, 4, 6))
    values[:, 0, :, 4] = mesh.x[..., 0] + 2 * mesh.x[..., 1]
    values[:, 1, 0, 4] = 0.3
    values[:, 2, 0, 4] = 0.2
    values[:, 0, 0, 5] = 0.001
    state = Restart(
        **vars(mesh),
        values=values,
        deltas=np.zeros_like(values),
        index_now=0,
        t_now=0.0,
        tstep=DT,
        n_tor=3,
        n_plane=8,
        n_period=2,
        modes=(0, 6),
    )
    ctx = prepare_device_actuators(state, central_density=1.3, central_mass=2.0)
    points = jnp.array([[2.28, -0.22, 0.71], [3.1, 0.0, 0.0], [0.0, 0.0, 0.0]])

    def objective(positions):
        rho, te, inside = sample_plasma_device(ctx, values, positions)
        return rho.sum(), (te, inside)

    (total, (te, inside)), derivative = jax.jit(jax.value_and_grad(objective, has_aux=True))(points)
    np.testing.assert_array_equal(inside, [True, False, False])
    np.testing.assert_allclose(te, [0.0005 / (_CHARGE * _MU_ZERO * 1.3e20), 0.0, 0.0])
    c, s = np.cos(6 * 0.71), np.sin(6 * 0.71)
    np.testing.assert_allclose(total, 2.28 - 2 * 0.22 + 0.3 * c + 0.2 * s, rtol=5e-14)
    np.testing.assert_allclose(derivative[0], [1, 2, 6 * (0.2 * c - 0.3 * s)], rtol=5e-14)
    np.testing.assert_array_equal(derivative[1:], 0)
    np.testing.assert_allclose(ctx.phi, np.pi * np.arange(8) / 8)


def test_launch_flight_depletion_and_scan(circular):
    state, _, ctx = circular
    buf = PelletBuffer.empty(3, width=0.22, density=1e19)
    launch = jax.jit(launch_pellet)
    buf = launch(buf, jnp.int32(1), SHARD.position, SHARD.velocity, SHARD.radius, delta_phi=0.45)
    assert buf.active.tolist() == [False, True, False]
    assert buf.width[1] == 0.22 and buf.delta_phi[1] == 0.45
    pos, vel = jax.jit(fly_pellets)(buf.position, buf.velocity, 0.002)
    ref = SHARD.fly(0.002)
    np.testing.assert_allclose(pos[1], ref.position, rtol=5e-14)
    np.testing.assert_allclose(vel[1], ref.velocity, rtol=5e-14)

    # An off-mesh slot flies but loses no fuel. An exhausted slot freezes.
    buf = launch(buf, 2, (40.0, 0.0, 0.0), SHARD.velocity, SHARD.radius, width=0.15)

    def rollout(radius):
        def body(pellets, _):
            new, clouds, lost = step_pellets(ctx, state.values, pellets, DT)
            return new, (new.position, clouds.background, lost)

        new, history = jax.lax.scan(body, buf._replace(radius=radius), None, length=2)
        return new.radius.sum() + history[1].sum(), (new, history)

    (_, (new, (positions, peaks, lost))), gradient = jax.jit(
        jax.value_and_grad(rollout, has_aux=True)
    )(buf.radius)
    np.testing.assert_array_equal(new.active, [False, False, True])
    np.testing.assert_array_equal(positions[0, 1], positions[1, 1])
    assert positions[0, 2, 0] > positions[1, 2, 0]
    np.testing.assert_allclose(lost[0], [0, replace(SHARD, density=1e19).atoms, 0], rtol=5e-14)
    np.testing.assert_array_equal(lost[1], 0)
    np.testing.assert_array_equal(peaks[:, [0, 2]], 0)
    assert np.isfinite(gradient).all() and gradient[0] == 0
    assert merge_clouds(None, None) is None
    with pytest.raises(ValueError, match="capacity"):
        PelletBuffer.from_pellets([SHARD], capacity=0)


def test_batched_cloud_gradients_and_impurity_balance(circular):
    state, _, ctx = circular
    buf = PelletBuffer.from_pellets(
        {"position": [SHARD.position], "velocity": [SHARD.velocity], "radius": [SHARD.radius]},
        capacity=2,
    )

    def objective(r, strength, dt):
        position = buf.position.at[0, 0].set(r)
        _, clouds, _ = step_pellets(ctx, state.values, buf._replace(position=position), dt)
        gas = gas_clouds(
            ctx,
            position,
            buf.width,
            buf.delta_phi,
            jnp.array([strength, 0.0]) * 1e22,
            dt,
            fractions=jnp.array([0.4, 0.0]),
            mass_ratio=0.1,
        )
        main, impurity = gas.sample(ctx.r_q, ctx.z_q)
        gas_atoms = ctx.vol_q @ (main + 0.1 * impurity).mean(axis=1) * ctx.n0 * dt
        return clouds.background[0, 1] + gas.impurity[0, 1], gas_atoms

    run = jax.jit(jax.vmap(jax.value_and_grad(objective, argnums=(0, 1, 2), has_aux=True)))
    r = jnp.array([10.41, 10.62])
    strength = jnp.array([0.0, 2.0])
    dt = jnp.array([0.02, 0.03])
    ((loss, atoms), (dr, dg, ddt)) = run(r, strength, dt)
    np.testing.assert_allclose(atoms, strength * 1e22 * ctx.time_unit * dt, rtol=5e-14)
    assert np.isfinite([dr, dg, ddt]).all()
    # Closed valve (rate == 0) preserves the exact positive right-hand rate derivative.
    assert dr[0] != 0 and dg[0] > 0 and dg[1] > 0
    eps = 1e-6
    plus = run(r + eps, strength, dt)[0][0]
    minus = run(r - eps, strength, dt)[0][0]
    np.testing.assert_allclose(dr, (plus - minus) / (2 * eps), rtol=2e-7)
    np.testing.assert_allclose(dg[1], (loss[1] - run(r, strength * 0, dt)[0][0][1]) / 2, rtol=5e-14)
    np.testing.assert_allclose(
        dg[0], (run(r, jnp.array([1.0, 2.0]), dt)[0][0][0] - loss[0]), rtol=5e-14
    )
    # Negative gas rates still clamp to zero load and zero derivative.
    (_, neg_atoms), (_, dg_neg, _) = run(r, jnp.array([-1.0, -2.0]), dt)
    np.testing.assert_array_equal(neg_atoms, 0.0)
    np.testing.assert_array_equal(dg_neg, 0.0)


def test_unresolved_cloud_conserves_inventory_and_vacuum_is_differentiable(circular):
    state, _, ctx = circular
    buf = PelletBuffer.from_pellets([SHARD, replace(SHARD, width=1e-8)])

    def loss(values):
        new, clouds, atoms = step_pellets(ctx, values, buf, DT)
        return clouds.background.sum(), (atoms, new.radius)

    evaluate = jax.jit(jax.value_and_grad(loss, has_aux=True))
    (_, (atoms, radius)), grad = evaluate(state.values)
    assert atoms[0] > 0 and atoms[1] == 0 and radius[1] == SHARD.radius
    assert np.isfinite(grad).all()
    assert np.linalg.norm(grad[..., state.layout.ti]) > 0
    (total, _), grad = evaluate(np.zeros_like(state.values))
    assert total == 0
    np.testing.assert_array_equal(grad, 0)


def test_axisymmetric_and_toroidal_loads(circular):
    state, physics, ctx = circular
    drives = (ECCD(10.0, 0.4, 0.18, 0.2, heat=1e-4), ECCD(10.1, 0.3, 0.08, -0.1))
    _, host, _, _ = prepare_actuators(state, Actuators(eccd=drives), physics=physics)
    params = tuple(map(jnp.asarray, host.annuli[:5]))
    axis = jax.jit(eccd_annuli)(ctx, *params)
    assert axis.toroidal is None and Annuli(*params).toroidal is None
    actual = axis.sample(ctx.r_q, ctx.z_q)
    expected = host.annuli.sample(ctx.r_q, ctx.z_q)
    np.testing.assert_allclose(actual, expected, rtol=5e-14)
    angles = jnp.array([0.32, 1.51])
    gaussian = eccd_annuli(ctx, *params, phi0=angles, delta_phi=jnp.array([0.9, 0.003]))
    helical = eccd_annuli(ctx, *params, harmonic=1, phase=angles)
    np.testing.assert_allclose(helical.toroidal, 1 + np.cos(ctx.phi - angles[:, None]))
    for drive in (gaussian, helical):
        np.testing.assert_allclose(drive.toroidal.mean(axis=1), 1.0, rtol=5e-14)
        result = ActuatorSources(None, drive).apply(Profiles(), ctx.r_q, ctx.z_q, ctx.n_plane)
        for modulated, base in zip((result.current, result.heat), actual, strict=True):
            assert modulated.shape == (len(ctx.r_q), ctx.n_plane)
            np.testing.assert_allclose(modulated.mean(axis=1), base[:, 0], rtol=5e-14, atol=1e-17)
    with pytest.raises(ValueError, match="ECCD toroidal weights and plasma plane counts differ"):
        ActuatorSources(None, gaussian).apply(Profiles(), ctx.r_q, ctx.z_q, ctx.n_plane + 1)
    with pytest.raises(ValueError, match="Gaussian ECCD"):
        eccd_annuli(ctx, *params, phi0=angles, delta_phi=0.8, harmonic=1)
    # Invalid, non-periodic or Nyquist-aliased ECCD harmonics must be rejected.
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            eccd_annuli(ctx, *params, harmonic=bad)
    with pytest.raises(ValueError, match="Nyquist|resolve"):
        eccd_annuli(ctx, *params, harmonic=2)
    eq_p3 = diverted_equilibrium(4, 12, 1, 1, 3, xcase=1)
    st_p3 = initial_state(
        eq_p3, model=303, tstep=1e-4, n_tor=3, n_plane=4, n_period=3, modes=(0, 3)
    )
    ctx_p3 = prepare_device_actuators(st_p3)
    with pytest.raises(ValueError, match="multiple of n_period"):
        eccd_annuli(ctx_p3, *params, harmonic=1)
    with pytest.raises(ValueError, match="resolve"):
        eccd_annuli(ctx_p3, *params, harmonic=6)
    valid_p3 = eccd_annuli(ctx_p3, *params, harmonic=3, phase=angles)
    np.testing.assert_allclose(valid_p3.toroidal.mean(axis=1), 1.0, rtol=5e-14)


def test_jitted_closed_over_buffer_and_traced_species_override(circular):
    state, _, ctx = circular
    buf = PelletBuffer.from_pellets([SHARD])
    # Closing over a concrete pure-D2 PelletBuffer inside jax.jit must not raise
    # TracerBoolConversionError for any SPI model.
    for model in (1, 2, 3):
        _, _, atoms_closed = jax.jit(lambda v, m=model: step_pellets(ctx, v, buf, DT, model=m))(
            state.values
        )
        _, _, atoms_arg = _step(ctx, state.values, buf, DT, model=model)
        np.testing.assert_allclose(atoms_closed, atoms_arg, rtol=1e-14)
    # A closed-over concrete D2 buffer with a nonzero impurity fraction still raises.
    bad_buf = buf._replace(fraction=jnp.array([0.3]))
    with pytest.raises(ValueError, match="Unsupported shard mixture"):
        jax.jit(lambda v: step_pellets(ctx, v, bad_buf, DT, model=3))(state.values)
    # Explicit species override must work when ctx itself is a traced jit argument.
    ne_buf = buf._replace(fraction=jnp.array([0.3]))
    pos = jnp.array([SHARD.position])
    for sp, frac in (("Ne", 0.3), ("Ar", 1.0)):
        override_buf = ne_buf._replace(fraction=jnp.array([frac]))
        _, c_pellet, a_pellet = jax.jit(
            lambda c, v, b, s=sp: step_pellets(c, v, b, DT, model=3, species=s)
        )(ctx, state.values, override_buf)
        ratio = mass_factors(sp, ctx.central_mass)[1]
        _, c_ref, a_ref = _step(
            ctx, state.values, override_buf, DT, model=3, species=sp, mass_ratio=ratio
        )
        np.testing.assert_allclose(a_pellet, a_ref, rtol=1e-14)
        np.testing.assert_allclose(c_pellet.impurity, c_ref.impurity, rtol=1e-14)
        g_override = jax.jit(
            lambda c, s=sp: gas_clouds(
                c,
                pos,
                jnp.array([0.2]),
                jnp.array([1.0]),
                jnp.array([1e22]),
                DT,
                fractions=jnp.array([1.0]),
                species=s,
            )
        )(ctx)
        g_ref = gas_clouds(
            ctx,
            pos,
            jnp.array([0.2]),
            jnp.array([1.0]),
            jnp.array([1e22]),
            DT,
            fractions=jnp.array([1.0]),
            species=sp,
            mass_ratio=ratio,
        )
        np.testing.assert_allclose(g_override.impurity, g_ref.impurity, rtol=1e-14)


def test_near_axis_diverted_lookup_hits_collapsed_polar_cells():
    rng = np.random.default_rng(42)
    for grid, xcase, min_k in [((6, 16, 2, 2, 4), 3, 16), ((12, 64, 2, 2, 6), 1, 64)]:
        eq = diverted_equilibrium(*grid, xcase=xcase)
        state = initial_state(eq, model=303, tstep=1e-4, n_tor=1, n_plane=1, seeds={})
        ctx = prepare_device_actuators(state)
        assert ctx.search_k >= min_k
        r_axis, z_axis = state.x[0, 0]
        angles = rng.uniform(0.0, 2 * np.pi, 128)
        radii = np.concatenate((np.zeros(4), np.full(62, 1e-4), np.full(62, 1e-3)))
        pts = np.column_stack(
            (r_axis + radii * np.cos(angles), z_axis + radii * np.sin(angles), np.zeros(128))
        )
        _, _, inside = jax.jit(sample_plasma_device)(
            ctx, jnp.asarray(state.values), jnp.asarray(pts)
        )
        assert np.all(np.asarray(inside))


def test_normalization_validation(circular):
    state, physics, ctx = circular
    assert ctx.central_density == physics.modular.central_density
    with pytest.raises(ValueError, match="Inconsistent plasma central_density"):
        prepare_device_actuators(state, physics=physics, central_density=2.0)
    with pytest.raises(ValueError, match="positive central_mass"):
        prepare_device_actuators(state, central_mass=0.0)
    with pytest.raises(ValueError, match="positive quadrature volume"):
        prepare_device_actuators(replace(state, size=state.size * 0.0))
