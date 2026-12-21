"""Oriented target traces, pinned JOREK probes and coupled plasma solves."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex import (
    BoundaryRegion,
    ModularTransport,
    NewtonOptions,
    ParallelFlow,
    ReducedMHD,
    Sheath,
    TwoTemperature,
    advance,
    diverted_equilibrium,
    initial_state,
    initialize_from_namelist,
    load_namelist,
    prepare_stepper,
)
from jorex.core.fourier import synthesize
from jorex.physics.sheath import _bohm_factor, _edge_system, _target_system
from jorex.solvers import assembly, device_assembly
from jorex.solvers.device_assembly import _get_plan

_edge = jax.jit(_edge_system)


def _skew_edge(model, split):
    # First edge of an affine element, R=3+.5s+.05t, Z=-1+.8t.
    # Values, tangents, inward offsets and mixed offsets in trace order.
    physics = ReducedMHD(
        f0=4.0,
        theta=0.6,
        parallel=ParallelFlow(),
        two_temperature=TwoTemperature() if split else None,
        modular=ModularTransport() if model == 600 else None,
        sheath=Sheath(
            density_reflection=0.23,
            vpar_smoothing_coef=(0.09, 0.07, 0.004) if model == 600 else None,
        ),
    )
    x = np.array(
        [
            [3.0, -1.0],
            [0.5, 0],
            [3.5, -1],
            [0.5, 0],
            [0.05, 0.8],
            [0.0, 0],
            [0.05, 0.8],
            [0.0, 0],
        ]
    )
    size = np.array([1, 1 / 3, 1, -1 / 3, 1 / 3, 1 / 9, 1 / 3, -1 / 9])
    values = np.zeros((8, 1, physics.n_fields))
    values[:, 0, 0] = [0.1, 0.2, 0.3, 0.2, 0.08, 0, 0.08, 0]
    values[:4, 0, 4:] = np.array(
        [
            [1.2, 0.11, 0.21, 0.2],
            [0.1, 0.01, 0.06, 0.04],
            [1.3, 0.12, 0.27, 0.24],
            [0.1, 0.01, 0.06, 0.04],
        ]
    )[:, : physics.n_fields - 4]
    return values, x, size, physics


@pytest.mark.parametrize(
    "model,split,load,mach_t",
    [
        (303, False, [1.29122e-4, -2.22329e-4, 3.578563786057493e10], -3.57742380092318e11),
        (
            401,
            True,
            [1.29122e-4, 7.057357685714285e-5, 1.1126838187612085e11, -2.3870857142857142e-4],
            -2.1146120798866434e11,
        ),
        (
            600,
            False,
            [-1.775426774980364e-5, -2.804824665449089e-4, -3.821636853567418e10],
            -1.1372059048846646e11,
        ),
        (
            600,
            True,
            [
                -1.200301376786419e-4,
                1.018912887052847e-4,
                -1.422160946093863e10,
                -3.446256216570761e-4,
            ],
            -6.722014157693507e10,
        ),
    ],
)
def test_upstream_boundary_matrix(model, split, load, mach_t):
    # JOREK 638fdb26833e, mod_boundary_matrix_open, one plane. See docs/sheath.md.
    values, x, size, p = _skew_edge(model, split)
    matrix, rhs = _edge(values, x, size, 0.02, p, jnp.ones((1, 1)))
    np.testing.assert_allclose(rhs[0], load, rtol=2e-14)
    np.testing.assert_allclose(matrix[0, 0, 2, 5], mach_t, rtol=2e-14)
    np.testing.assert_allclose(matrix[0, 0, 0, 0], 3.968485714285713e-4, rtol=2e-14)
    heat_v = -1.3606657338775506e-4 if split else 4.286525714285714e-4
    np.testing.assert_allclose(matrix[0, 0, 1, 6], heat_v, rtol=2e-14)
    if split:
        np.testing.assert_allclose(matrix[0, 0, 3, 6], 4.564401632653061e-4, rtol=2e-14)
        np.testing.assert_array_equal(matrix[:, :, 2, 7], matrix[:, :, 2, 5])


def test_signed_flux_and_grazing_controls():
    values, x, size, p = _skew_edge(303, False)

    def edge(sign_psi, sign_v):
        v = values.copy()
        v[:, :, 0] *= sign_psi
        v[:, :, 6] *= sign_v
        return _edge(v, x, size, 0.02, p, jnp.ones((1, 1)))

    a, b = edge(1, 1)
    reverse_a, reverse_b = edge(-1, -1)
    # Reversing B and v keeps outward transport, and flips the Mach diagonal.
    np.testing.assert_array_equal(b, reverse_b)
    np.testing.assert_array_equal(a[:, :, 2, 6], -reverse_a[:, :, 2, 6])
    assert a[0, 0, 2, 6] > 0
    incoming = edge(1, -1)[1]
    np.testing.assert_array_equal(incoming[:, :2], -b[:, :2])
    assert b[0, 0] > 0 and b[0, 1] < 0 and incoming[0, 2] > b[0, 2]
    # A zero-incidence ray carries no signed poloidal heat or particle flux.
    np.testing.assert_array_equal(edge(0, 1)[1][:, :2], 0.0)
    bn = jnp.array([-0.2, -0.001, 0.0, 0.001, 0.2])
    for coeff in ((0.01, 0.0, 0.0), (0.02, 0.016, 0.005754)):
        smooth = _bohm_factor(bn, coeff)
        np.testing.assert_array_equal(smooth, -smooth[::-1])
        assert 0 < smooth[3] < 0.11
        assert 0.98 < smooth[4] <= 1
    assert _bohm_factor(0.001, (0.2, 0.01, 0.1)) == 0


def test_multimode_heat_and_bohm_tangents():
    values, x, size, p = _skew_edge(600, True)
    p = replace(p, modular=ModularTransport(visco_par_heating=0.07))
    rng = np.random.default_rng(116)
    values = np.concatenate((values, rng.normal(size=(8, 4, 8)) * 1e-3), axis=1)
    harmonics = synthesize(jnp.eye(5), 12, modes=(0, 1, 3)).T

    def edge(v):
        return _edge(v, x, size, 0.02, p, harmonics)

    a, b = edge(values)
    # Both temperatures enter cs in the minimum-angle flux of either species.
    assert a[0, 0, 5, 35] < 0 < a[0, 0, 15, 25]
    # Normal derivative coefficients contribute to ion viscous heat.
    assert np.linalg.norm(a[:, 4:, 5:10, 30:35]) > 0
    assert np.linalg.norm(b[:, 11:15]) > 0
    for vary_psi in (True, False):
        direction = rng.normal(size=values.shape)
        if not vary_psi:
            direction[:, :, 0] = 0.0
        dv = direction.transpose(0, 2, 1).reshape(8, -1)
        prediction = np.einsum("ijfg,jg->if", a, dv).reshape(4, 4, 5)
        step = 1e-6
        difference = (edge(values - step * direction)[1] - edge(values + step * direction)[1]) / (
            2 * step
        )
        difference = np.asarray(difference).reshape(4, 4, 5)
        for row in (0, 1, 3):
            np.testing.assert_allclose(
                prediction[:, row], p.theta * difference[:, row], rtol=2e-7, atol=2e-12
            )
        if not vary_psi:
            # The Mach constraint freezes B and has no theta multiplier.
            np.testing.assert_allclose(prediction[:, 2], difference[:, 2], rtol=2e-7)
    np.testing.assert_array_equal(a[:, :, 10:15, :5], 0.0)


def _state():
    eq = diverted_equilibrium(4, 8, 1, 1, 3, xcase=3)
    return initial_state(eq, model=303, n_tor=1, n_plane=1, tstep=1e-5, seeds={})


def test_only_target_plasma_traces_are_released():
    state = _state()
    wall = _get_plan(state)
    opened = _get_plan(state, open_targets=True)
    assert _get_plan(state) is wall and wall.targets is None

    # Penalties are indexed by the slot of each diagonal block.
    def locked(plan):
        mask = np.zeros((len(plan.layout.diagonal), 7), dtype=bool)
        i, f, _ = plan.layout.penalties
        mask[np.searchsorted(plan.layout.diagonal, i), f] = True
        return mask[state.index]

    expected = locked(wall)
    expected[state.boundary == 1, 0, 4:] = False
    expected[(state.boundary & 1) != 0, 1, 4:] = False
    np.testing.assert_array_equal(locked(opened), expected)
    labels = state.boundary_regions.copy()
    labels[labels == BoundaryRegion.UPPER_INNER_TARGET] = BoundaryRegion.UPPER_DOME
    modified = _get_plan(replace(state, boundary_regions=labels), open_targets=True)
    assert len(modified.targets.rows) == len(opened.targets.rows) - 2
    assert np.count_nonzero(locked(modified)) > np.count_nonzero(locked(opened))


@pytest.mark.parametrize("neutrals", [False, True])
def test_model600_target_assembly_and_unpenalized_diagonal(tmp_path, neutrals):
    path = tmp_path / "input"
    path.write_text("""&in1
 xpoint=.true., xcase=2, n_flux=3, n_tht=8, n_open=1, n_private=1, n_leg=3,
 n_tor=3, n_plane=4, nstep=1, tstep=1d-5,
 bc_natural_open=.true., with_TiTe=.true., gamma_i_stangeby=3., gamma_e_stangeby=5.,
 vpar_smoothing=.true., vpar_smoothing_coef=0.02,0.016,0.005754
/
""")
    state, config = initialize_from_namelist(path, model=600, neutrals=neutrals)
    assert not config.ignored_keys
    # Isolate the target contribution. Zero vpar leaves only the minimum
    # angle in the heat and particle loads. Excite a nonzero cosine mode.
    state.values[:, 1, 0, 7] = 1e-6
    n = len(state.vertex)
    width = len(state.fields) * state.n_tor
    batches = [(0, np.zeros((n, 16 * width, 16 * width)), np.zeros((n, 16 * width)))]
    raw = np.empty((state.index.max() + 1, width))
    host, b = assembly.assemble(state, batches, diagonal_out=raw, sheath_physics=config.physics)
    device, rhs = device_assembly.assemble(
        state, batches, keep_diagonal=True, sheath_physics=config.physics
    )
    np.testing.assert_array_equal(device.original_diagonal, raw)
    np.testing.assert_array_equal(device.data, host.data)
    np.testing.assert_array_equal(rhs, b)
    nodes = state.index[state.boundary == 1, 0]
    load = b.reshape(-1, len(state.fields), state.n_tor)[nodes]
    if neutrals:
        np.testing.assert_array_equal(load[:, 8], 0.0)
        np.testing.assert_array_equal(host.diagonal().reshape(-1, width)[nodes, -3:], 1e12)
    assert np.all(load[:, 4, 0] < 0)
    assert np.all(load[:, 5, 0] > 0)
    assert np.all(load[:, 7, 0] < 0)
    assert np.all(load[:, 7, 1] < 0)
    assert np.prod(raw[nodes, 18]) < 0


def test_double_null_step_host_device_and_heat_control(tmp_path):
    path = tmp_path / "input"
    path.write_text("""&in1
 xpoint=.true., xcase=3, n_flux=4, n_tht=8, n_open=1, n_private=1, n_leg=3,
 n_tor=1, n_plane=1, nstep=1, tstep=1d-5,
 bc_natural_open=.true., mach_one_bnd_integral=.true., gamma_stangeby=8.
/
""")
    state, config = initialize_from_namelist(path, model=303)
    assert not config.ignored_keys
    p = config.physics
    assert p.sheath.gamma_sheath == pytest.approx(13 / 9)
    assert load_namelist(path, state).physics == p
    result, solve = advance(state, physics=p, batch_size=8, check_linear_residual=True)
    assert solve.linear_residual.relative < 1e-10
    nodes = np.where(state.boundary == 1)[0]
    # Lower inner and outer, upper inner and outer. The field reverses
    # incidence between both branches and between the two divertors.
    for region, sign in (
        (BoundaryRegion.LOWER_INNER_TARGET, -1),
        (BoundaryRegion.LOWER_OUTER_TARGET, 1),
        (BoundaryRegion.UPPER_INNER_TARGET, 1),
        (BoundaryRegion.UPPER_OUTER_TARGET, -1),
    ):
        e, side = np.where(state.boundary_regions == region)
        target = np.intersect1d(state.vertex[e, side], nodes)
        assert len(target) == 1
        assert sign * result.values[target[0], 0, 0, 6] > 0.02
    np.testing.assert_allclose(result.deltas[state.boundary >= 2, 0, 0, 4:], 0, atol=1e-13)
    # Verify the actual weak Mach condition, including cancellation of
    # contributions at shared trace DOFs after the linearized update.
    plan = _get_plan(state, open_targets=True).targets

    def loads(v):
        return _target_system(
            plan, v, state.x, state.vertex, state.size, state.tstep, p, 1, 1, None
        )[1]

    defect = np.zeros(state.index.max() + 1)
    np.add.at(defect, np.asarray(plan.rows), np.asarray(loads(result.values))[:, :, 2])
    assert np.linalg.norm(defect) < 1e-8 * solve.linear_residual.rhs_norm

    control = replace(p, sheath=Sheath(gamma_sheath=1.0))
    baseline, _ = advance(state, physics=control, batch_size=8)
    assert np.all(result.values[nodes, 0, 0, 5] < baseline.values[nodes, 0, 0, 5])
    smooth = replace(p, sheath=Sheath(vpar_smoothing_coef=(0.04, 0.0, 0.0)))
    slower, _ = advance(state, physics=smooth, batch_size=8)
    assert np.all(abs(slower.values[nodes, 0, 0, 6]) < 0.5 * abs(result.values[nodes, 0, 0, 6]))

    host, _ = advance(result, physics=p, batch_size=8, device_assembly=False)
    stepper = prepare_stepper(result, physics=p, batch_size=8)
    values, delta = jax.jit(stepper.step)(result.values, result.deltas)
    np.testing.assert_allclose(delta, host.deltas, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(values, host.values, rtol=1e-7, atol=1e-9)
    with pytest.raises(ValueError, match="prepared sheath"):
        stepper.step(result.values, result.deltas, physics=replace(p, sheath=None))


def test_two_species_input_and_unsupported_combinations(tmp_path):
    path = tmp_path / "input"

    def config(model, options):
        path.write_text(f"""&in1
 xpoint=.true., n_open=1, n_private=1, n_leg=3, bc_natural_open=.true.,
 {options}
/
""")
        return load_namelist(path, model)

    case = config(
        600,
        """with_TiTe=.true., gamma_i_stangeby=3, gamma_e_stangeby=5,
 vpar_smoothing=.true., vpar_smoothing_coef(1)=0.02, min_sheath_angle=0""",
    )
    assert case.physics.sheath.gamma_sheath_i == pytest.approx(2 / 9)
    assert case.physics.sheath.gamma_sheath_e == pytest.approx(8 / 3)
    assert case.physics.sheath.vpar_smoothing_coef == (0.02, 0.0, 0.0)
    assert case.ignored_keys == ("n_leg", "n_open", "n_private")
    for model, options, error in (
        (199, "", "bc_natural_open"),
        (710, "", "bc_natural_open"),
        (303, "mach_one_bnd_integral=.false.", "integral Mach-one"),
        (303, "no_mach1_bc=.true.", "integral Mach-one"),
        (303, "min_sheath_angle=1", "Model 600"),
        (401, "gamma_sheath=4", "temperature layout"),
        (600, "density_reflection=1.2", "density_reflection"),
        (600, "vpar_smoothing=.true., vpar_smoothing_coef=0,0,0", "vpar_smoothing_coef"),
        (600, "gamma_stangeby=8, gamma_sheath=3", "Stangeby"),
        (600, "bcs(1)%mach1=.true.", "bcs"),
        (303, "linear_run=.true.", "axisymmetric"),
    ):
        with pytest.raises(ValueError, match=error):
            config(model, options)
    state = _state()
    physics = ReducedMHD(parallel=ParallelFlow(), sheath=Sheath())
    with pytest.raises(ValueError, match="Newton"):
        prepare_stepper(state, physics=physics, newton=NewtonOptions())
    with pytest.raises(ValueError, match="labeled diverted"):
        _get_plan(replace(state, regions=None, boundary_regions=None), open_targets=True)
