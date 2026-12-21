"""Nodal Mach-one constraints and Model 600 fluid-neutral target fluxes."""

from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from jorex import (
    BoundaryRegion,
    FluidNeutrals,
    ModularTransport,
    ParallelFlow,
    ReducedMHD,
    Restart,
    Sheath,
    TwoTemperature,
    advance,
    initialize_from_namelist,
    load_namelist,
    prepare_stepper,
)
from jorex.solvers import assembly, device_assembly
from jorex.stepping.timestep import _reduced_batches

_DATA = Path(__file__).parent / "data" / "target_recycling"
_TRACE = np.array([0, 1, 4, 5])


def _probe(model, split):
    """Curved first edge of the element used by target_probe.f90."""
    p = ReducedMHD(
        f0=4.0,
        theta=0.6,
        parallel=ParallelFlow(),
        modular=ModularTransport() if model == 600 else None,
        two_temperature=TwoTemperature() if split else None,
        neutrals=FluidNeutrals() if model == 600 else None,
        sheath=Sheath(mach_one_bnd_integral=False),
    )
    values = np.zeros((4, 3, 4, p.n_fields))
    x = np.zeros((4, 4, 2))
    x[:, 0] = [[3.0, -1.0], [3.5, -1.0], [3.55, -0.2], [3.05, -0.2]]
    x[:2, 1] = [[0.5, 0.02], [0.5, -0.02]]
    x[:2, 2] = [0.05, 0.8]
    values[:2, 0, :3, 0] = [[0.1, 0.2, 0.08], [0.16, -0.14, 0.08]]
    values[:2, 0, 1, 1] = [0.013, -0.008]
    values[:2, 0, :2, 4] = [[1.2, 0.1], [1.3, 0.1]]
    values[:2, 0, :2, 5] = [[0.11, 0.01], [0.12, 0.01]]
    values[:2, 0, :2, 6] = [[0.21, 0.06], [0.27, 0.06]]
    if split:
        values[:2, 0, :2, 7] = [[0.2, 0.04], [0.24, 0.04]]
    values[:2, 1, 0, 4] = 0.02
    values[:2, 2, 0, 6] = -0.01
    values[:2, 1, 1, 0] = 0.003
    size = np.ones((1, 4, 4))
    size[0, :, 1] = np.array([1, -1, -1, 1]) / 3
    size[0, :, 2] = np.array([1, 1, -1, -1]) / 3
    size[0, :, 3] = size[0, :, 1] * size[0, :, 2]
    state = Restart(
        values,
        np.zeros_like(values),
        x,
        np.arange(4)[None],
        size,
        np.array([1, 1, 0, 0]),
        np.arange(16).reshape(4, 4),
        index_now=0,
        n_tor=3,
        n_period=1,
        n_plane=4,
        t_now=0.0,
        tstep=0.02,
        model=model,
        neutrals=model == 600,
        boundary_regions=np.array([[BoundaryRegion.LOWER_OUTER_TARGET, 0, 0, 0]]),
    )
    return state, p


def _rows(state, p, field, *, device=False):
    width = p.n_fields * state.n_tor
    nd = 16 * width
    batches = [(0, np.zeros((1, nd, nd)), np.zeros((1, nd)))]
    matrix, rhs = assembly.assemble(state, batches, sheath_physics=p)
    if device:
        other, load = device_assembly.assemble(state, batches, sheath_physics=p)
        np.testing.assert_array_equal(matrix.data, other.data)
        np.testing.assert_array_equal(rhs, load)
    columns = (_TRACE[:, None] * width + np.arange(width)).ravel()
    rows = columns.reshape(4, p.n_fields, 3)[:, field].ravel()
    return np.column_stack((rhs[rows], matrix.toarray()[np.ix_(rows, columns)]))


@pytest.mark.parametrize("model,split", [(303, False), (401, True), (600, False), (600, True)])
def test_fortran_nodal_value_tangent_and_neutral_rows(model, split):
    state, p = _probe(model, split)
    key = str(model) if model != 600 else "split" if split else "shared"
    with np.load(_DATA / "rows.npz") as data:
        reference = data[key].reshape(-1, 12, 1 + p.n_fields * 12)
    for i, coeff in enumerate((None, (0.1, 0.0, 0.0), (0.09, 0.07, 0.004))):
        bc = replace(p.sheath, vpar_smoothing_coef=coeff)
        rows = _rows(state, replace(p, sheath=bc), 6, device=i == 2)
        np.testing.assert_allclose(rows, reference[i], rtol=5e-14)
    if model == 600:
        for i, (reflection, angle) in enumerate(
            ((0.0, 1.0), (0.73, 0.0), (0.73, 1.0), (0.73, 1.0))
        ):
            lines = ((0.018, 3.25, -0.9, 3.6, -1.1),) if i == 3 else ()
            bc = replace(
                p.sheath,
                neutral_reflection=reflection,
                min_sheath_angle=angle,
                neutral_line_sources=lines,
            )
            rows = _rows(state, replace(p, sheath=bc), -1, device=i == 3)
            np.testing.assert_allclose(rows, reference[i + 3], rtol=1e-12, atol=3e-18)


def test_fortran_reversed_target_tangent():
    state, p = _probe(600, False)
    # Same physical plate with both reference coordinates reversed.
    state.vertex[0] = [2, 3, 0, 1]
    state.size[0, :, 1:3] *= -1
    state.boundary_regions[0] = [0, 0, BoundaryRegion.LOWER_OUTER_TARGET, 0]
    with np.load(_DATA / "rows.npz") as data:
        reference = data["reversed"].reshape(3, 12, -1)
    for i, coeff in enumerate((None, (0.1, 0.0, 0.0), (0.09, 0.07, 0.004))):
        bc = replace(p.sheath, vpar_smoothing_coef=coeff)
        rows = _rows(state, replace(p, sheath=bc), 6, device=i == 2)
        np.testing.assert_allclose(rows, reference[i], rtol=5e-14)


@pytest.mark.parametrize("split", [False, True])
def test_double_null_nodal_recycling_steps(tmp_path, split):
    path = tmp_path / "target.input"
    path.write_text(f"""&in1
 xpoint=.true., xcase=3, n_flux=4, n_tht=8, n_open=1, n_private=1, n_leg=3,
 n_tor=1, n_plane=1, nstep=2, tstep=1d-5,
 bc_natural_open=.true., mach_one_bnd_integral=.false.,
 with_neutrals=.true., neutral_reflection=0.73, rhon_0=0.02, rhon_1=0.02,
 with_TiTe={".true." if split else ".false."}
/
""")
    state, cfg = initialize_from_namelist(path, model=600)
    assert not cfg.ignored_keys
    p = cfg.physics
    assert not p.sheath.mach_one_bnd_integral and p.sheath.neutral_reflection == 0.73
    assert load_namelist(path, state).physics == p
    active, solve = advance(state, physics=p, batch_size=8, check_linear_residual=True)
    assert solve.linear_residual.relative < 1e-10
    # A residual dominated by the raw 1e12 penalty can hide substantial
    # temperature errors. Cross-check the full increment with SuperLU
    # after independently normalizing each equation by its largest entry.
    raw, rhs = assembly.assemble(
        state, _reduced_batches(state, p, state.tstep, 8), sheath_physics=p
    )
    scale = 1 / abs(raw.tocsr()).max(axis=1).toarray().ravel()
    direct = spsolve((diags(scale) @ raw).tocsc(), scale * rhs)
    reference = assembly.unpack_increment(state, direct)
    np.testing.assert_allclose(active.deltas[..., 4:], reference[..., 4:], rtol=1e-8, atol=1e-10)
    control = replace(p, sheath=replace(p.sheath, neutral_reflection=0.0))
    off, _ = advance(state, physics=control, batch_size=8)
    # The plate includes the velocity equation at each wall junction.
    # At the four interior nodes the neutral trace is also unconstrained.
    nodes = np.where(state.boundary == 1)[0]
    response = (active.values - off.values)[nodes, 0, 0, -1]
    assert len(nodes) == 4 and np.all(response > 1e-7)
    np.testing.assert_allclose(active.deltas[state.boundary >= 2, 0, 0, -1], 0, atol=1e-13)
    np.testing.assert_allclose(active.deltas[state.boundary == 3, 0, 1, -1], 0, atol=1e-13)
    mach_errors = []
    for region, sign in (
        (BoundaryRegion.LOWER_INNER_TARGET, -1),
        (BoundaryRegion.LOWER_OUTER_TARGET, 1),
        (BoundaryRegion.UPPER_INNER_TARGET, 1),
        (BoundaryRegion.UPPER_OUTER_TARGET, -1),
    ):
        e, side = np.where(state.boundary_regions == region)
        plate = np.unique(np.r_[state.vertex[e, side], state.vertex[e, (side + 1) % 4]])
        psi_grad = np.linalg.solve(state.x[plate, 1:3], state.values[plate, 0, 1:3, 0, None])[
            ..., 0
        ]
        b = np.sqrt(p.f0**2 + np.sum(psi_grad**2, axis=1)) / state.x[plate, 0, 0]
        temp = active.values[plate, 0, 0, 5]
        if split:
            temp = temp + active.values[plate, 0, 0, 7]
        mach = b * active.values[plate, 0, 0, 6] / np.sqrt((5 / 3) * temp)
        mach_errors.extend(abs(mach - sign))
        np.testing.assert_allclose(mach, sign, rtol=0, atol=1e-9)
    host, _ = advance(active, physics=p, batch_size=8, device_assembly=False)
    stepper = prepare_stepper(active, physics=p, batch_size=8)
    values, delta = jax.jit(stepper.step)(active.values, active.deltas)
    np.testing.assert_allclose(values, host.values, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(delta, host.deltas, rtol=1e-7, atol=1e-9)
    print(
        f"split={split} max Mach error {max(mach_errors):.3g}, "
        f"neutral response {response.min():.6g} to {response.max():.6g}, "
        f"max SuperLU difference (rho onward) {abs(active.deltas - reference)[..., 4:].max():.3g}, "
        f"max second-step difference {abs(delta - host.deltas).max():.3g}"
    )
    for bc in (
        replace(p.sheath, neutral_reflection=None),
        replace(p.sheath, mach_one_bnd_integral=True),
    ):
        with pytest.raises(ValueError, match="prepared sheath"):
            stepper.step(active.values, active.deltas, physics=replace(p, sheath=bc))


def test_wall_junction_retains_scalar_penalties_and_mach_one():
    state, p = _probe(600, False)
    p = replace(p, sheath=replace(p.sheath, neutral_reflection=0.73))
    velocity = _rows(state, p, 6)
    returned = _rows(state, p, -1)[:, 0]
    state.boundary[:] = [3, 1, 0, 2]
    state.boundary_regions[0, 3] = BoundaryRegion.INNER_WALL
    np.testing.assert_array_equal(_rows(state, p, 6, device=True), velocity)
    np.testing.assert_array_equal(_rows(state, p, -1)[:, 0], returned)
    assert returned[0] > 0 and returned[3] > 0
    width = p.n_fields * state.n_tor
    batches = [(0, np.zeros((1, 16 * width, 16 * width)), np.zeros((1, 16 * width)))]
    for integral in (False, True):
        physics = replace(p, sheath=replace(p.sheath, mach_one_bnd_integral=integral))
        matrix, _ = assembly.assemble(state, batches, sheath_physics=physics)
        diag = matrix.diagonal().reshape(16, p.n_fields, state.n_tor)
        np.testing.assert_array_equal(diag[0, [4, 5, 7]], 1e12)
        np.testing.assert_array_equal(diag[1, 7], 1e12)
        assert np.all((diag[1, 4:6] == 1e12) == (not integral))
        np.testing.assert_array_equal(diag[4:6, 7], 0.0)


def test_signed_flux_balance_and_independent_reflection():
    state, p = _probe(600, False)
    # A constant plasma streaming along a straight plate. The two endpoint
    # value functions add to unity, so their loads measure total particles.
    state.x[:2, 1, 1] = 0.0
    state.values[:] = 0.0
    state.values[:2, 0, 0, 0] = [0.1, 0.3]
    state.values[:2, 0, 1, 0] = 0.2
    state.values[:2, 0, 0, 4:7] = [1.2, 0.11, 0.21]
    bc = Sheath(neutral_reflection=1.0, min_sheath_angle=1.0)
    p = replace(p, sheath=bc)

    def flux(physics, field):
        return _rows(state, physics, field)[[0, 6], 0].sum()

    incident = state.tstep * state.n_plane * 1.2 * 0.21 * 0.2
    minimum = (
        state.tstep * state.n_plane * 1.2 * np.sqrt(5 / 3 * 0.11) * 3.25 * 0.5 * np.deg2rad(1.0)
    )
    for sign in (1, -1):
        state.values[:2, 0, 0, 6] = sign * 0.21
        plasma = flux(p, 4)
        recycled = flux(p, -1)
        np.testing.assert_allclose(plasma, -minimum, rtol=3e-14)
        np.testing.assert_allclose(recycled, sign * incident + minimum, rtol=3e-14)
        # Plasma divergence already removes sign*incident in the volume.
        assert abs(plasma + recycled - sign * incident) < 1e-17
        partial = replace(p, sheath=replace(bc, density_reflection=0.23, neutral_reflection=0.73))
        np.testing.assert_allclose(flux(partial, 4), sign * 0.23 * incident - minimum, rtol=3e-14)
        np.testing.assert_allclose(flux(partial, -1), 0.73 * recycled, rtol=3e-14)
        state.values[..., 0] *= -1
        np.testing.assert_allclose(flux(p, -1), minimum - sign * incident, rtol=3e-14)
        state.values[..., 0] *= -1


def test_nodal_overwrite_grazing_and_neutral_plan_cache():
    state, p = _probe(600, False)
    # No reversal means both smoothing parameters have no effect.
    state.values[1, 0, 1, 0] = 0.14
    smooth = replace(p, sheath=replace(p.sheath, vpar_smoothing_coef=(0.1, 0.0, 0.0)))
    np.testing.assert_array_equal(_rows(state, p, 6), _rows(state, smooth, 6))
    # At exact tangency the undefined U_b/psi_b correction is dropped.
    state.values[0, 0, 1, 0] = 0.0
    nodal = _rows(state, smooth, 6)
    assert np.isfinite(nodal).all()
    assert nodal[0, 1 + p.n_fields * 3 + 3] == 0.0
    # Seed volume contributions to distinguish overwrite and addition.
    width = p.n_fields * 3
    nd = 16 * width
    batches = [(0, np.full((1, nd, nd), 0.125), np.ones((1, nd)))]
    for reflection in (None, 0.0, 0.6, None):
        params = replace(p, sheath=replace(p.sheath, neutral_reflection=reflection))
        raw = np.empty((16, width))
        matrix, rhs = assembly.assemble(state, batches, diagonal_out=raw, sheath_physics=params)
        device, load = device_assembly.assemble(
            state, batches, keep_diagonal=True, sheath_physics=params
        )
        np.testing.assert_array_equal(matrix.data, device.data)
        np.testing.assert_array_equal(rhs, load)
        np.testing.assert_array_equal(raw, device.original_diagonal)
        np.testing.assert_array_equal(raw[_TRACE, 18:21], 0.125)
        diagonal = matrix.diagonal().reshape(16, width)
        np.testing.assert_array_equal(diagonal[_TRACE, -3:], 1e12 if reflection is None else 0.125)
        np.testing.assert_array_equal(diagonal[_TRACE, 18:21], 1e12)
        np.testing.assert_array_equal(rhs.reshape(16, width)[_TRACE, 19:21], 0.0)
        # The potential column is overwritten even when its coefficient
        # is zero. A magnetic column retains its volume contribution.
        assert matrix.toarray()[18, width + 3] == 0.0
        assert matrix.toarray()[18, 0] == 0.125
    scaled, rhs_scaled = assembly.assemble(state, batches, sheath_physics=p, scale_nodal=True)
    device, load = device_assembly.assemble(state, batches, sheath_physics=p, scale_nodal=True)
    np.testing.assert_array_equal(scaled.data, device.data)
    np.testing.assert_array_equal(rhs_scaled, load)
    scale = np.ones((16, width))
    scale[_TRACE, 18:21] = 1e-12
    np.testing.assert_array_equal(scaled.toarray(), scale.reshape(-1, 1) * matrix.toarray())
    np.testing.assert_array_equal(rhs_scaled, scale.ravel() * rhs)


def test_namelist_defaults_and_neutral_inputs(tmp_path):
    path = tmp_path / "input"

    def read(options, model=600):
        path.write_text(f"""&in1
 xpoint=.true., n_open=1, n_private=1, n_leg=3,
 {options}
/
""")
        return load_namelist(path, model)

    base = "with_neutrals=.true."
    assert read(base).physics.sheath is None
    opened = base + ",bc_natural_open=.true."
    assert read(opened).physics.sheath == Sheath()
    inputs = read(
        opened
        + """,neutral_reflection=.83,
 neutral_line_source(2)=.1,neutral_line_r_start(2)=8,neutral_line_z_start(2)=-1,
 neutral_line_r_end(2)=10,neutral_line_z_end(2)=-2"""
    )
    assert inputs.ignored_keys == ("n_leg", "n_open", "n_private")
    assert inputs.physics.sheath == Sheath(
        neutral_reflection=0.83, neutral_line_sources=((0.1, 8.0, -1.0, 10.0, -2.0),)
    )
    for model in (303, 401, 600):
        with pytest.raises(ValueError, match="fluid neutrals"):
            read("bc_natural_open=.true.,neutral_reflection=.2", model)
    with pytest.raises(ValueError, match="bc_natural_open"):
        read(base + ",neutral_reflection=.2")
    with pytest.raises(ValueError, match="neutral_reflection"):
        read(opened + ",neutral_reflection=1.1")
    with pytest.raises(ValueError, match="neutral_line_source"):
        read(opened + ",neutral_line_source(11)=.2")
    with pytest.raises(TypeError, match="mach_one_bnd_integral"):
        read(opened + ",mach_one_bnd_integral=1")
