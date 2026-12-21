"""Piecewise cubic Model 199 vacuum traces and one-rank JOREK evolution."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from data.diverted_wall.capture import initial, response_file

from jorex import (
    BoundaryRegion,
    ReducedMHD,
    diverted_equilibrium,
    harmonic_energies,
    initial_state,
    rectangular_mesh,
    volume_integrals,
)
from jorex.io.starwall import _boundary, read_starwall, write_starwall_boundary
from jorex.stepping.vacuum import FreeBoundary, _interface, _vacuum_geometry

REFERENCE = Path(__file__).parent / "data/diverted_wall/reference.npz"


@pytest.fixture(scope="module")
def plasma():
    return initial()


@pytest.fixture(scope="module")
def drive(tmp_path_factory):
    file = tmp_path_factory.mktemp("diverted") / "starwall-response.dat"
    file.write_bytes(response_file())
    times = np.array([0, 0.0025, 0.015, 0.0175, 0.025])
    first = 120000 + 80000 * np.clip(times / 0.015, 0, 1)
    second = -50000 - 60000 * np.clip((times - 0.0025) / 0.015, 0, 1)
    return FreeBoundary(
        read_starwall(file), times, np.column_stack((first, second)), wall_resistivity_fact=1e4
    )


def test_double_null_export_and_corner_frames(plasma, drive, tmp_path):
    assert drive.response.n_bnd == 36
    assert drive.response.n_bnd_nodes == 44
    path = tmp_path / "boundary.txt"
    write_starwall_boundary(path, plasma)
    with np.load(REFERENCE) as ref:
        np.testing.assert_array_equal(np.fromstring(path.read_text(), sep=" "), ref["ramp_surface"])

    nodes, directions, ends, _ = _boundary(plasma)
    assert np.count_nonzero(ends[:, 1] != np.roll(ends[:, 0], -1)) == 8
    np.testing.assert_array_equal(nodes[ends[:, 1]], np.roll(nodes[ends[:, 0]], -1))
    for node in np.flatnonzero(plasma.boundary == 3):
        assert sorted(directions[nodes == node, 1]) == [1, 2]
    # The constant value on each horizontal target integrates to its
    # physical length. Corner copies on adjacent curved segments stay out.
    (_, slots, dof), mass = _interface(plasma, drive.response)
    assert np.linalg.eigvalsh(mass.toarray()).min() > 0
    target = np.repeat(directions[:, 1] == 1, 6) & (dof == 0) & (slots == 0)
    corners = plasma.x[plasma.boundary == 3, 0]
    length = sum(
        np.diff(np.sort(corners[corners[:, 1] == z, 0]))[::2].sum() for z in (-1.875, 1.875)
    )
    assert target @ mass @ target == pytest.approx(plasma.n_plane * length, rel=1e-12)


@pytest.mark.parametrize("xcase", [1, 2])
def test_single_null_traversal_and_signed_tangents(xcase):
    eq = diverted_equilibrium(6, 16, 2, 2, 4, xcase=xcase, n_wall=1)
    state = initial_state(eq, tstep=0.005, n_tor=1, n_plane=1, seeds={})
    nodes, directions, ends, sizes = _boundary(state)
    assert (len(ends), len(nodes)) == (38, 42)
    assert np.count_nonzero(state.boundary == 3) == 4
    np.testing.assert_array_equal(nodes[ends[:, 1]], np.roll(nodes[ends[:, 0]], -1))
    # Both signed offsets point into the segment in physical coordinates.
    xy = state.x[nodes[:, None], directions][ends]
    chord = xy[:, 1, 0] - xy[:, 0, 0]
    offset = xy[:, :, 1] * sizes[:, :, 1, None]
    assert np.all(np.einsum("ei,evi->ev", chord, offset) * [1, -1] > 0)
    assert _vacuum_geometry(state)[:2] == pytest.approx((-0.1, 0.0))


def test_single_null_pf_reversal_with_fixed_polar_axis(drive):
    eq = diverted_equilibrium(4, 8, 1, 1, 3, xcase=1, n_wall=1, fix_axis_nodes=True)
    plasma = initial_state(eq, tstep=0.005, n_tor=1, n_plane=1, seeds={})
    nodes, _, ends, _ = _boundary(plasma)
    # Use a smaller synthetic mean-only response for this linearity check.
    sr = drive.response
    keep = np.arange(len(sr.ee)).reshape(-1, 3, 2)[: len(nodes), 0].ravel()
    response = replace(
        sr,
        n_bnd=len(ends),
        i_tor=(1,),
        ye=sr.ye[:, keep],
        ey=sr.ey[keep],
        ee=sr.ee[np.ix_(keep, keep)],
    )
    physics = ReducedMHD(
        fix_axis_nodes=True, eta_t_dependent=False, visco_t_dependent=False, keep_current=False
    )
    trace, _ = _interface(plasma, response)

    def run(sign):
        coupling = replace(drive, response=response, pf_currents=sign * drive.pf_currents)
        one = coupling.advance(coupling.initialize(plasma), physics=physics)
        two = coupling.advance(one, physics=physics)
        return one.plasma.deltas[trace][..., [0, 2]], two.wall_curr

    # The first implicit solve and the subsequent staggered wall update
    # are affine in the source, even with nonzero plasma induction.
    for on, off, reverse in zip(run(1), run(0), run(-1), strict=True):
        assert np.linalg.norm(on - off) > 1e-3
        np.testing.assert_allclose(on - off, off - reverse, atol=1e-8, rtol=1e-8)


def test_separate_contours_and_reversed_side():
    # Remove one square from a Cartesian grid to obtain an inner contour.
    grid = rectangular_mesh(6, 6, 7, 12, -2.5, 2.5)
    mask = grid.boundary.copy()
    mask[grid.vertex[12]] = 3
    keep = np.arange(len(grid.vertex)) != 12
    mesh = replace(grid, vertex=grid.vertex[keep], size=grid.size[keep], boundary=mask)
    vertices, sizes = mesh.vertex.copy(), mesh.size.copy()
    # The second exterior edge now runs against the traversal.
    vertices[1] = vertices[1, [1, 0, 3, 2]]
    sizes[1] = sizes[1, [1, 0, 3, 2]]
    reversed_mesh = replace(mesh, vertex=vertices, size=sizes)

    def surface(grid):
        nodes, directions, ends, size = _boundary(grid)
        assert (len(ends), len(nodes)) == (24, 32)
        for contour in (ends[:20], ends[20:]):
            np.testing.assert_array_equal(nodes[contour[:, 1]], np.roll(nodes[contour[:, 0]], -1))
        return grid.x[nodes[:, None], directions][ends] * size[..., None]

    np.testing.assert_array_equal(surface(mesh), surface(reversed_mesh))


def test_invalid_interface(plasma, drive):
    # A response with the correct edge count but missing all corner copies.
    sr = drive.response
    n = 2 * sr.n_bnd * len(sr.i_tor)
    wrong = replace(sr, ee=sr.ee[:n, :n], ey=sr.ey[:n], ye=sr.ye[:, :n])
    with pytest.raises(ValueError, match="corners"):
        _interface(plasma, wrong)
    with pytest.raises(ValueError, match="region labels"):
        drive.initialize(replace(plasma, regions=None, boundary_regions=None))
    labels = plasma.boundary_regions.copy()
    labels[labels == BoundaryRegion.LOWER_DOME] = 0
    with pytest.raises(ValueError, match="regions"):
        drive.initialize(replace(plasma, boundary_regions=labels))
    mask = plasma.boundary.copy()
    mask[np.flatnonzero(mask == 3)[0]] = 1
    with pytest.raises(ValueError, match="regions|closed"):
        drive.initialize(replace(plasma, boundary=mask))


def test_contact_flux_and_private_domes(plasma, drive):
    state = drive.initialize(plasma)
    assert plasma.values[plasma.boundary != 0, 0, 0, 0].min() < -0.007
    assert state.fluxes() == pytest.approx((-0.1, 0.0))
    # Put a quadratic minimum strictly inside an outboard wall segment.
    # Its end values remain above both saddles. The dome flux is lower.
    values = plasma.values.copy()
    cell, side = np.argwhere(plasma.boundary_regions == BoundaryRegion.OUTER_WALL)[0]
    corners = np.array([side, (side + 1) % 4])
    nodes = plasma.vertex[cell, corners]
    direction = 1 + side % 2
    values[nodes, 0, 0, 0] = 0.002
    values[nodes, 0, direction, 0] = -0.008 / plasma.size[cell, corners, direction]
    shifted = replace(plasma, values=values)
    axis, bound, saddles = _vacuum_geometry(shifted)
    assert (axis, bound) == pytest.approx((-0.1, -0.004))
    np.testing.assert_allclose(saddles[:, 0], 0.1 / 0.096)
    assert replace(state, plasma=shifted).fluxes() == (axis, bound)


def test_signed_pf_ramp_against_jorek_and_steady_control(plasma, drive):
    physics = ReducedMHD(
        theta=1.0,
        zeta=0.5,
        eta_t_dependent=False,
        visco_t_dependent=False,
        keep_current=False,
        heat=1e-4,
        heat_center=0.95,
        heat_width=0.1,
    )
    trace, _ = _interface(plasma, drive.response)
    steady = replace(drive, pf_currents=np.tile(drive.pf_currents[0], (5, 1)))
    start = drive.initialize(plasma)
    first = drive.advance(start, physics=physics)

    def magnetic(state):
        return state.values[trace][..., [0, 2]].reshape(-1, 3, 2, 2)

    def run(coupling, ref):
        state = start
        for step, dt in enumerate((0.005, 0.005, 0.0075, 0.0075)):
            old = state.plasma
            np.testing.assert_allclose(coupling.currents_at(old.t_now), ref["I_coils"][step])
            np.testing.assert_allclose(
                state.fluxes(),
                [ref["psi_axis_t"][step], ref["psi_bnd_t"][step]],
                rtol=0,
                atol=2e-13,
            )
            state = first if step == 0 else coupling.advance(state, physics=physics, tstep=dt)
            new = state.plasma
            assert new.index_now == step + 1 and new.t_now == ref["xtime"][step]
            for key in ("wall_curr", "dwall_curr", "old_dpsibnd_vec"):
                np.testing.assert_allclose(
                    getattr(state, key), ref[key][step], atol=1e-12, rtol=1e-8
                )
            np.testing.assert_allclose(
                coupling.response.wall_to_pf @ state.wall_curr,
                ref["pf_coil_curr"][:, step],
                atol=1e-12,
            )
            # Compare signed changes separately for each field, Fourier slot and tangent.
            error = np.linalg.norm(magnetic(new) - ref["trace"][step], axis=0)
            change = np.linalg.norm(ref["trace"][step] - magnetic(plasma), axis=0)
            assert np.all(error < 1e-7 * change)
            assert np.max(abs(new.deltas[trace][..., [1, 3, 4, 5]])) < 1e-10
            totals = volume_integrals(new, f0=physics.f0, flux_state=old)
            for key in ("Ip_tot_t", "Wmag_tot_t"):
                assert totals[key] == pytest.approx(ref[key][step], rel=1e-8)
            if step:
                assert ref["psi_xpoint_t"][1, step] < ref["psi_xpoint_t"][0, step]
                assert totals["Z_bnd_t"] == pytest.approx(ref["Z_bnd_t"][step], abs=1e-7)
            np.testing.assert_allclose(
                harmonic_energies(new),
                ref["energies"][step],
                rtol=1e-6,
                atol=1e-23,
            )
        error = np.linalg.norm(new.values[:, 0] - ref["mean"], axis=(0, 1))
        change = np.linalg.norm(ref["mean"] - plasma.values[:, 0], axis=(0, 1))
        assert np.all(error < 1e-6 * change)
        return state

    with np.load(REFERENCE) as ref:
        ramp = run(drive, {k[5:]: ref[k] for k in ref if k.startswith("ramp_")})
        control = run(steady, {k[7:]: ref[k] for k in ref if k.startswith("steady_")})
        expected = ref["ramp_trace"][-1] - ref["steady_trace"][-1]
        measured = magnetic(ramp.plasma) - magnetic(control.plasma)
        assert np.linalg.norm(ramp.wall_curr - control.wall_curr) > 0.05
        assert np.linalg.norm(expected[:, 1:, 0, 0]) > 1e-7
        assert np.all(
            np.linalg.norm(measured - expected, axis=0) < 1e-7 * np.linalg.norm(expected, axis=0)
        )
