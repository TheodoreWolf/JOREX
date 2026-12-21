"""Grid-only inputs and tabulated poloidal flux boundaries."""

import sys
from dataclasses import replace

import numpy as np
import pytest

from jorex import fixed_boundary_fluxes, initialize_from_namelist, load_restart, polar_mesh
from jorex.cli import main


def _points():
    angle = np.linspace(0, 2 * np.pi, 65)
    return np.column_stack((10 + np.cos(angle), 0.2 + 1.1 * np.sin(angle)))


def _input(tmp_path, points, psi=0.0, *, external=False):
    path = tmp_path / "grid.input"
    table = np.column_stack((points, np.broadcast_to(psi, len(points))))
    if external:
        np.savetxt(tmp_path / "surface.dat", table, delimiter=",", fmt="%.17e")
        boundary = "R_Z_psi_bnd_file = 'surface.dat'"
    else:
        names = ("R_boundary", "Z_boundary", "psi_boundary")
        boundary = "\n".join(
            f"{key}=" + ", ".join(map(str, row)) for key, row in zip(names, table.T, strict=True)
        )
    path.write_text(
        f"""&in1
        restart=.false. nstep=0 tstep=0.125
        n_radial=7 n_pol=16 R_geo=10.0 Z_geo=0.2
        T_0=1.d-6 T_1=1.d-6 rho_0=1. rho_1=1. FF_0=1. FF_1=1.
        n_boundary={len(points)}
        {boundary}
        /
        """
    )
    return path


def test_grid_only_cli_and_boundary_gauge(tmp_path, monkeypatch):
    points = _points()
    path = _input(tmp_path, points[::-1], 0.25, external=True)
    output = tmp_path / "grid.h5"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "jorex",
            "--namelist",
            str(path),
            "--equilibrium-only",
            "--modes",
            "0",
            "1",
            "3",
            "--output",
            str(output),
        ],
    )
    main()
    state = load_restart(output)
    assert state.index_now == 0 and state.tstep == 0.125
    assert state.mode_numbers == (0, 1, 3) and state.n_plane == 12
    ref, config = initialize_from_namelist(_input(tmp_path, points[:-1]), modes=(0, 1, 3))
    assert config.steps == 0
    assert not set(config.ignored_keys).intersection(
        {"n_boundary", "r_boundary", "z_boundary", "psi_boundary"}
    )
    np.testing.assert_allclose(state.x, ref.x, atol=1e-12)
    r, z = state.x[state.boundary != 0, 0].T
    np.testing.assert_allclose((r - 10) ** 2 + ((z - 0.2) / 1.1) ** 2, 1, atol=1e-6, rtol=0)
    np.testing.assert_allclose(
        fixed_boundary_fluxes(state), np.array(fixed_boundary_fluxes(ref)) + 0.25, atol=1e-10
    )
    expected = ref.values.copy()
    expected[:, 0, 0, 0] += 0.25
    np.testing.assert_allclose(state.values, expected, atol=1e-10)


def test_reject_unsupported_contours(tmp_path):
    points = _points()
    path = _input(tmp_path, points, points[:, 1])
    path.write_text(path.read_text().replace("n_radial=7", "n_radial=7 n_flux=7 n_tht=16"))
    with pytest.raises(ValueError, match="constant psi_boundary"):
        initialize_from_namelist(path)
    mismatch = points[:, 1].copy()
    mismatch[-1] += 1e-4
    with pytest.raises(ValueError, match="repeated closing point"):
        initialize_from_namelist(_input(tmp_path, points, mismatch))
    with pytest.raises(ValueError, match="star-shaped"):
        polar_mesh(5, 16, 11.5, 0, contour=points)
    with pytest.raises(ValueError, match="star-shaped"):
        polar_mesh(5, 16, 10, 0, contour=points[np.roll(np.arange(len(points)), 1) // 2])

    # Tiny floating-point jitter in an exported isoflux contour is tolerated.
    jitter = 0.25 + np.linspace(-1e-15, 1e-15, len(points))
    state, _ = initialize_from_namelist(_input(tmp_path, points, jitter, external=True))
    np.testing.assert_allclose(fixed_boundary_fluxes(state)[1], 0.25, atol=1e-12)

    # Inline boundary arrays without n_boundary are processed rather than silently ignored.
    text = _input(tmp_path, points[:-1]).read_text().replace(f"n_boundary={len(points) - 1}", "")
    no_count = tmp_path / "no_count.input"
    no_count.write_text(text)
    inline, cfg = initialize_from_namelist(no_count)
    assert cfg.ignored_keys == ()
    assert inline.x.shape[0] > 0

    incomplete = tmp_path / "incomplete.input"
    incomplete.write_text(
        "&in1 nstep=0 n_radial=5 n_pol=12 R_geo=10.0 R_boundary=11.,10.,9.,10. /\n"
    )
    with pytest.raises(ValueError, match="Missing z_boundary"):
        initialize_from_namelist(incomplete)

    # Analytic shaping conflicts with a tabulated contour just as in polar_mesh.
    shaped = tmp_path / "shaped.input"
    shaped.write_text(
        _input(tmp_path, points, external=True)
        .read_text()
        .replace("Z_geo=0.2", "Z_geo=0.2 ellip=1.5")
    )
    with pytest.raises(ValueError, match="either a contour or analytic"):
        initialize_from_namelist(shaped)
    with_amin = tmp_path / "amin.input"
    with_amin.write_text(
        _input(tmp_path, points, external=True)
        .read_text()
        .replace("Z_geo=0.2", "Z_geo=0.2 amin=1.0")
    )
    with pytest.raises(ValueError, match="either a contour or analytic"):
        initialize_from_namelist(with_amin)


def test_tagged_boundary_load_and_checkpoint_labels(tmp_path):
    import h5py
    import jax.numpy as jnp

    from jorex import (
        RMP,
        JorekHistory,
        bootstrap_surfaces,
        boundary_nodes,
        compare_step,
        diverted_equilibrium,
        initial_state,
        write_checkpoint,
    )

    eq = diverted_equilibrium(6, 16, 2, 2, 4, xcase=3, n_wall=1)
    state = initial_state(eq, tstep=1e-4, modes=(0, 1, 3), seeds={})
    path = tmp_path / "tagged.h5"
    write_checkpoint(path, state)
    loaded = load_restart(path)
    compare_step(loaded, state, atol=0)
    with pytest.raises(ValueError, match="private flux"):
        bootstrap_surfaces(loaded, f0=eq.profiles.f0)
    with pytest.raises(ValueError, match="compact"):
        JorekHistory(replace(state, modes=None))

    # A constant perturbation of the n=3 value on every physical boundary.
    nodes = boundary_nodes(loaded)
    np.testing.assert_array_equal(np.sort(nodes), np.flatnonzero(state.boundary))
    table = np.tile([1e-6, 0, 0], (len(nodes), 1))
    load = RMP(table, -table, first_mode=2, ramp="linear", ramp_up_time=1).prepare(loaded)
    shape = (int(state.index.max()) + 1, len(state.fields), state.n_tor)
    delta = load.apply(jnp.zeros(np.prod(shape)), state.values, 0.0, 1.0)
    expected = np.zeros(shape)
    expected[state.index[nodes, 0], 0, 3:] = [1e6, -1e6]
    np.testing.assert_array_equal(delta.reshape(shape), expected)

    with h5py.File(path, "r+") as f:
        f["jorex_boundary_regions"][0, 0] = 99
    with pytest.raises(ValueError, match="BoundaryRegion"):
        load_restart(path)


def test_varying_polar_flux_both_windings_and_gauge(tmp_path):
    points = _points()
    psi = 0.004 * np.sin(np.linspace(0, 2 * np.pi, len(points)) + 0.24)
    state, _ = initialize_from_namelist(_input(tmp_path, points, psi), seeds={})
    shifted, _ = initialize_from_namelist(
        _input(tmp_path, points[::-1], psi[::-1] + 0.25, external=True), seeds={}
    )
    expected = state.values.copy()
    expected[:, 0, 0, 0] += 0.25
    np.testing.assert_allclose(shifted.values, expected, atol=1e-10)
    wall = state.values[state.boundary != 0, 0, 0, 0]
    # The minimum lies between the sampled vertices.
    axis, contact = fixed_boundary_fluxes(state)
    assert axis < contact < wall.min() - 1e-5
    np.testing.assert_allclose(contact, -0.004, atol=1e-6)


def test_vertical_vacuum_field_superposes_at_constant_current(tmp_path):
    path = tmp_path / "input"
    path.write_text("""&in1
        n_R=7 n_Z=6 R_begin=9. R_end=11. Z_begin=-1. Z_end=1.
        FF_0=1. FF_1=1. T_0=1.e-6 T_1=1.e-6 rho_0=1. rho_1=1.
        n_tor=1 n_plane=1 nstep=0
        /
    """)
    base, _ = initialize_from_namelist(path)
    a = 2.0e-4
    path.write_text(path.read_text().replace("nstep=0", f"nstep=0 rect_grid_vac_psi={a}"))
    state, cfg = initialize_from_namelist(path)
    assert "rect_grid_vac_psi" not in cfg.ignored_keys
    # Delta* (a R^2) = 0. A bicubic Cartesian basis represents it exactly.
    r = state.x[:, 0, 0]
    delta = state.values[:, 0, :, 0] - base.values[:, 0, :, 0]
    expected = np.stack([a * r**2, 2 * a * r, np.zeros_like(r), np.zeros_like(r)], axis=-1)
    np.testing.assert_allclose(delta, expected, atol=1e-11)
    np.testing.assert_allclose(fixed_boundary_fluxes(state)[1], a * 9**2, atol=1e-12)
