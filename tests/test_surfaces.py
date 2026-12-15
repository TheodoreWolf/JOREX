"""Safety factors and flux-surface profiles on analytic and JOREK fields."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex import (
    Restart,
    flux_surfaces,
    load_namelist,
    load_restart,
    rectangular_mesh,
    sample_fields,
    trace_field_lines,
    write_field_lines,
)

DATA = Path(__file__).parent / "data/trajectories"


def _quadratic():
    mesh = rectangular_mesh(7, 7, 2.0, 4.0, -1.0, 1.0)
    values = np.zeros((len(mesh.x), 1, 4, 6))
    r, z = mesh.x[:, 0].T
    values[:, 0, 0, 0] = (r - 3.0) ** 2 + z**2 + 2.4
    values[:, 0, 1, 0] = 2.0 * (r - 3.0)
    values[:, 0, 2, 0] = 2.0 * z
    values[:, 0, :, 4] = mesh.x[..., 0]
    return Restart(
        values,
        np.zeros_like(values),
        mesh.x,
        mesh.vertex,
        mesh.size,
        mesh.boundary,
        mesh.index,
        index_now=0,
        t_now=0.0,
        tstep=1.0,
        n_tor=1,
        n_plane=1,
        n_period=1,
    )


def test_signed_q_and_flux_average():
    state = _quadratic()
    levels = np.array([0.01, 0.6, 0.9])
    surfaces = flux_surfaces(state, levels, f0=-10.0, n_theta=64)
    # psi = a² + const on circles of minor radius a, so dl/|grad psi| = dtheta/2.
    np.testing.assert_allclose(surfaces.q, 5 / np.sqrt(9.0 - levels), rtol=1.0e-10)
    np.testing.assert_allclose(surfaces.dvolume_dpsi, 6 * np.pi**2, rtol=1.0e-10)
    np.testing.assert_allclose(surfaces.average("rho"), 3.0 + levels / 6.0, rtol=1.0e-10)
    np.testing.assert_allclose(
        surfaces.average("rho", straight_field_line=True), np.sqrt(9.0 - levels), rtol=1.0e-10
    )
    np.testing.assert_allclose(surfaces.average(surfaces.z), 0.0, atol=1.0e-11)
    np.testing.assert_allclose(surfaces.average("psi"), levels + 2.4, atol=1.0e-11)
    with pytest.raises(ValueError, match="sample"):
        surfaces.average([1.0, 2.0])


def test_full_field_q_includes_toroidal_curl():
    state = _quadratic()
    coeff = np.zeros((len(state.x), 1, 4, 8))
    coeff[..., 0] = state.values[..., 0]
    coeff[:, 0, :, 2] = state.x[..., 0] * 0.05
    f = np.zeros((len(state.x), 4))
    f[:, 0] = 10.0
    full = replace(state, model=710, values=coeff, deltas=0 * coeff, fprof_eq=f)
    profile = flux_surfaces(full, 0.25, n_theta=64)
    np.testing.assert_allclose(profile.q, -5 / np.sqrt(9.0 - 0.25) - 0.025, rtol=1.0e-11)
    # F = 10 + 0.05 R varies around this circle. The straight-field-line
    # angle weights are proportional to 10/R + 0.05.
    np.testing.assert_allclose(
        profile.average(profile.r, straight_field_line=True),
        (10 + 0.05 * 3) / (10 / np.sqrt(9 - 0.25) + 0.05),
        rtol=1.0e-11,
    )
    with pytest.raises(ValueError, match="Fprof_eq"):
        flux_surfaces(full, 0.25, f0=10.0)


def test_reject_invalid_surface():
    s = _quadratic()
    for level in ([0], [1], [], [0.1, np.nan], [[-0.1, 0.1]]):
        with pytest.raises(ValueError, match="normalized flux"):
            flux_surfaces(s, level, f0=10.0)
    with pytest.raises(ValueError, match="f0"):
        flux_surfaces(s, 0.25)
    with pytest.raises(ValueError, match="nonvanishing"):
        flux_surfaces(s, 0.25, f0=0.0).average("rho", straight_field_line=True)
    with pytest.raises(ValueError, match="finite f0"):
        flux_surfaces(s, 0.25, f0=[1.0])
    with pytest.raises(ValueError, match="n_theta"):
        flux_surfaces(s, 0.25, f0=10.0, n_theta=4)


@pytest.mark.parametrize(
    ("folder", "start"),
    [
        ("wave_303", "wave_303"),
        ("exchange_401", "exchange_401"),
        ("tear_long", "tearing_199"),
        ("kink_long", "linear_710"),
        ("nonlinear_710", "nonlinear_710"),
        ("rectangle_199", "rectangle_199"),
        ("square_polar_199", "square_polar_199"),
        ("shaped_199", "shaped_199"),
    ],
)
def test_surface_profiles_against_jorek(folder, start):
    d = DATA / folder
    initial = load_restart(DATA / start / "initial.h5")
    config = load_namelist(d / "input", initial)
    with np.load(d / "reference.npz") as ref:
        values = ref["final_values"] if "final_values" in ref else ref["values"][-1]
        state = replace(
            initial,
            values=values,
            t_now=ref["times"][-1],
            index_now=initial.index_now + len(ref["times"]),
        )
    with np.load(d / "surfaces.npz") as surfaces:
        assert int(surfaces["step"]) == state.index_now
        levels = np.concatenate((surfaces["q_levels"], surfaces["levels"]))
        result = flux_surfaces(state, levels, f0=None if state.model == 710 else config.physics.f0)
        n = len(surfaces["q"])
        if folder == "rectangle_199":
            # The last JOREK cubic contour misses the level near corners.
            # Check it against the toroidal flux derivative below.
            np.testing.assert_allclose(result.q[: n - 1], surfaces["q"][:-1], rtol=1.0e-3)
            np.testing.assert_allclose(result.q[n - 1], surfaces["q"][-1], rtol=0.03)
        else:
            np.testing.assert_allclose(result.q[:n], surfaces["q"], rtol=1.0e-4)
        names = ("rho", "Ti", "Te") if state.model == 401 else ("rho", "T")
        for name in names:
            curve = result.average(name, straight_field_line=True)[n:]
            assert np.linalg.norm(curve - surfaces[name]) < 2.0e-5 * np.linalg.norm(surfaces[name])


def test_rectangular_edge_safety_factor_by_toroidal_flux():
    folder = DATA / "rectangle_199"
    s = load_restart(folder / "initial.h5")
    with np.load(folder / "reference.npz") as ref:
        s = replace(s, values=ref["final_values"])
    n = 256
    h = 1.0e-5
    curves = flux_surfaces(s, [0.98, 0.98 - h, 0.98 + h], f0=10.0, n_theta=n)
    # Green's theorem gives Phi_t = F0 * integral(log R dZ). Differentiate
    # the enclosed flux independently of the local gradients in q.
    k = 2j * np.pi * np.fft.fftfreq(n, d=2 * np.pi / n)
    dz = np.fft.ifft(k * np.fft.fft(curves.z)).real
    toroidal = 10.0 * np.mean(np.log(curves.r) * dz, axis=1)
    flux = curves.fields["psi"].mean(axis=1)
    np.testing.assert_allclose(
        curves.q[0], -(toroidal[2] - toroidal[1]) / (flux[2] - flux[1]), rtol=1.0e-7
    )


def test_bootstrap_moments_of_circular_surfaces():
    from jorex import Bootstrap, bootstrap_surfaces

    t = bootstrap_surfaces(_quadratic(), f0=-10.0, options=Bootstrap(cutoff=0.97))
    np.testing.assert_allclose(t.q[1:], 5 / np.sqrt(9.0 - t.psi_n[1:]), rtol=1.0e-10)
    np.testing.assert_allclose(t.mean_field[1:], np.sqrt(100.0 + 4 * t.psi_n[1:]) / 3, rtol=1.0e-10)
    assert float(t.minor_radius) == pytest.approx(1.0)
    # Independent high-resolution angle and pitch quadrature at one radius.
    a = np.sqrt(float(t.psi_n[17]))
    r = 3.0 + a * np.cos(np.linspace(0.0, 2 * np.pi, 2048, endpoint=False))
    ratio = (3.0 - a) / r
    nodes, weights = np.polynomial.legendre.leggauss(128)
    x = (1.0 + nodes) / 2.0
    pitch = 1.0 - x * x
    integral = np.sum(
        x * weights * pitch / np.average(np.sqrt(1.0 - pitch[:, None] * ratio), axis=1, weights=r)
    )
    expected = 1.0 - 0.75 * np.average(ratio**2, weights=r) * integral
    assert float(t.trapped_fraction[17]) == pytest.approx(expected, rel=1.0e-5)


def test_trace_circle_both_directions():
    # R = 3 + a cos(theta), Z = a sin(theta).  dtheta/dphi = -2 R / F0.
    # Set q = 1 so one period returns to the seed. Its arc length is
    # pi sqrt(F0^2+4a^2) = 6 pi.
    state = _quadratic()
    a = 0.6
    f0 = -2 * np.sqrt(9 - a**2)
    launch = [3 + a, 0.0, 0.73]
    lines = trace_field_lines(state, launch, periods=2, samples_per_period=16, f0=f0)
    np.testing.assert_allclose(lines.poincare[0], [launch[:2]] * 2, atol=2.0e-9)
    np.testing.assert_allclose(np.hypot(lines.r - 3, lines.z), a, atol=2.0e-9, rtol=0.0)
    np.testing.assert_allclose(lines.length, 12 * np.pi, rtol=1.0e-10)
    assert lines.z[0, 1] > 0
    reverse = trace_field_lines(
        state, lines.end, f0=f0, periods=2, direction=-1, samples_per_period=16
    )
    for name in ("r", "z", "phi"):
        np.testing.assert_allclose(
            getattr(lines, name)[:, ::-1], getattr(reverse, name), atol=3.0e-9
        )
    np.testing.assert_allclose(reverse.length, lines.length, rtol=1.0e-10)
    assert not reverse.hit_wall[0]


def test_trace_limiter_hit_and_vtk(tmp_path):
    state = _quadratic()
    # psi = R, B = (0,-1,2)/R. Include a seed exactly on a mesh edge.
    state.values[..., 0] = state.x[:, None, :, 0]
    seeds = [[3.0, 0.11, 0.2], [3.16, 0.11, 0.2]]
    for sign in (1, -1):
        lines = trace_field_lines(state, seeds, f0=2.0, direction=sign, samples_per_period=18)
        distance = 1 + 0.11 * sign
        np.testing.assert_allclose(lines.end[:, 0], [3.0, 3.16], atol=1.0e-12)
        np.testing.assert_allclose(lines.end[:, 1], -sign, atol=1.0e-12)
        np.testing.assert_allclose(
            lines.end[:, 2], 0.2 + sign * 2 * distance / lines.end[:, 0], atol=1.0e-12
        )
        np.testing.assert_allclose(lines.length, np.sqrt(5) * distance, rtol=1.0e-12)
        assert np.all(lines.hit_wall)
        assert np.isnan(lines.poincare).all()
        path = tmp_path / f"wall-{sign}.vtk"
        write_field_lines(path, lines)
        data = path.read_bytes()
        marker = b"SCALARS length double\nLOOKUP_TABLE default\n"
        np.testing.assert_allclose(
            np.frombuffer(data, dtype=">f8", offset=data.index(marker) + len(marker), count=2),
            lines.length,
        )
        assert b"CELL_DATA 2\n" in data
    sample = sample_fields(state, seeds, f0=2.0)
    assert np.isnan(sample.psi_n).all()
    np.testing.assert_allclose(
        sample.magnetic * sample.rz[:, :1], [[0.0, -1.0, 2.0]] * 2, atol=1.0e-13
    )


def test_toroidal_vector_potential_phase_and_zero_field():
    state = _quadratic()
    coeff = np.zeros((len(state.x), 3, 4, 8))
    coeff[:, 0, :, 0] = state.values[:, 0, :, 0]
    coeff[:, 1, 0, 1] = 0.05
    coeff[:, 2, 0, 2] = 0.02
    profile = np.zeros((len(state.x), 4))
    profile[:, 0] = 7.0
    full = replace(
        state,
        model=710,
        n_tor=3,
        n_period=2,
        n_plane=4,
        values=coeff,
        deltas=0 * coeff,
        fprof_eq=profile,
    )
    phi = np.array([0.24, -0.35])
    pts = [[3.22, 0.17], [3.15, -0.27]]
    r, z = np.array(pts).T
    b = sample_fields(full, pts, phi=phi).magnetic
    expected = np.column_stack(
        (2 * z - 0.04 * np.cos(2 * phi), -0.1 * np.sin(2 * phi) - 2 * (r - 3), np.full(2, 7.0))
    )
    np.testing.assert_allclose(b * r[:, None], expected, atol=1.0e-13)
    line = trace_field_lines(full, pts, phi=phi, samples_per_period=7)
    np.testing.assert_allclose(line.end[:, 2] - phi, np.pi)
    back = trace_field_lines(full, line.end, direction=-1)
    np.testing.assert_allclose(back.end[:, :2], pts, rtol=0, atol=1.0e-9)
    with pytest.raises(ValueError, match="Toroidal field"):
        trace_field_lines(replace(full, fprof_eq=profile * 0), pts)
