"""JOREK 3D histories, sheath loads, open field lines and Maxwell stress."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ellipe, ellipk

from jorex import (
    JorekHistory,
    ParallelFlow,
    ReducedMHD,
    SolverSession,
    advance,
    diverted_equilibrium,
    initial_state,
    load_namelist,
    load_restart,
    volume_integrals,
)
from jorex.core.mesh import rectangular_mesh
from jorex.core.restart import Restart
from jorex.diagnostics.sol import sol_currents
from jorex.diagnostics.targets import strike_points, target_heat_flux
from jorex.diagnostics.wall import wall_forces
from jorex.physics.two_temperature import _AMU, _MU_ZERO

DATA = Path(__file__).parent / "data/trajectories"


def test_freely_advanced_jorek_balance_history(tmp_path):
    folder = DATA / "tearing_199"
    state = load_restart(folder / "initial.h5")
    config = load_namelist(folder / "input", state)
    history = JorekHistory(state, config, source=folder / "initial.h5")
    session = SolverSession(config.iter_precon, config.max_steps_no_update)
    for i, dt in enumerate(config.timesteps):
        state, _ = advance(
            state,
            tstep=dt,
            batch_size=8,
            solver_session=session,
            restart_history=i == 0 and config.restart,
            **config.solver_options,
        )
        history.append(state)
    path = tmp_path / "history.h5"
    history.write(path)
    ref = np.genfromtxt(folder / "balances.txt", names=True)
    with h5py.File(path) as f:
        for key in ref.dtype.names:
            np.testing.assert_allclose(f[key][1:], ref[key], rtol=2.0e-5, err_msg=key)
        for name in ("Px", "Py"):
            slope = np.gradient(f[name + "_t"][:], f["xtime"][:] * f["t_norm"][0])
            rate = f["d" + name + "_dt"][:]
            np.testing.assert_allclose(rate[1:-1], slope[1:-1], rtol=1e-12)
            assert np.isnan(rate[-1])
    p = replace(
        config.physics, keep_current=False, heat=0.0, particles=0.0, visco=0.0, eta_ohmic=1e-6
    )
    control = volume_integrals(state, f0=p.f0, physics=p, balances=True)
    for key in ("mag_ener_src_tot", "heat_src_tot_t", "part_src_tot_t", "visco_dissip_tot_t"):
        assert control[key] == 0
    assert control["ohmic_tot_t"] > 0


def test_wave_work_and_parallel_dissipation():
    # Direct int3d_new samples from wave_303/jorek000036.h5.
    folder = DATA / "wave_303"
    start = load_restart(folder / "initial.h5")
    p = load_namelist(folder / "input", start).physics
    with np.load(folder / "reference.npz") as data:
        state = replace(start, values=data["final_values"])
    result = volume_integrals(state, f0=p.f0, physics=p, balances=True)
    for key, expected in {
        "Magwork_tot_t": -0.020716697591715245,
        "thmwork_tot_t": -0.011350618996672411,
        "viscopar_dissip_tot_t": 0.014566112066085822,
        "viscopar_flux_t": -2.02162886149794e-12,
        "flux_qperp_t": 71.4881049835798,
    }.items():
        np.testing.assert_allclose(result[key], expected, rtol=1e-7, atol=0, err_msg=key)
    state.values[..., 6] = 0.0
    control = volume_integrals(state, f0=p.f0, physics=p, balances=True)
    for key in ("thmwork_tot_t", "viscopar_dissip_tot_t", "viscopar_flux_t"):
        assert control[key] == 0.0


def test_split_heat_and_exchange_control():
    folder = DATA / "exchange_401"
    state = load_restart(folder / "initial.h5")
    p = load_namelist(folder / "input", state).physics
    state.values[:, 0, :, 7] *= 0.8
    split = p.two_temperature
    p = replace(p, two_temperature=replace(split, ion=replace(split.ion, heat=1.0e-10)))
    a = volume_integrals(state, f0=p.f0, physics=p, balances=True)
    b = volume_integrals(
        state,
        f0=p.f0,
        physics=replace(p, two_temperature=replace(split, thermalization=False)),
        balances=True,
    )
    assert a["heat_src_tot_t"] > 0 and b["heat_src_tot_t"] == 0
    assert a["xtime_P_ei"] > 0 and b["xtime_P_ei"] == 0
    np.testing.assert_allclose(
        a["density_tot_t"], a["volume_t"] * split.central_density * 1e20, rtol=1e-4
    )


def _slab():
    # psi = Z, B = (1,0,3)/R so the traced line has constant Z.
    mesh = rectangular_mesh(3, 3, 1.0, 2.0, 0.0, 1.0)
    v = np.zeros((len(mesh.x), 3, 4, 7))
    v[:, 0, :, 0] = mesh.x[:, :, 1]
    v[:, 0, 0, 4] = 1.0
    v[:, 0, :, 5] = 0.002 * mesh.x[:, :, 0]
    v[:, 0, 0, 6] = 0.01
    v[:, 0, 0, 2] = 1.0
    state = Restart(
        **vars(mesh),
        values=v,
        deltas=np.zeros_like(v),
        index_now=0,
        n_tor=3,
        n_period=1,
        n_plane=4,
        t_now=0.0,
        tstep=1.0,
        model=303,
    )
    return state, ReducedMHD(parallel=ParallelFlow(), f0=3.0)


def test_strike_heat_flux_and_spectrum():
    s, p = _slab()
    s.values[:, 2, 0, 0] = 0.1
    s.values[:, 1, 0, 6] = 0.005
    hits = strike_points(s, p, phi=[0, np.pi / 2, np.pi], psi_sep=0.31)
    np.testing.assert_allclose(hits.points[:, 1], [0.31, 0.31, 0.21, 0.21, 0.31, 0.31], atol=1e-14)
    inc = np.sign(hits.points[:, 0] - 1.5) / np.sqrt(10.0)
    np.testing.assert_allclose(hits.incidence, inc)
    time = np.sqrt(_MU_ZERO * _AMU * 2.01410177811 * 1e20)
    q = 4.5 * 0.002 * np.sqrt(10) * (0.01 + 0.005 * np.cos(hits.points[:, 2])) / (_MU_ZERO * time)
    np.testing.assert_allclose(hits.parallel_heat_flux, q)
    np.testing.assert_allclose(hits.surface_heat_flux, 1.5 * q * inc)
    profile = target_heat_flux(s, p)
    # Surface quadrature of both horizontal annuli and the two cylinders.
    np.testing.assert_allclose(profile.area.sum(), 12 * np.pi)
    np.testing.assert_allclose(
        profile.surface_heat_flux @ profile.area,
        1.5 * 4.5 * 0.002 * 0.01 * 2 * np.pi / (_MU_ZERO * time),
    )
    s.values[..., 6] = 0
    assert np.all(strike_points(s, p, psi_sep=0.31).surface_heat_flux == 0)


def test_diverted_strikes_count_shared_vertices_once():
    eq = diverted_equilibrium(6, 16, 2, 2, 4, xcase=3, n_wall=1)
    state = initial_state(eq, model=303, tstep=1.0e-4, seeds={})
    hits = strike_points(state, ReducedMHD(parallel=ParallelFlow()))
    np.testing.assert_array_equal(np.sort(hits.region), [3, 4, 5, 6])
    np.testing.assert_allclose(np.sort(hits.points[:, 0]), np.repeat(np.sqrt([57.5, 80]), 2))
    np.testing.assert_allclose(hits.normal[:, 1], np.sign(hits.points[:, 1]))


def test_sol_projection_conservation_and_refinement():
    s, p = _slab()
    seeds = [[1.0, 0.2], [2.0, 0.2]]

    def run(samples):
        return sol_currents(s, p, seeds, area=[1.0, 2.0], samples_per_period=samples)

    a, b, c = map(run, (32, 128, 512))
    assert c.connected.all()
    np.testing.assert_allclose(c.length, np.sqrt(10.0), rtol=1.0e-10)
    np.testing.assert_allclose(c.pressure_term, -0.5, rtol=1.0e-10)
    assert np.all((c.normalized_current > 0) & (c.normalized_current < 1 / np.sqrt(2)))
    assert c.current[0] < 0 < c.current[1]
    np.testing.assert_allclose(c.current[0], -c.current[1], rtol=1.0e-8)
    assert np.linalg.norm(b.current - c.current) < 0.1 * np.linalg.norm(a.current - b.current)
    assert c.parallel_current_density[0] == pytest.approx(715718.49, rel=1e-6)
    s.values[..., 5] = 0.0
    s.values[:, 0, 0, 5] = 0.002
    np.testing.assert_allclose(run(32).current, 0.0, atol=1e-8)
    short = sol_currents(s, replace(p, f0=30.0), seeds, periods=1)
    assert not short.connected.any() and np.isnan(short.wall_current_density).all()
    with pytest.raises(ValueError, match="wall side"):
        sol_currents(s, p, [[1.2, 0.2]])


def test_wall_field_against_circular_loops_and_force_orientation():
    s, p = _slab()
    tri = np.array([[[2.0, 1.0, 2.0], [3.0, 1.0, 2.0], [2.0, 2.0, 2.0]]])
    kwargs = {"f0": p.f0, "coil_field": [0.1, 0.0, 0.0], "wall_field": [0.0, 0.0, -0.2]}

    def field(n):
        return wall_forces(s, tri, planes=n, **kwargs)

    low, medium, high = map(field, (8, 16, 64))
    assert np.linalg.norm(medium.total - high.total) < 0.02 * np.linalg.norm(
        low.total - medium.total
    )
    x, y, z = high.centers[0]
    r = np.hypot(x, y)

    # Independently integrate the circular-loop elliptic solution for
    # Bz, with mu0*dI = da dz'/a. The current runs counterclockwise.
    def loop(a, dz):
        d = (a + r) ** 2 + dz**2
        m = 4 * a * r / d
        return (ellipk(m) + (a * a - r * r - dz * dz) / ((a - r) ** 2 + dz**2) * ellipe(m)) / (
            2 * np.pi * a * np.sqrt(d)
        )

    bz = quad(lambda a: quad(lambda h: loop(a, z - h), 0, 1)[0], 1, 2)[0]
    np.testing.assert_allclose(high.plasma_field[0, 2], bz, rtol=2e-6)
    reverse = wall_forces(s, tri[:, ::-1], planes=64, **kwargs)
    np.testing.assert_allclose(reverse.total, -high.total)
    s.values[..., 2] = 0.0
    off = field(64)
    np.testing.assert_array_equal(off.plasma_field, 0.0)
    b = np.array([0.1, 0.0, -0.2]) + p.f0 * np.array([y, -x, 0.0]) / r**2
    np.testing.assert_allclose(
        off.total, 0.5 * (b[2] * b - 0.5 * (b @ b) * np.array([0.0, 0.0, 1.0])) / _MU_ZERO
    )


def test_helical_current_rotation_uses_clockwise_phi():
    state, p = _slab()
    state.values[:, 0, 0, 2] = 0.0
    state.values[:, 1, 0, 2] = 1.0
    tri = np.array([[[2.0, 1.0, 2.0], [3.0, 1.0, 2.0], [2.0, 2.0, 2.0]]])
    kwargs = {"f0": p.f0, "coil_field": np.zeros(3), "wall_field": np.zeros(3), "planes": 64}
    first = wall_forces(state, tri, **kwargs)
    # A Cartesian clockwise quarter turn shifts cos(phi) to sin(phi).
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    state.values[:, 1, 0, 2] = 0.0
    state.values[:, 2, 0, 2] = 1.0
    second = wall_forces(state, tri @ rotation, **kwargs)
    assert np.linalg.norm(first.plasma_field) > 1.0e-4
    np.testing.assert_allclose(first.plasma_field @ rotation, second.plasma_field, atol=1e-14)
    np.testing.assert_allclose(first.total @ rotation, second.total, rtol=1e-13)
