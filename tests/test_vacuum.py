"""Resistive STARWALL free-boundary coupling against one-rank Model 199."""

import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex import ReducedMHD, harmonic_energies, load_namelist, load_restart, volume_integrals
from jorex.io.starwall import read_starwall, write_starwall_boundary
from jorex.stepping.vacuum import FreeBoundary, _interface

DATA = Path(__file__).parent / "data/vacuum_199"
START = DATA.parent / "trajectories/direct_199"


@pytest.fixture(scope="module")
def plasma():
    return load_restart(START / "initial.h5")


@pytest.fixture(scope="module")
def coupling():
    response = read_starwall(DATA / "starwall-response.dat")
    # Both PF ramps in the reference input, sampled at all breakpoints.
    time = np.array([0, 5, 30, 35, 50])
    first = 120000 + 80000 * np.clip(time / 30, 0, 1)
    second = -50000 - 60000 * np.clip((time - 5) / 30, 0, 1)
    return FreeBoundary(response, time, np.column_stack((first, second)))


def test_starwall_gear_and_steady_control(plasma, coupling):
    physics = replace(load_namelist(START / "input", plasma).physics, theta=1.0, zeta=0.5)
    masked = plasma.boundary != 0
    steady = replace(coupling, pf_currents=np.tile(coupling.pf_currents[0], (5, 1)))
    before = plasma.values.copy()
    initial = coupling.initialize(plasma)
    first = coupling.advance(initial, physics=physics, tstep=10)
    np.testing.assert_array_equal(first.wall_curr, 0)
    np.testing.assert_array_equal(initial.plasma.values, before)
    assert np.linalg.norm(first.plasma.deltas[masked, 1:3, 0, 0]) > 1e-5

    def run(drive, prefix, ref):
        state = initial
        for i, dt in enumerate((10, 10, 15, 15)):
            old = state.plasma
            np.testing.assert_allclose(drive.currents_at(old.t_now), ref[prefix + "I_coils"][i])
            # Both traces coincide at t=0, including the implicit coil load.
            state = first if i == 0 else drive.advance(state, physics=physics, tstep=dt)
            new = state.plasma
            assert new.index_now == i + 1 and new.t_now == ref[prefix + "xtime"][i]
            for key in ("wall_curr", "dwall_curr", "old_dpsibnd_vec"):
                np.testing.assert_allclose(
                    getattr(state, key), ref[prefix + key][i], atol=2e-12, rtol=2e-8
                )
            np.testing.assert_allclose(
                drive.response.wall_to_pf @ state.wall_curr,
                ref[prefix + "pf_coil_curr"][:, i],
                atol=1e-12,
            )
            trace = new.values[masked, :3][:, :, [0, 2]][..., [0, 2]]
            expected = ref[prefix + "boundary"][i]
            for field in range(2):
                for slot in range(3):
                    target = expected[:, slot, :, field]
                    assert np.linalg.norm(
                        trace[:, slot, :, field] - target
                    ) < 1e-7 * np.linalg.norm(target)
            # Unrepresented n=2 and non-magnetic boundary rows stay penalized.
            fixed = new.deltas[masked][:, :, [0, 2]]
            assert np.max(abs(fixed[:, 3:])) < 1e-10
            assert np.max(abs(fixed[..., [1, 3, 4, 5]])) < 1e-10
            np.testing.assert_allclose(
                harmonic_energies(new), ref[prefix + "energies"][i], rtol=2e-6, atol=1e-21
            )
            integrals = volume_integrals(new, f0=physics.f0, flux_state=old)
            for key in ("Ip_tot_t", "Wmag_tot_t"):
                assert integrals[key] == pytest.approx(ref[prefix + key][i], rel=1e-7)
        expected = ref[prefix + "final_values"]
        for k in range(len(plasma.fields)):
            change = expected[..., k] - plasma.values[..., k]
            assert np.linalg.norm(new.values[..., k] - expected[..., k]) < 1e-6 * np.linalg.norm(
                change
            )
        return state

    with np.load(DATA / "reference.npz") as ref:
        ramp = run(coupling, "", ref)
        control = run(steady, "steady_", ref)
        expected = ref["final_values"] - ref["steady_final_values"]
        measured = ramp.plasma.values - control.plasma.values
        assert np.linalg.norm(expected[masked, 1:3, 0, 0]) > 1e-4
        assert np.linalg.norm(ramp.wall_curr - control.wall_curr) > 1e-2
        for k in (0, 2):
            assert np.linalg.norm(measured[..., k] - expected[..., k]) < 1e-7 * np.linalg.norm(
                expected[..., k]
            )


def test_starwall_order_units_and_geometry(tmp_path, plasma, coupling):
    response = coupling.response
    assert response.coil_names == ("PF1", "PF2")
    assert response.i_tor == (1, 2, 3)
    assert response.yy.shape == (4,)
    assert response.eta_thin_w == 0.015
    assert response.ee[0, 0] == pytest.approx(-0.07 * 2 * np.pi)
    assert response.ee[3, 2] == pytest.approx(0.001 * np.sin(7) * 2 * np.pi)
    assert response.ye[1, 3] == pytest.approx(0.02 * np.sin(2.1) * 2 * np.pi)
    assert response.ey[3, 1] == pytest.approx(0.07 * np.cos(2.9))
    np.testing.assert_allclose(response.wall_to_pf @ response.pf_to_wall, np.eye(2), atol=1e-15)
    # Reversing node storage preserves the order of first encounter.
    shuffled = replace(
        plasma,
        vertex=len(plasma.x) - 1 - plasma.vertex,
        x=plasma.x[::-1],
        index=plasma.index[::-1],
        boundary=plasma.boundary[::-1],
        values=plasma.values[::-1],
        deltas=plasma.deltas[::-1],
    )
    path = tmp_path / "boundary.txt"
    write_starwall_boundary(path, shuffled)
    np.testing.assert_array_equal(
        np.fromstring(path.read_text(), sep=" "),
        np.fromstring((DATA / "boundary.txt").read_text(), sep=" "),
    )


def test_wall_equation_and_zero_resistance_control(coupling, plasma):
    sr = coupling.response
    physics = ReducedMHD(theta=0.5, zeta=0.0)
    rng = np.random.default_rng(19)
    dt = 8.0
    plasma = replace(plasma, index_now=1, t_now=10, deltas=rng.normal(size=plasma.values.shape))
    initial = coupling.initialize(plasma, wall_curr=rng.normal(size=4))
    trace, _ = _interface(plasma, sr)
    free = replace(coupling, central_density=2.0, central_mass=3.0, wall_resistivity_fact=4.0)
    tangent, load, wall, change, dpsi = free._wall_step(initial, physics, dt, trace)
    mu0 = 4e-7 * np.pi
    eta = 4 * 0.015 * np.sqrt(2e20 * 3.0 * 1.660539040e-27 / mu0)
    source = sr.pf_to_wall @ (mu0 * np.array([120000 + 80000 / 3, -60000]))
    # Test the original wall equation and its implicit elimination for an
    # arbitrary trial increment, independent of the plasma linear solver.
    decay = dt * eta * sr.yy
    np.testing.assert_allclose(
        change + sr.ye @ dpsi, -decay * ((initial.wall_curr + wall) / 2 - source)
    )
    trial = rng.normal(size=len(dpsi))
    dy = -(sr.ye @ trial + decay * (wall - source)) / (1 + decay / 2)
    expected = sr.ee @ (plasma.values[(*trace, 0)] + trial) + sr.ey @ (wall + dy)
    np.testing.assert_allclose(load + tangent @ trial, expected, atol=1e-14)
    zero = replace(free, wall_resistivity_fact=0)
    ideal = zero._wall_step(initial, physics, dt, trace)
    np.testing.assert_allclose(ideal[0], sr.ee - sr.ey @ sr.ye)
    np.testing.assert_allclose(ideal[3], -(sr.ye @ dpsi))
    unpowered = replace(zero, pf_currents=np.zeros_like(zero.pf_currents))
    for on, off in zip(ideal, unpowered._wall_step(initial, physics, dt, trace), strict=True):
        np.testing.assert_array_equal(on, off)


def test_periodicity_and_trace_mass(coupling, plasma):
    plasma = replace(plasma, n_period=2)
    with pytest.raises(ValueError, match="spectrum"):
        coupling.initialize(plasma)
    sr = replace(coupling.response, i_tor=(1, 5, 4))
    (_, slots, _), mass = _interface(plasma, sr)
    np.testing.assert_array_equal(slots.reshape(-1, 6), np.tile([0, 0, 2, 2, 1, 1], (8, 1)))
    np.testing.assert_allclose(mass.toarray(), mass.toarray().T, atol=1e-14)
    assert np.linalg.eigvalsh(mass.toarray()).min() > 0
    diag = mass.diagonal().reshape(-1, 6)
    np.testing.assert_allclose(diag[:, :2], 2 * diag[:, 2:4])


@pytest.mark.parametrize(
    "key, offset, code, value, error",
    [
        ("file_version", 24, "i", 5, "version 6"),
        ("nd_bez", 24, "i", 49, "two STARWALL degrees"),
        ("n_rmp_coils", 24, "i", 1, "only PF coils"),
        ("ind_start_pol_coils", 24, "i", 2, "only PF coils"),
        ("i_tor", 64, "i", 1, "unique"),
        ("eta_thin_w", 60, "d", -1.0, "nonnegative"),
        ("ye", 52, "i", 8, "array ye"),
        ("ee", 60, "d", np.nan, "Non-finite"),
    ],
)
def test_malformed_file(tmp_path, key, offset, code, value, error):
    blob = bytearray((DATA / "starwall-response.dat").read_bytes())
    pos = blob.index(key.encode().ljust(24))
    struct.pack_into("<" + code, blob, pos + offset, value)
    path = tmp_path / "bad.dat"
    path.write_bytes(blob)
    with pytest.raises(ValueError, match=error):
        read_starwall(path)


def test_invalid_vacuum_inputs(tmp_path, plasma, coupling):
    with pytest.raises(ValueError, match="STARWALL ye"):
        replace(coupling.response, ye=coupling.response.ye.T)
    with pytest.raises(ValueError, match="positive STARWALL i_tor"):
        replace(coupling.response, i_tor=(1, 2, 2))
    path = tmp_path / "truncated.dat"
    path.write_bytes((DATA / "starwall-response.dat").read_bytes()[:-1])
    with pytest.raises(ValueError, match="Truncated"):
        read_starwall(path)
    with pytest.raises(ValueError, match="PF current column"):
        replace(coupling, pf_currents=np.ones((5, 3)))
    with pytest.raises(ValueError, match="strictly increasing"):
        replace(coupling, times=[0, 5, 5, 10, 20])
    with pytest.raises(ValueError, match="finite PF currents"):
        replace(coupling, pf_currents=np.full((5, 2), np.nan))
    with pytest.raises(ValueError, match="central_mass"):
        replace(coupling, central_mass=0)
    with pytest.raises(ValueError, match="wall_resistivity_fact"):
        replace(coupling, wall_resistivity_fact=-1.0)
    with pytest.raises(ValueError, match="outside"):
        coupling.currents_at(51)
    with pytest.raises(ValueError, match="wall_curr"):
        coupling.initialize(plasma, wall_curr=[1.0])
    with pytest.raises(ValueError, match="Model 199"):
        coupling.initialize(replace(plasma, model=710))
    with pytest.raises(ValueError, match="n_bnd"):
        coupling.initialize(load_restart(START.parent / "shaped_199/initial.h5"))
    with pytest.raises(ValueError, match="corners"):
        coupling.initialize(load_restart(START.parent / "rectangle_199/initial.h5"))
    state = coupling.initialize(plasma)
    with pytest.raises(ValueError, match="freeze"):
        coupling.advance(state, physics=ReducedMHD(linear_run=True))
    with pytest.raises(ValueError, match="timestep"):
        coupling.advance(state, physics=ReducedMHD(), tstep=0)
    with pytest.raises(ValueError, match="wall history"):
        coupling.advance(replace(state, old_dpsibnd_vec=np.zeros(2)), physics=ReducedMHD())
