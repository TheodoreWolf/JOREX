"""Recover a known Grad-Shafranov solution and compare real upstream G-files."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex import (
    initialize_from_namelist,
    load_namelist,
    load_restart,
    read_eqdsk,
    solve_equilibrium,
)

DATA = Path(__file__).parent / "data/trajectories/eqdsk_199"
MU0 = 4.0e-7 * np.pi


def _analytic(r, z):
    # Δ*ψ = R²/9 + 1. The boundary is a closed quartic level set.
    return (r**2 - 9) ** 2 / 72 + z**2 / 2 - 0.12


def _file(path, sign=1, *, ragged=False):
    nr, nz = 33, 21
    r, z = np.linspace(2.0, 4.0, nr), np.linspace(-1.0, 1.0, nz)
    s = np.linspace(0.0, 1.0, nr)
    values = _analytic(r[None, :], z[:, None]) * sign
    f = np.sqrt(100.0 + 0.24 * (1 - s))
    p = (0.001 + 0.12 * (1 - s) / 9) / MU0
    axis = -sign * 0.12
    with path.open("w") as out:

        def emit(data):
            flat = np.ravel(data)
            for i in range(0, len(flat), 5):
                out.write("".join(f"{v:16.9E}" for v in flat[i : i + 5]).replace("E", "D") + "\n")

        out.write(f"{'Solovev':48}{0:4}{nr:4}{nz:4}\n")
        emit(
            [
                2.0,
                2.0,
                3.0,
                2.0,
                0.0,
                3.0,
                0.0,
                axis,
                0.0,
                10.0 / 3,
                sign * 1.0e6,
                axis,
                0,
                3.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
        )
        for a in (f, p, np.full(nr, -sign), np.full(nr, -sign / (9 * MU0))):
            emit(a)
        if ragged:
            for row in values:
                emit(row)
        else:
            emit(values)
        emit(1.0 + s)
        out.write("    2    1\n")
        emit([2.5, 0.0, 3.5, 0.0])
        emit([4.0, 1.0])
    return read_eqdsk(path)


@pytest.mark.parametrize("sign", [-1, 1])
def test_solovev_levels_and_sources(tmp_path, sign):
    g = _file(tmp_path / "equilibrium", sign, ragged=sign < 0)
    assert g.psi.shape == (21, 33) and g.limiter.shape == (1, 2)
    np.testing.assert_allclose(g.psi, sign * _analytic(g.r[None, :], g.z[:, None]), rtol=1.0e-8)
    np.testing.assert_allclose(g.boundary[:, 0], [2.5, 3.5])
    recovered = g.integrated_profiles()
    np.testing.assert_allclose(recovered.fpol, g.fpol, rtol=1.0e-8)
    np.testing.assert_allclose(recovered.pressure, g.pressure, rtol=1.0e-8)
    edge = 0.875
    m = g.aligned_mesh(10, 24, edge=edge)
    r, z = m.x[:, 0].T
    levels = (_analytic(r, z) + 0.12) / 0.12
    np.testing.assert_allclose(levels.reshape(10, 24)[-1], edge, atol=3.0e-6)
    p = g.closed_profiles(edge=edge)
    np.testing.assert_allclose(
        p.current(r, levels / edge, edge * 0.12, xp=np), 1 + r**2 / 9, rtol=1.0e-7
    )
    eq = solve_equilibrium(m, p, method="newton", tolerance=1.0e-10)
    assert eq.width == pytest.approx(edge * 0.12, rel=5.0e-4)
    np.testing.assert_allclose(eq.psi[:, 0], _analytic(r, z) + 0.12 * (1 - edge), atol=3.0e-5)
    split = g.closed_profiles(edge=edge, ion_fraction=0.4)
    assert split.temperature.core == pytest.approx(0.4 * p.t0)
    assert split.t0 == pytest.approx(p.t0)
    conversion = g.jorek_profiles()
    assert conversion.density.table.y[-1] == pytest.approx(0.01)
    assert conversion.ffprime.core == pytest.approx(1.0)
    assert conversion.temperature.edge == pytest.approx(conversion.temperature.table.y[-1])


def test_missing_and_invalid_inputs(tmp_path):
    path = tmp_path / "bad"
    path.write_text("header\n")
    with pytest.raises(ValueError, match="header"):
        read_eqdsk(path)
    path.write_text("gfile 33 21\n1 2 3")
    with pytest.raises(ValueError, match="Truncated"):
        read_eqdsk(path)
    g = _file(path)
    for x in [0.0, 1.1, np.nan, True]:
        with pytest.raises(ValueError, match="edge"):
            g.aligned_mesh(7, 12, edge=x)
    with pytest.raises(ValueError, match="nonvanishing"):
        replace(g, ffprime=np.full_like(g.ffprime, 1.0e6)).integrated_profiles()
    with pytest.raises(ValueError, match="negative"):
        replace(g, pressure=g.pressure - g.pressure[-1] + 1.0e-6).jorek_profiles()
    with pytest.raises(ValueError, match="nested"):
        replace(g, psi_boundary=1.0).aligned_mesh(8, 12)


def _jorek_file(pytestconfig, name):
    root = pytestconfig.getoption("--jorek-src")
    if not root:
        pytest.skip("pass --jorek-src to read bundled JOREK equilibria")
    paths = {
        "JET": "model333/eqdsk_jet.dat",
        "ITER": "model303/ITER_dome/eqdsk.dat",
        "MAST": "model333/eqdsk_mast.dat",
    }
    return root / "namelist" / paths[name]


@pytest.mark.parametrize("name", ["JET", "ITER", "MAST"])
def test_eqdsk2jorek_tables(pytestconfig, name):
    g = read_eqdsk(_jorek_file(pytestconfig, name))
    if name == "MAST":
        assert g.psi_axis > g.psi_boundary and g.boundary.shape == (287, 2)
    if name == "JET":
        with pytest.raises(ValueError, match="negative"):
            g.jorek_profiles()
    p = g.jorek_profiles(pres_bnd=1.0e-8 if name == "JET" else 10.0)
    with np.load(DATA / "converter.npz") as tables:
        reference = tables[name]
    np.testing.assert_allclose(p.ffprime.table.x, reference[:, 0], atol=1.0e-8)
    for i, field in enumerate((p.ffprime, p.density, p.temperature), 1):
        assert np.linalg.norm(field.table.y - reference[:, i]) < 2.0e-6 * np.linalg.norm(
            reference[:, i]
        )


def test_jet_initial_state(pytestconfig):
    source = _jorek_file(pytestconfig, "JET")
    state, config = initialize_from_namelist(
        DATA / "startup.input",
        eqdsk=source,
        eqdsk_edge=0.85,
        n_tor=5,
        n_plane=8,
        seeds={"w": np.array([1.0, -0.35, 0.45, 0.8]) * 1.0e-5},
    )
    expected = load_restart(DATA / "initial.h5")
    np.testing.assert_allclose(state.x, expected.x, atol=1.0e-10)
    np.testing.assert_allclose(state.values, expected.values, atol=2.0e-10, rtol=1.0e-7)
    replay = load_namelist(DATA / "input", expected)
    assert replay.physics.f0 == pytest.approx(config.physics.f0)
    g = read_eqdsk(source)
    span = 0.85 * abs(g.psi_boundary - g.psi_axis)
    assert -state.values[0, 0, 0, 0] == pytest.approx(span, rel=1.0e-3)


def test_iter_balance_from_gradients(pytestconfig):
    g = read_eqdsk(_jorek_file(pytestconfig, "ITER"))
    integrated = g.integrated_profiles()
    assert integrated.pressure[0] > 1.5 * g.pressure[0]
    edge = 0.98
    grid = integrated.aligned_mesh(17, 32, edge=edge)
    equilibrium = solve_equilibrium(
        grid, integrated.closed_profiles(edge=edge), method="newton", tolerance=1.0e-9
    )
    span = abs(g.psi_boundary - g.psi_axis) * edge
    assert equilibrium.width == pytest.approx(span, rel=0.005)
