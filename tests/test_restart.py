import h5py
import numpy as np
import pytest

from jorex.core.elements import cubic_basis
from jorex.core.interpolation import interpolate
from jorex.core.restart import load_restart


@pytest.fixture
def restart_file(tmp_path):
    path = tmp_path / "restart.h5"
    with h5py.File(path, "w") as f:
        for name, value in {
            "rst_hdf5_version": 2,
            "jorek_model": 199,
            "n_order": 3,
            "n_var": 6,
            "n_dim": 2,
            "n_vertex_max": 4,
            "n_degrees": 4,
            "n_coord_tor": 1,
            "n_nodes": 7,
            "n_elements": 2,
            "n_tor": 3,
            "n_plane": 4,
            "n_period": 2,
            "index_now": 48,
            "t_now": 12.0,
            "tstep": 0.25,
        }.items():
            f[name] = [value]
        # Encode each index independently in native h5py axis order.
        values = np.fromfunction(
            lambda k, d, h, n: 1000 * k + 100 * d + 10 * h + n + 2.0**-30, (6, 4, 3, 7)
        )
        f["values"] = values
        f["deltas"] = -values
        f["x"] = np.fromfunction(lambda c, d, h, n: 100 * c + 10 * d + n, (2, 4, 1, 7))
        f["size"] = np.fromfunction(lambda d, v, e: 100 * d + 10 * v + e, (4, 4, 2))
        f["vertex"] = [[1, 2], [2, 6], [3, 7], [4, 3]]
        f["boundary"] = [0, 1, 0, 0, 0, 1, 1]
        f["index"] = np.arange(1, 29).reshape(7, 4).T
    return path


@pytest.mark.parametrize("version", [1, 2])
def test_load_restart(restart_file, version):
    if version == 1:
        with h5py.File(restart_file, "r+") as f:
            f["rst_hdf5_version"][0] = 1
            del f["n_coord_tor"]
            x = f["x"][:, :, 0, :]
            del f["x"]
            f["x"] = x

    state = load_restart(restart_file)
    assert state.values.shape == state.deltas.shape == (7, 3, 4, 6)
    assert state.values[6, 1, 3, 5] == 5316 + 2.0**-30
    np.testing.assert_array_equal(state.deltas, -state.values)
    assert state.x.shape == (7, 4, 2)
    assert state.x[5, 2, 1] == 125
    assert state.size.shape == (2, 4, 4)
    assert state.size[1, 2, 3] == 321
    np.testing.assert_array_equal(state.vertex, [[0, 1, 2, 3], [1, 5, 6, 2]])
    np.testing.assert_array_equal(state.boundary, [0, 1, 0, 0, 0, 1, 1])
    assert (state.n_tor, state.n_period, state.n_plane) == (3, 2, 4)
    assert (state.t_now, state.tstep) == (12.0, 0.25)
    assert state.index_now == 48
    np.testing.assert_array_equal(state.index, np.arange(28).reshape(7, 4))


def test_interpolate_restart_at_vertex(restart_file):
    state = load_restart(restart_file)
    # Element 1 at (1,1) selects local vertex 2, global node 6, size 21.
    coeff = state.values[state.vertex[1]]
    result = interpolate(coeff, state.size[1], cubic_basis(1.0, 1.0))
    np.testing.assert_array_equal(result[0], 21 * state.values[6, :, 0, :])


@pytest.mark.parametrize(
    "name, bad",
    [
        ("jorek_model", [999]),
        ("n_order", [5]),
        ("n_coord_tor", [3]),
        ("n_tor", [2]),
        ("vertex", np.full((4, 2), 0)),
        ("vertex", np.full((4, 2), 8)),
        ("index", np.full((4, 7), 0)),
        ("index", np.full((4, 7), 3)),
        ("values", np.zeros((7, 3, 4, 6))),
        ("deltas", np.zeros((6, 4, 3, 7), dtype=np.float32)),
        ("size", np.full((4, 4, 2), np.nan)),
    ],
)
def test_invalid_restart(restart_file, name, bad):
    with h5py.File(restart_file, "r+") as f:
        del f[name]
        f[name] = bad
    with pytest.raises(ValueError, match=name):
        load_restart(restart_file)


@pytest.mark.parametrize(
    ("group", "loader"),
    [
        ("kinetic_neutrals", "load_kinetic_checkpoint"),
        ("runaways", "RunawayTracker.from_checkpoint"),
    ],
)
def test_load_restart_guards_particle_checkpoints(restart_file, group, loader):
    with h5py.File(restart_file, "r+") as f:
        f.create_group(group)
    with pytest.raises(ValueError, match=loader):
        load_restart(restart_file)
    state = load_restart(restart_file, allow_particles=True)
    assert state.index_now == 48
    with pytest.raises(TypeError, match="allow_particles"):
        load_restart(restart_file, allow_particles=1)


@pytest.mark.parametrize("flag", [np.array([b"T"], dtype="S1"), [b"T"], b"T", [b"t"], True])
def test_load_restart_guards_freeboundary(restart_file, flag):
    with h5py.File(restart_file, "r+") as f:
        f["freeboundary"] = flag
    with pytest.raises(ValueError, match="FreeBoundary.restart"):
        load_restart(restart_file)
    state = load_restart(restart_file, allow_freeboundary=True)
    assert state.index_now == 48
    with pytest.raises(TypeError, match="allow_freeboundary"):
        load_restart(restart_file, allow_freeboundary=1)


def test_load_restart_allows_fixed_boundary_and_guards_wall_curr(restart_file):
    with h5py.File(restart_file, "r+") as f:
        f["freeboundary"] = [b"F"]
    assert load_restart(restart_file).index_now == 48
    with h5py.File(restart_file, "r+") as f:
        f["wall_curr"] = np.zeros(4)
    with pytest.raises(ValueError, match="FreeBoundary.restart"):
        load_restart(restart_file)
    assert load_restart(restart_file, allow_freeboundary=True).index_now == 48


def test_field_layout_roles_and_physics_matching():
    from jorex import (
        FieldLayout,
        FluidNeutrals,
        FullMHD,
        FullTransport,
        ModularTransport,
        ParallelFlow,
        ReducedMHD,
        TwoTemperature,
    )

    cases = [
        (ReducedMHD(), 199, 6, False, False, False, 4, 5, 5, None, None),
        (ReducedMHD(parallel=ParallelFlow()), 303, 7, False, False, False, 4, 5, 5, 6, None),
        (
            ReducedMHD(parallel=ParallelFlow(), two_temperature=TwoTemperature()),
            401,
            8,
            False,
            True,
            False,
            4,
            5,
            7,
            6,
            None,
        ),
        (
            ReducedMHD(parallel=ParallelFlow(), modular=ModularTransport()),
            600,
            7,
            False,
            False,
            False,
            4,
            5,
            5,
            6,
            None,
        ),
        (
            ReducedMHD(
                parallel=ParallelFlow(),
                modular=ModularTransport(),
                two_temperature=TwoTemperature(),
            ),
            600,
            8,
            False,
            True,
            False,
            4,
            5,
            7,
            6,
            None,
        ),
        (FullMHD(), 710, 8, True, False, False, 6, 7, 7, None, None),
        (FullMHD(modular=FullTransport()), 750, 8, True, False, False, 6, 7, 7, None, None),
        (
            FullMHD(two_temperature=TwoTemperature()),
            750,
            9,
            True,
            True,
            False,
            6,
            7,
            8,
            None,
            None,
        ),
        (FullMHD(neutrals=FluidNeutrals()), 750, 9, True, False, True, 6, 7, 7, None, 8),
        (
            FullMHD(two_temperature=TwoTemperature(), neutrals=FluidNeutrals()),
            750,
            10,
            True,
            True,
            True,
            6,
            7,
            8,
            None,
            9,
        ),
    ]
    for phys, model, n_fields, full, two_t, neutrals, rho, ti, te, vpar, rhon in cases:
        layout = phys.layout
        assert layout == FieldLayout.for_model(model, two_temperature=two_t, neutrals=neutrals)
        assert layout == FieldLayout.from_width(model, n_fields, neutrals=neutrals)
        assert (layout.model, layout.n_fields, layout.full_mhd) == (model, n_fields, full)
        assert (layout.two_temperature, layout.neutrals) == (two_t, neutrals)
        assert (layout.rho, layout.ti, layout.te, layout.vpar, layout.rhon) == (
            rho,
            ti,
            te,
            vpar,
            rhon,
        )
