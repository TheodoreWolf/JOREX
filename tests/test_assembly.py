import numpy as np
import pytest
from scipy.sparse import bsr_matrix, csr_matrix

from jorex.core.restart import Restart
from jorex.solvers.assembly import assemble, unpack_increment


@pytest.fixture
def mesh():
    # Two adjacent cells. Nodes 0 and 3 coincide at the axis and share
    # their value index, but retain all three independent derivative indices.
    return Restart(
        values=np.zeros((6, 3, 4, 6)),
        deltas=np.zeros((6, 3, 4, 6)),
        x=np.zeros((6, 4, 2)),
        vertex=np.array([[0, 1, 2, 3], [1, 4, 5, 2]]),
        size=np.ones((2, 4, 4)),
        boundary=np.array([0, 1, 0, 0, 2, 3]),
        index=np.array(
            [
                [0, 1, 2, 3],
                [4, 5, 6, 7],
                [8, 9, 10, 11],
                [0, 12, 13, 14],
                [15, 16, 17, 18],
                [19, 20, 21, 22],
            ]
        ),
        index_now=30,
        n_tor=3,
        n_period=1,
        n_plane=4,
        t_now=90000.0,
        tstep=3000.0,
    )


def test_assembly_with_shared_axis_and_wall(mesh):
    # Use distinct integer-valued entries so all additions are exact and a
    # transposition of the element or a block is detectable.
    local = np.arange(1, 2 * 288**2 + 1, dtype=np.float64).reshape(2, 288, 288)
    rhs = np.arange(1, 2 * 288 + 1, dtype=np.float64).reshape(2, 288)
    batches = ((i, local[i : i + 1], rhs[i : i + 1]) for i in range(2))
    raw = np.empty((23, 18))
    matrix, vector = assemble(mesh, batches, diagonal_out=raw)
    assert isinstance(matrix, bsr_matrix)
    assert matrix.blocksize == (18, 18)
    assert matrix.has_canonical_format

    # Independent reference via element restriction operators P, including
    # repeated columns for a shared value in the first element.
    n = 23 * 18
    expected = np.zeros((n, n))
    force = np.zeros(n)
    for i, vertices in enumerate(mesh.vertex):
        columns = (mesh.index[vertices, :, None] * 18 + np.arange(18)).ravel()
        p = csr_matrix((np.ones(288), (np.arange(288), columns)), shape=(288, n))
        expected += p.T @ local[i] @ p
        force += p.T @ rhs[i]
    np.testing.assert_array_equal(raw.ravel(), expected.diagonal(), strict=True)
    with pytest.raises(ValueError, match="diagonal buffer"):
        assemble(mesh, [(0, local, rhs)], diagonal_out=raw.ravel())
    # Marker 1 fixes degrees 0,1, marker 2 fixes 0,2, marker 3 fixes 0,1,2.
    for block in [4, 5, 15, 17, 19, 20, 21]:
        ids = block * 18 + np.arange(18)
        expected[ids, ids] = 1e12
    np.testing.assert_array_equal(matrix.toarray(), expected, strict=True)
    np.testing.assert_array_equal(vector, force, strict=True)


def test_unpack_increment(mesh):
    x = np.arange(23 * 18, dtype=np.float64)
    delta = unpack_increment(mesh, x)
    assert delta.shape == mesh.values.shape
    np.testing.assert_array_equal(delta[0, :, 0, :], delta[3, :, 0, :])
    assert delta[3, 1, 2, 5] == 13 * 18 + 5 * 3 + 1
    with pytest.raises(ValueError, match="length"):
        unpack_increment(mesh, x[:-1])


def test_reject_invalid_batches(mesh):
    matrix = np.zeros((1, 288, 288))
    vector = np.zeros((1, 288))
    with pytest.raises(ValueError, match="contiguous"):
        assemble(mesh, [(1, matrix, vector)])
    with pytest.raises(ValueError, match="1 of 2"):
        assemble(mesh, [(0, matrix, vector)])
    with pytest.raises(TypeError, match="float64"):
        assemble(mesh, [(0, matrix.astype(np.float32), vector)])
    with pytest.raises(ValueError, match="shape"):
        assemble(mesh, [(0, matrix, vector[:, :287])])
    matrix[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        assemble(mesh, [(0, matrix, vector)])


def test_captured_bsr(pytestconfig):
    """Isolate assembly from the floating-point differences of the element kernel."""
    from jorex.core.restart import load_restart

    restart = pytestconfig.getoption("--restart")
    if restart is None:
        pytest.skip("requires captured Fortran mesh and system beside --restart")
    local = restart.parent / "mesh"
    system = restart.parent / "system"
    if not (local / "ELM.npy").is_file() or not (system / "data.npy").is_file():
        pytest.skip("requires captured Fortran mesh and system beside --restart")
    state = load_restart(restart)
    if state.index_now != 30:
        pytest.skip("the captured system is for step 30")
    elem = np.load(local / "ELM.npy", mmap_mode="r")
    rhs = np.load(local / "RHS.npy", mmap_mode="r")
    np.testing.assert_array_equal(state.vertex + 1, np.load(local / "vertex.npy"))
    batches = ((i, elem[i : i + 31], rhs[i : i + 31]) for i in range(0, len(elem), 31))
    matrix, b = assemble(state, batches)
    for key in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(
            getattr(matrix, key), np.load(system / f"{key}.npy", mmap_mode="r")
        )
    np.testing.assert_array_equal(b, np.load(system / "b.npy"))


def test_device_assembly_coincident_order_and_signed_zeros(mesh):
    from jorex.solvers import device_assembly

    local = np.full((2, 288, 288), -0.0)
    vector = np.full((2, 288), -0.0)
    # The four coincident value contributions reduce to one in serial
    # order. Summing by row first would give zero.
    local[0, 0, 0] = 2.0**54
    local[0, 0, 216] = 1.0
    local[0, 216, 0] = -(2.0**54)
    local[0, 216, 216] = 1.0
    batches = [(0, local, vector)]
    expected, rhs = assemble(mesh, batches)
    actual, b = device_assembly.assemble(mesh, batches)
    assert expected.data[0, 0, 0] == actual.data[0, 0, 0] == 1.0
    np.testing.assert_array_equal(np.asarray(b).view("u8"), rhs.view("u8"))
    np.testing.assert_array_equal(actual.host().data.view("u8"), expected.data.view("u8"))
    with pytest.raises(ValueError, match="contiguous"):
        device_assembly.assemble(mesh, [(1, local, vector)])
    local[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        device_assembly.assemble(mesh, batches)


@pytest.mark.parametrize(
    "file,linear,axis",
    [
        ("kink_linear0", True, True),
        ("tear710_initial", False, False),
    ],
)
def test_device_assembly_mhd(file, linear, axis):
    from pathlib import Path

    from jorex.core.restart import load_restart
    from jorex.solvers import device_assembly

    state = load_restart(Path(__file__).parent / "data" / (file + ".h5"))
    rng = np.random.default_rng(89)
    count = len(state.vertex)
    matrix = rng.normal(size=(count, 384, 384))
    rhs = rng.normal(size=(count, 384))
    opts = {"linear_run": linear, "fix_axis_nodes": axis}
    diagonal = np.empty((int(state.index.max()) + 1, 24))
    expected, b = assemble(state, [(0, matrix, rhs)], diagonal_out=diagonal, **opts)
    batches = (
        (start, matrix[start : start + 7], rhs[start : start + 7]) for start in range(0, count, 7)
    )
    actual, v = device_assembly.assemble(state, batches, keep_diagonal=True, **opts)
    np.testing.assert_array_equal(
        diagonal.view("u8"), np.asarray(actual.original_diagonal).view("u8")
    )
    np.testing.assert_array_equal(expected.data.view("u8"), np.asarray(actual.data).view("u8"))
    np.testing.assert_array_equal(expected.indices, actual.indices)
    np.testing.assert_array_equal(expected.indptr, actual.indptr)
    np.testing.assert_array_equal(b.view("u8"), np.asarray(v).view("u8"))
