"""GVEC converter and JOREK 180 importer / 183 equation comparisons."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jorex.core.fourier import Spectrum
from jorex.core.geometry3d import HarmonicMesh, ToroidalQuadrature
from jorex.core.mesh import polar_mesh, rectangular_mesh
from jorex.io.gvec import read_gvec
from jorex.models.model183 import StellaratorPhysics, point_systems
from jorex.stepping.stellarator import Stellarator

DATA = Path(__file__).parent / "data/stellarator"
FILE = DATA / "helical.dat"


@pytest.fixture(scope="module")
def reference():
    with np.load(DATA / "model183.npz") as data:
        assert data["sha"] == "638fdb26833e6369143ccdd49384cefa8d14027b"
        return dict(data)


def test_converter_and_compiled_jorek_import(reference):
    g = read_gvec(FILE)
    assert (g.mesh.nfp, g.n_max, g.n_theta, g.n_phi) == (5, 2, 8, 8)
    n, e = reference["nodes"], reference["elements"]
    for values, key in ((g.mesh.x, "x"), (g.magnetic, "magnetic"), (g.current, "current")):
        np.testing.assert_allclose(values, n[key].transpose(0, 3, 2, 1), rtol=2e-14, atol=1e-20)
    np.testing.assert_allclose(g.pressure, n["pressure"], rtol=2e-14)
    np.testing.assert_allclose(g.s, n["s"], rtol=2e-14)
    mean = g.mesh.mean
    np.testing.assert_array_equal(mean.vertex, e["vertex"] - 1)
    np.testing.assert_array_equal(mean.index, n["index"] - 1)
    np.testing.assert_array_equal(mean.boundary, n["boundary"])
    np.testing.assert_array_equal(mean.size, e["size"].transpose(0, 2, 1))
    np.testing.assert_allclose(g.pressure[::8, 0], [1500, 1200, 300], atol=1e-9)
    assert np.linalg.norm(g.vector_potential[:, 1:]) > 0
    low = read_gvec(FILE, n_coord_tor=3, bloating_factor=1.1)
    np.testing.assert_allclose(
        low.mesh.x, g.mesh.x[:, :3] * np.array([1, 1.1, 1, 1.1])[None, None, :, None]
    )
    assert np.linalg.norm(g.mesh.x[:, 3:]) > 1e-6


def test_optional_external_field_and_invalid_import(tmp_path):
    raw = FILE.read_text()
    start = raw.index('"B_R"')
    field = raw[raw.rindex("##<<", 0, start) : raw.rindex("##<<", 0, raw.index('"J_R"'))]
    f = tmp_path / "ext.dat"
    f.write_text(raw + field.replace('"B_', '"B_vac_'))
    g = read_gvec(f)
    np.testing.assert_array_equal(g.vacuum, g.magnetic)
    sim = Stellarator(g, spectrum=Spectrum(1, 5), n_plane=9, with_vpar=False)
    b, db = sim.grid.coordinates(g.magnetic)
    np.testing.assert_allclose(sim.vacuum, b)
    np.testing.assert_allclose(sim.grad_b2, 2 * np.einsum("qi,qij->qj", b, db))
    assert np.linalg.norm(sim.initial.values[:, 0]) < 1e-12
    magnetic, velocity = sim.fields(sim.initial)
    np.testing.assert_allclose(magnetic, b, atol=2e-14)
    assert not velocity.any()
    next_state = sim.step(sim.initial, 0.001)
    assert np.linalg.norm(next_state.deltas[:, 1]) > 1e-10
    with pytest.raises(ValueError, match="either"):
        Stellarator(g, f0=1.0)
    for corrupt in (raw[:-140], raw.replace('"Z_st"', '"R_st"'), raw + field):
        f.write_text(corrupt)
        with pytest.raises(ValueError, match="GVEC"):
            read_gvec(f)
    with pytest.raises(ValueError, match="more coordinate"):
        read_gvec(FILE, n_coord_tor=7)
    with pytest.raises(ValueError, match="divide"):
        ToroidalQuadrature(g.mesh, Spectrum(3, 2), 17)
    with pytest.raises(ValueError, match="resolve"):
        ToroidalQuadrature(g.mesh, Spectrum(3, 1), 20)


def test_moving_section_gradient_laplacian_and_potential():
    m = rectangular_mesh(3, 3, 2, 3, -0.5, 0.5)
    x = np.zeros((len(m.x), 3, 4, 2))
    x[:, 0] = m.x
    eps = 0.17
    x[:, 2, 0, 0] = -eps
    x[:, 1, 0, 1] = eps
    mesh = HarmonicMesh(m, x, 2)
    np.testing.assert_allclose(mesh.section(np.pi / 4).x[:, 0], m.x[:, 0] + [eps, 0], atol=2e-15)
    # Full torus, fields n=0,2,4. Reproduce R²+Z²+sin(4phi) exactly on
    # the moving mesh. Mixed and second phi derivatives enter the Laplacian.
    grid = ToroidalQuadrature(mesh, Spectrum(5, 1, (0, 2, 4)), 13)
    r, z = m.x[:, 0].T
    u = np.zeros((len(m.x), 4, 5))
    u[:, 0, 0] = r * r + z * z + eps**2
    u[:, 1, 0], u[:, 2, 0] = 2 * r, 2 * z
    u[:, 0, 1], u[:, 0, 2] = 2 * eps * z, 2 * eps * r
    u[:, 2, 1] = u[:, 1, 2] = 2 * eps
    u[:, 0, 4] = 1
    phi = np.tile(grid.phi, len(grid.r) // len(grid.phi))
    expected = (
        grid.r**2 + grid.z**2 + np.sin(4 * phi),
        2 * grid.r,
        2 * grid.z,
        4 * np.cos(4 * phi) / grid.r,
        6 - 16 * np.sin(4 * phi) / grid.r**2,
    )
    for op, target in zip(grid.operators, expected, strict=True):
        np.testing.assert_allclose(op @ u.ravel(), target, atol=2e-12)
    # Vacuum potential R²+Z²-F0 phi. The metric derivative contributes
    # -2 F0²/R³ to the first component of grad(Bv²).
    coeff = u[:, :, :3].transpose(0, 2, 1).copy()
    coeff[:, 2] *= -1
    b, grad = grid.potential(coeff[..., None], 2.0)
    np.testing.assert_allclose(
        b, np.stack((2 * grid.r, 2 * grid.z, -2 / grid.r), axis=1), atol=1e-12
    )
    np.testing.assert_allclose(
        grad, np.stack((8 * grid.r - 8 / grid.r**3, 8 * grid.z, 0 * grid.r), axis=1), atol=1e-11
    )
    with pytest.raises(ValueError, match="folded"):
        x[:, 2, 1, 0] = 3
        ToroidalQuadrature(mesh, Spectrum(3, 2), 5)


def test_helical_volume_refinement():
    # Translations do not change poloidal area. The cylindrical R weight
    # averages to the mean major radius over each field period.
    errors = []
    for nt in (8, 16, 32):
        m = polar_mesh(3, nt, 2.0, 0.0, 0.3)
        x = np.zeros((len(m.x), 3, 4, 2))
        x[:, 0] = m.x
        x[:, 1, 0, 0] = 0.1
        x[:, 2, 0, 1] = 0.1
        g = ToroidalQuadrature(HarmonicMesh(m, x, 5), Spectrum(1, 5), 5)
        errors.append(abs(g.weight.sum() - 4 * np.pi**2 * 0.3**2))
    assert np.all(np.array(errors[:-1]) > 14 * np.array(errors[1:]))


def test_all_model183_blocks_against_fortran(reference):
    rng = np.random.default_rng(183)
    args = [rng.normal(size=s) for s in ((2, 5, 7), (2, 5, 7), (2, 3), (2, 3), (2, 5, 2))]
    params = StellaratorPhysics(*np.linspace(1.9, 0.2, 14))
    a, b = point_systems(*args, params, 0.07, 0.63, 0.41)
    np.testing.assert_allclose(a, reference["matrix"], rtol=3e-13, atol=1e-13)
    np.testing.assert_allclose(b, reference["rhs"], rtol=3e-13, atol=1e-13)


def test_model183_gear_and_transport_control(reference):
    gvec = read_gvec(FILE)
    sim = Stellarator(gvec, spectrum=Spectrum(3, 5), n_plane=9, f0=-2.4)
    # Orthogonality of the Model 180 least-squares projection is independent
    # of the captured startup. Check sign and improvement over vacuum alone.
    total, _ = sim.grid.coordinates(gvec.magnetic)
    reduced, _ = sim.fields(sim.initial)
    plasma = reduced - sim.vacuum
    error = total - reduced

    def dot(u, v):
        return sim.grid.weight @ np.sum(u * v, axis=1)

    assert dot(plasma, plasma) > 1e-3
    assert abs(dot(plasma, error)) < 1e-14
    assert dot(error, error) < 0.1 * dot(total - sim.vacuum, total - sim.vacuum)

    # Weak divergence-free condition and tangency from the Neumann solve.
    grad = sim.grid.trial(sim.grid.mesh.spectrum, coordinates=True)[1:4]
    residual = sum(g.T @ (sim.grid.weight * b) for g, b in zip(grad, sim.vacuum.T, strict=True))
    axis_tangent = sim.grid.mesh.mean.index[:8, 2]
    assert np.max(abs(np.delete(residual.reshape(-1, 5), axis_tangent, axis=0))) < 5e-14
    assert np.linalg.norm(sim.vacuum[:, :2]) > 1.0
    np.testing.assert_allclose(sim.initial.values, reference["initial"], atol=2e-10)
    histories = {}
    for name, p in (
        ("transport", StellaratorPhysics(*reference["physics"])),
        ("ideal", StellaratorPhysics()),
    ):
        state = sim.initial
        history = []
        for i, dt in enumerate(reference["dt"]):
            state = sim.step(state, dt, p, gear=True)
            history.append(state.deltas)
            assert np.all(state.deltas[~sim.free] == 0)
            target = reference[name][i]
            error = np.linalg.norm(state.deltas - target, axis=0)
            assert np.all(error < 2e-6 * np.linalg.norm(target, axis=0) + 1e-15)
        assert state.time == pytest.approx(0.003)
        histories[name] = np.stack(history)
        assert np.linalg.norm(sim.nodal(state.deltas)[:, 1:, :, 1]) > 1e-9
    delta = histories["transport"] - histories["ideal"]
    signal = reference["transport"] - reference["ideal"]

    def norm(a):
        return np.linalg.norm(a, axis=(0, 1))

    assert np.all(norm(signal) > 1e-12)
    assert np.all(norm(delta - signal) < 1e-6 * norm(signal) + 2e-15)
    with pytest.raises(ValueError, match="history"):
        sim.step(replace(state, previous_dt=-0.1), 0.1, gear=True)


def test_complete_model180_to_183_runs():
    """No common startup, discretization code, matrix assembly, or linear solver."""
    import hashlib

    digest = hashlib.sha256()
    for filename in ("helical.dat", "model180.in", "model183.in", "model183_ideal.in"):
        digest.update((DATA / filename).read_bytes())
    with np.load(DATA / "model183_run.npz") as f:
        reference = dict(f)
    assert reference["sha"] == "638fdb26833e6369143ccdd49384cefa8d14027b"
    assert reference["inputs_sha256"] == digest.hexdigest()

    sim = Stellarator(
        read_gvec(FILE), spectrum=Spectrum(3, 5), n_plane=12, f0=-2.4, jorek_compatibility=True
    )
    field, grad = sim.grid.potential(reference["chi"][..., None], -2.4)
    np.testing.assert_allclose(sim.vacuum, field, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(sim.grad_b2, grad, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(
        sim.nodal(sim.initial.values), reference["initial"], atol=2e-11, rtol=1e-10
    )

    physics = StellaratorPhysics(
        eta=1e-5,
        eta_ohmic=8e-6,
        visco=2e-6,
        d_perp=1e-6,
        d_par=2e-5,
        k_perp=1e-5,
        k_par=1e-3,
        visco_par=3e-6,
        visco_par_par=1e-5,
    )

    def relative(a, b, axes):
        # Independently normalize each field and step, including small ideal signals.
        signal = (b**2).sum(axis=axes)
        assert np.all(signal > 0)
        return np.sqrt(((a - b) ** 2).sum(axis=axes) / signal)

    runs = {}
    for case, p in (("transport", physics), ("ideal", StellaratorPhysics())):
        state = sim.initial
        increments = []
        for _ in range(3):
            state = sim.step(state, 0.001, p)
            increments.append(sim.nodal(state.deltas))
        runs[case] = np.stack(increments)
        assert np.max(relative(runs[case], reference[case], (1, 2, 3))) < 6e-5
        # Guard against errors hidden by the mean, including sine sign and plane phase.
        assert np.max(relative(runs[case], reference[case], (1, 3))) < 1e-3

    signal = reference["transport"] - reference["ideal"]
    assert np.all(np.sqrt((signal**2).sum(axis=(1, 2, 3))) > 1e-12)
    assert np.max(relative(runs["transport"] - runs["ideal"], signal, (1, 3))) < 2e-5
    with pytest.raises(ValueError, match="theta == 1"):
        sim.system(sim.initial, 0.001, StellaratorPhysics(), theta=0.5, gear=True)
