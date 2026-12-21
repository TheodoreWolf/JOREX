"""Nonconsecutive physical harmonics on the full torus and a periodic sector."""

from dataclasses import replace
from functools import partial
from pathlib import Path

import jax
import numpy as np
import pytest

from jorex import (
    JorekHistory,
    PositivityError,
    advance,
    compare_physics,
    compare_step,
    harmonic_energies,
    initialize_from_namelist,
    load_namelist,
    load_restart,
    positive_bounds,
    sample_fields,
    write_checkpoint,
)
from jorex.core.elements import fourier_basis
from jorex.core.fourier import combine, differentiate, synthesize, validate_spectrum
from jorex.core.ordered_inputs import interpolate_planes

DATA = Path(__file__).parent / "data/trajectories"


def test_full_torus_sparse_replay():
    # The two repeated sectors in this independent JOREK capture let us
    # replay all four nonlinear steps on the full torus with odd n omitted.
    case = DATA / "nonlinear_710"
    sector = load_restart(case / "initial.h5")
    assert sector.mode_numbers == (0, 2, 4)
    state = replace(sector, n_period=1, modes=sector.mode_numbers, n_plane=2 * sector.n_plane)
    config = load_namelist(case / "input", state)
    with np.load(case / "reference.npz") as ref:
        for dt, time, energy, values in zip(
            config.timesteps, ref["times"], ref["energies"], ref["values"], strict=True
        ):
            state, info = advance(
                state, tstep=dt, batch_size=8, check_linear_residual=True, **config.solver_options
            )
            assert info.linear_residual.relative < 1.0e-7
            assert state.t_now == time
            expected = replace(state, values=values)
            sample = compare_physics(state, expected)
            assert sample.modes == sector.mode_numbers
            assert sample.magnetic_error.max() < 1.0e-3
            np.testing.assert_allclose(harmonic_energies(state), energy, rtol=1.0e-3, atol=0)


@pytest.mark.parametrize("packed,second", [(True, False), (False, True)])
def test_nonuniform_projection_and_derivatives(packed, second):
    # 0, 4 and 6 in a half torus occupy FFT bins 0, 2 and 3. No single
    # period can turn those indices into consecutive harmonics.
    modes, period, planes = (0, 4, 6), 2, 12
    rng = np.random.default_rng(267)
    phi = np.arange(planes) * 2 * np.pi / (planes * period)
    h, g, m = np.swapaxes(jax.vmap(lambda p: fourier_basis(p, 5, period, modes=modes))(phi), 0, 1)
    np.testing.assert_allclose(h[:, 1], np.cos(4 * phi), atol=1e-14)
    np.testing.assert_allclose(g[:, 4], 6 * np.cos(6 * phi), atol=1e-14)
    np.testing.assert_allclose(m[:, 3], -36 * np.cos(6 * phi), atol=1e-13)
    p, n, k, kn, nn = rng.normal(size=(5, planes, 2, 2))
    rp, rk = rng.normal(size=(2, planes, 2))
    terms = [(p, h, h), (n, h, g), (k, g, h), (kn, g, g)]
    if second:
        terms.append((nn, h, m))
    expected = sum(np.einsum("pij,pk,pl->ikjl", *term) for term in terms)
    rhs = rp.T @ h + rk.T @ g
    project = partial(combine, n_tor=5, n_period=period, modes=modes, packed=packed)
    inputs = p, n, k, kn, rp, rk, nn if second else None
    for a, b in (project(*inputs, xp=np), jax.jit(project)(*inputs)):
        np.testing.assert_allclose(a, expected.reshape(a.shape), atol=2e-12)
        np.testing.assert_allclose(b, rhs.ravel(), atol=1e-13)
    coeff = rng.normal(size=5)
    evaluate = partial(synthesize, n_plane=planes, n_period=period, modes=modes)
    np.testing.assert_allclose(jax.jacrev(evaluate)(coeff), h, atol=4e-15)
    for i, basis in enumerate((h, g, m)):
        np.testing.assert_allclose(evaluate(coeff, derivative=i), basis @ coeff, atol=1e-12)
    d = differentiate(coeff, period, modes=modes)
    np.testing.assert_allclose(evaluate(d), g @ coeff, atol=5e-14)


@pytest.mark.parametrize(
    "modes",
    [(2, 4, 6), (0, 4, 4), (0, 6, 4), (0, 4), (0, 3, 6), (0, 4.0, 6), (0, 2, 12), (0, True, 4)],
)
def test_invalid_physical_modes(modes):
    with pytest.raises(ValueError, match="modes|n_plane"):
        validate_spectrum(5, 12, 2, modes)


def test_period_and_unspecified_width(tmp_path):
    with pytest.raises(ValueError, match="n_period"):
        differentiate(np.zeros(5), 0, modes=(0, 1, 3))
    path = tmp_path / "input"
    path.write_text("&in1 n_plane=1 /")
    assert "n_plane" not in load_namelist(path, 199).ignored_keys
    with pytest.raises(ValueError, match="n_plane"):
        initialize_from_namelist(path, n_tor=3)


def test_sparse_startup_and_checkpoint(tmp_path):
    source = (DATA / "rectangle_199/startup.input").read_text()
    path = tmp_path / "input"
    path.write_text(source.replace("&in1", "&in1\n modes = 0,4,6\n n_period=2"))
    state, config = initialize_from_namelist(path, seeds={"psi": [1e-5, 0, 0, 2e-5]})
    assert (state.n_tor, state.n_plane, state.mode_numbers) == (5, 12, (0, 4, 6))
    assert "modes" not in config.ignored_keys
    assert load_namelist(path, state).physics == config.physics
    checkpoint = tmp_path / "sparse.h5"
    write_checkpoint(checkpoint, state)
    loaded = load_restart(checkpoint)
    assert loaded.modes == state.mode_numbers
    assert replace(loaded, modes=[0, 4, 6]).modes == state.mode_numbers
    with pytest.raises(ValueError, match="integer"):
        load_namelist(path, loaded, modes=(0.0, 4.0, 6.0))
    path.write_text(path.read_text().replace("0,4,6", "0.,4.,6."))
    with pytest.raises(ValueError, match="integer"):
        load_namelist(path, loaded)
    path.write_text(path.read_text().replace("0.,4.,6.", "0,4,6"))
    compare_step(loaded, state, atol=0)
    with pytest.raises(ValueError, match="compact"):
        JorekHistory(loaded, config)
    with pytest.raises(ValueError, match="modes"):
        load_namelist(path, replace(loaded, modes=None))
    with pytest.raises(ValueError, match="modes"):
        compare_step(loaded, replace(loaded, modes=None))
    with pytest.raises(ValueError, match="modes"):
        initialize_from_namelist(path, modes=[0, 2, 4])


def test_sparse_and_zero_padded_full_mhd_fields():
    base = load_restart(DATA / "nonlinear_710/initial.h5")
    with np.load(DATA / "nonlinear_710/reference.npz") as ref:
        state = replace(base, values=ref["values"][-1], modes=(0, 4, 6), n_plane=12)
    slots = [0, 3, 4, 5, 6]
    values = np.zeros((len(state.x), 7, 4, len(state.fields)))
    values[:, slots] = state.values
    dense = replace(state, modes=None, n_tor=7, values=values, deltas=np.zeros_like(values))
    exact = interpolate_planes(dense, second=True)
    actual = interpolate_planes(state, second=True)
    for name in ("eq_g", "eq_p", "eq_sp", "eq_tp", "eq_pp"):
        np.testing.assert_allclose(actual[name], exact[name], atol=1e-15)
    np.testing.assert_allclose(
        harmonic_energies(state), harmonic_energies(dense)[:, slots], rtol=1e-12
    )
    rz = [(10.51, 0.04), (9.64, 0.14)]
    for phi in (0.37, 1.09):
        np.testing.assert_allclose(
            sample_fields(state, rz, phi=phi).magnetic,
            sample_fields(dense, rz, phi=phi).magnetic,
            atol=1e-14,
        )


def test_positivity_uses_physical_modes():
    state = load_restart(DATA / "rectangle_199/initial.h5")
    values = np.zeros_like(state.values)
    values[:, 0, 0, -2:] = 1.0
    values[:, [1, 3], 0, -2] = 0.8
    # 1 + .8(cos x + cos 2x) stays positive. The odd modes share a
    # minimum at pi, where 1 + .8(cos x + cos 3x) is negative.
    state = replace(state, values=values)
    assert positive_bounds(state).density > 0
    with pytest.raises(PositivityError, match="Negative density"):
        positive_bounds(replace(state, modes=(0, 1, 3)))


def test_reduced_sparse_host_and_device_step(tmp_path):
    from jorex import ModeFamilies, prepare_stepper

    path = tmp_path / "reduced.input"
    path.write_text("""&in1
    n_r=4 n_z=4 r_begin=9 r_end=11 z_begin=-1 z_end=1
    nstep=1 tstep=0.001 modes=0,1,3
    Fprofile_file='F' Phi_file='phi' nu_phi_source=100.
    eta=1.d-3 visco=0. d_perp=0. zk_perp=0. zk_par=0.
    eta_t_dependent=.false. visco_t_dependent=.false.
    T_0=1.d-6 T_1=1.d-6 particlesource=0. heatsource=0.
    /
    """)
    (tmp_path / "F").write_text("0. 10.03\n1. 10.\n")
    (tmp_path / "phi").write_text("0 5.d-4\n1 0\n")
    state, config = initialize_from_namelist(
        path, seeds={"psi": [1e-5, 0, 0, 2e-5], "rho": [0, 0.001, 0.002, 0]}
    )
    options = {"physics": config.physics, "batch_size": 3, "gmres_rtol": 1e-11}
    expected, info = advance(state, device_assembly=False, check_linear_residual=True, **options)
    assert info.linear_residual.relative < 1e-7
    assert np.linalg.norm(expected.deltas[:, 3:]) > 1e-10
    groups = ModeFamilies.default(state.n_tor).with_subdomains(size=32, overlap=32)
    device = prepare_stepper(state, mode_families=groups, **options)
    assert device.modes == (0, 1, 3)
    _, delta = jax.jit(device.step)(state.values, state.deltas)
    np.testing.assert_allclose(delta, expected.deltas, atol=2e-12, rtol=1e-7)
