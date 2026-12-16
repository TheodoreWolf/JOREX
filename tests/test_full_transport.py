"""Driven and dissipative eight-field steps, including Hessian terms."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jorex.cli import _physics
from jorex.core.restart import load_restart
from jorex.io.checkpoint import compare_step
from jorex.models.model710 import FullMHD, batches, magnetic_field, sources
from jorex.models.reference.kink import kink_inputs
from jorex.physics.ohmic import current_density
from jorex.stepping.timestep import advance

DATA = Path(__file__).parent / "data"
TRANSPORT = {
    "viscosity": 1e-7,
    "d_perp": 1e-7,
    "d_parallel": 1e-5,
    "k_perp": 1e-7,
    "k_parallel": 1e-4,
}
DRIVEN = {
    "eta_num": 1e-9,
    "visco_num": 1e-10,
    "d_perp_num": 2e-10,
    "k_perp_num": 1e-10,
    "particles": 2e-7,
    "edge_particles": 1e-7,
    "heat": 3e-10,
    "heat_gaussians": ((1e-10, 0.4, 0.15),),
    "theta": 1.0,
    "zeta": 0.5,
}


THERMAL = dict(
    TRANSPORT, eta=1e-7, eta_t_dependent=True, viscosity_t_dependent=True, k_t_dependent=True
)
CASES = [
    ("transport", TRANSPORT, 1e-12),
    ("thermal", THERMAL, 1e-12),
    ("drift", {**TRANSPORT, "tau_ic": 1e-4}, 1e-12),
    ("heating", {**TRANSPORT, "eta_ohmic": 1e-5}, 1e-10),
    ("driven", DRIVEN, 2e-11),
]


@pytest.mark.parametrize("name, parameters, limit", CASES)
def test_fortran_kink_variant(name, parameters, limit):
    initial = load_restart(DATA / "kink_begin.h5")
    actual, solve = advance(initial, physics=FullMHD(two_rank=True, **parameters), batch_size=8)
    assert solve.iterations == 2
    errors = compare_step(actual, load_restart(DATA / f"kink_{name}.h5"), atol=limit, b1_rtol=1e-8)
    print(f"Model 710 {name} max_abs={errors}")


@pytest.mark.parametrize("name, parameters", [(name, p) for name, p, _ in CASES])
def test_fortran_transport_elements(name, parameters):
    """Axis, MPI interface and wall samples before constraints and solution."""
    state = load_restart(DATA / "kink_begin.h5")
    physics = FullMHD(two_rank=True, **parameters)
    data, _ = kink_inputs(
        state,
        two_rank=True,
        second=bool(physics.eta_ohmic or physics.hyperdiffusion),
        history=bool(physics.zeta),
    )
    subset = {key: arr[[2, 33, 69]] for key, arr in data.items()}
    _, matrix, rhs = next(batches(subset, state.tstep, physics, batch_size=8))
    bounds = {"atol": 2e-15, "rtol": 5e-14}
    with np.load(DATA / "kink_transport_systems.npz") as ref:
        np.testing.assert_allclose(matrix[:, ::17, ::19], ref[f"{name}_matrix"], **bounds)
        np.testing.assert_allclose(rhs, ref[f"{name}_rhs"], **bounds)


def test_ohmic_current_is_curl_of_field():
    # Vary all three potentials and the equilibrium field. Differentiate
    # B directly as a check of the expanded cylindrical second derivatives.
    def potentials(x):
        r, z, phi = x
        return jnp.array(
            [r**2 * z * jnp.sin(phi), r * z**2 * jnp.cos(phi), r**3 * z * jnp.sin(phi)]
        )

    def equilibrium(x):
        r, z, _ = x
        return 10 + r * z**2

    def jets(x):
        return jnp.zeros((4, 8)).at[1:, :3].set(jax.jacfwd(potentials)(x).T)

    def b(x):
        return magnetic_field(jets(x), x[0], equilibrium(x))

    x = jnp.array([2.0, 0.7, 0.4])
    r = x[0]
    br, bz, bp = jax.jacfwd(b)(x)
    expected = jnp.array([bp[1] - bz[2] / r, br[2] / r - bp[0] - b(x)[2] / r, bz[0] - br[1]])
    hessian = jax.jacfwd(jax.jacfwd(potentials))(x)
    q2 = hessian[:, jnp.array([0, 0, 1, 0, 1, 2]), jnp.array([0, 1, 1, 2, 2, 2])].T
    actual = jnp.array(current_density(jets(x), q2, r, jax.grad(equilibrium)(x)[None, :2]))
    np.testing.assert_allclose(actual[:, 0], expected, rtol=2e-15, atol=2e-15)


def test_source_profiles():
    p = FullMHD(
        particles=2,
        heat=4,
        particle_gaussians=((3.0, 1.0, 0.2),),
        heat_gaussians=((2.0, 0.5, 0.5),),
    )
    np.testing.assert_allclose(sources(1.0, p), [4.0, 2.0 + 2.0 / np.e], rtol=2e-15)
    with pytest.raises(ValueError, match="width"):
        FullMHD(heat_gaussians=((1, 0, -1),))


def test_case_parameters(tmp_path):
    path = DATA.parents[1] / "tools" / "kink710" / "driven.toml"
    assert _physics("kink_circ_710_mpi2", path) == FullMHD(two_rank=True, **DRIVEN)
    assert _physics("kink_circ_710", None) == FullMHD()
    assert _physics("tear_circ_199", None) is None
    with pytest.raises(ValueError, match="710"):
        _physics("tear_circ_199", path)
    path = tmp_path / "bad.toml"
    path.write_text("two_rank = false")
    with pytest.raises(ValueError, match="--case"):
        _physics("kink_circ_710_mpi2", path)
    path.write_text("eta_t_dependent = 1")
    with pytest.raises(TypeError, match="boolean"):
        _physics("kink_circ_710", path)
