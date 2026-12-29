from pathlib import Path

import numpy as np
import pytest


def pytest_addoption(parser):
    group = parser.getgroup("JOREK parity")
    group.addoption("--require-gpu", action="store_true", help="Fail if JAX defaults to CPU")
    group.addoption(
        "--public-steps",
        type=int,
        metavar="N",
        help="Run up to N steps of each selected public JOREK comparison on a large GPU",
    )
    group.addoption("--jorek-src", type=Path, help="JOREK source tree for live Fortran tests")
    group.addoption(
        "--restart", type=Path, help="Also compare a model 199 element from this HDF5 file"
    )


def pytest_configure(config):
    steps = config.getoption("--public-steps")
    if steps is not None and steps <= 0:
        raise pytest.UsageError("--public-steps must be positive")
    if config.getoption("--restart") and not config.getoption("--jorek-src"):
        raise pytest.UsageError("--restart requires --jorek-src")


@pytest.fixture(scope="session")
def synthetic_element():
    """Curved element with all three harmonics and variable time-step history."""
    from jorex.models.model199 import Parameters

    # Positions, s and t tangents and mixed derivative at each vertex.
    # The size array maps these derivatives to inward Bézier control offsets.
    x = np.array(
        [
            [[2.00, -0.30], [0.55, 0.02], [0.05, 0.41], [0.03, 0.02]],
            [[2.50, -0.28], [0.45, 0.02], [0.08, 0.43], [0.03, 0.02]],
            [[2.58, 0.18], [0.48, 0.04], [0.08, 0.49], [0.03, 0.02]],
            [[2.05, 0.14], [0.58, 0.04], [0.05, 0.47], [0.03, 0.02]],
        ]
    )
    ds = np.array([1, -1, -1, 1]) / 3
    dt = np.array([1, 1, -1, -1]) / 3
    size = np.column_stack([np.ones(4), ds, dt, ds * dt])
    rng = np.random.default_rng(199)
    values = rng.uniform(-0.025, 0.025, (4, 3, 4, 6))
    values[:, 0, 0, :] += [0.3, 0.02, -0.4, 0.05, 1.1, 0.8]
    deltas = rng.uniform(-0.002, 0.002, values.shape)
    params = Parameters(
        dt=0.03,
        dt_prev=0.04,
        theta=0.75,
        zeta=0.25,
        f0=2.3,
        eta=0.007,
        eta_num=0.0003,
        visco=0.005,
        eta_ohmic=0.006,
        d_par=0.12,
        d_perp=0.004,
        zk_par=0.28,
        zk_perp=0.008,
    )
    # Shared across the suite and the live probe. Tests that need to change
    # an input must work on a copy so that run order cannot affect parity.
    for array in (values, deltas, x, size):
        array.flags.writeable = False
    return values, deltas, x, size, params


def pytest_sessionstart(session):
    if session.config.getoption("--require-gpu"):
        import os

        import jax

        gpus = [d for d in jax.local_devices() if d.platform == "gpu"]
        needed = int(os.environ.get("JOREX_REQUIRE_GPUS", "1"))
        if len(gpus) < needed:
            raise pytest.UsageError(
                f"Expected at least {needed} local GPU(s), got {jax.local_devices()}"
            )
        print(f"JAX {jax.__version__} on {len(gpus)}x {gpus[0].device_kind}")
