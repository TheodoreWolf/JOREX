"""The fixed input profiles of the upstream tear_circ_199 regression case."""

import jax.numpy as jnp

from ...physics.transport import transport
from ..model199 import Parameters, Profiles, _quadrature, _samples, element_system


def current_source(radius, psi, psi_axis, psi_bnd):
    """Evaluate current.f90 for this circular, unit-density equilibrium.

    The FF' and temperature coefficients are those of tear_circ_199/input.
    The tanh cutoff of FF' is identically one in binary64 on 0 <= psi_N <= 2.
    """
    width = psi_bnd - psi_axis
    normalized = jnp.clip((psi - psi_axis) / width, 0.0, 2.0)
    ffprime = 1.173 * (1 - normalized) + 0.5 / jnp.cosh(normalized - 10) ** 2 / width
    arg = normalized - 5
    dtemp = (
        (1e-6 - 1e-8)
        / width
        * (-0.8 * (0.5 - 0.5 * jnp.tanh(arg)) - (1 - 0.8 * normalized) * 0.5 / jnp.cosh(arg) ** 2)
    )
    return ffprime - radius**2 * dtemp


def tearing_fields(values, x, size):
    """Return R[s,t] and the six fields [s,t,plane,field] on the Gauss grid."""
    if values.shape != (4, 3, 4, 6):
        raise ValueError("tear_circ_199 needs 4 vertices, 3 harmonics, 4 degrees and 6 fields")
    test, rz, _ = _quadrature(x, size, 3, 4, 1)
    fields = _samples(test, values)[:, 0].reshape(4, 4, 4, 6)
    return rz[:, 0, 0].reshape(4, 4, 4)[:, :, 0], fields


def tearing_coefficients(values, x, size, psi_axis, psi_bnd):
    """Reconstruct transport and sources for the fixed 3000-unit restart step."""
    radius, fields = tearing_fields(values, x, size)
    coefficients = transport(fields[..., 5])
    # JOREK uses the first toroidal plane of psi for this frozen source.
    current = current_source(radius, fields[:, :, 0, 0], psi_axis, psi_bnd)
    params = Parameters(
        dt=3000.0,
        dt_prev=3000.0,
        theta=0.5,
        zeta=0.0,
        f0=10.0,
        eta=coefficients.eta_T,
        eta_num=0.0,
        visco=coefficients.visco_T,
        eta_ohmic=coefficients.eta_T_ohm,
        d_par=0.0,
        d_perp=1e-7,
        zk_par=1.0,
        zk_perp=1e-7,
    )
    profiles = Profiles(
        current=current[..., None],
        deta_dT=coefficients.deta_dT,
        dvisco_dT=coefficients.dvisco_dT,
        deta_ohmic_dT=coefficients.deta_dT_ohm,
    )
    return params, profiles


def tearing_element(values, deltas, x, size, psi_axis, psi_bnd):
    """Return the local matrix and RHS before boundary conditions and assembly.

    The flux limits must be those used by the equilibrium at assembly time.
    They may differ from the last diagnostic entries in the input restart.
    """
    params, profiles = tearing_coefficients(values, x, size, psi_axis, psi_bnd)
    return element_system(values, deltas, x, size, params, profiles)
