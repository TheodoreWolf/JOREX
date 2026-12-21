"""Prescribed kinetic runaway electron moments for Model 600."""

from typing import NamedTuple

import h5py
import jax
import jax.numpy as jnp
import numpy as np

from ..core.fourier import synthesize
from ..core.restart import _read
from . import projected


class _RunawayPoint(NamedTuple):
    pressure_s: jax.Array
    pressure_t: jax.Array
    j_phi: jax.Array


class RunawayMoments(NamedTuple):
    """JOREK REP auxiliary fields after projection onto the fluid mesh.

    Each field has the same (node, harmonic, degree) layout as one column
    of Restart.values. Use normalized pressures and the signed j_Phi in
    the same convention as zj. The fluid solve holds these inputs fixed.
    """

    p_par: jax.Array
    p_perp: jax.Array
    j_phi: jax.Array

    @classmethod
    def from_restart(cls, path, *, indices: tuple[int, int, int]):
        """Read P_par, P_perp and j_Phi by their one-based JOREK coupling indices.

        JOREK assigns these at runtime and does not store the names in HDF5.
        Read the indices from the original run's coupling variable log.
        """
        with h5py.File(path, "r") as file:
            if _read(file, "jorek_model", integer=True) != 600:
                raise ValueError("Prescribed runaway moments require Model 600")
            count = _read(file, "n_aux_var", integer=True)
            if (
                len(indices) != 3
                or any(type(i) is not int or not 1 <= i <= count for i in indices)
                or len(set(indices)) != 3
            ):
                raise ValueError("Expected three distinct one-based runaway coupling indices")
            nodes = _read(file, "n_nodes", integer=True)
            harmonics = _read(file, "n_tor", integer=True)
            aux = file.get("aux_values")
            if aux is None or aux.shape != (count, 4, harmonics, nodes):
                raise ValueError("Expected cubic Model 600 aux_values in the restart")
            # The Fortran HDF5 driver reverses the axes seen by h5py.
            moments = cls(*(np.ascontiguousarray(aux[i - 1].T) for i in indices))
        moments.validate()
        return moments

    def validate(self):
        projected.validate(self, "runaway")

    def check_shape(self, nodes, harmonics):
        projected.check_shape(self, "runaway", nodes, harmonics)

    def _sample(self, vertex, h, n_tor, n_plane, n_period, modes):
        """Interpolate pressure derivatives and current on every toroidal plane."""
        if vertex is None:
            self.check_shape(4, n_tor)

        def coefficients(field):
            return projected.coefficients(field, vertex, n_tor)

        pressure = coefficients(self.p_par) + coefficients(self.p_perp)
        slots = jnp.stack(
            (h[:, 1] @ pressure, h[:, 2] @ pressure, h[:, 0] @ coefficients(self.j_phi))
        )
        return _RunawayPoint(*synthesize(slots, n_plane, n_period, modes=modes))
