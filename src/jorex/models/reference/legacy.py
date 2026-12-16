"""Host-side reproduction of archived two-rank Model 710 references.

A missing upstream broadcast made the F profile depend on row ownership.
No ordinary namelist or standalone run requests these corrections. See
UPSTREAM_JOREK_ISSUES.md for the controlled comparison and source revision.
"""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...core.flux import _jit_circular_fluxes, limiter_edges
from ...core.fourier import validate_spectrum
from ...core.restart import Restart


class ArchivedDrive(NamedTuple):
    """Per-row overrides for the historical current drive and its gradient."""

    use_table: jax.Array
    flux_width: float | None

    def select(self, initial, f, df, tabulated_f, tabulated_df):
        rows = self.use_table[:, None, :]
        width = initial if self.flux_width is None else jnp.where(rows, self.flux_width, initial)
        return (
            width,
            jnp.where(rows, tabulated_f[..., None], f[..., None]),
            jnp.where(rows, tabulated_df[..., None], df[..., None]),
        )


def archived_drive(state, enabled, restart_width=None):
    """Prepare archived row ownership once from the host mesh."""
    if restart_width is not None:
        if not enabled or state.index_now < 1:
            raise ValueError("A separate flux width requires a two-rank restart")
        if not math.isfinite(restart_width) or restart_width <= 0:
            raise ValueError("Expected a finite, positive rank-one flux width")
    if not enabled:
        return None
    cut = (int(state.index.max()) + 1) // 2
    rows = state.index[state.vertex].reshape(-1, 16) >= cut
    return ArchivedDrive(jax.device_put(rows), restart_width)


def restart_flux_width(state: Restart) -> float | None:
    """Return rank one's flux width for a new two-rank Model 710 process.

    At index one JOREK broadcasts the live flux limits at startup.
    After advancing the index, only rank zero restores the original
    limits from the history. At all other restart indices the two
    initial widths coincide. Compute once per process, not per step.
    """
    if state.model != 710:
        raise ValueError("Restart flux normalization requires Model 710")
    if state.index_now != 1:
        return None
    validate_spectrum(state.n_tor, state.n_plane, state.n_period)
    axis, boundary, has_outer = _jit_circular_fluxes(
        state.values, state.x, state.vertex, state.size, limiter_edges(state)
    )
    if not bool(has_outer):
        raise ValueError("Expected at least one marked exterior boundary edge")
    axis_val, bound_val = float(axis), float(boundary)
    if not math.isfinite(axis_val) or not math.isfinite(bound_val) or not axis_val < bound_val:
        raise ValueError("Expected the magnetic axis below the boundary flux")
    width = bound_val - axis_val
    if not math.isfinite(width) or width <= 0:
        raise ValueError("Expected a finite, positive restart flux width")
    return width
