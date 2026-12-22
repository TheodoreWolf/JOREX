"""Host Model 199 free-boundary steps with resistive STARWALL or CARIDDI response."""

from dataclasses import dataclass, replace
from numbers import Real
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from ..core.elements import _cubic_line, gauss4
from ..core.flux import (
    _TANGENT,
    _axis_flux,
    _boundary_candidates,
    _diverted_locations,
    _profile_geometry,
    flux_search,
)
from ..core.fourier import validate_spectrum
from ..core.restart import Restart, _read, load_restart
from ..io.cariddi import CariddiResponse
from ..io.starwall import StarwallResponse, _boundary
from ..models.model199 import ReducedMHD
from ..physics.two_temperature import _AMU, _MU_ZERO
from ..solvers.assembly import assemble, unpack_increment
from ..solvers.linear import LinearSolveError
from .timestep import _reduced_batches


def _wall_minimum(psi, z, edges, saddles):
    """Test for limiter contact between the nulls, including between vertices."""
    (_, f1, f2), (_, t1, t2), _ = _boundary_candidates(psi, edges)
    left = jnp.arange(4)
    right = (left + 1) % 4
    values = jnp.stack((psi[:, left, 0], psi[:, right, 0], f1, f2))
    points = jnp.stack((jnp.zeros_like(t1), jnp.ones_like(t1), t1, t2))
    nodes = jnp.stack((left, right), axis=1)
    degrees = jnp.stack((jnp.zeros_like(left), _TANGENT), axis=1)
    coeff = z[:, nodes[:, :, None], degrees[:, None, :]]
    line = jax.vmap(_cubic_line)(jnp.clip(points.ravel(), 0, 1))[:, 0]
    height = jnp.einsum("kesvd,esvd->kes", line.reshape(*points.shape, 2, 2), coeff)
    # For a candidate below the active saddle, get_psi_n reflects flux
    # above the separatrix on the private side of either X-point.
    (_, zl, lower), (_, zu, upper) = saddles
    private = ((lower != 0) & (height < zl)) | ((upper != 0) & (height > zu))
    return jnp.min(jnp.where(edges & ~private, values, jnp.inf))


@jax.jit
def _diverted_fluxes(psi, rz, edges, seeds, axis_cells):
    locations, saddles = _diverted_locations(psi, rz, seeds, include_saddles=True)
    # Match find_axis's Gauss-point gradient ranking within the polar
    # patch. Searching the entire grid can converge to a saddle instead.
    axis = _axis_flux(psi[axis_cells], rz[axis_cells])
    wall = _wall_minimum(psi, rz[..., 1], edges, saddles)
    bound = jnp.minimum(wall, locations[3])
    # Private-flux reflection uses each saddle in the new normalization,
    # even if the wall has taken over as the last closed surface.
    offset = (saddles[:, 0] - 1) * (locations[3] - locations[0])
    normalized = (locations[3] - axis + offset) / (bound - axis)
    return axis, bound, saddles.at[:, 0].set(normalized)


def _vacuum_geometry(state):
    if state.regions is None:
        return _profile_geometry(state)
    seeds = flux_search(state)
    axis, bound, saddles = jax.device_get(
        _diverted_fluxes(
            state.values[state.vertex, 0, :, 0] * state.size,
            state.x[state.vertex] * state.size[..., None],
            state.boundary_regions != 0,
            seeds,
            seeds[seeds[:, 2] == 0, 0],
        )
    )
    if not np.isfinite([axis, bound]).all() or not axis < bound:
        raise ValueError("Expected the magnetic axis below the active boundary flux")
    return float(axis), float(bound), saddles


@dataclass(frozen=True, eq=False)
class VacuumState:
    """Plasma and matching staggered JOREK wall histories after a solve."""

    plasma: Restart
    wall_curr: np.ndarray
    dwall_curr: np.ndarray
    old_dpsibnd_vec: np.ndarray
    restart_history: bool = False

    def fluxes(self):
        """Current axis and last closed surface fluxes used for the next step."""
        return _vacuum_geometry(self.plasma)[:2]


def _interface(state, response):
    """Gather indices and the trace mass matrix in response order."""
    if state.refinement is not None:
        raise ValueError("Free-boundary evolution does not support cubic refinement")
    if (
        state.values.shape != (len(state.x), state.n_tor, 4, len(state.fields))
        or state.deltas.shape != state.values.shape
    ):
        raise ValueError("Plasma fields do not match the mesh and spectrum")
    numbers = validate_spectrum(state.n_tor, state.n_plane, state.n_period, state.modes)
    physical = [1] + [slot for n in numbers[1:] for slot in (2 * n, 2 * n + 1)]
    if not set(response.i_tor).issubset(physical):
        raise ValueError("Vacuum i_tor contains harmonics outside the plasma spectrum")
    slots = np.array([physical.index(i) for i in response.i_tor])
    nodes, directions, ends, size = _boundary(state)
    if len(ends) != response.n_bnd or len(nodes) != response.n_bnd_nodes:
        source = "STARWALL" if isinstance(response, StarwallResponse) else "CARIDDI"
        raise ValueError(
            f"{source} n_bnd or node count does not match mesh edges and corners "
            f"(expected {response.n_bnd} edges and {response.n_bnd_nodes} nodes, "
            f"got {len(ends)} and {len(nodes)})"
        )
    if state.regions is None and np.any(state.boundary == 3):
        # A raw v2 copy of a diverted grid still has the four local frames
        # at each null. Treating it as a limiter would normalize to a dome.
        values = state.index[:, 0]
        corners = values[state.vertex]
        collapsed = corners[corners == np.roll(corners, -1, axis=1)]
        frames = np.flatnonzero(np.bincount(values) == 4)
        if collapsed.size and np.setdiff1d(frames, collapsed).size:
            raise ValueError("Diverted vacuum coupling requires physical region labels")
    # H1 includes the inward Bézier offsets. dA is arc length times the
    # unnormalized toroidal plane sum, with no factor of major radius.
    q, weights = gauss4()
    basis = np.asarray(jax.vmap(_cubic_line)(q))
    coords = state.x[nodes[:, None], directions]
    tangent = np.einsum("qvd,evd,evdi->eqi", basis[:, 1], size, coords[ends])
    speed = np.linalg.norm(tangent, axis=2)
    if not np.all(np.isfinite(speed) & (speed > 0)):
        raise ValueError("Degenerate vacuum boundary edge")
    line = (basis[None, :, 0] * size[:, None]).reshape(len(ends), 4, 4)
    local = np.einsum("eqi,eq,eqj->eij", line, speed * np.asarray(weights), line)
    # Orthogonality gives n_plane for the mean and n_plane/2 for each pair.
    ids = np.arange(len(response.ee)).reshape(len(nodes), len(slots), 2)
    edge_ids = ids[ends].transpose(0, 2, 1, 3).reshape(len(ends), len(slots), 4)
    values = (
        local[:, None] * np.where(slots == 0, state.n_plane, state.n_plane / 2)[None, :, None, None]
    )
    rows, cols = np.broadcast_arrays(edge_ids[..., None], edge_ids[:, :, None, :])
    mass = coo_matrix((values.ravel(), (rows.ravel(), cols.ravel())), shape=response.ee.shape)
    trace = np.broadcast_arrays(nodes[:, None, None], slots[None, :, None], directions[:, None, :])
    return tuple(a.ravel() for a in trace), mass.tocsr()


def _finite(array, name):
    if np.asarray(array).dtype.kind not in "iuf":
        raise ValueError(f"Expected real {name}")
    result = np.array(array, dtype=np.float64, copy=True)
    if not np.isfinite(result).all():
        raise ValueError(f"Expected finite {name}")
    result.flags.writeable = False
    return result


@dataclass(frozen=True, eq=False)
class FreeBoundary:
    """Prescribe PF and optional CARIDDI RMP sources on a common JOREK time grid.

    Columns are ordered within each coil group, in file-convention ampere-turns.
    Diagnostic coils have zero imposed current. All wall modes remain coupled.
    """

    response: StarwallResponse | CariddiResponse
    times: np.ndarray
    pf_currents: np.ndarray
    central_density: float = 1.0
    central_mass: float = 2.01410177811
    wall_resistivity_fact: float = 1.0
    rmp_currents: np.ndarray | None = None

    def __post_init__(self):
        if not isinstance(self.response, (StarwallResponse, CariddiResponse)):
            raise TypeError("Expected a STARWALL or CARIDDI response")
        times = _finite(self.times, "PF times")
        currents = _finite(self.pf_currents, "PF currents")
        if times.ndim != 1 or len(times) < 2 or not np.all(np.diff(times) > 0):
            raise ValueError("Expected strictly increasing PF times")
        sr = self.response
        n_pf = len(sr.pf_indices) if isinstance(sr, CariddiResponse) else len(sr.coil_names)
        if currents.shape != (len(times), n_pf):
            raise ValueError("Expected one PF current column per PF coil")
        if self.rmp_currents is not None:
            rmp = _finite(self.rmp_currents, "RMP currents")
            if not isinstance(sr, CariddiResponse) or rmp.shape != (
                len(times),
                len(sr.rmp_indices),
            ):
                raise ValueError("Expected one RMP current column per CARIDDI RMP coil")
            object.__setattr__(self, "rmp_currents", rmp)
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "pf_currents", currents)
        for key in ("central_density", "central_mass", "wall_resistivity_fact"):
            x = getattr(self, key)
            if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) or x < 0:
                raise ValueError(f"Expected finite nonnegative {key}")
            if key != "wall_resistivity_fact" and x == 0:
                raise ValueError(f"Expected positive {key}")

    def currents_at(self, time):
        """Return imposed I_coils at step start in response.coil_names order."""
        if not self.times[0] <= time <= self.times[-1]:
            raise ValueError("Step starts outside the coil time trace")

        def sample(currents):
            return np.array([np.interp(time, self.times, column) for column in currents.T])

        pf = sample(self.pf_currents)
        sr = self.response
        if isinstance(sr, StarwallResponse):
            return pf
        sources = np.zeros(len(sr.coil_names))
        sources[sr.pf_indices] = pf
        if self.rmp_currents is not None:
            sources[sr.rmp_indices] = sample(self.rmp_currents)
        return sources

    def initialize(self, plasma: Restart, *, wall_curr=None) -> VacuumState:
        """Switch on coupling with zero history and optional normalized wall potentials."""
        if plasma.model != 199:
            raise ValueError("Free-boundary evolution requires Model 199")
        _interface(plasma, self.response)
        self.currents_at(plasma.t_now)
        zeros = np.zeros_like(self.response.yy)
        current = zeros.copy() if wall_curr is None else _finite(wall_curr, "wall_curr")
        if current.shape != zeros.shape:
            raise ValueError("Incorrect wall_curr shape")
        return VacuumState(plasma, current, zeros, np.zeros(len(self.response.ee)))

    def restart(self, path: str | Path) -> tuple["FreeBoundary", VacuumState]:
        """Resume a JOREK HDF5 run, including the source offsets of a new process.

        Use the returned drive for all subsequent steps. The same response,
        geometry and coil order must be supplied as in the original run.
        """
        plasma = load_restart(path, allow_freeboundary=True)
        sr = self.response
        with h5py.File(path, "r") as file:
            for key in ("freeboundary", "resistive_wall"):
                if key not in file or file[key].shape != (1,) or file[key][0] != b"T":
                    raise ValueError(f"Expected {key} in the coupled JOREK restart")
            for key, n in (
                ("n_wall_curr", len(sr.yy)),
                ("n_dof_starwall", len(sr.ee)),
                ("n_coils", len(sr.coil_names)),
            ):
                if _read(file, key, integer=True) != n:
                    raise ValueError(f"Restart {key} does not match the vacuum response")
            wall = _read(file, "wall_curr", sr.yy.shape)
            dwall = _read(file, "dwall_curr", sr.yy.shape)
            old = _read(file, "old_dpsibnd_vec", (len(sr.ee),))
            saved = _read(file, "I_coils", (len(sr.coil_names),)) if sr.coil_names else np.empty(0)
        state = replace(
            self.initialize(plasma, wall_curr=wall),
            dwall_curr=dwall,
            old_dpsibnd_vec=old,
            restart_history=True,
        )
        # coil_current_source initializes delta_Icoils_0 once per process.
        # I_coils in the restart is the source from the last step's start.
        offset = saved - self.currents_at(plasma.t_now)
        if isinstance(sr, StarwallResponse):
            return replace(self, pf_currents=self.pf_currents + offset), state
        if np.any(offset[sr.diag_indices]):
            raise ValueError("Unsupported diagnostic coil source in CARIDDI restart")
        rmp = self.rmp_currents
        if sr.rmp_indices:
            if rmp is None:
                rmp = np.zeros((len(self.times), len(sr.rmp_indices)))
            rmp = rmp + offset[sr.rmp_indices]
        return replace(
            self, pf_currents=self.pf_currents + offset[sr.pf_indices], rmp_currents=rmp
        ), state

    def _wall_step(self, state, physics, dt, trace):
        """Evolve the stored wall history, then eliminate the next wall increment."""
        sr, plasma = self.response, state.plasma
        psi = plasma.values[(*trace, 0)]
        dpsi = plasma.deltas[(*trace, 0)]
        y, dy, old = state.wall_curr, state.dwall_curr, state.old_dpsibnd_vec
        for data, expected in ((y, sr.yy), (dy, sr.yy), (old, psi)):
            if np.shape(data) != expected.shape or not np.isfinite(data).all():
                raise ValueError("Incompatible or non-finite wall history")

        source = sr.coil_to_wall @ (_MU_ZERO * self.currents_at(plasma.t_now))
        density = self.central_density * 1e20 * self.central_mass * _AMU
        eta = self.wall_resistivity_fact * sr.eta_thin_w * np.sqrt(density / _MU_ZERO)
        # update_response uses the input zeta even when the plasma Gear
        # coefficients change at a timestep block boundary.
        zeta = physics.zeta
        decay = dt * eta * sr.yy
        denom = 1 + zeta + physics.theta * decay
        b = -decay / denom
        c = zeta / denom
        a = -(1 + zeta) / denom
        induced = sr.ye @ dpsi
        if plasma.index_now == 0:
            dy = np.zeros_like(y)
        else:
            dy = b * (y - source) + c * (dy + sr.ye @ old) + a * induced
        y = y + dy
        # JOREK's E = EE + EY A with A already negative. The RHS combines
        # H psi, J dpsi, F Y, G dY and the imposed coil source V Y0.
        tangent = sr.ee + sr.ey @ (a[:, None] * sr.ye)
        load = sr.ee @ psi + sr.ey @ (y + b * (y - source) + c * (dy + induced))
        if not all(np.isfinite(a).all() for a in (tangent, load, y, dy, dpsi)):
            raise LinearSolveError("Non-finite vacuum response")
        return tangent, load, y, dy, dpsi

    def advance(
        self, state: VacuumState, *, physics: ReducedMHD, tstep=None, batch_size=8
    ) -> VacuumState:
        """Solve one coupled linearized MHD step on the host without mutating state."""
        plasma = state.plasma
        if (
            plasma.model != 199
            or not isinstance(physics, ReducedMHD)
            or physics.layout != plasma.layout
        ):
            raise ValueError("Free-boundary evolution requires Model 199 physics")
        if physics.linear_run:
            raise ValueError("Cannot freeze n=0 with PF-driven free-boundary evolution")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Expected a positive integer batch size")
        dt = plasma.tstep if tstep is None else tstep
        if isinstance(dt, bool) or not isinstance(dt, Real) or not np.isfinite(dt) or dt <= 0:
            raise ValueError("Expected a positive finite timestep")
        time = plasma.t_now + dt
        if not np.isfinite(time) or time <= plasma.t_now:
            raise ValueError("The timestep must advance time to a finite value")
        previous_dt = plasma.tstep if plasma.index_now else dt
        if state.restart_history:
            # jorek2_main reconstructs the Gear history once from xtime.
            if plasma.index_now <= 1:
                previous_dt = dt
            elif plasma.restart_tstep is not None:
                previous_dt = plasma.restart_tstep
        if not np.isfinite(previous_dt) or previous_dt <= 0:
            raise ValueError("Expected a positive finite previous timestep")
        plasma = replace(plasma, tstep=float(dt))
        trace, mass = _interface(plasma, self.response)
        tangent, load, y, dy, dpsi = self._wall_step(state, physics, dt, trace)

        # Restore just the unpenalized psi and zj diagonal values selected by
        # is_freebound. All other wall and axis constraints remain in force.
        width = len(plasma.fields) * plasma.n_tor
        nodes, slots, degrees = trace
        psi = plasma.index[nodes, degrees] * width + slots
        current = psi + 2 * plasma.n_tor
        free = np.concatenate((psi, current))
        diagonal = np.empty((int(plasma.index.max()) + 1, width))
        local = _reduced_batches(
            plasma, physics, previous_dt, batch_size, geometry=_vacuum_geometry(plasma)
        )
        matrix, rhs = assemble(
            plasma, local, fix_axis_nodes=physics.fix_axis_nodes, diagonal_out=diagonal
        )
        matrix = matrix.tocsr()
        constrained = matrix.diagonal()
        constrained[free] = diagonal.ravel()[free]
        matrix.setdiag(constrained)

        # Each corner has two trace values mapping to one plasma degree.
        # COO sums the repeated row/column pairs. Scatter-add the load too.
        rows, cols = np.broadcast_arrays(current[:, None], psi[None, :])
        block = coo_matrix(
            (-(mass @ tangent).ravel(), (rows.ravel(), cols.ravel())), shape=matrix.shape
        )
        matrix = (matrix + block).tocsc()
        matrix.eliminate_zeros()
        np.add.at(rhs, current, mass @ load)
        if not np.isfinite(rhs).all() or not np.isfinite(matrix.data).all():
            raise LinearSolveError("Non-finite coupled free-boundary system")
        # solve_mumps_all scales each column by its largest absolute entry.
        # One residual correction reduces sensitivity to the pivot ordering.
        scale = np.maximum(abs(matrix).max(axis=0).toarray().ravel(), 1e-20)
        matrix.data /= np.repeat(scale, np.diff(matrix.indptr))
        try:
            # Flux patches have nonlocal seams and place some wall nodes
            # early in storage order. Eliminate low-degree rows first.
            if plasma.regions is not None:
                lu = splu(matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.01)
            else:
                lu = splu(matrix, permc_spec="NATURAL")
            scaled = lu.solve(rhs)
            scaled += lu.solve(rhs - matrix @ scaled)
            increment = scaled / scale
        except RuntimeError as exc:
            raise LinearSolveError("Coupled free-boundary factorization failed") from exc
        delta = unpack_increment(plasma, increment)
        values = plasma.values + delta
        if not np.isfinite(values).all():
            raise LinearSolveError("Non-finite free-boundary solution")
        elapsed = time - plasma.t_now
        updated = replace(
            plasma,
            values=values,
            deltas=delta,
            index_now=plasma.index_now + 1,
            t_now=time,
            restart_tstep=elapsed if plasma.index_now and elapsed != dt else None,
        )
        return VacuumState(updated, y, dy, dpsi)
