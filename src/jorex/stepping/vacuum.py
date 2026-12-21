"""Host Model 199 free-boundary steps with JOREK's resistive STARWALL response."""

from dataclasses import dataclass, replace
from numbers import Real

import jax
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from ..core.elements import _cubic_line, gauss4
from ..core.fourier import validate_spectrum
from ..core.restart import Restart
from ..io.starwall import StarwallResponse, _boundary
from ..models.model199 import ReducedMHD
from ..physics.two_temperature import _AMU, _MU_ZERO
from ..solvers.assembly import assemble, unpack_increment
from ..solvers.linear import LinearSolveError
from .timestep import _reduced_batches


@dataclass(frozen=True, eq=False)
class VacuumState:
    """Plasma and matching staggered JOREK wall histories after a solve."""

    plasma: Restart
    wall_curr: np.ndarray
    dwall_curr: np.ndarray
    old_dpsibnd_vec: np.ndarray


def _interface(state, response):
    """Gather indices and the trace mass matrix in STARWALL order."""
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
        raise ValueError("STARWALL i_tor contains harmonics outside the plasma spectrum")
    slots = np.array([physical.index(i) for i in response.i_tor])
    nodes, directions, ends, size = _boundary(state)
    if len(ends) != response.n_bnd:
        raise ValueError("STARWALL n_bnd does not match the mesh")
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
    """Prescribe PF sources (ampere-turns) on a common grid in JOREK time."""

    response: StarwallResponse
    times: np.ndarray
    pf_currents: np.ndarray
    central_density: float = 1.0
    central_mass: float = 2.01410177811
    wall_resistivity_fact: float = 1.0

    def __post_init__(self):
        if not isinstance(self.response, StarwallResponse):
            raise TypeError("Expected a STARWALL response")
        times = _finite(self.times, "PF times")
        currents = _finite(self.pf_currents, "PF currents")
        if times.ndim != 1 or len(times) < 2 or not np.all(np.diff(times) > 0):
            raise ValueError("Expected strictly increasing PF times")
        if currents.shape != (len(times), len(self.response.coil_names)):
            raise ValueError("Expected one PF current column per STARWALL coil")
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "pf_currents", currents)
        for key in ("central_density", "central_mass", "wall_resistivity_fact"):
            x = getattr(self, key)
            if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) or x < 0:
                raise ValueError(f"Expected finite nonnegative {key}")
            if key != "wall_resistivity_fact" and x == 0:
                raise ValueError(f"Expected positive {key}")

    def currents_at(self, time):
        """Sample the imposed PF source at the beginning of a plasma step."""
        if not self.times[0] <= time <= self.times[-1]:
            raise ValueError("Step starts outside the PF time trace")
        return np.array([np.interp(time, self.times, column) for column in self.pf_currents.T])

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

    def _wall_step(self, state, physics, dt, trace):
        """Evolve the stored wall history, then eliminate the next wall increment."""
        sr, plasma = self.response, state.plasma
        psi = plasma.values[(*trace, 0)]
        dpsi = plasma.deltas[(*trace, 0)]
        y, dy, old = state.wall_curr, state.dwall_curr, state.old_dpsibnd_vec
        for data, expected in ((y, sr.yy), (dy, sr.yy), (old, psi)):
            if np.shape(data) != expected.shape or not np.isfinite(data).all():
                raise ValueError("Incompatible or non-finite wall history")

        source = sr.pf_to_wall @ (_MU_ZERO * self.currents_at(plasma.t_now))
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
            raise LinearSolveError("Non-finite STARWALL response")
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
        local = _reduced_batches(plasma, physics, previous_dt, batch_size)
        matrix, rhs = assemble(
            plasma, local, fix_axis_nodes=physics.fix_axis_nodes, diagonal_out=diagonal
        )
        matrix = matrix.tocsr()
        constrained = matrix.diagonal()
        constrained[free] = diagonal.ravel()[free]
        matrix.setdiag(constrained)

        # The nonlocal trace block generally extends beyond the element graph.
        rows, cols = np.broadcast_arrays(current[:, None], psi[None, :])
        block = coo_matrix(
            (-(mass @ tangent).ravel(), (rows.ravel(), cols.ravel())), shape=matrix.shape
        )
        matrix = (matrix + block).tocsc()
        matrix.eliminate_zeros()
        rhs[current] += mass @ load
        if not np.isfinite(rhs).all() or not np.isfinite(matrix.data).all():
            raise LinearSolveError("Non-finite coupled free-boundary system")
        # solve_mumps_all scales each column by its largest absolute entry.
        # One residual correction reduces sensitivity to the pivot ordering.
        scale = np.maximum(abs(matrix).max(axis=0).toarray().ravel(), 1e-20)
        matrix.data /= np.repeat(scale, np.diff(matrix.indptr))
        try:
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
