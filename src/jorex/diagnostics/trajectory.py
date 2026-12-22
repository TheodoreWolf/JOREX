"""Physics comparisons for free-running JOREX and JOREK trajectories."""

from dataclasses import dataclass, replace

import numpy as np

from ..core.elements import gauss4
from ..core.ordered_inputs import _quadrature
from ..core.restart import Restart
from .energies import modal_energies
from .magnetic import magnetic_comparison


def _relative(difference, scale):
    """Equal zero signals agree. A spurious finite signal is an error."""
    out = np.where(difference == 0, 0.0, np.inf)
    return np.divide(abs(difference), abs(scale), out=out, where=scale != 0)


def _field_errors(actual, reference):
    """Relative volume L² norms for flow, auxiliary, thermodynamic and species fields."""
    h, hs, ht = _quadrature()[1][:3]
    v = reference.vertex
    size = reference.size.reshape(len(v), 16)
    rz = reference.x[v].reshape(len(v), 16, 2) * size[..., None]
    r = h @ rz[..., 0, None]
    dr, dz = hs @ rz, ht @ rz
    jac = dr[..., 0] * dz[..., 1] - dr[..., 1] * dz[..., 0]
    w = np.asarray(gauss4()[1])
    volume = (r[..., 0] * jac) * np.outer(w, w).ravel()

    def norm(field):
        c = field[v].transpose(0, 1, 3, 2, 4).reshape(len(v), 16, -1)
        q = (h @ (c * size[..., None])).reshape(len(v), 16, -1, field.shape[-1])
        square = q[:, :, 0] ** 2 + 0.5 * np.sum(q[:, :, 1:] ** 2, axis=2)
        return np.sqrt(np.sum(volume[..., None] * square, axis=(0, 1)))

    layout = reference.layout
    columns = layout.thermal_indices
    if layout.vpar is not None:
        columns = (*columns, layout.vpar)
    if layout.rhon is not None:
        columns = (*columns, layout.rhon)
    if layout.rhoimp is not None:
        columns = (*columns, layout.rhoimp)
    flow = (3, 4, 5) if layout.full_mhd else (1, 2, 3)
    all_columns = (*columns, *flow)
    ref_fields = reference.values[..., all_columns]
    diff_norms = norm(actual.values[..., all_columns] - ref_fields)
    ref_norms = norm(ref_fields)
    n_scalar = len(columns)
    scalar = _relative(diff_norms[:n_scalar], ref_norms[:n_scalar])
    if layout.full_mhd:
        velocity = float(
            _relative(np.linalg.norm(diff_norms[n_scalar:]), np.linalg.norm(ref_norms[n_scalar:]))
        )
        return scalar, velocity, None, None, None
    reduced = _relative(diff_norms[n_scalar:], ref_norms[n_scalar:])
    return scalar, None, float(reduced[0]), float(reduced[1]), float(reduced[2])


@dataclass(frozen=True)
class PhysicsSample:
    """Observables at one physical time. Energy rows are magnetic and kinetic."""

    time: float
    modes: tuple[int, ...]
    trial: np.ndarray
    reference: np.ndarray
    magnetic_error: np.ndarray
    thermal_error: np.ndarray
    phase_degrees: np.ndarray
    shape_error: np.ndarray
    parallel_error: float | None = None
    neutral_error: float | None = None
    impurity_error: float | None = None
    velocity_error: float | None = None
    stream_function_error: float | None = None
    current_error: float | None = None
    vorticity_error: float | None = None


def compare_physics(actual: Restart, reference: Restart, *, mesh_atol=0.0) -> PhysicsSample:
    """Compare two solutions on the same mesh, retaining the unaligned field error.

    The phase and shape arrays omit the toroidally constant mode. A zero
    perturbation has undefined phase, represented by NaN. mesh_atol permits
    roundoff in independently generated grids with identical connectivity.
    The field differences use the reference geometry. Each energy is
    integrated on its own grid.
    """
    if not np.isclose(actual.t_now, reference.t_now, rtol=32 * np.finfo(float).eps, atol=0):
        raise ValueError(f"Different physical times {actual.t_now} and {reference.t_now}")
    if not np.isfinite(mesh_atol) or mesh_atol < 0:
        raise ValueError("Expected a finite nonnegative mesh tolerance")
    if actual.fields != reference.fields:
        raise ValueError("Different field layouts")
    common = actual
    if mesh_atol:
        for key in ("size", "x"):
            x, y = getattr(actual, key), getattr(reference, key)
            if x.shape != y.shape or not np.allclose(x, y, rtol=0, atol=mesh_atol):
                raise ValueError(f"Magnetic comparison mismatch in {key}")
        common = replace(actual, x=reference.x, size=reference.size)
    magnetic = magnetic_comparison(common, reference)
    fits = tuple(magnetic.modes.values())
    layout = reference.layout
    fields, velocity_error, stream_error, current_error, vorticity_error = _field_errors(
        actual, reference
    )
    n_thermal = len(layout.thermal_indices)
    extra = iter(fields[n_thermal:])
    parallel_error = float(next(extra)) if layout.vpar is not None else None
    neutral_error = float(next(extra)) if layout.rhon is not None else None
    return PhysicsSample(
        float(actual.t_now),
        (0, *magnetic.modes),
        modal_energies(actual),
        modal_energies(reference),
        np.array([magnetic.mean.relative, *(fit.norms.relative for fit in fits)]),
        fields[:n_thermal],
        np.array([fit.phase_degrees for fit in fits], dtype=float),
        np.array([fit.shape for fit in fits], dtype=float),
        parallel_error,
        neutral_error,
        float(next(extra)) if layout.rhoimp is not None else None,
        velocity_error,
        stream_error,
        current_error,
        vorticity_error,
    )


def _growth(times, energies):
    """Least-squares amplitude growth per code time from positive energy samples."""
    result = np.full(energies.shape[1:], np.nan)
    for i, j in np.ndindex(result.shape):
        e = energies[:, i, j]
        if len(e) >= 2 and np.all(e > 0):
            t = times - times.mean()
            result[i, j] = 0.5 * (t @ np.log(e)) / (t @ t)
    return result


@dataclass(frozen=True)
class TrajectoryComparison:
    """Stacked observables with time as the leading axis and mode as the last.

    Growth rates fit log(sqrt(E)) over the supplied time interval. For a
    transient, interpret this as a fitted slope over that interval only.
    """

    samples: tuple[PhysicsSample, ...]

    def __post_init__(self):
        if not self.samples:
            raise ValueError("Expected at least one trajectory sample")
        if any(s.modes != self.modes for s in self.samples):
            raise ValueError("Inconsistent modes across the trajectory")
        if not np.isfinite(self.times).all() or (np.diff(self.times) <= 0).any():
            raise ValueError("Expected strictly increasing finite times")

    @property
    def modes(self):
        return self.samples[0].modes

    @property
    def times(self):
        return np.array([s.time for s in self.samples])

    @property
    def trial(self):
        return np.stack([s.trial for s in self.samples])

    @property
    def reference(self):
        return np.stack([s.reference for s in self.samples])

    @property
    def growth(self):
        return _growth(self.times, self.trial)

    @property
    def reference_growth(self):
        return _growth(self.times, self.reference)

    def errors(self):
        """Worst relative errors and disagreement in fitted amplitude e-folds."""
        ref = self.reference
        energy = _relative(self.trial - ref, ref)
        thermal = np.stack([s.thermal_error for s in self.samples])
        field = np.stack([s.magnetic_error for s in self.samples])
        slope = self.reference_growth
        defined = np.isfinite(slope)
        difference = np.abs(self.growth[defined] - slope[defined]) * np.ptp(self.times)
        errors = {
            "magnetic_energy": float(np.max(energy[:, 0])),
            "kinetic_energy": float(np.max(energy[:, 1])),
            "magnetic_field": float(np.max(field)),
            "density": float(np.max(thermal[:, 0])),
            "temperature": float(np.max(thermal[:, 1])),
            "growth_efolds": float(np.max(difference, initial=0.0)),
        }

        if thermal.shape[1] == 3:
            errors["ion_temperature"] = errors.pop("temperature")
            errors["electron_temperature"] = float(np.max(thermal[:, 2]))
        if self.samples[0].parallel_error is not None:
            errors["parallel_velocity"] = float(np.max([s.parallel_error for s in self.samples]))
        if self.samples[0].neutral_error is not None:
            errors["neutral_density"] = float(np.max([s.neutral_error for s in self.samples]))
        if self.samples[0].impurity_error is not None:
            errors["impurity_density"] = float(np.max([s.impurity_error for s in self.samples]))
        if self.samples[0].velocity_error is not None:
            errors["velocity"] = float(np.max([s.velocity_error for s in self.samples]))
        if self.samples[0].stream_function_error is not None:
            errors["stream_function"] = float(
                np.max([s.stream_function_error for s in self.samples])
            )
        if self.samples[0].current_error is not None:
            errors["current"] = float(np.max([s.current_error for s in self.samples]))
        if self.samples[0].vorticity_error is not None:
            errors["vorticity"] = float(np.max([s.vorticity_error for s in self.samples]))
        return errors

    def assert_matches(self, rtol=0.01):
        """Require the energy, field and growth tolerances on every resolved mode."""
        if not np.isfinite(rtol) or rtol < 0:
            raise ValueError("Expected a finite nonnegative physics tolerance")
        errors = self.errors()
        bad = [f"{k}={v:.6g}" for k, v in errors.items() if not np.isfinite(v) or v > rtol]
        if bad:
            raise AssertionError(f"Physics tolerance {rtol:g} exceeded by " + ", ".join(bad))
        return errors


def compare_trajectory(actual, reference, *, mesh_atol=0.0) -> TrajectoryComparison:
    """Compare equal-length iterables without retaining full simulation states."""
    return TrajectoryComparison(
        tuple(
            compare_physics(a, b, mesh_atol=mesh_atol)
            for a, b in zip(actual, reference, strict=True)
        )
    )
