"""Host-side fuel, current-drive and feedback coupling for reduced-MHD timesteps."""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from scipy.integrate import quad
from scipy.special import hyp1f1

from ..core.elements import gauss4
from ..core.layout import check_real
from ..core.ordered_inputs import _quadrature
from ..core.restart import Restart
from ..core.sampling import _geometry, _locate, _sample
from ..models.model199 import ReducedMHD
from ..physics.actuators import (
    ActuatorSources,
    Annuli,
    Clouds,
    asdex_rate,
    jet_rate,
    parks_rate,
    spi_rate,
)
from ..physics.impurity600 import mass_factors
from ..physics.two_temperature import _AMU, _CHARGE, _MU_ZERO
from ..solvers.linear import Solve
from .eccd import CurrentState, CurrentSystem, coupled_step
from .timestep import advance


@dataclass(frozen=True)
class Waveform:
    """Linear segments in normalized time, holding the first and last levels outside."""

    times: tuple[float, ...]
    levels: tuple[float, ...]

    def __post_init__(self):
        if (
            not self.times
            or len(self.times) != len(self.levels)
            or not np.isfinite([self.times, self.levels]).all()
            or np.any(np.diff(self.times) <= 0)
        ):
            raise ValueError("Expected finite levels at strictly increasing waveform times")

    def __call__(self, time):
        return float(np.interp(time, self.times, self.levels))

    def segments(self, start, stop):
        left = start
        for right in (*[x for x in self.times if start < x < stop], stop):
            yield left, right, self(left), self(right)
            left = right

    def average(self, start, stop):
        if not stop > start:
            raise ValueError("Expected a positive waveform interval")
        return sum((b - a) * (u + v) / 2 for a, b, u, v in self.segments(start, stop)) / (
            stop - start
        )


_ON = Waveform((0.0,), (1.0,))


@dataclass(frozen=True)
class PID:
    """Sample the accepted plasma at step start, holding the bounded command for dt."""

    measure: Callable[[Restart], float]
    target: Waveform
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    lower: float = 0.0
    upper: float = 1.0
    integral: float = 0.0
    previous: tuple[float, float] | None = None

    def sample(self, state, dt):
        for name in ("kp", "ki", "kd", "lower", "upper", "integral"):
            check_real(getattr(self, name), name)
        check_real(dt, "timestep", positive=True)
        if self.upper < self.lower:
            raise ValueError("Reversed PID bounds")
        value = float(self.measure(state))
        check_real(value, "feedback measurement")
        t = state.t_now
        error = self.target(t) - value
        derivative = 0.0
        if self.previous is not None:
            last, old = self.previous
            if t <= last:
                raise ValueError("Feedback samples require increasing plasma times")
            derivative = (error - old) / (t - last)
        increment = self.ki * dt * error
        output = self.kp * error + self.integral + increment + self.kd * derivative
        # Conditional integration lets the controller unwind while saturated.
        if (output > self.upper and increment > 0) or (output < self.lower and increment < 0):
            increment = 0.0
        level = min(self.upper, max(self.lower, output))
        return level, replace(self, integral=self.integral + increment, previous=(t, error))


def _command(channel, state, dt):
    command = channel.command
    if isinstance(command, PID):
        level, updated = command.sample(state, dt)
        return Waveform((0.0,), (level,)), replace(channel, command=updated)
    if not isinstance(command, Waveform):
        raise TypeError("Expected a Waveform or PID command")
    return command, channel


@dataclass(frozen=True)
class ECCD:
    """Annular ECCD in JOREK units. With decay, amplitude is a current source rate."""

    r_geo: float
    radius: float
    width: float
    amplitude: float
    command: Waveform | PID = _ON
    decay: tuple[float, ...] = ()
    currents: tuple[float, ...] = ()
    heat: float = 0.0
    parallel_velocity: float | None = None
    fields: CurrentState | None = None

    def _validate(self):
        check_real(self.r_geo, "R_geo", positive=True)
        check_real(self.radius, "annulus radius", nonnegative=True)
        check_real(self.width, "annulus width", positive=True)
        check_real(self.amplitude, "ECCD amplitude")
        check_real(self.heat, "heat")
        if len(self.decay) > 2 or (self.currents and len(self.currents) != len(self.decay)):
            raise ValueError("Expected zero, one or two matched ECCD currents and decay rates")
        for rate in self.decay:
            check_real(rate, "decay", nonnegative=True)
        if self.parallel_velocity is not None:
            check_real(self.parallel_velocity, "parallel velocity")
            if not self.decay or self.currents:
                raise ValueError("Transported ECCD requires decay rates and field-valued currents")
        elif self.fields is not None:
            raise ValueError("Current fields require a parallel velocity")

    def evolve(self, state, dt):
        self._validate()
        if self.parallel_velocity is not None:
            raise ValueError("Transported ECCD requires advance_actuators")
        command, channel = _command(self, state, dt)
        start, end = state.t_now, state.t_now + dt
        level = command.average(start, end)
        mean = self.amplitude * level if not self.decay else 0.0
        next_currents = []
        for i, rate in enumerate(self.decay):
            current = self.currents[i] if self.currents else 0.0
            check_real(current, "current")
            sign = -1 if len(self.decay) == 2 and i == 0 else 1
            for a, b, u, v in command.segments(start, end):
                # Exact endpoint and integral of j' = s(t) - rate*j on a ramp.
                h = b - a
                x = -h * rate
                p1, p2, p3 = (hyp1f1(1, k + 1, x) / math.factorial(k) for k in (1, 2, 3))
                load = h * sign * self.amplitude
                mean += h / dt * (p1 * current + load * (p2 * u + p3 * (v - u)))
                current = math.exp(x) * current + load * (p1 * u + p2 * (v - u))
            next_currents.append(float(current))
        return replace(channel, currents=tuple(next_currents)), mean, self.heat * level


@dataclass(frozen=True)
class Valve:
    """JET D2 or ASDEX DMV geometry and initial pressure in bar."""

    model: str
    pressure: float
    area: float
    volume: float
    length: float = 2.4
    correction: float = 0.04

    def __post_init__(self):
        if self.model not in ("JET", "ASDEX"):
            raise ValueError("Expected a JET or ASDEX valve")
        for name in ("pressure", "area", "volume", "length", "correction"):
            check_real(getattr(self, name), name, positive=True)

    def rate(self, seconds, species):
        if self.model == "JET":
            return jet_rate(
                seconds,
                pressure=self.pressure,
                area=self.area,
                length=self.length,
                correction=self.correction,
                species=species,
            )
        mass, opening = {"D2": (20.2, 1.5e-3), "Ne": (20.0, 1e-3), "Ar": (40.0, 1e-3)}[species]
        return asdex_rate(
            seconds,
            pressure=self.pressure,
            area=self.area,
            volume=self.volume,
            mass=mass,
            opening=opening,
        )


@dataclass(frozen=True)
class Gas:
    """A localized MGI port. Rate is atoms/s at unit command, or a physical valve."""

    position: tuple[float, float, float]
    width: float
    delta_phi: float
    rate: float | Valve
    command: Waveform | PID = _ON
    start: float = 0.0
    species: str = "D2"
    remaining: float | None = None
    analytic_volume: bool = False

    def evolve(self, state, dt, time):
        command, channel = _command(self, state, dt)
        if min(command.levels) < 0:
            raise ValueError("Gas commands must be nonnegative")
        check_real(self.start, "gas start")
        left, stop = max(self.start, state.t_now), state.t_now + dt
        remaining = self.remaining
        atoms = 0.0
        if isinstance(self.rate, Valve):
            valve = self.rate
            if remaining is None:
                # JOREK's JET_MGI counts 2 atoms per D2 molecule, whereas
                # ASDEX_MGI omits that factor and scales directly with P*V/(k*T).
                count = 2 if valve.model == "JET" and self.species == "D2" else 1
                remaining = count * valve.pressure * 1e5 * valve.volume / (1.3806488e-23 * 293)
            if left < stop:
                points = [
                    *command.times,
                    self.start + (0.0015 if self.species == "D2" else 0.001) / time,
                ]
                atoms = quad(
                    lambda t: command(t) * valve.rate((t - self.start) * time, self.species) * time,
                    left,
                    stop,
                    points=[x for x in points if left < x < stop],
                )[0]
        else:
            check_real(self.rate, "gas rate", nonnegative=True)
            if left < stop:
                atoms = self.rate * time * (stop - left) * command.average(left, stop)
        if remaining is not None:
            check_real(remaining, "gas inventory", nonnegative=True)
            atoms = min(atoms, remaining)
            remaining -= atoms
        return replace(channel, remaining=remaining), atoms


@dataclass(frozen=True)
class Pellet:
    """Ballistic sphere or SPI fragment. Velocity is (v_R, v_Z, v_phi) in m/s."""

    position: tuple[float, float, float]
    velocity: tuple[float, float, float]
    radius: float
    width: float
    delta_phi: float
    start: float = 0.0
    density: float = 5.958e28
    model: int | str = 1
    fraction: float = 0.0
    field: float = 0.0
    width_ratio: float = 0.0

    def __post_init__(self):
        if self.model not in ("parks", 1, 2, 3):
            raise ValueError("Expected parks or SPI ablation model 1, 2 or 3")
        if len(self.position) != 3 or not np.isfinite(self.position).all() or self.position[0] <= 0:
            raise ValueError("Expected a finite (R, Z, phi) launch point with positive R")
        for name in ("radius", "width_ratio"):
            check_real(getattr(self, name), name, nonnegative=True)
        check_real(self.density, "solid density", positive=True)
        check_real(self.start, "launch time")
        check_real(self.field, "magnetic field")
        if not 0 <= self.fraction <= 1 or (self.model == "parks" and self.fraction):
            raise ValueError("Expected a valid impurity fraction, zero for Parks")
        if len(self.velocity) != 3 or not np.isfinite(self.velocity).all():
            raise ValueError("Expected three velocity components")

    @property
    def atoms(self):
        return 4 * math.pi / 3 * self.radius**3 * self.density

    def fly(self, seconds):
        r, z, phi = self.position
        vr, vz, vp = self.velocity
        # Constant Cartesian velocity, expressed in the moving cylindrical basis.
        x, y = r + vr * seconds, vp * seconds
        angle = math.atan2(y, x)
        c, s = math.cos(angle), math.sin(angle)
        return replace(
            self,
            position=(math.hypot(x, y), z + vz * seconds, (phi + angle) % math.tau),
            velocity=(vr * c + vp * s, vz, vp * c - vr * s),
        )

    def shatter(self, weights, offsets):
        """Split by relative volume with per-shard velocity offsets, conserving momentum."""
        w, v = np.asarray(weights, float), np.asarray(offsets, float)
        if (
            w.ndim != 1
            or not w.size
            or v.shape != (len(w), 3)
            or not np.isfinite(w).all()
            or not np.isfinite(v).all()
            or np.any(w <= 0)
        ):
            raise ValueError("Expected positive weights and one velocity offset per shard")
        w = w / w.sum()
        v = self.velocity + v - w @ v
        return tuple(
            replace(self, radius=float(self.radius * np.cbrt(f)), velocity=tuple(d))
            for f, d in zip(w, v, strict=True)
        )


@dataclass(frozen=True)
class Actuators:
    """Immutable controller, inventory and ECCD memory at a plasma step boundary."""

    pellets: tuple[Pellet, ...] = ()
    gas: tuple[Gas, ...] = ()
    eccd: tuple[ECCD, ...] = ()
    central_density: float | None = None
    central_mass: float | None = None
    t_now: float | None = None


class ActuatorStep(NamedTuple):
    plasma: Restart
    solve: Solve
    actuators: Actuators
    sources: ActuatorSources
    ablated: tuple[float, ...]
    injected: tuple[float, ...]


def _ablate(state, physics, pellets, dt, time, n0, mass, species):
    if not pellets:
        return (), (), ()
    duration = [time * max(0.0, state.t_now + dt - max(p.start, state.t_now)) for p in pellets]
    centers = np.array([p.fly(h / 2).position for p, h in zip(pellets, duration, strict=True)])
    cells, uv = _locate(_geometry(state), centers[:, :2], allow_loss=True)
    inside = cells >= 0
    rates = np.zeros(len(pellets))
    if inside.any():
        sampled = _sample(
            state, cells[inside], uv[inside], centers[inside, 2], physics.f0, flux_range=(0.0, 1.0)
        ).fields
        rho = np.maximum(sampled["rho"], 0)
        te = sampled["Te"] if state.layout.two_temperature else sampled["T"] / 2
        ev = np.maximum(te, 0) / (_CHARGE * _MU_ZERO * n0)
        ne = rho
        if physics.impurity is not None:
            charge = np.asarray(physics.impurity.table.charge_moments(ev)[0])
            atom_mass, _ = mass_factors(species, mass)
            alpha = mass / atom_mass * np.where(ev >= 1, charge, 0) - 1
            ne = np.maximum(0, rho + alpha * np.maximum(0, sampled["rhoimp"]))
        for j, i in enumerate(np.flatnonzero(inside)):
            p = pellets[i]
            if p.model == "parks":
                rates[i] = parks_rate(p.radius, rho[j] * n0, ev[j], n0 / 1e20, mass)
            else:
                density = rho[j] if p.model == 1 else ne[j]
                rates[i] = spi_rate(
                    p.radius,
                    density * n0,
                    ev[j],
                    model=p.model,
                    species=species,
                    fraction=p.fraction,
                    field=p.field,
                )
    updated, ablated = [], []
    for p, h, rate in zip(pellets, duration, rates, strict=True):
        atoms = min(p.atoms, rate * h)
        radius = p.radius if not atoms else p.radius * math.cbrt((p.atoms - atoms) / p.atoms)
        updated.append(replace(p.fly(h), radius=radius))
        ablated.append(float(atoms))
    return tuple(updated), tuple(ablated), centers


def _clouds(state, deposits, dt, n0, mass_ratio):
    # Separate the two integrals to avoid a (points, planes, shards) temporary.
    h, hs, ht = _quadrature()[1][:3]
    mesh = _geometry(state)
    r, z = (h @ mesh).reshape(-1, 2).T
    rs, zs = (hs @ mesh).reshape(-1, 2).T
    rt, zt = (ht @ mesh).reshape(-1, 2).T
    w = np.asarray(gauss4()[1])
    volume = math.tau * r * (rs * zt - rt * zs) * np.tile(np.outer(w, w).ravel(), len(mesh))
    if np.any(volume <= 0):
        raise ValueError("Expected a positive quadrature volume")
    period = math.tau / state.n_period
    phi = period * np.arange(state.n_plane) / state.n_plane
    rows = []
    for (r0, z0, phi0), width, dphi, atoms, fraction, analytic in deposits:
        check_real(width, "cloud radius", positive=True)
        check_real(dphi, "toroidal width", positive=True)
        if r0 <= 0 or not np.isfinite([r0, z0, phi0, atoms]).all():
            raise ValueError("Invalid injection position or inventory")
        peaks = np.zeros_like(phi)
        if atoms:
            distance = (phi - phi0 + period / 2) % period - period / 2
            log_shape = -((distance / dphi) ** 2)
            if analytic:
                if state.n_period != 1:
                    raise ValueError("JOREK analytic cloud volume requires the full torus")
                tor = dphi * math.sqrt(math.pi) * math.erf(math.pi / dphi)
                integral = math.pi * r0 * width**2 * tor
                angular = np.exp(log_shape)
            else:
                spatial = np.exp(-((r - r0) ** 2 + (z - z0) ** 2) / width**2)
                integral = volume @ spatial
                if integral < 1e-100:
                    raise ValueError("Injection cloud misses the mesh quadrature")
                angular = np.exp(log_shape - log_shape.max())
                angular /= angular.mean()
            peaks = atoms / (n0 * dt * integral) * angular
        rows.append((r0, z0, width, peaks * (1 - fraction), peaks * fraction / mass_ratio))
    return Clouds(*(np.asarray(column, float) for column in zip(*rows, strict=True)))


def prepare_actuators(state, actuators, *, physics, tstep=None):
    """Return (next memory, frozen sources, pellet atoms lost, gas atoms released).

    SI normalization defaults to the species or modular settings if available.
    Only adopt the returned memory when the associated fluid step succeeds.
    """
    return _prepare(state, actuators, physics, tstep)


def _prepare(state, actuators, physics, tstep, systems=None, restart_history=False):
    if not isinstance(physics, ReducedMHD) or state.layout != physics.layout:
        raise ValueError("Expected a matching reduced-MHD layout")
    if physics.linear_run or physics.actuation is not None:
        raise ValueError("Supply evolving reduced physics without frozen actuation")
    if actuators.t_now is not None and actuators.t_now != state.t_now:
        raise ValueError("Plasma and actuator times differ")
    dt = state.tstep if tstep is None else tstep
    check_real(dt, "timestep", positive=True)
    norm = physics.two_temperature or physics.modular

    def scale(name, default):
        value = getattr(actuators, name)
        base = getattr(norm, name, default)
        if value is None:
            value = base
        check_real(value, name, positive=True)
        if norm is not None and value != base:
            raise ValueError(f"Inconsistent plasma {name}")
        return value

    n0 = scale("central_density", 1.0) * 1e20
    mass = scale("central_mass", 2.01410177811)
    time = math.sqrt(_MU_ZERO * n0 * mass * _AMU)
    species = "D2" if physics.impurity is None else physics.impurity.table.species
    if species not in ("D2", "Ne", "Ar"):
        raise ValueError("Injection requires D2, Ne or Ar")
    if species == "D2" and any(p.fraction for p in actuators.pellets):
        raise ValueError("Impure pellets require a transported Ne or Ar impurity")
    ratio = mass_factors(species, mass)[1]
    pellets, ablated, centers = _ablate(
        state, physics, actuators.pellets, dt, time, n0, mass, species
    )
    deposits = [
        (xyz, max(p.width, p.width_ratio * p.radius), p.delta_phi, atoms, p.fraction, False)
        for p, xyz, atoms in zip(actuators.pellets, centers, ablated, strict=True)
    ]
    gas, injected = [], []
    for g in actuators.gas:
        if g.species not in ("D2", species):
            raise ValueError("Gas species requires a matching transported impurity")
        new, atoms = g.evolve(state, dt, time)
        gas.append(new)
        injected.append(atoms)
        deposits.append(
            (g.position, g.width, g.delta_phi, atoms, float(g.species != "D2"), g.analytic_volume)
        )
    clouds = _clouds(state, deposits, dt, n0, ratio) if deposits else None
    eccd, rows = [], []
    for i, drive in enumerate(actuators.eccd):
        if drive.parallel_velocity is None:
            channel, current, heat = drive.evolve(state, dt)
        else:
            if systems is None:
                raise ValueError("Transported ECCD requires advance_actuators")
            drive._validate()
            command, channel = _command(drive, state, dt)
            level = command.average(state.t_now, state.t_now + dt)
            prev = state.tstep if state.index_now else dt
            if restart_history:
                prev = dt if state.index_now <= 1 else state.restart_tstep or prev
            systems[i] = CurrentSystem(state, physics, drive, drive.amplitude * level, dt, prev)
            current, heat = 0.0, drive.heat * level
        eccd.append(channel)
        rows.append((drive.r_geo, drive.radius, drive.width, current, heat))
    annuli = Annuli(*np.asarray(rows, float).T) if rows else None
    updated = replace(
        actuators, pellets=pellets, gas=tuple(gas), eccd=tuple(eccd), t_now=state.t_now + dt
    )
    return updated, ActuatorSources(clouds, annuli), ablated, tuple(injected)


def advance_actuators(state, actuators, *, physics, tstep=None, **options) -> ActuatorStep:
    """Prepare the sources, perform a real implicit plasma step and return both states."""
    systems = {}
    updated, sources, ablated, injected = _prepare(
        state, actuators, physics, tstep, systems, options.get("restart_history", False)
    )
    if systems:
        plasma, solve, updated, sources = coupled_step(
            state, updated, sources, systems, physics, tstep, options
        )
    else:
        coupled = replace(physics, actuation=sources)
        plasma, solve = advance(state, physics=coupled, tstep=tstep, **options)
    return ActuatorStep(plasma, solve, updated, sources, ablated, injected)
