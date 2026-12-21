"""OPEN-ADAS ADF11 data and JOREK's coronal radiation function.

Build the coronal equilibrium once on the host. Keep the runtime lookup
and the distinct, prescribed implicit slope in JAX. See mod_openadas,
mod_coronal and mod_impurity in JOREK 638fdb26.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline

# mod_impurity::init_imp_adas uses the hydrogen tables for deuterium.
_SPECIES = {
    "H": ("12_h", 1),
    "D": ("12_h", 1),
    "Be": ("96_be", 4),
    "C": ("96_c", 6),
    "N": ("96_n", 7),
    "O": ("96_o", 8),
    "Ne": ("96_ne", 10),
    "Ar": ("89_ar", 18),
    "Ni": ("89_ni", 28),
    "W": ("50_w", 74),
}
# Using log10(eV) instead of log10(K) translates both grids by the same constant.
_LOG_N = np.linspace(18.0, 21.0, 10)
_LOG_T = np.linspace(0.0, np.log10(4.0e4), 1000)


class _ADF11(NamedTuple):
    density: np.ndarray  # log10(m^-3)
    temperature: np.ndarray  # log10(eV)
    rates: np.ndarray  # log10(SI), axes (density, temperature, source charge)


def _read_adf11(path, charge, *, recombining):
    """Read unresolved, full charge ladders, with density varying fastest."""
    lines = iter(path.read_text(encoding="ascii").splitlines())

    def numbers(count):
        values = []
        while len(values) < count:
            values.extend(float(v.replace("D", "E").replace("d", "e")) for v in next(lines).split())
        if len(values) != count or not np.isfinite(values).all():
            raise ValueError("wrong number of samples or nonfinite data")
        return np.asarray(values)

    try:
        z, nd, nt, first, last = map(int, next(lines).split()[:5])
        if (z, first, last) != (charge, 1, charge) or nd < 2 or nt < 3:
            raise ValueError(f"expected Z={charge}, all stages, >=2 densities and >=3 temperatures")
        if not next(lines).strip().startswith("---"):
            raise ValueError("missing grid separator")
        density = numbers(nd) + 6.0
        temperature = numbers(nt)
        if np.any(np.diff(density) <= 0) or np.any(np.diff(temperature) <= 0):
            raise ValueError("expected strictly increasing density and temperature grids")
        blocks = []
        for stage in range(1, charge + 1):
            header = re.search(r"\bZ1\s*=\s*(\d+)\b", next(lines), re.IGNORECASE)
            if header is None or int(header[1]) != stage:
                raise ValueError(f"expected charge block Z1={stage}")
            blocks.append(numbers(nd * nt).reshape(nt, nd).T)
        for line in lines:
            if line.strip() and not (
                line.lstrip().upper().startswith("C") or set(line.strip()) == {"-"}
            ):
                raise ValueError("unexpected data after final charge block")
    except (StopIteration, ValueError) as exc:
        reason = str(exc) or "truncated data"
        raise ValueError(f"Invalid ADF11 file {path}: {reason}") from exc

    # ACD/CCD/PRB start at charge 1. SCD/PLT start at 0. The unused end of
    # each ladder is initialized to log10(rate in cm^3 units) = -60.
    missing = np.full((nd, nt), -60.0)
    blocks.insert(0 if recombining else charge, missing)
    return _ADF11(density, temperature, np.stack(blocks, axis=-1) - 6.0)


def _coronal_grid(data):
    """SL2Dinterp of log rates, including linear extrapolation at both ends."""
    n, t, rates = data
    values = CubicSpline(t, rates, axis=1, bc_type="natural")(_LOG_T)
    for outside, i, j in ((_LOG_T < t[0], 0, 1), (_LOG_T > t[-1], -1, -2)):
        weight = (_LOG_T[outside] - t[i]) / (t[j] - t[i])
        values[:, outside] = (
            rates[:, i, None] + weight[:, None] * (rates[:, j] - rates[:, i])[:, None]
        )
    k = np.clip(np.searchsorted(n, _LOG_N), 1, len(n) - 1)
    weight = (_LOG_N - n[k - 1]) / (n[k] - n[k - 1])
    return values[k - 1] + weight[:, None, None] * (values[k] - values[k - 1])


def _interval(axis, x):
    axis = jnp.asarray(axis)
    i = jnp.clip(jnp.searchsorted(axis, x, side="right"), 1, len(axis) - 1)
    width = axis[i] - axis[i - 1]
    return i, (x - axis[i - 1]) / width, width


@jax.tree_util.register_static
@dataclass(frozen=True, eq=False)
class ChargeExchangeRate:
    """Fixed neutral hydrogen CCD table. Construct with read_ccd."""

    density: np.ndarray = field(repr=False)
    temperature: np.ndarray = field(repr=False)
    coefficients: np.ndarray = field(repr=False)

    def __call__(self, ne, te):
        """Return m³/s for electron density in m⁻³ and temperature in eV.

        Nonpositive inputs give zero. The kinetic event applies separate
        limits to the raw fields before sampling.
        """
        ne, te = jnp.asarray(ne, dtype=float), jnp.asarray(te, dtype=float)
        valid = (ne > 0) & (te > 0)
        # Select intervals in physical units. log10(1e4) can round down
        # and pick the spline instead of the right-hand secant at a knot.
        i = jnp.searchsorted(10.0**self.density, ne, side="right")
        i = jnp.clip(i, 1, len(self.density) - 1)
        j = jnp.searchsorted(10.0**self.temperature, te, side="right")
        n = jnp.asarray(self.density)
        t = jnp.asarray(self.temperature)
        dn = jnp.log10(jnp.where(valid, ne, 1.0)) - n[i - 1]
        fraction = dn / (n[i] - n[i - 1])
        dx = jnp.log10(jnp.where(valid, te, 1.0)) - t[jnp.maximum(j - 1, 0)]
        coeff = jnp.asarray(self.coefficients)

        def evaluate(row):
            a, b, c, d = jnp.moveaxis(coeff[row, j], -1, 0)
            return ((a * dx + b) * dx + c) * dx + d

        low = evaluate(i - 1)
        log_rate = low + fraction * (evaluate(i) - low)
        return jnp.where(valid, 10.0**log_rate, 0.0)


def read_ccd(path):
    """Read an unresolved hydrogenic ADF11 CCD file for kinetic neutrals."""
    path = Path(path)
    if not path.name.lower().startswith("ccd"):
        raise ValueError("Expected a CCD file such as ccd96_h.dat")
    n, t, rates = _read_adf11(path, 1, recombining=True)
    # evolve_ncs_ics looks up q+1 for a neutral hydrogen isotope.
    values = rates[:, :, 1]
    # SL2Dinterp uses a natural spline inside the temperature grid and
    # the end secants outside. Store both tails as extra polynomial pieces.
    coefficients = np.zeros((len(n), len(t) + 1, 4))
    coefficients[:, 1:-1] = CubicSpline(t, values, axis=1, bc_type="natural").c.T
    for edge, other in ((0, 1), (-1, -2)):
        coefficients[:, edge, 2] = (values[:, other] - values[:, edge]) / (t[other] - t[edge])
        coefficients[:, edge, 3] = values[:, edge]
    for array in (n, t, coefficients):
        array.flags.writeable = False
    return ChargeExchangeRate(n, t, coefficients)


def _bilinear(n, t, table, x, y, *, slope=False):
    """L2Dinterp and L2D2interp_grad on scalar or vector-valued tables."""
    i, a, _ = _interval(n, x)
    j, b, width = _interval(t, y)
    if table.ndim == 3:
        a, b, width = a[..., None], b[..., None], width[..., None]
    table = jnp.asarray(table)
    low, high = table[i - 1, j - 1], table[i - 1, j]
    dl, dh = table[i, j - 1] - low, table[i, j] - high
    # Clamp the interpolated value. For a log-temperature derivative the
    # Fortran gradient routine extrapolates in density and zeros outside T.
    w = jnp.clip(a, 0.0, 1.0)
    lower, upper = low + w * dl, high + w * dh
    value = lower + jnp.clip(b, 0.0, 1.0) * (upper - lower)
    if not slope:
        return value
    grad = (high + a * dh - (low + a * dl)) / width
    return value, jnp.where(((y >= t[0]) & (y <= t[-1]))[..., None], grad, 0.0)


@jax.tree_util.register_static
@dataclass(frozen=True, eq=False)
class CoronalRadiation:
    """Fixed atomic data for one element. Construct with read_adas."""

    species: str
    power: np.ndarray = field(repr=False)
    fractions: np.ndarray = field(repr=False)
    d_fractions: np.ndarray = field(repr=False)
    line: _ADF11 = field(repr=False)
    continuum: _ADF11 = field(repr=False)
    ionization: tuple[float, ...] | None = None

    def charge_moments(self, te):
        """Model 600 charge closure at fixed 10²⁰ m⁻³, with eV slopes.

        The mean, second moment and potential are linear combinations of
        the charge fractions. Contract on the host before interpolating.
        The matrix uses interpolated spline derivatives, independently
        of the JAX derivative of the interpolated values.
        """
        k = 6  # log10(ne) = 20 on the 10-point coronal grid
        p, dp = self.fractions[k], self.d_fractions[k]
        z = np.arange(p.shape[-1], dtype=float)
        energy = np.zeros_like(z) if self.ionization is None else np.cumsum((0.0, *self.ionization))
        mean = p @ z
        slope = dp @ z
        spline = CubicSpline(_LOG_T, mean, bc_type="natural")
        t = 10.0**_LOG_T
        curvature = spline(_LOG_T, 2) / (np.log(10.0) * t) ** 2 - slope / t
        grid = jnp.asarray(
            np.stack(
                (mean, slope, curvature, p @ z**2, dp @ z**2, p @ energy, dp @ energy), axis=-1
            )
        )
        i, weight, _ = _interval(_LOG_T, jnp.log10(jnp.maximum(te, 1.0)))
        values = grid[i - 1] + jnp.clip(weight, 0.0, 1.0)[..., None] * (grid[i] - grid[i - 1])
        return tuple(jnp.moveaxis(values, -1, 0))

    def coefficient(self, ne, te, *, tangent=True):
        """Return L in W m³ and the JOREK matrix slope in W m³/eV.

        ne is in m⁻³ and te is in eV. The force interpolates power per
        atom, then divides by the actual density. The implicit matrix
        instead differentiates the charge-weighted sum of raw rates.
        """
        x, y = jnp.log10(ne), jnp.log10(te)
        power = _bilinear(_LOG_N, _LOG_T, self.power, x, y)
        rate = power / ne
        if not tangent:
            return rate, 0.0
        p = _bilinear(_LOG_N, _LOG_T, self.fractions, x, y)
        dp = _bilinear(_LOG_N, _LOG_T, self.d_fractions, x, y)
        gradient = 0.0
        for data in (self.line, self.continuum):
            log_rate, slope = _bilinear(*data, x, y, slope=True)
            gradient += jnp.sum(
                10.0**log_rate * (dp + p * slope / jnp.asarray(te)[..., None]), axis=-1
            )
        return rate, gradient / jnp.sum(p, axis=-1)


def read_adas(directory, species: str, *, ionization=False) -> CoronalRadiation:
    """Load ADF11 rates and optionally look for JOREK ionization energies."""
    if not isinstance(species, str) or species not in _SPECIES:
        raise ValueError(f"Unsupported ADAS imp_type {species!r}")
    suffix, charge = _SPECIES[species]

    def read(kind):
        path = Path(directory) / f"{kind}{suffix}.dat"
        return _read_adf11(path, charge, recombining=kind in ("acd", "prb", "prc"))

    # Adjacent populations satisfy p[z+1]/p[z] = SCD[z]/ACD[z+1].
    # Accumulating the ratios in log space avoids overflow for high Z.
    ion = _coronal_grid(read("scd"))[..., :-1]
    rec = _coronal_grid(read("acd"))[..., 1:]
    log_p = np.pad(np.cumsum(ion - rec, axis=-1), ((0, 0), (0, 0), (1, 0)))
    p = 10.0 ** (log_p - np.max(log_p, axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    dp = CubicSpline(_LOG_T, p, axis=1, bc_type="natural")(_LOG_T, 1)
    # SL2Dinterp uses the last secant at the upper endpoint.
    dp[:, -1] = (p[:, -1] - p[:, -2]) / (_LOG_T[-1] - _LOG_T[-2])
    dp /= np.log(10.0) * 10.0 ** _LOG_T[:, None]
    line, continuum = read("plt"), read("prb")
    emitted = 10.0 ** _coronal_grid(line) + 10.0 ** _coronal_grid(continuum)
    emitted *= 10.0 ** _LOG_N[:, None, None]
    if (Path(directory) / f"prc{suffix}.dat").is_file():
        # coronal_Prad uses log10(n_H) = -99 without a supplied neutral density.
        emitted += 10.0 ** (_coronal_grid(read("prc")) - 99.0)
    power = np.sum(p * emitted, axis=-1)
    if not np.isfinite(power).all() or not np.isfinite(dp).all():
        raise ValueError(f"Nonfinite coronal radiation data for {species}")
    # A JIT may embed these arrays as constants. Keep the table immutable.
    for array in (power, p, dp, *line, *continuum):
        array.flags.writeable = False
    energies = None
    if ionization:
        for ending in (suffix, suffix[2:]):
            path = Path(directory) / f"ion{ending}.dat"
            if path.is_file():
                rows = path.read_text(encoding="ascii").replace("D", "E").replace("d", "e")
                data = np.loadtxt(rows.splitlines(), ndmin=2)
                if (
                    data.shape != (charge, 2)
                    or not np.array_equal(data[:, 0], np.arange(charge))
                    or not np.isfinite(data).all()
                    or np.any(data[:, 1] < 0)
                ):
                    raise ValueError(
                        f"Expected ionization energies for consecutive stages 0 to {charge - 1} in {path}"
                    )
                energies = tuple(map(float, data[:, 1]))
                break
    return CoronalRadiation(species, power, p, dp, line, continuum, energies)
