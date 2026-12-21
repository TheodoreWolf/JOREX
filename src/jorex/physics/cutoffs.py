"""Local transport replacements in the cold edge of a JOREK plasma."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ..core.layout import check_real


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class HeatCutoffs:
    """One temperature channel. Replacement pairs are (threshold, diffusivity)."""

    t_min_zkpar: float | None = None
    perpendicular: tuple[float, float] = (0.0, 1e-5)
    parallel: tuple[float, float] = (0.0, 1e-3)

    def validate(self):
        if self.t_min_zkpar is not None:
            check_real(self.t_min_zkpar, "T_min_ZKpar", nonnegative=True)
        _check_pair(self.perpendicular, "ZK_prof_neg")
        _check_pair(self.parallel, "ZK_par_neg")

    def perpendicular_value(self, raw, value):
        threshold, replacement = self.perpendicular
        return jnp.where(raw < threshold, replacement, value)

    def parallel_value(self, raw, value, slope, base, axis, enabled, cutoffs, modular):
        """Apply the raw-temperature floor *after* the high-conductivity cap."""
        if enabled:
            floor = self.t_min_zkpar
            if floor is None:
                floor = cutoffs.t_min if modular is None else modular.t_min
            low = raw < floor
            value = jnp.where(low, base * (floor / axis) ** 2.5, value)
            slope = jnp.where(low, 0.0, slope)
        # mod_plasma_functions applies this last, even for constant conductivity.
        if modular is not None:
            threshold, replacement = self.parallel
            value = jnp.where(raw < threshold, replacement, value)
            slope = jnp.where(raw < threshold, 0.0, slope)
        return value, slope


def _check_pair(pair, name):
    if not isinstance(pair, tuple) or len(pair) != 2:
        raise TypeError(f"Expected (threshold, coefficient) for {name}")
    check_real(pair[0], name + "_thresh")
    check_real(pair[1], name, nonnegative=True)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TransportCutoffs:
    """JOREK cold transport settings in normalized units.

    For split temperatures, heat denotes the ion channel. Modular models
    use their own t_min for resistivity, viscosity and the default conduction
    floor. In the other models, supplying this object enables X-point rules.
    """

    t_min: float = 1e-20
    density: tuple[float, float] = (0.0, 1e-5)
    heat: HeatCutoffs = HeatCutoffs()
    electron: HeatCutoffs = HeatCutoffs()

    def validate(self):
        check_real(self.t_min, "T_min", positive=True)
        _check_pair(self.density, "D_prof_neg")
        for channel in (self.heat, self.electron):
            if not isinstance(channel, HeatCutoffs):
                raise TypeError("Expected HeatCutoffs for each temperature")
            channel.validate()
