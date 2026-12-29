"""Explicit JOREK model field layouts and shared configuration helpers."""

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp

FIELDS = ("psi", "u", "zj", "w", "rho", "T")
FULL_FIELDS = ("A3", "AR", "AZ", "uR", "uZ", "up", "rho", "T")
MODEL_FIELDS = {
    199: FIELDS,
    303: (*FIELDS, "vpar"),
    401: (*FIELDS[:5], "Ti", "vpar", "Te"),
    710: FULL_FIELDS,
    750: (*FULL_FIELDS[:7], "Ti", "Te"),
}
SUPPORTED_MODELS = (199, 303, 401, 600, 710, 750)
VALID_FIELD_COUNTS = (6, 7, 8, 9, 10, 11)


class NumericalAssemblyError(ValueError):
    """Recoverable numerical failure during timestep assembly."""


class StateGeometryError(NumericalAssemblyError):
    """Invalid magnetic-flux or nested-surface geometry for a candidate state."""


def is_jax_value(value) -> bool:
    """Return True for a JAX array or tracer."""
    return isinstance(value, (jax.Array, jax.core.Tracer))


def is_active(value) -> bool:
    """True when value is a JAX array/tracer (may vary dynamically) or nonzero scalar."""
    if is_jax_value(value):
        return True
    return bool(value)


def check_bool(value, name: str) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be boolean")


def check_real(value, name: str, *, positive: bool = False, nonnegative: bool = False) -> None:
    if isinstance(value, jax.core.Tracer):
        return
    if isinstance(value, jax.Array):
        if value.ndim != 0 or not (
            jnp.issubdtype(value.dtype, jnp.floating) or jnp.issubdtype(value.dtype, jnp.integer)
        ):
            raise ValueError(f"Expected a finite {name}")
        value = float(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Expected a finite {name}")
    if positive and value <= 0:
        raise ValueError(f"Expected a positive {name}")
    if nonnegative and value < 0:
        raise ValueError(f"Expected nonnegative {name}")


def flatten_active_fields(obj, dynamic_fields, static_fields=(), *, sequence_fields=()):
    """Flatten a frozen dataclass keeping exact Python zero/empty optional fields static.

    Pass ``jnp.float64(0.0)`` for an optional scalar to keep it dynamic and
    differentiable at zero.
    """
    children = []
    dynamic_names = []
    static_items = []
    for name in dynamic_fields:
        val = getattr(obj, name)
        active = bool(val) if name in sequence_fields else is_active(val)
        if active:
            children.append(val)
            dynamic_names.append(name)
        else:
            static_items.append((name, val))
    for name in static_fields:
        static_items.append((name, getattr(obj, name)))
    return tuple(children), (tuple(dynamic_names), tuple(static_items))


def unflatten_fields(cls, aux_data, children):
    """Reconstruct a frozen dataclass without running __post_init__ (AD cotangent safe)."""
    dynamic_names, static_items = aux_data
    obj = object.__new__(cls)
    for name, value in zip(dynamic_names, children, strict=True):
        object.__setattr__(obj, name, value)
    for name, value in static_items:
        object.__setattr__(obj, name, value)
    return obj


@jax.tree_util.register_static
@dataclass(frozen=True)
class FieldLayout:
    """Explicit field ordering and role indices for a JOREK model build."""

    model: int
    fields: tuple[str, ...]
    full_mhd: bool
    two_temperature: bool
    neutrals: bool
    impurities: bool = False

    @property
    def n_fields(self) -> int:
        return len(self.fields)

    @property
    def modular(self) -> bool:
        return self.model in (600, 750)

    @property
    def has_parallel(self) -> bool:
        return "vpar" in self.fields

    @property
    def layout_model(self) -> int:
        """Canonical base layout ID without extra species (199, 303, 401, 710, 750)."""
        if self.full_mhd:
            return 750 if self.two_temperature else 710
        if self.two_temperature:
            return 401
        return 303 if self.has_parallel else 199

    @property
    def rho(self) -> int:
        return self.fields.index("rho")

    @property
    def ti(self) -> int:
        return self.fields.index("Ti" if self.two_temperature else "T")

    @property
    def te(self) -> int:
        return self.fields.index("Te" if self.two_temperature else "T")

    @property
    def vpar(self) -> int | None:
        return self.fields.index("vpar") if "vpar" in self.fields else None

    @property
    def rhon(self) -> int | None:
        return self.fields.index("rhon") if "rhon" in self.fields else None

    @property
    def rhoimp(self) -> int | None:
        return self.fields.index("rhoimp") if "rhoimp" in self.fields else None

    @property
    def thermal_indices(self) -> tuple[int, ...]:
        return tuple(i for i, name in enumerate(self.fields) if name in ("rho", "T", "Ti", "Te"))

    @property
    def supported_profiles(self) -> frozenset[str]:
        """Normalized-flux profile table keys supported by this model build."""
        keys = {"rho", "ffprime", "fprofile", "d_perp", "neo", "rot"}
        keys.update(
            {"ti", "te", "zk_i_perp", "zk_e_perp"} if self.two_temperature else {"t", "zk_perp"}
        )
        if not self.full_mhd:
            keys.add("phi")
        if self.model == 600:
            keys.update({"v_pinch", "nimp_bg"})
            if self.neutrals:
                keys.add("rhon")
        if self.impurities:
            keys.add("d_perp_imp")
        return frozenset(keys)

    @classmethod
    def for_model(
        cls,
        model: int,
        *,
        two_temperature: bool | None = None,
        neutrals: bool = False,
        impurities: bool = False,
    ) -> "FieldLayout":
        """Construct the field layout from a JOREK model ID and build switches."""
        if model not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported jorek_model={model}")
        if not isinstance(neutrals, bool):
            raise TypeError("neutrals must be boolean")
        modular = model in (600, 750)
        check_bool(impurities, "impurities")
        if impurities and not modular:
            raise ValueError("Evolving impurities require Model 600 or 750")
        if neutrals and not modular:
            raise ValueError("Fluid neutrals require Model 600 or 750")
        if two_temperature is None:
            two_temperature = model in (401, 750)
        elif not isinstance(two_temperature, bool):
            raise TypeError("two_temperature must be boolean")
        elif not modular and two_temperature != (model == 401):
            raise ValueError("two_temperature selects the Model 600 or 750 build only")
        full_mhd = model in (710, 750)
        if full_mhd:
            base = MODEL_FIELDS[750 if two_temperature else 710]
        elif two_temperature:
            base = MODEL_FIELDS[401]
        elif model in (303, 600):
            base = MODEL_FIELDS[303]
        else:
            base = MODEL_FIELDS[199]
        fields = base + (("rhon",) if neutrals else ()) + (("rhoimp",) if impurities else ())
        return cls(
            model=model,
            fields=fields,
            full_mhd=full_mhd,
            two_temperature=two_temperature,
            neutrals=neutrals,
            impurities=impurities,
        )

    @classmethod
    def from_width(
        cls,
        model: int,
        n_var: int | None,
        *,
        neutrals: bool | None = None,
        impurities: bool = False,
    ):
        """Infer a layout from JOREK's recorded model number and variable count.

        Unmarked files retain the historical interpretation. Select
        impurities explicitly before inferring the remaining plasma fields.
        """
        check_bool(impurities, "impurities")
        if impurities and model not in (600, 750):
            raise ValueError("Evolving impurities require Model 600 or 750")
        width = None if n_var is None else n_var - int(impurities)
        if neutrals is None:
            neutrals = (model, width) in ((600, 9), (750, 10))
        elif not isinstance(neutrals, bool):
            raise TypeError("neutrals must be boolean")
        if neutrals and model not in (600, 750):
            raise ValueError("Fluid neutrals require Model 600 or 750")
        plasma_vars = None if width is None else width - int(neutrals)
        if model == 600:
            if plasma_vars not in (7, 8):
                raise ValueError("Model 600 requires 7 plasma fields or 8 with separate Ti and Te")
            return cls.for_model(
                600, two_temperature=plasma_vars == 8, neutrals=neutrals, impurities=impurities
            )
        if model == 750:
            if plasma_vars not in (8, 9):
                raise ValueError("Model 750 requires 8 plasma fields or 9 with separate Ti and Te")
            return cls.for_model(
                750, two_temperature=plasma_vars == 9, neutrals=neutrals, impurities=impurities
            )
        if model not in MODEL_FIELDS:
            raise ValueError(f"Unsupported jorek_model={model}")
        return cls.for_model(model, two_temperature=model == 401, neutrals=False)

    @classmethod
    def from_physics(cls, physics) -> "FieldLayout":
        """Derive the exact layout from a ReducedMHD or FullMHD configuration."""
        return cls.for_model(
            physics.model,
            two_temperature=physics.two_temperature is not None,
            neutrals=getattr(physics, "neutrals", None) is not None,
            impurities=getattr(physics, "impurity", None) is not None,
        )


def field_layout(
    model: int, n_var: int | None, *, neutrals: bool | None = None, impurities: bool = False
) -> int:
    """Return the canonical base layout model ID (199, 303, 401, 710, 750)."""
    return FieldLayout.from_width(
        model, n_var, neutrals=neutrals, impurities=impurities
    ).layout_model


def thermal_indices(
    model: int, n_var: int | None = None, *, neutrals: bool | None = None, impurities: bool = False
) -> tuple[int, ...]:
    """Positions of rho and all temperatures. Models 401 and 710 both have eight fields."""
    return FieldLayout.from_width(
        model, n_var, neutrals=neutrals, impurities=impurities
    ).thermal_indices
