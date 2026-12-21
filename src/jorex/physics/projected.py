"""Cubic auxiliary fields already projected onto the Model 600 plasma mesh."""

import jax
import jax.numpy as jnp
import numpy as np


def check_shape(fields, label, nodes, harmonics):
    if any(field.shape != (nodes, harmonics, 4) for field in fields):
        raise ValueError(f"Expected {label} moments with shape ({nodes}, {harmonics}, 4)")


def validate(fields, label):
    for name, field in zip(fields._fields, fields, strict=True):
        if getattr(field, "ndim", None) != 3 or field.shape[-1] != 4:
            raise ValueError(f"Expected {label} {name} with shape (nodes, harmonics, 4)")
        if field.dtype != np.float64:
            raise TypeError(f"Expected float64 coefficients for {label} {name}")
        if not isinstance(field, jax.core.Tracer) and not np.isfinite(field).all():
            raise ValueError(f"Expected finite {label} {name}")
    check_shape(fields, label, *fields[0].shape[:2])


def coefficients(field, vertex, n_tor):
    a = jnp.asarray(field)
    if vertex is not None:
        a = a[vertex]
    return a.transpose(0, 2, 1).reshape(16, n_tor)
