# Copyright 2026 DeepMind Technologies Limited (TORAX while_loop_bounded.py)
# Copyright 2024 DeepMind Technologies Limited (TORAX whilei_loop.py)
# Modifications copyright 2026 Theo Wolf
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by Theo Wolf in 2026: merged TORAX's
# torax/_src/jax_utils/while_loop_bounded.py and
# torax/_src/orchestration/whilei_loop.py into this module and adapted them
# for JOREX. A copy of the License is in LICENSES/Apache-2.0.txt.

"""Reverse-mode differentiable bounded while loops for JAX trajectories.

Adapted from TORAX (`google-deepmind/torax`, Apache-2.0):
- `while_loop_bounded`: early-exiting bounded `lax.while_loop` with reverse-mode
  VJP, JVP, and vmap via `jax.experimental.hijax.HiPrim` (plus a `scan` reference
  mode). Records per-step carries into a static `(max_steps, ...)` buffer on the
  forward pass and replays a reverse `lax.while_loop` over executed steps only.
- `whilei_loop`: custom-JVP wrapper for stateless retry loops (e.g., adaptive
  timestep backoff) where iteration `i` does not depend on iteration `i - 1`.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax.experimental import hijax

_COUNT_DTYPE = jnp.int32

_HiPrim = hijax.VJPHiPrimitive if jax.__version_info__ <= (0, 11, 1) else hijax.HiPrim


def _add_axis(aval: jax.core.ShapedArray, size: int) -> jax.core.ShapedArray:
    return jax.core.ShapedArray(shape=(size,) + aval.shape, dtype=aval.dtype)


if hasattr(hijax, "vmap_rule"):
    _bdims_at_front = hijax.bdims_at_front
    _unmap_avals = hijax.unmap_avals
    _vmap_rule = hijax.vmap_rule
else:

    def _bdims_at_front(axis_data, args, dims):
        return jax.tree.map(
            lambda x, d: (
                jnp.moveaxis(x, d, 0)
                if d is not None
                else jnp.broadcast_to(x, (axis_data.size, *x.shape))
            ),
            args,
            dims,
        )

    def _unmap_avals(axis_data, avals, dims):
        del dims
        return jax.tree.map(lambda a: _add_axis(a, axis_data.size), avals)

    def _vmap_rule(axis_data, fn, in_axes, out_axes):
        return jax.vmap(
            fn,
            in_axes=in_axes,
            out_axes=out_axes,
            axis_name=axis_data.name,
            axis_size=axis_data.size,
            spmd_axis_name=axis_data.spmd_name or axis_data.explicit_mesh_axis,
        )


def _instantiate_zeros(tree: Any) -> Any:
    return jax.tree.map(hijax.instantiate_zeros, tree, is_leaf=lambda x: isinstance(x, hijax.Zero))


def _init_history_array(x: jax.Array, max_steps: int) -> jax.Array:
    shape = (max_steps,) + x.shape
    fill = jnp.nan if jnp.issubdtype(x.dtype, jnp.floating) else 0
    return jnp.full(shape=shape, fill_value=fill, dtype=x.dtype)


def _sanitize_cotangent(g_leaf: Any, t_leaf: jax.Array) -> jax.Array:
    if isinstance(g_leaf, jax.Array):
        if g_leaf.dtype == jax.dtypes.float0 or not jnp.issubdtype(t_leaf.dtype, jnp.floating):
            return jnp.zeros_like(t_leaf)
        return g_leaf
    return jnp.zeros_like(t_leaf)


class _WhileLoopBoundedPrim(_HiPrim):
    """HiPrim primitive wrapping a bounded forward/reverse lax.while_loop pair."""

    fwd: Any
    bwd: Any

    def __init__(self, fwd, bwd, in_avals, out_aval):
        self.in_avals, self.out_aval = in_avals, out_aval
        self.params = {"fwd": fwd, "bwd": bwd}
        super().__init__()

    def expand(self, *args):
        return self.fwd(*args)[0]

    def vjp_fwd(self, _nzs_in, /, *args):
        return self.fwd(*args)

    def vjp_bwd_retval(self, res, g):
        return self.bwd(res, _instantiate_zeros(g))

    def jvp(self, primals, tangents):
        return jax.jvp(self.expand, primals, _instantiate_zeros(tangents))

    def batch(self, axis_data, args, dims):
        if not jax.tree.leaves(dims):
            return self(*args), jax.tree.map(lambda _: None, self.out_aval)
        args = _bdims_at_front(axis_data, args, dims)
        in_avals = jax.tree.map(jax.typeof, args)
        out_dims = jax.tree.map(lambda _: 0, self.out_aval)
        out_aval = _unmap_avals(axis_data, self.out_aval, out_dims)
        fwd = _vmap_rule(axis_data, self.fwd, 0, 0)
        bwd = _vmap_rule(axis_data, self.bwd, 0, 0)
        prim = _WhileLoopBoundedPrim(fwd, bwd, in_avals, out_aval)
        return prim(*args), out_dims


def _bounded_while_fwd(
    cond_fun,
    body_fun,
    init_val_flat,
    max_steps,
    cond_consts_flat,
    body_consts_flat,
    init_val_tree,
    cond_aux_tree,
    body_aux_tree,
):
    history_init_flat = tuple(_init_history_array(x, max_steps) for x in init_val_flat)
    init_carry = (
        jnp.array(0, dtype=_COUNT_DTYPE),
        tuple(init_val_flat),
        history_init_flat,
    )
    cond_consts = jax.tree.unflatten(cond_aux_tree, cond_consts_flat)
    body_consts = jax.tree.unflatten(body_aux_tree, body_consts_flat)

    def cond_tup(carry):
        step_idx, current_state_flat, _ = carry
        current_state = jax.tree.unflatten(init_val_tree, current_state_flat)
        return jnp.logical_and(step_idx < max_steps, cond_fun(cond_consts, current_state))

    def body_tup(carry):
        step_idx, current_state_flat, history_flat = carry
        current_state = jax.tree.unflatten(init_val_tree, current_state_flat)
        next_state = body_fun(body_consts, current_state)
        next_state_flat, _ = jax.tree.flatten(next_state)
        next_history_flat = tuple(
            hist.at[step_idx].set(next_x)
            for hist, next_x in zip(history_flat, next_state_flat, strict=True)
        )
        return step_idx + 1, tuple(next_state_flat), next_history_flat

    final_step_idx, final_state_flat, history_final_flat = jax.lax.while_loop(
        cond_tup, body_tup, init_carry
    )
    return (list(final_state_flat), final_step_idx, list(history_final_flat)), (
        list(init_val_flat),
        list(history_final_flat),
        final_step_idx,
        list(cond_consts_flat),
        list(body_consts_flat),
    )


def _bounded_while_bwd(
    body_fun,
    res,
    g,
    init_val_tree,
    body_aux_tree,
):
    init_val_flat, history_flat, num_steps, cond_consts_flat, body_consts_flat = res
    g_final_state_flat, _, g_history_flat = g

    g_final_state_flat = [
        _sanitize_cotangent(g_leaf, t_leaf)
        for g_leaf, t_leaf in zip(g_final_state_flat, init_val_flat, strict=True)
    ]
    g_history_flat = [
        _sanitize_cotangent(g_leaf, t_leaf)
        for g_leaf, t_leaf in zip(g_history_flat, history_flat, strict=True)
    ]
    g_cond_consts_flat = [jnp.zeros_like(x) for x in cond_consts_flat]
    g_body_consts_init_flat = [jnp.zeros_like(x) for x in body_consts_flat]

    # full_history[t] is the input state to forward step t (index 0 is init_val).
    full_history_flat = [
        jnp.concatenate([iv[None], h], axis=0)
        for iv, h in zip(init_val_flat, history_flat, strict=True)
    ]
    body_consts = jax.tree.unflatten(body_aux_tree, body_consts_flat)

    def cond_back(carry):
        t, _, _ = carry
        return t >= 0

    def body_back(carry):
        t, g_carry_flat, g_body_consts_flat = carry
        x_input_flat = [fh[t] for fh in full_history_flat]
        x_input = jax.tree.unflatten(init_val_tree, x_input_flat)
        g_hist_t_flat = [gh[t] for gh in g_history_flat]
        g_active_flat = [gc + gh for gc, gh in zip(g_carry_flat, g_hist_t_flat, strict=True)]
        g_active = jax.tree.unflatten(init_val_tree, g_active_flat)

        _, body_vjp = jax.vjp(body_fun, body_consts, x_input)
        g_body_consts_step, g_prev = body_vjp(g_active)
        g_body_consts_step_flat, _ = jax.tree.flatten(g_body_consts_step)
        g_prev_flat, _ = jax.tree.flatten(g_prev)

        g_prev_flat = [
            _sanitize_cotangent(g_leaf, t_leaf)
            for g_leaf, t_leaf in zip(g_prev_flat, x_input_flat, strict=True)
        ]
        g_body_consts_step_flat = [
            _sanitize_cotangent(g_leaf, t_leaf)
            for g_leaf, t_leaf in zip(g_body_consts_step_flat, body_consts_flat, strict=True)
        ]
        next_g_body_consts_flat = tuple(
            (gc + gs) if jnp.issubdtype(t_leaf.dtype, jnp.floating) else gc
            for gc, gs, t_leaf in zip(
                g_body_consts_flat,
                g_body_consts_step_flat,
                body_consts_flat,
                strict=True,
            )
        )
        return t - 1, tuple(g_prev_flat), next_g_body_consts_flat

    init_carry = (
        num_steps - 1,
        tuple(g_final_state_flat),
        tuple(g_body_consts_init_flat),
    )
    _, g_carry_final_flat, g_body_consts_final_flat = jax.lax.while_loop(
        cond_back, body_back, init_carry
    )

    g_cond_consts_flat = [
        _sanitize_cotangent(g_leaf, t_leaf)
        for g_leaf, t_leaf in zip(g_cond_consts_flat, cond_consts_flat, strict=True)
    ]
    g_body_consts_final_flat = [
        _sanitize_cotangent(g_leaf, t_leaf)
        for g_leaf, t_leaf in zip(g_body_consts_final_flat, body_consts_flat, strict=True)
    ]
    return (
        list(g_carry_final_flat),
        list(g_cond_consts_flat),
        list(g_body_consts_final_flat),
    )


def _while_loop_bounded_scan(
    cond_fun: Callable[[Any], Any],
    body_fun: Callable[[Any], Any],
    init_val: Any,
    max_steps: int,
):
    initial_carry = (
        init_val,
        jnp.array(0, dtype=_COUNT_DTYPE),
        jnp.array(True, dtype=jnp.bool_),
    )
    nan_state = jax.tree.map(
        lambda x: (
            jnp.full_like(x, fill_value=jnp.nan)
            if jnp.issubdtype(x.dtype, jnp.floating)
            else jnp.zeros_like(x)
        ),
        init_val,
    )

    def scan_body(carry, _):
        current_state, counter, cond_prev = carry
        should_run = jax.lax.cond(cond_prev, cond_fun, lambda _: jnp.bool_(False), current_state)
        next_state = jax.lax.cond(should_run, body_fun, lambda s: s, current_state)
        output_state = jax.lax.cond(should_run, lambda: next_state, lambda: nan_state)
        next_counter = counter + should_run.astype(_COUNT_DTYPE)
        return (next_state, next_counter, should_run), output_state

    (final_state, num_steps, _), history = jax.lax.scan(scan_body, initial_carry, length=max_steps)
    return final_state, num_steps, history


def _while_loop_bounded_while_loop(
    cond_fun: Callable[[Any], Any],
    body_fun: Callable[[Any], Any],
    init_val: Any,
    max_steps: int,
):
    cond_aux, converted_cond_fun = jax.jit(cond_fun).trace(init_val).closure_convert()
    body_aux, converted_body_fun = jax.jit(body_fun).trace(init_val).closure_convert()
    init_val_flat, init_val_tree = jax.tree.flatten(init_val)
    cond_aux_flat, cond_aux_tree = jax.tree.flatten(cond_aux)
    body_aux_flat, body_aux_tree = jax.tree.flatten(body_aux)

    def fwd(iv_flat, cc_flat, bc_flat):
        return _bounded_while_fwd(
            converted_cond_fun,
            converted_body_fun,
            iv_flat,
            max_steps,
            cc_flat,
            bc_flat,
            init_val_tree,
            cond_aux_tree,
            body_aux_tree,
        )

    def bwd(res, g):
        return _bounded_while_bwd(
            converted_body_fun,
            res,
            g,
            init_val_tree,
            body_aux_tree,
        )

    args = (init_val_flat, cond_aux_flat, body_aux_flat)
    in_avals = jax.tree.map(jax.typeof, args)
    init_val_avals = in_avals[0]
    out_aval = (
        init_val_avals,
        jax.core.ShapedArray(shape=(), dtype=_COUNT_DTYPE),
        [_add_axis(x, max_steps) for x in init_val_avals],
    )
    final_state_flat, final_step_idx, history_final_flat = _WhileLoopBoundedPrim(
        fwd, bwd, in_avals, out_aval
    )(*args)
    final_state = jax.tree.unflatten(init_val_tree, final_state_flat)
    history_final = jax.tree.unflatten(init_val_tree, history_final_flat)
    return final_state, final_step_idx, history_final


def while_loop_bounded(
    cond_fun: Callable[[Any], Any],
    body_fun: Callable[[Any], Any],
    init_val: Any,
    max_steps: int,
    implementation: Literal["while_loop", "scan"] = "while_loop",
) -> tuple[Any, jax.Array, Any]:
    """Bounded reverse-mode differentiable while_loop.

    Args:
      cond_fun: Loop predicate ``state -> bool``.
      body_fun: Loop body ``state -> next_state``.
      init_val: Initial loop carry pytree.
      max_steps: Static upper bound on executed iterations.
      implementation: ``"while_loop"`` (early-exiting forward/reverse
        ``lax.while_loop`` via ``hijax.HiPrim``) or ``"scan"`` (reference
        ``lax.scan`` + ``lax.cond`` implementation).

    Returns:
      ``(final_state, num_steps, history)`` where ``history`` has leading axis
      ``max_steps`` storing the output state after each executed step (unused
      trailing slots are ``NaN`` for floats and ``0`` otherwise).
    """
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    init_val = jax.tree.map(jnp.asarray, init_val)
    if implementation == "while_loop":
        return _while_loop_bounded_while_loop(cond_fun, body_fun, init_val, max_steps)
    if implementation == "scan":
        return _while_loop_bounded_scan(cond_fun, body_fun, init_val, max_steps)
    raise ValueError(f"Unsupported implementation: {implementation!r}")


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class WhileiLoopState:
    counter: jax.Array
    state: Any
    loop_statistics: Any


@partial(jax.custom_jvp, nondiff_argnums=(0, 1))
def whilei_loop(
    cond_fun: Callable[..., jax.Array],
    compute_state: Callable[..., tuple[Any, Any]],
    init_val: tuple[Any, Any],
    *args: Any,
) -> WhileiLoopState:
    """Differentiable stateless retry loop (`state = compute_state(i, stats, *args)`).

    Only the winning iteration's computation contributes to derivatives, making
    this suitable for adaptive timestep retries where failed attempts should
    not enter the backward graph.
    """

    def body(carry: WhileiLoopState) -> WhileiLoopState:
        new_state, new_stats = compute_state(carry.counter, carry.loop_statistics, *args)
        return WhileiLoopState(
            counter=carry.counter + jnp.int32(1),
            state=new_state,
            loop_statistics=new_stats,
        )

    def cond(carry: WhileiLoopState) -> jax.Array:
        return cond_fun(carry.state, *args)

    return jax.lax.while_loop(
        cond,
        body,
        WhileiLoopState(
            counter=jnp.int32(0),
            state=init_val[0],
            loop_statistics=init_val[1],
        ),
    )


@whilei_loop.defjvp
def _whilei_loop_jvp(cond_fun, compute_state, primals, in_tangents):
    result = whilei_loop(cond_fun, compute_state, *primals)
    final_counter = result.counter
    counter_t = jnp.zeros_like(final_counter, dtype=jax.dtypes.float0)
    stats_t = jax.tree.map(partial(jnp.zeros_like, dtype=jax.dtypes.float0), result.loop_statistics)

    def final_step():
        _, (state_t, _) = jax.jvp(
            compute_state,
            (final_counter - jnp.int32(1), result.loop_statistics, *primals[1:]),
            (counter_t, stats_t, *in_tangents[1:]),
        )
        return result, WhileiLoopState(counter_t, state_t, stats_t)

    def no_step():
        init_state_t, _ = in_tangents[0]
        return result, WhileiLoopState(counter_t, init_state_t, stats_t)

    return jax.lax.cond(final_counter == 0, no_step, final_step)
