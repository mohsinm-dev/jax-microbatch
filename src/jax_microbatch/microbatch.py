from __future__ import annotations

"""Gradient accumulation primitive built on :func:`jax.lax.scan`.


This module exposes :func:`microbatch`, a tiny wrapper that executes a per-microbatch step
function across ``steps`` micro-iterations, accumulating gradients in a numerically stable
manner and performing at most one cross-replica reduction per outer step.


Design principles
-----------------
- Use :func:`jax.lax.scan` to keep shapes static under ``jit`` / ``pjit``.
- Accumulate gradients in ``float32`` by default, even if the model runs in bf16/fp16.
- Reduce gradients/metrics across replicas **once** via ``lax.pmean`` when ``axis_name`` is set.
- Keep the public surface small and framework-agnostic (works with Flax, Haiku, Equinox, etc.).
"""


from collections.abc import Callable
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax import lax, tree_util

from .rng import maybe_fold_in_device, split_for_microsteps

PyTree = Any
Params = PyTree
State = PyTree
Batch = PyTree
Grads = PyTree
Metrics = dict[str, jax.Array]
Loss = jax.Array




def _reshape_for_scan(x: jax.Array, steps: int, dim: int = 0) -> jax.Array:
    """Reshape the leading batch dimension into ``[steps, microbatch, ...]``.


    The function raises if the dimension is not divisible by ``steps``. Padding/masking is left
    to higher-level helpers (planned for a subsequent minor release) to keep v0.1 focused.
    """
    if x.shape[dim] % steps != 0:
        msg = "Batch size must be divisible by `steps` (or handle padding upstream)."
        raise ValueError(msg)
    mbs = x.shape[dim] // steps
    new_shape = (steps, mbs) + x.shape[dim + 1 :]
    return x.reshape(new_shape)


def _sum_trees(a: PyTree, b: PyTree) -> PyTree:
    return tree_util.tree_map(lambda x, y: x + y, a, b)


def microbatch(
    step_fn: Callable[
        [Params, State, Batch, dict[str, jax.Array]], tuple[Loss, Grads, Metrics, State]
    ],
    *,
    steps: int,
    axis_name: str | None = "data",
    accum_dtype: jnp.dtype = jnp.float32,
    metrics_reduce: Literal["mean", "sum"] = "mean",
    scan_unroll: int = 1,
) -> Callable[[Params, State, Batch, dict[str, jax.Array]], tuple[Loss, Grads, Metrics, State]]:
    """Wrap a per-microbatch ``step_fn`` with gradient accumulation via ``lax.scan``.


    Parameters
    ----------
    step_fn:
    ``(params, state, micro_batch, rngs) -> (loss, grads, metrics, new_state)``.
    The function must be pure and **must** return per-microbatch gradients.
    steps:
    Number of micro-iterations to scan over. The leading batch dimension must be divisible by
    ``steps``.
    axis_name:
    Name of the parallel axis for data-parallel reduction. If ``None``, no cross-replica
    reduction is applied.
    accum_dtype:
    Dtype used for gradient accumulation. Defaults to ``float32`` for numerical stability.
    Must be a floating-point dtype.
    metrics_reduce:
    Reduction across micro-steps for metrics ("mean" or "sum").
    scan_unroll:
    Unroll factor for ``lax.scan`` (tuning knob for compilers/backends).


    Returns
    -------
    Callable
    ``(params, state, batch, rngs) -> (loss, grads, metrics, new_state)`` configured for
    gradient accumulation.
    
    Raises
    ------
    ValueError
        If ``steps`` < 1, ``accum_dtype`` is not floating-point, or ``metrics_reduce``
        is not "mean" or "sum".
    """
    if steps < 1:
        msg = "`steps` must be >= 1"
        raise ValueError(msg)
    
    if not jnp.issubdtype(accum_dtype, jnp.floating):
        msg = f"`accum_dtype` must be a floating-point dtype, got {accum_dtype}"
        raise ValueError(msg)
    
    if metrics_reduce not in ("mean", "sum"):
        msg = f"`metrics_reduce` must be 'mean' or 'sum', got {metrics_reduce!r}"
        raise ValueError(msg)


    def _wrapped(params: Params, state: State, batch: Batch, rngs: dict[str, jax.Array]) -> tuple[Loss, Grads, Metrics, State]:
        reshaped = tree_util.tree_map(lambda x: _reshape_for_scan(x, steps, 0), batch)
        rng_series = split_for_microsteps(rngs, steps)
        # Stack RNGs along the scan dimension so each step receives a single key per name
        rng_stacked = {k: jnp.stack([r[k] for r in rng_series]) for k in rngs.keys()}


        def _scan(carry: tuple[Params, State], inputs: tuple[Batch, dict[str, jax.Array]]) -> tuple[tuple[Params, State], tuple[Loss, Grads, Metrics]]:
            p, s = carry
            mbatch, rngs_step = inputs
            rngs_step = maybe_fold_in_device(rngs_step, axis_name=axis_name)


            loss, grads, metrics, s2 = step_fn(p, s, mbatch, rngs_step)
            # Ensure accumulation dtype is consistent regardless of model precision
            grads = tree_util.tree_map(lambda g: g.astype(accum_dtype), grads)
            return (p, s2), (loss, grads, metrics)


        (p_out, s_out), (losses, grads_seq, metrics_seq) = lax.scan(
            _scan,
            (params, state),
            (reshaped, rng_stacked),
            unroll=scan_unroll,
        )


        # Local gradient accumulation (micro-mean)
        grads = tree_util.tree_map(lambda g: jnp.mean(g, axis=0), grads_seq)


        # One cross-replica reduction if an axis is provided
        if axis_name:
            grads = lax.pmean(grads, axis_name)


        # Loss/metrics reduction across micro-steps
        loss = jnp.mean(losses) if metrics_reduce == "mean" else jnp.sum(losses)
        # metrics_seq is a dict of arrays stacked along the scan axis; reduce per key
        metrics = {
            k: (jnp.mean(v) if metrics_reduce == "mean" else jnp.sum(v))
            for k, v in metrics_seq.items()
        }
        if axis_name:
            metrics = {k: lax.pmean(v, axis_name) for k, v in metrics.items()}

        return loss, grads, metrics, s_out


    return _wrapped
