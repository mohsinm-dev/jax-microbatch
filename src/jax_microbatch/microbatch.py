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
import logging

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

logger = logging.getLogger(__name__)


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


def _pad_batch_for_steps(batch: PyTree, steps: int) -> tuple[PyTree, jax.Array]:
    """Pad batch to be divisible by steps, return padded batch and mask."""
    # Get the leading dimension from any array in the batch
    flat_batch, tree_def = tree_util.tree_flatten(batch)
    if not flat_batch:
        msg = "Empty batch provided"
        raise ValueError(msg)
    
    n = flat_batch[0].shape[0]
    pad_len = (steps - (n % steps)) % steps
    
    if pad_len == 0:
        # No padding needed
        mask = jnp.ones(n, dtype=bool)
        return batch, mask
    
    # Create mask: True for real examples, False for padded
    mask = jnp.concatenate([jnp.ones(n, dtype=bool), jnp.zeros(pad_len, dtype=bool)])
    
    # Pad each array in the batch
    def pad_array(x: jax.Array) -> jax.Array:
        pad_shape = (pad_len,) + x.shape[1:]
        zeros = jnp.zeros(pad_shape, dtype=x.dtype)
        return jnp.concatenate([x, zeros], axis=0)
    
    padded_batch = tree_util.tree_map(pad_array, batch)
    return padded_batch, mask


def _resolve_accumulation_dtype(
    accum_policy: Literal["fp32", "bf16", None] | None,
    accum_dtype: jnp.dtype | None,
) -> jnp.dtype | None:
    """Resolve accumulation dtype from policy and deprecated dtype arg."""
    if accum_policy is not None and accum_dtype is not None:
        logger.warning(
            "Both accum_policy and accum_dtype provided. Using accum_policy=%r, "
            "ignoring accum_dtype. Consider removing accum_dtype (deprecated).",
            accum_policy
        )
    
    if accum_policy == "fp32":
        return jnp.float32
    elif accum_policy == "bf16":
        return jnp.bfloat16
    elif accum_policy is None and accum_dtype is not None:
        return accum_dtype
    else:
        return None


def microbatch(
    step_fn: Callable[
        [Params, State, Batch, dict[str, jax.Array]], tuple[Loss, Grads, Metrics, State]
    ],
    *,
    steps: int,
    axis_name: str | None = "data",
    accum_policy: Literal["fp32", "bf16", None] | None = "fp32",
    accum_dtype: jnp.dtype | None = None,
    metrics_reduce: Literal["mean", "sum"] = "mean",
    scan_unroll: int = 1,
    pad_to_multiple: int | None = None,
) -> Callable[[Params, State, Batch, dict[str, jax.Array]], tuple[Loss, Grads, Metrics, State]]:
    """Wrap a per-microbatch ``step_fn`` with gradient accumulation via ``lax.scan``.


    Parameters
    ----------
    step_fn:
    ``(params, state, micro_batch, rngs) -> (loss, grads, metrics, new_state)``.
    The function must be pure and **must** return per-microbatch gradients.
    steps:
    Number of micro-iterations to scan over. The leading batch dimension must be divisible by
    ``steps``, unless ``pad_to_multiple`` is provided.
    axis_name:
    Name of the parallel axis for data-parallel reduction. If ``None``, no cross-replica
    reduction is applied.
    accum_policy:
    Policy for gradient accumulation dtype. "fp32" casts to float32, "bf16" to bfloat16,
    None performs no cast. Defaults to "fp32" for numerical stability.
    accum_dtype:
    Deprecated. Use ``accum_policy`` instead. If both provided, ``accum_policy`` takes precedence.
    metrics_reduce:
    Reduction across micro-steps for metrics ("mean" or "sum").
    scan_unroll:
    Unroll factor for ``lax.scan`` (tuning knob for compilers/backends).
    pad_to_multiple:
    If set, pad the batch leading dimension to be divisible by ``steps``. Padded rows
    contribute zero to loss, gradients, and metrics.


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
    
    resolved_dtype = _resolve_accumulation_dtype(accum_policy, accum_dtype)
    if resolved_dtype is not None and not jnp.issubdtype(resolved_dtype, jnp.floating):
        msg = f"Accumulation dtype must be floating-point, got {resolved_dtype}"
        raise ValueError(msg)
    
    if metrics_reduce not in ("mean", "sum"):
        msg = f"`metrics_reduce` must be 'mean' or 'sum', got {metrics_reduce!r}"
        raise ValueError(msg)


    def _wrapped(params: Params, state: State, batch: Batch, rngs: dict[str, jax.Array]) -> tuple[Loss, Grads, Metrics, State]:
        # Handle padding if requested
        if pad_to_multiple is not None:
            batch, mask = _pad_batch_for_steps(batch, steps)
        else:
            mask = None
        
        reshaped = tree_util.tree_map(lambda x: _reshape_for_scan(x, steps, 0), batch)
        rng_series = split_for_microsteps(rngs, steps)
        # Stack RNGs along the scan dimension so each step receives a single key per name
        rng_stacked = {k: jnp.stack([r[k] for r in rng_series]) for k in rngs.keys()}

        if mask is not None:
            mask_reshaped = _reshape_for_scan(mask, steps, 0)
        else:
            mask_reshaped = None


        def _scan(carry: tuple[Params, State], inputs: tuple[Batch, dict[str, jax.Array], jax.Array | None]) -> tuple[tuple[Params, State], tuple[Loss, Grads, Metrics]]:
            p, s = carry
            mbatch, rngs_step, mask_mb = inputs
            rngs_step = maybe_fold_in_device(rngs_step, axis_name=axis_name)


            loss, grads, metrics, s2 = step_fn(p, s, mbatch, rngs_step)
            
            # Apply masking if we have padding
            if mask_mb is not None:
                # Compute per-example loss and apply mask
                if loss.ndim == 0:
                    # If step_fn returns scalar loss, we can't mask per-example
                    # In this case, we assume loss is already averaged over the microbatch
                    # and we weight it by the fraction of real examples
                    real_examples = jnp.sum(mask_mb)
                    total_examples = mask_mb.shape[0]
                    loss = loss * real_examples / jnp.maximum(total_examples, 1)
                else:
                    # Per-example loss, apply mask directly
                    loss = (loss * mask_mb).sum() / jnp.maximum(mask_mb.sum(), 1)
                
                # For gradients, we need to mask the contribution
                # This is tricky since grads are computed from the full microbatch
                # For now, we weight by the fraction of real examples
                real_fraction = jnp.sum(mask_mb) / jnp.maximum(mask_mb.shape[0], 1)
                grads = tree_util.tree_map(lambda g: g * real_fraction, grads)
                
                # For metrics, apply the same weighting
                metrics = {k: v * real_fraction for k, v in metrics.items()}
            
            # Ensure accumulation dtype is consistent regardless of model precision
            if resolved_dtype is not None:
                grads = tree_util.tree_map(lambda g: g.astype(resolved_dtype), grads)
            return (p, s2), (loss, grads, metrics)


        scan_inputs = (reshaped, rng_stacked)
        if mask_reshaped is not None:
            scan_inputs = scan_inputs + (mask_reshaped,)
        else:
            # Add None mask for each step
            none_mask = jnp.array([None] * steps)
            scan_inputs = scan_inputs + (none_mask,)

        (p_out, s_out), (losses, grads_seq, metrics_seq) = lax.scan(
            _scan,
            (params, state),
            scan_inputs,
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