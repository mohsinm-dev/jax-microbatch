from __future__ import annotations

"""Metric helpers for jax-microbatch.


The helpers in this module are intentionally tiny and framework-agnostic. They operate on JAX
arrays and pytrees of arrays. The functions avoid deep nesting and keep semantics explicit.
"""


from typing import Any

import jax
import jax.numpy as jnp
from jax import tree_util

PyTree = Any




def tree_sum(items: list[PyTree]) -> PyTree:
    """Elementwise sum of a list of pytrees.


    This assumes all pytrees have identical structure. It does not change dtypes and
    therefore can be combined with explicit casts prior to summation.
    """
    if not items:
        msg = "tree_sum expected a non-empty list"
        raise ValueError(msg)

    total = items[0]
    for item in items[1:]:
        total = tree_util.tree_map(lambda a, b: a + b, total, item)
    return total




def tree_mean(items: list[PyTree]) -> PyTree:
    """Elementwise mean of a list of pytrees."""
    n = len(items)
    if n == 0:
        msg = "tree_mean expected a non-empty list"
        raise ValueError(msg)
    return tree_util.tree_map(lambda x: x / n, tree_sum(items))




def reduce_metric_sequence(seq: list[jax.Array], *, mode: str) -> jax.Array:
    """Reduce a list of scalars by mean or sum.


    Parameters
    ----------
    seq:
    A list of JAX scalar arrays.
    mode:
    Either "mean" or "sum".
    """
    if not seq:
        msg = "reduce_metric_sequence expected a non-empty list"
        raise ValueError(msg)
    if mode == "mean":
        stacked = jnp.stack(seq)
        return jnp.mean(stacked)
    if mode == "sum":
        return jnp.sum(jnp.stack(seq))
    msg = "mode must be 'mean' or 'sum'"
    raise ValueError(msg)


def map_metrics(metrics_seq: list[dict[str, jax.Array]], *, mode: str) -> dict[str, jax.Array]:
    """Reduce a list of metric dicts into a single metric dict using ``mode``.


    This assumes every dict in the sequence has the same keys mapping to scalar arrays.
    """
    keys = metrics_seq[0].keys()
    return {k: reduce_metric_sequence([m[k] for m in metrics_seq], mode=mode) for k in keys}