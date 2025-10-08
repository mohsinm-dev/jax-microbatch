from __future__ import annotations

import jax
import jax.numpy as jnp

from jax_microbatch import microbatch


def _metric_step(params, state, batch, rngs):
    (x,) = batch
    loss = jnp.mean(x)
    grads = {"g": jnp.array(1.0)}
    metrics = {"mean_x": jnp.mean(x)}
    return loss, grads, metrics, state




def test_metrics_mean_vs_sum():
    x = jnp.arange(16.0)
    batch = (x,)

    wrapped_mean = microbatch(_metric_step, steps=4, axis_name=None, metrics_reduce="mean")
    wrapped_sum = microbatch(_metric_step, steps=4, axis_name=None, metrics_reduce="sum")


    lm, _, mm, _ = wrapped_mean({}, {}, batch, {"k": jax.random.key(0)})
    ls, _, ms, _ = wrapped_sum({}, {}, batch, {"k": jax.random.key(0)})


    assert ms["mean_x"] > mm["mean_x"] # sums > means over same sequence
    assert ls > lm
