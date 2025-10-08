from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import tree_util

from jax_microbatch import microbatch

PyTree = Any




def _toy_step(params: PyTree, state: PyTree, batch: PyTree, rngs: dict[str, jax.Array]):
    x, y = batch
    preds = x @ params["w"] + params["b"]
    loss = jnp.mean((preds - y) ** 2)
    def _loss_fn(p):
        preds2 = x @ p["w"] + p["b"]
        return jnp.mean((preds2 - y) ** 2)
    grads = jax.grad(_loss_fn)(params)
    metrics = {"mse": loss}
    return loss, grads, metrics, state




def _init(d_in: int, d_out: int):
    key = jax.random.key(42)
    kw, kb = jax.random.split(key)
    params = {"w": jax.random.normal(kw, (d_in, d_out)), "b": jax.random.normal(kb, (d_out,))}
    state = {}
    return params, state




def _make_batch(n: int, d_in: int, d_out: int):
    key = jax.random.key(1)
    x = jax.random.normal(key, (n, d_in))
    y = jax.random.normal(key, (n, d_out))
    return (x, y)




def test_equivalence_micro_mean():
    d_in, d_out = 8, 4
    params, state = _init(d_in, d_out)


    batch = _make_batch(32, d_in, d_out)
    rngs = {"dropout": jax.random.key(0)}


    # No accumulation: compute grads on full batch
    def _full_step(p, s, b, r):
        return _toy_step(p, s, b, r)


    loss_full, grads_full, metrics_full, _ = _full_step(params, state, batch, rngs)


    # Accumulation with steps=4
    wrapped = jax.jit(microbatch(_toy_step, steps=4, axis_name=None))
    loss_acc, grads_acc, metrics_acc, _ = wrapped(params, state, batch, rngs)


    tree_util.tree_map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6),
    grads_full, grads_acc)
    np.testing.assert_allclose(loss_full, loss_acc, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(metrics_full["mse"], metrics_acc["mse"], rtol=1e-5, atol=1e-6)
