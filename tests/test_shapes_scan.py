from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import pytest
from jax import tree_util

from jax_microbatch import microbatch

PyTree = Any




def _step(params: PyTree, state: PyTree, batch: PyTree, rngs: dict[str, jax.Array]):
    """Simple per-microbatch step used to validate shapes.


    Computes a linear prediction with MSE loss and returns parameter-shaped grads.
    """
    x, y = batch


    def loss_fn(p):
        pred = x @ p["w"] + p["b"]
        return jnp.mean((pred - y) ** 2)
    loss, grads = jax.value_and_grad(loss_fn)(params)
    metrics = {"mse": loss}
    return loss, grads, metrics, state




def _init_params(d_in: int, d_out: int) -> tuple[PyTree, PyTree]:
    key = jax.random.key(123)
    kw, kb = jax.random.split(key)
    params = {
    "w": jax.random.normal(kw, (d_in, d_out)),
    "b": jax.random.normal(kb, (d_out,)),
    }
    state: PyTree = {}
    return params, state




def _make_batch(n: int, d_in: int, d_out: int) -> PyTree:
    key = jax.random.key(7)
    kx, ky = jax.random.split(key)
    x = jax.random.normal(kx, (n, d_in))
    y = jax.random.normal(ky, (n, d_out))
    return (x, y)




def test_output_and_grad_shapes_are_stable():
    """Verify that microbatching preserves param/grad shapes and returns scalar loss.


    Also ensures repeated calls with the same shapes succeed under jit (compilation stability).
    """
    d_in, d_out = 16, 4
    params, state = _init_params(d_in, d_out)
    batch = _make_batch(32, d_in, d_out) # divisible by steps=4


    wrapped = jax.jit(microbatch(_step, steps=4, axis_name=None))


    loss1, grads1, metrics1, state1 = wrapped(params, state, batch, {"k": jax.random.key(0)})
    loss2, grads2, metrics2, state2 = wrapped(params, state1, batch, {"k": jax.random.key(1)})


    # Loss is scalar
    assert loss1.shape == ()
    assert loss2.shape == ()


    # Grad tree matches param tree shapes
    tree_util.tree_map(lambda p, g: assert_shape_equal(p.shape, g.shape), params, grads1)
    tree_util.tree_map(lambda p, g: assert_shape_equal(p.shape, g.shape), params, grads2)


    # Metrics contain expected keys and scalars
    assert set(metrics1.keys()) == {"mse"}
    assert metrics1["mse"].shape == ()
    assert metrics2["mse"].shape == ()




def assert_shape_equal(a: tuple[int, ...], b: tuple[int, ...]) -> None:
    """Helper that asserts two shape tuples are identical."""
    if a != b:
        raise AssertionError(f"shape mismatch: {a} != {b}")




def test_raises_on_non_divisible_batch():
    """Expect a ValueError when the leading batch dimension isn't divisible by steps."""
    d_in, d_out = 8, 2
    params, state = _init_params(d_in, d_out)
    batch = _make_batch(30, d_in, d_out) # not divisible by steps=4


    wrapped = microbatch(_step, steps=4, axis_name=None)


    with pytest.raises(ValueError):
        _ = wrapped(params, state, batch, {"k": jax.random.key(0)})




def test_different_rng_same_shapes():
    """Different RNGs should not change output/grad *shapes* under the same input shapes."""
    d_in, d_out = 10, 3
    params, state = _init_params(d_in, d_out)
    batch = _make_batch(20, d_in, d_out) # steps=5 → microbatch=4


    wrapped = jax.jit(microbatch(_step, steps=5, axis_name=None))


    out1 = wrapped(params, state, batch, {"k": jax.random.key(0)})
    out2 = wrapped(params, state, batch, {"k": jax.random.key(999)})


    # Compare shapes only
    assert out1[0].shape == out2[0].shape # loss
    tree_util.tree_map(lambda g1, g2: assert_shape_equal(g1.shape, g2.shape), out1[1], out2[1])

