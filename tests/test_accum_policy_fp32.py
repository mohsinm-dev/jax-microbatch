"""Test accumulation policy functionality."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from jax_microbatch import microbatch


def bf16_step_fn(params, state, batch, rngs):
    """Step function that produces bf16 gradients."""
    x, y = batch
    # Cast to bf16 for computation
    x_bf16 = x.astype(jnp.bfloat16)
    params_bf16 = jax.tree_map(lambda p: p.astype(jnp.bfloat16), params)
    
    # Simple linear model
    pred = jnp.dot(x_bf16, params_bf16)
    loss = jnp.mean((pred - y.astype(jnp.bfloat16)) ** 2)
    
    # Gradients will be in bf16
    grads = 2 * jnp.mean((pred - y.astype(jnp.bfloat16))[:, None] * x_bf16, axis=0)
    
    metrics = {"loss": loss}
    
    return loss, grads, metrics, state


@pytest.mark.parametrize("accum_policy,expected_dtype", [
    ("fp32", jnp.float32),
    ("bf16", jnp.bfloat16),
    (None, jnp.bfloat16),  # No casting, keeps original
])
def test_accum_policy_dtypes(accum_policy, expected_dtype):
    """Test that accumulation policy produces expected gradient dtypes."""
    key = jax.random.PRNGKey(42)
    
    batch_size = 8
    steps = 2
    
    x = jax.random.normal(key, (batch_size, 3))
    y = jax.random.normal(jax.random.split(key)[1], (batch_size,))
    params = jnp.ones(3, dtype=jnp.float32)
    
    batch = (x, y)
    rngs = {"dummy": jax.random.PRNGKey(123)}
    
    mb_fn = microbatch(
        bf16_step_fn,
        steps=steps,
        axis_name=None,
        accum_policy=accum_policy,
    )
    
    loss, grads, metrics, _ = mb_fn(params, None, batch, rngs)
    
    # Check gradient dtype
    assert grads.dtype == expected_dtype
    assert jnp.isfinite(grads).all()


def test_accum_policy_vs_accum_dtype_precedence():
    """Test that accum_policy takes precedence over deprecated accum_dtype."""
    key = jax.random.PRNGKey(42)
    
    batch_size = 8
    steps = 2
    
    x = jax.random.normal(key, (batch_size, 3))
    y = jax.random.normal(jax.random.split(key)[1], (batch_size,))
    params = jnp.ones(3)
    
    batch = (x, y)
    rngs = {"dummy": jax.random.PRNGKey(123)}
    
    # accum_policy should win over accum_dtype
    mb_fn = microbatch(
        bf16_step_fn,
        steps=steps,
        axis_name=None,
        accum_policy="fp32",
        accum_dtype=jnp.bfloat16,  # This should be ignored
    )
    
    loss, grads, metrics, _ = mb_fn(params, None, batch, rngs)
    
    # Should be fp32 due to accum_policy, not bf16 from accum_dtype
    assert grads.dtype == jnp.float32


def test_accum_dtype_fallback():
    """Test that accum_dtype works when accum_policy is None."""
    key = jax.random.PRNGKey(42)
    
    batch_size = 8
    steps = 2
    
    x = jax.random.normal(key, (batch_size, 3))
    y = jax.random.normal(jax.random.split(key)[1], (batch_size,))
    params = jnp.ones(3)
    
    batch = (x, y)
    rngs = {"dummy": jax.random.PRNGKey(123)}
    
    mb_fn = microbatch(
        bf16_step_fn,
        steps=steps,
        axis_name=None,
        accum_policy=None,
        accum_dtype=jnp.float32,
    )
    
    loss, grads, metrics, _ = mb_fn(params, None, batch, rngs)
    
    # Should use accum_dtype when accum_policy is None
    assert grads.dtype == jnp.float32


def test_no_accumulation_cast():
    """Test that no casting occurs when both accum_policy and accum_dtype are None."""
    key = jax.random.PRNGKey(42)
    
    batch_size = 8
    steps = 2
    
    x = jax.random.normal(key, (batch_size, 3))
    y = jax.random.normal(jax.random.split(key)[1], (batch_size,))
    params = jnp.ones(3)
    
    batch = (x, y)
    rngs = {"dummy": jax.random.PRNGKey(123)}
    
    mb_fn = microbatch(
        bf16_step_fn,
        steps=steps,
        axis_name=None,
        accum_policy=None,
        accum_dtype=None,
    )
    
    loss, grads, metrics, _ = mb_fn(params, None, batch, rngs)
    
    # Should keep original dtype from step_fn (bf16)
    assert grads.dtype == jnp.bfloat16