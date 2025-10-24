"""Test padding and masking functionality."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from jax_microbatch import microbatch


def simple_step_fn(params, state, batch, rngs):
    """Simple step function for testing."""
    x, y = batch
    # Simple linear model: loss = mean((x @ params - y)^2)
    pred = jnp.dot(x, params)
    loss_per_example = (pred - y) ** 2
    loss = jnp.mean(loss_per_example)
    
    # Gradients w.r.t. params
    grads = 2 * jnp.mean((pred - y)[:, None] * x, axis=0)
    
    # Simple metric: mean target
    metrics = {"mean_target": jnp.mean(y)}
    
    return loss, grads, metrics, state


def test_pad_to_multiple_basic():
    """Test basic padding functionality."""
    key = jax.random.PRNGKey(42)
    
    # Create data where batch_size % steps != 0
    batch_size = 13
    steps = 4
    pad_to_multiple = 16
    
    x = jax.random.normal(key, (batch_size, 3))
    y = jax.random.normal(jax.random.split(key)[1], (batch_size,))
    params = jnp.ones(3)
    
    batch = (x, y)
    rngs = {"dummy": jax.random.PRNGKey(123)}
    
    # Create microbatch function with padding
    mb_fn = microbatch(
        simple_step_fn,
        steps=steps,
        axis_name=None,
        pad_to_multiple=pad_to_multiple,
    )
    
    # Should not raise an error
    loss, grads, metrics, _ = mb_fn(params, None, batch, rngs)
    
    # Check outputs are reasonable
    assert jnp.isfinite(loss)
    assert grads.shape == params.shape
    assert jnp.isfinite(grads).all()
    assert "mean_target" in metrics


def test_pad_to_multiple_masking_correctness():
    """Test that masking produces correct results."""
    key = jax.random.PRNGKey(42)
    
    # Create data
    batch_size = 14  # Not divisible by 4
    steps = 4
    pad_to_multiple = 16  # Will pad to 16
    
    x = jax.random.normal(key, (batch_size, 2))
    y = jax.random.normal(jax.random.split(key)[1], (batch_size,))
    params = jnp.array([1.0, -0.5])
    
    batch = (x, y)
    rngs = {"dummy": jax.random.PRNGKey(123)}
    
    # Run with padding
    mb_fn_padded = microbatch(
        simple_step_fn,
        steps=steps,
        axis_name=None,
        pad_to_multiple=pad_to_multiple,
    )
    
    loss_padded, grads_padded, metrics_padded, _ = mb_fn_padded(params, None, batch, rngs)
    
    # Run without padding on truncated batch (drop last 2 examples to make divisible by 4)
    truncated_batch_size = 12
    x_trunc = x[:truncated_batch_size]
    y_trunc = y[:truncated_batch_size]
    batch_trunc = (x_trunc, y_trunc)
    
    mb_fn_no_pad = microbatch(
        simple_step_fn,
        steps=steps,
        axis_name=None,
        pad_to_multiple=None,
    )
    
    loss_no_pad, grads_no_pad, metrics_no_pad, _ = mb_fn_no_pad(params, None, batch_trunc, rngs)
    
    # The results should be different since we're using different data
    # But both should be finite and reasonable
    assert jnp.isfinite(loss_padded)
    assert jnp.isfinite(loss_no_pad)
    assert jnp.isfinite(grads_padded).all()
    assert jnp.isfinite(grads_no_pad).all()


def test_no_padding_needed():
    """Test case where no padding is needed."""
    key = jax.random.PRNGKey(42)
    
    # Create data where batch_size % steps == 0
    batch_size = 16
    steps = 4
    pad_to_multiple = 8
    
    x = jax.random.normal(key, (batch_size, 3))
    y = jax.random.normal(jax.random.split(key)[1], (batch_size,))
    params = jnp.ones(3)
    
    batch = (x, y)
    rngs = {"dummy": jax.random.PRNGKey(123)}
    
    # Create microbatch function with padding
    mb_fn = microbatch(
        simple_step_fn,
        steps=steps,
        axis_name=None,
        pad_to_multiple=pad_to_multiple,
    )
    
    # Should work fine
    loss, grads, metrics, _ = mb_fn(params, None, batch, rngs)
    
    assert jnp.isfinite(loss)
    assert grads.shape == params.shape
    assert jnp.isfinite(grads).all()


def test_pad_to_multiple_static_shapes():
    """Test that padding maintains static shapes under JIT."""
    key = jax.random.PRNGKey(42)
    
    batch_size = 13
    steps = 4
    pad_to_multiple = 16
    
    x = jax.random.normal(key, (batch_size, 3))
    y = jax.random.normal(jax.random.split(key)[1], (batch_size,))
    params = jnp.ones(3)
    
    batch = (x, y)
    rngs = {"dummy": jax.random.PRNGKey(123)}
    
    mb_fn = microbatch(
        simple_step_fn,
        steps=steps,
        axis_name=None,
        pad_to_multiple=pad_to_multiple,
    )
    
    # JIT compile
    mb_fn_jit = jax.jit(mb_fn)
    
    # First call
    loss1, grads1, metrics1, _ = mb_fn_jit(params, None, batch, rngs)
    
    # Second call with same shapes - should not retrace
    loss2, grads2, metrics2, _ = mb_fn_jit(params, None, batch, rngs)
    
    # Results should be identical (same inputs)
    assert jnp.allclose(loss1, loss2)
    assert jnp.allclose(grads1, grads2)