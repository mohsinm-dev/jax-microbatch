#!/usr/bin/env python3
"""Minimal Flax + Optax + jax-microbatch example with synthetic MNIST-like data."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
from jax_microbatch import microbatch


class SimpleMLP(nn.Module):
    """Simple MLP for MNIST-like classification."""
    
    @nn.compact
    def __call__(self, x: jax.Array, training: bool = True) -> jax.Array:
        x = x.reshape((x.shape[0], -1))  # Flatten
        x = nn.Dense(128)(x)
        x = nn.relu(x)
        x = nn.Dense(64)(x)
        x = nn.relu(x)
        x = nn.Dense(10)(x)  # 10 classes
        return x


def create_synthetic_data(batch_size: int, key: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Create synthetic MNIST-like data."""
    key_x, key_y = jax.random.split(key)
    
    # Synthetic images: 28x28 grayscale
    x = jax.random.normal(key_x, (batch_size, 28, 28, 1))
    
    # Synthetic labels: random integers 0-9
    y = jax.random.randint(key_y, (batch_size,), 0, 10)
    
    return x, y


def compute_loss_and_metrics(params, state, batch, rngs):
    """Compute loss, gradients, and metrics for a single microbatch."""
    x, y = batch
    
    def loss_fn(params):
        logits = model.apply(params, x, training=True, rngs=rngs)
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()
        return loss, logits
    
    (loss, logits), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
    
    # Compute accuracy
    predictions = jnp.argmax(logits, axis=-1)
    accuracy = jnp.mean(predictions == y)
    
    metrics = {"accuracy": accuracy}
    
    return loss, grads, metrics, state


def main():
    """Run a simple training step with microbatching."""
    print("JAX Microbatch + Flax + Optax Example")
    print("=====================================")
    
    # Create model and optimizer
    global model
    model = SimpleMLP()
    optimizer = optax.adam(learning_rate=1e-3)
    
    # Initialize model
    key = jax.random.PRNGKey(42)
    key_init, key_data = jax.random.split(key)
    
    dummy_x = jnp.ones((1, 28, 28, 1))
    params = model.init(key_init, dummy_x, training=False)
    opt_state = optimizer.init(params)
    
    # Create synthetic data (batch_size=30, not divisible by steps=4)
    batch_size = 30
    steps = 4
    pad_to_multiple = 8  # Will pad to 32
    
    x, y = create_synthetic_data(batch_size, key_data)
    batch = (x, y)
    
    print(f"Original batch size: {batch_size}")
    print(f"Steps: {steps}")
    print(f"Pad to multiple: {pad_to_multiple}")
    print(f"Will pad to: {((batch_size + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple}")
    
    # Create microbatch wrapper
    microbatch_step = microbatch(
        compute_loss_and_metrics,
        steps=steps,
        axis_name=None,  # Single device
        accum_policy="fp32",
        pad_to_multiple=pad_to_multiple,
        metrics_reduce="mean"
    )
    
    # Prepare RNGs
    rngs = {"dropout": jax.random.PRNGKey(123)}
    
    # JIT compile the microbatch step
    microbatch_step_jit = jax.jit(microbatch_step)
    
    print("\nRunning microbatch training step...")
    
    # Run one training step
    loss, grads, metrics, _ = microbatch_step_jit(params, None, batch, rngs)
    
    # Apply optimizer update
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    
    print(f"Loss: {loss:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Grad norm: {jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in jax.tree_leaves(grads))):.4f}")
    
    print("\nSuccess! Microbatch training step completed.")


if __name__ == "__main__":
    main()