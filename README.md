**A tiny, `pjit`-friendly gradient accumulation utility for JAX.**


- Works under `jit`, `pmap`, and `pjit`.
- Uses `lax.scan` for static shapes and compilation stability.
- Accumulates gradients in `float32` by default (safe with bf16 models).
- Performs **exactly one** cross-replica reduction per optimizer step (if `axis_name` provided).
- Correct, deterministic RNG splitting per micro-step.


```python
from jax_microbatch import microbatch


update = jax.jit(microbatch(per_micro_step, steps=K, axis_name="data"))
loss, grads, metrics, state = update(params, state, batch, rngs)
```


See `examples/flax_mnist_microbatch.py` for a complete Flax/Optax integration example.


## Padding & Masking

When your batch size isn't evenly divisible by the number of microbatch steps, use `pad_to_multiple` to automatically pad the batch:

```python
# Batch size 30, steps=4 → pad to 32, last 2 examples are masked
update = microbatch(step_fn, steps=4, pad_to_multiple=8)
```

Padded rows contribute zero to loss, gradients, and metrics, ensuring numerically correct results without recompilation.


## Accumulation Policy

Control gradient accumulation precision with `accum_policy`:

```python
# Accumulate in fp32 (default, recommended for stability)
update = microbatch(step_fn, steps=4, accum_policy="fp32")

# Accumulate in bf16 (faster, slightly less stable)
update = microbatch(step_fn, steps=4, accum_policy="bf16")

# No casting (use step_fn's native dtype)
update = microbatch(step_fn, steps=4, accum_policy=None)
```


Quickstart
----------
- Create a virtualenv and install dev deps: `python3 -m venv .venv && source .venv/bin/activate && make setup`
- Run linters and tests: `make all`
- Just run tests: `make test`

Note: JAX wheels vary by platform/accelerator. For CPU-only installs you can also run:
`pip install -U "jax[cpu]>=0.4.31"` if the default `jax`/`jaxlib` install has issues.