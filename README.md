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


See `examples` in future releases for full Flax/Optax integration patterns.


Quickstart
----------
- Create a virtualenv and install dev deps: `python3 -m venv .venv && source .venv/bin/activate && make setup`
- Run linters and tests: `make all`
- Just run tests: `make test`

Note: JAX wheels vary by platform/accelerator. For CPU-only installs you can also run:
`pip install -U "jax[cpu]>=0.4.31"` if the default `jax`/`jaxlib` install has issues.
