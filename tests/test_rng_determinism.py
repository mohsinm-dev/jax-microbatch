from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from jax_microbatch import microbatch


def _rng_step(params, state, batch, rngs):
    # return the rng value itself (sum) to verify determinism
    key = rngs["k"]
    val = jax.random.uniform(key, ())
    loss = val
    grads = {"w": jnp.array(0.0)}
    metrics = {"val": val}
    return loss, grads, metrics, state




def test_rng_repeated_runs_identical(base_rng):
    params, state = {}, {}
    batch = (jnp.zeros((8, 1)), jnp.zeros((8, 1)))
    rngs = {"k": base_rng}


    wrapped = jax.jit(microbatch(_rng_step, steps=4, axis_name=None))
    out1 = wrapped(params, state, batch, rngs)
    out2 = wrapped(params, state, batch, rngs)


    np.testing.assert_allclose(out1[0], out2[0])
    np.testing.assert_allclose(out1[2]["val"], out2[2]["val"]) # metrics
