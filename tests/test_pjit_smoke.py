from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental.pjit import pjit
from jax.sharding import Mesh

from jax_microbatch import microbatch


def _pjit_step(params, state, batch, rngs):
    x, y = batch
    preds = x * params["w"]
    loss = jnp.mean((preds - y) ** 2)


    def _loss_fn(p):
        preds2 = x * p["w"]
        return jnp.mean((preds2 - y) ** 2)

    grads = jax.grad(_loss_fn)(params)
    metrics = {"mse": loss}
    return loss, grads, metrics, state




def test_pjit_runs_single_host_two_devices():
    if jax.device_count() < 2:
         # Skip if not enough devices; smoke test only
        return


    devices = jax.devices()[:2]
    mesh = Mesh(jnp.array(devices), ("data",))


    params = {"w": jnp.array(1.0)}
    state = {}
    x = jnp.ones((32,))
    y = jnp.zeros((32,))
    batch = (x, y)


    wrapped = microbatch(_pjit_step, steps=4, axis_name="data")


    with mesh:
        compiled = pjit(lambda p, s, b, r: wrapped(p, s, b, r))(
            params, state, batch, {"k": jax.random.key(0)}
        )


    # basic assertions
    loss = compiled[0]
    assert jnp.ndim(loss) == 0