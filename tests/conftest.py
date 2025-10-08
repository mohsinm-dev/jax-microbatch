from __future__ import annotations

import jax
import pytest


@pytest.fixture(scope="session")
def base_rng() -> jax.Array:
    return jax.random.key(0)