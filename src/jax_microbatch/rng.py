from __future__ import annotations

"""RNG utilities for jax-microbatch.


JAX requires explicit PRNG management. These helpers provide minimal, predictable splitting
policies that work across single-host and multi-host SPMD. We keep the API small on purpose.
"""


from typing import Any

import jax

PyTree = Any




def split_for_microsteps(rngs: dict[str, jax.Array], steps: int) -> list[dict[str, jax.Array]]:
    """Split each RNG in ``rngs`` into ``steps`` keys deterministically.


    This returns a list of RNG dicts, one per micro-step. The function does **not** fold in
    device indices; callers may fold based on parallelism strategy if needed.
    """
    if steps < 1:
        msg = "steps must be >= 1"
        raise ValueError(msg)


    series: list[dict[str, jax.Array]] = []
    cursors = rngs.copy()
    for _ in range(steps):
        next_rngs = {k: jax.random.split(v, 2)[0] for k, v in cursors.items()}
        # advance cursors deterministically
        cursors = {k: jax.random.split(v, 2)[1] for k, v in cursors.items()}
        series.append(next_rngs)
    return series




def maybe_fold_in_device(
    rngs: dict[str, jax.Array], *, axis_name: str | None
) -> dict[str, jax.Array]:
    """Fold in the SPMD axis index if ``axis_name`` is provided and active.


    If ``axis_name`` is None, the input is returned unchanged. When provided, the function folds
    the integer axis index into each RNG key to achieve per-device determinism.
    """
    if axis_name is None:
        return rngs
    # ``lax.axis_index`` must be called under a named axis. We assume callers only use this
    # inside mapped/jitted computations when ``axis_name`` is meaningful.
    idx = jax.lax.axis_index(axis_name)
    return {k: jax.random.fold_in(v, idx) for k, v in rngs.items()}

