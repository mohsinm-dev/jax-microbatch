"""Public API for jax-microbatch.


This package provides a single composable primitive, :func:`microbatch`, which wraps a
per-microbatch training function and executes it with gradient accumulation via
:func:`jax.lax.scan`. The resulting function is safe under :func:`jax.jit`, :func:`jax.pmap`, and
:func:`jax.experimental.pjit` (a.k.a. SPMD) with one cross-replica reduction per step.
"""


from .microbatch import microbatch

__version__ = "0.1.0"
__all__ = ["microbatch", "__version__"]