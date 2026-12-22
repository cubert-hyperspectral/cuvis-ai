"""Keeping the dtype of a module's state when the module is converted."""

from __future__ import annotations

from collections.abc import Callable

from torch import Tensor


def keep_dtype(fn: Callable[[Tensor], Tensor]) -> Callable[[Tensor], Tensor]:
    """Wrap a ``Module._apply`` function so a tensor moves with it but keeps its dtype.

    ``Module.half()``, ``Module.to(dtype=...)`` and Lightning's "16-true" and "bf16-true"
    convert every floating-point buffer. Where ``fn`` would change a tensor's dtype, the
    original tensor moves to ``fn``'s device instead, so no fitted value is rounded.
    """

    def apply(tensor: Tensor) -> Tensor:
        moved = fn(tensor)
        return moved if moved.dtype == tensor.dtype else tensor.to(moved.device)

    return apply
