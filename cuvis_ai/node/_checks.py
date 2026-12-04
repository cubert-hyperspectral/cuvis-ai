"""Checks that several node constructors share."""

from __future__ import annotations

import math
from typing import Any


def require_eps(eps: Any) -> float:
    """Return ``eps`` as a finite float of 0 or more, or raise ``ValueError``.

    A pipeline YAML gives ``eps: 1e-8`` as text (PyYAML reads a float only with a
    decimal point), so the value is converted first. ``nan`` and ``1e309`` convert
    too, to NaN and infinity, which a check for a negative value alone lets pass,
    and so does a boolean (``eps: true`` is 1.0).
    """
    if isinstance(eps, bool):
        raise ValueError(f"eps must be a finite number >= 0, got {eps!r}")
    try:
        value = float(eps)
    except (TypeError, ValueError):
        raise ValueError(f"eps must be a finite number >= 0, got {eps!r}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"eps must be a finite number >= 0, got {eps!r}")
    return value
