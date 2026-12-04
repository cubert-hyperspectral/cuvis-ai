"""Checks that several node constructors share."""

from __future__ import annotations

import math
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from typing import Any


def require_finite(name: str, value: Any, *, positive: bool = False) -> float:
    """Return ``value`` as a finite float of 0 or more, or raise ``ValueError``.

    With ``positive`` the value has to be above 0. A pipeline YAML gives
    ``1e-8`` as text (PyYAML reads a float only with a decimal point), so the
    value is converted first. ``nan`` and ``1e309`` convert too, to NaN and
    infinity, which a check for a negative value alone lets pass, and so does a
    boolean (``true`` is 1.0). The message names ``name``.
    """
    bound = "> 0" if positive else ">= 0"
    message = f"{name} must be a finite number {bound}, got {value!r}"
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(number) or number < 0 or (positive and number == 0):
        raise ValueError(message)
    return number


def require_channels(counts: tuple[int, ...], **colours: Any) -> None:
    """Raise ``ValueError`` for a colour whose number of channels is not one of ``counts``.

    A colour that is no sequence (``text_color: 5``) is refused the same way, and so
    are text, a mapping and a set, which can have the right length and no channels.
    """
    for name, colour in colours.items():
        try:
            channels = len(colour)
        except TypeError:
            channels = None
        if isinstance(colour, (str, bytes, Mapping, AbstractSet)) or channels not in counts:
            allowed = " or ".join(str(count) for count in counts)
            raise ValueError(f"{name} must have {allowed} channels; got {colour!r}")


def require_eps(eps: Any) -> float:
    """Return ``eps`` as a finite float of 0 or more, or raise ``ValueError``.

    See :func:`require_finite`.
    """
    return require_finite("eps", eps)
