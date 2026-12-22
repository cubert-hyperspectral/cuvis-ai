"""Checks that several node constructors share."""

from __future__ import annotations

import contextlib
import math
import operator
import sys
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from typing import Any

_INT64_MAX = 2**63 - 1


def require_finite(name: str, value: Any, *, positive: bool = False) -> float:
    """Return ``value`` as a finite float of 0 or more, or raise ``ValueError``.

    With ``positive`` the value has to be above 0. A pipeline YAML gives
    ``1e-8`` as text (PyYAML reads a float only with a decimal point), so the
    value is converted first. ``nan`` and ``1e309`` convert too, to NaN and
    infinity, which a check for a negative value alone lets pass, and so does a
    boolean (``true`` is 1.0). An integer too large for a float is refused as well. The
    message names ``name``.
    """
    bound = "> 0" if positive else ">= 0"
    message = f"{name} must be a finite number {bound}, got {value!r}"
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(message) from None
    if not math.isfinite(number) or number < 0 or (positive and number == 0):
        raise ValueError(message)
    return number


def _item_count(value: Any) -> int | None:
    """The number of items of a sequence; ``None`` for anything else.

    Text, a mapping and a set have a length too, but no items in order, so they count
    as no sequence.
    """
    if isinstance(value, (str, bytes, Mapping, AbstractSet)):
        return None
    try:
        return len(value)
    except TypeError:
        return None


def _is_number_within(value: Any, low: float, high: float) -> bool:
    """Whether ``value`` is a number from ``low`` to ``high``; a boolean is none.

    A number written as text counts (PyYAML reads ``1e-1`` as text); other text does not,
    and neither does an integer too large for a float.
    """
    if isinstance(value, bool):
        return False
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return low <= number <= high


def require_int(name: str, value: Any, minimum: int) -> int:
    """Return ``value`` as an int from ``minimum`` to the int64 maximum, or raise ``ValueError``.

    A whole number written as text or as a float (``"2"``, ``2.0``) is converted, so the
    node stores the integer and not the value it was given; an integer and whole-number
    text are read exactly, without a float, whose digits past 2**53 round. A fraction, a
    boolean and anything that is no number are refused, and so is an integer past the
    int64 maximum: a crop side above it fails in torch, and every caller keeps that bound.
    The message names ``name``.
    """
    message = f"{name} must be an integer from {minimum} to {_INT64_MAX}, got {value!r}"
    if isinstance(value, bool):
        raise ValueError(message)
    number = None
    try:
        number = operator.index(value)  # an int or a numpy integer
    except TypeError:
        if isinstance(value, str):
            with contextlib.suppress(ValueError):
                number = int(value)
    if number is None:
        try:
            converted = float(value)
        except (TypeError, ValueError):
            raise ValueError(message) from None
        if not converted.is_integer():
            raise ValueError(message)
        number = int(converted)
    if not minimum <= number <= _INT64_MAX:
        raise ValueError(message)
    return number


def require_fold_ids(name: str, value: Any) -> list[int]:
    """Return ``value`` as a list of int32 fold ids, or raise ``ValueError``.

    An empty list is refused: it would leave out no fold, which leaving the parameter unset
    says as well. The message names ``name``.
    """
    if not _item_count(value):
        raise ValueError(f"{name} must be a list of fold ids, got {value!r}")
    folds = [require_int(name, fold, -(2**31)) for fold in value]
    if max(folds) >= 2**31:
        raise ValueError(f"{name} must hold int32 fold ids, got {value!r}")
    return folds


def require_input_channels(node: str, expected: int, found: int) -> None:
    """Raise ``ValueError`` when a cube has another channel count than its fitted node.

    A cube of one channel would otherwise broadcast over all fitted channels and give a
    plausible result. The message names ``node``.
    """
    if found != expected:
        raise ValueError(f"{node}: input_channels={expected}, but the cube has {found} channels")


def require_length(name: str, value: Any, count: int) -> None:
    """Raise ``ValueError`` unless ``value`` is a sequence of ``count`` items.

    A number, ``None``, text, a mapping and a set are refused the same way.
    """
    if _item_count(value) != count:
        raise ValueError(f"{name} takes {count} values, got {value!r}")


def require_numbers(name: str, values: Any, count: int) -> list[float]:
    """Return the ``count`` items of ``values`` as finite floats, or raise ``ValueError``.

    A negative item is taken. An item written as text is converted (PyYAML reads ``1e-1``
    as text); NaN, infinity, a boolean and text that is no number are refused.
    """
    require_length(name, values, count)
    if not all(_is_number_within(item, -sys.float_info.max, sys.float_info.max) for item in values):
        raise ValueError(f"{name} must hold {count} finite numbers, got {values!r}")
    return [float(item) for item in values]


def require_channels(
    counts: tuple[int, ...], limits: tuple[float, float], /, **colours: Any
) -> None:
    """Raise ``ValueError`` for a colour that is no sequence of ``counts`` channels within ``limits``.

    A colour that is no sequence (``text_color: 5``) is refused the same way, and so
    are text, a mapping and a set, which can have the right length and no channels.
    Each channel has to be a number from ``limits[0]`` to ``limits[1]``, the scale of
    the colour (0 to 255, or 0 to 1).
    """
    low, high = limits
    allowed = " or ".join(str(count) for count in counts)
    for name, colour in colours.items():
        if _item_count(colour) not in counts:
            raise ValueError(f"{name} must have {allowed} channels; got {colour!r}")
        if not all(_is_number_within(channel, low, high) for channel in colour):
            raise ValueError(
                f"{name} channels must be numbers from {low} to {high}; got {colour!r}"
            )


def require_eps(eps: Any) -> float:
    """Return ``eps`` as a finite float of 0 or more, or raise ``ValueError``.

    See :func:`require_finite`.
    """
    return require_finite("eps", eps)
