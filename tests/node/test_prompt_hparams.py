"""Tests for derived hparam specs of the prompt source nodes."""

from __future__ import annotations

from cuvis_ai_schemas.plugin import HparamSpec

from cuvis_ai.node.prompts import PointPrompt, TextPrompt
from cuvis_ai_core.utils.hparam_specs import derive_hparam_specs

_TEXT_PROMPT_SPECS_DESCRIPTION = (
    "Each entry is a text prompt scheduled for one frame: '<text>@<frame_id>', where "
    "frame_id is a non-negative integer. A bare '<text>' with no '@<frame_id>' is a "
    "shorthand for frame 0. Two entries may not name different text on the same "
    "frame_id."
)

_TEXT_PROMPT_MODE_DESCRIPTION = (
    "'scheduled' emits a prompt only on the exact frame it was scheduled for, an "
    "empty string on every other frame. 'repeat' keeps the latest scheduled prompt "
    "active (an empty string before the first one) until a later one replaces it."
)

_POINT_PROMPT_POINTS_DESCRIPTION = (
    "Each entry is a point in pixel coordinates, either a ``{x, y, type, "
    "element_id}`` dict or an ``(x, y[, type])`` tuple/list. ``type`` is one of "
    "``positive`` (object), ``negative`` (background), or ``neutral`` (ignored); it "
    "defaults to ``positive`` and, in dict form, is matched case-insensitively. "
    "``element_id`` defaults to 0 and is settable only through the dict form; the "
    "tuple form always uses 0."
)

_POINT_PROMPT_FRAME_ID_DESCRIPTION = "Source frame index on which to emit the points."


def test_text_prompt_hparam_specs_match_expected() -> None:
    """``TextPrompt`` derives a nullable text-spec list and an enum prompt mode."""
    expected = {
        "prompt_specs": HparamSpec(
            type="str",
            list=True,
            required=False,
            nullable=True,
            default=None,
            description=_TEXT_PROMPT_SPECS_DESCRIPTION,
        ),
        "prompt_mode": HparamSpec(
            type="enum",
            required=False,
            nullable=False,
            default="scheduled",
            choices=["repeat", "scheduled"],
            description=_TEXT_PROMPT_MODE_DESCRIPTION,
        ),
    }

    derived = derive_hparam_specs(TextPrompt)

    assert derived.not_described == ()
    assert derived.specs == expected


def test_point_prompt_hparam_specs_match_expected() -> None:
    """``PointPrompt.points`` falls back to json: a list of dict-or-tuple entries
    is not describable as a list of one item type, so the whole parameter is
    reported as a single required json value instead."""
    expected = {
        "points": HparamSpec(
            type="json",
            required=True,
            nullable=False,
            description=_POINT_PROMPT_POINTS_DESCRIPTION,
        ),
        "prompt_frame_id": HparamSpec(
            type="int",
            required=True,
            nullable=False,
            description=_POINT_PROMPT_FRAME_ID_DESCRIPTION,
        ),
    }

    derived = derive_hparam_specs(PointPrompt)

    assert derived.not_described == ()
    assert derived.specs == expected
