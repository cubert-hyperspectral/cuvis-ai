"""The weight rows the packaged plugin manifests may carry: licenses that allow commercial use.

The plugin is not installed in this environment, so its ``WEIGHTS`` tuple is a stand-in module.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

from scripts.commercial_weights import commercial_rows

pytestmark = pytest.mark.unit

_STEERVIT_ROWS = Path(__file__).resolve().parents[2] / "scripts" / "commercial_weights_steervit.py"


def _row(name: str, license: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(name=name, license=license)


def test_commercial_rows_keep_the_permitted_licenses_in_their_order():
    rows = [
        _row("a", "MIT"),
        _row("b", "Research use only"),
        _row("c", "Apache-2.0"),
        _row("d", "SAM License"),
        _row("e", "CC-BY-NC-4.0"),
    ]

    assert [row.name for row in commercial_rows(rows)] == ["a", "c", "d"]


def test_the_steervit_rows_leave_out_the_research_only_checkpoint(monkeypatch):
    plugin_weights = types.ModuleType("cuvis_ai_steervit.weights")
    plugin_weights.WEIGHTS = (  # type: ignore[attr-defined]
        _row("roberta_large", "MIT"),
        _row("steervit_dinov2_base", "Research use only"),
        _row("steervit_dinov2_commercial_base", "Apache-2.0"),
    )
    monkeypatch.setitem(sys.modules, "cuvis_ai_steervit", types.ModuleType("cuvis_ai_steervit"))
    monkeypatch.setitem(sys.modules, "cuvis_ai_steervit.weights", plugin_weights)
    spec = importlib.util.spec_from_file_location("_steervit_rows", _STEERVIT_ROWS)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert [row.name for row in module.WEIGHTS] == [
        "roberta_large",
        "steervit_dinov2_commercial_base",
    ]
