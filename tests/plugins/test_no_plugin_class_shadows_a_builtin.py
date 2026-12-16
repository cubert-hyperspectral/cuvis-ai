"""No plugin manifest lists a node class under the class name of a built-in node.

A plugin node takes a built-in node's class name only as a plugin copy, and only until the plugin
release that drops it (see "Plugin copy" in GLOSSARY.md). Two classes under one name make a
registry lookup by short name return the one loaded last, so a script or notebook can get the
wrong class.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from cuvis_ai_schemas.plugin import load_plugin_manifest

pytestmark = pytest.mark.unit

PLUGINS_DIR = Path("cuvis_ai/configs/plugins")
BUILTIN_MANIFESTS = ("cuvis_ai_builtin.yaml", "cuvis_ai_onnx.yaml")

# Named exemptions, each until its plugin drops or renames the class:
# - a plugin copy whose pinned tag still ships it, while the plugin release without it is pending;
#   such a copy also needs the same exemption from REMOVED in test_no_removed_plugin_classes.py;
# - a plugin class that shares a built-in's name before it is settled whether it is a plugin copy
#   or gets a name of its own: cuvis-ai-inspecscrap's two below.
EXEMPT = frozenset(
    {
        "cuvis_ai_inspecscrap.node.class_map_accumulator.ClassMapAccumulator",
        "cuvis_ai_inspecscrap.node.patch_sampler.PatchSampler",
    }
)


def _short(class_path: str) -> str:
    return class_path.rsplit(".", 1)[1]


def _shadowing(builtin_paths: set[str], plugin_paths: set[str]) -> list[str]:
    """Plugin classes whose short name a built-in class already has."""
    builtin_names = {_short(path) for path in builtin_paths}
    return sorted(path for path in plugin_paths - builtin_paths if _short(path) in builtin_names)


def _classes(path: Path) -> set[str]:
    return {entry.class_name for entry in load_plugin_manifest(path).capabilities}


def test_shadowing_finds_a_plugin_class_named_like_a_builtin() -> None:
    builtin = {"cuvis_ai.node.losses.DiceLoss", "cuvis_ai.node.losses.CrossEntropyLoss"}
    plugin = {"some_plugin.node.losses.DiceLoss", "some_plugin.node.net.Backbone"}
    assert _shadowing(builtin, plugin) == ["some_plugin.node.losses.DiceLoss"]


@pytest.mark.parametrize(
    "path",
    sorted(p for p in PLUGINS_DIR.glob("*.yaml") if p.name not in BUILTIN_MANIFESTS),
    ids=lambda p: p.stem,
)
def test_manifest_lists_no_class_under_a_builtin_name(path: Path) -> None:
    builtin = set().union(*(_classes(PLUGINS_DIR / name) for name in BUILTIN_MANIFESTS))
    assert not set(_shadowing(builtin, _classes(path))) - EXEMPT


def test_every_exemption_still_shadows_a_builtin() -> None:
    # Fails once a plugin renames or drops an exempt class: then take it out of EXEMPT.
    builtin = set().union(*(_classes(PLUGINS_DIR / name) for name in BUILTIN_MANIFESTS))
    listed = set().union(
        *(_classes(p) for p in PLUGINS_DIR.glob("*.yaml") if p.name not in BUILTIN_MANIFESTS)
    )
    assert set(_shadowing(builtin, listed)) >= EXEMPT
