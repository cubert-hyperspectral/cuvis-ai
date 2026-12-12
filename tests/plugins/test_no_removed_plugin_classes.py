"""No plugin manifest of the catalog lists a plugin class that a plugin release removed."""

from __future__ import annotations

from pathlib import Path

import pytest
from cuvis_ai_schemas.plugin import load_plugin_manifest

from scripts.migrate_plugin_nodes import (
    RENAMED,
    SCORE_FUSION,
    SCORE_INTERSECTION,
    SCORE_RANGE,
    STILL_SHIPPED,
    STRETCH,
)

pytestmark = pytest.mark.unit

CATALOG = Path("cuvis_ai/configs/plugins")

# The plugin copies of cuvis-ai built-ins that patchcore 0.5.0, steervit 0.4.0 and rfdetr 0.6.0
# removed, plus MaskPersistence, which patchcore 0.5.0 dropped without a built-in. A manifest that
# still lists one cannot load its plugin at those releases or later; migrate-plugin-nodes rewrites
# a pipeline that names them. The unet copies in STILL_SHIPPED stay listed until the unet pin
# moves to a release without them.
REMOVED = (frozenset(RENAMED) - STILL_SHIPPED) | {
    SCORE_RANGE,
    STRETCH,
    SCORE_FUSION,
    SCORE_INTERSECTION,
    "cuvis_ai_patchcore.node.temporal.MaskPersistence",
}


@pytest.mark.parametrize("path", sorted(CATALOG.glob("*.yaml")), ids=lambda p: p.stem)
def test_manifest_lists_no_removed_plugin_class(path: Path) -> None:
    listed = {entry.class_name for entry in load_plugin_manifest(path).capabilities}
    assert not listed & REMOVED, sorted(listed & REMOVED)


def test_still_shipped_copies_are_still_listed() -> None:
    # Fails once the unet manifest stops listing a copy (weights_compat's emit_metadata check
    # flags the dropped class at the pin bump first): then drop it from STILL_SHIPPED.
    listed = {
        entry.class_name
        for path in CATALOG.glob("*.yaml")
        for entry in load_plugin_manifest(path).capabilities
    }
    assert STILL_SHIPPED <= listed, sorted(STILL_SHIPPED - listed)
