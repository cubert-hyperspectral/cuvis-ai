"""Validate the unet plugin manifest."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from cuvis_ai_schemas.plugin import load_plugin_manifest

pytestmark = pytest.mark.unit

# The pinned tag is not frozen here: it moves with every unet release, so the test asserts a
# well-formed tag. The node list is the guard: from v0.7.0 on the plugin ships DynUNet only, its
# segmentation losses, SegMetrics and SegmentationAnomalyScore being cuvis-ai built-ins.
SEMVER_TAG = re.compile(r"v\d+\.\d+\.\d+")

UNET_MANIFEST_PATH = Path("cuvis_ai/configs/plugins/unet.yaml")
PLUGIN_NAME = "unet"
EXPECTED_REPO = "https://github.com/cubert-hyperspectral/cuvis-ai-unet.git"
EXPECTED_PROVIDES = ["cuvis_ai_unet.node.dynunet.DynUNet"]


def test_unet_manifest_names_the_unet_plugin() -> None:
    assert load_plugin_manifest(UNET_MANIFEST_PATH).name == PLUGIN_NAME


def test_unet_manifest_matches_expected_release() -> None:
    manifest = load_plugin_manifest(UNET_MANIFEST_PATH)

    assert getattr(manifest, "repo", None) == EXPECTED_REPO
    tag = getattr(manifest, "tag", None)
    assert tag is not None and SEMVER_TAG.fullmatch(tag), f"unexpected tag: {tag!r}"
    assert [node.class_name for node in manifest.capabilities] == EXPECTED_PROVIDES
