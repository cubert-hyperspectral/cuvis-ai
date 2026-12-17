"""Validate the rfdetr plugin manifest and its variants rfdetr_train and rfdetr_tensorrt."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml
from cuvis_ai_schemas.plugin import load_plugin_manifest

pytestmark = pytest.mark.unit

# The pinned tag is intentionally not frozen here: pins are refreshed (manually or by
# the plugin-pin-bump workflow) whenever a plugin releases, so this asserts the tag is
# present and well-formed rather than a specific value. The node sets below are the real
# guard against a plugin's exposed surface drifting out of sync with these manifests.
SEMVER_TAG = re.compile(r"v\d+\.\d+\.\d+")

RFDETR_MANIFEST_PATH = Path("cuvis_ai/configs/plugins/rfdetr.yaml")
RFDETR_TRAIN_MANIFEST_PATH = Path("cuvis_ai/configs/plugins/rfdetr_train.yaml")
RFDETR_TENSORRT_MANIFEST_PATH = Path("cuvis_ai/configs/plugins/rfdetr_tensorrt.yaml")
EXPECTED_REPO = "https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr.git"
EXPECTED_PACKAGE = "cuvis-ai-rfdetr"
SEGMENTER = "cuvis_ai_rfdetr.node.rfdetr_segmenter.RFDETRSegmenter"
# The plugin's surface in the order of its own plugins.yaml. Since 0.6.0 the plugin no
# longer ships ScoreFusion, ScoreIntersection and FixedPCAProjection (cuvis-ai built-ins);
# migrate-plugin-nodes rewrites a pipeline that still names them. The three training nodes
# build the model with rfdetr's training stack, so they live in rfdetr_train, the manifest
# that requests the plugin's train extra. RFDETRSegmenter runs on torch without TensorRT, so
# it stays in rfdetr; rfdetr_tensorrt lists it again with the plugin's tensorrt extra.
EXPECTED_PROVIDES = {
    RFDETR_MANIFEST_PATH: [
        "cuvis_ai_rfdetr.node.rfdetr_detector.RFDETRDetector",
        SEGMENTER,
        "cuvis_ai_rfdetr.node.percentile_composite.PercentileComposite",
        "cuvis_ai_rfdetr.node.scalar_minmax_bandslice.ScalarMinMaxBandSlice",
        "cuvis_ai_rfdetr.node.carl_segmenter.CarlSegmenter",
        "cuvis_ai_rfdetr.node.sam_shell_gate.SamShellGate",
        "cuvis_ai_rfdetr.node.rfdetr_score_map.RFDETRScoreMap",
    ],
    RFDETR_TRAIN_MANIFEST_PATH: [
        "cuvis_ai_rfdetr.node.rfdetr_trainable.RFDETRTrainable",
        "cuvis_ai_rfdetr.node.rfdetr_loss.RFDETRCriterionLoss",
        "cuvis_ai_rfdetr.node.rfdetr_map_metric.RFDETRMapMetric",
    ],
    RFDETR_TENSORRT_MANIFEST_PATH: [SEGMENTER],
}
EXPECTED = {
    RFDETR_MANIFEST_PATH: ("rfdetr", []),
    RFDETR_TRAIN_MANIFEST_PATH: ("rfdetr_train", ["train", "augment"]),
    RFDETR_TENSORRT_MANIFEST_PATH: ("rfdetr_tensorrt", ["tensorrt"]),
}
MANIFESTS = sorted(EXPECTED, key=str)
VARIANTS = [path for path in MANIFESTS if path != RFDETR_MANIFEST_PATH]


@pytest.mark.parametrize("path", MANIFESTS, ids=lambda p: p.stem)
def test_rfdetr_manifest_exists(path: Path) -> None:
    assert path.exists(), f"Missing manifest: {path}"


@pytest.mark.parametrize("path", MANIFESTS, ids=lambda p: p.stem)
def test_rfdetr_manifest_names_its_plugin_and_extras(path: Path) -> None:
    manifest = load_plugin_manifest(path)
    name, extras = EXPECTED[path]
    assert manifest.name == name
    assert manifest.package_name == EXPECTED_PACKAGE
    assert list(manifest.extras) == extras


@pytest.mark.parametrize("path", MANIFESTS, ids=lambda p: p.stem)
def test_rfdetr_manifest_matches_expected_release(path: Path) -> None:
    manifest = load_plugin_manifest(path)

    assert getattr(manifest, "repo", None) == EXPECTED_REPO
    tag = getattr(manifest, "tag", None)
    assert tag is not None and SEMVER_TAG.fullmatch(tag), f"unexpected tag: {tag!r}"
    assert [node.class_name for node in manifest.capabilities] == EXPECTED_PROVIDES[path]
    assert all(node.doc_summary for node in manifest.capabilities), "capabilities not generated"


@pytest.mark.parametrize("path", VARIANTS, ids=lambda p: p.stem)
def test_rfdetr_manifests_pin_one_release(path: Path) -> None:
    """The manifests install one package, so the composer needs one source for it."""
    plain = load_plugin_manifest(RFDETR_MANIFEST_PATH)
    variant = load_plugin_manifest(path)
    for field in ("repo", "tag", "path"):  # path: a local override must go into each
        assert getattr(variant, field, None) == getattr(plain, field, None), field


def test_rfdetr_tensorrt_describes_the_segmenter_as_rfdetr_does() -> None:
    """One class, one entry: ports and hyperparameters must not differ between the manifests."""

    def segmenter_entries(path: Path) -> list[dict]:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        return [entry for entry in document["capabilities"] if entry["class_name"] == SEGMENTER]

    plain = segmenter_entries(RFDETR_MANIFEST_PATH)
    assert len(plain) == 1
    assert segmenter_entries(RFDETR_TENSORRT_MANIFEST_PATH) == plain
