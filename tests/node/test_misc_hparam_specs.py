"""Hparam derivation fixes scattered across a handful of unrelated node modules.

Each test here pins one specific defect found while auditing the generated manifest
against the live classes: a dead constructor switch wrongly offered as a working hparam,
a str parameter with an enforced fixed choice set that was not typed as enum, an enforced
bound missing from its spec, or a docstring whose description the numpy parser truncated.
"""

from __future__ import annotations

import inspect

import pytest

from cuvis_ai.node.anomaly.deep_svdd import DeepSVDDCenterTracker, DeepSVDDProjection
from cuvis_ai.node.anomaly_visualization import ChannelSelectorFalseRGBViz, ChannelWeightsViz
from cuvis_ai.node.dimensionality_reduction import FixedPCAProjection, TrainablePCA
from cuvis_ai.node.exported_span import ExportedSpan
from cuvis_ai.node.json_file import TrackingResultsReader
from cuvis_ai.node.labels import BinaryAnomalyLabelMapper
from cuvis_ai.node.losses import ForegroundContrastLoss, IoULoss
from cuvis_ai.node.mask_ops import MaskComposite
from cuvis_ai.node.pipeline_visualization import PipelineComparisonVisualizer
from cuvis_ai.node.spectral_angle_mapper import SpectralObjectMask
from cuvis_ai.node.video import ToVideoNode
from cuvis_ai_core.utils.hparam_specs import derive_hparam_specs

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# TrainablePCA.init_method: accepted and typed, but never read
# ---------------------------------------------------------------------------
def test_trainable_pca_does_not_use_init_method() -> None:
    """``TrainablePCA`` stores ``init_method`` but never branches on it anywhere.

    ``statistical_initialization`` always performs the same eigendecomposition
    regardless of the value passed; there is no second code path for ``"random"``
    to select. Setting it from a manifest hparam would document a choice with no
    effect on the fit.
    """
    source = inspect.getsource(TrainablePCA)
    assert "self.init_method" not in source
    assert "init_method" not in inspect.getsource(TrainablePCA.statistical_initialization)


@pytest.mark.parametrize("node_class", [TrainablePCA, FixedPCAProjection], ids=lambda c: c.__name__)
def test_derived_specs_do_not_offer_init_method(node_class: type) -> None:
    """Neither ``TrainablePCA`` nor its subclass ``FixedPCAProjection`` offers ``init_method``."""
    derived = derive_hparam_specs(node_class)
    assert "init_method" not in derived.specs
    assert "init_method" not in derived.not_described


# ---------------------------------------------------------------------------
# ChannelWeightsViz.max_samples: passed on to the base, never read by this class
# ---------------------------------------------------------------------------
def test_channel_weights_viz_does_not_offer_max_samples() -> None:
    """The heatmap shows the weights of the model, so a sample count changes nothing.

    ``log_every_n_batches``, the other parameter the class passes to its base, is read
    there and stays on offer.
    """
    assert "max_samples" not in inspect.getsource(ChannelWeightsViz.forward)
    derived = derive_hparam_specs(ChannelWeightsViz)
    assert "max_samples" not in derived.specs
    assert "max_samples" not in derived.not_described
    assert "log_every_n_batches" in derived.specs


# ---------------------------------------------------------------------------
# log_every_n_batches: a modulus, so 0 has to be refused when the node is built
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("log_every_n_batches", [0, -1])
@pytest.mark.parametrize(
    "node_class", [ChannelSelectorFalseRGBViz, ChannelWeightsViz, PipelineComparisonVisualizer]
)
def test_visualizers_refuse_a_logging_interval_below_one(
    node_class: type, log_every_n_batches: int
) -> None:
    """An interval of 0 built fine and divided by zero on the first batch of a run."""
    with pytest.raises(ValueError, match="log_every_n_batches"):
        node_class(log_every_n_batches=log_every_n_batches)


# ---------------------------------------------------------------------------
# str parameters with an enforced fixed choice set: must derive as enum
# ---------------------------------------------------------------------------
def test_deep_svdd_projection_kernel_is_enum() -> None:
    """``DeepSVDDProjection.kernel`` only accepts ``"linear"``/``"rbf"`` (else ``ValueError``)."""
    spec = derive_hparam_specs(DeepSVDDProjection).specs["kernel"]
    assert spec.type == "enum"
    assert set(spec.choices) == {"linear", "rbf"}
    assert spec.default == "linear"
    with pytest.raises(ValueError):
        DeepSVDDProjection(in_channels=4, kernel="not-a-kernel")


def test_iou_loss_normalize_method_is_enum() -> None:
    """``IoULoss.normalize_method`` only accepts sigmoid/clamp/minmax (else ``ValueError``)."""
    spec = derive_hparam_specs(IoULoss).specs["normalize_method"]
    assert spec.type == "enum"
    assert set(spec.choices) == {"sigmoid", "clamp", "minmax"}
    assert spec.default == "sigmoid"
    with pytest.raises(ValueError):
        IoULoss(normalize_method="not-a-method")


def test_foreground_contrast_loss_color_space_is_enum() -> None:
    """``ForegroundContrastLoss.color_space`` only accepts rgb/oklab (else ``ValueError``)."""
    spec = derive_hparam_specs(ForegroundContrastLoss).specs["color_space"]
    assert spec.type == "enum"
    assert set(spec.choices) == {"rgb", "oklab"}
    assert spec.default == "rgb"
    with pytest.raises(ValueError):
        ForegroundContrastLoss(color_space="not-a-space")


def test_spectral_object_mask_threshold_is_enum() -> None:
    """``SpectralObjectMask.threshold`` only accepts fixed/otsu (else ``ValueError``)."""
    spec = derive_hparam_specs(SpectralObjectMask).specs["threshold"]
    assert spec.type == "enum"
    assert set(spec.choices) == {"fixed", "otsu"}
    assert spec.default == "fixed"
    with pytest.raises(ValueError):
        SpectralObjectMask(threshold="not-a-mode")


def test_to_video_node_write_mode_is_enum() -> None:
    """``ToVideoNode.write_mode`` only accepts full/partial (else ``ValueError``)."""
    spec = derive_hparam_specs(ToVideoNode).specs["write_mode"]
    assert spec.type == "enum"
    assert set(spec.choices) == {"full", "partial"}
    assert spec.default == "full"
    with pytest.raises(ValueError):
        ToVideoNode(output_video_path="unused.mp4", write_mode="not-a-mode")


# ---------------------------------------------------------------------------
# DeepSVDDCenterTracker.alpha: the constructor's inclusive upper bound was missing
# ---------------------------------------------------------------------------
def test_deep_svdd_center_tracker_alpha_upper_bound_matches_constructor_check() -> None:
    """``alpha``'s ``max`` matches the constructor's own ``0.0 < alpha <= 1.0`` check."""
    spec = derive_hparam_specs(DeepSVDDCenterTracker).specs["alpha"]
    assert spec.max == 1.0
    DeepSVDDCenterTracker(rep_dim=4, alpha=1.0)  # the inclusive bound itself is accepted
    with pytest.raises(ValueError):
        DeepSVDDCenterTracker(rep_dim=4, alpha=1.5)


# ---------------------------------------------------------------------------
# MaskComposite: numpy docstring entries written inline after the name, which the
# section parser truncates to a dangling fragment
# ---------------------------------------------------------------------------
def test_mask_composite_descriptions_are_not_truncated() -> None:
    """``labels``/``levels`` descriptions start with their own first word, not mid-sentence."""
    derived = derive_hparam_specs(MaskComposite)
    assert derived.specs["labels"].description.startswith("One positive integer label")
    assert derived.specs["levels"].description.startswith("One non-negative level")


# ---------------------------------------------------------------------------
# Choice lists of classes the generic manifest tests cannot build (they read a file at
# construction): the spec names the values the constructor's own check takes
# ---------------------------------------------------------------------------
def test_tracking_results_reader_offers_the_formats_its_constructor_takes(tmp_path) -> None:
    """``required_format`` is an enum of the two formats; any other word is refused."""
    spec = derive_hparam_specs(TrackingResultsReader).specs["required_format"]
    assert (spec.type, spec.choices, spec.nullable) == ("enum", ["coco_bbox", "video_coco"], True)

    json_path = tmp_path / "tracks.json"
    json_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="required_format"):
        TrackingResultsReader(json_path=str(json_path), required_format="coco")


def test_exported_span_offers_the_backends_its_constructor_takes() -> None:
    """``backend`` is an enum of the two backends test_exported_span.py builds with."""
    spec = derive_hparam_specs(ExportedSpan).specs["backend"]
    assert (spec.type, spec.choices) == ("enum", ["onnxruntime", "tensorrt"])


def test_binary_label_mapper_does_not_describe_a_default_it_lacks() -> None:
    """``normal_class_ids`` is required, so its description names no default."""
    spec = derive_hparam_specs(BinaryAnomalyLabelMapper).specs["normal_class_ids"]
    assert spec.required
    assert "default" not in spec.description.lower()
