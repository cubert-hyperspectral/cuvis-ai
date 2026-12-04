"""Values that built a node and then failed, or misled, on its first batch.

Each is refused when the node is built, so a pipeline that carries one stops at load and
not in the middle of a run, and the manifest can state the limit a form has to keep.
"""

from __future__ import annotations

import pytest
import torch

from cuvis_ai.node.anomaly_visualization import ScoreHeatmapVisualizer, TrackingOverlayNode
from cuvis_ai.node.channel_selector import TopKIndices
from cuvis_ai.node.compositing import LegendStrip
from cuvis_ai.node.losses import AnomalyBCEWithLogits, MSEReconstructionLoss
from cuvis_ai.node.mask_ops import MaskComposite
from cuvis_ai.node.metrics import AnomalyDetectionMetrics
from cuvis_ai.node.preprocessors import BBoxRoiCropNode

pytestmark = pytest.mark.unit

ENTRIES = [["a", [255, 0, 0]], ["b", [0, 255, 0]]]
INT32_MAX = 2**31 - 1

# class, the keyword arguments, the parameter the refusal has to name
REFUSED = [
    # no thresholds: a perfect ranking scored an average precision of -0.0
    (AnomalyDetectionMetrics, {"ap_thresholds": 0}, "ap_thresholds"),
    (AnomalyDetectionMetrics, {"ap_thresholds": 1}, "ap_thresholds"),
    # torch.topk refused the count on the first weights it saw
    (TopKIndices, {"k": -1}, "k"),
    # torch checks a loss's reduction only when the loss is computed
    (AnomalyBCEWithLogits, {"reduction": "median"}, "reduction"),
    (MSEReconstructionLoss, {"reduction": "median"}, "reduction"),
    # the label map is int32
    (MaskComposite, {"labels": [INT32_MAX + 1, 2]}, "labels"),
    # matplotlib refused the name when the first heatmap was drawn
    (ScoreHeatmapVisualizer, {"cmap": "no-such-colormap"}, "cmap"),
    # the blend refused the factor on the first frame with a mask
    (TrackingOverlayNode, {"alpha": -0.1}, "alpha"),
    (TrackingOverlayNode, {"alpha": 1.5}, "alpha"),
    # the swatch is 4 pixels shorter than its tile, and PIL draws no negative box
    (LegendStrip, {"entries": ENTRIES, "tile_height_px": 3}, "tile_height_px"),
    (LegendStrip, {"entries": ENTRIES, "swatch_width_px": -1}, "swatch_width_px"),
    # a negative crop size failed in torch on the first box
    (BBoxRoiCropNode, {"output_size": [-1, 128]}, "output_size"),
    (BBoxRoiCropNode, {"output_size": [256, -1]}, "output_size"),
]


def _case_id(value: object) -> str:
    return getattr(value, "__name__", str(value))


@pytest.mark.parametrize(("node_class", "kwargs", "named"), REFUSED, ids=_case_id)
def test_a_value_that_failed_on_the_first_batch_is_refused_when_built(
    node_class: type, kwargs: dict, named: str
) -> None:
    with pytest.raises(ValueError, match=named):
        node_class(**kwargs)


def test_the_loss_reductions_torch_knows_all_build() -> None:
    for reduction in ("none", "mean", "sum"):
        AnomalyBCEWithLogits(reduction=reduction)
        MSEReconstructionLoss(reduction=reduction)


def test_top_k_of_zero_still_returns_no_index() -> None:
    out = TopKIndices(k=0).forward(weights=torch.ones(3))
    assert out["indices"].numel() == 0


def test_the_largest_label_still_reaches_the_label_map() -> None:
    node = MaskComposite(labels=[INT32_MAX, 2])
    masks = [torch.ones(1, 2, 2, 1, dtype=torch.bool)] * 2
    assert int(node.forward(decisions=masks)["mask"].max()) == INT32_MAX


def test_the_smallest_legend_tile_and_swatch_still_draw() -> None:
    frame = torch.full((1, 30, 120, 3), 0.2, dtype=torch.float32)
    out = LegendStrip(entries=ENTRIES, tile_height_px=4, swatch_width_px=0).forward(frame=frame)
    assert out["frame"].shape[2] == 120


def test_two_thresholds_are_the_fewest_the_average_precision_takes() -> None:
    assert AnomalyDetectionMetrics(ap_thresholds=2).ap_thresholds == 2
