"""The void label rule the segmentation nodes share: which pixels are void, which ids pass."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from cuvis_ai_schemas.enums import ExecutionStage
from cuvis_ai_schemas.execution import Context

from cuvis_ai.node.conversion import SegmentationAnomalyScore
from cuvis_ai.node.losses import (
    VOID_LABEL_DEFAULT,
    CrossEntropyLoss,
    OHEMCrossEntropyLoss,
    void_mask,
)
from cuvis_ai.node.segmentation_metrics import SegMetrics

IDS = torch.tensor([[[0, 1, 2], [255, 7, 0]]], dtype=torch.int32)


@pytest.mark.parametrize(
    ("ignore_index", "expected"),
    [
        (255, [[0, 0, 0], [1, 0, 0]]),
        (VOID_LABEL_DEFAULT, [[0, 0, 0], [0, 0, 0]]),
        # the fold comes first: every id above 1 becomes 1, so 1 makes every object id void
        (1, [[0, 1, 1], [1, 1, 0]]),
        (0, [[1, 0, 0], [0, 0, 1]]),
    ],
)
def test_a_folding_node_folds_before_it_compares(ignore_index: int, expected: list) -> None:
    void = void_mask("node", IDS, ignore_index, num_classes=None)
    assert void.tolist() == [[[bool(v) for v in row] for row in expected]]


def test_with_classes_set_the_ids_are_compared_as_they_are() -> None:
    targets = torch.tensor([[[0, 1, 2], [3, 1, 4]]])
    assert void_mask("node", targets, 1, num_classes=5).tolist() == [
        [[False, True, False], [False, True, False]]
    ]


def test_an_ignore_index_outside_the_mask_dtype_marks_no_pixel_void() -> None:
    """torch wraps a Python int outside an int32 mask's range when it compares (2**32 equals 0)."""
    targets = torch.zeros(1, 2, 2, dtype=torch.int32)
    assert not void_mask("node", targets, 2**32, num_classes=5).any()
    assert not void_mask("node", targets, -(2**63), num_classes=None).any()


def test_only_the_void_label_may_lie_outside_the_classes() -> None:
    targets = torch.tensor([[[0, 4, 255]]])
    assert void_mask("node", targets, 255, num_classes=5).sum() == 1
    with pytest.raises(ValueError, match=r"^node: target ids span 0 to 255, outside 0 to 4 "):
        void_mask("node", targets, VOID_LABEL_DEFAULT, num_classes=5)


def test_a_folding_node_takes_every_id_from_0_up_and_no_stray_negative_one() -> None:
    assert not void_mask("node", torch.tensor([[[0, 1, 7, 300]]]), 255, num_classes=None).any()
    with pytest.raises(ValueError, match=r"^node: target ids span -1 to 7, but only the void"):
        void_mask("node", torch.tensor([[[0, -1, 7, 255]]]), 255, num_classes=None)


def test_a_mask_of_void_pixels_only_passes_the_check() -> None:
    targets = torch.full((1, 2, 2), 255)
    assert void_mask("node", targets, 255, num_classes=3).all()
    assert void_mask("node", targets[:0], 255, num_classes=3).numel() == 0


@pytest.mark.parametrize(
    ("num_classes", "message"),
    [
        (None, r"^node: target ids span -100 to 4, but no id may be negative \(ids above 1 fold"),
        (5, r"^node: target ids span -100 to 4, outside 0 to 4 \(5 classes\)$"),
    ],
)
def test_without_a_void_label_no_pixel_is_void_and_every_id_is_checked(
    num_classes: int | None, message: str
) -> None:
    """``ignore_index=None``: a -100 in the mask is a stray id, not a void pixel."""
    assert not void_mask("node", torch.tensor([[[0, 1, 4]]]), None, num_classes=num_classes).any()
    with pytest.raises(ValueError, match=message):
        void_mask("node", torch.tensor([[[0, -100, 4]]]), None, num_classes=num_classes)


# One mask for the losses and the metric nodes: the ids 0, 1, 2 and 255 on 1, 2, 4 and 8 pixels,
# so the number of valid pixels names the valid ids.
COUNTS = {0: 1, 1: 2, 2: 4, 255: 8}
MASK = torch.tensor([[[i for i, n in COUNTS.items() for _ in range(n)]]], dtype=torch.int32)
VALID_IDS = {255: [0, 1, 2], 1: [0], 0: [1, 2, 255]}


@pytest.mark.parametrize("ignore_index", [0, 1, 255])
def test_the_loss_the_metrics_and_the_score_agree_on_the_void_pixels(ignore_index: int) -> None:
    """OHEM and CrossEntropyLoss on two-class logits, SegMetrics without num_classes and
    SegmentationAnomalyScore fold the ids above 1 into 1 before the void test, so they train and
    score one pixel set."""
    valid = torch.isin(MASK, torch.tensor(VALID_IDS[ignore_index]))
    logits = torch.randn(1, 1, MASK.shape[-1], 2, generator=torch.Generator().manual_seed(0))

    score = SegmentationAnomalyScore(ignore_index=ignore_index).forward(logits=logits, targets=MASK)
    assert torch.equal(score["valid"][..., 0], valid)

    seg = SegMetrics(name="seg", ignore_index=ignore_index)
    seg.forward(logits, MASK, context=Context(stage=ExecutionStage.VAL, batch_idx=0))
    acc = seg.pooled_metrics()["pixel_acc"]
    assert int(acc.tp + acc.fp + acc.tn + acc.fn) == int(valid.sum())

    # ratio 1e9 and min_kept 0 keep every valid pixel, so the loss is their mean
    ohem = OHEMCrossEntropyLoss(ratio=1e9, min_kept=0, ignore_index=ignore_index)
    per_pixel = F.cross_entropy(logits.permute(0, 3, 1, 2), (MASK > 0).long(), reduction="none")
    assert torch.allclose(ohem.forward(logits, MASK)["loss"], per_pixel[valid].mean())

    cross_entropy = CrossEntropyLoss(ignore_index=ignore_index)
    assert torch.allclose(cross_entropy.forward(logits, MASK)["loss"], per_pixel[valid].mean())
