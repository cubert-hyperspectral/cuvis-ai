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
    DiceLoss,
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


# The ids 0, 1, 2 and 3 on 1, 2, 4 and 8 pixels, for a four-class head.
WIDE_COUNTS = {0: 1, 1: 2, 2: 4, 3: 8}
WIDE_MASK = torch.tensor(
    [[[i for i, n in WIDE_COUNTS.items() for _ in range(n)]]], dtype=torch.int32
)
WIDE_VALID_IDS = {0: [1, 2, 3], 1: [0, 2, 3], 3: [0, 1, 2]}


@pytest.mark.parametrize("ignore_index", [0, 1, 3])
def test_on_a_four_class_head_the_ids_are_compared_as_they_are(ignore_index: int) -> None:
    """On more than two logits the ids are class indices: the losses compare them as they are, and
    so do SegMetrics, with or without num_classes, and SegmentationAnomalyScore, so
    ``ignore_index=1`` makes only id 1 void."""
    valid = torch.isin(WIDE_MASK, torch.tensor(WIDE_VALID_IDS[ignore_index]))
    logits = torch.randn(1, 1, WIDE_MASK.shape[-1], 4, generator=torch.Generator().manual_seed(0))

    score = SegmentationAnomalyScore(ignore_index=ignore_index).forward(
        logits=logits, targets=WIDE_MASK
    )
    assert torch.equal(score["valid"][..., 0], valid)
    assert torch.equal(score["targets_bool"][..., 0], (WIDE_MASK >= 1) & valid)

    for num_classes in (None, 4):
        seg = SegMetrics(name="seg", num_classes=num_classes, ignore_index=ignore_index)
        seg.forward(logits, WIDE_MASK, context=Context(stage=ExecutionStage.VAL, batch_idx=0))
        acc = seg.pooled_metrics()["pixel_acc"]
        assert int(acc.tp + acc.fp + acc.tn + acc.fn) == int(valid.sum()), num_classes

    per_pixel = F.cross_entropy(logits.permute(0, 3, 1, 2), WIDE_MASK.long(), reduction="none")
    ohem = OHEMCrossEntropyLoss(ratio=1e9, min_kept=0, ignore_index=ignore_index)
    assert torch.allclose(ohem.forward(logits, WIDE_MASK)["loss"], per_pixel[valid].mean())
    cross_entropy = CrossEntropyLoss(ignore_index=ignore_index)
    assert torch.allclose(cross_entropy.forward(logits, WIDE_MASK)["loss"], per_pixel[valid].mean())


# The ids 0, 1 and 2 on 1, 2 and 4 pixels with the void label 1. Where a node folds, id 2 becomes 1
# and is void too; where it reads class indices, only id 1 is void.
FOLD_MASK = torch.tensor([[[0, 1, 1, 2, 2, 2, 2]]], dtype=torch.int32)
FOLD_VALID_IDS = {1: [0], 2: [0], 3: [0, 2], 4: [0, 2]}
# ratio 1e9 with min_kept 0: OHEM keeps every valid pixel.
OHEM_KEEPS_ALL = {"ratio": 1e9, "min_kept": 0}


@pytest.mark.parametrize("channels", [1, 2, 3, 4])
def test_the_five_nodes_fold_on_the_same_heads(channels: int) -> None:
    """Each node decides in its own code whether it folds: SegmentationAnomalyScore and DiceLoss on
    one or two logits, CrossEntropyLoss, OHEMCrossEntropyLoss and SegMetrics without num_classes on
    two. One mask over one to four logits pins that they agree on every head width."""
    valid = torch.isin(FOLD_MASK, torch.tensor(FOLD_VALID_IDS[channels]))
    logits = torch.randn(
        1, 1, FOLD_MASK.shape[-1], channels, generator=torch.Generator().manual_seed(0)
    )
    # The valid pixels cut out. The losses run on them with the default void label, which the cut
    # holds no pixel of, so a node that folds on the wrong heads cannot shrink the cut's pixels too.
    logits_cut = logits[valid].view(1, 1, -1, channels)
    mask_cut = FOLD_MASK[valid].view(1, 1, -1)

    score = SegmentationAnomalyScore(ignore_index=1).forward(logits=logits, targets=FOLD_MASK)
    assert torch.equal(score["valid"][..., 0], valid)

    # The cut gives the same Dice loss: _soft_dice_loss multiplies the void pixels out of both of
    # its sums.
    dice = DiceLoss(ignore_index=1).forward(logits, FOLD_MASK)["loss"]
    assert torch.allclose(dice, DiceLoss().forward(logits_cut, mask_cut)["loss"])

    if channels == 1:
        # CrossEntropyLoss, OHEMCrossEntropyLoss and SegMetrics refuse a single logit, as their
        # test_single_logit_head_raises and test_forward_rejects_a_single_logit_head pin.
        return

    seg = SegMetrics(name="seg", ignore_index=1)
    seg.forward(logits, FOLD_MASK, context=Context(stage=ExecutionStage.VAL, batch_idx=0))
    acc = seg.pooled_metrics()["pixel_acc"]
    assert int(acc.tp + acc.fp + acc.tn + acc.fn) == int(valid.sum())

    # The cut gives the same cross-entropy: both losses are the mean over the valid pixels, and
    # ratio 1e9 with min_kept 0 makes OHEM keep every one of them.
    for loss_class, kwargs in ((CrossEntropyLoss, {}), (OHEMCrossEntropyLoss, OHEM_KEEPS_ALL)):
        loss = loss_class(ignore_index=1, **kwargs).forward(logits, FOLD_MASK)["loss"]
        cut = loss_class(**kwargs).forward(logits_cut, mask_cut)["loss"]
        assert torch.allclose(loss, cut), loss_class.__name__


def test_on_a_four_class_head_an_id_of_four_or_more_raises_and_on_two_it_folds() -> None:
    """The metric nodes check the ids against the channels as the losses do; on two logits (the
    score also on one) id 4 folds into 1 and counts as foreground."""
    logits = torch.randn(1, 1, 3, 4, generator=torch.Generator().manual_seed(0))
    targets = torch.tensor([[[0, 3, 4]]], dtype=torch.int32)
    context = Context(stage=ExecutionStage.VAL, batch_idx=0)
    with pytest.raises(ValueError, match=r"span 0 to 4, outside 0 to 3 \(4 classes\)"):
        SegmentationAnomalyScore().forward(logits=logits, targets=targets)
    with pytest.raises(ValueError, match=r"span 0 to 4, outside 0 to 3 \(4 classes\)"):
        SegMetrics(name="seg").forward(logits, targets, context=context)

    for channels in (1, 2):
        out = SegmentationAnomalyScore().forward(logits=logits[..., :channels], targets=targets)
        assert out["targets_bool"][..., 0].tolist() == [[[False, True, True]]]
    seg = SegMetrics(name="seg")
    seg.forward(logits[..., :2], targets, context=context)
    acc = seg.pooled_metrics()["pixel_acc"]
    assert int(acc.tp + acc.fp + acc.tn + acc.fn) == 3
    assert int(acc.tp + acc.fn) == 2  # ids 3 and 4 fold into 1: two foreground pixels
