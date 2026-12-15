"""SegMetrics contract: foreground, class-wise and false-alarm metrics over class logits.

The pure-tensor tests feed the node directly: foreground scores average over object frames
only, pixel accuracy counts every frame, the class-wise IoU, the confusion matrix and the
false-alarm rates match hand-counted values, a class absent from a pass is NaN and stays out of
``miou_objects``, several batches pool to the values of one batch, and the state resets at
``batch_idx == 0``. The runs through ``evaluate_split`` and ``GradientTrainer`` are integration
tests in ``tests/training/test_segmentation_metrics_trainer.py``; they take the hand-counted
frames from here.
"""

from __future__ import annotations

import math

import pytest
import torch
from cuvis_ai_schemas.enums import ExecutionStage, NodeCategory
from cuvis_ai_schemas.execution import Context, Metric

from cuvis_ai.node.segmentation_metrics import SegMetrics

pytestmark = pytest.mark.unit

H = W = 8
NAMES = ["bg", "a", "b", "c", "d"]  # K = 5 classes for the hand-counted frames
FALSE_ALARMS = {"false_alarm_frame_rate", "false_alarm_pixel_rate"}
FOREGROUND = {"fg_iou", "fg_dice", "pixel_acc"}
CLASS_WISE = {"iou_a", "iou_b", "iou_c", "iou_d", "miou_objects"}


def _logits_from_mask(mask: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    """One-hot logits [B, H, W, K] whose argmax reproduces ``mask`` exactly."""
    return torch.nn.functional.one_hot(mask.long(), num_classes).float() * 10.0


def _mask_with_block(rows: slice, cols: slice) -> torch.Tensor:
    """[1, H, W] int32 mask with a foreground block at ``[rows, cols]``."""
    m = torch.zeros(1, H, W, dtype=torch.int32)
    m[0, rows, cols] = 1
    return m


def _frames() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Hand-counted 4 x 4 frames with K = 5 classes, each name mapped to (target, prediction).

    A and D are object frames; B, C and F are clean frames. On A, class 1 loses one of its four
    pixels to class 2, class 2 hits one of its two pixels and class 3 is predicted on one
    background pixel. B holds two false alarms, one of class 1 and one of class 4, so class 4
    appears on no object frame. C and F are predicted clean. On D, class 2 misses one pixel of
    its 2 x 2 block.
    """
    a_target = torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 2, 2], [0, 0, 0, 0]])
    a_pred = torch.tensor([[1, 1, 0, 0], [1, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 3]])
    clean = torch.zeros(4, 4, dtype=torch.int64)
    b_pred = clean.clone()
    b_pred[0, 0], b_pred[3, 3] = 1, 4
    d_target = clean.clone()
    d_target[1:3, 1:3] = 2
    d_pred = d_target.clone()
    d_pred[2, 2] = 0
    return {
        "A": (a_target, a_pred),
        "B": (clean, b_pred),
        "C": (clean, clean),
        "D": (d_target, d_pred),
        "F": (clean, clean),
    }


def _batch(*names: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(logits [B, 4, 4, 5], int32 targets [B, 4, 4]) of the named hand-counted frames."""
    frames = _frames()
    targets = torch.stack([frames[n][0] for n in names]).to(torch.int32)
    preds = torch.stack([frames[n][1] for n in names])
    return _logits_from_mask(preds, len(NAMES)), targets


def _ctx(batch_idx: int = 0) -> Context:
    return Context(stage=ExecutionStage.TEST, batch_idx=batch_idx)


def _by_name(out: dict) -> dict[str, float]:
    return {m.name: m.value for m in out["metrics"]}


def _approx(expected: dict[str, float]):
    """Equal or both NaN; the torchmetrics Jaccard index computes in float32."""
    return pytest.approx(expected, rel=1e-6, abs=1e-9, nan_ok=True)


# Pooled over the frames A, B, C, D and F, counted by hand from _frames().
POOLED = {
    "fg_iou": (5 / 7 + 3 / 4) / 2,  # A: inter 5, union 7; D: inter 3, union 4
    "fg_dice": (5 / 6 + 6 / 7) / 2,
    "pixel_acc": 75 / 80,  # wrong pixels: A 2, B 2, D 1
    "false_alarm_frame_rate": 1 / 3,  # B of B, C, F
    "false_alarm_pixel_rate": 2 / 48,
    "iou_a": 3 / 4,
    "iou_b": 4 / 7,  # A: tp 1, fp 1, fn 1; D: tp 3, fn 1
    "iou_c": 0.0,  # only predicted, once on A
    "iou_d": math.nan,  # predicted on clean B only: empty union on the object frames
    "miou_objects": (3 / 4 + 4 / 7 + 0.0) / 3,
}
# aggregation_level="global": the foreground pixels of the object frames A and D summed before the ratio.
# A: target 6 px, predicted 6 px, intersection 5; D: target 4 px, predicted 3 px, intersection 3.
POOLED_GLOBAL = {**POOLED, "fg_iou": (5 + 3) / (7 + 4), "fg_dice": 2 * (5 + 3) / (6 + 6 + 4 + 3)}
BY_LEVEL = pytest.mark.parametrize(
    ("aggregation_level", "expected"), [("samplewise", POOLED), ("global", POOLED_GLOBAL)]
)
# The same metrics as a plain mean of the batch values of the batches [A, B], [C, F], [D].
BATCH_MEAN = {
    "false_alarm_frame_rate": (1.0 + 0.0) / 2,
    "false_alarm_pixel_rate": (2 / 16 + 0.0) / 2,
    "iou_b": (1 / 3 + 3 / 4) / 2,
    "miou_objects": ((3 / 4 + 1 / 3 + 0.0) / 3 + 3 / 4) / 2,
}
PASS_BATCHES = (("A", "B"), ("C", "F"), ("D",))


def test_node_contract() -> None:
    node = SegMetrics(name="SegMetrics")
    assert node._category == NodeCategory.METRIC
    assert set(node.execution_stages) == {ExecutionStage.VAL, ExecutionStage.TEST}
    assert set(node.INPUT_SPECS) == {"logits", "targets"}
    assert set(node.OUTPUT_SPECS) == {"metrics"}
    assert node.aggregation_level == "samplewise"
    assert node.POOLED_METRIC_NAMES == FOREGROUND | FALSE_ALARMS


@pytest.mark.parametrize("aggregation_level", ["samplewise", "global"])
def test_fg_metrics_are_torchmetrics_objects_on_object_frames_only(aggregation_level: str) -> None:
    from torchmetrics.classification import BinaryJaccardIndex
    from torchmetrics.segmentation import DiceScore, MeanIoU

    node = SegMetrics(name="SegMetrics", aggregation_level=aggregation_level)
    assert isinstance(node.fg_dice_metric, DiceScore)
    assert node.fg_dice_metric.aggregation_level == aggregation_level
    iou_type = MeanIoU if aggregation_level == "samplewise" else BinaryJaccardIndex
    assert isinstance(node.fg_iou_metric, iou_type)

    # The false alarm on the clean frame B stays out of fg_iou and fg_dice (fed B, torchmetrics
    # would score it as a 0 frame in samplewise and as false-positive pixels in global); it
    # counts in the false-alarm rates.
    only_a = SegMetrics(name="SegMetrics", num_classes=5, aggregation_level=aggregation_level)
    only_a.forward(*_batch("A"), context=_ctx())
    with_b = SegMetrics(name="SegMetrics", num_classes=5, aggregation_level=aggregation_level)
    with_b.forward(*_batch("A", "B"), context=_ctx())
    for name in ("fg_iou", "fg_dice"):
        assert with_b.compute()[name] == pytest.approx(only_a.compute()[name]), name
    assert with_b.compute()["false_alarm_frame_rate"] == pytest.approx(1.0)


def test_port_contract_with_classes() -> None:
    node = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    out = node.forward(*_batch("A", "B"), context=_ctx())

    assert set(out) == set(node.OUTPUT_SPECS)
    metrics = out["metrics"]
    assert isinstance(metrics, node.OUTPUT_SPECS["metrics"].dtype)
    assert all(isinstance(m, Metric) and isinstance(m.value, float) for m in metrics)
    assert all(m.stage == ExecutionStage.TEST and m.batch_idx == 0 for m in metrics)
    assert node.POOLED_METRIC_NAMES == FOREGROUND | FALSE_ALARMS | CLASS_WISE
    # The torchmetrics states are not persistent: checkpoints keep their keys.
    assert node.state_dict() == {}
    assert SegMetrics(name="SegMetrics", aggregation_level="global").state_dict() == {}


@pytest.mark.parametrize("aggregation_level", ["samplewise", "global"])
def test_no_metric_state_is_float64(aggregation_level: str) -> None:
    """Apple MPS has no float64: a float64 state would fail when the pipeline moves there."""
    from torchmetrics import Metric as TorchMetric

    node = SegMetrics(
        name="SegMetrics", num_classes=5, class_names=NAMES, aggregation_level=aggregation_level
    )
    node.forward(*_batch("A", "B"), context=_ctx())
    states = [
        (f"{type(metric).__name__}.{name}", tensor.dtype)
        for metric in node.modules()
        if isinstance(metric, TorchMetric)
        for name, value in metric.metric_state.items()
        for tensor in (value if isinstance(value, list) else [value])
    ]
    assert states
    assert [state for state, dtype in states if dtype == torch.float64] == []


def test_perfect_prediction_scores_one() -> None:
    node = SegMetrics(name="SegMetrics")
    targets = _mask_with_block(slice(2, 4), slice(2, 4))
    out = node.forward(
        _logits_from_mask(targets), targets, context=Context(stage=ExecutionStage.VAL)
    )

    metrics = out["metrics"]
    assert all(isinstance(m, Metric) for m in metrics)
    by_name = {m.name: m.value for m in metrics}
    assert by_name["fg_iou"] == pytest.approx(1.0)
    assert by_name["fg_dice"] == pytest.approx(1.0)
    assert by_name["pixel_acc"] == pytest.approx(1.0)
    assert all(m.stage == ExecutionStage.VAL for m in metrics)


def test_partial_overlap_iou_dice() -> None:
    # gt block 2x2 (4 px), prediction shifted to overlap 2 px: inter=2, union=6 -> IoU=1/3, Dice=1/2.
    node = SegMetrics(name="SegMetrics")
    targets = _mask_with_block(slice(2, 4), slice(2, 4))
    pred = _mask_with_block(slice(2, 4), slice(3, 5))
    out = node.forward(_logits_from_mask(pred), targets, context=Context(stage=ExecutionStage.VAL))

    by_name = {m.name: m.value for m in out["metrics"]}
    assert by_name["fg_iou"] == pytest.approx(1 / 3)
    assert by_name["fg_dice"] == pytest.approx(0.5)
    # 4 px false-negative-ish + 4 px predicted, 2 overlap -> 4 wrong pixels out of H*W
    assert by_name["pixel_acc"] == pytest.approx(1 - 4 / (H * W))


def test_normal_frames_skip_fg_scores_but_count_pixels() -> None:
    # Batch of two frames: one all-background (perfectly predicted), one object frame with
    # partial overlap. fg-IoU/Dice average over the object frame only; pixel accuracy pools both.
    node = SegMetrics(name="SegMetrics")
    targets = torch.cat(
        [_mask_with_block(slice(0, 0), slice(0, 0)), _mask_with_block(slice(2, 4), slice(2, 4))]
    )
    pred = torch.cat(
        [_mask_with_block(slice(0, 0), slice(0, 0)), _mask_with_block(slice(2, 4), slice(3, 5))]
    )
    out = node.forward(_logits_from_mask(pred), targets, context=Context(stage=ExecutionStage.VAL))

    by_name = {m.name: m.value for m in out["metrics"]}
    assert by_name["fg_iou"] == pytest.approx(1 / 3)  # not diluted by the normal frame
    assert by_name["fg_dice"] == pytest.approx(0.5)
    assert by_name["pixel_acc"] == pytest.approx(1 - 4 / (2 * H * W))


def test_compute_aggregates_pass_and_resets_at_batch_zero() -> None:
    node = SegMetrics(name="SegMetrics")
    targets = _mask_with_block(slice(2, 4), slice(2, 4))
    perfect = _logits_from_mask(targets)
    shifted = _logits_from_mask(_mask_with_block(slice(2, 4), slice(3, 5)))

    # One eval pass: batch 0 perfect, batch 1 partial -> aggregate = mean over both frames.
    node.forward(perfect, targets, context=Context(stage=ExecutionStage.VAL, batch_idx=0))
    node.forward(shifted, targets, context=Context(stage=ExecutionStage.VAL, batch_idx=1))
    agg = node.compute()
    assert agg["fg_iou"] == pytest.approx((1.0 + 1 / 3) / 2)
    assert agg["fg_dice"] == pytest.approx((1.0 + 0.5) / 2)

    # A new pass starting at batch_idx == 0 drops the previous accumulators.
    node.forward(shifted, targets, context=Context(stage=ExecutionStage.VAL, batch_idx=0))
    agg = node.compute()
    assert agg["fg_iou"] == pytest.approx(1 / 3)
    assert agg["fg_dice"] == pytest.approx(0.5)


def test_without_a_context_calls_pool_until_reset() -> None:
    # A direct caller (a notebook, a script) pools its calls the way the trainer pools a pass,
    # and starts a new pass with reset().
    node = SegMetrics(name="SegMetrics")
    targets = _mask_with_block(slice(2, 4), slice(2, 4))
    perfect = _logits_from_mask(targets)
    shifted = _logits_from_mask(_mask_with_block(slice(2, 4), slice(3, 5)))
    node.forward(perfect, targets)
    node.forward(shifted, targets)
    assert node.compute()["fg_iou"] == pytest.approx((1.0 + 1 / 3) / 2)
    node.reset()
    node.forward(shifted, targets)
    assert node.compute()["fg_iou"] == pytest.approx(1 / 3)


def test_without_a_context_the_confusion_matrix_pools_until_reset() -> None:
    node = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    node.forward(*_batch("A", "D"))
    once = node.confusion_matrix()
    node.forward(*_batch("A", "D"))
    assert torch.equal(node.confusion_matrix(), 2 * once)
    node.reset()
    assert node.confusion_matrix().sum() == 0


def test_compute_nan_without_object_frames() -> None:
    node = SegMetrics(name="SegMetrics")
    targets = torch.zeros(1, H, W, dtype=torch.int32)
    node.forward(_logits_from_mask(targets), targets, context=Context(stage=ExecutionStage.VAL))
    agg = node.compute()
    assert math.isnan(agg["fg_iou"]) and math.isnan(agg["fg_dice"])
    assert agg["pixel_acc"] == pytest.approx(1.0)


def test_golden_class_iou_confusion_matrix_and_false_alarms() -> None:
    node = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    batch = node.forward(*_batch("A", "B", "C"), context=_ctx())

    # The batch reports every value it defines; iou_d has an empty union, so it is left out.
    assert _by_name(batch) == pytest.approx(
        {
            "fg_iou": 5 / 7,
            "fg_dice": 5 / 6,
            "pixel_acc": 44 / 48,
            "false_alarm_frame_rate": 1 / 2,
            "false_alarm_pixel_rate": 2 / 32,
            "iou_a": 3 / 4,
            "iou_b": 1 / 3,
            "iou_c": 0.0,
            "miou_objects": (3 / 4 + 1 / 3 + 0.0) / 3,
        }
    )
    pooled = node.compute()
    assert math.isnan(pooled.pop("iou_d"))
    assert pooled == pytest.approx(_by_name(batch))

    object_counts = [  # rows target class, columns predicted class, frame A only
        [9, 0, 0, 1, 0],
        [0, 3, 1, 0, 0],
        [1, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    assert node.confusion_matrix(object_frames_only=True).tolist() == object_counts
    every_frame = node.confusion_matrix()
    assert every_frame.dtype == torch.int64
    assert every_frame[0].tolist() == [39, 1, 0, 1, 1]  # + B and C, all background targets
    assert every_frame[1:].tolist() == object_counts[1:]


def test_class_absent_from_pass_is_nan_and_left_out_of_mean() -> None:
    # Without class_names the metrics are named after the class ids.
    node = SegMetrics(name="SegMetrics", num_classes=4)
    targets = torch.zeros(1, 4, 4, dtype=torch.int32)
    targets[0, 0, :2] = 1
    targets[0, 3, :] = 2
    pred = targets.clone()
    pred[0, 3, 0] = 0  # class 2 misses one of four pixels; class 3 occurs nowhere
    out = node.forward(_logits_from_mask(pred, 4), targets, context=_ctx())

    by_name = _by_name(out)
    assert "iou_class_3" not in by_name  # no NaN on the metrics port
    assert by_name["iou_class_1"] == pytest.approx(1.0)
    assert by_name["iou_class_2"] == pytest.approx(3 / 4)
    pooled = node.compute()
    assert math.isnan(pooled["iou_class_3"])
    assert pooled["miou_objects"] == pytest.approx((1.0 + 3 / 4) / 2)  # class 3 left out
    # The pass had no clean frame: the false-alarm rates have nothing to count.
    assert math.isnan(pooled["false_alarm_frame_rate"])
    assert math.isnan(pooled["false_alarm_pixel_rate"])
    class_wise = {"iou_class_1", "iou_class_2", "iou_class_3", "miou_objects"}
    assert set(node.pooled_metrics()) == FOREGROUND | class_wise


def test_pass_of_clean_frames_only() -> None:
    node = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    out = node.forward(*_batch("B", "C"), context=_ctx(0))
    node.forward(*_batch("F"), context=_ctx(1))

    # A batch without object frames reports no fg_iou or fg_dice.
    assert set(_by_name(out)) == {"pixel_acc"} | FALSE_ALARMS
    pooled = node.compute()
    assert pooled["false_alarm_frame_rate"] == pytest.approx(1 / 3)
    assert pooled["false_alarm_pixel_rate"] == pytest.approx(2 / 48)
    for name in ("fg_iou", "fg_dice", "iou_a", "iou_b", "iou_c", "iou_d", "miou_objects"):
        assert math.isnan(pooled[name]), name
    # Only the objects that saw a batch are offered for pooling.
    assert set(node.pooled_metrics()) == {"pixel_acc"} | FALSE_ALARMS
    assert node.confusion_matrix(object_frames_only=True).sum() == 0
    assert node.confusion_matrix()[0].tolist() == [46, 1, 0, 0, 1]


@BY_LEVEL
def test_batches_pool_to_the_values_of_one_batch(aggregation_level: str, expected: dict) -> None:
    kwargs = {"num_classes": 5, "class_names": NAMES, "aggregation_level": aggregation_level}
    whole = SegMetrics(name="SegMetrics", **kwargs)
    whole.forward(*_batch("A", "B", "C", "D", "F"), context=_ctx())
    split = SegMetrics(name="SegMetrics", **kwargs)
    batch_values = [
        _by_name(split.forward(*_batch(*names), context=_ctx(i)))
        for i, names in enumerate(PASS_BATCHES)
    ]

    for result in (whole.compute(), split.compute()):
        assert result == _approx(expected)
    # The pooled objects give the same values as compute().
    pooled_objects = {k: float(m.compute()) for k, m in split.pooled_metrics().items()}
    assert pooled_objects == _approx({k: expected[k] for k in pooled_objects})
    assert torch.equal(whole.confusion_matrix(), split.confusion_matrix())
    assert torch.equal(
        whole.confusion_matrix(object_frames_only=True),
        split.confusion_matrix(object_frames_only=True),
    )
    # A mean over the batch values would give other numbers.
    for name, batch_mean in BATCH_MEAN.items():
        values = [v[name] for v in batch_values if name in v]
        assert sum(values) / len(values) == pytest.approx(batch_mean)
        assert batch_mean != pytest.approx(POOLED[name])


@BY_LEVEL
def test_fg_dice_takes_update_so_a_batch_costs_the_same_late_in_a_pass(
    monkeypatch, aggregation_level: str, expected: dict
) -> None:
    """``DiceScore`` keeps one list entry per batch, and ``Metric.forward`` copies the whole
    accumulated state on every call: fed through ``forward``, batch n of a pass copies n entries.
    """
    node = SegMetrics(name="SegMetrics", num_classes=5, aggregation_level=aggregation_level)

    def _refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("fg_dice_metric.forward copies the accumulated lists on every batch")

    monkeypatch.setattr(node.fg_dice_metric, "forward", _refuse)
    first = _by_name(node.forward(*_batch("A", "D"), context=_ctx(0)))
    second = _by_name(node.forward(*_batch("D", "B"), context=_ctx(1)))

    # The port still carries each batch's own value: A and D pooled by the level, then D alone
    # (the clean frame B stays out).
    assert first["fg_dice"] == pytest.approx(expected["fg_dice"])
    assert second["fg_dice"] == pytest.approx(6 / 7)
    # Pooled over the object frames A, D and D.
    pooled = {
        "samplewise": (5 / 6 + 2 * 6 / 7) / 3,
        "global": 2 * (5 + 2 * 3) / (6 + 6 + 2 * (4 + 3)),
    }[aggregation_level]
    assert node.compute()["fg_dice"] == pytest.approx(pooled)
    assert len(node.fg_dice_metric.numerator) == 2  # one entry per batch with object frames


def test_reset_at_batch_zero_starts_a_new_pass() -> None:
    node = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    node.forward(*_batch("A", "B"), context=_ctx(0))
    node.forward(*_batch("D"), context=_ctx(0))  # batch 0 again: a new pass

    pooled = node.compute()
    assert pooled["iou_b"] == pytest.approx(3 / 4)  # D alone
    assert math.isnan(pooled["iou_a"]) and math.isnan(pooled["iou_c"])
    assert pooled["miou_objects"] == pytest.approx(3 / 4)
    assert math.isnan(pooled["false_alarm_frame_rate"])  # B belonged to the previous pass
    assert set(node.pooled_metrics()) == FOREGROUND | CLASS_WISE
    assert node.compute()["fg_iou"] == pytest.approx(3 / 4)  # D alone
    assert node.confusion_matrix().sum() == 16
    assert node.confusion_matrix()[2].tolist() == [1, 0, 3, 0, 0]


def test_a_second_val_loader_starts_a_pass_of_its_own() -> None:
    """Lightning counts batch_idx from 0 in each val loader, so each loader is one pass. It logs
    a loader's values when that loader ends (``tests/training``); ``compute()`` and
    ``confusion_matrix()`` then hold the last loader."""
    node = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    last = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    for batch_idx, names in enumerate((("A", "B"), ("C",))):  # loader 0
        node.forward(*_batch(*names), context=_ctx(batch_idx))
    for batch_idx, names in enumerate((("D",), ("F",))):  # loader 1
        node.forward(*_batch(*names), context=_ctx(batch_idx))
        last.forward(*_batch(*names), context=_ctx(batch_idx))

    assert node.compute() == _approx(last.compute())
    for object_frames_only in (False, True):
        assert torch.equal(
            node.confusion_matrix(object_frames_only=object_frames_only),
            last.confusion_matrix(object_frames_only=object_frames_only),
        )


def test_without_num_classes_keeps_the_old_names_and_adds_false_alarms() -> None:
    node = SegMetrics(name="SegMetrics")
    class_logits, class_targets = _batch("A", "B")
    targets = (class_targets >= 1).to(torch.int32)  # binary masks, two-class logits
    logits = _logits_from_mask((class_logits.argmax(dim=-1) >= 1).long())
    out = node.forward(logits, targets, context=_ctx())

    assert set(_by_name(out)) == FOREGROUND | FALSE_ALARMS
    assert set(node.compute()) == FOREGROUND | FALSE_ALARMS
    assert _by_name(out)["fg_iou"] == pytest.approx(5 / 7)  # unchanged definition
    assert node.compute()["false_alarm_pixel_rate"] == pytest.approx(2 / 16)
    with pytest.raises(RuntimeError, match="needs num_classes"):
        node.confusion_matrix()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_classes": 1}, "num_classes must be an int >= 2"),
        ({"num_classes": True}, "num_classes must be an int >= 2"),
        ({"num_classes": 3.0}, "num_classes must be an int >= 2"),
        ({"class_names": ["bg", "a"]}, "class_names needs num_classes"),
        ({"num_classes": 3, "class_names": "abc"}, "class_names must be a list of names"),
        # A set or a dict has no class id order: the names would attach to the ids by hash.
        ({"num_classes": 3, "class_names": {"bg", "a", "b"}}, "in class id order, got a set"),
        ({"num_classes": 3, "class_names": {"bg": 0, "a": 1, "b": 2}}, "order, got a dict"),
        ({"num_classes": 3, "class_names": ["bg", "a"]}, "one name per class id"),
        ({"num_classes": 3, "class_names": ["bg", "a", "a"]}, "distinct, non-empty"),
        ({"num_classes": 3, "class_names": ["bg", "a", ""]}, "distinct, non-empty"),
        # Names that are no strings, and some not hashable: refused before they meet a set.
        ({"num_classes": 3, "class_names": [{"a": 1}, {"b": 2}, {"c": 3}]}, "distinct, non-empty"),
        ({"aggregation_level": "mean"}, "aggregation_level must be 'samplewise' or 'global'"),
        ({"aggregation_level": None}, "aggregation_level must be 'samplewise' or 'global'"),
    ],
)
def test_invalid_hparams_raise(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        SegMetrics(name="SegMetrics", **kwargs)


def test_forward_rejects_a_single_logit_head() -> None:
    # The argmax over one channel is always 0: a head that fires everywhere would log no
    # foreground and no false alarm.
    targets = torch.zeros(2, 8, 8, dtype=torch.int32)
    targets[0, 2:5, 2:5] = 1
    with pytest.raises(ValueError, match="single logit"):
        SegMetrics().forward(torch.full((2, 8, 8, 1), 10.0), targets, context=_ctx())


def test_forward_rejects_logits_and_targets_that_do_not_fit_num_classes() -> None:
    node = SegMetrics(name="SegMetrics", num_classes=5)
    logits, targets = _batch("A")
    with pytest.raises(ValueError, match="logits have 3 channels"):
        node.forward(logits[..., :3], targets, context=_ctx())
    with pytest.raises(ValueError, match="outside 0 to 4"):
        node.forward(logits, targets.masked_fill(targets == 2, 7), context=_ctx())
    with pytest.raises(ValueError, match="outside 0 to 4"):
        node.forward(logits, targets.masked_fill(targets == 0, -1), context=_ctx())


def test_empty_batch_adds_nothing() -> None:
    node = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    node.forward(*_batch("A", "B"), context=_ctx(0))
    before = node.compute()
    logits, targets = _batch("A")
    out = node.forward(logits[:0], targets[:0], context=_ctx(1))

    assert out == {"metrics": []}
    assert node.compute() == _approx(before)
    assert node.confusion_matrix().sum() == 32
    # As the first batch of a pass it still starts a new pass, the counts included.
    out = node.forward(logits[:0], targets[:0], context=_ctx(0))
    assert out == {"metrics": []} and node.pooled_metrics() == {}
    assert node.confusion_matrix().sum() == 0


def test_without_a_context_an_empty_batch_adds_nothing() -> None:
    node = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    node.forward(*_batch("A", "B"))
    before = node.compute()
    logits, targets = _batch("A")

    assert node.forward(logits[:0], targets[:0]) == {"metrics": []}
    assert node.compute() == _approx(before)
    assert node.confusion_matrix().sum() == 32


VOID = 255
# The frames A, B and D with three void pixels: A's wrong pixels (1, 1) and (3, 3) and B's
# class 1 false alarm at (0, 0). Counted by hand over the valid pixels only.
VOID_POOLED = {
    "fg_iou": (4 / 5 + 3 / 4) / 2,  # A: inter 4, union 5; D: inter 3, union 4
    "fg_dice": (8 / 9 + 6 / 7) / 2,
    "pixel_acc": 42 / 45,  # valid pixels: A 14, B 15, D 16; wrong: A (2, 3), B (3, 3), D (2, 2)
    "false_alarm_frame_rate": 1.0,  # B still predicts class 4 at (3, 3)
    "false_alarm_pixel_rate": 1 / 15,
    "iou_a": 1.0,
    "iou_b": 4 / 6,  # A: inter 1, union 2; D: inter 3, union 4
    "iou_c": math.nan,  # its one prediction, (3, 3) on A, is void
    "iou_d": math.nan,
    "miou_objects": (1.0 + 4 / 6) / 2,
}
VOID_POOLED_GLOBAL = {
    **VOID_POOLED,
    "fg_iou": (4 + 3) / (5 + 4),
    "fg_dice": 2 * (4 + 3) / (5 + 4 + 4 + 3),
}


def _void_node(**kwargs) -> SegMetrics:
    return SegMetrics(
        name="SegMetrics", num_classes=5, class_names=NAMES, ignore_index=VOID, **kwargs
    )


@pytest.mark.parametrize(
    ("aggregation_level", "expected"),
    [("samplewise", VOID_POOLED), ("global", VOID_POOLED_GLOBAL)],
)
def test_void_pixels_stay_out_of_every_value_and_count(aggregation_level: str, expected) -> None:
    node = _void_node(aggregation_level=aggregation_level)
    logits, targets = _batch("A", "B", "D")
    targets[0, 1, 1] = targets[0, 3, 3] = targets[1, 0, 0] = VOID

    batch = _by_name(node.forward(logits, targets, context=_ctx()))

    assert batch == _approx({n: v for n, v in expected.items() if not math.isnan(v)})
    assert node.compute() == _approx(expected)
    objects = torch.zeros(5, 5, dtype=torch.int64)
    objects[0, 0], objects[1, 1], objects[2, 0], objects[2, 2] = 21, 3, 2, 4
    every_frame = objects.clone()
    every_frame[0, 0] += 14  # B's valid background pixels predicted as background
    every_frame[0, 4] = 1
    assert torch.equal(node.confusion_matrix(object_frames_only=True), objects)
    assert torch.equal(node.confusion_matrix(), every_frame)


@pytest.mark.parametrize("aggregation_level", ["samplewise", "global"])
def test_a_frame_without_valid_pixels_counts_nowhere(aggregation_level: str) -> None:
    """An all-void frame is no object frame and no clean frame: the batch reads as without it."""
    alone = _void_node(aggregation_level=aggregation_level)
    expected = _by_name(alone.forward(*_batch("A", "B"), context=_ctx()))
    node = _void_node(aggregation_level=aggregation_level)
    logits, targets = _batch("A", "B", "C", "D")
    targets[2:] = VOID  # a clean frame and an object frame with a prediction

    assert _by_name(node.forward(logits, targets, context=_ctx())) == pytest.approx(expected)
    assert node.compute() == _approx(alone.compute())
    for object_frames_only in (False, True):
        assert torch.equal(
            node.confusion_matrix(object_frames_only=object_frames_only),
            alone.confusion_matrix(object_frames_only=object_frames_only),
        )


def test_an_object_frame_whose_object_is_void_is_a_clean_frame() -> None:
    node = _void_node()
    logits, targets = _batch("D")
    targets[targets == 2] = VOID  # D's 2 x 2 object, and with it the class 2 predicted there

    assert _by_name(node.forward(logits, targets, context=_ctx())) == {
        "pixel_acc": 1.0,
        "false_alarm_frame_rate": 0.0,
        "false_alarm_pixel_rate": 0.0,
    }
    assert node.confusion_matrix()[0, 0] == 12 and node.confusion_matrix().sum() == 12


def test_a_batch_of_void_pixels_only_adds_nothing() -> None:
    node = _void_node()
    node.forward(*_batch("A", "B"), context=_ctx())
    expected, counts = node.compute(), node.confusion_matrix()
    logits, targets = _batch("C", "D")

    out = node.forward(logits, torch.full_like(targets, VOID), context=_ctx(batch_idx=1))

    assert out == {"metrics": []}
    assert node.compute() == _approx(expected)
    assert torch.equal(node.confusion_matrix(), counts)


def test_a_pass_that_opens_with_a_batch_of_void_pixels_keeps_nothing_of_the_pass_before() -> None:
    """The batch_idx 0 reset runs before the all-void batch is skipped, so a pass whose first
    batch counts nothing reads as empty, not as the pass before."""
    node = _void_node()
    node.forward(*_batch("A", "B"), context=_ctx())
    logits, targets = _batch("C", "D")

    out = node.forward(logits, torch.full_like(targets, VOID), context=_ctx())

    assert out == {"metrics": []}
    assert all(math.isnan(value) for value in node.compute().values())
    assert node.confusion_matrix().sum() == 0
    assert node.pooled_metrics() == {}


def test_without_a_context_a_batch_of_void_pixels_adds_nothing() -> None:
    """Calls without a context pool until reset(); a batch of void pixels only leaves the pool."""
    node = _void_node()
    node.forward(*_batch("A", "B"))
    expected, counts = node.compute(), node.confusion_matrix()
    logits, targets = _batch("C", "D")

    assert node.forward(logits, torch.full_like(targets, VOID)) == {"metrics": []}
    assert node.compute() == _approx(expected)
    assert torch.equal(node.confusion_matrix(), counts)


def test_the_void_label_passes_the_id_check_and_a_stray_negative_id_does_not() -> None:
    """255 lies outside the classes and passes as the void label; a -1 no longer counts as
    background. Without num_classes the five logits set the classes, as in the losses; on two
    logits the ids fold, and only the void label may be negative."""
    logits, targets = _batch("A")
    targets[0, 0, 0] = VOID
    _void_node().forward(logits, targets, context=_ctx())
    SegMetrics(name="SegMetrics", ignore_index=VOID).forward(logits, targets, context=_ctx())
    targets[0, 0, 1] = -1
    with pytest.raises(ValueError, match="only the void label ignore_index=255 may lie outside"):
        SegMetrics(name="SegMetrics", ignore_index=VOID).forward(logits, targets, context=_ctx())
    with pytest.raises(ValueError, match="only the void label ignore_index=255 may be negative"):
        SegMetrics(name="SegMetrics", ignore_index=VOID).forward(
            logits[..., :2], targets, context=_ctx()
        )


def test_class_counts_go_to_torchmetrics_in_bounded_chunks(monkeypatch) -> None:
    """In deterministic mode and on MPS torchmetrics counts class pairs with a [pixels, K * K]
    table. The node feeds the class-wise counts in chunks, and every value stays the same."""
    from torchmetrics.classification import MulticlassConfusionMatrix

    import cuvis_ai.node.segmentation_metrics as module

    frames = ("A", "B", "C", "D")
    unchunked = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    expected = _by_name(unchunked.forward(*_batch(*frames), context=_ctx()))

    monkeypatch.setattr(module, "_MAX_PAIR_TABLE", 3 * 5 * 5, raising=False)  # 3 pixels at K = 5
    sizes: list[int] = []
    update = MulticlassConfusionMatrix.update

    def _spy(self, preds, target) -> None:
        sizes.append(preds.numel())
        update(self, preds, target)

    # torchmetrics wraps update when a metric is built, so the spy goes in before the node.
    monkeypatch.setattr(MulticlassConfusionMatrix, "update", _spy)
    node = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        batch = _by_name(node.forward(*_batch(*frames), context=_ctx()))
    finally:
        torch.use_deterministic_algorithms(deterministic)

    assert sizes and max(sizes) <= 3
    assert batch == pytest.approx(expected)
    assert node.compute() == _approx(unchunked.compute())
    for object_frames_only in (False, True):
        assert torch.equal(
            node.confusion_matrix(object_frames_only=object_frames_only),
            unchunked.confusion_matrix(object_frames_only=object_frames_only),
        )


def test_each_pixel_enters_the_class_wise_counts_once(monkeypatch) -> None:
    """One K x K count per batch feeds every class-wise value: no pass per class and no second
    pass for ``miou_objects``. The pixels the class-wise counting sees add up to the batch."""
    from torchmetrics.classification import BinaryConfusionMatrix, MulticlassConfusionMatrix

    counted: list[int] = []
    multiclass_update = MulticlassConfusionMatrix.update
    binary_update = BinaryConfusionMatrix.update

    def _multiclass_spy(self, preds, target) -> None:
        counted.append(preds.numel())
        multiclass_update(self, preds, target)

    def _binary_spy(self, preds, target) -> None:
        counted.append(preds.numel())
        binary_update(self, preds, target)

    # torchmetrics wraps update when a metric is built, so the spies go in before the node.
    monkeypatch.setattr(MulticlassConfusionMatrix, "update", _multiclass_spy)
    monkeypatch.setattr(BinaryConfusionMatrix, "update", _binary_spy)
    node = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    logits, targets = _batch("A", "B", "C", "D")
    batch = _by_name(node.forward(logits, targets, context=_ctx()))

    assert sum(counted) == targets.numel()  # 4 frames of 4 x 4 pixels, each counted once
    assert batch["iou_b"] == pytest.approx(4 / 7)  # the values still come from those counts


def _metric_states(node: SegMetrics) -> dict[str, torch.Tensor]:
    """Every torchmetrics state tensor of the node, keyed by metric, state and list index."""
    from torchmetrics import Metric as TorchMetric

    return {
        f"{metric_name}.{name}.{i}": tensor
        for metric_name, metric in node.named_modules()
        if isinstance(metric, TorchMetric)
        for name, value in metric.metric_state.items()
        for i, tensor in enumerate(value if isinstance(value, list) else [value])
    }


def _hits_then_misses(hits: int, misses: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """One batch of ``hits`` object frames found exactly, then ``misses`` single missed frames."""
    targets = _mask_with_block(slice(2, 6), slice(2, 6))
    hit = (_logits_from_mask(targets).repeat(hits, 1, 1, 1), targets.repeat(hits, 1, 1))
    return [hit] + [(_logits_from_mask(torch.zeros_like(targets)), targets)] * misses


@pytest.mark.parametrize("aggregation_level", ["samplewise", "global"])
def test_true_half_precision_keeps_the_metric_states(aggregation_level: str) -> None:
    """Lightning's "bf16-true" and "16-true" convert the whole model with ``to(dtype=...)``.

    The metric states keep their dtypes and their values: 257 is no bfloat16 number, and a
    bfloat16 frame count stops at 256. 257 frames found and then 16 frames missed pool to a
    foreground IoU of 257 / 273 at both levels.
    """
    batches = _hits_then_misses(257, 16)
    reference, node = (
        SegMetrics(name="SegMetrics", num_classes=2, aggregation_level=aggregation_level)
        for _ in range(2)
    )
    node.forward(*batches[0])
    reference.forward(*batches[0])

    node = node.to(dtype=torch.bfloat16)
    states, expected = _metric_states(node), _metric_states(reference)
    assert states.keys() == expected.keys()
    for name, state in states.items():
        assert state.dtype == expected[name].dtype and torch.equal(state, expected[name]), name
    for batch in batches[1:]:
        node.forward(*batch)
        reference.forward(*batch)
    assert node.compute()["fg_iou"] == pytest.approx(257 / 273)
    assert node.compute() == _approx(reference.compute())
    _assert_same_confusion_matrix(node, reference)


def _assert_same_confusion_matrix(node: SegMetrics, reference: SegMetrics) -> None:
    """Both pixel counts of ``node`` are int64 and equal those of ``reference``."""
    for object_frames_only in (False, True):
        counts = node.confusion_matrix(object_frames_only=object_frames_only)
        assert counts.dtype == torch.int64
        assert torch.equal(
            counts, reference.confusion_matrix(object_frames_only=object_frames_only)
        )


@pytest.mark.parametrize("default_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("aggregation_level", ["samplewise", "global"])
def test_built_under_a_half_default_dtype_the_states_are_float32(
    aggregation_level: str, default_dtype: torch.dtype
) -> None:
    """A node built while the default dtype is half (Lightning's ``module_init_context`` under
    true half precision) still sums in float32, also after a reset."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(default_dtype)
    try:
        node = SegMetrics(name="SegMetrics", num_classes=2, aggregation_level=aggregation_level)
    finally:
        torch.set_default_dtype(previous)
    reference = SegMetrics(name="SegMetrics", num_classes=2, aggregation_level=aggregation_level)
    node.reset()

    for batch in _hits_then_misses(257, 16):
        node.forward(*batch)
        reference.forward(*batch)
    half = {
        name
        for name, s in _metric_states(node).items()
        if s.dtype in (torch.float16, torch.bfloat16)
    }
    assert half == set()
    assert node.compute()["fg_iou"] == pytest.approx(257 / 273)
    assert node.compute() == _approx(reference.compute())
    _assert_same_confusion_matrix(node, reference)


def test_batch_values_under_a_float16_default_dtype_match_float32() -> None:
    """Lightning's "16-true" runs forward with float16 as the default dtype. The ratios of pixel
    counts divide in float32, so a 512 x 512 frame, past float16's 65504, keeps its values."""
    size = 512
    targets = torch.zeros(2, size, size, dtype=torch.int32)
    targets[0, : size // 4] = 1  # an object frame
    preds = torch.zeros_like(targets)
    preds[0, : size // 8] = 1
    preds[1, : size // 2] = 1  # a clean frame, half of it alarmed
    logits = _logits_from_mask(preds)
    reference = SegMetrics(name="SegMetrics", num_classes=2)
    expected = _by_name(reference.forward(logits, targets))

    node = SegMetrics(name="SegMetrics", num_classes=2).to(dtype=torch.float16)
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    try:
        batch = _by_name(node.forward(logits, targets))
        pooled = node.compute()
    finally:
        torch.set_default_dtype(default_dtype)

    assert batch["false_alarm_pixel_rate"] == pytest.approx(0.5)
    assert batch == pytest.approx(expected)
    assert pooled == _approx(reference.compute())


def test_more_than_one_process_raises(monkeypatch) -> None:
    """In a run with more than one process the node stops before it counts anything."""
    import torch.distributed as dist

    node = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    with pytest.raises(RuntimeError, match="one process only, but this run has 2 processes"):
        node.forward(*_batch("A", "B"), context=_ctx())
    assert node.pooled_metrics() == {}
    assert node.confusion_matrix().sum() == 0  # the counts the trainer never logs stay empty too

    # A process group of one process, as with a DDP strategy on one device, is fine.
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
    assert _by_name(node.forward(*_batch("A", "B"), context=_ctx()))["fg_iou"] == pytest.approx(
        5 / 7
    )


def test_reload_keeps_the_hparams_and_runs_at_val_and_test_only(tmp_path) -> None:
    from cuvis_ai_core.pipeline.factory import PipelineBuilder

    hparams = {
        "num_classes": 5,
        "class_names": NAMES,
        "aggregation_level": "global",
        "ignore_index": 255,
    }
    config = {
        "metadata": {"name": "seg_reload"},
        "nodes": [
            {
                "name": "seg",
                "class_name": "cuvis_ai.node.segmentation_metrics.SegMetrics",
                "hparams": hparams,
            }
        ],
        "connections": [],
    }
    yaml_path = tmp_path / "seg.yaml"
    PipelineBuilder().build_from_config(config).save_to_file(yaml_path, save_weights=False)
    restored = PipelineBuilder().build_from_config(yaml_path)

    (loaded,) = [n for n in restored.nodes if n.name == "seg"]
    assert isinstance(loaded, SegMetrics)
    assert loaded.num_classes == 5 and loaded.class_names == NAMES
    assert loaded.aggregation_level == "global" and loaded.ignore_index == 255
    assert loaded.POOLED_METRIC_NAMES == FOREGROUND | FALSE_ALARMS | CLASS_WISE

    logits, targets = _batch("A", "B")
    batch = {"logits": logits, "targets": targets}
    assert ("seg", "metrics") not in restored.forward(batch=batch, stage=ExecutionStage.TRAIN)
    for stage in (ExecutionStage.VAL, ExecutionStage.TEST):
        out = restored.forward(batch=batch, stage=stage)
        assert FOREGROUND | FALSE_ALARMS <= {m.name for m in out[("seg", "metrics")]}, stage
