"""Segmentation metrics over per-pixel class logits.

``SegMetrics`` scores a segmentation head at validation and test. Its foreground metrics compare
``argmax >= 1`` with ``target >= 1``. Every pass also counts false alarms on the frames without
objects, and with ``num_classes`` set the node adds class-wise IoU and a confusion matrix. Void
pixels stay out of every count. The node finds them by the void label rule it shares with the
segmentation losses and ``SegmentationAnomalyScore``: a pixel is void when its target id is
``ignore_index``, and on two logits without ``num_classes`` the other ids above 1 fold into 1 before
that test. ``AnomalyDetectionMetrics`` covers binary anomaly decisions; this node covers class
logits.

A trainer turns per-batch metrics into one value per pass on one of two paths. A name in
``POOLED_METRIC_NAMES`` is pooled: cuvis-ai-core's ``GradientTrainer`` logs the live torchmetrics
object ``pooled_metrics()`` returns and Lightning computes it once at the end of the epoch, and
``evaluate_split`` (the evaluation after a fit, and the test of a statistical-only trainrun)
computes the same objects once at the end of its pass. The logged value is then the value pooled
over the whole pass. With several val loaders each loader is a pass of its own: Lightning counts
``batch_idx`` from 0 in every loader and logs each loader's values under its own ``dataloader_idx``
key when that loader ends. This needs a trainer whose ``validation_step`` takes ``dataloader_idx``;
cuvis-ai-core's ``GradientTrainer`` does not take it, so Lightning refuses several val loaders there
before the first validation batch. Every other name is logged per batch: Lightning averages the
batch values weighted by the batch size, ``evaluate_split`` takes their plain mean. Every metric of
this node is pooled, so its logged values do not depend on the batch size. They equal ``compute()``
read after an ``evaluate_split`` pass, or a ``Predictor`` pass with ``stage=ExecutionStage.TEST``
(or ``VAL``): at its default inference stage the node does not run. After
``GradientTrainer.validate`` or ``test`` ``compute()`` reads NaN, and after a fit it holds the
post-fit evaluation of the last split (see its docstring).

Only the trainer's logger gets these pooled values. The ``metrics`` port carries each batch's
own values, so a node wired to the port, such as a ``TensorBoardMonitorNode``, writes per-batch
values.

The node runs in one process only: ``forward`` raises ``RuntimeError`` when an initialised
``torch.distributed`` process group has more than one process. Two places decide on each process
which pooled objects are logged and computed: ``pooled_metrics()`` of this node lists an object
only once it holds data on that process, and ``GradientTrainer`` logs that list as given;
``evaluate_split`` in cuvis-ai-core skips an object without updates. A ``compute()`` that only
some processes call waits in its gather for the others. The error can go once both decide across
processes: every process has to list the same objects here, and cuvis-ai-core has to compute the
same objects on every process. One more step is needed then: torchmetrics 1.9.0 gathers an empty
list state as a 1-D tensor, which does not fit the ``[frames, classes]`` states of ``DiceScore``,
so a process whose frames gave ``fg_dice`` no data has to give it an update with zero frames.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any, cast

import torch
import torch.distributed as dist
from cuvis_ai_schemas.enums import ExecutionStage, NodeCategory, NodeTag
from cuvis_ai_schemas.execution import Context, Metric
from cuvis_ai_schemas.pipeline import PortSpec
from torch import Tensor, nn
from torchmetrics import Metric as TorchMetric
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryJaccardIndex,
    BinaryStatScores,
    MulticlassConfusionMatrix,
)
from torchmetrics.functional.segmentation import dice_score
from torchmetrics.segmentation import DiceScore, MeanIoU

from cuvis_ai.node.losses import (
    SEG_LOGITS_SPEC,
    VOID_LABEL_DEFAULT,
    require_ignore_index,
    void_mask,
)
from cuvis_ai_core.node import Node

_FOREGROUND_NAMES = ("fg_iou", "fg_dice", "pixel_acc")
_FALSE_ALARM_NAMES = ("false_alarm_frame_rate", "false_alarm_pixel_rate")
# The values of torchmetrics.segmentation.DiceScore's aggregation_level.
_AGGREGATION_LEVELS = ("samplewise", "global")
# In deterministic mode and on Apple MPS torchmetrics counts class pairs with a [pixels, K * K]
# comparison table instead of torch.bincount. The class-wise counts go to torchmetrics in chunks
# of at most this many table entries: about 150 MB with the table's comparison mask, at any K.
_MAX_PAIR_TABLE = 2**24


def _pixel_chunks(
    preds: Tensor, targets: Tensor, num_classes: int
) -> Iterator[tuple[Tensor, Tensor]]:
    """The pixels of ``preds`` and ``targets``, flattened, in chunks of at most
    ``_MAX_PAIR_TABLE // num_classes**2`` pixels."""
    preds, targets = preds.reshape(-1), targets.reshape(-1)
    step = max(1, _MAX_PAIR_TABLE // num_classes**2)
    for start in range(0, preds.numel(), step):
        yield preds[start : start + step], targets[start : start + step]


def _intersection_union(counts: Tensor) -> tuple[Tensor, Tensor]:
    """Per-class pixel intersection and union of K x K counts.

    Rows are target classes, columns predicted classes: class k's intersection is the diagonal
    entry, its union the pixels of row k and column k.
    """
    intersection = counts.diag()
    return intersection, counts.sum(dim=0) + counts.sum(dim=1) - intersection


def _iou(intersection: Tensor, union: Tensor) -> Tensor:
    """Intersection over union in float32, NaN where the union is empty.

    NaN is what torchmetrics reports with ``zero_division=float("nan")``. The int64 counts are
    cast first: a division of two int64 tensors takes the default dtype, which Lightning's
    "16-true" sets to float16, and float16 ends at 65504.
    """
    return intersection.float() / union.float()


def _object_class_miou(class_iou: Tensor) -> Tensor:
    """Mean of the per-class IoU over the object classes 1 to K-1, NaN classes left out."""
    return class_iou[1:].nanmean()


class _FalsePositiveRate(BinaryStatScores):
    """FP / (FP + TN): the share of background samples predicted as foreground.

    torchmetrics has the counts (``BinaryStatScores``) but no class for this ratio. The counts
    are int64, so they stay exact past 2**24, and no state is float64, which Apple MPS lacks.
    """

    def __init__(self) -> None:
        super().__init__(validate_args=False)

    def compute(self) -> Tensor:
        """FP / (FP + TN) over the pass, in float32.

        The counts are cast first: a division of two int64 tensors takes the default dtype,
        which Lightning's "16-true" sets to float16, and float16 ends at 65504.
        """
        _, fp, tn, _, _ = super().compute()
        return fp.float() / (fp + tn).float()


class _ClassIoU(TorchMetric):
    """IoU of one class over the pass, summed from the K x K pixel counts of each batch.

    The intersection and the union are int64, so they stay exact past 2**24, and no state is
    float64, which Apple MPS lacks. An empty union gives NaN.
    """

    is_differentiable = False
    higher_is_better = True
    full_state_update = False

    def __init__(self, class_id: int) -> None:
        super().__init__()
        self.class_id = class_id
        self.add_state("intersection", torch.tensor(0, dtype=torch.int64), dist_reduce_fx="sum")
        self.add_state("union", torch.tensor(0, dtype=torch.int64), dist_reduce_fx="sum")

    def update(self, intersection: Tensor, union: Tensor) -> None:
        """Add the class's entry of one batch's per-class intersections and unions."""
        self.intersection += intersection[self.class_id]
        self.union += union[self.class_id]

    def compute(self) -> Tensor:
        """Intersection over union of the pass in float32, NaN for an empty union."""
        return _iou(self.intersection, self.union)


class _ObjectClassMeanIoU(TorchMetric):
    """Mean IoU over the object classes 1 to K-1 whose union is not empty.

    ``MulticlassJaccardIndex(average="macro")`` averages the background class too, and its
    ``ignore_index=0`` would drop the background pixels, where the false positives of the object
    classes lie. So this sums the per-class intersections and unions of the pass and averages the
    IoU of classes 1 to K-1 that are not NaN. Its states are int64, like those of ``_ClassIoU``.
    """

    is_differentiable = False
    higher_is_better = True
    full_state_update = False

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        zeros = torch.zeros(num_classes, dtype=torch.int64)
        self.add_state("intersection", zeros.clone(), dist_reduce_fx="sum")
        self.add_state("union", zeros.clone(), dist_reduce_fx="sum")

    def update(self, intersection: Tensor, union: Tensor) -> None:
        """Add one batch's per-class intersections and unions."""
        self.intersection += intersection
        self.union += union

    def compute(self) -> Tensor:
        """Mean of the per-class IoU of classes 1 to K-1, NaN classes left out."""
        return _object_class_miou(_iou(self.intersection, self.union))


class _ClassMetrics(nn.Module):
    """The class-wise torchmetrics objects of a ``SegMetrics`` with ``num_classes`` set.

    Each batch counts its object pixels once, into ``object_confmat``; the batch's K x K counts
    then feed the per-class IoU and the mean IoU, so no class takes a pass of its own.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        # IoU of object class k on the object frames: argmax == k against target == k. NaN for
        # an empty union, where torchmetrics reports 0 by default.
        self.iou = nn.ModuleList(_ClassIoU(k) for k in range(1, num_classes))
        self.miou = _ObjectClassMeanIoU(num_classes)
        # The pixel counts behind confusion_matrix(). The trainer never logs them, so Lightning
        # does not reset them at the end of an epoch the way it resets self.miou.
        self.object_confmat = MulticlassConfusionMatrix(num_classes, validate_args=False)
        self.clean_confmat = MulticlassConfusionMatrix(num_classes, validate_args=False)

    @property
    def class_iou(self) -> list[_ClassIoU]:
        """The per-class IoU objects, class 1 first."""
        return [cast(_ClassIoU, metric) for metric in self.iou]


class SegMetrics(Node):
    """Foreground, class-wise and false-alarm segmentation metrics over per-pixel class logits.

    A frame is an object frame when its target holds a valid pixel ``>= 1``, and a clean frame
    when it holds valid pixels and none ``>= 1``; a frame whose pixels are all void counts
    nowhere. Foreground means class ``>= 1`` (``argmax >= 1`` for the prediction).

    Parameters
    ----------
    num_classes : int or None, optional
        Number of classes K including background 0 (the torchmetrics name). ``None`` reports
        the foreground metrics and the false-alarm rates only. When set, ``logits`` must have K
        channels and every target id other than ``ignore_index`` must lie in 0 to K-1, or
        ``forward`` raises ``ValueError``. A two-class head trained on a mask of category ids
        (the losses fold the ids above 1 into 1 on two-class logits) keeps ``None``: with 2 the
        ids above 1 raise, with ``None`` every id ``>= 1`` counts as foreground and a negative
        id other than ``ignore_index`` raises. On more than two logits ``None`` reads the ids as
        class indices, as the losses do, so they have to lie in 0 to K-1 for K channels
        (default: None)
    class_names : list of str or None, optional
        One name per class id, background first (K names), used in the metric names
        ``iou_<name>``. A list or a tuple: a set or a dict has no order and raises. Needs
        ``num_classes``; without names the classes are ``class_<k>`` (default: None)
    aggregation_level : str, optional
        How ``fg_iou`` and ``fg_dice`` pool the object frames of a pass; the argument and values
        of ``torchmetrics.segmentation.DiceScore``. ``"samplewise"``: IoU and Dice of each
        object frame, then their mean, so a small object counts as much as a large one.
        ``"global"``: the foreground pixels of all object frames summed first, IoU = TP / (TP +
        FP + FN) and Dice = 2TP / (2TP + FP + FN), the rule of ``iou_<name>``; large objects
        weigh more. The setting is saved in the pipeline yaml, not in the metric name, so
        compare runs with the same setting (default: "samplewise")
    ignore_index : int, optional
        Target id of void pixels, which stay out of every value and count, as in
        ``OHEMCrossEntropyLoss``: give both nodes the same id. Like the losses on two-class
        logits, the node folds the ids above 1 into 1 before the void test when ``num_classes``
        is ``None`` and the logits have two channels, so ``ignore_index=1`` makes every object
        id void; with K set, or on more channels, the ids are compared as they are. A void pixel
        enters ``fg_iou`` and ``fg_dice`` as background in both the prediction and the target,
        which leaves their counts untouched (default: -100, PyTorch's default)

    Metrics
    -------
    ``fg_iou``, ``fg_dice``
        Foreground IoU and Dice over the object frames, pooled by ``aggregation_level``.
        ``fg_dice`` is a ``DiceScore`` with that ``aggregation_level``. ``fg_iou`` is a
        ``MeanIoU`` (``"samplewise"``) or a ``BinaryJaccardIndex`` (``"global"``): ``MeanIoU``
        has no ``aggregation_level`` and always averages per sample. Only the object frames reach
        them. Fed a clean frame with a predicted pixel, both modes would count the false alarm:
        ``"samplewise"`` as one more frame scored 0, ``"global"`` as false-positive pixels. So
        the score would move with the number of clean frames. Clean frames count in the
        false-alarm rates instead.
    ``pixel_acc``
        Foreground-binary pixel accuracy over every valid pixel of the pass, a
        ``BinaryAccuracy``.
        With very little foreground it reads close to 1 for almost any model: a sanity floor,
        so rank models by IoU.
    ``false_alarm_frame_rate``
        Fraction of the clean frames with at least one pixel predicted as foreground: the
        false-positive rate over the clean frames of the pass, one sample per frame.
    ``false_alarm_pixel_rate``
        Fraction of the valid clean-frame pixels predicted as foreground: the false-positive
        rate over those pixels.
    ``iou_<name>`` (``num_classes`` set)
        IoU of object class k (1 to K-1) on the object frames, the frame rule of ``fg_iou``:
        ``argmax == k`` against ``target == k``, with the intersections and the unions summed over
        the pass. Every class-wise value comes from one K x K pixel count per batch, the counts
        of ``confusion_matrix(object_frames_only=True)``.
    ``miou_objects`` (``num_classes`` set)
        Mean of the ``iou_<name>`` values over the object classes whose union is not empty.

    A value with nothing to count is NaN: ``fg_iou`` and ``fg_dice`` in ``compute()`` for a pass
    without object frames, the false-alarm rates for a pass without clean frames, ``iou_<name>``
    of a class whose union over the pass is empty (no target pixel and no predicted pixel of that
    class on any object frame, such as a class the split does not contain) and ``miou_objects``
    when every class is NaN. A NaN class is left out of ``miou_objects``; a class that is only
    predicted has IoU 0 and stays in. ``confusion_matrix()`` returns the K x K pixel counts.

    A pass starts at a batch whose context says ``batch_idx == 0``: one val or test loop over one
    loader (``forward``). ``forward`` returns the batch's own values on the ``metrics`` port. A
    batch reports the false-alarm rates only when it holds clean frames, and ``fg_iou``,
    ``fg_dice``, ``iou_<name>`` and ``miou_objects`` only where its object frames give them a
    value, so no batch reports NaN.

    With ``torch.use_deterministic_algorithms(True)``, and on Apple MPS in any mode, torchmetrics
    counts pixels with a comparison table instead of ``torch.bincount``: pixels times K * K
    entries for the class-wise counts, pixels times 4 for the binary ones. The node feeds the
    class-wise counts in chunks of at most 2**24 table entries, so that table stays near 150 MB
    at any K; a binary table takes about 36 bytes per pixel of a batch.

    Under Lightning's true half precision ("16-true", "bf16-true") the trainer converts the
    whole model to half floats. The metric states of this node keep their float32 sums and int64
    counts with their values (see ``_apply``), also in a node built while the default dtype is
    half, and every ratio divides in float32.

    Not exportable: the node runs at validation and test only and returns Python ``Metric``
    objects. It runs in one process only: in a run with more than one process ``forward`` raises
    ``RuntimeError`` (module docstring).

    Examples
    --------
    >>> seg = SegMetrics(num_classes=3, class_names=["bg", "stone", "husk"])
    >>> out = seg.forward(logits=logits_bhwk, targets=mask_bhw, context=context)
    >>> seg.compute()["miou_objects"]
    """

    _category = NodeCategory.METRIC
    _tags = frozenset({NodeTag.SEGMENTATION, NodeTag.EVALUATION})

    INPUT_SPECS = {
        "logits": SEG_LOGITS_SPEC,
        "targets": PortSpec(
            dtype=torch.int32,
            shape=(-1, -1, -1),
            description="Integer per-pixel class targets [B, H, W]",
        ),
    }
    OUTPUT_SPECS = {"metrics": PortSpec(dtype=list, shape=(), description="list[Metric]")}

    EXECUTION_STAGES = {ExecutionStage.VAL, ExecutionStage.TEST}

    # num_classes: enforced by `num_classes < 2` below (None skips the class-wise metrics).
    # aggregation_level: enforced by `if aggregation_level not in _AGGREGATION_LEVELS` below.
    HPARAM_SPECS = {
        "num_classes": {"min": 2},
        "aggregation_level": {"choices": list(_AGGREGATION_LEVELS)},
    }

    # The names the trainer and evaluate_split pool over a pass through pooled_metrics(). The
    # class-wise names depend on the hparams, so __init__ sets the full set on the instance from
    # _pooled_objects().
    POOLED_METRIC_NAMES: frozenset[str] = frozenset((*_FOREGROUND_NAMES, *_FALSE_ALARM_NAMES))

    def __init__(
        self,
        num_classes: int | None = None,
        class_names: list[str] | None = None,
        aggregation_level: str = "samplewise",
        ignore_index: int = VOID_LABEL_DEFAULT,
        **kwargs: Any,
    ) -> None:
        ignore_index = require_ignore_index(ignore_index)
        if aggregation_level not in _AGGREGATION_LEVELS:
            raise ValueError(
                f"aggregation_level must be 'samplewise' or 'global', got {aggregation_level!r}"
            )
        if num_classes is not None and (
            isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2
        ):
            raise ValueError(
                "num_classes must be an int >= 2 (background 0 and at least one object class), "
                f"got {num_classes!r}"
            )
        if class_names is not None:
            if isinstance(class_names, str):
                raise ValueError(
                    f"class_names must be a list of names, got the string {class_names!r}"
                )
            if not isinstance(class_names, Sequence):
                # A set or a dict has no order to map the names to the class ids by.
                raise ValueError(
                    "class_names must be a list of names in class id order, got a "
                    f"{type(class_names).__name__}"
                )
            class_names = list(class_names)
            if num_classes is None:
                raise ValueError("class_names needs num_classes")
            if len(class_names) != num_classes:
                raise ValueError(
                    f"class_names needs one name per class id 0 to {num_classes - 1}, background "
                    f"first ({num_classes} names), got {len(class_names)}"
                )
            # The type check runs first: set() would raise TypeError on a name that is no string.
            if not all(isinstance(n, str) and n for n in class_names) or len(
                set(class_names)
            ) != len(class_names):
                raise ValueError(f"class_names must be distinct, non-empty strings: {class_names}")
        super().__init__(
            num_classes=num_classes,
            class_names=class_names,
            aggregation_level=aggregation_level,
            ignore_index=ignore_index,
            **kwargs,
        )
        self.num_classes = num_classes
        self.class_names = class_names
        self.aggregation_level = aggregation_level
        self.ignore_index = ignore_index

        # Every pooled metric is a registered torchmetrics module: the pipeline moves it with
        # the node, and Lightning finds it when the trainer logs it. torchmetrics states are not
        # persistent, so state_dict() stays empty and older checkpoints still load.
        # The foreground metrics see the binary mask as two class ids, background 0 left out.
        # Object frames always hold target pixels, so no ratio divides by zero.
        self.fg_dice_metric = DiceScore(
            num_classes=2,
            include_background=False,
            average="macro",  # one class left, so no effect; set to skip the micro-default warning
            aggregation_level=aggregation_level,
            input_format="index",
        )
        self.fg_iou_metric: TorchMetric
        if aggregation_level == "samplewise":
            self.fg_iou_metric = MeanIoU(
                num_classes=2, include_background=False, input_format="index"
            )
        else:  # MeanIoU has no global mode: the pixel-pooled IoU of iou_<name>
            self.fg_iou_metric = BinaryJaccardIndex(validate_args=False)
        # pixel_acc and the false-alarm rates count pixels and frames in int64 and divide in
        # float32: exact counts past 2**24, and no float64, which Apple MPS lacks.
        self.pixel_acc_metric = BinaryAccuracy(validate_args=False)
        self.false_alarm_frame_metric = _FalsePositiveRate()
        self.false_alarm_pixel_metric = _FalsePositiveRate()
        self.class_metrics = _ClassMetrics(num_classes) if num_classes is not None else None
        self._iou_names: list[str] = []
        if num_classes is not None:
            names = class_names or [f"class_{c}" for c in range(num_classes)]
            self._iou_names = [f"iou_{name}" for name in names[1:]]
        self.POOLED_METRIC_NAMES = frozenset(self._pooled_objects())
        # torchmetrics creates the float states in the default dtype, which is half when a
        # model is built under true half precision; the sums start as float32 whatever it is.
        super()._apply(lambda tensor: tensor.float() if tensor.is_floating_point() else tensor)
        self.reset()

    def reset(self) -> None:
        """Clear the pass state: every torchmetrics object."""
        for module in self.modules():
            if isinstance(module, TorchMetric):
                module.reset()

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> SegMetrics:
        """Move the metric states with the module, but keep their dtypes and values.

        ``Module.to(dtype=...)`` converts the float states of a torchmetrics object, and
        Lightning's "16-true" and "bf16-true" convert the whole model that way. A bfloat16 frame
        count stops at 256, so ``MeanIoU`` would pool any later frame as if it were not there.
        Where ``fn`` would change a state's dtype, the original state moves to ``fn``'s device
        instead, so no value is rounded. The node holds no parameters, only these states.
        """

        def keep_dtype(tensor: Tensor) -> Tensor:
            moved = fn(tensor)
            return moved if moved.dtype == tensor.dtype else tensor.to(moved.device)

        return super()._apply(keep_dtype, recurse)

    @torch.no_grad()
    def forward(
        self, logits: Tensor, targets: Tensor, context: Context | None = None, **_: Any
    ) -> dict[str, Any]:
        """Score one batch and add it to the pass state.

        Returns the batch's own values on the ``metrics`` port (which names a batch reports is
        in the class docstring) and updates the state that ``compute()``, ``pooled_metrics()``
        and ``confusion_matrix()`` read. The state resets when the context says
        ``batch_idx == 0``, so every val or test pass starts fresh, and so does every loader of
        a pass over several val loaders, since Lightning counts ``batch_idx`` from 0 in each;
        calls without a context pool until ``reset()``. A batch without pixels (no frames, or
        frames of size 0) or without a valid pixel adds nothing and reports no values.

        Parameters
        ----------
        logits : Tensor
            Per-pixel class logits [B, H, W, K]
        targets : Tensor
            Integer class targets [B, H, W]
        context : Context or None, optional
            Execution context; its ``stage``, ``epoch`` and ``batch_idx`` label the metrics, and
            batch 0 starts a new pass. Without a context the calls pool until ``reset()``

        Returns
        -------
        dict[str, Any]
            ``metrics``: one ``Metric`` per value the batch defines

        Raises
        ------
        RuntimeError
            In a run with more than one process.
        ValueError
            When the logits have one channel, or a target id other than ``ignore_index`` is no
            class: a negative id, or an id of K or more with ``num_classes`` set or on logits of
            K > 2 channels. With ``num_classes`` set, also when the logits do not have K
            channels.
        """
        self._check_one_process()
        if logits.shape[-1] == 1:
            raise ValueError(
                "SegMetrics needs multiclass logits [B, H, W, K>=2]; the argmax over a single "
                "logit is always 0, so no pixel would count as foreground. For a single-logit "
                "binary head, use SegmentationAnomalyScore and the anomaly metrics."
            )
        batch_idx = getattr(context, "batch_idx", 0)
        if context is not None and batch_idx == 0:
            self.reset()
        if targets.numel() == 0:
            return {"metrics": []}
        if self.num_classes is not None and logits.shape[-1] != self.num_classes:
            raise ValueError(
                f"{self.name}: num_classes={self.num_classes}, but the logits have "
                f"{logits.shape[-1]} channels"
            )
        classes = self.num_classes
        if classes is None and logits.shape[-1] > 2:
            # As in the losses: two logits fold the ids above 1 into 1, and a wider head's ids
            # are class indices.
            classes = logits.shape[-1]
        valid = ~void_mask(self.name, targets, self.ignore_index, num_classes=classes)
        if not bool(valid.any()):
            return {"metrics": []}
        pred_cls = logits.argmax(dim=-1)  # [B, H, W]
        # A void pixel is background in both masks, so the foreground counts never see it.
        pred_fg = (pred_cls >= 1) & valid
        tgt_fg = (targets >= 1) & valid
        object_frame = tgt_fg.flatten(1).any(dim=1)  # [B]
        clean_frame = valid.flatten(1).any(dim=1) & ~object_frame  # all-void frames: neither
        stage = getattr(context, "stage", ExecutionStage.VAL)
        epoch = getattr(context, "epoch", 0)

        values = self._update_foreground(pred_fg, tgt_fg, valid, object_frame)
        values.update(self._update_false_alarms(pred_fg[clean_frame], valid[clean_frame]))
        if self.class_metrics is not None:
            values.update(
                self._update_class_metrics(
                    self.class_metrics, targets, pred_cls, valid, object_frame, clean_frame
                )
            )
        return {
            "metrics": [
                Metric(name=n, value=v, stage=stage, epoch=epoch, batch_idx=batch_idx)
                for n, v in values.items()
                if not math.isnan(v)
            ]
        }

    def _check_one_process(self) -> None:
        """Raise ``RuntimeError`` in a run with more than one process (module docstring)."""
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            raise RuntimeError(
                f"{self.name}: SegMetrics runs in one process only, but this run has "
                f"{dist.get_world_size()} processes (torch.distributed). Which pooled metrics "
                "are logged and computed is decided on each process, by pooled_metrics() of this "
                "node and by cuvis-ai-core's evaluate_split, so the processes could wait for each "
                "other forever. Fit, validate and test with devices=1, or take SegMetrics out of "
                "the graph for a fit on several devices and evaluate on one device afterwards."
            )

    def _update_foreground(
        self, pred_fg: Tensor, tgt_fg: Tensor, valid: Tensor, object_frame: Tensor
    ) -> dict[str, float]:
        """Add the batch to ``fg_iou``, ``fg_dice`` and ``pixel_acc``; return its values."""
        values = {"pixel_acc": float(self.pixel_acc_metric(pred_fg[valid], tgt_fg[valid]))}
        if not bool(object_frame.any()):
            return values
        pred_obj = pred_fg[object_frame].long()  # class ids 0 / 1, as input_format="index" wants
        tgt_obj = tgt_fg[object_frame].long()
        iou = self.fg_iou_metric(pred_obj, tgt_obj)
        # DiceScore keeps one list entry per batch, and Metric.forward copies the whole state on
        # every call. update() adds the batch without that copy; the batch value comes from the
        # functional form with the metric's own settings, reduced as DiceScore.compute() does.
        dice_metric = self.fg_dice_metric
        dice_metric.update(pred_obj, tgt_obj)
        dice = dice_score(
            pred_obj,
            tgt_obj,
            num_classes=dice_metric.num_classes,
            include_background=dice_metric.include_background,
            average=dice_metric.average,
            input_format=dice_metric.input_format,
            aggregation_level=dice_metric.aggregation_level,
        ).nanmean(dim=0)
        values.update({"fg_iou": float(iou), "fg_dice": float(dice)})
        return values

    def _update_false_alarms(self, clean_pred_fg: Tensor, clean_valid: Tensor) -> dict[str, float]:
        """Add the batch's clean frames to the false-alarm rates; return the batch's rates.

        A clean frame's valid targets are all background, so every valid pixel predicted as
        foreground is a false positive, and so is every frame with such a pixel. Void pixels are
        already background in ``clean_pred_fg``; the pixel rate leaves them out of its count.
        """
        if clean_pred_fg.shape[0] == 0:
            return {}
        alarm_frame = clean_pred_fg.flatten(1).any(dim=1)
        frame_rate = self.false_alarm_frame_metric(alarm_frame, torch.zeros_like(alarm_frame))
        pixels = clean_pred_fg[clean_valid]
        pixel_rate = self.false_alarm_pixel_metric(pixels, torch.zeros_like(pixels))
        return {
            "false_alarm_frame_rate": float(frame_rate),
            "false_alarm_pixel_rate": float(pixel_rate),
        }

    def _update_class_metrics(
        self,
        cm: _ClassMetrics,
        targets: Tensor,
        pred_cls: Tensor,
        valid: Tensor,
        object_frame: Tensor,
        clean_frame: Tensor,
    ) -> dict[str, float]:
        """Add the batch's valid pixels to the class-wise metrics; return its class IoU values."""
        k = cm.object_confmat.num_classes
        if bool(clean_frame.any()):
            clean = valid & clean_frame[:, None, None]
            for preds, target in _pixel_chunks(pred_cls[clean], targets[clean], k):
                cm.clean_confmat.update(preds, target)
        if not bool(object_frame.any()):
            return {}
        # The object pixels are counted once; the batch's own K x K counts are the difference and
        # feed every class-wise value.
        objects = valid & object_frame[:, None, None]
        before = cm.object_confmat.confmat.clone()
        for preds, target in _pixel_chunks(pred_cls[objects], targets[objects], k):
            cm.object_confmat.update(preds, target)
        intersection, union = _intersection_union(cm.object_confmat.confmat - before)
        cm.miou.update(intersection, union)
        for metric in cm.class_iou:
            metric.update(intersection, union)
        class_iou = _iou(intersection, union)
        values = {name: float(class_iou[c]) for c, name in enumerate(self._iou_names, 1)}
        values["miou_objects"] = float(_object_class_miou(class_iou))
        return values

    def _pooled_objects(self) -> dict[str, TorchMetric]:
        """Every pooled torchmetrics object, keyed by metric name."""
        objects: dict[str, TorchMetric] = {
            "fg_iou": self.fg_iou_metric,
            "fg_dice": self.fg_dice_metric,
            "pixel_acc": self.pixel_acc_metric,
            "false_alarm_frame_rate": self.false_alarm_frame_metric,
            "false_alarm_pixel_rate": self.false_alarm_pixel_metric,
        }
        if self.class_metrics is not None:
            objects.update(zip(self._iou_names, self.class_metrics.class_iou, strict=True))
            objects["miou_objects"] = self.class_metrics.miou
        return objects

    def pooled_metrics(self) -> dict[str, TorchMetric]:
        """Live torchmetrics objects of the pooled metrics, keyed by name.

        The trainer logs each of them with ``on_epoch=True``, so Lightning computes one value
        over the epoch and then resets the object; ``evaluate_split`` computes them once after
        its pass. An object is listed once it has seen a batch in the current pass (the
        false-alarm rates once a batch had clean frames; ``fg_iou``, ``fg_dice`` and the
        class-wise metrics once a batch had object frames), so a pass without such frames logs
        nothing for it.
        """
        return {
            name: metric
            for name, metric in self._pooled_objects().items()
            if metric.update_count > 0
        }

    def compute(self) -> dict[str, float]:
        """Every metric pooled over the pass (NaN where there is nothing to count).

        Read this after an ``evaluate_split`` pass, or a ``Predictor`` pass at the test or
        validation stage: every name computes its
        torchmetrics object, so the values equal what the trainer logs. After
        ``GradientTrainer.validate`` or ``test`` take the values the trainer logs or returns:
        Lightning resets the torchmetrics objects once it has logged them, so every name reads
        NaN here afterwards. ``GradientTrainer.fit`` ends with cuvis-ai-core's post-fit
        evaluation, an ``evaluate_split`` pass over the val and then the test split of the data
        module. After a fit the values are those of the last split evaluated there (the test
        split when there is one), and NaN when the data module has neither. After a pass over
        several val loaders they are those of the last loader: each loader is a pass of its own.
        """
        nan = float("nan")
        return {
            name: float(metric.compute()) if metric.update_count > 0 else nan
            for name, metric in self._pooled_objects().items()
        }

    def confusion_matrix(self, object_frames_only: bool = False) -> Tensor:
        """K x K pixel counts of the pass: rows are target classes, columns predicted classes.

        Counts every frame by default; ``object_frames_only=True`` keeps the object frames, the
        counts behind ``iou_<name>`` and ``miou_objects``. Returns an int64 CPU tensor, all zeros
        before the first batch. The counts survive ``GradientTrainer.validate`` and ``test``
        (the trainer does not log them, so Lightning does not reset them) and reset when the
        next pass sends its first batch; with several val loaders each loader is a pass, so the
        counts are those of the last loader. A pass without batches, such as an empty split, keeps
        the counts of the pass before; ``reset()`` clears them. Needs ``num_classes``.
        """
        cm = self.class_metrics
        if cm is None:
            raise RuntimeError(f"{self.name}: confusion_matrix() needs num_classes")
        parts = [cm.object_confmat] if object_frames_only else [cm.object_confmat, cm.clean_confmat]
        counts = torch.zeros_like(cm.object_confmat.confmat, device="cpu")
        for part in parts:
            if part.update_count > 0:
                counts += part.confmat.cpu()
        return counts


__all__ = ["SegMetrics"]
