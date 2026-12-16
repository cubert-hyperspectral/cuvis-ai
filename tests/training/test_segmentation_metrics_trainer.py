"""SegMetrics through ``evaluate_split`` and ``GradientTrainer``: both report pooled values.

``GradientTrainer.test`` covers the pooling, ``GradientTrainer.fit`` the val pass of every epoch
and what the node holds once the fit is done. Integration tests (they build a ``CuvisPipeline``
and run a Lightning trainer), in their own module so that the ``unit`` mark of
``tests/node/test_segmentation_metrics.py`` does not apply to them. The hand-counted frames and
pooled values come from that module.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch
from cuvis_ai_schemas.enums import ExecutionStage, NodeCategory, NodeTag
from cuvis_ai_schemas.pipeline import PortSpec

from cuvis_ai.node.segmentation_metrics import SegMetrics
from cuvis_ai_core.node.node import Node
from tests.node.test_segmentation_metrics import (
    BATCH_MEAN,
    BY_LEVEL,
    FOREGROUND,
    NAMES,
    PASS_BATCHES,
    POOLED,
    _approx,
    _batch,
    _by_name,
    _ctx,
)

pytestmark = pytest.mark.integration

# What a per-batch fg_iou would log for the batches [A, B], [C, F], [D]: the batch [C, F]
# has no object frame and would count 0, and Lightning weights the batches by size.
BATCH_WEIGHTED_FG_IOU = (2 * 5 / 7 + 2 * 0.0 + 1 * 3 / 4) / 5
# The frames A, D and D again as [A, D] then [D], pooled by hand. A: target 6 px, predicted 6 px,
# intersection 5; D: target 4 px, predicted 3 px, intersection 3. Every value here differs from
# the mean of the two batch values.
UNEVEN_BATCHES = (("A", "D"), ("D",))
_UNEVEN_BOTH_LEVELS = {
    "pixel_acc": 44 / 48,  # wrong pixels: A 2, each D 1
    "iou_b": 7 / 11,  # A: tp 1, fp 1, fn 1; each D: tp 3, fn 1
    "miou_objects": (3 / 4 + 7 / 11 + 0.0) / 3,  # iou_a and iou_c come from A, as in POOLED
}
POOLED_UNEVEN = {
    "samplewise": {
        "fg_iou": (5 / 7 + 2 * 3 / 4) / 3,
        "fg_dice": (5 / 6 + 2 * 6 / 7) / 3,
        **_UNEVEN_BOTH_LEVELS,
    },
    "global": {
        "fg_iou": (5 + 2 * 3) / (7 + 2 * 4),
        "fg_dice": 2 * (5 + 2 * 3) / (6 + 6 + 2 * (4 + 3)),
        **_UNEVEN_BOTH_LEVELS,
    },
}


class _Shift(Node):
    """Adds one trainable scalar to every channel: a fit has a parameter, the argmax stays.

    Untrained, the bias is 0 and the logits pass through unchanged.
    """

    _category = NodeCategory.MODEL
    _tags = frozenset({NodeTag.SEGMENTATION, NodeTag.TORCH})

    INPUT_SPECS = {
        "scores": PortSpec(dtype=torch.float32, shape=(-1, -1, -1, -1), description="Logits")
    }
    OUTPUT_SPECS = {
        "logits": PortSpec(dtype=torch.float32, shape=(-1, -1, -1, -1), description="Logits")
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.bias = torch.nn.Parameter(torch.zeros(()))

    def forward(self, scores: torch.Tensor, **_: object) -> dict[str, torch.Tensor]:
        return {"logits": scores + self.bias}


def _batches(batch_names: tuple[tuple[str, ...], ...]) -> list[dict[str, torch.Tensor]]:
    out = []
    for names in batch_names:
        logits, targets = _batch(*names)
        out.append({"scores": logits, "targets": targets})
    return out


def _metric_pipeline(
    aggregation_level: str = "samplewise", batch_names: tuple[tuple[str, ...], ...] = PASS_BATCHES
):
    from cuvis_ai_core.pipeline.pipeline import CuvisPipeline

    seg = SegMetrics(
        name="seg", num_classes=5, class_names=NAMES, aggregation_level=aggregation_level
    )
    pipe = CuvisPipeline("seg_metrics")
    pipe.connect((_Shift(name="shift").outputs.logits, seg.inputs.logits))
    return pipe, seg, _batches(batch_names)


def _trainer_test(pipe, seg: SegMetrics, batches: list[dict], root: Path) -> dict[str, float]:
    """Run ``GradientTrainer.test`` on CPU over ``batches`` and return the logged values."""
    from cuvis_ai_schemas.training import TrainingConfig
    from pytorch_lightning import LightningDataModule
    from torch.utils.data import DataLoader

    from cuvis_ai_core.training.trainers import GradientTrainer

    class _TestBatches(LightningDataModule):
        def test_dataloader(self) -> DataLoader:
            return DataLoader(batches, batch_size=None)

    trainer = GradientTrainer(
        pipeline=pipe,
        datamodule=_TestBatches(),
        loss_nodes=[],
        metric_nodes=[seg],
        training_config=TrainingConfig(
            accelerator="cpu", devices=1, default_root_dir=str(root), enable_progress_bar=False
        ),
    )
    (logged,) = trainer.test(ckpt_path=None)
    return logged


def _seg_values(values: dict[str, float], names) -> dict[str, float]:
    """The ``seg/<name>`` entries of a logged or reported dict, keyed by name."""
    return {name: values[f"seg/{name}"] for name in names}


@BY_LEVEL
def test_evaluate_split_reports_the_pooled_values(aggregation_level: str, expected: dict) -> None:
    from cuvis_ai_core.training.evaluation import evaluate_split

    pipe, seg, batches = _metric_pipeline(aggregation_level)
    summary = evaluate_split(pipe, batches, stage=ExecutionStage.TEST, metric_nodes=[seg])

    assert summary.frames == 5
    reported = _seg_values(summary.metrics, seg.POOLED_METRIC_NAMES)
    assert reported == _approx(seg.compute())
    assert reported == _approx(expected)


@BY_LEVEL
def test_gradient_trainer_test_logs_the_pooled_values(
    tmp_path, aggregation_level: str, expected: dict
) -> None:
    pipe, seg, batches = _metric_pipeline(aggregation_level)
    logged = _trainer_test(pipe, seg, batches, tmp_path)

    assert _seg_values(logged, seg.POOLED_METRIC_NAMES) == _approx(expected)
    for name, batch_mean in BATCH_MEAN.items():
        assert logged[f"seg/{name}"] != pytest.approx(batch_mean), name
    # The clean batch [C, F] does not pull fg_iou down.
    assert logged["seg/fg_iou"] != pytest.approx(BATCH_WEIGHTED_FG_IOU)


@pytest.mark.parametrize("size", [1, 2, 5])
def test_logged_fg_iou_does_not_depend_on_the_batch_size(tmp_path, size: int) -> None:
    """The same five frames in batches of 1, 2 and 5 log the same pooled fg_iou and fg_dice."""
    order = ("A", "B", "C", "F", "D")
    batch_names = tuple(order[start : start + size] for start in range(0, len(order), size))
    pipe, seg, batches = _metric_pipeline(batch_names=batch_names)
    logged = _trainer_test(pipe, seg, batches, tmp_path)

    assert _seg_values(logged, FOREGROUND) == _approx({n: POOLED[n] for n in FOREGROUND})


@pytest.mark.parametrize("aggregation_level", ["samplewise", "global"])
def test_uneven_batches_log_the_pooled_values(tmp_path, aggregation_level: str) -> None:
    """A, D, D as [A, D] then [D]: the trainer and evaluate_split log the pooled values.

    In the other splits a batch holds one object frame or all of them, so in ``"samplewise"`` the
    mean of the batch means equals the pooled ``fg_iou`` and ``fg_dice``. Here it does not.
    """
    from cuvis_ai_core.training.evaluation import evaluate_split

    expected = POOLED_UNEVEN[aggregation_level]
    node = SegMetrics(
        name="SegMetrics", num_classes=5, class_names=NAMES, aggregation_level=aggregation_level
    )
    batch_values = [
        _by_name(node.forward(*_batch(*names), context=_ctx(i)))
        for i, names in enumerate(UNEVEN_BATCHES)
    ]
    for name, pooled in expected.items():
        batch_mean = sum(values[name] for values in batch_values) / len(batch_values)
        assert batch_mean != pytest.approx(pooled), name

    pipe, seg, batches = _metric_pipeline(aggregation_level, batch_names=UNEVEN_BATCHES)
    logged = _trainer_test(pipe, seg, batches, tmp_path)
    assert _seg_values(logged, expected) == _approx(expected)
    pipe, seg, batches = _metric_pipeline(aggregation_level, batch_names=UNEVEN_BATCHES)
    summary = evaluate_split(pipe, batches, stage=ExecutionStage.TEST, metric_nodes=[seg])
    assert _seg_values(summary.metrics, expected) == _approx(expected)


def test_pass_that_starts_with_clean_batches_logs_the_pooled_values(tmp_path) -> None:
    """[C, F], [B], [A, D], [D]: fg_iou is first logged at the third batch and still pools."""
    order = (("C", "F"), ("B",), ("A", "D"), ("D",))
    pipe, seg, batches = _metric_pipeline(batch_names=order)
    logged = _trainer_test(pipe, seg, batches, tmp_path)

    expected = {
        **POOLED_UNEVEN["samplewise"],  # the object frames A, D and D again
        "pixel_acc": 90 / 96,  # wrong pixels: B 2, A 2, each D 1
        "false_alarm_frame_rate": 1 / 3,  # B of C, F and B
        "false_alarm_pixel_rate": 2 / 48,
    }
    assert _seg_values(logged, expected) == _approx(expected)


def _fit_two_epochs(
    tmp_path: Path, test_batch_names: tuple[tuple[str, ...], ...] | None = None
) -> tuple[SegMetrics, list[dict[str, float]]]:
    """Fit ``_Shift`` for two epochs with the sanity check on; return the node and what each
    val epoch logged.

    Train and val read ``PASS_BATCHES``. With ``test_batch_names`` the data module also has the
    ``val_ds`` and ``test_ds`` that cuvis-ai-core's post-fit step reads to find a split, so that
    step evaluates val and then test once the fit is done.
    """
    from cuvis_ai_schemas.training import TrainingConfig
    from cuvis_ai_schemas.training.optimizer import OptimizerConfig
    from pytorch_lightning import Callback, LightningDataModule
    from torch.utils.data import DataLoader

    from cuvis_ai.node.losses import CrossEntropyLoss
    from cuvis_ai_core.pipeline.pipeline import CuvisPipeline
    from cuvis_ai_core.training.trainers import GradientTrainer

    shift = _Shift(name="shift")
    seg = SegMetrics(name="seg", num_classes=5, class_names=NAMES)
    loss = CrossEntropyLoss(name="ce")
    pipe = CuvisPipeline("seg_fit")
    pipe.connect(
        (shift.outputs.logits, seg.inputs.logits), (shift.outputs.logits, loss.inputs.logits)
    )
    pipe.unfreeze_nodes_by_name(["shift"])
    batches = _batches(PASS_BATCHES)
    test_batches = _batches(test_batch_names or ())

    class _Batches(LightningDataModule):
        def train_dataloader(self) -> DataLoader:
            return DataLoader(batches, batch_size=None)

        def val_dataloader(self) -> DataLoader:
            return DataLoader(batches, batch_size=None)

    class _WithSplits(_Batches):
        val_ds = batches
        test_ds = test_batches

        def test_dataloader(self) -> DataLoader:
            return DataLoader(test_batches, batch_size=None)

    val_epochs: list[dict[str, float]] = []

    class _Record(Callback):
        def on_validation_end(self, trainer, pl_module) -> None:
            if not trainer.sanity_checking:
                val_epochs.append({k: float(v) for k, v in trainer.callback_metrics.items()})

    GradientTrainer(
        pipeline=pipe,
        datamodule=_Batches() if test_batch_names is None else _WithSplits(),
        loss_nodes=[loss],
        metric_nodes=[seg],
        callbacks=[_Record()],
        training_config=TrainingConfig(
            max_epochs=2,
            accelerator="cpu",
            devices=1,
            default_root_dir=str(tmp_path),
            enable_progress_bar=False,
            num_sanity_val_steps=2,
            optimizer=OptimizerConfig(name="adam", lr=1e-3),
        ),
    ).fit()
    return seg, val_epochs


def test_fit_logs_the_pooled_values_in_every_val_epoch(tmp_path) -> None:
    """A fit with the sanity check on: each val epoch logs the pooled values of its own pass.

    The sanity check runs the first two val batches before epoch 0. State that leaked from it,
    or from one epoch into the next, would change the logged values or the confusion matrix.
    """
    seg, val_epochs = _fit_two_epochs(tmp_path)

    assert len(val_epochs) == 2
    for logged in val_epochs:
        assert _seg_values(logged, seg.POOLED_METRIC_NAMES) == _approx(POOLED)
    # This data module has no val_ds or test_ds, so nothing runs after the last val epoch: the
    # counts are its five frames, and Lightning has reset the logged objects.
    assert seg.confusion_matrix().sum() == 80
    assert all(math.isnan(value) for value in seg.compute().values())


def test_after_a_fit_compute_holds_the_post_fit_pass_over_the_test_split(tmp_path) -> None:
    """cuvis-ai-core evaluates val and then test once a fit is done, when the data module has
    those splits. ``evaluate_split`` leaves the pooled objects filled, so ``compute()`` and
    ``confusion_matrix()`` then describe the test split, not the last val epoch.
    """
    seg, val_epochs = _fit_two_epochs(tmp_path, test_batch_names=UNEVEN_BATCHES)

    assert len(val_epochs) == 2
    expected = POOLED_UNEVEN["samplewise"]
    pooled = seg.compute()
    assert {name: pooled[name] for name in expected} == _approx(expected)
    # The test split has no clean frame; the false alarm on the val split's frame B is gone.
    assert math.isnan(pooled["false_alarm_frame_rate"])
    assert seg.confusion_matrix().sum() == 48  # the three frames of the test split


def test_confusion_matrix_survives_the_trainer_reset(tmp_path) -> None:
    pipe, seg, batches = _metric_pipeline()
    _trainer_test(pipe, seg, batches, tmp_path)

    # Lightning reset the logged objects at the end of the test epoch...
    assert math.isnan(seg.compute()["miou_objects"])
    # ...but the confusion matrix still holds every frame of the pass.
    direct = SegMetrics(name="SegMetrics", num_classes=5, class_names=NAMES)
    direct.forward(*_batch("A", "B", "C", "D", "F"), context=_ctx())
    for object_frames_only in (False, True):
        assert torch.equal(
            seg.confusion_matrix(object_frames_only=object_frames_only),
            direct.confusion_matrix(object_frames_only=object_frames_only),
        )
    assert seg.confusion_matrix(object_frames_only=True).sum() == 32  # frames A and D


def test_gradient_trainer_validate_logs_the_pooled_values(tmp_path) -> None:
    """``validate`` pools like ``test``: Lightning resets what it logged, the counts stay."""
    from cuvis_ai_schemas.training import TrainingConfig
    from pytorch_lightning import LightningDataModule
    from torch.utils.data import DataLoader

    from cuvis_ai_core.training.trainers import GradientTrainer

    pipe, seg, batches = _metric_pipeline()

    class _ValBatches(LightningDataModule):
        def val_dataloader(self) -> DataLoader:
            return DataLoader(batches, batch_size=None)

    trainer = GradientTrainer(
        pipeline=pipe,
        datamodule=_ValBatches(),
        loss_nodes=[],
        metric_nodes=[seg],
        training_config=TrainingConfig(
            accelerator="cpu", devices=1, default_root_dir=str(tmp_path), enable_progress_bar=False
        ),
    )
    (logged,) = trainer.validate()

    assert _seg_values(logged, seg.POOLED_METRIC_NAMES) == _approx(POOLED)
    assert all(math.isnan(value) for value in seg.compute().values())
    assert seg.confusion_matrix().sum() == 80  # the five frames of the pass


def test_predictor_pass_at_the_test_stage_leaves_the_pooled_values() -> None:
    """A ``Predictor`` pass at ``TEST`` counts batches from 0, so ``compute()`` reads the pass."""
    from pytorch_lightning import LightningDataModule
    from torch.utils.data import DataLoader

    from cuvis_ai_core.training.predictor import Predictor

    pipe, seg, batches = _metric_pipeline()

    class _PredictBatches(LightningDataModule):
        def predict_dataloader(self) -> DataLoader:
            return DataLoader(batches, batch_size=None)

    Predictor(pipeline=pipe, datamodule=_PredictBatches()).predict(stage=ExecutionStage.TEST)

    assert seg.compute() == _approx(POOLED)
    assert seg.confusion_matrix().sum() == 80


def test_a_second_evaluate_split_pass_replaces_the_confusion_matrix() -> None:
    from cuvis_ai_core.training.evaluation import evaluate_split

    pipe, seg, batches = _metric_pipeline()
    for _ in range(2):
        evaluate_split(pipe, batches, stage=ExecutionStage.TEST, metric_nodes=[seg])
        assert seg.confusion_matrix().sum() == 80  # the five frames once, not added up
    seg.reset()
    assert seg.confusion_matrix().sum() == 0


def test_two_val_loaders_each_log_the_pooled_values_of_their_own_pass(tmp_path) -> None:
    """Lightning counts batch_idx from 0 in each val loader and computes the values logged for a
    loader when that loader ends, before the next one starts. The batch-0 reset therefore gives
    every ``dataloader_idx`` key the pooled values of its own loader.

    Lightning asks a step for ``dataloader_idx`` once there are several loaders, which
    cuvis-ai-core's ``GradientTrainer.validation_step`` does not take, so a test-only subclass
    adds it.
    """
    from cuvis_ai_schemas.training import TrainingConfig
    from pytorch_lightning import LightningDataModule
    from torch.utils.data import DataLoader

    from cuvis_ai_core.training.trainers import GradientTrainer

    class _SeveralLoaders(GradientTrainer):
        def validation_step(self, batch, batch_idx, dataloader_idx: int = 0) -> torch.Tensor:
            return super().validation_step(batch, batch_idx)

    pipe, seg, first = _metric_pipeline()
    second = _batches(UNEVEN_BATCHES)

    class _TwoValLoaders(LightningDataModule):
        def val_dataloader(self) -> list[DataLoader]:
            return [DataLoader(first, batch_size=None), DataLoader(second, batch_size=None)]

    trainer = _SeveralLoaders(
        pipeline=pipe,
        datamodule=_TwoValLoaders(),
        loss_nodes=[],
        metric_nodes=[seg],
        training_config=TrainingConfig(
            accelerator="cpu", devices=1, default_root_dir=str(tmp_path), enable_progress_bar=False
        ),
    )
    logged_first, logged_second = trainer.validate()

    def _loader(logged: dict[str, float], idx: int, names) -> dict[str, float]:
        return {name: logged[f"seg/{name}/dataloader_idx_{idx}"] for name in names}

    assert _loader(logged_first, 0, seg.POOLED_METRIC_NAMES) == _approx(POOLED)
    expected = POOLED_UNEVEN["samplewise"]
    assert _loader(logged_second, 1, expected) == _approx(expected)
    # The second loader has no clean frame, so it logs no false-alarm rate.
    assert not any("false_alarm" in key for key in logged_second)
    assert seg.confusion_matrix().sum() == 48  # the last loader's three frames
