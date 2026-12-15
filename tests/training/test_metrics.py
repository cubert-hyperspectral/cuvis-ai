"""Tests for metric leaf nodes."""

import math

import pytest
import torch
from cuvis_ai_schemas.enums import ExecutionStage
from cuvis_ai_schemas.execution import Context
from torchmetrics.classification import (
    BinaryAveragePrecision,
    BinaryF1Score,
    BinaryJaccardIndex,
    BinaryPrecision,
    BinaryRecall,
)

from cuvis_ai.node.metrics import (
    AnomalyDetectionMetrics,
    AnomalyPixelStatisticsMetric,
    ComponentOrthogonalityMetric,
    ExplainedVarianceMetric,
    ScoreStatisticsMetric,
)
from cuvis_ai_core.node.node import Node

pytestmark = pytest.mark.unit


class TestExplainedVarianceMetric:
    """Tests for ExplainedVarianceMetric."""

    def test_initialization(self):
        """Test ExplainedVarianceMetric initialization."""
        metric_node = ExplainedVarianceMetric()
        assert isinstance(metric_node, Node)

    def test_has_proper_execution_stages(self):
        """Test that ExplainedVarianceMetric has proper execution stages."""
        metric_node = ExplainedVarianceMetric()
        assert (
            ExecutionStage.VAL in metric_node.execution_stages
            or ExecutionStage.TEST in metric_node.execution_stages
        )

    def test_compute_metric(self, trainable_pca):
        """Test explained variance metric computation."""
        metric_node = ExplainedVarianceMetric()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        # Get explained variance ratio from PCA
        explained_variance_ratio = (
            trainable_pca._explained_variance / trainable_pca._explained_variance.sum()
        )

        # Compute metrics using forward()
        outputs = metric_node.forward(
            explained_variance_ratio=explained_variance_ratio, context=context
        )

        # Check metrics list
        metrics_list = outputs["metrics"]
        assert isinstance(metrics_list, list)

        # Convert to dict for easier checking
        metrics = {m.name: m.value for m in metrics_list}

        # Check per-component variance
        assert "explained_variance_pc1" in metrics
        assert "explained_variance_pc2" in metrics
        assert "explained_variance_pc3" in metrics

        # Check total variance
        assert "total_explained_variance" in metrics

        # Check cumulative variance
        assert "cumulative_variance_pc1" in metrics
        assert "cumulative_variance_pc2" in metrics
        assert "cumulative_variance_pc3" in metrics

        # Variance ratios should sum to ~1
        total_variance = metrics["total_explained_variance"]
        assert 0.9 < total_variance <= 1.0  # Allow small numerical error

    def test_cumulative_variance_increases(self, trainable_pca):
        """Test that cumulative variance increases monotonically."""
        metric_node = ExplainedVarianceMetric()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        explained_variance_ratio = (
            trainable_pca._explained_variance / trainable_pca._explained_variance.sum()
        )
        outputs = metric_node.forward(
            explained_variance_ratio=explained_variance_ratio, context=context
        )

        metrics = {m.name: m.value for m in outputs["metrics"]}

        cum1 = metrics["cumulative_variance_pc1"]
        cum2 = metrics["cumulative_variance_pc2"]
        cum3 = metrics["cumulative_variance_pc3"]

        # Should be monotonically increasing
        assert cum1 <= cum2 <= cum3


class TestAnomalyDetectionMetrics:
    """Tests for AnomalyDetectionMetrics."""

    def test_initialization(self):
        """Test AnomalyDetectionMetrics initialization."""
        metric_node = AnomalyDetectionMetrics()
        assert isinstance(metric_node, Node)

    def test_compute_metric_with_labels(self):
        """Test anomaly detection metrics computation."""
        metric_node = AnomalyDetectionMetrics()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        # Create dummy decisions and targets
        B, H, W = 2, 10, 10
        decisions = torch.randint(0, 2, (B, H, W, 1)).bool()
        targets = torch.randint(0, 2, (B, H, W, 1)).bool()

        # Compute metrics using forward()
        outputs = metric_node.forward(decisions=decisions, targets=targets, context=context)

        # Check metrics list
        metrics_list = outputs["metrics"]
        assert isinstance(metrics_list, list)

        # Convert to dict for easier checking
        metrics = {m.name: m.value for m in metrics_list}

        # Check expected metrics exist (based on actual implementation)
        expected_metrics = [
            "precision",
            "recall",
            "f1_score",
            "iou",
        ]

        for metric_name in expected_metrics:
            assert metric_name in metrics
            assert isinstance(metrics[metric_name], float)

    def test_perfect_predictions(self):
        """Test metrics with perfect predictions."""
        metric_node = AnomalyDetectionMetrics()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        # Create perfect predictions
        targets = torch.randint(0, 2, (2, 10, 10, 1)).bool()
        decisions = targets.clone()

        outputs = metric_node.forward(decisions=decisions, targets=targets, context=context)

        metrics = {m.name: m.value for m in outputs["metrics"]}

        # Should have perfect scores
        assert metrics["precision"] > 0.99
        assert metrics["recall"] > 0.99
        assert metrics["f1_score"] > 0.99

    def test_all_negative_labels(self):
        """Test metrics with all negative labels."""
        metric_node = AnomalyDetectionMetrics()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        # All negative labels
        targets = torch.zeros(2, 10, 10, 1).bool()
        decisions = torch.randint(0, 2, (2, 10, 10, 1)).bool()

        # Should not raise error
        outputs = metric_node.forward(decisions=decisions, targets=targets, context=context)

        metrics = {m.name: m.value for m in outputs["metrics"]}

        # Should have some metrics
        assert "precision" in metrics
        assert "recall" in metrics

    def test_no_labels_raises_error(self):
        """Test that missing labels raises error."""
        metric_node = AnomalyDetectionMetrics()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        decisions = torch.randint(0, 2, (2, 10, 10, 1)).bool()

        # forward() with missing required input should raise TypeError
        with pytest.raises(TypeError):
            metric_node.forward(decisions=decisions, context=context)

    def test_without_decisions_emits_average_precision_only(self):
        """An uncalibrated decider upstream withholds decisions; AP still comes from logits."""
        metric_node = AnomalyDetectionMetrics()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        b, h, w = 2, 8, 8
        targets = torch.randint(0, 2, (b, h, w, 1)).bool()
        logits = torch.randn(b, h, w, 1)

        outputs = metric_node.forward(
            decisions=None, targets=targets, context=context, logits=logits
        )
        metrics = {m.name: m.value for m in outputs["metrics"]}

        assert set(metrics) == {"average_precision"}

    def test_without_decisions_and_without_logits_emits_nothing(self):
        """No decisions and no logits: nothing to compute, and it must not fail."""
        metric_node = AnomalyDetectionMetrics()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        targets = torch.randint(0, 2, (1, 4, 4, 1)).bool()

        outputs = metric_node.forward(decisions=None, targets=targets, context=context)

        assert outputs["metrics"] == []

    def test_decisions_keyword_may_be_omitted(self):
        """The pipeline passes no keyword at all for an optional port nobody feeds.

        An uncalibrated decider emits no decisions, so the executor calls forward without
        the ``decisions`` argument; the node must not require it positionally.
        """
        metric_node = AnomalyDetectionMetrics()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        b, h, w = 2, 8, 8
        targets = torch.randint(0, 2, (b, h, w, 1)).bool()
        logits = torch.randn(b, h, w, 1)

        outputs = metric_node.forward(targets=targets, context=context, logits=logits)
        metrics = {m.name: m.value for m in outputs["metrics"]}

        assert set(metrics) == {"average_precision"}

    def test_4d_tensor_handling(self):
        """Test metrics with 4D tensors [B, H, W, 1]."""
        metric_node = AnomalyDetectionMetrics()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        # Create 4D tensors
        decisions = torch.randint(0, 2, (2, 10, 10, 1)).bool()
        targets = torch.randint(0, 2, (2, 10, 10, 1)).bool()

        # Should handle 4D correctly
        outputs = metric_node.forward(decisions=decisions, targets=targets, context=context)

        metrics = {m.name: m.value for m in outputs["metrics"]}

        assert "precision" in metrics

    def test_average_precision_state_does_not_accumulate_batches(self):
        """BinaryAveragePrecision must keep bounded state across batches."""
        metric_node = AnomalyDetectionMetrics()
        b, h, w = 1, 32, 32
        decisions = torch.randint(0, 2, (b, h, w, 1)).bool()
        targets = torch.randint(0, 2, (b, h, w, 1)).bool()
        logits = torch.randn(b, h, w, 1)
        for batch_idx in range(80):
            ctx = Context(
                stage=ExecutionStage.VAL,
                epoch=batch_idx // 20,
                batch_idx=batch_idx,
                global_step=batch_idx,
            )
            metric_node.forward(decisions=decisions, targets=targets, context=ctx, logits=logits)

        ap = metric_node.average_precision_metric
        # Histogram-mode AP must not store raw preds/targets per batch.
        assert len(getattr(ap, "preds", [])) == 0
        assert len(getattr(ap, "target", [])) == 0
        # Histogram confmat is the bounded state: shape (thresholds, 2, 2).
        confmat = getattr(ap, "confmat", None)
        assert confmat is not None, "thresholds=N mode should expose a confmat buffer"
        assert confmat.numel() == metric_node.ap_thresholds * 4

    @staticmethod
    def _mixed_targets(b: int, h: int, w: int) -> torch.Tensor:
        """Half-positive / half-negative target mask so AP is non-degenerate."""
        targets = torch.zeros(b, h, w, 1, dtype=torch.bool)
        targets[..., : w // 2, :] = True
        return targets

    def test_ap_resets_on_epoch_boundary(self):
        """AP state must reset between epochs (no cross-epoch contamination)."""
        metric_node = AnomalyDetectionMetrics()
        b, h, w = 1, 8, 8
        targets = self._mixed_targets(b, h, w)
        decisions = torch.zeros(b, h, w, 1).bool()

        # Aligned logits: high where target=True, low where target=False → AP ≈ 1.
        aligned = torch.where(targets, torch.tensor(10.0), torch.tensor(-10.0))
        ctx0 = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)
        outputs0 = metric_node.forward(
            decisions=decisions, targets=targets, context=ctx0, logits=aligned
        )
        ap0 = next(m.value for m in outputs0["metrics"] if m.name == "average_precision")
        assert ap0 > 0.99

        # Inverted logits: high where target=False → AP collapses well below 1.
        # If state leaked across epoch boundary, ap1 would be pulled toward ap0.
        inverted = -aligned
        ctx1 = Context(stage=ExecutionStage.VAL, epoch=1, batch_idx=0)
        outputs1 = metric_node.forward(
            decisions=decisions, targets=targets, context=ctx1, logits=inverted
        )
        ap1 = next(m.value for m in outputs1["metrics"] if m.name == "average_precision")
        assert ap1 < 0.6, f"epoch-1 AP should reflect inverted-only data, got {ap1}"

    def test_ap_accumulates_within_epoch(self):
        """Within an epoch, AP accumulates across batches via update()."""
        torch.manual_seed(0)
        metric_node = AnomalyDetectionMetrics()
        b, h, w = 1, 16, 16
        targets = self._mixed_targets(b, h, w)
        decisions = torch.zeros(b, h, w, 1).bool()

        aligned = torch.where(targets, torch.tensor(10.0), torch.tensor(-10.0))
        inverted = -aligned

        # Batch 0: aligned logits → running AP ≈ 1.
        ctx0 = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)
        out0 = metric_node.forward(
            decisions=decisions, targets=targets, context=ctx0, logits=aligned
        )
        ap0 = next(m.value for m in out0["metrics"] if m.name == "average_precision")

        # Batch 1: inverted logits → running AP across batches 0+1 drops below ap0.
        ctx1 = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=1)
        out1 = metric_node.forward(
            decisions=decisions, targets=targets, context=ctx1, logits=inverted
        )
        ap1 = next(m.value for m in out1["metrics"] if m.name == "average_precision")

        # Batch 2: more inverted data → running AP drops further toward inverted-only.
        ctx2 = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=2)
        out2 = metric_node.forward(
            decisions=decisions, targets=targets, context=ctx2, logits=inverted
        )
        ap2 = next(m.value for m in out2["metrics"] if m.name == "average_precision")

        assert ap0 > 0.99, "first batch with aligned logits should give AP ≈ 1"
        assert ap1 < ap0, "running AP should drop after an inverted batch"
        assert ap2 < ap1, "running AP should drop further after a second inverted batch"

    def test_ap_stage_boundary_val_to_test(self):
        """VAL state must not leak into TEST even when epoch number matches."""
        metric_node = AnomalyDetectionMetrics()
        b, h, w = 1, 8, 8
        targets = self._mixed_targets(b, h, w)
        decisions = torch.zeros(b, h, w, 1).bool()
        aligned = torch.where(targets, torch.tensor(10.0), torch.tensor(-10.0))
        inverted = -aligned

        # VAL epoch 5: inverted logits accumulate (low AP).
        ctx_val = Context(stage=ExecutionStage.VAL, epoch=5, batch_idx=0)
        metric_node.forward(decisions=decisions, targets=targets, context=ctx_val, logits=inverted)

        # TEST epoch 5: aligned logits should yield AP ≈ 1, not a polluted average.
        ctx_test = Context(stage=ExecutionStage.TEST, epoch=5, batch_idx=0)
        out = metric_node.forward(
            decisions=decisions, targets=targets, context=ctx_test, logits=aligned
        )
        ap = next(m.value for m in out["metrics"] if m.name == "average_precision")
        assert ap > 0.99

    def test_ap_all_negative_targets_returns_finite(self):
        """All-negative targets is degenerate; histogram-mode AP returns 0.0 finitely.

        AP is undefined with no positive class. torchmetrics' histogram-mode
        BinaryAveragePrecision returns 0.0 (sort-mode returns NaN). Either is
        acceptable as long as the call does not crash and the returned value
        is finite or NaN — log consumers should treat both as "no signal".
        """
        metric_node = AnomalyDetectionMetrics()
        b, h, w = 1, 8, 8
        targets = torch.zeros(b, h, w, 1).bool()
        decisions = torch.zeros(b, h, w, 1).bool()
        logits = torch.randn(b, h, w, 1)
        ctx = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)
        out = metric_node.forward(decisions=decisions, targets=targets, context=ctx, logits=logits)
        ap = next(m.value for m in out["metrics"] if m.name == "average_precision")
        assert math.isnan(ap) or ap == 0.0

    def test_ap_thresholds_constructor(self):
        """ap_thresholds kwarg controls the histogram resolution."""
        metric_node = AnomalyDetectionMetrics(ap_thresholds=50)
        assert metric_node.ap_thresholds == 50
        confmat = metric_node.average_precision_metric.confmat
        assert confmat.numel() == 50 * 4

    def test_pooled_metrics_exposes_live_ap_object(self):
        """pooled_metrics() exposes the live AP metric for native epoch pooling.

        The trainer logs this object with on_epoch=True so Lightning computes a
        single pooled AP and resets at epoch end, instead of averaging per-batch
        running values. average_precision must be declared pooled (skipped in the
        per-batch path), the mapping is empty until a logits batch is seen, and it
        then exposes the same object whose compute() is the pooled AP.
        """
        assert "average_precision" in AnomalyDetectionMetrics.POOLED_METRIC_NAMES

        metric_node = AnomalyDetectionMetrics()
        # Nothing accumulated yet → nothing to pool.
        assert metric_node.pooled_metrics() == {}

        b, h, w = 1, 8, 8
        targets = self._mixed_targets(b, h, w)
        decisions = torch.zeros(b, h, w, 1).bool()
        aligned = torch.where(targets, torch.tensor(10.0), torch.tensor(-10.0))
        inverted = -aligned

        # Two batches within one epoch (aligned then inverted).
        for batch_idx, logits in enumerate((aligned, inverted)):
            ctx = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=batch_idx)
            metric_node.forward(decisions=decisions, targets=targets, context=ctx, logits=logits)

        pooled = metric_node.pooled_metrics()
        # decisions was also given, so the pixel and frame-level pooled metrics are
        # present too; the mapping exposes the LIVE accumulator for each (same object),
        # which the trainer logs with on_epoch=True. The pooled AP math itself is
        # covered by the AP-accumulation tests.
        assert "average_precision" in pooled
        assert pooled["average_precision"] is metric_node.average_precision_metric


class TestAnomalyDetectionMetricsPooled:
    """Pooled pixel metrics (precision, recall, F1, IoU) and frame-level metrics."""

    @staticmethod
    def _ctx(epoch: int = 0, batch_idx: int = 0, stage: ExecutionStage = ExecutionStage.VAL):
        return Context(stage=stage, epoch=epoch, batch_idx=batch_idx)

    def test_pooled_f1_over_two_batches_equals_f1_of_concatenation(self):
        """Pooled F1 across an all-normal batch then an anomalous batch equals the joint F1.

        Averaging the two batches' per-batch F1 values would differ from this (the
        all-normal batch has an undefined/zero F1), so this pins the pooling semantics.
        """
        metric_node = AnomalyDetectionMetrics()

        # Batch 0: all-normal, decisions all false (no false positives).
        decisions0 = torch.zeros(1, 4, 4, 1, dtype=torch.bool)
        targets0 = torch.zeros(1, 4, 4, 1, dtype=torch.bool)
        metric_node.forward(decisions=decisions0, targets=targets0, context=self._ctx(batch_idx=0))

        # Batch 1: anomalous, with some false positives/negatives.
        decisions1 = torch.zeros(1, 4, 4, 1, dtype=torch.bool)
        decisions1[0, :2, :2, 0] = True  # 4 predicted positive
        targets1 = torch.zeros(1, 4, 4, 1, dtype=torch.bool)
        targets1[0, :2, :3, 0] = True  # 6 actual positive (4 TP, 2 FN, 0 FP)
        out1 = metric_node.forward(
            decisions=decisions1, targets=targets1, context=self._ctx(batch_idx=1)
        )
        pooled_f1 = next(m.value for m in out1["metrics"] if m.name == "f1_score")

        # Reference: F1 over the concatenation of both batches' flattened pixels.
        preds_cat = torch.cat([decisions0.flatten(), decisions1.flatten()])
        targets_cat = torch.cat([targets0.flatten(), targets1.flatten()])
        tp = (preds_cat & targets_cat).sum().item()
        fp = (preds_cat & ~targets_cat).sum().item()
        fn = (~preds_cat & targets_cat).sum().item()
        expected_f1 = 2 * tp / (2 * tp + fp + fn)

        assert pooled_f1 == pytest.approx(expected_f1)

    def test_pooled_f1_resets_on_new_epoch(self):
        """A new (stage, epoch) key resets the pooled pixel metrics."""
        metric_node = AnomalyDetectionMetrics()

        decisions = torch.ones(1, 4, 4, 1, dtype=torch.bool)
        targets = torch.zeros(1, 4, 4, 1, dtype=torch.bool)  # all false positives -> F1 = 0
        out0 = metric_node.forward(
            decisions=decisions, targets=targets, context=self._ctx(epoch=0, batch_idx=0)
        )
        f1_epoch0 = next(m.value for m in out0["metrics"] if m.name == "f1_score")
        assert f1_epoch0 == pytest.approx(0.0)

        # New epoch, perfect predictions: must not carry epoch-0's FPs into the pool.
        decisions1 = torch.ones(1, 4, 4, 1, dtype=torch.bool)
        targets1 = torch.ones(1, 4, 4, 1, dtype=torch.bool)
        out1 = metric_node.forward(
            decisions=decisions1, targets=targets1, context=self._ctx(epoch=1, batch_idx=0)
        )
        f1_epoch1 = next(m.value for m in out1["metrics"] if m.name == "f1_score")
        assert f1_epoch1 == pytest.approx(1.0)

    def test_pooled_f1_resets_on_stage_boundary(self):
        """VAL and TEST at the same epoch number must not share pooled state."""
        metric_node = AnomalyDetectionMetrics()

        decisions = torch.ones(1, 4, 4, 1, dtype=torch.bool)
        targets = torch.zeros(1, 4, 4, 1, dtype=torch.bool)
        metric_node.forward(
            decisions=decisions,
            targets=targets,
            context=self._ctx(epoch=3, stage=ExecutionStage.VAL),
        )

        decisions1 = torch.ones(1, 4, 4, 1, dtype=torch.bool)
        targets1 = torch.ones(1, 4, 4, 1, dtype=torch.bool)
        out = metric_node.forward(
            decisions=decisions1,
            targets=targets1,
            context=self._ctx(epoch=3, stage=ExecutionStage.TEST),
        )
        f1 = next(m.value for m in out["metrics"] if m.name == "f1_score")
        assert f1 == pytest.approx(1.0)

    def test_image_level_metrics_three_frames_one_false_positive(self):
        """image_precision/recall/f1: any-pixel frame labels, pooled over the batch."""
        metric_node = AnomalyDetectionMetrics()

        b, h, w = 3, 4, 4
        decisions = torch.zeros(b, h, w, 1, dtype=torch.bool)
        targets = torch.zeros(b, h, w, 1, dtype=torch.bool)

        # Frame 0: true positive (both anomalous).
        decisions[0, 0, 0, 0] = True
        targets[0, 0, 0, 0] = True
        # Frame 1: false positive (predicted anomalous, actually normal).
        decisions[1, 0, 0, 0] = True
        # Frame 2: true negative (both normal).

        out = metric_node.forward(decisions=decisions, targets=targets, context=self._ctx())
        metrics = {m.name: m.value for m in out["metrics"]}

        # tp=1, fp=1, fn=0 at the frame level.
        assert metrics["image_precision"] == pytest.approx(0.5)
        assert metrics["image_recall"] == pytest.approx(1.0)
        assert metrics["image_f1"] == pytest.approx(2 / 3)

    def test_image_level_off_grid_anomaly_survives_pixel_stride(self):
        """A single odd-row/odd-column anomalous pixel still counts at image level.

        With pixel_stride=2 the pixel-level metrics subsample to even rows/columns, which
        would silently drop an off-grid anomaly; the frame-level any-pixel reduction must
        run on the full-resolution masks before that subsampling.
        """
        metric_node = AnomalyDetectionMetrics(pixel_stride=2)

        decisions = torch.zeros(1, 6, 6, 1, dtype=torch.bool)
        targets = torch.zeros(1, 6, 6, 1, dtype=torch.bool)
        # Odd row, odd column: dropped by a stride-2 subsample starting at index 0.
        decisions[0, 1, 1, 0] = True
        targets[0, 1, 1, 0] = True

        out = metric_node.forward(decisions=decisions, targets=targets, context=self._ctx())
        metrics = {m.name: m.value for m in out["metrics"]}

        assert metrics["image_precision"] == pytest.approx(1.0)
        assert metrics["image_recall"] == pytest.approx(1.0)
        assert metrics["image_f1"] == pytest.approx(1.0)

    def test_pooled_metric_names_lists_all_eight(self):
        """POOLED_METRIC_NAMES names every pooled metric, pixel and frame level."""
        assert AnomalyDetectionMetrics.POOLED_METRIC_NAMES == frozenset(
            {
                "precision",
                "recall",
                "f1_score",
                "iou",
                "average_precision",
                "image_precision",
                "image_recall",
                "image_f1",
            }
        )

    def test_pooled_metrics_keys_after_a_batch(self):
        """pooled_metrics() returns every metric object that has seen a batch."""
        metric_node = AnomalyDetectionMetrics()
        assert metric_node.pooled_metrics() == {}

        decisions = torch.zeros(1, 4, 4, 1, dtype=torch.bool)
        targets = torch.zeros(1, 4, 4, 1, dtype=torch.bool)
        metric_node.forward(decisions=decisions, targets=targets, context=self._ctx())

        pooled = metric_node.pooled_metrics()
        assert set(pooled) == {
            "precision",
            "recall",
            "f1_score",
            "iou",
            "image_precision",
            "image_recall",
            "image_f1",
        }

    def test_pooled_metrics_keys_include_ap_once_logits_seen(self):
        """pooled_metrics() adds average_precision once a logits batch has been seen."""
        metric_node = AnomalyDetectionMetrics()
        decisions = torch.zeros(1, 4, 4, 1, dtype=torch.bool)
        targets = torch.zeros(1, 4, 4, 1, dtype=torch.bool)
        logits = torch.randn(1, 4, 4, 1)
        metric_node.forward(
            decisions=decisions, targets=targets, context=self._ctx(), logits=logits
        )

        pooled = metric_node.pooled_metrics()
        assert "average_precision" in pooled

    def test_pooled_metrics_lists_only_what_the_current_epoch_counted(self):
        """After Lightning resets the logged objects at the end of epoch 0, an epoch without
        ``decisions`` lists average_precision alone, not the empty pixel and frame objects."""
        metric_node = AnomalyDetectionMetrics()
        decisions = torch.zeros(1, 4, 4, 1, dtype=torch.bool)
        targets = torch.zeros(1, 4, 4, 1, dtype=torch.bool)
        logits = torch.randn(1, 4, 4, 1)
        metric_node.forward(
            decisions=decisions, targets=targets, logits=logits, context=self._ctx()
        )
        for metric in metric_node.pooled_metrics().values():
            metric.reset()  # what Lightning does with every logged object at the epoch end

        epoch_1 = Context(stage=ExecutionStage.VAL, epoch=1, batch_idx=0)
        metric_node.forward(targets=targets, logits=logits, context=epoch_1)

        assert set(metric_node.pooled_metrics()) == {"average_precision"}


class TestAnomalyDetectionMetricsPixelStride:
    """Tests for the ``pixel_stride`` pixel subsample."""

    @staticmethod
    def _spy_update_element_counts(metric_node: AnomalyDetectionMetrics) -> list[int]:
        """Record the element count of every tensor handed to a torchmetrics ``update()``."""
        seen: list[int] = []
        for attr in (
            "precision_metric",
            "recall_metric",
            "f1_metric",
            "iou_metric",
            "average_precision_metric",
        ):
            metric = getattr(metric_node, attr)
            original = metric.update

            def spy(preds, target, _original=original, _seen=seen):
                _seen.append(preds.numel())
                _seen.append(target.numel())
                return _original(preds, target)

            metric.update = spy
        return seen

    @staticmethod
    def _values(outputs) -> dict[str, float]:
        """Flatten a forward()'s Metric list into a name -> value mapping."""
        return {m.name: m.value for m in outputs["metrics"]}

    @staticmethod
    def _batch(b: int, h: int, w: int, seed: int = 0):
        """Random decisions/logits with a half-positive target mask, so AP is defined."""
        torch.manual_seed(seed)
        decisions = torch.randint(0, 2, (b, h, w, 1)).bool()
        targets = torch.zeros(b, h, w, 1, dtype=torch.bool)
        targets[:, : h // 2] = True
        logits = torch.randn(b, h, w, 1)
        return decisions, targets, logits

    def test_default_stride_is_one(self):
        """The node scores every pixel unless a stride is asked for."""
        assert AnomalyDetectionMetrics().pixel_stride == 1

    @pytest.mark.parametrize("stride", [1, 2, 3, 5])
    def test_update_only_sees_the_subsampled_elements(self, stride: int):
        """Every torchmetrics update() gets exactly ceil(H/s)*ceil(W/s)*B elements.

        H and W are odd and coprime with the strides under test, so a stride that
        rounded the wrong way (or subsampled after flattening) misses the bound.
        """
        b, h, w = 2, 33, 21
        metric_node = AnomalyDetectionMetrics(pixel_stride=stride)
        seen = self._spy_update_element_counts(metric_node)
        decisions, targets, logits = self._batch(b, h, w)
        ctx = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        metric_node.forward(decisions=decisions, targets=targets, context=ctx, logits=logits)

        expected = b * math.ceil(h / stride) * math.ceil(w / stride)
        assert seen, "no torchmetrics update() was observed"
        assert set(seen) == {expected}, f"stride {stride}: expected {expected}, saw {set(seen)}"

    @pytest.mark.parametrize("stride", [1, 2, 3, 5])
    def test_values_stay_in_range_for_every_stride(self, stride: int):
        """A strided run still emits the five metrics as finite values in [0, 1]."""
        metric_node = AnomalyDetectionMetrics(pixel_stride=stride)
        decisions, targets, logits = self._batch(2, 33, 21)
        ctx = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        values = self._values(
            metric_node.forward(decisions=decisions, targets=targets, context=ctx, logits=logits)
        )

        assert set(values) == {
            "precision",
            "recall",
            "f1_score",
            "iou",
            "average_precision",
            "image_precision",
            "image_recall",
            "image_f1",
        }
        for name, value in values.items():
            assert math.isfinite(value), f"{name} is not finite at stride {stride}"
            assert 0.0 <= value <= 1.0, f"{name}={value} out of range at stride {stride}"

    def test_stride_one_matches_the_unstrided_reference(self):
        """Stride 1 must reproduce the pre-stride values bit for bit."""
        b, h, w = 2, 17, 13
        decisions, targets, logits = self._batch(b, h, w, seed=3)
        metric_node = AnomalyDetectionMetrics(pixel_stride=1)
        ctx = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        got = self._values(
            metric_node.forward(decisions=decisions, targets=targets, context=ctx, logits=logits)
        )

        # Reference: torchmetrics called directly on the full flattened frame.
        preds_flat = decisions.squeeze(-1).flatten()
        targets_flat = targets.squeeze(-1).flatten()
        probs = torch.sigmoid(logits.squeeze(-1).flatten().float())
        reference = {
            "precision": BinaryPrecision()(preds_flat, targets_flat).item(),
            "recall": BinaryRecall()(preds_flat, targets_flat).item(),
            "f1_score": BinaryF1Score()(preds_flat, targets_flat).item(),
            "iou": BinaryJaccardIndex()(preds_flat, targets_flat).item(),
            "average_precision": BinaryAveragePrecision(thresholds=200)(probs, targets_flat).item(),
        }
        for name, expected in reference.items():
            assert got[name] == expected, f"{name}: {got[name]} != {expected}"

    @pytest.mark.parametrize("stride", [1, 2])
    def test_bool_and_long_targets_agree(self, stride: int):
        """Bool targets are fed as bool; promoting them to int64 changes nothing."""
        decisions, targets, logits = self._batch(1, 16, 16, seed=1)
        ctx = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        bool_values = self._values(
            AnomalyDetectionMetrics(pixel_stride=stride).forward(
                decisions=decisions, targets=targets, context=ctx, logits=logits
            )
        )
        long_values = self._values(
            AnomalyDetectionMetrics(pixel_stride=stride).forward(
                decisions=decisions, targets=targets.long(), context=ctx, logits=logits
            )
        )

        assert bool_values == long_values

    @pytest.mark.parametrize("bad", [0, -1, -5, 1.5, 2.0, "2", True, None])
    def test_invalid_pixel_stride_raises(self, bad):
        """A stride that is not an int >= 1 is refused by name at construction."""
        with pytest.raises(ValueError, match="pixel_stride"):
            AnomalyDetectionMetrics(pixel_stride=bad)

    def test_pixel_stride_round_trips_as_an_hparam(self):
        """pixel_stride is captured as an hparam, so a serialized node keeps it."""
        metric_node = AnomalyDetectionMetrics(ap_thresholds=50, pixel_stride=3)

        assert metric_node.hparams["pixel_stride"] == 3
        assert metric_node.hparams["ap_thresholds"] == 50

        restored = AnomalyDetectionMetrics(**metric_node.hparams)
        assert restored.pixel_stride == 3
        assert restored.ap_thresholds == 50
        assert restored.hparams == metric_node.hparams


class TestAnomalyDetectionMetricsValid:
    """The optional ``valid`` mask: void pixels and frames leave every value as if absent."""

    IMAGE_NAMES = ("image_precision", "image_recall", "image_f1")

    @staticmethod
    def _ctx(batch_idx: int = 0) -> Context:
        return Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=batch_idx)

    @staticmethod
    def _values(outputs) -> dict[str, float]:
        return {m.name: m.value for m in outputs["metrics"]}

    @staticmethod
    def _batch():
        """Three 4 x 4 frames: a clean one, an anomalous one, one whose pixels are all void.

        The void pixels sit where they would change a value: predicted anomalous on the clean
        frame, anomalous in the target of the anomalous frame, and the void frame predicts an
        anomaly its target lacks.
        """
        torch.manual_seed(0)
        decisions = torch.zeros(3, 4, 4, 1, dtype=torch.bool)
        targets = torch.zeros(3, 4, 4, 1, dtype=torch.bool)
        valid = torch.ones(3, 4, 4, 1, dtype=torch.bool)
        decisions[0, 0, 0] = True  # a false alarm on frame 0, made void
        valid[0, 0, 0] = False
        targets[1, :2, :2] = True
        decisions[1, :2, :3] = True
        targets[1, 3, 3] = True  # a missed pixel, made void
        valid[1, 3, 3] = False
        decisions[2] = True
        valid[2] = False
        logits = torch.randn(3, 4, 4, 1)
        return decisions, targets, logits, valid

    def _reference(self, decisions, targets, logits, valid) -> dict[str, float]:
        """Pixel values from the valid pixels alone, frame values from the frames that have
        one, with the void pixels cleared."""
        pixels = AnomalyDetectionMetrics().forward(
            decisions=decisions[valid].view(1, -1, 1, 1),
            targets=targets[valid].view(1, -1, 1, 1),
            logits=logits[valid].view(1, -1, 1, 1),
            context=self._ctx(),
        )
        keep = valid.flatten(1).any(dim=1)
        frames = AnomalyDetectionMetrics().forward(
            decisions=(decisions & valid)[keep],
            targets=(targets & valid)[keep],
            context=self._ctx(),
        )
        expected = {n: v for n, v in self._values(pixels).items() if n not in self.IMAGE_NAMES}
        expected.update({n: self._values(frames)[n] for n in self.IMAGE_NAMES})
        return expected

    def test_void_pixels_and_frames_leave_every_value_as_if_absent(self):
        decisions, targets, logits, valid = self._batch()
        out = AnomalyDetectionMetrics().forward(
            decisions=decisions, targets=targets, logits=logits, valid=valid, context=self._ctx()
        )
        expected = self._reference(decisions, targets, logits, valid)
        assert self._values(out) == pytest.approx(expected)
        # without valid the void pixels count: the values differ
        plain = AnomalyDetectionMetrics().forward(
            decisions=decisions, targets=targets, logits=logits, context=self._ctx()
        )
        assert self._values(plain)["precision"] != pytest.approx(expected["precision"])
        assert self._values(plain)["image_precision"] != pytest.approx(expected["image_precision"])

    def test_without_decisions_average_precision_takes_the_valid_pixels_only(self):
        decisions, targets, logits, valid = self._batch()
        out = AnomalyDetectionMetrics().forward(
            targets=targets, logits=logits, valid=valid, context=self._ctx()
        )
        expected = self._reference(decisions, targets, logits, valid)["average_precision"]
        assert self._values(out) == pytest.approx({"average_precision": expected})

    def test_valid_is_subsampled_like_the_targets(self):
        torch.manual_seed(1)
        decisions = torch.randint(0, 2, (2, 6, 6, 1)).bool()
        targets = torch.randint(0, 2, (2, 6, 6, 1)).bool()
        logits = torch.randn(2, 6, 6, 1)
        valid = torch.randint(0, 2, (2, 6, 6, 1)).bool()
        out = AnomalyDetectionMetrics(pixel_stride=2).forward(
            decisions=decisions, targets=targets, logits=logits, valid=valid, context=self._ctx()
        )

        def strided(x):
            return x[:, ::2, ::2]

        expected = self._reference(
            strided(decisions), strided(targets), strided(logits), strided(valid)
        )
        # the frame values come from the full-resolution masks
        keep = valid.flatten(1).any(dim=1)
        frames = AnomalyDetectionMetrics().forward(
            decisions=(decisions & valid)[keep],
            targets=(targets & valid)[keep],
            context=self._ctx(),
        )
        expected.update({n: self._values(frames)[n] for n in self.IMAGE_NAMES})
        assert self._values(out) == pytest.approx(expected)

    def test_valid_pixels_between_the_strided_samples_update_the_frame_metrics_only(self):
        """The full frame has a valid pixel, the stride-2 sample has none: the frame metrics
        count the frame and the pixel metrics and AP skip the batch instead of failing."""
        decisions = torch.ones(1, 4, 4, 1, dtype=torch.bool)
        targets = torch.ones(1, 4, 4, 1, dtype=torch.bool)
        valid = torch.zeros(1, 4, 4, 1, dtype=torch.bool)
        valid[0, 1, 1] = True  # rows and columns 0 and 2 are sampled
        node = AnomalyDetectionMetrics(pixel_stride=2)
        out = node.forward(
            decisions=decisions,
            targets=targets,
            logits=torch.randn(1, 4, 4, 1),
            valid=valid,
            context=self._ctx(),
        )
        assert set(self._values(out)) == set(self.IMAGE_NAMES)
        assert set(node.pooled_metrics()) == set(self.IMAGE_NAMES)

    def test_a_batch_of_void_pixels_only_adds_nothing(self):
        decisions, targets, logits, valid = self._batch()
        node = AnomalyDetectionMetrics()
        node.forward(decisions=decisions, targets=targets, logits=logits, context=self._ctx())
        before = {n: float(m.compute()) for n, m in node.pooled_metrics().items()}

        out = node.forward(
            decisions=decisions,
            targets=targets,
            logits=logits,
            valid=torch.zeros_like(valid),
            context=self._ctx(batch_idx=1),
        )

        assert out["metrics"] == []
        assert {n: float(m.compute()) for n, m in node.pooled_metrics().items()} == before

    def test_an_epoch_of_void_pixels_only_lists_nothing(self):
        """Its first batch starts the epoch over although it counts nothing, so a node the
        trainer does not log hands on no counts of the epoch before."""
        decisions, targets, logits, valid = self._batch()
        inputs = {"decisions": decisions, "targets": targets, "logits": logits}
        node = AnomalyDetectionMetrics()
        node.forward(**inputs, valid=valid, context=self._ctx())
        assert set(node.pooled_metrics()) == AnomalyDetectionMetrics.POOLED_METRIC_NAMES

        epoch_1 = Context(stage=ExecutionStage.VAL, epoch=1, batch_idx=0)
        out = node.forward(**inputs, valid=torch.zeros_like(valid), context=epoch_1)

        assert out["metrics"] == []
        assert node.pooled_metrics() == {}
        objects = [getattr(node, n) for n in vars(node)["_modules"] if n.endswith("_metric")]
        assert len(objects) == 8 and all(m.update_count == 0 for m in objects)

    def test_valid_in_a_run_with_more_than_one_process_raises(self, monkeypatch):
        """``average_precision``'s ``compute()`` is a collective, and with ``valid`` a process
        whose sample holds no valid pixel skips it, so the node stops before it counts."""
        import torch.distributed as dist

        decisions, targets, logits, valid = self._batch()
        inputs = {"decisions": decisions, "targets": targets, "logits": logits}
        expected = self._reference(decisions, targets, logits, valid)
        del expected["average_precision"]
        node = AnomalyDetectionMetrics()
        monkeypatch.setattr(dist, "is_available", lambda: True)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
        with pytest.raises(RuntimeError, match="valid in one process only, but this run has 2"):
            node.forward(**inputs, valid=valid, context=self._ctx())
        # a batch of void pixels only is refused too, before it could be skipped
        with pytest.raises(RuntimeError, match="valid in one process only"):
            node.forward(**inputs, valid=torch.zeros_like(valid), context=self._ctx())
        # without logits there is no average precision, and the node still refuses: which
        # metrics a process updates and logs would depend on its own valid pixels
        with pytest.raises(RuntimeError, match="depend on its own valid pixels"):
            node.forward(decisions=decisions, targets=targets, valid=valid, context=self._ctx())
        assert node.pooled_metrics() == {}
        # without valid nothing is skipped, so several processes may run the node (no logits:
        # with no real process group the AP compute() could not sync)
        AnomalyDetectionMetrics().forward(decisions=decisions, targets=targets, context=self._ctx())

        # A process group of one process, as with a DDP strategy on one device, is fine.
        monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
        out = node.forward(decisions=decisions, targets=targets, valid=valid, context=self._ctx())
        assert self._values(out) == pytest.approx(expected)

    @pytest.mark.parametrize("deterministic", [False, True])
    def test_without_valid_an_empty_batch_still_updates_average_precision(
        self, monkeypatch, deterministic
    ):
        """Without ``valid`` nothing is skipped: every process of a distributed run makes the
        same average_precision ``compute()``, a collective, as on a batch with pixels. An empty
        batch is one update, also on the chunked path, so torchmetrics drops its cached value
        and the ``compute()`` syncs again."""
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: deterministic)
        node = AnomalyDetectionMetrics()
        node.forward(
            targets=torch.ones(1, 4, 4, 1, dtype=torch.bool),
            logits=torch.zeros(1, 4, 4, 1),
            context=self._ctx(),
        )
        out = node.forward(
            targets=torch.zeros(0, 4, 4, 1, dtype=torch.bool),
            logits=torch.zeros(0, 4, 4, 1),
            context=self._ctx(batch_idx=1),
        )
        assert [m.name for m in out["metrics"]] == ["average_precision"]
        assert node.average_precision_metric.update_count == 2

    def test_deterministic_mode_feeds_average_precision_in_chunks(self, monkeypatch):
        """In deterministic mode torchmetrics counts a batch of at most 50,000 pixels with a
        [pixels * T, 4 * T] table; the node feeds it in chunks, and the value stays the same."""
        torch.manual_seed(2)
        targets = torch.rand(1, 64, 64, 1) < 0.3
        logits = torch.randn(1, 64, 64, 1)
        valid = torch.ones(1, 64, 64, 1, dtype=torch.bool)
        valid[0, :8] = False  # 3584 valid pixels
        n_valid, thresholds = int(valid.sum()), 50
        reference = AnomalyDetectionMetrics(ap_thresholds=thresholds).forward(
            targets=targets, logits=logits, valid=valid, context=self._ctx()
        )

        node = AnomalyDetectionMetrics(ap_thresholds=thresholds)
        sizes: list[int] = []
        update = node.average_precision_metric.update

        def spy(preds, target):
            sizes.append(preds.numel())
            update(preds, target)

        monkeypatch.setattr(node.average_precision_metric, "update", spy)
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        out = node.forward(targets=targets, logits=logits, valid=valid, context=self._ctx())

        step = 2**24 // (thresholds * 4 * thresholds)
        assert sum(sizes) == n_valid and len(sizes) > 1 and max(sizes) <= step
        assert self._values(out) == pytest.approx(self._values(reference))

    def test_with_valid_two_batches_pool_like_one(self):
        decisions, targets, logits, valid = self._batch()
        inputs = {"decisions": decisions, "targets": targets, "logits": logits, "valid": valid}
        whole = AnomalyDetectionMetrics().forward(**inputs, context=self._ctx())

        node = AnomalyDetectionMetrics()
        node.forward(**{n: t[:1] for n, t in inputs.items()}, context=self._ctx())
        out = node.forward(**{n: t[1:] for n, t in inputs.items()}, context=self._ctx(1))

        assert self._values(out) == pytest.approx(self._values(whole))

    def test_the_cutoff_warning_counts_the_valid_pixels(self, monkeypatch):
        """With valid the warning compares the valid pixels of the sample with those of the
        full frame, the counts torchmetrics sees, not every pixel of the grid."""
        import cuvis_ai.node.metrics as metrics_module

        counts: list[tuple[int, int]] = []
        monkeypatch.setattr(
            metrics_module,
            "warn_below_vectorized_cutoff",
            lambda name, n_sub, n_full, state: counts.append((n_sub, n_full)),
        )
        decisions = torch.zeros(1, 4, 4, 1, dtype=torch.bool)
        targets = torch.zeros(1, 4, 4, 1, dtype=torch.bool)
        valid = torch.zeros(1, 4, 4, 1, dtype=torch.bool)
        valid[0, :2] = True  # 8 valid pixels; rows 0 and 2 are sampled, so 2 of them
        for mask in (valid, None):
            AnomalyDetectionMetrics(pixel_stride=2).forward(
                decisions=decisions, targets=targets, valid=mask, context=self._ctx()
            )

        assert counts == [(2, 8), (4, 16)]

    def test_valid_is_an_optional_bool_input(self):
        spec = AnomalyDetectionMetrics.INPUT_SPECS["valid"]
        assert spec.optional is True and spec.dtype == torch.bool
        assert spec.shape == (-1, -1, -1, 1)


class TestScoreStatisticsMetric:
    """Tests for ScoreStatisticsMetric."""

    def test_initialization(self):
        """Test ScoreStatisticsMetric initialization."""
        metric_node = ScoreStatisticsMetric()
        assert isinstance(metric_node, Node)

    def test_compute_metric(self):
        """Test score statistics computation."""
        metric_node = ScoreStatisticsMetric()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        # Create dummy scores with known distribution
        scores = torch.randn(2, 10, 10)

        # Compute metrics using forward()
        outputs = metric_node.forward(scores=scores, context=context)

        # Check metrics list
        metrics_list = outputs["metrics"]
        assert isinstance(metrics_list, list)

        # Convert to dict for easier checking
        metrics = {m.name: m.value for m in metrics_list}

        # Check all expected metrics exist
        expected_metrics = [
            "scores/mean",
            "scores/std",
            "scores/min",
            "scores/max",
            "scores/median",
            "scores/q25",
            "scores/q75",
            "scores/q95",
            "scores/q99",
        ]

        for metric_name in expected_metrics:
            assert metric_name in metrics
            assert isinstance(metrics[metric_name], float)

    def test_quantiles_ordered(self):
        """Test that quantiles are in ascending order."""
        metric_node = ScoreStatisticsMetric()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        scores = torch.randn(2, 10, 10)
        outputs = metric_node.forward(scores=scores, context=context)

        metrics = {m.name: m.value for m in outputs["metrics"]}

        # Quantiles should be ordered
        assert metrics["scores/min"] <= metrics["scores/q25"]
        assert metrics["scores/q25"] <= metrics["scores/median"]
        assert metrics["scores/median"] <= metrics["scores/q75"]
        assert metrics["scores/q75"] <= metrics["scores/q95"]
        assert metrics["scores/q95"] <= metrics["scores/q99"]
        assert metrics["scores/q99"] <= metrics["scores/max"]

    def test_known_distribution(self):
        """Test with known distribution."""
        metric_node = ScoreStatisticsMetric()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        # Create uniform distribution from 0 to 1
        scores = torch.rand(10, 100, 100)  # Large sample for stable statistics
        outputs = metric_node.forward(scores=scores, context=context)

        metrics = {m.name: m.value for m in outputs["metrics"]}

        # Mean should be close to 0.5
        assert 0.4 < metrics["scores/mean"] < 0.6

        # Min should be close to 0
        assert 0.0 <= metrics["scores/min"] < 0.1

        # Max should be close to 1
        assert 0.9 < metrics["scores/max"] <= 1.0


class TestComponentOrthogonalityMetric:
    """Tests for ComponentOrthogonalityMetric."""

    def test_initialization(self):
        """Test ComponentOrthogonalityMetric initialization."""
        metric_node = ComponentOrthogonalityMetric()
        assert isinstance(metric_node, Node)

    def test_has_proper_execution_stages(self):
        """Test that ComponentOrthogonalityMetric has proper execution stages."""
        metric_node = ComponentOrthogonalityMetric()
        assert (
            ExecutionStage.VAL in metric_node.execution_stages
            or ExecutionStage.TEST in metric_node.execution_stages
        )

    def test_compute_metric(self, trainable_pca):
        """Test orthogonality metric computation."""
        metric_node = ComponentOrthogonalityMetric()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        # Get components from PCA
        components = trainable_pca._components

        # Compute metrics using forward()
        outputs = metric_node.forward(components=components, context=context)

        # Check metrics list
        metrics_list = outputs["metrics"]
        assert isinstance(metrics_list, list)

        # Convert to dict for easier checking
        metrics = {m.name: m.value for m in metrics_list}

        # Check all expected metrics exist
        assert "orthogonality_error" in metrics
        assert "avg_off_diagonal" in metrics
        assert "diagonal_mean" in metrics
        assert "diagonal_std" in metrics

        # All should be floats
        for value in metrics.values():
            assert isinstance(value, float)

    def test_orthogonal_components_low_error(self, trainable_pca):
        """Test that freshly initialized PCA has low orthogonality error."""
        metric_node = ComponentOrthogonalityMetric()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        components = trainable_pca._components
        outputs = metric_node.forward(components=components, context=context)

        metrics = {m.name: m.value for m in outputs["metrics"]}

        # SVD-initialized components should be nearly orthogonal
        assert metrics["orthogonality_error"] < 1e-4

        # Diagonal should be close to 1
        assert 0.99 < metrics["diagonal_mean"] < 1.01

        # Off-diagonal should be close to 0
        assert metrics["avg_off_diagonal"] < 0.01

    def test_degraded_orthogonality_detection(self, trainable_pca):
        """Test detection of degraded orthogonality."""
        import copy

        pca = copy.deepcopy(trainable_pca)
        metric_node = ComponentOrthogonalityMetric()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        # Degrade orthogonality by adding noise
        pca._components.data += 0.1 * torch.randn_like(pca._components)

        components = pca._components
        outputs = metric_node.forward(components=components, context=context)

        metrics = {m.name: m.value for m in outputs["metrics"]}

        # Error should be higher now
        assert metrics["orthogonality_error"] > 0.01


class TestAnomalyPixelStatisticsMetric:
    """Tests for AnomalyPixelStatisticsMetric."""

    def test_initialization(self):
        """Test AnomalyPixelStatisticsMetric initialization."""
        metric_node = AnomalyPixelStatisticsMetric()
        assert isinstance(metric_node, Node)

    def test_has_proper_execution_stages(self):
        """Test that AnomalyPixelStatisticsMetric has proper execution stages."""
        metric_node = AnomalyPixelStatisticsMetric()
        assert (
            ExecutionStage.VAL in metric_node.execution_stages
            or ExecutionStage.TEST in metric_node.execution_stages
        )

    def test_compute_metrics_basic(self):
        """Test anomaly pixel statistics computation with known values."""
        metric_node = AnomalyPixelStatisticsMetric()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        # Create a known tensor: 2 batches of 10x10 images with 1 channel
        # Total: 200 pixels
        # 50 anomalous pixels (25%)
        decisions = torch.zeros(2, 10, 10, 1, dtype=torch.bool)
        decisions[0, :5, :5, 0] = True  # 25 pixels
        decisions[1, :5, :5, 0] = True  # 25 pixels

        # Compute metrics using forward()
        outputs = metric_node.forward(decisions=decisions, context=context)

        # Check metrics list
        metrics_list = outputs["metrics"]
        assert isinstance(metrics_list, list)
        assert len(metrics_list) == 3

        # Convert to dict for easier checking
        metrics = {m.name: m.value for m in metrics_list}

        # Verify exact values
        assert metrics["anomaly/total_pixels"] == 200.0
        assert metrics["anomaly/anomalous_pixels"] == 50.0
        assert metrics["anomaly/anomaly_percentage"] == 25.0

    def test_all_anomalous(self):
        """Test 100% anomaly case."""
        metric_node = AnomalyPixelStatisticsMetric()
        context = Context(stage=ExecutionStage.TEST, epoch=5, batch_idx=10)

        # All pixels are anomalous
        decisions = torch.ones(1, 5, 5, 1, dtype=torch.bool)

        outputs = metric_node.forward(decisions=decisions, context=context)
        metrics = {m.name: m.value for m in outputs["metrics"]}

        assert metrics["anomaly/total_pixels"] == 25.0
        assert metrics["anomaly/anomalous_pixels"] == 25.0
        assert metrics["anomaly/anomaly_percentage"] == 100.0

    def test_no_anomalies(self):
        """Test 0% anomaly case."""
        metric_node = AnomalyPixelStatisticsMetric()
        context = Context(stage=ExecutionStage.TEST, epoch=2, batch_idx=5)

        # No pixels are anomalous
        decisions = torch.zeros(1, 8, 8, 1, dtype=torch.bool)

        outputs = metric_node.forward(decisions=decisions, context=context)
        metrics = {m.name: m.value for m in outputs["metrics"]}

        assert metrics["anomaly/total_pixels"] == 64.0
        assert metrics["anomaly/anomalous_pixels"] == 0.0
        assert metrics["anomaly/anomaly_percentage"] == 0.0

    def test_empty_tensor(self):
        """Test division-by-zero guard with empty tensor."""
        metric_node = AnomalyPixelStatisticsMetric()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        # Empty tensor (0 pixels)
        decisions = torch.zeros(0, 0, 0, 1, dtype=torch.bool)

        outputs = metric_node.forward(decisions=decisions, context=context)
        metrics = {m.name: m.value for m in outputs["metrics"]}

        assert metrics["anomaly/total_pixels"] == 0.0
        assert metrics["anomaly/anomalous_pixels"] == 0.0
        assert metrics["anomaly/anomaly_percentage"] == 0.0  # Division-by-zero guard

    def test_decisions_input_is_optional(self):
        """decisions is declared optional so an uncalibrated decider upstream doesn't break it."""
        assert AnomalyPixelStatisticsMetric.INPUT_SPECS["decisions"].optional is True

    def test_without_decisions_emits_nothing(self):
        """Without decisions the node emits no metrics and must not fail."""
        metric_node = AnomalyPixelStatisticsMetric()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        outputs = metric_node.forward(context=context)

        assert outputs == {"metrics": []}


class TestMetricNodeProtocol:
    """Tests for metric node protocol compliance."""

    def test_all_metrics_are_nodes(self):
        """Test that all metric classes inherit from Node."""
        metric_classes = [
            ExplainedVarianceMetric,
            AnomalyDetectionMetrics,
            ScoreStatisticsMetric,
            ComponentOrthogonalityMetric,
            AnomalyPixelStatisticsMetric,
        ]

        for metric_class in metric_classes:
            assert issubclass(metric_class, Node)

    def test_all_metrics_have_forward(self):
        """Test that all metrics implement forward."""
        metric_classes = [
            ExplainedVarianceMetric(),
            AnomalyDetectionMetrics(),
            ScoreStatisticsMetric(),
            ComponentOrthogonalityMetric(),
            AnomalyPixelStatisticsMetric(),
        ]

        for metric_node in metric_classes:
            assert hasattr(metric_node, "forward")
            assert callable(metric_node.forward)
            assert "metrics" in metric_node.OUTPUT_SPECS
            assert (
                ExecutionStage.VAL in metric_node.execution_stages
                or ExecutionStage.TEST in metric_node.execution_stages
            )

    def test_metrics_return_list(self):
        """Test that all metrics return list of Metric objects."""
        # This is tested implicitly in other tests, but good to be explicit
        metric_node = ScoreStatisticsMetric()
        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)
        scores = torch.randn(2, 10, 10)

        outputs = metric_node.forward(scores=scores, context=context)

        assert "metrics" in outputs
        assert isinstance(outputs["metrics"], list)


class TestMetricIntegration:
    """Integration tests for metrics."""

    def test_multiple_metrics_together(self, trainable_pca):
        """Test using multiple metrics together."""
        # PCA metrics
        pca_variance = ExplainedVarianceMetric()
        pca_orthog = ComponentOrthogonalityMetric()

        context = Context(stage=ExecutionStage.VAL, epoch=0, batch_idx=0)

        # Get data for metrics
        explained_variance_ratio = (
            trainable_pca._explained_variance / trainable_pca._explained_variance.sum()
        )
        components = trainable_pca._components

        # Compute metrics using forward()
        variance_outputs = pca_variance.forward(
            explained_variance_ratio=explained_variance_ratio, context=context
        )
        orthog_outputs = pca_orthog.forward(components=components, context=context)

        variance_metrics_list = variance_outputs["metrics"]
        orthog_metrics_list = orthog_outputs["metrics"]

        # Both should produce metrics
        assert len(variance_metrics_list) > 0
        assert len(orthog_metrics_list) > 0

        # Convert to dicts and check for no key collisions
        variance_metrics = {m.name: m.value for m in variance_metrics_list}
        orthog_metrics = {m.name: m.value for m in orthog_metrics_list}

        all_keys = set(variance_metrics.keys()) | set(orthog_metrics.keys())
        assert len(all_keys) == len(variance_metrics) + len(orthog_metrics)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
