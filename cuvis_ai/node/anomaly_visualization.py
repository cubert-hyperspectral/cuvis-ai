"""Anomaly detection visualization sink nodes for monitoring training progress."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Any

import matplotlib

# Default to a non-interactive backend for tests/scripts. Skip in Jupyter
# kernels (`ipykernel` already loaded) so `%matplotlib inline` survives.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from cuvis_ai_schemas.enums import ArtifactType, ExecutionStage, NodeCategory, NodeTag
from cuvis_ai_schemas.execution import Artifact, Context
from cuvis_ai_schemas.pipeline import PortSpec
from loguru import logger
from PIL import Image, ImageDraw, ImageFont
from torchmetrics.functional.classification import binary_average_precision

from cuvis_ai.node._checks import require_finite, require_int
from cuvis_ai.utils.torch_draw import (
    draw_box,
    draw_downward_triangle,
    draw_sparkline,
    draw_text,
    id_to_color,
    overlay_instances,
)
from cuvis_ai.utils.vis_helpers import (
    create_mask_overlay,
    fig_to_array,
    tensor_to_numpy,
)
from cuvis_ai_core.node import Node


class ImageArtifactVizBase(Node):
    """Base class for visualization nodes that produce image artifacts."""

    _category = NodeCategory.VISUALIZER
    _tags = frozenset({NodeTag.IMAGE, NodeTag.ANOMALY, NodeTag.TRAINING, NodeTag.EVALUATION})

    OUTPUT_SPECS = {
        "artifacts": PortSpec(
            dtype=list,
            shape=(),
            description="List of Artifact objects for TensorBoard",
        )
    }

    # Artifact producers exist for the TensorBoard sink and, like it, run in the training
    # stages only; inference pipelines prune them.
    EXECUTION_STAGES = {ExecutionStage.TRAIN, ExecutionStage.VAL, ExecutionStage.TEST}

    # log_every_n_batches: enforced by `require_int` below; it is the modulus in
    # `_should_log`.
    HPARAM_SPECS = {"log_every_n_batches": {"min": 1}}

    def __init__(
        self,
        max_samples: int = 4,
        log_every_n_batches: int = 1,
        **kwargs,
    ) -> None:
        self.max_samples = max_samples
        self.log_every_n_batches = require_int("log_every_n_batches", log_every_n_batches, 1)
        self._batch_counter = 0
        # Passed on so the saved hyperparameters hold them and a rebuilt node logs as often.
        super().__init__(
            max_samples=max_samples, log_every_n_batches=self.log_every_n_batches, **kwargs
        )

    def _should_log(self) -> bool:
        """Increment batch counter and return True if this batch should be logged."""
        self._batch_counter += 1
        return (self._batch_counter - 1) % self.log_every_n_batches == 0

    @staticmethod
    def _normalize_image(img: np.ndarray) -> np.ndarray:
        """Normalize image to [0, 1] range."""
        img_min, img_max = img.min(), img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        else:
            img = np.zeros_like(img)
        return np.clip(img, 0.0, 1.0).astype(np.float32)


def _label_axes(ax: Any) -> None:
    """Label an image panel's axes as pixel width and height."""
    ax.set_xlabel("Width")
    ax.set_ylabel("Height")


def _confusion_overlay(pred: np.ndarray, gt: np.ndarray | None) -> np.ndarray:
    """RGBA overlay of a prediction: green TP, red FP, yellow FN against ``gt``; cyan alone."""
    overlay = np.zeros((*pred.shape, 4))
    if gt is not None:
        overlay[np.logical_and(pred, gt)] = [0, 1, 0, 0.6]  # Green
        overlay[np.logical_and(pred, ~gt)] = [1, 0, 0, 0.6]  # Red
        overlay[np.logical_and(~pred, gt)] = [1, 1, 0, 0.6]  # Yellow
    else:
        overlay[pred] = [0, 1, 1, 0.6]  # Cyan for prediction-only
    return overlay


def _per_image_average_precision(
    scores: torch.Tensor, mask: torch.Tensor, index: int
) -> float | None:
    """One image's average precision from sigmoid scores and its mask, ``None`` on a size mismatch."""
    probs = torch.sigmoid(scores[index, ..., 0]).flatten()
    target = mask[index, ..., 0].flatten().to(dtype=torch.long)
    if probs.numel() != target.numel():
        return None
    return binary_average_precision(probs, target).item()


def _overlay_object_ids(mask_t: torch.Tensor, object_ids: torch.Tensor | None) -> list[int]:
    """Ids to draw: the requested ones present in the mask, in request order, else every id present.

    Background (0) is never drawn, even when a tracker lists it.
    """
    present_ids_t = torch.unique(mask_t)
    present_ids_t = present_ids_t[present_ids_t > 0]
    if object_ids is None:
        return [int(v) for v in present_ids_t.tolist()]
    filtered_ids = object_ids[0].to(mask_t.device)
    filtered_ids = filtered_ids[filtered_ids > 0]
    if present_ids_t.numel() > 0:
        filtered_ids = filtered_ids[torch.isin(filtered_ids, present_ids_t)]
    else:
        filtered_ids = filtered_ids[:0]
    return list(dict.fromkeys(int(v) for v in filtered_ids.tolist()))


class AnomalyMask(Node):
    """Visualize anomaly detection with GT and predicted masks.

    Creates side-by-side visualizations showing ground truth masks, predicted masks,
    and overlay comparisons on hyperspectral cube images. The overlay shows:

    - Green: True Positives (correct anomaly detection)
    - Red: False Positives (false alarms)
    - Yellow: False Negatives (missed anomalies)

    Also displays IoU and other metrics. Returns a list of Artifact objects for
    logging to monitoring systems.

    Runs during validation and test, where the TensorBoard sink consumes the artifacts;
    inference pipelines skip it (``Predictor.predict(stage=ExecutionStage.TEST)`` runs it
    over a labeled split).

    Parameters
    ----------
    channel : int
        Channel index to use for cube visualization (required)
    up_to : int, optional
        Maximum number of images to visualize. If None, visualizes all (default: None)

    Examples
    --------
    >>> decider = BinaryDecider(threshold=0.2)
    >>> viz_mask = AnomalyMask(channel=30, up_to=5)
    >>> tensorboard_node = TensorBoardMonitorNode(output_dir="./runs")
    >>> graph.connect(
    ...     (logit_head.logits, decider.data),
    ...     (decider.decisions, viz_mask.decisions),
    ...     (data_node.mask, viz_mask.mask),
    ...     (data_node.cube, viz_mask.cube),
    ...     (viz_mask.artifacts, tensorboard_node.artifacts),
    ... )
    """

    _category = NodeCategory.VISUALIZER
    _tags = frozenset({NodeTag.MASK, NodeTag.ANOMALY, NodeTag.EVALUATION})
    EXECUTION_STAGES = {ExecutionStage.VAL, ExecutionStage.TEST}

    INPUT_SPECS = {
        "decisions": PortSpec(
            dtype=torch.bool,
            shape=(-1, -1, -1, 1),
            description="Binary anomaly decisions [B, H, W, 1]. Absent while an "
            "uncalibrated decider withholds them outside inference: the panel then "
            "draws the score heatmap and the ground truth and omits the mask overlay.",
            optional=True,
        ),
        "mask": PortSpec(
            dtype=torch.bool,
            shape=(-1, -1, -1, 1),
            description="Ground truth anomaly mask [B, H, W, 1] (optional)",
            optional=True,
        ),
        "cube": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Original cube [B, H, W, C] for visualization",
        ),
        "scores": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 1),
            description="Optional anomaly logits/scores [B, H, W, 1]",
            optional=True,
        ),
    }

    OUTPUT_SPECS = {
        "artifacts": PortSpec(
            dtype=list,
            shape=(),
            description="List of Artifact objects with heatmap visualizations",
        )
    }

    def __init__(self, channel: int, up_to: int | None = None, **kwargs) -> None:
        self.channel = channel
        self.up_to = up_to
        super().__init__(channel=channel, up_to=up_to, **kwargs)

    def forward(
        self,
        cube: torch.Tensor,
        context: Context,
        decisions: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        scores: torch.Tensor | None = None,
    ) -> dict:
        """Create anomaly mask visualizations with GT/pred comparison.

        Parameters
        ----------
        cube : torch.Tensor
            Original cube [B, H, W, C] for visualization
        context : Context
            Execution context with stage, epoch, batch_idx
        decisions : torch.Tensor | None
            Binary anomaly decisions [B, H, W, 1]. ``None`` while an uncalibrated
            decider upstream withholds them outside inference; the panel then draws
            the score heatmap (when ``scores`` is given, else the raw cube channel)
            and the ground truth, and omits the mask overlay and prediction panels.
        mask : torch.Tensor | None
            Ground truth anomaly mask [B, H, W, 1] (optional)
        scores : torch.Tensor | None
            Anomaly logits [B, H, W, 1]; with a ground-truth mask, the
            per-image average precision joins the overlay title

        Returns
        -------
        dict
            Dictionary with "artifacts" key containing list of Artifact objects
        """
        # Extract context information
        stage = context.stage.value
        epoch = context.epoch
        batch_idx = context.batch_idx

        cube_np = cube.detach().cpu().numpy()  # [B, H, W, C]

        if decisions is None:
            return {
                "artifacts": self._forward_without_decisions(
                    cube_np,
                    context,
                    mask=mask,
                    scores=scores,
                    stage=stage,
                    epoch=epoch,
                    batch_idx=batch_idx,
                )
            }

        # Use decisions directly (already binary)
        pred_mask = decisions.float()

        # Convert to numpy and squeeze channel dimension
        pred_mask_np = pred_mask.detach().cpu().numpy().squeeze(-1)  # [B, H, W]

        # Determine if we should use ground truth
        # Skip GT comparison if: mask not provided, inference stage, or mask is all zeros
        use_gt = (
            mask is not None and context.stage != ExecutionStage.INFERENCE and mask.any().item()
        )

        # Process ground truth mask if available
        gt_mask_np = None
        batch_iou = None
        if use_gt:
            gt_mask_np = mask.detach().cpu().numpy().squeeze(-1)  # [B, H, W]

            # Add binary mask assertion
            unique_values = np.unique(gt_mask_np)
            if not np.all(np.isin(unique_values, [0, 1, True, False])):
                raise ValueError(
                    f"AnomalyMask expects binary masks with only values {{0, 1}}. "
                    f"Found unique values: {unique_values}. "
                    f"Ensure LentilsAnomolyDataNode is configured with anomaly_class_ids "
                    f"to convert multi-class masks to binary."
                )

            # Compute batch-level IoU (matches AnomalyDetectionMetrics computation)
            batch_gt = gt_mask_np > 0.5  # [B, H, W] bool
            batch_pred = pred_mask_np > 0.5  # [B, H, W] bool
            batch_tp = np.logical_and(batch_pred, batch_gt).sum()
            batch_fp = np.logical_and(batch_pred, ~batch_gt).sum()
            batch_fn = np.logical_and(~batch_pred, batch_gt).sum()
            batch_iou = batch_tp / (batch_tp + batch_fp + batch_fn + 1e-8)

        # Determine how many images to visualize from this batch
        batch_size = pred_mask_np.shape[0]
        up_to_batch = batch_size if self.up_to is None else min(batch_size, self.up_to)

        # List to collect artifacts
        artifacts = []

        # Loop through each image in the batch up to the limit
        for i in range(up_to_batch):
            # Get predicted mask for this image
            pred = pred_mask_np[i] > 0.5  # [H, W] bool

            # Get cube channel for visualization
            cube_img = cube_np[i]  # [H, W, C]
            cube_channel = cube_img[:, :, self.channel]

            # Normalize cube channel to [0, 1] for display
            cube_norm = (cube_channel - cube_channel.min()) / (
                cube_channel.max() - cube_channel.min() + 1e-8
            )

            if use_gt:
                # Mode A: Full comparison with ground truth
                assert gt_mask_np is not None, "gt_mask_np should not be None when use_gt is True"
                gt = gt_mask_np[i] > 0.5  # [H, W] bool

                tp_count = np.logical_and(pred, gt).sum()
                fp_count = np.logical_and(pred, ~gt).sum()
                fn_count = np.logical_and(~pred, gt).sum()

                precision = tp_count / (tp_count + fp_count + 1e-8)
                recall = tp_count / (tp_count + fn_count + 1e-8)
                iou = tp_count / (tp_count + fp_count + fn_count + 1e-8)

                # Create figure with 3 subplots
                fig, axes = plt.subplots(1, 3, figsize=(18, 6))

                # Subplot 1: Ground truth mask
                axes[0].imshow(gt, cmap="gray", aspect="auto")
                axes[0].set_title("Ground Truth Mask")
                _label_axes(axes[0])

                # Subplot 2: Cube with TP/FP/FN overlay
                per_image_ap = (
                    _per_image_average_precision(scores, mask, i) if scores is not None else None
                )

                axes[1].imshow(cube_norm, cmap="gray", aspect="auto")

                overlay = _confusion_overlay(pred, gt)

                overlay_title = f"Overlay (Channel {self.channel}) - IoU: {iou:.3f}"
                if per_image_ap is not None:
                    overlay_title += f" | AP: {per_image_ap:.3f}"
                overlay_title += "\nGreen=TP, Red=FP, Yellow=FN"

                axes[1].imshow(overlay, aspect="auto")
                axes[1].set_title(overlay_title)
                _label_axes(axes[1])

                # Subplot 3: Predicted mask with metrics in title
                axes[2].imshow(pred, cmap="gray", aspect="auto")

                # Add metrics as title (smaller font)
                metrics_title = (
                    f"Predicted Mask\nIoU: {iou:.4f} | Prec: {precision:.4f} | Rec: {recall:.4f}"
                )
                if per_image_ap is not None:
                    metrics_title += f" | AP: {per_image_ap:.4f}"
                metrics_title += f"\nBatch IoU: {batch_iou:.4f} (all {batch_size} imgs) | Ch: {self.channel}/{cube_img.shape[2]}"
                axes[2].set_title(metrics_title, fontsize=9)
                _label_axes(axes[2])

                log_msg = f"Created anomaly mask artifact ({i + 1}/{up_to_batch}): IoU: {iou:.3f}"
            else:
                # Mode B: Prediction-only visualization (no ground truth)
                # Create figure with 2 subplots
                fig, axes = plt.subplots(1, 2, figsize=(12, 6))

                # Subplot 1: Cube with predicted overlay
                axes[0].imshow(cube_norm, cmap="gray", aspect="auto")

                overlay = _confusion_overlay(pred, None)

                axes[0].imshow(overlay, aspect="auto")
                axes[0].set_title(
                    f"Prediction Overlay (Channel {self.channel})\nCyan=Predicted Anomalies"
                )
                _label_axes(axes[0])

                # Subplot 2: Predicted mask
                axes[1].imshow(pred, cmap="gray", aspect="auto")
                axes[1].set_title("Predicted Mask")
                _label_axes(axes[1])

                # Add statistics as text
                pred_pixels = pred.sum()
                total_pixels = pred.size
                pred_ratio = pred_pixels / total_pixels

                stats_text = (
                    f"Prediction Stats:\n"
                    f"Anomaly pixels: {pred_pixels}\n"
                    f"Total pixels: {total_pixels}\n"
                    f"Anomaly ratio: {pred_ratio:.4f}\n"
                    f"\n"
                    f"Channel: {self.channel}/{cube_img.shape[2]}\n"
                    f"\n"
                    f"Mode: Inference/No GT"
                )

                fig.text(
                    0.98,
                    0.5,
                    stats_text,
                    ha="left",
                    va="center",
                    bbox={
                        "boxstyle": "round",
                        "facecolor": "lightblue",
                        "alpha": 0.5,
                    },
                    fontfamily="monospace",
                )

                log_msg = (
                    f"Created anomaly mask artifact ({i + 1}/{up_to_batch}): prediction-only mode"
                )

            # Add main title with epoch/batch info
            fig.suptitle(
                f"Anomaly Mask Visualization - {stage} E{epoch} B{batch_idx} Img{i}",
                fontsize=14,
                fontweight="bold",
            )

            plt.tight_layout()

            # Convert figure to numpy array (RGB format)
            img_array = fig_to_array(fig, dpi=150)

            # Create Artifact object
            artifact = Artifact(
                name=f"anomaly_mask_img{i:02d}",
                stage=context.stage,
                epoch=context.epoch,
                batch_idx=context.batch_idx,
                value=img_array,
                el_id=i,
                desc=f"Anomaly mask for {stage} epoch {epoch}, batch {batch_idx}, image {i}",
                type=ArtifactType.IMAGE,
            )
            artifacts.append(artifact)

            logger.info(log_msg)

            plt.close(fig)

        # Return artifacts
        return {"artifacts": artifacts}

    def _forward_without_decisions(
        self,
        cube_np: np.ndarray,
        context: Context,
        *,
        mask: torch.Tensor | None,
        scores: torch.Tensor | None,
        stage: str,
        epoch: int,
        batch_idx: int,
    ) -> list[Artifact]:
        """Draw the score heatmap and the ground truth, with no mask overlay.

        Used while an uncalibrated decider upstream withholds ``decisions`` outside
        inference: there is no prediction to compare against the ground truth, so the
        panel shows what is available instead of failing.
        """
        use_gt = (
            mask is not None and context.stage != ExecutionStage.INFERENCE and mask.any().item()
        )
        gt_mask_np = mask.detach().cpu().numpy().squeeze(-1) if use_gt else None
        scores_np = scores.detach().cpu().numpy().squeeze(-1) if scores is not None else None

        batch_size = cube_np.shape[0]
        up_to_batch = batch_size if self.up_to is None else min(batch_size, self.up_to)
        artifacts: list[Artifact] = []

        for i in range(up_to_batch):
            if scores_np is not None:
                heatmap_src = scores_np[i]
                heatmap_label = "Score Heatmap"
            else:
                cube_img = cube_np[i]
                heatmap_src = cube_img[:, :, self.channel]
                heatmap_label = f"Cube Channel {self.channel}"
            heatmap_norm = self._normalize_heatmap(heatmap_src)

            ncols = 2 if gt_mask_np is not None else 1
            fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 6))
            axes_list = axes if ncols > 1 else [axes]

            axes_list[0].imshow(heatmap_norm, cmap="inferno", aspect="auto")
            axes_list[0].set_title(heatmap_label)
            _label_axes(axes_list[0])

            if gt_mask_np is not None:
                axes_list[1].imshow(gt_mask_np[i] > 0.5, cmap="gray", aspect="auto")
                axes_list[1].set_title("Ground Truth Mask")
                _label_axes(axes_list[1])

            fig.suptitle(
                f"Anomaly Mask Visualization - {stage} E{epoch} B{batch_idx} Img{i}\n"
                "No decisions yet (thresholds not calibrated)",
                fontsize=14,
                fontweight="bold",
            )
            plt.tight_layout()
            img_array = fig_to_array(fig, dpi=150)

            artifacts.append(
                Artifact(
                    name=f"anomaly_mask_img{i:02d}",
                    stage=context.stage,
                    epoch=context.epoch,
                    batch_idx=context.batch_idx,
                    value=img_array,
                    el_id=i,
                    desc=f"Anomaly heatmap (no decisions yet) for {stage} epoch {epoch}, "
                    f"batch {batch_idx}, image {i}",
                    type=ArtifactType.IMAGE,
                )
            )
            logger.info(
                "Created anomaly mask artifact ({}/{}): no decisions yet", i + 1, up_to_batch
            )
            plt.close(fig)

        return artifacts

    @staticmethod
    def _normalize_heatmap(values: np.ndarray) -> np.ndarray:
        """Normalize a 2-D array to [0, 1] for display, flat input mapped to zeros."""
        v_min, v_max = float(values.min()), float(values.max())
        if v_max - v_min > 1e-9:
            return (values - v_min) / (v_max - v_min)
        return np.zeros_like(values)


class ScoreHeatmapVisualizer(Node):
    """Log LAD/RX score heatmaps as TensorBoard artifacts.

    Runs during validation and test (the TensorBoard sink is its consumer); inference
    pipelines skip it.
    """

    _category = NodeCategory.VISUALIZER
    _tags = frozenset({NodeTag.ANOMALY, NodeTag.RGB, NodeTag.EVALUATION})
    EXECUTION_STAGES = {ExecutionStage.VAL, ExecutionStage.TEST}

    INPUT_SPECS = {
        "scores": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 1),
            description="Anomaly scores [B, H, W, 1]",
        )
    }

    OUTPUT_SPECS = {
        "artifacts": PortSpec(
            dtype=list,
            shape=(),
            description="List of Artifact objects with score heatmaps",
        )
    }

    def __init__(
        self,
        normalize_scores: bool = True,
        cmap: str = "inferno",
        up_to: int | None = 5,
        **kwargs,
    ) -> None:
        # matplotlib refuses an unknown name only when the first heatmap is drawn. The
        # names differ between its versions, so the spec carries no choice list. None
        # (matplotlib's default colormap) and a colormap object pass through.
        if isinstance(cmap, str) and cmap not in matplotlib.colormaps:
            raise ValueError(f"cmap must name a matplotlib colormap, got {cmap!r}")
        self.normalize_scores = normalize_scores
        self.cmap = cmap
        self.up_to = up_to
        super().__init__(normalize_scores=normalize_scores, cmap=cmap, up_to=up_to, **kwargs)

    def forward(self, scores: torch.Tensor, context: Context) -> dict[str, list[Artifact]]:
        """Generate heatmap visualizations of anomaly scores.

        Creates color-mapped heatmaps of anomaly scores for visualization
        in TensorBoard. Optionally normalizes scores to [0, 1] range for
        consistent visualization across batches.

        Parameters
        ----------
        scores : Tensor
            Anomaly scores [B, H, W, 1] from detection nodes (e.g., RX, LAD).
        context : Context
            Execution context with stage, epoch, batch_idx information.

        Returns
        -------
        dict[str, list[Artifact]]
            Dictionary with "artifacts" key containing list of heatmap artifacts.
        """
        artifacts: list[Artifact] = []
        batch_limit = scores.shape[0] if self.up_to is None else min(scores.shape[0], self.up_to)

        for idx in range(batch_limit):
            score_map = scores[idx, ..., 0].detach().cpu().numpy()

            if self.normalize_scores:
                min_v = float(score_map.min())
                max_v = float(score_map.max())
                if max_v - min_v > 1e-9:
                    score_map = (score_map - min_v) / (max_v - min_v)
                else:
                    score_map = np.zeros_like(score_map)

            fig, ax = plt.subplots(1, 1, figsize=(4, 4))
            im = ax.imshow(score_map, cmap=self.cmap)
            ax.set_title(f"Score Heatmap #{idx}")
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            img_array = fig_to_array(fig, dpi=150)
            plt.close(fig)

            artifact = Artifact(
                name=f"score_heatmap_img{idx:02d}",
                value=img_array,
                el_id=idx,
                desc="Anomaly score heatmap",
                type=ArtifactType.IMAGE,
                stage=context.stage,
                epoch=context.epoch,
                batch_idx=context.batch_idx,
            )
            artifacts.append(artifact)

        return {"artifacts": artifacts}


class RGBAnomalyMask(Node):
    """Visualize anomaly detection with GT and predicted masks on RGB images.

    Similar to AnomalyMask but designed for RGB images (e.g., from band selectors).
    Creates side-by-side visualizations showing ground truth masks, predicted masks,
    and overlay comparisons on RGB images. The overlay shows:

    - Green: True Positives (correct anomaly detection)
    - Red: False Positives (false alarms)
    - Yellow: False Negatives (missed anomalies)

    Also displays IoU and other metrics. Returns a list of Artifact objects for
    logging to monitoring systems.

    Runs during validation and test, where the TensorBoard sink consumes the artifacts;
    inference pipelines skip it (``Predictor.predict(stage=ExecutionStage.TEST)`` runs it
    over a labeled split).

    Parameters
    ----------
    up_to : int, optional
        Maximum number of images to visualize. If None, visualizes all (default: None)

    Examples
    --------
    >>> decider = BinaryDecider(threshold=0.2)
    >>> viz_mask = RGBAnomalyMask(up_to=5)
    >>> tensorboard_node = TensorBoardMonitorNode(output_dir="./runs")
    >>> graph.connect(
    ...     (decider.decisions, viz_mask.decisions),
    ...     (data_node.mask, viz_mask.mask),
    ...     (band_selector.rgb_image, viz_mask.rgb_image),
    ...     (viz_mask.artifacts, tensorboard_node.artifacts),
    ... )
    """

    _category = NodeCategory.VISUALIZER
    _tags = frozenset({NodeTag.MASK, NodeTag.ANOMALY, NodeTag.RGB, NodeTag.EVALUATION})
    EXECUTION_STAGES = {ExecutionStage.VAL, ExecutionStage.TEST}

    INPUT_SPECS = {
        "decisions": PortSpec(
            dtype=torch.bool,
            shape=(-1, -1, -1, 1),
            description="Binary anomaly decisions [B, H, W, 1]. Absent while an "
            "uncalibrated decider withholds them outside inference: the panel then "
            "draws the score heatmap and the ground truth and omits the mask overlay.",
            optional=True,
        ),
        "mask": PortSpec(
            dtype=torch.bool,
            shape=(-1, -1, -1, 1),
            description="Ground truth anomaly mask [B, H, W, 1] (optional)",
            optional=True,
        ),
        "rgb_image": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 3),
            description="RGB image [B, H, W, 3] for visualization",
        ),
        "scores": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 1),
            description="Optional anomaly logits/scores [B, H, W, 1]",
            optional=True,
        ),
    }

    OUTPUT_SPECS = {
        "artifacts": PortSpec(
            dtype=list,
            shape=(),
            description="List of Artifact objects with RGB visualization artifacts",
        )
    }

    def __init__(self, up_to: int | None = None, **kwargs) -> None:
        """Initialize RGBAnomalyMask visualizer.

        Parameters
        ----------
        up_to : int | None, optional
            Maximum number of images to visualize. If None, visualizes all (default: None)
        """
        self.up_to = up_to
        super().__init__(up_to=up_to, **kwargs)

    def _compute_metrics(self, pred: np.ndarray, gt: np.ndarray) -> dict:
        """Compute IoU from boolean masks."""
        tp = np.logical_and(pred, gt).sum()
        fp = np.logical_and(pred, ~gt).sum()
        fn = np.logical_and(~pred, gt).sum()
        return {"iou": tp / (tp + fp + fn + 1e-8)}

    def _plot_with_gt(
        self,
        axes,
        rgb: np.ndarray,
        pred: np.ndarray,
        gt: np.ndarray,
        metrics: dict,
        per_image_ap: float | None,
    ) -> None:
        """Plot 3 subplots: RGB, GT mask, overlay with metrics."""
        axes[0].imshow(rgb, aspect="auto")
        axes[0].set_title("RGB Input")
        _label_axes(axes[0])

        axes[1].imshow(gt, cmap="gray", aspect="auto")
        axes[1].set_title("Ground Truth Mask")
        _label_axes(axes[1])

        overlay = _confusion_overlay(pred, gt)
        axes[2].imshow(rgb, aspect="auto")
        axes[2].imshow(overlay, aspect="auto")

        title = f"Overlay (RGB) - IoU: {metrics['iou']:.3f}"
        if per_image_ap is not None:
            title += f" | AP: {per_image_ap:.3f}"
        title += "\nGreen=TP, Red=FP, Yellow=FN"
        axes[2].set_title(title, fontsize=9)
        _label_axes(axes[2])

    def _plot_no_gt(self, axes, rgb: np.ndarray, pred: np.ndarray) -> None:
        """Plot 2 subplots: RGB, RGB with overlay; add stats box."""
        axes[0].imshow(rgb, aspect="auto")
        axes[0].set_title("RGB Input")
        _label_axes(axes[0])

        overlay = _confusion_overlay(pred, None)
        axes[1].imshow(rgb, aspect="auto")
        axes[1].imshow(overlay, aspect="auto")
        axes[1].set_title("Prediction Overlay (RGB)\nCyan=Predicted Anomalies")
        _label_axes(axes[1])

    def _forward_without_decisions(
        self,
        rgb_np: np.ndarray,
        context: Context,
        *,
        mask: torch.Tensor | None,
    ) -> list[Artifact]:
        """Draw the RGB input and the ground truth, with no mask overlay.

        Used while an uncalibrated decider upstream withholds ``decisions`` outside
        inference: there is no prediction to compare against the ground truth, so the
        panel shows what is available instead of failing.
        """
        use_gt = (
            mask is not None and context.stage != ExecutionStage.INFERENCE and mask.any().item()
        )
        gt_mask_np: np.ndarray | None = None
        if use_gt:
            assert mask is not None
            gt_mask_np = tensor_to_numpy(mask.squeeze(-1))  # [B, H, W]

        batch_size = rgb_np.shape[0]
        up_to_batch = min(batch_size, self.up_to or batch_size)
        artifacts: list[Artifact] = []

        for i in range(up_to_batch):
            rgb_img = rgb_np[i]
            ncols = 2 if gt_mask_np is not None else 1
            fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 6))
            axes_list = axes if ncols > 1 else [axes]

            axes_list[0].imshow(rgb_img, aspect="auto")
            axes_list[0].set_title("RGB Input")
            _label_axes(axes_list[0])

            if gt_mask_np is not None:
                axes_list[1].imshow(gt_mask_np[i] > 0.5, cmap="gray", aspect="auto")
                axes_list[1].set_title("Ground Truth Mask")
                _label_axes(axes_list[1])

            plt.tight_layout()
            img_array = fig_to_array(fig, dpi=150)
            plt.close(fig)

            artifacts.append(
                Artifact(
                    name=f"rgb_anomaly_mask_img{i:02d}",
                    value=img_array,
                    el_id=i,
                    desc=f"RGB anomaly mask ({i + 1}/{up_to_batch}): no decisions yet",
                    type=ArtifactType.IMAGE,
                    stage=context.stage,
                    epoch=context.epoch,
                    batch_idx=context.batch_idx,
                )
            )

        return artifacts

    def forward(
        self,
        rgb_image: torch.Tensor,
        decisions: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        context: Context | None = None,
        scores: torch.Tensor | None = None,
    ) -> dict:
        """Create anomaly mask visualizations with GT/pred comparison on RGB images.

        Parameters
        ----------
        rgb_image : torch.Tensor
            RGB image [B, H, W, 3] for visualization
        decisions : torch.Tensor | None
            Binary anomaly decisions [B, H, W, 1]. ``None`` while an uncalibrated
            decider upstream withholds them outside inference; the panel then draws
            the RGB input and the ground truth, and omits the mask overlay.
        mask : torch.Tensor | None
            Ground truth anomaly mask [B, H, W, 1] (optional)
        context : Context | None
            Execution context with stage, epoch, batch_idx
        scores : torch.Tensor | None
            Optional anomaly logits/scores [B, H, W, 1]

        Returns
        -------
        dict
            Dictionary with "artifacts" key containing list of Artifact objects
        """
        if context is None:
            raise ValueError("RGBAnomalyMask.forward() requires a Context object")

        # Normalize RGB to [0, 1]
        rgb_np: np.ndarray = tensor_to_numpy(rgb_image)  # [B, H, W, 3]
        if rgb_np.max() > 1.0:
            rgb_np = rgb_np / 255.0
        rgb_np = np.clip(rgb_np, 0.0, 1.0)

        if decisions is None:
            return {"artifacts": self._forward_without_decisions(rgb_np, context, mask=mask)}

        # Convert to numpy only at this point (keep on device until last moment)
        pred_mask_np: np.ndarray = tensor_to_numpy(decisions.float().squeeze(-1))  # [B, H, W]

        # Check if GT available and valid
        use_gt = (
            mask is not None and context.stage != ExecutionStage.INFERENCE and mask.any().item()
        )

        # Validate and convert GT if available
        gt_mask_np: np.ndarray | None = None
        if use_gt:
            assert mask is not None
            gt_mask_np = tensor_to_numpy(mask.squeeze(-1))  # [B, H, W]
            unique_values = np.unique(gt_mask_np)
            if not np.all(np.isin(unique_values, [0, 1, True, False])):
                raise ValueError(f"RGBAnomalyMask expects binary masks, found: {unique_values}")

        batch_size = pred_mask_np.shape[0]
        up_to_batch = min(batch_size, self.up_to or batch_size)
        artifacts = []

        # Loop through images and visualize
        for i in range(up_to_batch):
            pred = pred_mask_np[i] > 0.5
            rgb_img = rgb_np[i]
            gt = gt_mask_np[i] > 0.5 if gt_mask_np is not None else None

            # Compute metrics and AP if GT available
            metrics: dict | None = None
            per_image_ap: float | None = None
            if gt is not None:
                metrics = self._compute_metrics(pred, gt)
                if scores is not None and mask is not None:
                    per_image_ap = _per_image_average_precision(scores, mask, i)

            # Create figure and plot
            ncols = 3 if gt is not None else 2
            fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 6))

            if gt is not None and metrics is not None:
                self._plot_with_gt(axes, rgb_img, pred, gt, metrics, per_image_ap)
                log_msg = (
                    f"Created RGB anomaly mask ({i + 1}/{up_to_batch}): IoU={metrics['iou']:.3f}"
                )
            else:
                self._plot_no_gt(axes, rgb_img, pred)
                log_msg = f"Created RGB anomaly mask ({i + 1}/{up_to_batch}) (no GT)"

            plt.tight_layout()
            img_array = fig_to_array(fig, dpi=150)
            plt.close(fig)

            artifact = Artifact(
                name=f"rgb_anomaly_mask_img{i:02d}",
                value=img_array,
                el_id=i,
                desc=log_msg,
                type=ArtifactType.IMAGE,
                stage=context.stage,
                epoch=context.epoch,
                batch_idx=context.batch_idx,
            )
            artifacts.append(artifact)

        return {"artifacts": artifacts}


class ChannelSelectorFalseRGBViz(ImageArtifactVizBase):
    """Visualize false RGB output from channel selectors with optional mask overlay.

    Produces per-sample image artifacts:

    - ``false_rgb_sample_{b}``: Normalized false RGB image [H, W, 3]
    - ``mask_overlay_sample_{b}``: False RGB with red alpha-blend on foreground pixels (if mask provided)

    Parameters
    ----------
    mask_overlay_alpha : float, optional
        Alpha value for red mask overlay on foreground pixels (default: 0.4).
    max_samples : int, optional
        Maximum number of batch elements to visualize (default: 4).
    log_every_n_batches : int, optional
        Log every N-th batch (default: 1).
    """

    _category = NodeCategory.VISUALIZER
    _tags = frozenset({NodeTag.HYPERSPECTRAL, NodeTag.RGB, NodeTag.TRAINING, NodeTag.EVALUATION})

    INPUT_SPECS = {
        "rgb_output": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 3),
            description="False RGB output from channel selector [B, H, W, 3]",
        ),
        "mask": PortSpec(
            dtype=torch.int32,
            shape=(-1, -1, -1),
            description="Segmentation mask [B, H, W] where >0 is foreground",
            optional=True,
        ),
        "mesu_index": PortSpec(
            dtype=torch.int64,
            shape=(-1,),
            description="Measurement index per batch element [B] for artifact naming",
            optional=True,
        ),
    }

    def __init__(
        self,
        mask_overlay_alpha: float = 0.4,
        max_samples: int = 4,
        log_every_n_batches: int = 1,
        **kwargs,
    ) -> None:
        self.mask_overlay_alpha = mask_overlay_alpha
        super().__init__(
            max_samples=max_samples,
            log_every_n_batches=log_every_n_batches,
            mask_overlay_alpha=mask_overlay_alpha,
            **kwargs,
        )

    def forward(
        self,
        rgb_output: torch.Tensor,
        context: Context,
        mask: torch.Tensor | None = None,
        mesu_index: torch.Tensor | None = None,
    ) -> dict[str, list[Artifact]]:
        """Generate false RGB and mask overlay artifacts.

        Parameters
        ----------
        rgb_output : torch.Tensor
            False RGB tensor [B, H, W, 3].
        context : Context
            Execution context with stage, epoch, batch_idx.
        mask : torch.Tensor | None
            Optional segmentation mask [B, H, W].
        mesu_index : torch.Tensor | None
            Optional measurement indices [B] for frame-identified artifact naming.

        Returns
        -------
        dict[str, list[Artifact]]
            Dictionary with "artifacts" key containing image artifacts.
        """
        if not self._should_log():
            return {"artifacts": []}

        batch_size = min(rgb_output.shape[0], self.max_samples)
        artifacts = []

        for b in range(batch_size):
            # Use mesu_index for naming if available, otherwise fall back to batch index
            frame_id = f"mesu_{mesu_index[b].item()}" if mesu_index is not None else f"sample_{b}"

            # Normalized false RGB
            rgb_np = self._normalize_image(rgb_output[b].detach().cpu().numpy())

            artifact_rgb = Artifact(
                name=f"false_rgb_{frame_id}",
                value=rgb_np,
                el_id=b,
                desc=f"False RGB for {frame_id}",
                type=ArtifactType.IMAGE,
                stage=context.stage,
                epoch=context.epoch,
                batch_idx=context.batch_idx,
            )
            artifacts.append(artifact_rgb)

            # Mask overlay (if mask provided and has foreground)
            if mask is not None and mask[b].any():
                overlay = create_mask_overlay(
                    torch.from_numpy(rgb_np), mask[b].cpu(), alpha=self.mask_overlay_alpha
                ).numpy()
                artifact_overlay = Artifact(
                    name=f"mask_overlay_{frame_id}",
                    value=overlay,
                    el_id=b,
                    desc=f"False RGB with mask overlay for {frame_id}",
                    type=ArtifactType.IMAGE,
                    stage=context.stage,
                    epoch=context.epoch,
                    batch_idx=context.batch_idx,
                )
                artifacts.append(artifact_overlay)

        return {"artifacts": artifacts}


class MaskOverlayNode(Node):
    """Alpha-blend a coloured mask overlay onto RGB frames.

    Pure PyTorch processing node (no matplotlib, no gradients).  When *mask* is
    ``None`` or entirely zero the input RGB is passed through unchanged.

    Parameters
    ----------
    alpha : float, optional
        Blend factor for the overlay colour (default: 0.4).
    overlay_color : tuple[float, float, float], optional
        RGB overlay colour in [0, 1] (default: red ``(1, 0, 0)``).
    """

    _category = NodeCategory.VISUALIZER
    _tags = frozenset({NodeTag.ONNX, NodeTag.MASK, NodeTag.RGB})

    INPUT_SPECS = {
        "rgb_image": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 3),
            description="RGB frames [B, H, W, 3] in [0, 1]",
        ),
        "mask": PortSpec(
            dtype=torch.int32,
            shape=(-1, -1, -1),
            description="Segmentation mask [B, H, W] where >0 is foreground",
            optional=True,
        ),
    }

    OUTPUT_SPECS = {
        "rgb_with_overlay": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 3),
            description="RGB frames with mask overlay [B, H, W, 3] in [0, 1]",
        ),
    }

    # overlay_color: each channel is enforced by `_unit_rgb`.
    HPARAM_SPECS = {"overlay_color": {"min": 0.0, "max": 1.0}}

    def __init__(
        self,
        alpha: float = 0.4,
        overlay_color: Sequence[float] = (1.0, 0.0, 0.0),
        **kwargs,
    ) -> None:
        self.overlay_color = _unit_rgb("overlay_color", overlay_color)
        self.alpha = alpha
        super().__init__(alpha=alpha, overlay_color=self.overlay_color, **kwargs)

    @torch.no_grad()
    def forward(
        self,
        rgb_image: torch.Tensor,
        mask: torch.Tensor | None = None,
        **_,
    ) -> dict[str, torch.Tensor]:
        """Apply mask overlay to RGB frames."""
        if mask is None or not mask.any():
            return {"rgb_with_overlay": rgb_image}
        return {
            "rgb_with_overlay": create_mask_overlay(
                rgb_image, mask, alpha=self.alpha, color=self.overlay_color
            )
        }


def _unit_rgb(name: str, colour: Sequence[float]) -> tuple[float, float, float]:
    """Return ``colour`` as three floats in [0, 1], or raise naming the argument."""
    if len(colour) != 3:
        raise ValueError(f"{name} must contain exactly 3 channels (R, G, B), got {colour}")
    parsed = tuple(float(channel) for channel in colour)
    # Written as "not within" so a NaN channel, which fails every comparison, is refused too.
    if any(not 0.0 <= channel <= 1.0 for channel in parsed):
        raise ValueError(f"{name} channels must be within [0, 1], got {parsed}")
    return parsed  # type: ignore[return-value]


class DecisionOutcomeOverlay(Node):
    """Paint each pixel's detection outcome (hit, false alarm, miss) onto RGB frames.

    A pixel that is decided and annotated is a hit, decided and not annotated a false alarm,
    annotated and not decided a miss; the colour of its outcome is blended over the image
    with ``alpha``, and every other pixel keeps the image. Without ``targets`` every decided
    pixel counts as not annotated and gets the false-alarm colour. The output is an image
    tensor, so the frames can go on to ``ImageConcatenator`` or ``ToVideoNode``.

    Parameters
    ----------
    alpha : float, optional
        Blend factor of the outcome colours in [0, 1]; 1.0 paints them solid (default).
    hit_color, false_alarm_color, miss_color : tuple[float, float, float], optional
        RGB colours in [0, 1] (defaults: green, red, yellow, the colours of the confusion
        overlay the anomaly mask visualizers draw).
    """

    _category = NodeCategory.VISUALIZER
    _tags = frozenset({NodeTag.ONNX, NodeTag.ANOMALY, NodeTag.MASK, NodeTag.RGB})

    INPUT_SPECS = {
        "rgb_image": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 3),
            description="RGB frames [B, H, W, 3] in [0, 1]",
        ),
        "decisions": PortSpec(
            dtype=torch.bool,
            shape=(-1, -1, -1, 1),
            description="Binary decisions [B, H, W, 1]",
        ),
        "targets": PortSpec(
            dtype=torch.bool,
            shape=(-1, -1, -1, 1),
            description="Ground-truth mask [B, H, W, 1]; without it every decision is a false alarm",
            optional=True,
        ),
    }

    OUTPUT_SPECS = {
        "rgb_image": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 3),
            description="RGB frames [B, H, W, 3] in [0, 1] with the outcome colours blended in",
        ),
    }

    # alpha: enforced by `if not 0.0 <= float(alpha) <= 1.0: raise ValueError(...)` below.
    # The three colours: each channel is enforced by `_unit_rgb`.
    HPARAM_SPECS = {
        "alpha": {"min": 0.0, "max": 1.0},
        "hit_color": {"min": 0.0, "max": 1.0},
        "false_alarm_color": {"min": 0.0, "max": 1.0},
        "miss_color": {"min": 0.0, "max": 1.0},
    }

    def __init__(
        self,
        alpha: float = 1.0,
        hit_color: Sequence[float] = (0.0, 1.0, 0.0),
        false_alarm_color: Sequence[float] = (1.0, 0.0, 0.0),
        miss_color: Sequence[float] = (1.0, 1.0, 0.0),
        **kwargs: Any,
    ) -> None:
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError(f"alpha must be within [0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.hit_color = _unit_rgb("hit_color", hit_color)
        self.false_alarm_color = _unit_rgb("false_alarm_color", false_alarm_color)
        self.miss_color = _unit_rgb("miss_color", miss_color)
        super().__init__(
            alpha=self.alpha,
            hit_color=self.hit_color,
            false_alarm_color=self.false_alarm_color,
            miss_color=self.miss_color,
            **kwargs,
        )
        # Rows: hit, false alarm, miss. Not persistent: the hparams carry the colours.
        self.register_buffer(
            "_colours",
            torch.tensor(
                [self.hit_color, self.false_alarm_color, self.miss_color], dtype=torch.float32
            ),
            persistent=False,
        )

    @torch.no_grad()
    def forward(
        self,
        rgb_image: torch.Tensor,
        decisions: torch.Tensor,
        targets: torch.Tensor | None = None,
        **_: Any,
    ) -> dict[str, torch.Tensor]:
        """Blend the outcome colour of every hit, false alarm and miss into ``rgb_image``."""
        decided = decisions
        annotated = targets if targets is not None else torch.zeros_like(decisions)
        outcomes = (decided & annotated, decided & ~annotated, annotated & ~decided)
        out = rgb_image
        for row, outcome in enumerate(outcomes):
            weight = outcome.to(rgb_image.dtype) * self.alpha
            out = out * (1.0 - weight) + self._colours[row] * weight
        return {"rgb_image": out}


class TrackingOverlayNode(Node):
    """Alpha-blend per-object coloured masks onto RGB frames.

    Converts a SAM3-style label map (``mask``) into per-object binary masks and
    renders a coloured overlay with optional contour lines and object-ID labels
    using :func:`cuvis_ai.utils.torch_draw.overlay_instances`.

    Parameters
    ----------
    alpha : float
        Blend factor for the overlay colour (default 0.4).
    draw_contours : bool
        Draw contour outlines on mask edges (default True).
    draw_ids : bool
        Render numeric object-ID labels above each mask (default True).
    text_scale : int
        Integer scale of the object-ID label font (default 2). Use 1 for smaller ids
        on small frames with many objects.
    """

    _category = NodeCategory.VISUALIZER
    _tags = frozenset({NodeTag.TRACKING, NodeTag.BBOX, NodeTag.RGB})

    INPUT_SPECS = {
        "rgb_image": PortSpec(
            dtype=torch.float32,
            shape=(1, -1, -1, 3),
            description="Single RGB frame [1, H, W, 3] in [0, 1].",
        ),
        "mask": PortSpec(
            dtype=torch.int32,
            shape=(1, -1, -1),
            description="SAM3 label map [1, H, W]; pixel value = object ID, 0 = background.",
        ),
        "object_ids": PortSpec(
            dtype=torch.int64,
            shape=(1, -1),
            description="Active object IDs [1, N] for deterministic ordering. "
            "If absent, IDs are derived from unique non-zero mask values.",
            optional=True,
        ),
        "frame_id": PortSpec(
            dtype=torch.int64,
            shape=(1,),
            description="Frame / measurement index to render as text overlay.",
            optional=True,
        ),
    }

    OUTPUT_SPECS = {
        "rgb_with_overlay": PortSpec(
            dtype=torch.float32,
            shape=(1, -1, -1, 3),
            description="RGB frame with coloured mask overlays [1, H, W, 3] in [0, 1].",
        ),
    }

    # alpha: enforced by `require_finite` and `if alpha > 1.0` below.
    HPARAM_SPECS = {"alpha": {"min": 0.0, "max": 1.0}}

    def __init__(
        self,
        alpha: float = 0.4,
        draw_contours: bool = True,
        draw_ids: bool = True,
        text_scale: int = 2,
        **kwargs,
    ) -> None:
        # The blend refuses a factor outside [0, 1] on the first frame that holds a mask. A
        # boolean is no factor (`alpha: true` was 1.0).
        alpha = require_finite("alpha", alpha)
        if alpha > 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha = alpha
        self.draw_contours = bool(draw_contours)
        self.draw_ids = bool(draw_ids)
        self.text_scale = max(1, int(text_scale))
        super().__init__(
            alpha=alpha,
            draw_contours=draw_contours,
            draw_ids=draw_ids,
            text_scale=self.text_scale,
            **kwargs,
        )

    @torch.no_grad()
    def forward(
        self,
        rgb_image: torch.Tensor,
        mask: torch.Tensor,
        object_ids: torch.Tensor | None = None,
        frame_id: torch.Tensor | None = None,
        **_,
    ) -> dict[str, torch.Tensor]:
        """Render coloured per-object mask overlays onto *rgb_image*.

        Parameters
        ----------
        rgb_image : torch.Tensor
            Single RGB frame ``[1, H, W, 3]`` float32 in ``[0, 1]``.
        mask : torch.Tensor
            SAM3 label map ``[1, H, W]`` int32.
        object_ids : torch.Tensor or None
            Active object IDs ``[1, N]`` int64.  When provided, only these IDs
            are rendered and the ordering is preserved.  When absent, all
            non-zero unique values in *mask* are used.
        frame_id : torch.Tensor or None
            Frame / measurement index ``[1]`` int64.  When provided, the frame
            number is rendered in the top-left corner.

        Returns
        -------
        dict
            ``{"rgb_with_overlay": torch.Tensor [1, H, W, 3] float32 in [0, 1]}``
        """
        frame_u8 = (rgb_image[0].clamp(0.0, 1.0) * 255.0).to(torch.uint8)  # [H, W, 3]
        # Align mask/object-id tensors to the image device. Some upstream nodes can
        # emit CPU tensors even when the visualization path runs on CUDA.
        mask_t = mask[0].to(frame_u8.device)  # [H, W] int32
        ids = _overlay_object_ids(mask_t, object_ids)

        per_obj_masks: list[tuple[int, torch.Tensor]] = [(oid, mask_t == oid) for oid in ids]

        rendered = overlay_instances(
            frame_u8,
            per_obj_masks,
            alpha=self.alpha,
            draw_edges=self.draw_contours,
            draw_ids=self.draw_ids,
            text_scale=self.text_scale,
        )

        if frame_id is not None:
            fid = int(frame_id.reshape(-1)[0].item())
            draw_text(rendered, 8, 8, f"frame {fid}", (255, 255, 255), scale=2, bg=True)

        out = rendered.to(torch.float32) / 255.0  # [H, W, 3]
        return {"rgb_with_overlay": out.unsqueeze(0)}  # [1, H, W, 3]


class TrackingPointerOverlayNode(Node):
    """Draw downward triangle pointers for all tracked objects.

    The node is composable by design: it renders only the pointer markers on top
    of an incoming RGB frame and does not perform any mask tinting itself.
    Colours are derived from object IDs using the same palette as
    :class:`TrackingOverlayNode`. The node has no rendering knobs.
    """

    _category = NodeCategory.VISUALIZER
    _tags = frozenset({NodeTag.TRACKING, NodeTag.BBOX, NodeTag.RGB})

    INPUT_SPECS = {
        "rgb_image": PortSpec(
            dtype=torch.float32,
            shape=(1, -1, -1, 3),
            description="Single RGB frame [1, H, W, 3] in [0, 1].",
        ),
        "mask": PortSpec(
            dtype=torch.int32,
            shape=(1, -1, -1),
            description="SAM3 label map [1, H, W]; pixel value = object ID, 0 = background.",
        ),
        "object_ids": PortSpec(
            dtype=torch.int64,
            shape=(1, -1),
            description="Active object IDs [1, N] for deterministic ordering. "
            "If absent, IDs are derived from unique non-zero mask values.",
            optional=True,
        ),
        "frame_id": PortSpec(
            dtype=torch.int64,
            shape=(1,),
            description="Frame / measurement index to render as text overlay.",
            optional=True,
        ),
    }

    OUTPUT_SPECS = {
        "rgb_with_overlay": PortSpec(
            dtype=torch.float32,
            shape=(1, -1, -1, 3),
            description="RGB frame with pointer overlays [1, H, W, 3] in [0, 1].",
        ),
    }

    @torch.no_grad()
    def forward(
        self,
        rgb_image: torch.Tensor,
        mask: torch.Tensor,
        object_ids: torch.Tensor | None = None,
        frame_id: torch.Tensor | None = None,
        **_,
    ) -> dict[str, torch.Tensor]:
        """Render pointer overlays for all objects onto *rgb_image*."""
        frame_u8 = (rgb_image[0].clamp(0.0, 1.0) * 255.0).to(torch.uint8)
        mask_t = mask[0].to(frame_u8.device)
        if tuple(mask_t.shape) != tuple(frame_u8.shape[:2]):
            raise ValueError(
                f"Mask shape {tuple(mask_t.shape)} does not match image shape {tuple(frame_u8.shape[:2])}."
            )

        ids = _overlay_object_ids(mask_t, object_ids)

        rendered = frame_u8.clone()

        for oid in ids:
            fg = mask_t == oid
            if not torch.any(fg):
                continue

            ys, xs = torch.where(fg)
            x_min = int(xs.min().item())
            x_max = int(xs.max().item())
            y_min = int(ys.min().item())

            bbox_width = x_max - x_min + 1
            tri_width = max(12, min(48, int(round(bbox_width * 0.45))))
            tri_width = min(tri_width, max(1, int(rendered.shape[1]) - 1))
            tri_height = max(10, min(36, int(round(tri_width * 0.8))))
            tri_height = min(tri_height, max(1, int(rendered.shape[0]) - 1))
            gap = max(4, min(10, int(round(tri_height * 0.3))))

            centroid_x = int(torch.round(xs.to(torch.float32).mean()).item())
            half_width = max(1, (tri_width + 1) // 2)
            max_tip_x = max(half_width, int(rendered.shape[1]) - 1 - half_width)
            tip_x = max(half_width, min(centroid_x, max_tip_x))
            desired_tip_y = y_min - gap
            tip_y = max(tri_height, min(desired_tip_y, int(rendered.shape[0]) - 1))

            color_t = id_to_color(torch.tensor([oid], device=rendered.device, dtype=torch.int64))[0]
            color = tuple(int(channel) for channel in color_t.tolist())

            outline_thickness = 2 if tri_width >= 20 and tri_height >= 16 else 1
            draw_downward_triangle(
                rendered,
                tip_x=tip_x,
                tip_y=tip_y,
                width=tri_width,
                height=tri_height,
                color=color,
                outline_color=(0, 0, 0),
                outline_thickness=outline_thickness,
            )

        if frame_id is not None:
            fid = int(frame_id.reshape(-1)[0].item())
            draw_text(rendered, 8, 8, f"frame {fid}", (255, 255, 255), scale=2, bg=True)

        out = rendered.to(torch.float32) / 255.0
        return {"rgb_with_overlay": out.unsqueeze(0)}


def render_bboxes_overlay_torch(
    rgb_image: torch.Tensor,
    bboxes: torch.Tensor,
    category_ids: torch.Tensor,
    frame_id: torch.Tensor | None = None,
    line_thickness: int = 2,
    draw_labels: bool = False,
    spectral_signatures: torch.Tensor | None = None,
    sparkline_height: int = 24,
) -> torch.Tensor:
    """Render bbox edges on RGB frames using pure torch drawing primitives."""
    out = (rgb_image.clamp(0.0, 1.0) * 255.0).to(torch.uint8).clone()
    frame = out[0]  # [H, W, 3]

    num_boxes = int(bboxes.shape[1])
    if num_boxes == 0:
        return out.to(torch.float32) / 255.0

    classes = category_ids[0].to(torch.int64)
    colors = id_to_color(classes)
    n = min(num_boxes, int(colors.shape[0]))
    thickness = max(1, int(line_thickness))

    for i in range(n):
        x1, y1, x2, y2 = [int(v) for v in bboxes[0, i].round().tolist()]
        draw_box(frame, (x1, y1, x2, y2), colors[i], thickness=thickness)
        if draw_labels and int(classes[i].item()) >= 0:
            label = str(int(classes[i].item()))
            draw_text(frame, x1, max(0, y1 - 16), label, colors[i], scale=2, bg=True)

    # Draw spectral sparklines inside each bbox (bottom region)
    if spectral_signatures is not None:
        sigs = spectral_signatures[0]  # [N, C]
        sh = max(4, int(sparkline_height))
        n_sigs = min(n, int(sigs.shape[0]))
        for i in range(n_sigs):
            x1, y1, x2, y2 = [int(v) for v in bboxes[0, i].round().tolist()]
            bw = x2 - x1
            if bw < 4 or (y2 - y1) < sh + 4:
                continue
            spark_y = y2 - sh - thickness  # just inside the bottom edge
            draw_sparkline(
                frame,
                x1 + thickness,
                spark_y,
                bw - 2 * thickness,
                sh,
                sigs[i],
                colors[i],
            )

    if frame_id is not None:
        try:
            fid = int(frame_id.reshape(-1)[0].item())
            draw_text(frame, 8, 8, f"frame {fid}", (255, 255, 255), scale=2, bg=True)
        except Exception as exc:
            logger.debug("Failed to draw frame label on overlay: {}", exc)

    return out.to(torch.float32) / 255.0


class BBoxesOverlayNode(Node):
    """Torch-only bounding-box overlay renderer for YOLO-style detections."""

    _category = NodeCategory.VISUALIZER
    _tags = frozenset({NodeTag.BBOX, NodeTag.RGB})

    INPUT_SPECS = {
        "rgb_image": PortSpec(
            dtype=torch.float32,
            shape=(1, -1, -1, 3),
            description="RGB frame [1, H, W, 3] in [0, 1].",
        ),
        "bboxes": PortSpec(
            dtype=torch.float32,
            shape=(1, -1, 4),
            description="Bounding boxes [1, N, 4] in xyxy.",
        ),
        "category_ids": PortSpec(
            dtype=torch.int64,
            shape=(1, -1),
            description="Category IDs [1, N].",
        ),
        "frame_id": PortSpec(
            dtype=torch.int64,
            shape=(1,),
            description="Frame index [1].",
            optional=True,
        ),
        "confidences": PortSpec(
            dtype=torch.float32,
            shape=(1, -1),
            description="Optional confidences [1, N].",
            optional=True,
        ),
        "spectral_signatures": PortSpec(
            dtype=torch.float32,
            shape=(1, -1, -1),
            description="Per-bbox spectral signatures [1, N, C]. Optional.",
            optional=True,
        ),
    }

    OUTPUT_SPECS = {
        "rgb_with_overlay": PortSpec(
            dtype=torch.float32,
            shape=(1, -1, -1, 3),
            description="RGB frame with bbox overlays [1, H, W, 3] in [0, 1].",
        ),
    }

    def __init__(
        self,
        line_thickness: int = 2,
        draw_labels: bool = False,
        draw_sparklines: bool = False,
        sparkline_height: int = 24,
        hide_untracked: bool = False,
        **kwargs,
    ) -> None:
        self.line_thickness = int(line_thickness)
        self.draw_labels = bool(draw_labels)
        self.draw_sparklines = bool(draw_sparklines)
        self.sparkline_height = int(sparkline_height)
        self.hide_untracked = bool(hide_untracked)
        super().__init__(
            line_thickness=line_thickness,
            draw_labels=draw_labels,
            draw_sparklines=draw_sparklines,
            sparkline_height=sparkline_height,
            hide_untracked=hide_untracked,
            **kwargs,
        )

    @torch.no_grad()
    def forward(
        self,
        rgb_image: torch.Tensor,
        bboxes: torch.Tensor,
        category_ids: torch.Tensor,
        frame_id: torch.Tensor | None = None,
        confidences: torch.Tensor | None = None,  # noqa: ARG002
        spectral_signatures: torch.Tensor | None = None,
        **_,
    ) -> dict[str, torch.Tensor]:
        """Overlay bbox edges with deterministic per-class colors."""
        # Optionally filter out untracked detections (category_id / track_id < 0).
        if self.hide_untracked and category_ids.numel() > 0:
            mask = category_ids[0] >= 0  # [N]
            bboxes = bboxes[:, mask]
            category_ids = category_ids[:, mask]
            if spectral_signatures is not None:
                spectral_signatures = spectral_signatures[:, mask]

        sigs = spectral_signatures if self.draw_sparklines else None
        return {
            "rgb_with_overlay": render_bboxes_overlay_torch(
                rgb_image=rgb_image,
                bboxes=bboxes,
                category_ids=category_ids,
                frame_id=frame_id,
                line_thickness=self.line_thickness,
                draw_labels=self.draw_labels,
                spectral_signatures=sigs,
                sparkline_height=self.sparkline_height,
            )
        }


def _diverging_colormap(t: torch.Tensor) -> torch.Tensor:
    """Map values in [0, 1] to a blue-white-red diverging colormap.

    Pure-torch implementation (no matplotlib). Produces colours similar to
    ``RdBu_r``: 0 → blue, 0.5 → white, 1 → red.

    Parameters
    ----------
    t : Tensor
        Values in [0, 1], arbitrary shape.

    Returns
    -------
    Tensor
        RGB in [0, 1] with shape ``(*t.shape, 3)``.
    """
    t = t.clamp(0.0, 1.0).unsqueeze(-1)  # [..., 1]
    # Blue end, white midpoint, red end
    blue = t.new_tensor([0.23, 0.30, 0.75])
    white = t.new_tensor([1.0, 1.0, 1.0])
    red = t.new_tensor([0.75, 0.15, 0.15])
    # Piecewise linear interpolation
    low = torch.lerp(blue, white, (t * 2.0).clamp(0.0, 1.0))  # t in [0, 0.5]
    high = torch.lerp(white, red, (t * 2.0 - 1.0).clamp(0.0, 1.0))  # t in [0.5, 1]
    return torch.where(t < 0.5, low, high)


class ChannelWeightsViz(ImageArtifactVizBase):
    """Visualize channel mixer weights as a heatmap.

    Produces a ``[K, C]`` mixing matrix heatmap with output channels on the
    y-axis and input channels on the x-axis. Uses a diverging blue-white-red
    colormap centred at zero so positive/negative contributions are immediately
    visible.

    Implemented in pure PyTorch (no matplotlib) so it adds negligible overhead
    to the training loop.

    Parameters
    ----------
    max_samples : int, optional
        Ignored (weights are per-model, not per-sample). Kept for base class
        compatibility. Default: 1.
    log_every_n_batches : int, optional
        Log every N-th batch (default: 1).
    cell_height : int, optional
        Pixel height per matrix row (default: 60).
    cell_width : int, optional
        Pixel width per matrix column (default: 12).
    """

    _category = NodeCategory.VISUALIZER
    _tags = frozenset({NodeTag.HYPERSPECTRAL, NodeTag.RGB, NodeTag.TRAINING, NodeTag.EVALUATION})

    INPUT_SPECS = {
        "weights": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1),
            description="Mixing matrix weights [K, C]",
        ),
        "wavelengths": PortSpec(
            dtype=np.int32,
            shape=(-1,),
            description="Wavelengths [C] in nm",
            optional=True,
        ),
    }

    # max_samples is forwarded to ImageArtifactVizBase but never read by this class: the
    # weights are per model, not per sample, so there is nothing to subsample.
    HPARAM_EXCLUDE = ("max_samples",)

    def __init__(
        self,
        max_samples: int = 1,
        log_every_n_batches: int = 1,
        cell_height: int = 60,
        cell_width: int = 12,
        **kwargs,
    ) -> None:
        super().__init__(
            max_samples=max_samples,
            log_every_n_batches=log_every_n_batches,
            # passed on so the saved hyperparameters hold them
            cell_height=cell_height,
            cell_width=cell_width,
            **kwargs,
        )
        self.cell_height = cell_height
        self.cell_width = cell_width

    def forward(
        self,
        weights: torch.Tensor,
        context: Context,
        wavelengths: np.ndarray | None = None,
    ) -> dict[str, list[Artifact]]:
        """Generate mixing matrix heatmap artifact.

        Pure-torch rendering with R/G/B indicator bars, grid lines, and a
        diverging colorbar — no matplotlib for training-loop speed.

        Parameters
        ----------
        weights : Tensor
            Mixing matrix ``[K, C]``.
        context : Context
            Execution context with stage, epoch, batch_idx.
        wavelengths : ndarray, optional
            Wavelengths ``[C]`` in nm; when one is given per column they label
            the x-axis.

        Returns
        -------
        dict[str, list[Artifact]]
            Dictionary with ``"artifacts"`` key.
        """
        if not self._should_log():
            return {"artifacts": []}

        w = weights.detach().float()
        if w.ndim == 1:
            w = w.unsqueeze(0)  # [1, C]

        K, C = w.shape
        vmax = w.abs().max().clamp_min(1e-8)
        t = (w / vmax + 1.0) * 0.5  # [K, C] in [0, 1], 0.5 = zero

        # Colormap the heatmap → [K, C, 3]
        heatmap = _diverging_colormap(t)

        # Build upscaled heatmap canvas with 1px black grid lines
        ch, cw = self.cell_height, self.cell_width
        grid_h = K * ch + (K + 1)
        grid_w = C * cw + (C + 1)
        canvas = torch.zeros(grid_h, grid_w, 3)  # black grid lines
        for r in range(K):
            y0 = 1 + r * (ch + 1)
            for c in range(C):
                x0 = 1 + c * (cw + 1)
                canvas[y0 : y0 + ch, x0 : x0 + cw] = heatmap[r, c]

        # Left margin: colored R/G/B indicator bars
        indicator_w = max(ch // 3, 8)
        _channel_colors = torch.tensor(
            [
                [1.0, 0.0, 0.0],  # R
                [0.0, 0.7, 0.0],  # G
                [0.0, 0.0, 1.0],  # B
            ]
        )
        indicator = torch.ones(grid_h, indicator_w, 3)  # white background
        for r in range(min(K, len(_channel_colors))):
            y0 = 1 + r * (ch + 1)
            indicator[y0 : y0 + ch, :] = _channel_colors[r]

        # Right margin: colorbar gradient (top=positive/red, bottom=negative/blue)
        cbar_w = max(ch // 3, 8)
        cbar_t = torch.linspace(1.0, 0.0, grid_h).unsqueeze(1)  # [grid_h, 1]
        cbar = _diverging_colormap(cbar_t).expand(grid_h, cbar_w, 3).contiguous()

        # Assemble: [indicator | gap | heatmap | gap | colorbar]
        gap = torch.ones(grid_h, 2, 3)  # 2px white gap
        full = torch.cat([indicator, gap, canvas, gap, cbar], dim=1)

        # Convert to uint8 numpy [H, W, 3]
        heatmap_np = (full * 255).clamp(0, 255).byte().cpu().numpy()

        # --- Text annotations via PIL (fast, no matplotlib) ---
        vmax_val = vmax.item()
        heat_h, heat_w = heatmap_np.shape[:2]
        left_margin, top_margin = 30, 5
        bottom_margin, right_margin = 45, 50

        canvas_img = Image.new(
            "RGB",
            (left_margin + heat_w + right_margin, top_margin + heat_h + bottom_margin),
            (255, 255, 255),
        )
        canvas_img.paste(Image.fromarray(heatmap_np), (left_margin, top_margin))
        draw = ImageDraw.Draw(canvas_img)
        font = ImageFont.load_default()

        # Y-axis: R / G / B labels (centered on each row)
        row_labels = ["R", "G", "B"] if K == 3 else [str(i) for i in range(K)]
        for r in range(K):
            y_center = top_margin + 1 + r * (ch + 1) + ch // 2
            draw.text((6, y_center - 5), row_labels[r], fill=(0, 0, 0), font=font)

        # X-axis: wavelength tick labels (every Nth to avoid overlap)
        # heatmap grid starts after: indicator_w + 2px gap + 1px border
        heatmap_x0 = left_margin + indicator_w + 2 + 1
        if wavelengths is not None and len(wavelengths) == C:
            step = max(1, C // 15)
            for i in range(0, C, step):
                x = heatmap_x0 + i * (cw + 1) + cw // 2
                y = top_margin + heat_h + 2
                label = str(int(wavelengths[i]))
                draw.text((x - len(label) * 3, y), label, fill=(0, 0, 0), font=font)

        # Colorbar scale: +vmax at top, 0 at middle, -vmax at bottom
        cbar_x = left_margin + heat_w + 4
        draw.text((cbar_x, top_margin), f"+{vmax_val:.2f}", fill=(0, 0, 0), font=font)
        draw.text((cbar_x, top_margin + heat_h // 2 - 5), "0", fill=(0, 0, 0), font=font)
        draw.text((cbar_x, top_margin + heat_h - 10), f"-{vmax_val:.2f}", fill=(0, 0, 0), font=font)

        img_np = np.array(canvas_img)

        stage = context.stage.name.lower() if context.stage else "unknown"
        return {
            "artifacts": [
                Artifact(
                    name="mixing_matrix",
                    value=img_np,
                    el_id=0,
                    desc=f"Mixing matrix — {stage} epoch {context.epoch}",
                    type=ArtifactType.IMAGE,
                    stage=context.stage,
                    epoch=context.epoch,
                    batch_idx=context.batch_idx,
                )
            ],
        }


__all__ = [
    "ImageArtifactVizBase",
    "ChannelWeightsViz",
    "BBoxesOverlayNode",
    "AnomalyMask",
    "RGBAnomalyMask",
    "ScoreHeatmapVisualizer",
    "ChannelSelectorFalseRGBViz",
    "MaskOverlayNode",
    "DecisionOutcomeOverlay",
    "TrackingOverlayNode",
    "TrackingPointerOverlayNode",
]
