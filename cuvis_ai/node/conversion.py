"""Conversion nodes for anomaly and segmentation pipelines.

This module provides:

- ``ScoreToLogit``: affine conversion from anomaly scores to logits
- ``DecisionToMask``: combine binary decisions with identity IDs into masks
- ``SegmentationAnomalyScore``: segmentation logits to anomaly score maps and frame scores
"""

from typing import Any

import torch
from cuvis_ai_schemas.enums import ExecutionStage, NodeCategory, NodeTag
from cuvis_ai_schemas.pipeline import PortSpec

from cuvis_ai.node.losses import (
    SEG_LOGITS_SPEC,
    VOID_LABEL_DEFAULT,
    require_ignore_index,
    void_mask,
)
from cuvis_ai.utils.welford import WelfordAccumulator
from cuvis_ai_core.node import Node
from cuvis_ai_core.node.metric_utils import topk_mean


class ScoreToLogit(Node):
    """Trainable head that converts RX scores to anomaly logits.

    This node takes RX anomaly scores (typically Mahalanobis distances) and
    applies a learned affine transformation to produce logits suitable for
    binary classification with BCEWithLogitsLoss.

    The transformation is: logit = scale * (score - bias)

    Parameters
    ----------
    init_scale : float, default=1.0
        Initial value for the scale parameter
    init_bias : float, default=0.0
        Initial value for the bias parameter (threshold)

    Attributes
    ----------
    scale : nn.Parameter or torch.Tensor
        Scale factor applied to scores
    bias : nn.Parameter or torch.Tensor
        Bias (threshold) subtracted from scores before scaling

    Examples
    --------
    >>> # After RX detector
    >>> rx = RXGlobal(eps=1e-6)
    >>> logit_head = ScoreToLogit(init_scale=1.0, init_bias=5.0)
    >>> logit_head.unfreeze()  # Enable gradient training
    >>> graph.connect(rx.scores, logit_head.scores)
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset({NodeTag.ONNX, NodeTag.POSTPROCESSING, NodeTag.MASK, NodeTag.TORCH})

    INPUT_SPECS = {
        "scores": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 1),
            description="RX anomaly scores (Mahalanobis distances)",
        )
    }

    OUTPUT_SPECS = {
        "logits": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 1),
            description="Anomaly logits for BCEWithLogitsLoss",
        )
    }

    TRAINABLE_BUFFERS = ("scale", "bias")

    def __init__(
        self,
        init_scale: float = 1.0,
        init_bias: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(
            init_scale=init_scale,
            init_bias=init_bias,
            **kwargs,
        )

        # Initialize as buffers (frozen by default)
        self.register_buffer("scale", torch.tensor(init_scale, dtype=torch.float32))
        self.register_buffer("bias", torch.tensor(init_bias, dtype=torch.float32))

        self._welford = WelfordAccumulator(1)
        # Allow using the head with the provided init_scale/init_bias without forcing a fit()
        self._statistically_initialized = True

    def statistical_initialization(self, input_stream) -> None:
        """Initialize bias from statistics of RX scores using streaming approach.

        Uses Welford's algorithm for numerically stable online computation of
        mean and standard deviation, similar to RXGlobal.

        Parameters
        ----------
        input_stream : InputStream
            Iterator yielding dicts matching INPUT_SPECS (port-based format)
            Expected format: {"scores": tensor} where tensor is the RX scores
        """
        self.reset()
        for batch_data in input_stream:
            # Extract scores from port-based dict
            scores = batch_data.get("scores")
            if scores is not None:
                self.update(scores)

        if self._welford.count <= 1:
            self._statistically_initialized = False
            raise RuntimeError(
                "ScoreToLogit.statistical_initialization() received insufficient samples. "
                "Expected at least 2 score values."
            )
        self.finalize()

    @torch.no_grad()
    def update(self, scores: torch.Tensor) -> None:
        """Update running statistics with a batch of scores.

        Parameters
        ----------
        scores : torch.Tensor
            Batch of RX scores in BHWC format
        """
        X = scores.flatten()
        if X.shape[0] <= 1:
            return
        self._welford.update(X)
        self._statistically_initialized = False

    @torch.no_grad()
    def finalize(self) -> None:
        """Finalize statistics and set bias to mean + 2*std.

        This threshold (mean + 2*std) is a common heuristic for anomaly detection,
        capturing ~95% of normal data under Gaussian assumption.
        """
        if self._welford.count <= 1:
            raise ValueError("Not enough samples to finalize ScoreToLogit statistics.")

        mean = self._welford.mean.squeeze()
        std = self._welford.std.squeeze()

        # Set bias to mean + 2*std (threshold for anomalies)
        self.bias = mean + 2.0 * std
        self._statistically_initialized = True

    def reset(self) -> None:
        """Reset all statistics and accumulators."""
        self._welford.reset()
        # Keep explicit init_scale/init_bias usable in inference-only runs.
        # Statistical flows still transition through update()/finalize().
        self._statistically_initialized = True

    def forward(self, scores: torch.Tensor, **_) -> dict[str, torch.Tensor]:
        """Transform RX scores to logits.

        Parameters
        ----------
        scores : torch.Tensor
            Input RX scores with shape (B, H, W, 1)

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary with "logits" key containing transformed scores
        """

        if not self._statistically_initialized:
            raise RuntimeError(
                "ScoreToLogit not initialized. Call statistical_initialization() before forward()."
            )
        # Apply affine transformation: logit = scale * (score - bias)
        logits = self.scale * (scores - self.bias)

        return {"logits": logits}


class DecisionToMask(Node):
    """Combine binary decisions and identity labels into a single int32 mask.

    The output mask keeps per-pixel identity IDs where the decision is True and
    sets all non-matching pixels to 0.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset({NodeTag.ONNX, NodeTag.POSTPROCESSING, NodeTag.MASK, NodeTag.TORCH})

    INPUT_SPECS = {
        "decisions": PortSpec(
            dtype=torch.bool,
            shape=(-1, -1, -1, 1),
            description="Binary decisions [B, H, W, 1]",
        ),
        "identity_mask": PortSpec(
            dtype=torch.int32,
            shape=(-1, -1, -1),
            description="Identity labels [B, H, W], 1-based IDs",
        ),
    }

    OUTPUT_SPECS = {
        "mask": PortSpec(
            dtype=torch.int32,
            shape=(-1, -1, -1),
            description="Final mask [B, H, W], 0=background, 1..N=identity",
        )
    }

    @torch.no_grad()
    def forward(
        self,
        decisions: torch.Tensor,
        identity_mask: torch.Tensor,
        **_,
    ) -> dict[str, torch.Tensor]:
        """Apply decisions to identities and return the final segmentation mask."""
        mask = identity_mask.to(torch.int32) * decisions.squeeze(-1).to(torch.int32)
        return {"mask": mask}


class SegmentationAnomalyScore(Node):
    """Turn segmentation logits into an anomaly score map and a score per frame.

    A segmentation head then feeds the same metrics and deciders as an anomaly detector:

    - ``scores``: the foreground probability of each pixel. With ``K >= 2`` classes it is the
      softmax summed over the classes ``>= 1``, clamped at 1 against float32 rounding; with one
      logit (``K == 1``, a sigmoid binary head) it is the sigmoid of that logit.

    - ``anomaly_score``: the mean of the top ``top_frac`` of a frame's ``scores``. Averaging
      the highest pixels instead of taking the maximum keeps a lone hot pixel from deciding the
      frame, while a small foreground region still raises it. The pixel count is
      ``max(1, ceil(top_frac * H * W))``, the rule of ``cuvis_ai_core.node.metric_utils.topk_mean``
      that ``FrameScoreGate`` uses too (400 pixels of a 987 x 405 frame at 0.001).

    - ``targets_bool``: the boolean foreground mask ``targets >= 1``, False on void pixels, only
      when an integer ``targets`` mask is connected, so the node also runs at inference, where
      there is none.

    - ``valid``: the pixels that are not void, with ``targets`` only. Wire it to the ``valid``
      input of ``AnomalyDetectionMetrics`` next to ``targets_bool``; without it the metrics
      count the void pixels as background. ``scores`` and ``anomaly_score`` do not depend on
      the targets: a deployed model sees none, and a threshold calibrated on the validation
      split has to see the score the model gives at inference.

    The node computes no metric itself. It runs at validation, test and inference; training
    does not need it.

    Parameters
    ----------
    top_frac : float, optional
        Fraction of the highest-scoring pixels averaged into ``anomaly_score``, in ``(0, 1]``
        (default: 0.001, the top 0.1 %). At least one pixel is always kept.
    ignore_index : int, optional
        Target id of void pixels, as in ``OHEMCrossEntropyLoss`` and ``SegMetrics``: give the
        nodes that see one mask the same id. On one or two logits the ids above 1 fold into 1
        before the void test, as in the losses, so ``ignore_index=1`` makes every object id
        void; on K > 2 logits the ids are class indices and are compared as they are
        (default: -100, PyTorch's default)

    Raises
    ------
    ValueError
        If ``top_frac`` is not in ``(0, 1]``, or ``ignore_index`` is no integer. ``forward``
        raises it for a target id other than ``ignore_index`` that is no class: a negative id,
        or on K > 2 logits an id of K or more.

    Examples
    --------
    >>> score = SegmentationAnomalyScore(top_frac=0.001)
    >>> out = score.forward(logits=logits_bhwk)
    >>> out["scores"].shape, out["anomaly_score"].shape  # [B, H, W, 1], [B]
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.ANOMALY,
            NodeTag.SEGMENTATION,
            NodeTag.EVALUATION,
            NodeTag.INFERENCE,
            NodeTag.TORCH,
        }
    )
    EXECUTION_STAGES = {ExecutionStage.VAL, ExecutionStage.TEST, ExecutionStage.INFERENCE}

    # top_frac: enforced by the inclusive upper half of `0.0 < top_frac <= 1.0` below; the
    # lower bound is exclusive.
    HPARAM_SPECS = {"top_frac": {"max": 1.0}}

    INPUT_SPECS = {
        "logits": SEG_LOGITS_SPEC,
        "targets": PortSpec(
            dtype=torch.int32,
            shape=(-1, -1, -1),
            description="Optional integer class mask [B, H, W]; when connected, "
            "emits targets_bool and valid for a paired metric node",
            optional=True,
        ),
    }
    OUTPUT_SPECS = {
        "scores": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 1),
            description="Foreground-probability map [B, H, W, 1]",
        ),
        "anomaly_score": PortSpec(
            dtype=torch.float32,
            shape=(-1,),
            description="Per-image score: mean of the top-`top_frac` score pixels [B]",
        ),
        "targets_bool": PortSpec(
            dtype=torch.bool,
            shape=(-1, -1, -1, 1),
            description="Boolean foreground mask [B, H, W, 1], False on void pixels "
            "(only when targets connected)",
            optional=True,
        ),
        "valid": PortSpec(
            dtype=torch.bool,
            shape=(-1, -1, -1, 1),
            description="Pixels that are not void [B, H, W, 1] (only when targets connected)",
            optional=True,
        ),
    }

    def __init__(
        self, top_frac: float = 0.001, ignore_index: int = VOID_LABEL_DEFAULT, **kwargs: Any
    ) -> None:
        message = f"SegmentationAnomalyScore: top_frac must be in (0, 1], got {top_frac!r}."
        if isinstance(top_frac, bool):  # float(True) is 1.0, which the range check accepts
            raise ValueError(message)
        self.top_frac = float(top_frac)
        if not 0.0 < self.top_frac <= 1.0:
            raise ValueError(message)
        self.ignore_index = require_ignore_index(ignore_index)
        super().__init__(top_frac=self.top_frac, ignore_index=self.ignore_index, **kwargs)

    @torch.no_grad()
    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor | None = None,
        **_: Any,
    ) -> dict[str, torch.Tensor]:
        """Score each pixel and each frame of a batch of segmentation logits.

        Parameters
        ----------
        logits : torch.Tensor
            Per-pixel class logits [B, H, W, K]
        targets : torch.Tensor or None, optional
            Integer class mask [B, H, W]; when given, ``targets_bool`` and ``valid`` are
            returned too

        Returns
        -------
        dict[str, torch.Tensor]
            ``scores`` [B, H, W, 1], ``anomaly_score`` [B] and, with ``targets``,
            ``targets_bool`` and ``valid`` [B, H, W, 1]

        Raises
        ------
        ValueError
            For a target id other than ``ignore_index`` that is no class: a negative id, or on
            K > 2 logits an id of K or more.
        """
        if logits.shape[-1] == 1:
            # A sigmoid binary head: the softmax over one channel is always 1 and the
            # [..., 1:] slice below would be empty.
            scores = torch.sigmoid(logits.float())
        else:
            probs = torch.softmax(logits.float(), dim=-1)
            # A float32 sum can round to just above 1, and an AUROC reads a batch that holds
            # such a value as logits, so the sum is clamped.
            scores = probs[..., 1:].sum(dim=-1, keepdim=True).clamp(max=1.0)
        out = {
            "scores": scores.contiguous(),
            "anomaly_score": topk_mean(scores, self.top_frac),
        }
        if targets is not None:
            # As in the losses: one or two logits fold the ids above 1 into 1, and a wider
            # head's ids are class indices.
            k = logits.shape[-1]
            classes = None if k <= 2 else k
            valid = ~void_mask(self.name, targets, self.ignore_index, num_classes=classes)
            out["targets_bool"] = ((targets >= 1) & valid).unsqueeze(-1).contiguous()
            out["valid"] = valid.unsqueeze(-1).contiguous()
        return out
