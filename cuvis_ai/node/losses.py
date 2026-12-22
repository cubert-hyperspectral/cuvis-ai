"""Loss nodes for training pipeline (port-based architecture)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from cuvis_ai_schemas.enums import ExecutionStage, NodeCategory, NodeTag
from cuvis_ai_schemas.pipeline import PortSpec
from loguru import logger
from torch import Tensor

from cuvis_ai.node._checks import require_eps, require_finite, require_int
from cuvis_ai_core.node import Node

# The reductions a torch loss takes. torch checks the name only when the loss is computed,
# so the nodes that pass one on check it when they are built.
_TORCH_REDUCTIONS = ("none", "mean", "sum")
# The reductions that leave one value, as a scalar loss port needs it.
_SCALAR_REDUCTIONS = ("mean", "sum")


def _require_reduction(reduction: str) -> None:
    """Raise for a reduction no torch loss knows."""
    if reduction not in _TORCH_REDUCTIONS:
        raise ValueError(f"reduction must be one of {_TORCH_REDUCTIONS}, got {reduction!r}")


class LossNode(Node):
    """Base class for loss nodes that restricts execution to training stages.

    Loss nodes should not execute during inference - only during train, val, and test.
    """

    _category = NodeCategory.LOSS
    _tags = frozenset({NodeTag.TRAINING, NodeTag.DIFFERENTIABLE, NodeTag.TORCH})
    # Losses never run at inference: declared on the class, so every loss node inherits
    # it and the lifecycle consistency test can check the LOSS category against it.
    EXECUTION_STAGES = {ExecutionStage.TRAIN, ExecutionStage.VAL, ExecutionStage.TEST}

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)


class OrthogonalityLoss(LossNode):
    """Orthogonality regularization loss for TrainablePCA.

    Encourages PCA components to remain orthonormal during training.
    Loss = weight * ||W @ W.T - I||^2_F

    Parameters
    ----------
    weight : float, optional
        Weight for orthogonality loss (default: 1.0)
    """

    _category = NodeCategory.REGULARIZER
    _tags = frozenset({NodeTag.ONNX, NodeTag.TRAINING, NodeTag.DIFFERENTIABLE, NodeTag.TORCH})

    INPUT_SPECS = {
        "components": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1),
            description="PCA components matrix [n_components, n_features]",
        )
    }

    OUTPUT_SPECS = {
        "loss": PortSpec(dtype=torch.float32, shape=(), description="Weighted orthogonality loss")
    }

    def __init__(self, weight: float = 1.0, **kwargs) -> None:
        self.weight = weight

        super().__init__(
            weight=weight,
            **kwargs,
        )

    def forward(self, components: Tensor, **_: Any) -> dict[str, Tensor]:
        """Compute weighted orthogonality loss from PCA components.

        Parameters
        ----------
        components : Tensor
            PCA components matrix [n_components, n_features]

        Returns
        -------
        dict[str, Tensor]
            Dictionary with "loss" key containing weighted loss
        """
        # Frobenius norm of W @ W.T - I
        gram = components @ components.T
        eye = torch.eye(components.shape[0], device=components.device, dtype=components.dtype)
        orth_loss = torch.sum((gram - eye) ** 2)
        return {"loss": self.weight * orth_loss}


class AnomalyBCEWithLogits(LossNode):
    """Binary cross-entropy loss for anomaly detection with logits.

    Computes BCE loss between predicted anomaly scores and ground truth masks.
    Uses BCEWithLogitsLoss for numerical stability.

    Parameters
    ----------
    weight : float, optional
        Overall weight for this loss component (default: 1.0)
    pos_weight : float, optional
        Weight for positive class (anomaly) to handle class imbalance (default: None)
    reduction : str, optional
        Reduction method: 'mean', 'sum', or 'none' (default: 'mean')
    """

    _category = NodeCategory.LOSS
    _tags = frozenset(
        {NodeTag.ONNX, NodeTag.TRAINING, NodeTag.DIFFERENTIABLE, NodeTag.TORCH, NodeTag.ANOMALY}
    )

    INPUT_SPECS = {
        "predictions": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 1),
            description="Predicted anomaly scores (logits) [B, H, W, 1]",
        ),
        "targets": PortSpec(
            dtype=torch.bool,
            shape=(-1, -1, -1, 1),
            description="Ground truth binary masks [B, H, W, 1]",
        ),
    }

    OUTPUT_SPECS = {
        "loss": PortSpec(dtype=torch.float32, shape=(), description="Scalar BCE loss value")
    }

    # reduction: enforced by `_require_reduction` below.
    HPARAM_SPECS = {"reduction": {"choices": list(_TORCH_REDUCTIONS)}}

    def __init__(
        self,
        weight: float = 1.0,
        pos_weight: float | None = None,
        reduction: str = "mean",
        **kwargs,
    ) -> None:
        _require_reduction(reduction)
        self.weight = weight
        self.pos_weight = pos_weight
        self.reduction = reduction

        super().__init__(
            weight=weight,
            pos_weight=pos_weight,
            reduction=reduction,
            **kwargs,
        )

        # Create loss function
        if pos_weight is not None:
            pos_weight_tensor = torch.tensor([pos_weight])
            self.register_buffer("_pos_weight", pos_weight_tensor)
            self.loss_fn = nn.BCEWithLogitsLoss(
                pos_weight=self._pos_weight,
                reduction=reduction,
            )
        else:
            self.loss_fn = nn.BCEWithLogitsLoss(reduction=reduction)

    def forward(self, predictions: Tensor, targets: Tensor, **_: Any) -> dict[str, Tensor]:
        """Compute weighted BCE loss.

        Parameters
        ----------
        predictions : Tensor
            Predicted scores [B, H, W, 1]
        targets : Tensor
            Ground truth masks [B, H, W, 1]

        Returns
        -------
        dict[str, Tensor]
            Dictionary with "loss" key containing scalar loss
        """
        # Squeeze channel dimension to [B, H, W] for BCEWithLogitsLoss
        if predictions.dim() == 4 and predictions.shape[-1] == 1:
            predictions = predictions.squeeze(-1)
        if targets.dim() == 4 and targets.shape[-1] == 1:
            targets = targets.squeeze(-1)
        loss = self.loss_fn(predictions, targets.float())
        return {"loss": self.weight * loss}


class MSEReconstructionLoss(LossNode):
    """Mean squared error reconstruction loss.

    Computes MSE between reconstruction and target.
    Useful for autoencoder-style architectures.

    Parameters
    ----------
    weight : float, optional
        Weight for this loss component (default: 1.0)
    reduction : str, optional
        Reduction method: 'mean', 'sum', or 'none' (default: 'mean')
    """

    _category = NodeCategory.LOSS
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.TRAINING,
            NodeTag.DIFFERENTIABLE,
            NodeTag.TORCH,
            NodeTag.RECONSTRUCTION,
        }
    )

    INPUT_SPECS = {
        "reconstruction": PortSpec(
            dtype=torch.float32, shape=(-1, -1, -1, -1), description="Reconstructed data"
        ),
        "target": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Target data for reconstruction",
        ),
    }

    OUTPUT_SPECS = {
        "loss": PortSpec(dtype=torch.float32, shape=(), description="Scalar MSE loss value")
    }

    # reduction: enforced by `_require_reduction` below.
    HPARAM_SPECS = {"reduction": {"choices": list(_TORCH_REDUCTIONS)}}

    def __init__(self, weight: float = 1.0, reduction: str = "mean", **kwargs) -> None:
        _require_reduction(reduction)
        self.weight = weight
        self.reduction = reduction
        super().__init__(
            weight=weight,
            reduction=reduction,
            **kwargs,
        )
        self.loss_fn = nn.MSELoss(reduction=reduction)

    def forward(self, reconstruction: Tensor, target: Tensor, **_: Any) -> dict[str, Tensor]:
        """Compute MSE reconstruction loss.

        Parameters
        ----------
        reconstruction : Tensor
            Reconstructed data
        target : Tensor
            Target for reconstruction
        **_ : Any
            Additional arguments (e.g., context) - ignored but accepted for compatibility

        Returns
        -------
        dict[str, Tensor]
            Dictionary with "loss" key containing scalar loss
        """
        # Ensure consistent shapes
        if target.shape != reconstruction.shape:
            raise ValueError(
                f"Shape mismatch: reconstruction {reconstruction.shape} vs target {target.shape}"
            )

        # Compute loss
        loss = self.loss_fn(reconstruction, target)

        # Apply weight
        return {"loss": self.weight * loss}


def frame_prediction(
    name: str, prediction: Tensor, target: Tensor, pixel_mask: Tensor | None = None
) -> Tensor:
    """Return the mean of a map ``[B, H, W, T]`` per frame, ready to compare with ``target``.

    With ``pixel_mask`` ``[B, H, W]`` only the pixels above 0 count; the others may hold any
    value, NaN included. The mean is taken in at least float32: the sum over a frame overflows
    float16. The rule is the same for ``RegressionMSELoss`` and ``RegressionMetrics``.

    Their port is not called ``mask``: the pipeline fills an unconnected port from the batch key
    of the same name, and the data modules deliver class labels under ``mask``.

    Raises
    ------
    ValueError
        When ``target`` or ``pixel_mask`` does not have the shape of the prediction, which torch
        would broadcast, or when a frame has no pixel in the mask. The message names ``name``.
    """
    prediction = prediction.to(torch.promote_types(prediction.dtype, torch.float32))
    frames = (prediction.shape[0], prediction.shape[-1])
    if tuple(target.shape) != frames:
        raise ValueError(
            f"{name}: the prediction holds {frames[0]} frames with {frames[1]} targets, but "
            f"'target' has the shape {list(target.shape)}"
        )
    if pixel_mask is None:
        return prediction.mean(dim=(1, 2))
    if pixel_mask.shape != prediction.shape[:3]:
        raise ValueError(
            f"{name}: 'pixel_mask' has the shape {list(pixel_mask.shape)}, but the frames of the "
            f"prediction are {list(prediction.shape[:3])}"
        )
    selected = pixel_mask > 0
    counts = selected.sum(dim=(1, 2))
    if bool((counts == 0).any()):
        empty = (counts == 0).nonzero().flatten().tolist()
        raise ValueError(f"{name}: 'pixel_mask' selects no pixel in frames {empty} of the batch")
    kept = torch.where(selected[..., None], prediction, 0.0)
    return kept.sum(dim=(1, 2)) / counts[:, None]


class RegressionMSELoss(LossNode):
    """Mean squared error between predicted maps and one reference value per frame.

    A regression head predicts a value per pixel, while the reference is measured once per
    sample. The loss compares the mean of the map over the frame with the target.

    Parameters
    ----------
    weight : float, optional
        Weight for this loss component (default: 1.0)
    reduction : str, optional
        ``"mean"`` or ``"sum"`` over frames and targets (default: ``"mean"``)
    """

    _category = NodeCategory.LOSS
    _tags = frozenset({NodeTag.REGRESSION, NodeTag.TRAINING, NodeTag.DIFFERENTIABLE, NodeTag.TORCH})

    INPUT_SPECS = {
        "prediction": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Predicted values per pixel [B, H, W, T]",
        ),
        "target": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1),
            description="Reference values per frame [B, T]",
        ),
        "pixel_mask": PortSpec(
            dtype=torch.int32,
            shape=(-1, -1, -1),
            description="Pixels above 0 enter the frame mean [B, H, W]; all without it",
            optional=True,
        ),
    }

    OUTPUT_SPECS = {
        "loss": PortSpec(dtype=torch.float32, shape=(), description="Scalar MSE loss value")
    }

    # reduction: enforced by `if reduction not in _SCALAR_REDUCTIONS` below.
    HPARAM_SPECS = {"reduction": {"choices": list(_SCALAR_REDUCTIONS)}}

    def __init__(self, weight: float = 1.0, reduction: str = "mean", **kwargs) -> None:
        if reduction not in _SCALAR_REDUCTIONS:
            raise ValueError(f"reduction must be one of {_SCALAR_REDUCTIONS}, got {reduction!r}")
        self.weight = weight
        self.reduction = reduction
        super().__init__(weight=weight, reduction=reduction, **kwargs)

    def forward(
        self, prediction: Tensor, target: Tensor, pixel_mask: Tensor | None = None, **_: Any
    ) -> dict[str, Tensor]:
        """Compute the weighted squared error of the frame means.

        Parameters
        ----------
        prediction : Tensor
            Predicted values per pixel [B, H, W, T]
        target : Tensor
            Reference values per frame [B, T]
        pixel_mask : Tensor or None, optional
            Pixels above 0 enter the frame mean [B, H, W]

        Returns
        -------
        dict[str, Tensor]
            Dictionary with "loss" key containing scalar loss
        """
        per_frame = frame_prediction(self.name, prediction, target, pixel_mask)
        # A batch in true half precision brings a 16-bit target, which has no backward pass here.
        target = target.to(per_frame.dtype)
        return {"loss": self.weight * F.mse_loss(per_frame, target, reduction=self.reduction)}


class DistinctnessLoss(LossNode):
    """Repulsion loss encouraging different selectors to choose different bands.

    This loss is designed for band/channel selector nodes that output a
    2D weight matrix ``[output_channels, input_channels]``. It computes the
    mean pairwise cosine similarity between all pairs of selector weight
    vectors and penalizes high similarity:

    .. math::

        L_\\text{repel} = \\frac{1}{N_\\text{pairs}} \\sum_{i < j}
            \\cos(\\mathbf{w}_i, \\mathbf{w}_j)

    Minimizing this loss encourages selectors to focus on different bands,
    preventing the common failure mode where all channels collapse onto
    the same band.

    Parameters
    ----------
    weight : float, optional
        Overall weight for this loss component (default: 0.1).
    eps : float, optional
        Small constant for numerical stability when normalizing (default: 1e-6).
    """

    _category = NodeCategory.LOSS
    _tags = frozenset({NodeTag.ONNX, NodeTag.TRAINING, NodeTag.DIFFERENTIABLE, NodeTag.TORCH})

    INPUT_SPECS = {
        "selection_weights": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1),
            description=(
                "Selector weight matrix [output_channels, input_channels] "
                "from a band/channel selector node."
            ),
        )
    }

    OUTPUT_SPECS = {
        "loss": PortSpec(
            dtype=torch.float32,
            shape=(),
            description="Scalar distinctness (repulsion) loss",
        )
    }

    # eps: enforced by `require_eps` below.
    HPARAM_SPECS = {"eps": {"min": 0.0}}

    def __init__(self, weight: float = 0.1, eps: float = 1e-6, **kwargs) -> None:
        eps = require_eps(eps)
        self.weight = float(weight)
        self.eps = float(eps)

        super().__init__(weight=self.weight, eps=self.eps, **kwargs)

    def forward(self, selection_weights: Tensor, **_: Any) -> dict[str, Tensor]:
        """Compute mean pairwise cosine similarity penalty.

        Parameters
        ----------
        selection_weights : Tensor
            Weight matrix of shape [output_channels, input_channels].

        Returns
        -------
        dict[str, Tensor]
            Dictionary with a single key ``"loss"`` containing the scalar loss.
        """
        # Normalize each selector vector to unit length
        w = selection_weights
        w_norm = F.normalize(w, p=2, dim=-1, eps=self.eps)  # [C, T]

        num_channels = w_norm.shape[0]
        if num_channels < 2:
            # Nothing to compare - no repulsion needed
            return {"loss": torch.zeros((), device=w_norm.device, dtype=w_norm.dtype)}

        # Compute all pairwise cosine similarities using matrix multiplication (optimized)
        similarity_matrix = w_norm @ w_norm.T  # [C, C] matrix of cosine similarities

        # Mean over the C * (C - 1) / 2 pairs i < j. A pair with cosine 0 counts as 0, so a
        # one-hot selection of different bands (a hard selection at VAL) gives 0, not NaN.
        # Dividing before summing keeps the running total at most 1, so float16 cannot overflow.
        upper_tri = torch.triu(similarity_matrix, diagonal=1)
        mean_cos = (upper_tri / (num_channels * (num_channels - 1) / 2)).sum()

        # Minimize mean cosine similarity (repulsion)
        loss = self.weight * mean_cos
        return {"loss": loss}


class SelectorEntropyRegularizer(LossNode):
    """Entropy regularization for SoftChannelSelector.

    Encourages exploration by penalizing low-entropy (over-confident) selections.
    Computes entropy from selection weights and applies regularization.

    Higher entropy = more uniform selection (encouraged early in training)
    Lower entropy = more peaked selection (emerges naturally as training progresses)

    Parameters
    ----------
    weight : float, optional
        Weight for entropy regularization (default: 0.01)
        Positive weight encourages exploration (maximizes entropy)
        Negative weight encourages exploitation (minimizes entropy)
    target_entropy : float, optional
        Target entropy for regularization (default: None, no target)
        If set, uses squared error: (entropy - target)^2
    eps : float, optional
        Small constant for numerical stability (default: 1e-6)
    """

    _category = NodeCategory.REGULARIZER
    _tags = frozenset({NodeTag.ONNX, NodeTag.TRAINING, NodeTag.DIFFERENTIABLE, NodeTag.TORCH})

    INPUT_SPECS = {
        "weights": PortSpec(
            dtype=torch.float32,
            shape=(-1,),
            description="Channel selection weights from selector node",
        )
    }

    OUTPUT_SPECS = {
        "loss": PortSpec(dtype=torch.float32, shape=(), description="Entropy regularization loss")
    }

    # eps: enforced by `require_eps` below.
    HPARAM_SPECS = {"eps": {"min": 0.0}}

    def __init__(
        self,
        weight: float = 0.01,
        target_entropy: float | None = None,
        eps: float = 1e-6,
        **kwargs,
    ) -> None:
        eps = require_eps(eps)
        self.weight = weight
        self.target_entropy = target_entropy
        self.eps = eps

        super().__init__(
            weight=weight,
            target_entropy=target_entropy,
            eps=eps,
            **kwargs,
        )

    def forward(self, weights: Tensor, **_: Any) -> dict[str, Tensor]:
        """Compute entropy regularization loss from selection weights.

        Parameters
        ----------
        weights : Tensor
            Channel selection weights [n_channels]

        Returns
        -------
        dict[str, Tensor]
            Dictionary with "loss" key containing regularization loss
        """
        # Normalize weights to probabilities
        probs = weights / (weights.sum() + self.eps)

        # Compute entropy: -sum(p * log(p))
        entropy = -(probs * torch.log(probs + self.eps)).sum()

        # Compute loss
        if self.target_entropy is not None:
            # Target-based regularization: minimize distance to target
            loss = (entropy - self.target_entropy) ** 2
        else:
            # Simple regularization:
            # maximize (positive weight) or minimize (negative weight) entropy
            loss = -entropy

        # Apply weight
        return {"loss": self.weight * loss}


class SelectorDiversityRegularizer(LossNode):
    """Diversity regularization for SoftChannelSelector.

    Encourages diverse channel selection by penalizing concentration on few channels.
    Uses negative variance to encourage spread (higher variance = more diverse).

    Parameters
    ----------
    weight : float, optional
        Weight for diversity regularization (default: 0.01)
    """

    _category = NodeCategory.REGULARIZER
    _tags = frozenset({NodeTag.ONNX, NodeTag.TRAINING, NodeTag.DIFFERENTIABLE, NodeTag.TORCH})

    INPUT_SPECS = {
        "weights": PortSpec(
            dtype=torch.float32,
            shape=(-1,),
            description="Channel selection weights from selector node",
        )
    }

    OUTPUT_SPECS = {
        "loss": PortSpec(dtype=torch.float32, shape=(), description="Weighted diversity loss")
    }

    def __init__(self, weight: float = 0.01, **kwargs) -> None:
        self.weight = weight
        super().__init__(
            weight=weight,
            **kwargs,
        )

    def forward(self, weights: Tensor, **_: Any) -> dict[str, Tensor]:
        """Compute weighted diversity loss from selection weights.

        Parameters
        ----------
        weights : Tensor
            Channel selection weights [n_channels]

        Returns
        -------
        dict[str, Tensor]
            Dictionary with "loss" key containing weighted loss
        """
        # Negative population variance: minimizing the loss spreads the selection weights.
        return {"loss": -self.weight * weights.var(correction=0)}


class DeepSVDDSoftBoundaryLoss(LossNode):
    """Soft-boundary Deep SVDD objective operating on BHWD embeddings."""

    _category = NodeCategory.LOSS
    _tags = frozenset(
        {NodeTag.ONNX, NodeTag.TRAINING, NodeTag.DIFFERENTIABLE, NodeTag.TORCH, NodeTag.ANOMALY}
    )

    INPUT_SPECS = {
        "embeddings": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Deep SVDD embeddings [B, H, W, D]",
        ),
        "center": PortSpec(
            dtype=torch.float32,
            shape=(-1,),
            description="Deep SVDD center vector",
        ),
    }

    OUTPUT_SPECS = {
        "loss": PortSpec(dtype=torch.float32, shape=(), description="Deep SVDD soft-boundary loss"),
    }

    def __init__(self, nu: float = 0.05, weight: float = 1.0, **kwargs) -> None:
        if not (0.0 < nu < 1.0):
            raise ValueError("nu must be in (0, 1)")
        self.nu = float(nu)
        self.weight = float(weight)

        super().__init__(nu=self.nu, weight=self.weight, **kwargs)

        self.r_unconstrained = nn.Parameter(torch.tensor(0.0))

    def forward(self, embeddings: Tensor, center: Tensor, **_: Any) -> dict[str, Tensor]:
        """Compute Deep SVDD soft-boundary loss.

        The loss consists of the hypersphere radius R² plus a slack penalty
        for points outside the hypersphere. The radius R is learned via
        an unconstrained parameter with softplus activation.

        Parameters
        ----------
        embeddings : Tensor
            Embedded feature representations [B, H, W, D] from the network.
        center : Tensor
            Center of the hypersphere [D] computed during initialization.
        **_ : Any
            Additional unused keyword arguments.

        Returns
        -------
        dict[str, Tensor]
            Dictionary with "loss" key containing the scalar loss value.

        Notes
        -----
        The loss formula is: loss = weight * (R² + (1/ν) * mean(ReLU(dist - R²)))
        where dist is the squared distance from embeddings to the center.
        """
        B, H, W, D = embeddings.shape
        z = embeddings.reshape(B * H * W, D)
        R = torch.nn.functional.softplus(self.r_unconstrained, beta=10.0)
        dist = torch.sum((z - center.view(1, -1)) ** 2, dim=1)
        slack = torch.relu(dist - R**2)
        base_loss = R**2 + (1.0 / self.nu) * slack.mean()
        loss = self.weight * base_loss

        return {"loss": loss}


class IoULoss(LossNode):
    """Differentiable IoU (Intersection over Union) loss.

    Computes: 1 - (|A ∩ B| + smooth) / (|A U B| + smooth)
    Works directly on continuous scores (not binary decisions), preserving gradients.

    The scores are normalized to [0, 1] range using sigmoid or clamp
    before computing IoU, ensuring differentiability.

    Parameters
    ----------
    weight : float, optional
        Overall weight for this loss component (default: 1.0)
    smooth : float, optional
        Small constant for numerical stability (default: 1e-6)
    normalize_method : {"sigmoid", "clamp", "minmax"}, optional
        Method to normalize predictions to [0, 1] range (default: "sigmoid")

        - "sigmoid": Apply sigmoid activation (good for unbounded scores)
        - "clamp": Clamp to [0, 1] (good for scores already in reasonable range)
        - "minmax": Min-max normalization per batch (good for varying score ranges)

    Examples
    --------
    >>> iou_loss = IoULoss(weight=1.0, smooth=1e-6)
    >>> # Use with anomaly scores directly (no thresholding needed)
    >>> loss = iou_loss.forward(predictions=anomaly_scores, targets=ground_truth_mask)
    """

    _category = NodeCategory.LOSS
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.TRAINING,
            NodeTag.DIFFERENTIABLE,
            NodeTag.TORCH,
            NodeTag.SEGMENTATION,
        }
    )

    INPUT_SPECS = {
        "predictions": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 1),
            description="Predicted anomaly scores [B, H, W, 1] (continuous values)",
        ),
        "targets": PortSpec(
            dtype=torch.bool,
            shape=(-1, -1, -1, 1),
            description="Ground truth binary masks [B, H, W, 1]",
        ),
    }

    OUTPUT_SPECS = {
        "loss": PortSpec(dtype=torch.float32, shape=(), description="Scalar IoU loss value")
    }

    # Enforced by `if normalize_method not in [...]: raise ValueError(...)` below.
    HPARAM_SPECS = {
        "normalize_method": {
            "choices": ["sigmoid", "clamp", "minmax"],
            "description": "How predictions are brought into [0, 1]: 'sigmoid' (for "
            "unbounded scores), 'clamp' (for scores already near that range) or "
            "'minmax' (per batch, for varying score ranges).",
        }
    }

    def __init__(
        self,
        weight: float = 1.0,
        smooth: float = 1e-6,
        normalize_method: str = "sigmoid",
        **kwargs,
    ) -> None:
        self.weight = weight
        self.smooth = smooth
        self.normalize_method = normalize_method

        if normalize_method not in ["sigmoid", "clamp", "minmax"]:
            raise ValueError(
                f"normalize_method must be one of ['sigmoid', 'clamp', 'minmax'], got {normalize_method}"
            )

        super().__init__(
            weight=weight,
            smooth=smooth,
            normalize_method=normalize_method,
            **kwargs,
        )

    def forward(self, predictions: Tensor, targets: Tensor, **_: Any) -> dict[str, Tensor]:
        """Compute differentiable IoU loss.

        Parameters
        ----------
        predictions : Tensor
            Predicted anomaly scores [B, H, W, 1] (any real values)
        targets : Tensor
            Ground truth binary masks [B, H, W, 1]

        Returns
        -------
        dict[str, Tensor]
            Dictionary with "loss" key containing scalar IoU loss
        """
        # Normalize predictions to [0, 1] range based on method
        if self.normalize_method == "sigmoid":
            # Sigmoid: good for unbounded scores (e.g., logits)
            pred = torch.sigmoid(predictions)
        elif self.normalize_method == "clamp":
            # Clamp: good for scores already in reasonable range
            pred = torch.clamp(predictions, 0.0, 1.0)
        elif self.normalize_method == "minmax":
            # Min-max normalization per batch
            pred_min = predictions.min()
            pred_max = predictions.max()
            if pred_max > pred_min:
                pred = (predictions - pred_min) / (pred_max - pred_min + self.smooth)
            else:
                pred = torch.ones_like(predictions) * 0.5
        else:
            raise ValueError(f"Unknown normalize_method: {self.normalize_method}")

        # Convert targets to float
        target = targets.float()

        # Flatten for computation
        pred_flat = pred.view(-1)  # [B*H*W]
        target_flat = target.view(-1)  # [B*H*W]

        # Compute IoU: intersection / union
        # intersection = |A ∩ B| = sum(pred * target)
        # union = |A ∪ B| = sum(pred) + sum(target) - intersection
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum() - intersection

        # IoU coefficient
        iou = (intersection + self.smooth) / (union + self.smooth)

        # IoU loss: 1 - IoU (minimize loss = maximize IoU)
        loss = 1.0 - iou

        return {"loss": self.weight * loss}


class ForegroundContrastLoss(LossNode):
    """Maximize visual separation between foreground and background mean colors.

    Loss per image::

        -||mean_fg - mean_bg||_2

        + compactness_weight * Var_fg
        + anchor_weight * (||mean_fg - mean_img||^2 + ||mean_bg - mean_img||^2)

    Parameters
    ----------
    weight : float, optional
        Overall weight for this loss component (default: 1.0).
    compactness_weight : float, optional
        Weight for foreground variance penalty (default: 0.0, disabled).
    anchor_weight : float, optional
        Anti-gaming penalty that keeps fg/bg means near the image mean,
        discouraging extreme color pushes (default: 0.0, disabled).
    eps : float, optional
        Small constant for numerical stability in sqrt (default: 1e-6).
    color_space : ``"rgb"`` or ``"oklab"``, optional
        Color space in which to compute the fg/bg distance (default: ``"rgb"``).
    assume_srgb : bool, optional
        When ``color_space="oklab"``, whether to apply inverse sRGB gamma
        before OKLab conversion. Ignored when ``color_space="rgb"``.
        Default: ``True``.

    Notes
    -----

    - When ``color_space="oklab"``, the OKLab conversion expects linear RGB
      in [0, 1]. If the upstream RGB has no sRGB gamma curve applied (e.g.
      output of ``LearnableChannelMixer`` with ``normalize_output=True``),
      set ``assume_srgb=False``.

    - Vectorized over batch.
    - Fallback loss uses ``0.0 * rgb.sum()`` so it remains connected to
      the model graph.
    """

    _category = NodeCategory.LOSS
    _tags = frozenset({NodeTag.TRAINING, NodeTag.DIFFERENTIABLE, NodeTag.TORCH})

    INPUT_SPECS = {
        "rgb": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 3),
            description="RGB output from channel mixer [B, H, W, 3]",
        ),
        "mask": PortSpec(
            dtype=torch.int32,
            shape=(-1, -1, -1),
            description="Segmentation mask [B, H, W] where >0 is foreground",
        ),
    }

    OUTPUT_SPECS = {
        "loss": PortSpec(
            dtype=torch.float32,
            shape=(),
            description="Scalar foreground contrast loss",
        )
    }

    # Enforced by `if self.color_space not in (...): raise ValueError(...)` below.
    # eps: enforced by `require_eps` below.
    HPARAM_SPECS = {"eps": {"min": 0.0}, "color_space": {"choices": ["rgb", "oklab"]}}

    def __init__(
        self,
        weight: float = 1.0,
        compactness_weight: float = 0.0,
        anchor_weight: float = 0.0,
        eps: float = 1e-6,
        color_space: str = "rgb",
        assume_srgb: bool = True,
        **kwargs,
    ) -> None:
        eps = require_eps(eps)
        self.weight = float(weight)
        self.compactness_weight = float(compactness_weight)
        self.anchor_weight = float(anchor_weight)
        self.eps = float(eps)
        self.color_space = str(color_space)
        self.assume_srgb = bool(assume_srgb)

        if self.color_space not in ("rgb", "oklab"):
            raise ValueError(f"color_space must be 'rgb' or 'oklab', got '{self.color_space}'")

        super().__init__(
            weight=self.weight,
            compactness_weight=self.compactness_weight,
            anchor_weight=self.anchor_weight,
            eps=self.eps,
            color_space=self.color_space,
            assume_srgb=self.assume_srgb,
            **kwargs,
        )

    def forward(self, rgb: Tensor, mask: Tensor, **_: Any) -> dict[str, Tensor]:
        """Compute foreground/background contrast loss.

        Parameters
        ----------
        rgb : Tensor
            RGB image tensor of shape [B, H, W, 3].
        mask : Tensor
            Segmentation mask of shape [B, H, W] where values > 0 are foreground.

        Returns
        -------
        dict[str, Tensor]
            Dictionary with a single key ``"loss"`` containing the scalar loss.
        """
        # Optionally convert to OKLab perceptual space
        if self.color_space == "oklab":
            from cuvis_ai.utils.color_spaces import rgb_to_oklab

            pixels = rgb_to_oklab(rgb.to(torch.float32), assume_srgb=self.assume_srgb)
        else:
            pixels = rgb.to(torch.float32)  # [B, H, W, 3]

        fg = (mask > 0).unsqueeze(-1).to(dtype=pixels.dtype)  # [B, H, W, 1]
        bg = 1.0 - fg

        fg_count = fg.sum(dim=(1, 2))  # [B, 1]
        bg_count = bg.sum(dim=(1, 2))  # [B, 1]
        valid = (fg_count.squeeze(-1) > 0) & (bg_count.squeeze(-1) > 0)  # [B]

        # Passthrough fallback (connected to model graph)
        if not valid.any():
            logger.warning(
                f"ForegroundContrastLoss: all frames skipped — "
                f"mask shape={list(mask.shape)}, dtype={mask.dtype}, "
                f"fg_pixels={(mask > 0).sum().item()}, "
                f"min={mask.min().item()}, max={mask.max().item()}"
            )
            return {"loss": 0.0 * rgb.sum()}

        # Masked means (vectorized)
        fg_sum = (pixels * fg).sum(dim=(1, 2))  # [B, 3]
        bg_sum = (pixels * bg).sum(dim=(1, 2))  # [B, 3]
        fg_mean = fg_sum / fg_count.clamp_min(1.0)  # [B, 3]
        bg_mean = bg_sum / bg_count.clamp_min(1.0)  # [B, 3]

        diff = fg_mean - bg_mean
        dist = torch.sqrt((diff * diff).sum(dim=-1) + self.eps)  # [B]
        frame_loss = -dist

        # Compactness (foreground variance): Var = E[x^2] - (E[x])^2
        if self.compactness_weight > 0.0:
            fg_sq_sum = ((pixels * pixels) * fg).sum(dim=(1, 2))  # [B, 3]
            ex2 = fg_sq_sum / fg_count.clamp_min(1.0)  # [B, 3]
            var = (ex2 - fg_mean * fg_mean).clamp_min(0.0).mean(dim=-1)  # [B]
            frame_loss = frame_loss + self.compactness_weight * var

        # Anti-gaming anchor: keep fg/bg means near the image mean
        if self.anchor_weight > 0.0:
            img_mean = pixels.mean(dim=(1, 2))  # [B, 3]
            anchor_pen = (fg_mean - img_mean).pow(2).mean(dim=-1) + (bg_mean - img_mean).pow(
                2
            ).mean(dim=-1)  # [B]
            frame_loss = frame_loss + self.anchor_weight * anchor_pen

        loss = self.weight * frame_loss[valid].mean()
        return {"loss": loss}


def _to_bchw_targets(logits: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
    """Convert BHWC logits to NCHW and squeeze a trailing target channel.

    ``logits`` ``[B, H, W, K]`` -> ``[B, K, H, W]``; ``targets`` ``[B, H, W, 1]``
    or ``[B, H, W]`` -> long ``[B, H, W]``.
    """
    logits = logits.permute(0, 3, 1, 2)
    if targets.dim() == 4 and targets.shape[-1] == 1:
        targets = targets[..., 0]
    return logits, targets.long()


def _soft_dice_loss(
    logits_bchw: Tensor,
    targets_bhw: Tensor,
    valid: Tensor,
    *,
    include_background: bool = True,
    eps: float = 1e-6,
) -> Tensor:
    """Soft Dice loss for binary (``K == 1``) or multiclass (``K > 1``) logits.

    ``logits_bchw`` is ``[B, K, H, W]``, ``targets_bhw`` an integer ``[B, H, W]`` label
    map whose ids other than the void pixels are classes of the logits (0 and 1 on one
    logit), and ``valid`` the bool ``[B, H, W]`` mask of the pixels that count: the others
    are excluded from both the prediction and the target. ``K == 1`` uses a
    sigmoid/binary formulation; ``K > 1`` uses softmax over one-hot targets. Dice is
    accumulated per class over the whole batch (batch Dice), not averaged per sample.
    When ``include_background`` is False, class 0 is dropped from the per-class mean
    (multiclass only). Returns ``1 - mean(dice)``.
    """
    num_classes = logits_bchw.shape[1]
    if num_classes == 1:
        probs = torch.sigmoid(logits_bchw)
        onehot = (targets_bhw == 1).unsqueeze(1).to(probs.dtype)
        cls = slice(0, 1)
    else:
        probs = torch.softmax(logits_bchw, dim=1)
        # A void pixel may hold any id: it enters the one-hot as class 0, then drops out.
        onehot = F.one_hot(targets_bhw.masked_fill(~valid, 0), num_classes)
        onehot = onehot.permute(0, 3, 1, 2).to(probs.dtype)
        cls = slice(0 if include_background else 1, num_classes)

    keep = valid.unsqueeze(1).to(probs.dtype)
    probs = probs * keep
    onehot = onehot * keep

    p = probs[:, cls]
    g = onehot[:, cls]
    dims = (0, 2, 3)  # sum over batch and spatial dims -> one Dice per class
    inter = (p * g).sum(dims)
    denom = p.sum(dims) + g.sum(dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


#: Port spec of per-pixel class logits, shared by the segmentation losses, metric and score.
SEG_LOGITS_SPEC = PortSpec(
    dtype=torch.float32,
    shape=(-1, -1, -1, -1),
    description="Per-pixel class logits [B, H, W, num_classes]",
)
_SEG_TARGETS_SPEC = PortSpec(
    dtype=torch.int32,
    shape=(-1, -1, -1),
    description="Integer class-index mask [B, H, W]; cast to int64 internally",
)
_SEG_LOSS_OUT_SPEC = PortSpec(dtype=torch.float32, shape=(), description="Scalar loss value")

#: The ``ignore_index`` default of the segmentation nodes: PyTorch's own, which no real mask holds.
VOID_LABEL_DEFAULT = -100
_INT64_MIN = -(2**63)


def require_ignore_index(value: Any) -> int:
    """Return ``value`` as the int ``ignore_index`` of a segmentation node, or raise ``ValueError``.

    A whole number written as text or as a float is converted; a boolean, a fraction and
    anything that is no number are refused (``int()`` turned ``True`` into the void label 1).
    """
    return require_int("ignore_index", value, _INT64_MIN)


def _fold_targets(targets: Tensor, ignore_index: int | None) -> Tensor:
    """Fold every target id above 1 into 1; keep ``ignore_index``.

    ``ignore_index=None`` is a node without a void label: every id above 1 folds.
    """
    folded = targets.clamp(max=1)
    if ignore_index is None:
        return folded
    return torch.where(targets == ignore_index, targets, folded)


def void_mask(
    name: str, targets: Tensor, ignore_index: int | None, *, num_classes: int | None
) -> Tensor:
    """The void pixels of an integer target mask, after a check of every other id.

    The void label rule the segmentation losses share. ``num_classes=None`` is a node that
    folds every id above 1 into 1 (``DiceLoss`` on one or two logits, ``CrossEntropyLoss`` and
    ``OHEMCrossEntropyLoss`` on two-class logits): the fold comes first and the void
    test second, so ``ignore_index=1`` makes every object id void, and every id from 0 up
    passes. With K classes the ids are compared as they are and have to lie in 0 to K-1. The
    void label itself may lie anywhere. ``ignore_index=None`` is a node without a void label:
    no pixel is void, and every id goes through the check. Returns a bool tensor of the shape
    of ``targets``. While torch traces (``torch.export``, ``torch.compile``) the id check is
    left out: it reads values out of the tensor, which a trace cannot hold.

    Raises
    ------
    ValueError
        For a target id other than ``ignore_index`` that is no class, naming ``name`` and the
        span of the ids. torch would otherwise stop with its own IndexError, or on CUDA with a
        device-side assert that ends the process's CUDA context.
    """
    # int64: torch wraps a Python int outside an int32 mask's range when it compares, so
    # 2**32 would equal 0.
    ids = targets.long()
    if ignore_index is None:
        void = torch.zeros_like(ids, dtype=torch.bool)
    elif num_classes is None:
        void = _fold_targets(ids, ignore_index) == ignore_index
    else:
        void = ids == ignore_index
    if torch.compiler.is_compiling():
        return void
    labeled = ids[~void]
    if labeled.numel() == 0:
        return void
    lowest, highest = (int(v) for v in torch.aminmax(labeled))
    void_label = f"the void label ignore_index={ignore_index}"
    if num_classes is None and lowest < 0:
        allowed = "no id" if ignore_index is None else f"only {void_label}"
        raise ValueError(
            f"{name}: target ids span {lowest} to {highest}, but {allowed} may be negative "
            "(ids above 1 fold into 1)"
        )
    if num_classes is not None and (lowest < 0 or highest >= num_classes):
        outside = "" if ignore_index is None else f", and only {void_label} may lie outside"
        raise ValueError(
            f"{name}: target ids span {lowest} to {highest}, outside 0 to {num_classes - 1} "
            f"({num_classes} classes){outside}"
        )
    return void


class DiceLoss(LossNode):
    """Soft Dice loss over dense segmentation logits.

    Consumes BHWC per-pixel class logits (last axis = classes; the class count
    is inferred at runtime, ``K == 1`` is treated as sigmoid binary, ``K > 1``
    as softmax multiclass over one-hot targets) plus an integer class-index
    mask, and emits a scalar loss ``1 - mean(dice)``. Dice is accumulated per
    class over the whole batch (nnU-Net-style batch Dice) rather than averaged
    per sample.

    The ids are read as in ``OHEMCrossEntropyLoss`` (``void_mask``): on one or two
    logits every target id above 1 folds into 1, so a COCO category-id mask trains as
    background against any object; on more classes the ids are class indices, and an
    id that is no class and not ``ignore_index`` raises ``ValueError``, as does a
    negative id on one or two logits.

    Parameters
    ----------
    weight : float, optional
        Scalar multiplier applied to the loss, for combining several losses
        (default: 1.0)
    ignore_index : int or None, optional
        Target value of void pixels, excluded from both prediction and target, or
        ``None`` for a mask without void pixels (default: -100, PyTorch's default). On
        one or two logits the fold comes first, so ``ignore_index=1`` makes every
        object id void.
    include_background : bool, optional
        Whether class 0 contributes to the per-class Dice mean; multiclass
        only (default: True). Disabling it is the standard choice for heavily
        imbalanced segmentation, where the background Dice term is saturated
        and dilutes the foreground signal.
    eps : float, optional
        Smoothing constant for the Dice ratio (default: 1e-6)

    Examples
    --------
    >>> dice = DiceLoss(weight=1.0, include_background=False)
    >>> loss = dice.forward(logits=logits_bhwk, targets=mask_bhw)["loss"]
    """

    _category = NodeCategory.LOSS
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.TRAINING,
            NodeTag.DIFFERENTIABLE,
            NodeTag.TORCH,
            NodeTag.SEGMENTATION,
        }
    )

    INPUT_SPECS = {"logits": SEG_LOGITS_SPEC, "targets": _SEG_TARGETS_SPEC}
    OUTPUT_SPECS = {"loss": _SEG_LOSS_OUT_SPEC}

    # eps: enforced by `require_eps` below.
    HPARAM_SPECS = {"eps": {"min": 0.0}}

    def __init__(
        self,
        weight: float = 1.0,
        ignore_index: int | None = VOID_LABEL_DEFAULT,
        include_background: bool = True,
        eps: float = 1e-6,
        **kwargs,
    ) -> None:
        eps = require_eps(eps)
        self.weight = float(weight)
        self.ignore_index = None if ignore_index is None else require_ignore_index(ignore_index)
        self.include_background = bool(include_background)
        self.eps = float(eps)
        super().__init__(
            weight=self.weight,
            ignore_index=self.ignore_index,
            include_background=self.include_background,
            eps=self.eps,
            **kwargs,
        )

    def forward(self, logits: Tensor, targets: Tensor, **_: Any) -> dict[str, Tensor]:
        """Compute the weighted soft Dice loss from BHWC logits and a mask.

        Parameters
        ----------
        logits : Tensor
            Per-pixel class logits [B, H, W, K]
        targets : Tensor
            Integer class-index mask [B, H, W] (a trailing singleton channel
            is squeezed)

        Returns
        -------
        dict[str, Tensor]
            Dictionary with "loss" key containing the scalar Dice loss

        Raises
        ------
        ValueError
            When a target id other than ``ignore_index`` is no class of the logits: a
            negative id, or on K > 2 classes an id of K or more.
        """
        logits_bchw, targets_bhw = _to_bchw_targets(logits, targets)
        num_classes = logits_bchw.shape[1]
        folds = num_classes <= 2
        void = void_mask(
            self.name,
            targets_bhw,
            self.ignore_index,
            num_classes=None if folds else num_classes,
        )
        if folds:
            targets_bhw = _fold_targets(targets_bhw, self.ignore_index)
        loss = _soft_dice_loss(
            logits_bchw,
            targets_bhw,
            ~void,
            include_background=self.include_background,
            eps=self.eps,
        )
        return {"loss": self.weight * loss}


class CrossEntropyLoss(LossNode):
    """Pixel-wise cross-entropy over dense segmentation logits (``K >= 2``).

    Consumes BHWC per-pixel class logits plus an integer class-index mask and
    emits a scalar loss. The class count is the logits' last axis; no
    ``num_classes`` hyperparameter is needed.

    The ids are read as in ``OHEMCrossEntropyLoss`` (``void_mask``): on two-class
    logits every target id above 1 folds into 1, so a COCO category-id mask trains as
    background against any object; on more classes the ids are class indices.

    Parameters
    ----------
    weight : float, optional
        Scalar multiplier applied to the loss (default: 1.0)
    class_weights : list of float or None, optional
        Per-class rescaling passed to ``F.cross_entropy``; helps with strong
        class imbalance such as small foreground objects (default: None)
    ignore_index : int, optional
        Target value of void pixels, which stay out of the loss (default: -100,
        PyTorch's default). On two-class logits the fold comes first, so
        ``ignore_index=1`` makes every object id void.

    Raises
    ------
    ValueError
        If the logits carry a single class channel (``K == 1``). Softmax over
        one logit is constant 1, so the loss would be identically zero; use
        ``DiceLoss`` or ``AnomalyBCEWithLogits`` for single-logit binary heads.
        Also when a target id other than ``ignore_index`` is no class of the
        logits: a negative id, or on K > 2 classes an id of K or more.

    Examples
    --------
    >>> ce = CrossEntropyLoss(class_weights=[0.1, 1.0])
    >>> loss = ce.forward(logits=logits_bhwk, targets=mask_bhw)["loss"]
    """

    _category = NodeCategory.LOSS
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.TRAINING,
            NodeTag.DIFFERENTIABLE,
            NodeTag.TORCH,
            NodeTag.SEGMENTATION,
        }
    )

    INPUT_SPECS = {"logits": SEG_LOGITS_SPEC, "targets": _SEG_TARGETS_SPEC}
    OUTPUT_SPECS = {"loss": _SEG_LOSS_OUT_SPEC}

    def __init__(
        self,
        weight: float = 1.0,
        class_weights: list[float] | None = None,
        ignore_index: int = VOID_LABEL_DEFAULT,
        **kwargs,
    ) -> None:
        self.weight = float(weight)
        self.class_weights = class_weights
        self.ignore_index = require_ignore_index(ignore_index)
        super().__init__(
            weight=self.weight,
            class_weights=class_weights,
            ignore_index=self.ignore_index,
            **kwargs,
        )
        if class_weights is not None:
            self.register_buffer("_class_weights", torch.tensor(class_weights, dtype=torch.float32))

    def forward(self, logits: Tensor, targets: Tensor, **_: Any) -> dict[str, Tensor]:
        """Compute the weighted cross-entropy from BHWC logits and a mask.

        Parameters
        ----------
        logits : Tensor
            Per-pixel class logits [B, H, W, K]
        targets : Tensor
            Integer class-index mask [B, H, W] (a trailing singleton channel
            is squeezed)

        Returns
        -------
        dict[str, Tensor]
            Dictionary with "loss" key containing the scalar cross-entropy
        """
        if logits.shape[-1] == 1:
            raise ValueError(
                "CrossEntropyLoss needs multiclass logits [B, H, W, K>=2]; softmax over a "
                "single logit is constant, so the loss would always be zero. Use DiceLoss or "
                "AnomalyBCEWithLogits for single-logit binary heads."
            )
        logits_bchw, targets_bhw = _to_bchw_targets(logits, targets)
        folds = logits_bchw.shape[1] == 2
        void = void_mask(
            self.name,
            targets_bhw,
            self.ignore_index,
            num_classes=None if folds else logits_bchw.shape[1],
        )
        if folds:
            targets_bhw = _fold_targets(targets_bhw, self.ignore_index)
        buf = getattr(self, "_class_weights", None)
        weights = buf.to(logits_bchw.dtype) if buf is not None else None
        per_pixel = F.cross_entropy(
            logits_bchw,
            targets_bhw,
            weight=weights,
            ignore_index=self.ignore_index,
            reduction="none",
        )
        # F.cross_entropy's mean: over the pixels that are not void, each counted with its class
        # weight; a void pixel counts 0, whatever the weight of the class its id would index.
        # Where that weighted count is exactly 0 (every pixel void, every valid pixel's class
        # weighted 0, or signed weights that cancel) it would divide by 0, so the loss is 0
        # instead, with a zero gradient. The sums run in at least float32: in float16 a frame of
        # more than 65504 pixels overflows them.
        acc = torch.promote_types(per_pixel.dtype, torch.float32)
        if weights is None:
            counted = (~void).to(acc)
        else:
            counted = weights.to(acc)[targets_bhw.masked_fill(void, 0)].masked_fill(void, 0)
        total = counted.sum()
        weighed = total != 0
        mean = per_pixel.to(acc).sum() / torch.where(weighed, total, torch.ones_like(total))
        loss = torch.where(weighed, mean, torch.zeros_like(mean)).to(per_pixel.dtype)
        return {"loss": self.weight * loss}


class OHEMCrossEntropyLoss(LossNode):
    """Cross-entropy with online hard-example mining (OHEM) on the background.

    Keeps every foreground pixel (class index ``> 0``) plus the hardest background pixels, the
    top ``k = min(max(ratio * max(n_fg, 1), min_kept), n_bg)`` by per-pixel loss, rounded
    down, and averages the cross-entropy over that kept set only. The model then has to learn
    the background pixels it still fires on, instead of letting the large majority of easy
    background pixels average the signal away. A batch without foreground still mines the
    hardest ``max(ratio, min_kept)`` background pixels. When nothing can be kept, the loss is
    the mean over the pixels that are not void, and 0 when every pixel is void.

    On two-class logits every target id above 1 folds into 1, so a COCO category-id mask trains
    as background against any object. Any other id that is no class of the logits and not
    ``ignore_index`` (a negative id, or on more than two classes an id of K or more) raises
    ``ValueError``. Not exportable: the kept set depends on the targets, so
    ``forward`` indexes with boolean masks and picks ``k`` from a count. A loss runs in training
    and evaluation only, outside any exported span.

    Parameters
    ----------
    weight : float, optional
        Scalar multiplier applied to the loss, for combining several losses (default: 1.0)
    ratio : float, optional
        Number of hard background pixels kept per foreground pixel (default: 3.0)
    min_kept : int, optional
        Lower bound on the number of background pixels kept, so batches with few or no
        foreground pixels still give a gradient (default: 4096)
    ignore_index : int, optional
        Target value of void pixels, which stay out of the loss, out of the foreground and
        background split and out of the kept set (default: -100, PyTorch's default). Set it to
        the void label, such as 255: on two-class logits any other id above 1 trains as
        foreground. On two-class logits 0 or 1 removes a class: with 0 every background pixel
        is void, with 1 every object id folds into the void label.

    Examples
    --------
    >>> ohem = OHEMCrossEntropyLoss(ratio=3.0, min_kept=4096, ignore_index=255)
    >>> loss = ohem.forward(logits=logits_bhwk, targets=mask_bhw)["loss"]
    """

    _category = NodeCategory.LOSS
    _tags = frozenset(
        {NodeTag.TRAINING, NodeTag.DIFFERENTIABLE, NodeTag.TORCH, NodeTag.SEGMENTATION}
    )

    INPUT_SPECS = {"logits": SEG_LOGITS_SPEC, "targets": _SEG_TARGETS_SPEC}
    OUTPUT_SPECS = {"loss": _SEG_LOSS_OUT_SPEC}
    HPARAM_SPECS = {"ratio": {"min": 0.0}, "min_kept": {"min": 0}}

    def __init__(
        self,
        weight: float = 1.0,
        ratio: float = 3.0,
        min_kept: int = 4096,
        ignore_index: int = VOID_LABEL_DEFAULT,
        **kwargs,
    ) -> None:
        self.weight = float(weight)
        self.ratio = require_finite("ratio", ratio)
        self.min_kept = require_int("min_kept", min_kept, 0)
        self.ignore_index = require_ignore_index(ignore_index)
        super().__init__(
            weight=self.weight,
            ratio=self.ratio,
            min_kept=self.min_kept,
            ignore_index=self.ignore_index,
            **kwargs,
        )

    def forward(self, logits: Tensor, targets: Tensor, **_: Any) -> dict[str, Tensor]:
        """Compute the weighted OHEM cross-entropy from BHWC logits and a mask.

        Parameters
        ----------
        logits : Tensor
            Per-pixel class logits [B, H, W, K]
        targets : Tensor
            Integer class-index mask [B, H, W] (a trailing singleton channel
            is squeezed)

        Returns
        -------
        dict[str, Tensor]
            Dictionary with "loss" key containing the scalar OHEM cross-entropy

        Raises
        ------
        ValueError
            When the logits have one channel, or a target id other than ``ignore_index`` is
            no class of the logits: a negative id, or on K > 2 classes an id of K or more.
        """
        if logits.shape[-1] == 1:
            raise ValueError(
                "OHEMCrossEntropyLoss needs multiclass logits [B, H, W, K>=2]; softmax over a "
                "single logit is constant, so the loss would always be zero. Use DiceLoss or "
                "AnomalyBCEWithLogits for single-logit binary heads."
            )
        logits_bchw, targets_bhw = _to_bchw_targets(logits, targets)
        folds = logits_bchw.shape[1] == 2
        void = void_mask(
            self.name,
            targets_bhw,
            self.ignore_index,
            num_classes=None if folds else logits_bchw.shape[1],
        )
        if folds:
            targets_bhw = _fold_targets(targets_bhw, self.ignore_index)
        per_pixel = F.cross_entropy(
            logits_bchw, targets_bhw, reduction="none", ignore_index=self.ignore_index
        )
        # Void pixels stay out of both sets: their per-pixel loss is 0 and would dilute the
        # kept set whenever k is clamped to the pool size (small crops).
        valid = ~void
        fg = (targets_bhw > 0) & valid
        fg_losses = per_pixel[fg]
        bg_losses = per_pixel[(~fg) & valid]
        # Clamped as a float, so a large finite ratio whose product overflows to inf keeps the
        # whole background instead of failing in int().
        k = int(min(max(self.ratio * max(fg_losses.numel(), 1), self.min_kept), bg_losses.numel()))
        kept = torch.cat([fg_losses, torch.topk(bg_losses, k).values])
        if kept.numel():
            loss = kept.mean()
        elif bool(valid.any()):
            loss = per_pixel[valid].mean()
        else:  # every pixel is void: their losses are 0, so the sum is a zero with a graph
            loss = per_pixel.sum()
        return {"loss": self.weight * loss}


__all__ = [
    "LossNode",
    "OrthogonalityLoss",
    "AnomalyBCEWithLogits",
    "CrossEntropyLoss",
    "DiceLoss",
    "OHEMCrossEntropyLoss",
    "MSEReconstructionLoss",
    "SelectorEntropyRegularizer",
    "SelectorDiversityRegularizer",
    "DeepSVDDSoftBoundaryLoss",
    "DistinctnessLoss",
    "ForegroundContrastLoss",
    "IoULoss",
]
