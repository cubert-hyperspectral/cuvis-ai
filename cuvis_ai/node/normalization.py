"""Differentiable normalization nodes for BHWC hyperspectral data.

This module provides a collection of normalization nodes designed for hyperspectral
imaging pipelines. All normalizers operate on BHWC format ([batch, height, width, channels])
and maintain gradient flow for end-to-end training.

Normalization strategies:

- **MinMaxNormalizer**: Scales data to [0, 1] range using min-max statistics
- **SigmoidNormalizer**: Applies sigmoid transformation with median centering
- **PerPixelUnitNorm**: L2 normalization per pixel across channels
- **IdentityNormalizer**: No-op passthrough for testing or baseline comparisons
- **SigmoidTransform**: General-purpose sigmoid for logits→probabilities
- **PercentileNormalizer**: Per-channel scaling to [0, 1] with a ``NormMode`` for any channel count
- **DisplayNormalizer**: sRGB gamma companding of a [0, 1] tensor for the false-RGB display path

**Why Normalize?**

Normalization is critical for stable anomaly detection and deep learning:

1. **Stable covariance estimation**: RX detectors require well-conditioned covariance matrices
2. **Gradient stability**: Prevents exploding/vanishing gradients during training
3. **Comparable scales**: Ensures different spectral ranges contribute equally
4. **Faster convergence**: Accelerates gradient-based optimization

**BHWC Format Requirement**

All normalizers expect BHWC input format. For HWC tensors, add batch dimension:

>>> hwc_tensor = torch.randn(256, 256, 61)  # [H, W, C]
>>> bhwc_tensor = hwc_tensor.unsqueeze(0)   # [1, H, W, C]
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

import torch
from cuvis_ai_schemas.enums import NodeCategory, NodeTag
from cuvis_ai_schemas.execution import InputStream
from cuvis_ai_schemas.pipeline import PortSpec
from torch import Tensor

from cuvis_ai.node._running_bounds import (
    RunningBounds,
    normalize_with_bounds,
    running_normalize,
)
from cuvis_ai_core.node import Node
from cuvis_ai_core.node.fit_utils import random_cap
from cuvis_ai_core.node.metric_utils import subsample_hw


class NormMode(StrEnum):
    """Normalization mode for percentile-based normalizers.

    Shared by :class:`PercentileNormalizer` and the channel selectors in
    :mod:`cuvis_ai.node.channel_selector` (which re-exports this enum).
    """

    PER_FRAME = "per_frame"
    RUNNING = "running"
    STATISTICAL = "statistical"


class _NormalizerBase(Node):
    """Base class for BHWC normalization nodes.

    Notes
    -----
    All normalization nodes in this module expect inputs in BHWC format
    ([batch, height, width, channels]). Callers are responsible for adding
    a batch dimension when working with HWC tensors (use `x.unsqueeze(0)`).

    Most subclasses are differentiable, but some keep fitted statistical state
    (e.g. :class:`MinMaxNormalizer` with running stats, :class:`PercentileNormalizer`)
    and update it under ``no_grad`` during ``forward``.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset({NodeTag.NORMALIZATION, NodeTag.PREPROCESSING, NodeTag.NUMPY})

    INPUT_SPECS = {
        "data": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Input data tensor to normalize (BHWC format)",
        )
    }

    OUTPUT_SPECS = {
        "normalized": PortSpec(
            dtype=torch.float32, shape=(-1, -1, -1, -1), description="Normalized output tensor"
        )
    }

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def forward(self, data: Tensor, **_: Any) -> dict[str, Tensor]:
        """Normalize input data (BHWC only).

        Parameters
        ----------
        data : Tensor
            Input tensor in BHWC format [B, H, W, C]

        Returns
        -------
        dict[str, Tensor]
            Dictionary with "normalized" key containing normalized tensor
        """
        normalized = self._normalize(data)
        return {"normalized": normalized}

    def _normalize(self, tensor: Tensor) -> Tensor:
        """Abstract normalization method to be implemented by subclasses.

        Parameters
        ----------
        tensor : Tensor
            Input tensor in BHWC format

        Returns
        -------
        Tensor
            Normalized tensor in BHWC format
        """
        raise NotImplementedError


class IdentityNormalizer(_NormalizerBase):
    """No-op normalizer; preserves incoming scores."""

    _category = NodeCategory.TRANSFORM
    _tags = frozenset({NodeTag.ONNX, NodeTag.NORMALIZATION, NodeTag.PREPROCESSING, NodeTag.NUMPY})

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

    def _normalize(self, tensor: Tensor) -> Tensor:
        """Return input tensor unchanged (identity transformation).

        Parameters
        ----------
        tensor : Tensor
            Input tensor

        Returns
        -------
        Tensor
            Same tensor as input
        """
        return tensor


class MinMaxNormalizer(_NormalizerBase):
    """Min-max normalization per sample and channel (keeps gradients).

    Scales data to [0, 1] range using (x - min) / (max - min) transformation.
    Can operate in two modes:

    1. **Per-sample normalization** (use_running_stats=False): min/max computed per batch
    2. **Global normalization** (use_running_stats=True): uses running statistics from
       statistical initialization

    Parameters
    ----------
    eps : float, optional
        Small constant for numerical stability, prevents division by zero (default: 1e-6)
    use_running_stats : bool, optional
        If True, use global min/max from statistical_initialization(). If False, compute
        min/max per batch during forward pass (default: True)
    max_initialization_frames : int or None, optional
        Cap on the number of frames (batch elements) consumed by
        statistical_initialization(): the final batch is sliced to the cap and the input
        stream is not iterated further. None uses the entire training stream (default: None)
    **kwargs : dict
        Additional arguments passed to Node base class

    Attributes
    ----------
    running_min : Tensor
        Global minimum value computed during statistical initialization
    running_max : Tensor
        Global maximum value computed during statistical initialization

    Examples
    --------
    >>> from cuvis_ai.node.normalization import MinMaxNormalizer
    >>> from cuvis_ai_core.training import StatisticalTrainer
    >>> import torch
    >>>
    >>> # Mode 1: Global normalization with statistical initialization
    >>> normalizer = MinMaxNormalizer(eps=1.0e-6, use_running_stats=True)
    >>> stat_trainer = StatisticalTrainer(pipeline=pipeline, datamodule=datamodule)
    >>> stat_trainer.fit()  # Computes global min/max from training data
    >>>
    >>> # Inference uses global statistics
    >>> output = normalizer.forward(data=hyperspectral_cube)
    >>> normalized = output["normalized"]  # [B, H, W, C], values in [0, 1]
    >>>
    >>> # Mode 2: Per-sample normalization (no initialization required)
    >>> normalizer_local = MinMaxNormalizer(use_running_stats=False)
    >>> output = normalizer_local.forward(data=hyperspectral_cube)
    >>> # Each sample normalized independently using its own min/max

    See Also
    --------
    cuvis_ai.node.pretreatments.standardize.Standardize : Z-score standardization
    SigmoidNormalizer : Sigmoid-based normalization
    docs/usecases/rx-statistical.md : RX pipeline with MinMaxNormalizer

    Notes
    -----
    Global normalization (use_running_stats=True) is recommended for RX detectors to
    ensure consistent scaling between training and inference. Per-sample normalization
    can be useful for real-time processing when training data is unavailable.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset({NodeTag.ONNX, NodeTag.NORMALIZATION, NodeTag.PREPROCESSING, NodeTag.NUMPY})

    TRAINABLE_BUFFERS = ("running_min", "running_max")

    # max_initialization_frames: enforced on the non-null value by `if
    # max_initialization_frames is not None and max_initialization_frames <= 0: raise
    # ValueError(...)` below.
    # eps: enforced by `if eps < 0` below.
    HPARAM_SPECS = {"eps": {"min": 0.0}, "max_initialization_frames": {"min": 1}}

    def __init__(
        self,
        eps: float = 1e-6,
        use_running_stats: bool = True,
        max_initialization_frames: int | None = None,
        **kwargs,
    ) -> None:
        eps = float(eps)
        if eps < 0:
            raise ValueError("eps must be >= 0")
        if max_initialization_frames is not None and max_initialization_frames <= 0:
            raise ValueError("max_initialization_frames must be None or a positive integer.")
        self.eps = float(eps)
        self.use_running_stats = use_running_stats
        self.max_initialization_frames = max_initialization_frames
        super().__init__(
            eps=eps,
            use_running_stats=use_running_stats,
            max_initialization_frames=max_initialization_frames,
            **kwargs,
        )

        # Running statistics for global normalization
        self.register_buffer("running_min", torch.tensor(float("nan")))
        self.register_buffer("running_max", torch.tensor(float("nan")))

        # Only require initialization when running stats are requested
        self._requires_initial_fit_override = self.use_running_stats

    def statistical_initialization(self, input_stream) -> None:
        """Compute global min/max from data iterator.

        Consumes at most ``max_initialization_frames`` frames when the cap is set: the
        final batch is sliced to the cap and the stream is not iterated further.

        Parameters
        ----------
        input_stream : InputStream
            Iterator yielding dicts matching INPUT_SPECS (port-based format)
            Expected format: {"data": tensor} where tensor is the scores/data
        """
        # Reset previous running statistics before recomputing.
        self.running_min.fill_(float("nan"))
        self.running_max.fill_(float("nan"))
        self._statistically_initialized = False

        all_mins = []
        all_maxs = []
        cap = self.max_initialization_frames
        frames_seen = 0

        for batch_data in input_stream:
            # Extract data from port-based dict
            x = batch_data.get("data")
            if x is not None:
                if cap is not None:
                    x = x[: cap - frames_seen]
                frames_seen += x.shape[0]
                # Flatten spatial dimensions
                flat = x.reshape(x.shape[0], -1)
                batch_min = flat.min()
                batch_max = flat.max()
                all_mins.append(batch_min)
                all_maxs.append(batch_max)
                if cap is not None and frames_seen >= cap:
                    break

        if not all_mins:
            raise RuntimeError(
                "MinMaxNormalizer.statistical_initialization() did not receive any data."
            )

        self.running_min.copy_(torch.stack(all_mins).min())
        self.running_max.copy_(torch.stack(all_maxs).max())
        self._statistically_initialized = True

    def _is_initialized(self) -> bool:
        """Check if running statistics have been initialized."""
        return not torch.isnan(self.running_min).item()

    def _normalize(self, tensor: Tensor) -> Tensor:
        """Apply min-max normalization to input tensor.

        Parameters
        ----------
        tensor : Tensor
            Input tensor in BHWC format

        Returns
        -------
        Tensor
            Normalized tensor with values in [0, 1] range
        """
        B, H, W, C = tensor.shape
        flat = tensor.reshape(B, -1, C)

        if self.use_running_stats:
            # Running-stats mode is strict: statistical initialization is required.
            # The check reads a Python bool out of a tensor (`.item()`), which
            # torch.export cannot trace; it only raises, so skipping it under
            # compilation changes nothing the traced graph computes. A node
            # exported before it was fitted bakes in NaN bounds instead of
            # raising; the exporter's own eager-versus-traced parity check
            # catches that case by comparing against this same raise on the
            # live node.
            if not torch.compiler.is_compiling() and (
                not self._is_initialized() or not self._statistically_initialized
            ):
                raise RuntimeError(
                    "MinMaxNormalizer requires statistical_initialization() before forward() "
                    "when use_running_stats=True."
                )
            mins = self.running_min
            maxs = self.running_max
            ranges = torch.clamp(maxs - mins, min=self.eps)
            scaled = (flat - mins) / ranges
        else:
            # Per-sample normalization
            mins = flat.min(dim=1, keepdim=True).values
            maxs = flat.max(dim=1, keepdim=True).values
            ranges = torch.clamp(maxs - mins, min=self.eps)
            scaled = (flat - mins) / ranges

        return scaled.reshape(B, H, W, C)


class SigmoidNormalizer(_NormalizerBase):
    """Median-centered sigmoid squashing per sample and channel.

    Applies sigmoid transformation centered at the median with standard deviation scaling:

        sigmoid((x - median) / std)

    Produces values in [0, 1] range with median mapped to 0.5.

    Parameters
    ----------
    std_floor : float, optional
        Minimum standard deviation threshold to prevent division by zero (default: 1e-6)
    **kwargs : dict
        Additional arguments passed to Node base class

    Examples
    --------
    >>> from cuvis_ai.node.normalization import SigmoidNormalizer
    >>> import torch
    >>>
    >>> # Create sigmoid normalizer
    >>> normalizer = SigmoidNormalizer(std_floor=1.0e-6)
    >>>
    >>> # Apply to hyperspectral data
    >>> data = torch.randn(4, 256, 256, 61)  # [B, H, W, C]
    >>> output = normalizer.forward(data=data)
    >>> normalized = output["normalized"]  # [4, 256, 256, 61], values in [0, 1]

    See Also
    --------
    MinMaxNormalizer : Min-max scaling to [0, 1]
    cuvis_ai.node.pretreatments.standardize.Standardize : Z-score standardization

    Notes
    -----
    Sigmoid normalization is robust to outliers because extreme values are squashed
    asymptotically to 0 or 1. This makes it suitable for data with heavy-tailed
    distributions or sporadic anomalies.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset({NodeTag.NORMALIZATION, NodeTag.PREPROCESSING, NodeTag.NUMPY})

    def __init__(self, std_floor: float = 1e-6, **kwargs) -> None:
        self.std_floor = float(std_floor)
        super().__init__(std_floor=std_floor, **kwargs)

    def _normalize(self, tensor: Tensor) -> Tensor:
        """Apply median-centered sigmoid normalization.

        Parameters
        ----------
        tensor : Tensor
            Input tensor in BHWC format

        Returns
        -------
        Tensor
            Sigmoid-normalized tensor with values in [0, 1]
        """
        B, H, W, C = tensor.shape
        flat = tensor.reshape(B, -1, C)
        medians = flat.median(dim=1, keepdim=True).values
        stds = flat.std(dim=1, unbiased=False, keepdim=True)
        stds = torch.clamp(stds, min=self.std_floor)
        normalized = torch.sigmoid((flat - medians) / stds)
        return normalized.reshape(B, H, W, C)


class SigmoidTransform(Node):
    """Applies sigmoid transformation to convert logits to probabilities [0,1].

    General-purpose sigmoid node for converting raw scores/logits to probability space.
    Useful for visualization or downstream nodes that expect bounded [0,1] values.

    Examples
    --------
    >>> sigmoid = SigmoidTransform()
    >>> # Route logits to both loss (raw) and visualization (sigmoid)
    >>> graph.connect(
    ...     (rx.scores, loss_node.predictions),  # Raw logits to loss
    ...     (rx.scores, sigmoid.data),           # Logits to sigmoid
    ...     (sigmoid.transformed, viz.scores),   # Probabilities to viz
    ... )
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset({NodeTag.ONNX, NodeTag.POSTPROCESSING, NodeTag.TORCH})

    INPUT_SPECS = {
        "data": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Input tensor (any shape)",
        )
    }

    OUTPUT_SPECS = {
        "transformed": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Sigmoid-transformed tensor",
        )
    }

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

    def forward(self, data: Tensor, **_: Any) -> dict[str, Tensor]:
        """Apply sigmoid transformation.

        Parameters
        ----------
        data : Tensor
            Input tensor

        Returns
        -------
        dict[str, Tensor]
            Dictionary with "transformed" key containing sigmoid output
        """
        return {"transformed": torch.sigmoid(data)}


class PerPixelUnitNorm(_NormalizerBase):
    """Per-pixel L2 normalization across channels, with or without mean-centering.

    With ``center=True`` (the default) each pixel's spectrum is mean-centered across
    channels before the division: ``z = x - mean(x)``, output ``z / max(||z||_2, eps)``.
    The output then does not change under a positive gain or a constant offset on the
    spectrum. With ``center=False`` the mean subtraction is skipped and the spectrum is
    divided by its own norm: ``x / max(||x||_2, eps)``. The output then does not change
    under a positive gain, and a constant offset stays in. Both statements hold for
    spectra whose norm stays above ``eps``. With ``center=True`` that norm is taken after
    the mean subtraction in float32, so a small spectral signal on a large constant level
    can cancel to zero there.

    Parameters
    ----------
    eps : float, optional
        Floor for the L2 norm in the denominator. It keeps the division finite for a
        spectrum whose norm is zero: a constant spectrum with ``center=True``, an
        all-zero spectrum with ``center=False`` (default: 1e-8).
    center : bool, optional
        Subtract each pixel's mean over the channels before the division (default: True).
    **kwargs : dict
        Additional arguments passed to Node base class.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset({NodeTag.ONNX, NodeTag.NORMALIZATION, NodeTag.PREPROCESSING, NodeTag.NUMPY})

    # eps: enforced by `if eps < 0` below.
    HPARAM_SPECS = {"eps": {"min": 0.0}}

    def __init__(self, eps: float = 1e-8, center: bool = True, **kwargs) -> None:
        eps = float(eps)
        if eps < 0:
            raise ValueError("eps must be >= 0")
        self.eps = float(eps)
        self.center = bool(center)
        super().__init__(eps=self.eps, center=self.center, **kwargs)

    def _normalize(self, tensor: Tensor) -> Tensor:
        """Apply per-pixel L2 normalization across channels.

        Parameters
        ----------
        tensor : Tensor
            Input tensor in BHWC format

        Returns
        -------
        Tensor
            L2-normalized tensor, mean-centered first when ``center`` is True.
        """
        B, H, W, C = tensor.shape
        flat = tensor.reshape(B, -1, C)
        if self.center:
            mu = flat.mean(dim=2, keepdim=True)
            centered = flat - mu
            l2 = centered.norm(p=2, dim=2, keepdim=True).clamp_min(self.eps)
            normalized = (centered / l2).reshape(B, H, W, C)
        else:
            l2 = flat.norm(p=2, dim=2, keepdim=True).clamp_min(self.eps)
            normalized = (flat / l2).reshape(B, H, W, C)
        return normalized


_STATISTICAL_FITS = ("batch_bounds", "pooled")
_CLAMPS = ("both", "floor", "none")


def _sorted_quantiles(values: Tensor, quantiles: tuple[float, ...]) -> list[Tensor]:
    """Linear-interpolation quantiles of a 1-D tensor from one sort (numpy's default method).

    The interpolation position ``q * (n - 1)`` is cast to the tensor's dtype before the floor,
    the ceil and the interpolation weight are taken, as the percentile stretch this replaces did.
    Keep it that way: a position kept in double precision gives other bounds whenever float32
    rounds it to a whole number.
    """
    n = values.numel()
    ordered, _ = torch.sort(values)
    out = []
    for q in quantiles:
        pos = torch.tensor(q * (n - 1), dtype=ordered.dtype, device=ordered.device)
        lo = pos.floor().long().clamp(0, n - 1)
        hi = pos.ceil().long().clamp(0, n - 1)
        out.append(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo.to(ordered.dtype)))
    return out


class PercentileNormalizer(_NormalizerBase):
    """Per-channel normalization to ``[0, 1]`` for BHWC data of any channel count.

    Extracted from ``ChannelSelectorBase`` so band selection and display
    normalization are separate, composable steps. Operates on any channel count
    ``C`` (fixed at construction via ``n_channels``). Does **not** apply sRGB
    gamma; chain :class:`DisplayNormalizer` after it for the false-RGB display
    path. ML / n-channel callers use this node alone.

    Modes (``norm_mode``):

    - ``per_frame``: per frame and channel between the absolute min and max; no inter-frame state.
    - ``statistical``: global percentile bounds precomputed via ``StatisticalTrainer``.
    - ``running`` (default): the first ``running_warmup_frames`` frames use per-frame
      percentile normalization while accumulating global percentile bounds (min-of-lows,
      max-of-highs); afterwards those bounds are used, frozen after
      ``freeze_running_bounds_after_frames`` frames. Bounds update on every frame including
      inference, which live false-RGB video relies on; the freeze guards late drift.

    In ``per_frame`` mode, ``per_frame_quantiles`` takes the frame's ``quantile_low`` /
    ``quantile_high`` quantiles instead of its min and max (clipping outliers such as specular
    highlights), and ``joint_channels`` takes one pair of bounds over all channels together, which
    keeps the ratios between the channels (a false-RGB image keeps its colours).

    Parameters
    ----------
    n_channels : int
        Channel count ``C`` of the input. Sizes the per-channel bound buffers.
    norm_mode : str | NormMode
        Normalization mode. Default ``running``.
    freeze_running_bounds_after_frames : int | None
        Stop updating ``running`` bounds after this many frames. Default ``20``;
        ``None`` keeps unbounded accumulation.
    running_warmup_frames : int
        Frames to normalize per-frame while accumulating bounds. Default ``10``.
    quantile_low, quantile_high : float
        Percentile bounds (fractions) for ``running`` / ``statistical`` modes.
        Default ``0.005`` / ``0.995``.
    eps : float
        Floor for the ``(max - min)`` denominator. Default ``1e-8``.
    per_frame_quantiles : bool
        ``per_frame`` only: bounds from the frame's ``quantile_low`` / ``quantile_high``
        quantiles (linear interpolation, numpy's default method) instead of its min and max.
        Default ``False``.
    joint_channels : bool
        ``per_frame`` only: one pair of bounds per frame over all channels together instead of
        one pair per channel. Default ``False``.
    quantize_levels : int | None
        Truncate the output to this many levels, ``floor(x * levels) / levels``, exactly as
        casting a ``[0, 1]`` image to ``uint8`` does for ``255``; any mode. Default ``None``
        keeps the float values.
    statistical_fit : str
        ``statistical`` only: ``"batch_bounds"`` (default) takes the quantiles of every fit batch
        and keeps the lowest low and the highest high. ``"pooled"`` pools the values of all fit
        batches (every ``fit_subsample``-th pixel in both axes, at most ``max_fit_values`` rows
        by a seeded random cap) and takes the quantiles of the pool once, so one extreme batch
        does not set the range.
    fit_subsample, max_fit_values, seed : int
        The pooled fit's spatial stride, row cap and cap seed. Defaults ``4``, ``4_000_000``
        and ``0``; another value raises unless ``statistical_fit="pooled"``.
    clamp : str
        ``statistical`` only: ``"both"`` (default) clamps the output to ``[0, 1]``, ``"floor"``
        only at 0 and ``"none"`` not at all. Without the upper clamp a value far above the
        fitted range keeps its rank, so maps fitted on their normal range stay comparable
        across detectors.
    invert : bool
        ``statistical`` only: fit and normalise ``-x`` instead of ``x``, for maps where higher
        means more normal (a log-likelihood), so the output rises with the anomaly. Default
        ``False``.

    Ports
    -----
    INPUT_SPECS
        ``data`` : float32, shape (-1, -1, -1, -1), BHWC tensor with ``C == n_channels``.
    OUTPUT_SPECS
        ``normalized`` : float32, shape (-1, -1, -1, -1), same shape, values in ``[0, 1]``.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset({NodeTag.ONNX, NodeTag.NORMALIZATION, NodeTag.PREPROCESSING, NodeTag.NUMPY})

    # n_channels: enforced by `n_channels < 1` below.
    # statistical_fit, clamp: enforced by `if statistical_fit not in _STATISTICAL_FITS` and
    # `if clamp not in _CLAMPS` below.
    # fit_subsample, max_fit_values, seed: enforced by the per-name floor loop below.
    # Which norm_mode and statistical_fit each of these applies to is a rule across
    # parameters and has no entry.
    # quantize_levels: enforced on the non-null value by `quantize_levels < 1` below.
    # freeze_running_bounds_after_frames: enforced on the non-null value by
    # `freeze_running_bounds_after_frames < 1` below.
    # running_warmup_frames: enforced by `running_warmup_frames < 0` below.
    # quantile_low, quantile_high: the outer limits of
    # `0 <= quantile_low < quantile_high <= 1` below. That the low one has to lie under the
    # high one is a rule across parameters and has no entry.
    # eps: enforced by `if eps < 0` below.
    HPARAM_SPECS = {
        "eps": {"min": 0.0},
        "n_channels": {"min": 1},
        "quantile_low": {"min": 0.0},
        "quantile_high": {"max": 1.0},
        "statistical_fit": {"choices": list(_STATISTICAL_FITS)},
        "clamp": {"choices": list(_CLAMPS)},
        "fit_subsample": {"min": 1},
        "max_fit_values": {"min": 2},
        "seed": {"min": 0},
        "quantize_levels": {"min": 1},
        "freeze_running_bounds_after_frames": {"min": 1},
        "running_warmup_frames": {"min": 0},
    }

    def __init__(
        self,
        n_channels: int,
        norm_mode: str | NormMode = NormMode.RUNNING,
        freeze_running_bounds_after_frames: int | None = 20,
        running_warmup_frames: int = 10,
        quantile_low: float = 0.005,
        quantile_high: float = 0.995,
        eps: float = 1e-8,
        per_frame_quantiles: bool = False,
        joint_channels: bool = False,
        quantize_levels: int | None = None,
        statistical_fit: str = "batch_bounds",
        fit_subsample: int = 4,
        max_fit_values: int = 4_000_000,
        seed: int = 0,
        clamp: str = "both",
        invert: bool = False,
        **kwargs: Any,
    ) -> None:
        eps = float(eps)
        if eps < 0:
            raise ValueError("eps must be >= 0")
        if isinstance(n_channels, bool) or not isinstance(n_channels, int) or n_channels < 1:
            raise ValueError("PercentileNormalizer: n_channels must be an integer >= 1")
        norm_mode = NormMode(norm_mode)
        if statistical_fit not in _STATISTICAL_FITS:
            raise ValueError(
                f"PercentileNormalizer: statistical_fit must be one of {_STATISTICAL_FITS}, "
                f"got {statistical_fit!r}"
            )
        if clamp not in _CLAMPS:
            raise ValueError(f"PercentileNormalizer: clamp must be one of {_CLAMPS}, got {clamp!r}")
        if not isinstance(invert, bool):
            raise ValueError("PercentileNormalizer: invert must be a bool")
        for name, value, low in (
            ("fit_subsample", fit_subsample, 1),
            ("max_fit_values", max_fit_values, 2),
            ("seed", seed, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(f"PercentileNormalizer: {name} must be an integer >= {low}")
        if norm_mode != NormMode.STATISTICAL:
            for name, value, default in (
                ("statistical_fit", statistical_fit, "batch_bounds"),
                ("clamp", clamp, "both"),
                ("invert", invert, False),
            ):
                if value != default:
                    raise ValueError(
                        f"PercentileNormalizer: {name} applies to norm_mode='statistical' only"
                    )
        if statistical_fit != "pooled":
            for name, value, default in (
                ("fit_subsample", fit_subsample, 4),
                ("max_fit_values", max_fit_values, 4_000_000),
                ("seed", seed, 0),
            ):
                if value != default:
                    raise ValueError(
                        f"PercentileNormalizer: {name} applies to statistical_fit='pooled' only"
                    )
        for flag_name, flag in (
            ("per_frame_quantiles", per_frame_quantiles),
            ("joint_channels", joint_channels),
        ):
            if not isinstance(flag, bool):
                raise ValueError(f"PercentileNormalizer: {flag_name} must be a bool")
            if flag and norm_mode != NormMode.PER_FRAME:
                raise ValueError(
                    f"PercentileNormalizer: {flag_name} applies to norm_mode='per_frame' only"
                )
        if quantize_levels is not None and (
            isinstance(quantize_levels, bool)
            or not isinstance(quantize_levels, int)
            or quantize_levels < 1
        ):
            raise ValueError(
                "PercentileNormalizer: quantize_levels must be an integer >= 1 or None"
            )
        if freeze_running_bounds_after_frames is not None and (
            isinstance(freeze_running_bounds_after_frames, bool)
            or not isinstance(freeze_running_bounds_after_frames, int)
            or freeze_running_bounds_after_frames < 1
        ):
            raise ValueError("freeze_running_bounds_after_frames must be an integer >= 1 or None")
        if (
            isinstance(running_warmup_frames, bool)
            or not isinstance(running_warmup_frames, int)
            or running_warmup_frames < 0
        ):
            raise ValueError("running_warmup_frames must be an integer >= 0")
        if not 0.0 <= float(quantile_low) < float(quantile_high) <= 1.0:
            raise ValueError("PercentileNormalizer: require 0 <= quantile_low < quantile_high <= 1")

        self.n_channels = int(n_channels)
        self.norm_mode = norm_mode
        self.freeze_running_bounds_after_frames = freeze_running_bounds_after_frames
        self.running_warmup_frames = int(running_warmup_frames)
        self.quantile_low = float(quantile_low)
        self.quantile_high = float(quantile_high)
        self.eps = float(eps)
        self.per_frame_quantiles = per_frame_quantiles
        self.joint_channels = joint_channels
        self.quantize_levels = quantize_levels
        self.statistical_fit = statistical_fit
        self.fit_subsample = fit_subsample
        self.max_fit_values = max_fit_values
        self.seed = seed
        self.clamp = clamp
        self.invert = invert

        super().__init__(
            n_channels=self.n_channels,
            norm_mode=str(norm_mode),
            freeze_running_bounds_after_frames=freeze_running_bounds_after_frames,
            running_warmup_frames=self.running_warmup_frames,
            quantile_low=self.quantile_low,
            quantile_high=self.quantile_high,
            eps=self.eps,
            per_frame_quantiles=self.per_frame_quantiles,
            joint_channels=self.joint_channels,
            quantize_levels=self.quantize_levels,
            statistical_fit=self.statistical_fit,
            fit_subsample=self.fit_subsample,
            max_fit_values=self.max_fit_values,
            seed=self.seed,
            clamp=self.clamp,
            invert=self.invert,
            **kwargs,
        )

        # Per-channel bounds + frame counter persist in state_dict (so warmup /
        # freeze survive a reload) but are deliberately NOT in TRAINABLE_BUFFERS:
        # they are fitted display statistics, and a gradient-learned bound could
        # violate lo < hi and turn normalization into an unconstrained transform.
        self.register_buffer("running_min", torch.full((self.n_channels,), float("nan")))
        self.register_buffer("running_max", torch.full((self.n_channels,), float("nan")))
        self.register_buffer("_norm_frame_count", torch.zeros((), dtype=torch.long))

        # Only the statistical path needs a fit pass; running / per_frame do not.
        self._requires_initial_fit_override = self.norm_mode == NormMode.STATISTICAL

    def _fitted(self) -> bool:
        """Whether per-channel bounds have been populated (non-NaN)."""
        return not bool(torch.isnan(self.running_min).any())

    def _per_frame_minmax(self, data: Tensor) -> Tensor:
        """Per-batch, per-channel absolute min/max to ``[0, 1]``."""
        lo = data.amin(dim=(1, 2), keepdim=True)
        hi = data.amax(dim=(1, 2), keepdim=True)
        denom = (hi - lo).clamp_min(self.eps)
        return ((data - lo) / denom).clamp_(0.0, 1.0)

    def _frame_bounds(self, values: Tensor) -> tuple[Tensor, Tensor]:
        """Low and high bound of one frame's values (1-D): quantiles or min and max."""
        if self.per_frame_quantiles:
            lo, hi = _sorted_quantiles(values, (self.quantile_low, self.quantile_high))
            return lo, hi
        return values.amin(), values.amax()

    def _per_frame_bounds(self, data: Tensor) -> Tensor:
        """Frame by frame to ``[0, 1]`` between per-channel or joint bounds of that frame."""
        frames = []
        for frame in data:  # [H, W, C]
            if self.joint_channels:
                lo, hi = self._frame_bounds(frame.reshape(-1))
            else:
                columns = frame.reshape(-1, frame.shape[-1])
                pairs = [self._frame_bounds(columns[:, c]) for c in range(columns.shape[1])]
                lo = torch.stack([pair[0] for pair in pairs])
                hi = torch.stack([pair[1] for pair in pairs])
            frames.append(((frame - lo) / (hi - lo).clamp_min(self.eps)).clamp(0.0, 1.0))
        return torch.stack(frames, dim=0)

    @torch.no_grad()
    def _running_normalize(self, data: Tensor) -> Tensor:
        """Warmup + min/max percentile accumulation hybrid normalization, one step per frame.

        Same timeline as ``ChannelSelectorBase``: each frame of the batch counts once, warmup
        frames use their own percentiles, later frames the accumulated bounds, and the bounds
        freeze after ``freeze_running_bounds_after_frames`` frames whatever the batch size.
        """
        bounds = RunningBounds(
            self.running_min,
            self.running_max,
            self._norm_frame_count,
            warmup_frames=self.running_warmup_frames,
            freeze_after_frames=self.freeze_running_bounds_after_frames,
        )
        return running_normalize(
            data,
            bounds,
            quantile_low=self.quantile_low,
            quantile_high=self.quantile_high,
            eps=self.eps,
        )

    def _statistical_normalize(self, tensor: Tensor) -> Tensor:
        """Scale by the fitted bounds, clamped to ``[0, 1]``, at 0 only, or not at all."""
        if self.clamp == "both":
            return normalize_with_bounds(tensor, self.running_min, self.running_max, self.eps)
        out = (tensor - self.running_min) / (self.running_max - self.running_min).clamp_min(
            self.eps
        )
        return out.clamp_min(0.0) if self.clamp == "floor" else out

    def _normalize(self, tensor: Tensor) -> Tensor:
        """Dispatch on ``norm_mode`` (raises on channel mismatch / unfitted statistical)."""
        if tensor.shape[-1] != self.n_channels:
            raise ValueError(
                f"PercentileNormalizer expected {self.n_channels} channels, got {tensor.shape[-1]}"
            )
        if self.norm_mode == NormMode.STATISTICAL:
            # The fitted check reads the bounds' NaN state into a Python bool, which
            # torch.export cannot trace; it only raises, so skipping it under
            # compilation changes nothing the traced graph computes. Exporting
            # before the node is fitted bakes in NaN bounds instead of raising; the
            # exporter's own eager-versus-traced parity check catches that case by
            # comparing against this same raise on the live node.
            if not torch.compiler.is_compiling() and not self._fitted():
                raise RuntimeError(
                    "PercentileNormalizer: statistical mode requires "
                    "statistical_initialization() before forward()"
                )
            out = self._statistical_normalize(-tensor if self.invert else tensor)
        elif self.norm_mode == NormMode.RUNNING:
            out = self._running_normalize(tensor)
        elif self.per_frame_quantiles or self.joint_channels:
            out = self._per_frame_bounds(tensor)
        else:
            out = self._per_frame_minmax(tensor)
        if self.quantize_levels is not None:
            out = torch.floor(out * self.quantize_levels) / self.quantize_levels
        return out

    def statistical_initialization(self, input_stream: InputStream) -> None:
        """Fit global per-channel percentile bounds across the dataset.

        ``statistical_fit="batch_bounds"`` keeps the established min-of-batch-lows /
        max-of-batch-highs accumulation (batch-order sensitive); ``"pooled"`` takes the
        quantiles of the pooled, subsampled and capped values once.
        """
        if self.statistical_fit == "pooled":
            self._pooled_fit(input_stream)
            return
        for batch_data in input_stream:
            data = batch_data["data"]
            flat = data.reshape(-1, self.n_channels).float()
            if self.invert:
                flat = -flat
            frame_lo = torch.quantile(flat, self.quantile_low, dim=0)
            frame_hi = torch.quantile(flat, self.quantile_high, dim=0)
            if torch.isnan(self.running_min).any():
                self.running_min.copy_(frame_lo)
                self.running_max.copy_(frame_hi)
            else:
                torch.minimum(self.running_min, frame_lo, out=self.running_min)
                torch.maximum(self.running_max, frame_hi, out=self.running_max)
        if torch.isnan(self.running_min).any():
            raise RuntimeError("PercentileNormalizer.statistical_initialization received no data")

    @torch.no_grad()
    def _pooled_fit(self, input_stream: InputStream) -> None:
        """Quantiles of the pooled values of all fit batches (subsampled, seeded cap)."""
        generator = torch.Generator().manual_seed(self.seed)
        chunks: list[Tensor] = []
        total = 0
        for batch_data in input_stream:
            data = batch_data.get("data") if isinstance(batch_data, dict) else None
            if data is None:
                continue
            if data.shape[-1] != self.n_channels:
                raise ValueError(
                    f"PercentileNormalizer expected {self.n_channels} channels, "
                    f"got {data.shape[-1]}"
                )
            values = subsample_hw(data, self.fit_subsample).reshape(-1, self.n_channels).float()
            chunks.append(-values if self.invert else values)
            total += values.shape[0]
            if total > 2 * self.max_fit_values:  # bound the memory while streaming
                chunks = [random_cap(torch.cat(chunks, dim=0), self.max_fit_values, generator)]
                total = chunks[0].shape[0]
        if not chunks:
            raise RuntimeError("PercentileNormalizer.statistical_initialization received no data")
        pool = random_cap(torch.cat(chunks, dim=0), self.max_fit_values, generator)
        if pool.shape[0] < 2:
            raise RuntimeError(
                "PercentileNormalizer.statistical_initialization needs at least 2 values"
            )
        q = torch.tensor(
            [self.quantile_low, self.quantile_high], dtype=pool.dtype, device=pool.device
        )
        bounds = torch.quantile(pool, q, dim=0)  # [2, C], linear interpolation
        self.running_min.copy_(bounds[0])
        self.running_max.copy_(bounds[1])


class DisplayNormalizer(_NormalizerBase):
    """Apply sRGB gamma companding (IEC 61966-2-1) to a ``[0, 1]`` BHWC tensor.

    The stateless display-encoding companion to :class:`PercentileNormalizer`:
    chain it after the normalizer on the false-RGB display path
    (``selector -> PercentileNormalizer -> DisplayNormalizer``) to lift midtones
    so images look natural on standard displays. ML / n-channel paths skip it.

    Ports
    -----
    INPUT_SPECS
        ``data`` : float32, shape (-1, -1, -1, -1), BHWC tensor, values in ``[0, 1]``.
    OUTPUT_SPECS
        ``normalized`` : float32, shape (-1, -1, -1, -1), sRGB gamma-encoded, ``[0, 1]``.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset({NodeTag.ONNX, NodeTag.NORMALIZATION, NodeTag.PREPROCESSING, NodeTag.NUMPY})

    def _normalize(self, tensor: Tensor) -> Tensor:
        """sRGB companding: linear ``[0, 1]`` -> gamma-encoded ``[0, 1]``."""
        low = 12.92 * tensor
        high = 1.055 * tensor.clamp_min(1e-10).pow(1.0 / 2.4) - 0.055
        return torch.where(tensor <= 0.0031308, low, high)


__all__ = [
    "DisplayNormalizer",
    "IdentityNormalizer",
    "MinMaxNormalizer",
    "NormMode",
    "PercentileNormalizer",
    "SigmoidNormalizer",
    "SigmoidTransform",
    "PerPixelUnitNorm",
]
