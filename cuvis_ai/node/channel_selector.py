"""Channel selector nodes for HSI to RGB conversion.

This module provides port-based nodes for selecting spectral channels from
hyperspectral cubes and composing RGB images for downstream processing
(e.g., with AdaCLIP).

**Selectors** gate/reweight individual channels independently:
``output[c] = weight[c] * input[c]`` (diagonal operation, preserves channel count).

For cross-channel linear projection (full matrix, reduces channel count),
see :mod:`cuvis_ai.node.channel_mixer`.

Normalization design
--------------------
All channel selectors share a common RGB normalization strategy in
``ChannelSelectorBase``, controlled by ``NormMode``:

- **Percentile bounds** (not absolute min/max): SpectralRadiance data contains
  outlier pixels whose absolute max can be 10x the median, compressing 99% of
  the image into the bottom of the brightness range. Using the 0.5th / 99.5th
  percentile clips these outliers and preserves visual dynamic range.

- **Per-channel [3] bounds**: Separate min/max per R/G/B channel preserves
  colour balance. A single scalar bound would distort hue if one channel has a
  wider range than the others.

- **Three modes** (``NormMode``):
  ``running`` (default) — warmup + percentile accumulation with optional freeze.
      The first warmup frames use per-frame normalization (visually good
      immediately) while accumulating global bounds. After warmup, accumulated
      bounds are used. By default, accumulation is frozen after 20 frames to
      prevent late outliers from changing brightness; set
      ``freeze_running_bounds_after_frames=None`` to keep legacy unbounded
      accumulation.
  ``statistical`` — pre-computed global percentiles via ``StatisticalTrainer``.
      Use when exact global stats matter and a full first pass is acceptable.
  ``per_frame`` — each frame normalized independently; no inter-frame state.
      Use for unrelated images or single-frame pipelines.

- **Why warmup + accumulation** (not EMA): Exponential moving averages have
  recency bias — for long videos the early-frame statistics are forgotten.
  Min/max accumulation bounds only ever *expand* (min-of-lows, max-of-highs)
  during the accumulation window, giving stable normalization without recency
  drift. The warmup period ensures the first few frames look natural before
  enough data has been accumulated.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from cuvis_ai_schemas.enums import NodeCategory, NodeTag
from cuvis_ai_schemas.execution import Context, InputStream
from cuvis_ai_schemas.pipeline import PortSpec
from loguru import logger
from scipy.ndimage import laplace
from sklearn.metrics import roc_auc_score
from torch import Tensor

from cuvis_ai.node._checks import require_eps, require_finite, require_numbers
from cuvis_ai.node._running_bounds import (
    RunningBounds,
    normalize_with_bounds,
    per_frame_quantiles,
    running_normalize,
)
from cuvis_ai.node.colormap import render_scalar_hsv_colormap
from cuvis_ai.node.normalization import NormMode
from cuvis_ai.utils.welford import WelfordAccumulator
from cuvis_ai_core.node import Node

# ``NormMode`` now lives in :mod:`cuvis_ai.node.normalization` alongside
# ``PercentileNormalizer`` / ``DisplayNormalizer``; it is re-exported here so the
# in-selector normalization API stays backward compatible. New pipelines should
# stack a ``PercentileNormalizer`` (+ ``DisplayNormalizer`` for false-RGB) after
# the selector instead of relying on the selector's built-in normalization.


def _wavelengths_tensor(wavelengths: Any, device: torch.device) -> torch.Tensor:
    """``wavelengths`` as a 1D float32 tensor on ``device``; a leading batch axis of one is dropped."""
    wavelengths_t = torch.as_tensor(wavelengths)
    if wavelengths_t.ndim == 2:
        wavelengths_t = wavelengths_t[0]
    if wavelengths_t.ndim != 1:
        raise ValueError(f"Expected 1D wavelengths [C], got shape {tuple(wavelengths_t.shape)}")
    return wavelengths_t.to(device=device, dtype=torch.float32)


def _wavelengths_array(wavelengths: Any) -> np.ndarray:
    """``wavelengths`` as a 1D float32 array; a leading batch axis of one is dropped."""
    wavelengths_np = np.asarray(wavelengths, dtype=np.float32)
    if wavelengths_np.ndim == 2:
        wavelengths_np = wavelengths_np[0]
    if wavelengths_np.ndim != 1:
        raise ValueError(f"Expected 1D wavelengths [C], got shape {wavelengths_np.shape}")
    return wavelengths_np.ravel()


def _safe_denominator(denominator: torch.Tensor, eps: float) -> torch.Tensor:
    """``denominator`` with every entry of magnitude at most ``eps`` replaced by ``eps``."""
    return torch.where(denominator.abs() > eps, denominator, torch.full_like(denominator, eps))


def _render_hsv_index(
    index_image: torch.Tensor, colormap_min: float, colormap_range: float
) -> torch.Tensor:
    """Map a scalar index image to RGB with the Blood_OXY HSV colormap over ``[min, min + range]``."""
    normalized = ((index_image - colormap_min) / colormap_range).clamp(0.0, 1.0)
    return render_scalar_hsv_colormap(normalized)


# The five ChannelSelectorBase.__init__ hparams that drive the base normalisation.
_BASE_NORMALIZATION_KEYS = (
    "norm_mode",
    "apply_gamma",
    "freeze_running_bounds_after_frames",
    "running_warmup_frames",
    "normalize_output",
)


class ChannelSelectorBase(Node):
    """Base class for hyperspectral band selection strategies.

    This base class defines the common input/output ports for band selection
    nodes and provides shared percentile-based RGB normalization (see module
    docstring for design rationale).

    Subclasses should implement ``forward()`` and ``_compute_raw_rgb()`` (the
    latter is used by ``statistical_initialization`` and ``_running_normalize``).

    Parameters
    ----------
    norm_mode : str | NormMode
        RGB normalization mode.  Default ``NormMode.RUNNING``.
    apply_gamma : bool
        Apply sRGB gamma curve after normalization.  Default ``True``.
        Lifts midtones so linear [0, 1] values appear natural on standard
        displays.
    freeze_running_bounds_after_frames : int | None
        When ``norm_mode='running'``, stop updating ``running_min/running_max``
        after this many frames. ``None`` keeps legacy behavior (never
        freeze). Default ``20``.
    running_warmup_frames : int
        Number of initial ``running`` frames to normalize per-frame while
        collecting bounds. Set to ``0`` for fully stable live rendering from
        the first frame. Default ``10``. The frame counter is saved with the
        node's weights, so a checkpoint restored for inference does not warm
        up again or move its bounds; checkpoints written before the counter
        was saved are treated as warm and frozen on load.
    normalize_output : bool
        Apply the normalisation above to the composed bands. Default ``True``.
        With ``False`` the raw composed bands come back as ``rgb_image`` (in the
        cube's own range), the running bounds and the frame counter do not move,
        no gamma is applied and no fit pass is scheduled for the bounds (the
        supervised selectors still run their fit to pick the bands), so
        ``norm_mode``, ``apply_gamma``, ``running_warmup_frames`` and
        ``freeze_running_bounds_after_frames`` no longer change the output; the
        existing constructor validation still applies (``FixedWavelengthSelector``
        still rejects ``running`` and ``statistical`` for n != 3). Use it when an
        upstream node (for example ``MinMaxNormalizer``) already scaled the cube
        and a second rescaling is unwanted; ``band_info["normalized_output"]``
        reports the value. Anything but a bool raises ``ValueError`` on the
        selectors that use this normalisation.

        Selectors that render their own output (``FastRGBSelector``, the
        normalised-difference and the vegetation index selectors) never use this
        normalisation: for them the five hparams above are neither applied, saved
        nor shown, and a passed value that differs from the class default is
        dropped with one warning.

    Ports
    -----
    INPUT_SPECS
        ``cube`` : float32, shape (-1, -1, -1, -1)
            Hyperspectral cube in BHWC format.
        ``wavelengths`` : float32, shape (-1,)
            Wavelength array in nanometers.
    OUTPUT_SPECS
        ``rgb_image`` : float32, shape (-1, -1, -1, 3)
            Composed RGB image in BHWC format (0-1 range, or the raw composed
            bands when ``normalize_output=False``). Subclasses that emit
            a different channel count (e.g. :class:`FixedWavelengthSelector`
            with ``n != 3``) must override ``OUTPUT_SPECS`` to widen the channel
            dimension; the base class keeps the tight 3-channel contract so
            pipeline validation catches accidental mis-wiring of the standard
            RGB selectors (``FastRGBSelector``, ``RangeAverageFalseRGBSelector``,
            ``CIRSelector``, ``CIETristimulusRGBSelector``, NDVI variants, …).
        ``band_info`` : dict
            Metadata about selected bands.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {NodeTag.HYPERSPECTRAL, NodeTag.DIM_REDUCTION, NodeTag.PREPROCESSING, NodeTag.NUMPY}
    )

    INPUT_SPECS = {
        "cube": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Hyperspectral cube [B, H, W, C]",
        ),
        "wavelengths": PortSpec(
            dtype=np.int32,
            shape=(-1,),
            description="Wavelength array [C] in nanometers",
        ),
    }

    OUTPUT_SPECS = {
        "rgb_image": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 3),
            description="Composed RGB image [B, H, W, 3] in 0-1 range, or the raw composed "
            "bands when normalize_output=False.",
        ),
        "band_info": PortSpec(
            dtype=dict,
            shape=(),
            description="Selected band metadata",
        ),
    }

    # Percentile bounds for normalization (fractions, not percentages).
    # Prevents outlier pixels from compressing the dynamic range.
    _NORM_QUANTILE_LOW = 0.005  # 0.5th percentile
    _NORM_QUANTILE_HIGH = 0.995  # 99.5th percentile
    _WARMUP_FRAMES = 10  # per-frame normalization during warmup

    # Subclasses that render their own output (FastRGB, the index selectors) set this to
    # False: the five normalisation hparams of __init__ are then neither applied, saved nor
    # shown, and a passed value that differs from the class default (the signature defaults
    # overridden by _IGNORED_NORMALIZATION_DEFAULTS) is dropped with one warning.
    _USES_BASE_NORMALIZATION: bool = True
    _IGNORED_NORMALIZATION_DEFAULTS: dict[str, Any] = {}

    # freeze_running_bounds_after_frames: enforced on the value that is not None by
    # `freeze_running_bounds_after_frames < 1` below.
    # running_warmup_frames: enforced by `running_warmup_frames < 0` below.
    HPARAM_SPECS = {
        "freeze_running_bounds_after_frames": {"min": 1},
        "running_warmup_frames": {"min": 0},
    }

    def __init__(
        self,
        norm_mode: str | NormMode = NormMode.RUNNING,
        apply_gamma: bool = True,
        freeze_running_bounds_after_frames: int | None = 20,
        running_warmup_frames: int = _WARMUP_FRAMES,
        normalize_output: bool = True,
        **kwargs: Any,
    ) -> None:
        if freeze_running_bounds_after_frames is not None:
            if (
                isinstance(freeze_running_bounds_after_frames, bool)
                or not isinstance(freeze_running_bounds_after_frames, int)
                or freeze_running_bounds_after_frames < 1
            ):
                raise ValueError(
                    "freeze_running_bounds_after_frames must be an integer >= 1 or None"
                )
        if (
            isinstance(running_warmup_frames, bool)
            or not isinstance(running_warmup_frames, int)
            or running_warmup_frames < 0
        ):
            raise ValueError("running_warmup_frames must be an integer >= 0")
        if not isinstance(normalize_output, bool):
            raise ValueError("normalize_output must be a bool")
        settings: dict[str, Any] = {
            "norm_mode": NormMode(norm_mode),
            "apply_gamma": apply_gamma,
            "freeze_running_bounds_after_frames": freeze_running_bounds_after_frames,
            "running_warmup_frames": running_warmup_frames,
            "normalize_output": normalize_output,
        }
        if type(self)._USES_BASE_NORMALIZATION:
            super().__init__(
                norm_mode=str(norm_mode) if isinstance(norm_mode, NormMode) else norm_mode,
                apply_gamma=apply_gamma,
                freeze_running_bounds_after_frames=freeze_running_bounds_after_frames,
                running_warmup_frames=running_warmup_frames,
                normalize_output=normalize_output,
                **kwargs,
            )
        else:
            # The subclass popped the five keys from its kwargs before calling here (see
            # _pop_ignored_normalization_settings), so nothing reaches Node: the keys stay
            # out of the saved hparams and the parameter panel, and the class defaults apply.
            settings = type(self)._ignored_normalization_defaults()
            super().__init__(**kwargs)
        self.norm_mode: NormMode = settings["norm_mode"]
        self.apply_gamma: bool = settings["apply_gamma"]
        self.freeze_running_bounds_after_frames: int | None = settings[
            "freeze_running_bounds_after_frames"
        ]
        self.running_warmup_frames: int = settings["running_warmup_frames"]
        self.normalize_output: bool = settings["normalize_output"]

        # Per-channel [3] running bounds for normalization. The frame counter is a
        # buffer too, so warmup and freeze state survive a checkpoint reload: a restored
        # node must not re-warm for ``running_warmup_frames`` frames and drift its bounds
        # (same layout as PercentileNormalizer). Deliberately not in TRAINABLE_BUFFERS:
        # these are fitted display statistics, not learnable weights.
        self.register_buffer("running_min", torch.full((3,), float("nan")))
        self.register_buffer("running_max", torch.full((3,), float("nan")))
        self.register_buffer("_norm_frame_count", torch.zeros((), dtype=torch.long))

        # Only STATISTICAL mode with the normalisation switched on needs the StatisticalTrainer
        # pass (switched off, the fitted bounds would never be read); without an override,
        # RUNNING/PER_FRAME would inherit True from the auto-detect because this base
        # implements statistical_initialization. Subclasses with their own initialization
        # (e.g. SupervisedSelectorBase) keep the auto-detect.
        if self.norm_mode == NormMode.STATISTICAL and self.normalize_output:
            self._requires_initial_fit_override = True
        elif (
            type(self).statistical_initialization is ChannelSelectorBase.statistical_initialization
        ):
            self._requires_initial_fit_override = False

    @classmethod
    def _ignored_normalization_defaults(cls) -> dict[str, Any]:
        """The class defaults of the five normalisation hparams for a subclass that renders
        its own output: the ``ChannelSelectorBase.__init__`` signature defaults (what the
        constructor applies when nothing is passed) overridden by
        ``_IGNORED_NORMALIZATION_DEFAULTS``."""
        parameters = inspect.signature(ChannelSelectorBase.__init__).parameters
        defaults = {key: parameters[key].default for key in _BASE_NORMALIZATION_KEYS}
        defaults["norm_mode"] = NormMode(defaults["norm_mode"])
        return {**defaults, **cls._IGNORED_NORMALIZATION_DEFAULTS}

    @classmethod
    def _pop_ignored_normalization_settings(cls, kwargs: dict[str, Any]) -> None:
        """Remove the five normalisation hparams from a subclass's ``kwargs`` in place.

        Called by the constructors of subclasses with ``_USES_BASE_NORMALIZATION = False``
        before they call ``super().__init__``, so the keys never reach ``Node`` and are
        neither saved nor shown. Each passed value that differs from the class default is
        reported once, so a pipeline that sets ``apply_gamma`` on an NDVI node learns that
        nothing happens; the values saved by earlier versions equal the defaults and stay
        silent.
        """
        defaults = cls._ignored_normalization_defaults()
        for key in defaults:
            if key not in kwargs:
                continue
            value = kwargs.pop(key)
            if key == "norm_mode":
                value = NormMode(value)
            if value != defaults[key]:
                shown, default = (
                    (value.value, defaults[key].value)
                    if isinstance(value, NormMode)
                    else (value, defaults[key])
                )
                logger.warning(
                    f"{cls.__name__} renders its own output and ignores {key}: "
                    f"the value {shown!r} is dropped (class default {default!r})."
                )

    @staticmethod
    def _nearest_band_index(wavelengths: np.ndarray, target_nm: float) -> int:
        """Find the index of the band nearest to the target wavelength."""
        return int(np.argmin(np.abs(wavelengths - target_nm)))

    @staticmethod
    def _nearest_band_indices_tensor(
        wavelengths: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Index of the nearest band to each of ``targets``, as tensor ops only.

        ``wavelengths`` is ``[C]`` and ``targets`` is ``[K]``; returns ``[K]`` int64
        indices. Same nearest-band semantics as :meth:`_nearest_band_index`
        (``argmin`` of the absolute distance, ties broken toward the lower index),
        traceable by ``torch.export`` since nothing here reads a Python scalar out
        of a tensor.
        """
        wavelengths = wavelengths.reshape(-1).to(torch.float32)
        targets = targets.reshape(-1).to(torch.float32)
        return (wavelengths[None, :] - targets[:, None]).abs().argmin(dim=1)

    def _warn_bands_out_of_tolerance(
        self,
        wavelengths: np.ndarray,
        labels: list[str],
        requested_nm: list[float],
        resolved_idx: list[int],
    ) -> None:
        """Warn (once per band) when the nearest sensor band is beyond tolerance.

        Nearest-band snapping is unconditional, so a request the camera cannot
        cover (e.g. a SWIR band on a VNIR-only sensor) silently resolves to the
        closest edge band. This surfaces that case instead of returning a wrong
        index quietly. No-op when ``band_tolerance_nm`` is unset or non-positive.
        """
        tolerance = getattr(self, "band_tolerance_nm", None)
        if not tolerance or tolerance <= 0:
            return
        warned = self._bands_warned
        for label, requested, idx in zip(labels, requested_nm, resolved_idx, strict=True):
            gap = abs(float(wavelengths[idx]) - float(requested))
            if gap > tolerance and label not in warned:
                warned.add(label)
                logger.warning(
                    f"{getattr(self, 'index_name', type(self).__name__)}: requested "
                    f"{label} band at {float(requested):.0f} nm, but the nearest sensor "
                    f"band is {float(wavelengths[idx]):.0f} nm ({gap:.0f} nm away, "
                    f"tolerance {float(tolerance):.0f} nm). The index may be invalid for "
                    "this camera's spectral range."
                )

    # ------------------------------------------------------------------
    # RGB normalization
    # ------------------------------------------------------------------

    def _normalize_rgb(self, raw_rgb: torch.Tensor) -> torch.Tensor:
        """Normalize raw RGB tensor to [0, 1] and optionally apply sRGB gamma.

        Parameters
        ----------
        raw_rgb : torch.Tensor
            Unnormalized RGB image [B, H, W, 3].

        Returns
        -------
        torch.Tensor
            Normalized (and gamma-corrected if ``apply_gamma``) RGB [B, H, W, 3], or
            ``raw_rgb`` unchanged when ``normalize_output`` is False (no bounds update,
            no frame count, no gamma). Statistical bounds that are not usable (see
            ``_has_statistical_bounds``) render per frame.
        """
        if not self.normalize_output:
            return raw_rgb
        if (
            self.norm_mode == NormMode.STATISTICAL
            and self._statistically_initialized
            and self._has_statistical_bounds()
        ):
            result = self._apply_accumulated_stats(raw_rgb)
        elif self.norm_mode == NormMode.RUNNING:
            result = self._running_normalize(raw_rgb)
        else:
            result = self._per_frame_normalize(raw_rgb)

        if self.apply_gamma:
            result = self._srgb_gamma(result)
        return result

    @staticmethod
    def _per_frame_normalize(rgb: torch.Tensor) -> torch.Tensor:
        """Per-batch, per-channel min-max normalization to [0, 1]."""
        rgb_min = rgb.amin(dim=(1, 2), keepdim=True)
        rgb_max = rgb.amax(dim=(1, 2), keepdim=True)
        denom = (rgb_max - rgb_min).clamp_min(1e-8)
        return ((rgb - rgb_min) / denom).clamp_(0.0, 1.0)

    def _per_frame_percentile_normalize(self, rgb: torch.Tensor) -> torch.Tensor:
        """Per-frame percentile normalization: every frame is scaled with its own quantiles."""
        lo, hi = per_frame_quantiles(rgb, self._NORM_QUANTILE_LOW, self._NORM_QUANTILE_HIGH)
        return normalize_with_bounds(rgb, lo, hi, 1e-8)

    def _apply_accumulated_stats(self, rgb: torch.Tensor) -> torch.Tensor:
        """Normalize using accumulated per-channel bounds."""
        return normalize_with_bounds(rgb, self.running_min, self.running_max, 1e-8)

    def _has_statistical_bounds(self) -> bool:
        """Whether the fitted bounds can scale a frame: both buffers finite in every channel.

        NaN bounds (never fitted, or saved by a fit that skipped them), a finite minimum
        beside a NaN maximum (a damaged checkpoint) and infinite bounds all render NaN
        through ``normalize_with_bounds``; one predicate decides for the render branch,
        the load guard and the supervised selectors' load warning.
        """
        return bool(
            torch.isfinite(self.running_min).all() and torch.isfinite(self.running_max).all()
        )

    def _accumulate_statistical_bounds(self, raw_rgb: torch.Tensor) -> None:
        """Fold one batch's percentile bounds into ``running_min`` / ``running_max``.

        The first batch, or any batch that finds the current pair unusable (see
        ``_has_statistical_bounds``), replaces the pair; later batches widen it (min of
        lows, max of highs). ``statistical_initialization`` and the supervised selectors'
        fit share this arithmetic.
        """
        flat = raw_rgb.reshape(-1, 3).float()  # quantile() requires float/double
        batch_lo = torch.quantile(flat, self._NORM_QUANTILE_LOW, dim=0).to(self.running_min.device)
        batch_hi = torch.quantile(flat, self._NORM_QUANTILE_HIGH, dim=0).to(self.running_max.device)
        if not self._has_statistical_bounds():
            self.running_min.copy_(batch_lo)
            self.running_max.copy_(batch_hi)
        else:
            torch.minimum(self.running_min, batch_lo, out=self.running_min)
            torch.maximum(self.running_max, batch_hi, out=self.running_max)

    @staticmethod
    def _srgb_gamma(linear: torch.Tensor) -> torch.Tensor:
        """Apply sRGB companding (IEC 61966-2-1).

        Converts linear [0, 1] values to sRGB gamma-encoded [0, 1].
        This lifts midtones so images appear natural on standard displays.
        """
        low = 12.92 * linear
        high = 1.055 * linear.clamp_min(1e-10).pow(1.0 / 2.4) - 0.055
        return torch.where(linear <= 0.0031308, low, high)

    @torch.no_grad()
    def _running_normalize(self, rgb: torch.Tensor) -> torch.Tensor:
        """Warmup + min/max accumulation hybrid normalization, one step per frame.

        Each frame of the batch advances the frame counter once and folds its own
        percentile bounds into ``running_min`` / ``running_max``. Frames inside
        ``running_warmup_frames`` are scaled with their own percentiles, later frames
        with the accumulated bounds as they stood after that frame; accumulation stops
        after ``freeze_running_bounds_after_frames`` frames. Both counts mean frames
        whatever the batch size (see :mod:`cuvis_ai.node._running_bounds`).
        """
        bounds = RunningBounds(
            self.running_min,
            self.running_max,
            self._norm_frame_count,
            warmup_frames=self.running_warmup_frames,
            freeze_after_frames=self.freeze_running_bounds_after_frames,
        )
        return running_normalize(
            rgb,
            bounds,
            quantile_low=self._NORM_QUANTILE_LOW,
            quantile_high=self._NORM_QUANTILE_HIGH,
            eps=1e-8,
        )

    def _load_from_state_dict(  # noqa: D102 (inherited torch hook)
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        # Checkpoints written before the counter became a buffer carry the bounds but no
        # count. Treat a finite-bounds legacy checkpoint as warm and frozen: a real
        # training run passes both ``running_warmup_frames`` and
        # ``freeze_running_bounds_after_frames`` long before it saves, so the only
        # behaviour the missing key could encode is "re-warm and drift", which is the bug
        # this buffer exists to remove. Bounds still NaN mean an unfitted node, which
        # keeps warming up from zero. The key is removed from ``missing_keys`` so the
        # pipeline's strict weight loading accepts every checkpoint already on disk.
        counter_key = prefix + "_norm_frame_count"
        if counter_key in missing_keys:
            missing_keys.remove(counter_key)
            if not bool(torch.isnan(self.running_min).any()):
                warm = max(self.running_warmup_frames, self.freeze_running_bounds_after_frames or 0)
                self._norm_frame_count.fill_(warm)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False) -> Any:
        """Load the state dict; statistical bounds that are not usable do not count as fitted.

        ``Node.load_state_dict`` marks any node with a non-empty state dict as fitted. A
        statistical selector saved before its fit (or with ``normalize_output=False``, which
        schedules none) carries NaN bounds and would render NaN; it renders per frame and
        keeps its fit scheduled instead. Subclasses with their own initialization keep the
        inferred state: the supervised selectors keep their learned band choice, see
        ``SupervisedSelectorBase.load_state_dict`` for their bounds.
        """
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        if (
            self.norm_mode == NormMode.STATISTICAL
            and type(self).statistical_initialization
            is ChannelSelectorBase.statistical_initialization
            and not self._has_statistical_bounds()
        ):
            self._statistically_initialized = False
        return result

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    def _compute_raw_rgb(self, cube: torch.Tensor, wavelengths: Any) -> torch.Tensor:
        """Compute unnormalized RGB from a hyperspectral cube.

        Subclasses must override this to support ``statistical`` and
        ``running`` normalization modes.

        Parameters
        ----------
        cube : torch.Tensor
            Hyperspectral cube [B, H, W, C].
        wavelengths : Any
            Wavelength array [C] in nanometers.

        Returns
        -------
        torch.Tensor
            Unnormalized RGB [B, H, W, 3].
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _compute_raw_rgb() "
            "to support statistical normalization."
        )

    def statistical_initialization(self, input_stream: InputStream) -> None:
        """Compute global percentile bounds across the entire dataset.

        Uses ``_compute_raw_rgb()`` to convert each batch, then accumulates
        per-channel percentile bounds (min-of-lows, max-of-highs) through
        ``_accumulate_statistical_bounds``.
        """
        for batch_data in input_stream:
            self._accumulate_statistical_bounds(
                self._compute_raw_rgb(batch_data["cube"], batch_data["wavelengths"])
            )

        if torch.isnan(self.running_min).any():
            raise RuntimeError(f"{type(self).__name__}.statistical_initialization received no data")
        self._statistically_initialized = True

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def _compose_rgb(
        self, cube: torch.Tensor, indices: Sequence[int] | torch.Tensor
    ) -> torch.Tensor:
        """Compose and normalize RGB from selected band indices.

        Parameters
        ----------
        cube : torch.Tensor
            Hyperspectral cube [B, H, W, C].
        indices : Sequence[int] or torch.Tensor
            Indices of bands to use for R, G, B channels, in order. A tensor of
            indices goes through ``index_select`` (traceable); a plain sequence
            goes through per-index gather, for callers that only have Python ints.

        Returns
        -------
        torch.Tensor
            RGB image [B, H, W, 3] in 0-1 range (the raw composed bands when
            ``normalize_output`` is False), on the same device as input.
        """
        if isinstance(indices, torch.Tensor):
            rgb = torch.index_select(cube, -1, indices.to(torch.long))
        else:
            bands = [cube[..., idx] for idx in indices]  # each [B, H, W]
            rgb = torch.stack(bands, dim=-1)  # [B, H, W, 3]
        return self._normalize_rgb(rgb)


# The rgb_image spec of the selectors that render their own output (FastRGB, the index
# selectors): always in 0-1, never through the base normalisation, so the base's
# "or the raw composed bands when normalize_output=False" does not apply to them.
_UNIT_RANGE_RGB_IMAGE_SPEC = PortSpec(
    dtype=torch.float32,
    shape=(-1, -1, -1, 3),
    description="Composed RGB image [B, H, W, 3] in 0-1 range.",
)


class _BandLookupExportAdapter(torch.nn.Module):
    """Export stand-in for a selector whose ``wavelengths`` port is declared numpy.

    ``PipelineSpanModule`` feeds a node's own ``forward`` a numpy array on every input
    port declared with a numpy dtype (``wavelengths`` here, matching the cu3s loaders),
    so a traced copy of ``forward`` itself never sees a tensor to resolve bands from (see
    ``PipelineSpanModule._call``). An adapter is called with tensors on every port
    instead, numpy dtype or not, so this one runs the same tensor-only band resolution
    the node's own ``forward`` uses internally, with ``wavelengths`` as a tensor.

    It holds the node itself (not a copy): the exporter already deep-copies the whole
    span before adapting it, and only calls the node's tensor-only helpers
    (``_compute_index_image`` / ``_compute_raw_rgb`` / ``_render_rgb_from_index`` /
    ``_normalize_rgb``), which read weights and buffers without mutating them.
    """

    def __init__(self, node: ChannelSelectorBase) -> None:
        super().__init__()
        self.node = node
        self._has_index_image = hasattr(node, "_compute_index_image") and hasattr(
            node, "_render_rgb_from_index"
        )

    def forward(self, cube: torch.Tensor, wavelengths: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run the node's tensor-only band resolution and return its tensor outputs."""
        if self._has_index_image:
            index_image = self.node._compute_index_image(cube, wavelengths)
            rgb = self.node._render_rgb_from_index(index_image)
            return {"index_image": index_image, "rgb_image": rgb}
        raw_rgb = self.node._compute_raw_rgb(cube, wavelengths)
        if (
            isinstance(self.node, FixedWavelengthSelector)
            and not self.node._effective_normalize_output
        ):
            rgb = raw_rgb
        else:
            rgb = self.node._normalize_rgb(raw_rgb)
        return {"rgb_image": rgb}


class _NormalizedDifferenceIndexBase(ChannelSelectorBase, ABC):
    """Abstract base for two-band normalized-difference indices.

    Subclasses define the semantic labels and strategy name, while this base
    handles nearest-band resolution, stable normalized-difference computation,
    and delegates RGB rendering to subclasses.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {NodeTag.HYPERSPECTRAL, NodeTag.DIM_REDUCTION, NodeTag.PREPROCESSING, NodeTag.NUMPY}
    )

    OUTPUT_SPECS = {
        **ChannelSelectorBase.OUTPUT_SPECS,
        "rgb_image": _UNIT_RANGE_RGB_IMAGE_SPEC,
        "index_image": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 1),
            description="Raw normalized-difference index image [B, H, W, 1]",
        ),
    }

    # The colour-mapped render never goes through the base normalisation.
    _USES_BASE_NORMALIZATION = False
    _IGNORED_NORMALIZATION_DEFAULTS = {"norm_mode": NormMode.PER_FRAME, "apply_gamma": False}
    HPARAM_EXCLUDE = _BASE_NORMALIZATION_KEYS
    # eps: enforced by `require_eps` below.
    HPARAM_SPECS = {"eps": {"min": 0.0}}

    def __init__(
        self,
        primary_nm: float,
        secondary_nm: float,
        eps: float = 1.0e-6,
        band_tolerance_nm: float = 50.0,
        **kwargs: Any,
    ) -> None:
        eps = require_eps(eps)
        self._pop_ignored_normalization_settings(kwargs)

        # The shipped selectors derive primary_nm/secondary_nm from their own wavelength
        # hparams (nir_nm, red_nm, ...), which they forward themselves; saving the two names
        # as well would make the node fail to rebuild from its hparams (multiple values for
        # primary_nm). A subclass that declares the two names as its own arguments needs
        # them saved, or Serializable fills in that signature's defaults on rebuild.
        own_parameters = inspect.signature(type(self).__init__).parameters
        for name, value in (("primary_nm", primary_nm), ("secondary_nm", secondary_nm)):
            if name in own_parameters:
                kwargs[name] = float(value)
        super().__init__(
            eps=float(eps),
            band_tolerance_nm=float(band_tolerance_nm),
            **kwargs,
        )
        self.primary_nm = float(primary_nm)
        self.secondary_nm = float(secondary_nm)
        self.eps = float(eps)
        self.band_tolerance_nm = float(band_tolerance_nm)
        self._bands_warned: set[str] = set()

    @classmethod
    def _pop_legacy_operand_names(
        cls,
        kwargs: dict[str, Any],
        primary: tuple[str, float],
        secondary: tuple[str, float],
    ) -> None:
        """Drop ``primary_nm`` and ``secondary_nm`` from a shipped selector's ``kwargs``.

        cuvis-ai up to 0.18.2 saved the two derived names beside the selector's own
        wavelength names (``nir_nm``, ``red_nm``, ...), so a pipeline written then carries
        both. ``primary`` and ``secondary`` are the own ``(name, value)`` pairs, and the own
        value wins: a value that differs is reported once, ``None`` is dropped silently, a
        value that is not a number raises ``ValueError``. A subclass that declares the
        derived name as its own argument and passes a differing value through is refused
        with ``TypeError``, since the derived value would silently replace the declared one.
        """
        declared = inspect.signature(cls.__init__).parameters
        for legacy, (own_name, own_value) in (("primary_nm", primary), ("secondary_nm", secondary)):
            if legacy not in kwargs:
                continue
            value = kwargs.pop(legacy)
            if value is None:
                continue
            try:
                differs = float(value) != float(own_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{cls.__name__}: {legacy} must be a number or null, got {value!r}"
                ) from exc
            if not differs:
                continue
            if legacy in declared:
                raise TypeError(
                    f"{cls.__name__} passes {legacy}={value!r}, but its base derives {legacy} "
                    f"from {own_name}={float(own_value)}; pass {own_name} instead"
                )
            logger.warning(
                f"{cls.__name__} ignores {legacy}={value!r} and uses {own_name}="
                f"{float(own_value)} nm (cuvis-ai up to 0.18.2 saved the derived name beside "
                "its own)."
            )

    @property
    @abstractmethod
    def index_name(self) -> str:
        """Canonical strategy / index name."""

    @property
    @abstractmethod
    def primary_label(self) -> str:
        """Semantic label for the first operand."""

    @property
    @abstractmethod
    def secondary_label(self) -> str:
        """Semantic label for the second operand."""

    @abstractmethod
    def _render_rgb_from_index(self, index_image: torch.Tensor) -> torch.Tensor:
        """Render the scalar index image into an RGB image [B, H, W, 3]."""

    def _resolve_band_indices_tensor(
        self, wavelengths: Any, cube: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve the two operand indices as a ``[2]`` int64 tensor on ``cube``'s device.

        ``wavelengths`` arrives as numpy (the cu3s loaders' convention) or as a CPU
        tensor regardless of where the cube itself lives, so the lookup is built on
        ``cube.device`` explicitly: an index tensor left on the CPU fails
        ``index_select`` against a CUDA cube.
        """
        wavelengths_t = _wavelengths_tensor(wavelengths, device=cube.device)
        targets = torch.tensor(
            [self.primary_nm, self.secondary_nm], dtype=torch.float32, device=cube.device
        )
        indices = self._nearest_band_indices_tensor(wavelengths_t, targets)
        return wavelengths_t, indices

    def _resolve_band_indices(
        self,
        wavelengths: Any,
    ) -> tuple[np.ndarray, int, int]:
        """Resolve nearest spectral indices for the two operands (eager, numpy)."""
        wavelengths_np = _wavelengths_array(wavelengths)

        primary_idx = self._nearest_band_index(wavelengths_np, self.primary_nm)
        secondary_idx = self._nearest_band_index(wavelengths_np, self.secondary_nm)
        return wavelengths_np, primary_idx, secondary_idx

    def _compute_index_image(self, cube: torch.Tensor, wavelengths: Any) -> torch.Tensor:
        """Compute the raw normalized-difference image [B, H, W, 1]."""
        _, indices = self._resolve_band_indices_tensor(wavelengths, cube)
        primary = torch.index_select(cube, -1, indices[0:1]).squeeze(-1)
        secondary = torch.index_select(cube, -1, indices[1:2]).squeeze(-1)
        numerator = primary - secondary
        denominator = primary + secondary
        mask = denominator.abs() > self.eps
        index = torch.where(mask, numerator / denominator, torch.zeros_like(numerator))
        return index.unsqueeze(-1)

    def _compute_raw_rgb(self, cube: torch.Tensor, wavelengths: Any) -> torch.Tensor:
        """Render the scalar index image into RGB."""
        index_image = self._compute_index_image(cube, wavelengths)
        return self._render_rgb_from_index(index_image)

    def forward(
        self,
        cube: torch.Tensor,
        wavelengths: Any,
        context: Context | None = None,  # noqa: ARG002
        **_: Any,
    ) -> dict[str, Any]:
        """Compute raw index image plus RGB render."""
        wavelengths_t, indices = self._resolve_band_indices_tensor(wavelengths, cube)
        index_image = self._compute_index_image(cube, wavelengths_t)
        rgb = self._render_rgb_from_index(index_image)

        # Eager-only: the out-of-tolerance warning and the band_info metadata read
        # Python scalars out of tensors, which torch.export cannot trace. None of
        # it feeds a traced output (band_info is not a tensor), so it is safe to
        # skip under compilation; forward itself stays one code path otherwise.
        if not torch.compiler.is_compiling():
            wavelengths_np = wavelengths_t.detach().cpu().numpy()
            primary_idx = int(indices[0].item())
            secondary_idx = int(indices[1].item())
            self._warn_bands_out_of_tolerance(
                wavelengths_np,
                [self.primary_label, self.secondary_label],
                [self.primary_nm, self.secondary_nm],
                [primary_idx, secondary_idx],
            )
            band_info = {
                "strategy": self.index_name,
                "band_labels": [self.primary_label, self.secondary_label],
                "band_indices": [primary_idx, secondary_idx],
                "requested_wavelengths_nm": [self.primary_nm, self.secondary_nm],
                "resolved_wavelengths_nm": [
                    float(wavelengths_np[primary_idx]),
                    float(wavelengths_np[secondary_idx]),
                ],
            }
        else:
            band_info = {}
        return {
            "index_image": index_image,
            "rgb_image": rgb,
            "band_info": band_info,
        }

    def export_module(self) -> torch.nn.Module:
        """Adapter taking ``wavelengths`` as a tensor; see ``_BandLookupExportAdapter``.

        The span exporter feeds a node's own ``forward`` a numpy array on the
        ``wavelengths`` port (its declared dtype), which the base class's nearest-band
        lookup cannot trace even though it is tensor ops otherwise; the adapter runs
        the same lookup with a tensor instead.
        """
        return _BandLookupExportAdapter(self)


class NDVISelector(_NormalizedDifferenceIndexBase):
    """Normalized Difference Vegetation Index renderer.

    Computes:

    ``(CUBE(nir_nm) - CUBE(red_nm)) / (CUBE(nir_nm) + CUBE(red_nm))``

    Bands are resolved by nearest available sensor wavelength. The raw NDVI map
    is returned via ``index_image`` and ``rgb_image`` contains a colour-mapped
    render. The scalar NDVI image is mapped with the HSV-style colormap used
    by the ``Blood_OXY`` plugin XML.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    def __init__(
        self,
        nir_nm: float = 827.0,
        red_nm: float = 668.0,
        colormap_min: float = -0.7,
        colormap_max: float = 0.5,
        eps: float = 1.0e-6,
        **kwargs: Any,
    ) -> None:
        if colormap_max <= colormap_min:
            raise ValueError("colormap_max must be greater than colormap_min")
        self._pop_legacy_operand_names(
            kwargs, primary=("nir_nm", nir_nm), secondary=("red_nm", red_nm)
        )
        super().__init__(
            primary_nm=nir_nm,
            secondary_nm=red_nm,
            eps=eps,
            nir_nm=float(nir_nm),
            red_nm=float(red_nm),
            colormap_min=float(colormap_min),
            colormap_max=float(colormap_max),
            **kwargs,
        )
        self.nir_nm = float(nir_nm)
        self.red_nm = float(red_nm)
        self.colormap = "hsv"
        self.colormap_min = float(colormap_min)
        self.colormap_max = float(colormap_max)
        self._colormap_range = self.colormap_max - self.colormap_min

    @property
    def index_name(self) -> str:
        """Canonical NDVI strategy name."""
        return "ndvi"

    @property
    def primary_label(self) -> str:
        """NDVI primary operand label."""
        return "nir"

    @property
    def secondary_label(self) -> str:
        """NDVI secondary operand label."""
        return "red"

    def _render_rgb_from_index(self, index_image: torch.Tensor) -> torch.Tensor:
        """Render NDVI using the Blood_OXY HSV colormap."""
        return _render_hsv_index(index_image, self.colormap_min, self._colormap_range)

    def forward(
        self,
        cube: torch.Tensor,
        wavelengths: Any,
        context: Context | None = None,  # noqa: ARG002
        **_: Any,
    ) -> dict[str, Any]:
        """Compute NDVI plus colour-mapped RGB output."""
        result = super().forward(cube=cube, wavelengths=wavelengths, context=context, **_)
        result["band_info"].update(
            {
                "rendering": f"{self.colormap}_colormap",
                "colormap": self.colormap,
                "colormap_min": self.colormap_min,
                "colormap_max": self.colormap_max,
            }
        )
        return result


class _ColormappedNormalizedDifferenceSelector(_NormalizedDifferenceIndexBase, ABC):
    """Two-band normalized-difference selector with an HSV-colormap RGB render.

    Abstract base: concrete subclasses set the primary/secondary default
    wavelengths and implement the semantic ``index_name`` / ``primary_label`` /
    ``secondary_label`` properties. The scalar index image is mapped to
    ``rgb_image`` with the same Blood_OXY-style HSV colormap path that
    :class:`NDVISelector` uses, controlled by ``colormap_min`` / ``colormap_max``.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {NodeTag.HYPERSPECTRAL, NodeTag.DIM_REDUCTION, NodeTag.PREPROCESSING, NodeTag.NUMPY}
    )

    def __init__(
        self,
        primary_nm: float,
        secondary_nm: float,
        colormap_min: float = -1.0,
        colormap_max: float = 1.0,
        eps: float = 1.0e-6,
        **kwargs: Any,
    ) -> None:
        if colormap_max <= colormap_min:
            raise ValueError("colormap_max must be greater than colormap_min")
        super().__init__(
            primary_nm=primary_nm,
            secondary_nm=secondary_nm,
            eps=eps,
            colormap_min=float(colormap_min),
            colormap_max=float(colormap_max),
            **kwargs,
        )
        self.colormap = "hsv"
        self.colormap_min = float(colormap_min)
        self.colormap_max = float(colormap_max)
        self._colormap_range = self.colormap_max - self.colormap_min

    def _render_rgb_from_index(self, index_image: torch.Tensor) -> torch.Tensor:
        """Render the scalar index image using the Blood_OXY HSV colormap."""
        return _render_hsv_index(index_image, self.colormap_min, self._colormap_range)

    def forward(
        self,
        cube: torch.Tensor,
        wavelengths: Any,
        context: Context | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        """Compute the normalized-difference index plus a colour-mapped RGB output."""
        result = super().forward(cube=cube, wavelengths=wavelengths, context=context, **_)
        result["band_info"].update(
            {
                "rendering": f"{self.colormap}_colormap",
                "colormap": self.colormap,
                "colormap_min": self.colormap_min,
                "colormap_max": self.colormap_max,
            }
        )
        return result


class NDWISelector(_ColormappedNormalizedDifferenceSelector):
    """Normalized Difference Water Index renderer.

    Computes ``(CUBE(green_nm) - CUBE(nir_nm)) / (CUBE(green_nm) + CUBE(nir_nm))``.
    Bands are resolved by nearest available sensor wavelength. The raw index map
    is returned via ``index_image`` and ``rgb_image`` carries an HSV colour-mapped
    render.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    def __init__(
        self,
        green_nm: float = 560.0,
        nir_nm: float = 860.0,
        colormap_min: float = -1.0,
        colormap_max: float = 1.0,
        eps: float = 1.0e-6,
        **kwargs: Any,
    ) -> None:
        self._pop_legacy_operand_names(
            kwargs, primary=("green_nm", green_nm), secondary=("nir_nm", nir_nm)
        )
        super().__init__(
            primary_nm=green_nm,
            secondary_nm=nir_nm,
            colormap_min=colormap_min,
            colormap_max=colormap_max,
            eps=eps,
            green_nm=float(green_nm),
            nir_nm=float(nir_nm),
            **kwargs,
        )
        self.green_nm = float(green_nm)
        self.nir_nm = float(nir_nm)

    @property
    def index_name(self) -> str:
        """Canonical NDWI strategy name."""
        return "ndwi"

    @property
    def primary_label(self) -> str:
        """NDWI primary operand label."""
        return "green"

    @property
    def secondary_label(self) -> str:
        """NDWI secondary operand label."""
        return "nir"


class NBRSelector(_ColormappedNormalizedDifferenceSelector):
    """Normalized Burn Ratio renderer.

    Computes ``(CUBE(nir_nm) - CUBE(swir_nm)) / (CUBE(nir_nm) + CUBE(swir_nm))``.
    Bands are resolved by nearest available sensor wavelength. The raw index map
    is returned via ``index_image`` and ``rgb_image`` carries an HSV colour-mapped
    render.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    def __init__(
        self,
        nir_nm: float = 850.0,
        swir_nm: float = 2200.0,
        colormap_min: float = -1.0,
        colormap_max: float = 1.0,
        eps: float = 1.0e-6,
        **kwargs: Any,
    ) -> None:
        self._pop_legacy_operand_names(
            kwargs, primary=("nir_nm", nir_nm), secondary=("swir_nm", swir_nm)
        )
        super().__init__(
            primary_nm=nir_nm,
            secondary_nm=swir_nm,
            colormap_min=colormap_min,
            colormap_max=colormap_max,
            eps=eps,
            nir_nm=float(nir_nm),
            swir_nm=float(swir_nm),
            **kwargs,
        )
        self.nir_nm = float(nir_nm)
        self.swir_nm = float(swir_nm)

    @property
    def index_name(self) -> str:
        """Canonical NBR strategy name."""
        return "nbr"

    @property
    def primary_label(self) -> str:
        """NBR primary operand label."""
        return "nir"

    @property
    def secondary_label(self) -> str:
        """NBR secondary operand label."""
        return "swir"


class GNDVISelector(_ColormappedNormalizedDifferenceSelector):
    """Green Normalized Difference Vegetation Index renderer.

    Computes ``(CUBE(nir_nm) - CUBE(green_nm)) / (CUBE(nir_nm) + CUBE(green_nm))``.
    Bands are resolved by nearest available sensor wavelength. The raw index map
    is returned via ``index_image`` and ``rgb_image`` carries an HSV colour-mapped
    render.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    def __init__(
        self,
        nir_nm: float = 800.0,
        green_nm: float = 550.0,
        colormap_min: float = -1.0,
        colormap_max: float = 1.0,
        eps: float = 1.0e-6,
        **kwargs: Any,
    ) -> None:
        self._pop_legacy_operand_names(
            kwargs, primary=("nir_nm", nir_nm), secondary=("green_nm", green_nm)
        )
        super().__init__(
            primary_nm=nir_nm,
            secondary_nm=green_nm,
            colormap_min=colormap_min,
            colormap_max=colormap_max,
            eps=eps,
            nir_nm=float(nir_nm),
            green_nm=float(green_nm),
            **kwargs,
        )
        self.nir_nm = float(nir_nm)
        self.green_nm = float(green_nm)

    @property
    def index_name(self) -> str:
        """Canonical GNDVI strategy name."""
        return "gndvi"

    @property
    def primary_label(self) -> str:
        """GNDVI primary operand label."""
        return "nir"

    @property
    def secondary_label(self) -> str:
        """GNDVI secondary operand label."""
        return "green"


class NDRESelector(_ColormappedNormalizedDifferenceSelector):
    """Normalized Difference Red Edge index renderer.

    Computes
    ``(CUBE(nir_nm) - CUBE(red_edge_nm)) / (CUBE(nir_nm) + CUBE(red_edge_nm))``.
    Bands are resolved by nearest available sensor wavelength. The raw index map
    is returned via ``index_image`` and ``rgb_image`` carries an HSV colour-mapped
    render.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    def __init__(
        self,
        nir_nm: float = 800.0,
        red_edge_nm: float = 720.0,
        colormap_min: float = -1.0,
        colormap_max: float = 1.0,
        eps: float = 1.0e-6,
        **kwargs: Any,
    ) -> None:
        self._pop_legacy_operand_names(
            kwargs, primary=("nir_nm", nir_nm), secondary=("red_edge_nm", red_edge_nm)
        )
        super().__init__(
            primary_nm=nir_nm,
            secondary_nm=red_edge_nm,
            colormap_min=colormap_min,
            colormap_max=colormap_max,
            eps=eps,
            nir_nm=float(nir_nm),
            red_edge_nm=float(red_edge_nm),
            **kwargs,
        )
        self.nir_nm = float(nir_nm)
        self.red_edge_nm = float(red_edge_nm)

    @property
    def index_name(self) -> str:
        """Canonical NDRE strategy name."""
        return "ndre"

    @property
    def primary_label(self) -> str:
        """NDRE primary operand label."""
        return "nir"

    @property
    def secondary_label(self) -> str:
        """NDRE secondary operand label."""
        return "red_edge"


class _VegetationIndexBase(ChannelSelectorBase, ABC):
    """Abstract base for multi-band vegetation indices with custom formulas.

    Resolves a set of named bands (each a defaulted, tunable wavelength hparam)
    to their nearest sensor wavelengths, computes a scalar ``index_image`` from a
    subclass-provided formula, and renders ``rgb_image`` with the same Blood_OXY
    HSV colormap path used by :class:`NDVISelector`. Denominators in subclass
    formulas should be clamped with ``self.eps`` to avoid divide-by-zero.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {NodeTag.HYPERSPECTRAL, NodeTag.DIM_REDUCTION, NodeTag.PREPROCESSING, NodeTag.NUMPY}
    )

    OUTPUT_SPECS = {
        **ChannelSelectorBase.OUTPUT_SPECS,
        "rgb_image": _UNIT_RANGE_RGB_IMAGE_SPEC,
        "index_image": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 1),
            description="Raw vegetation index image [B, H, W, 1]",
        ),
    }

    # The colour-mapped render never goes through the base normalisation.
    _USES_BASE_NORMALIZATION = False
    _IGNORED_NORMALIZATION_DEFAULTS = {"norm_mode": NormMode.PER_FRAME, "apply_gamma": False}
    HPARAM_EXCLUDE = _BASE_NORMALIZATION_KEYS
    # eps: enforced by `require_eps` below. That colormap_max has to
    # lie above colormap_min is a rule across hyperparameters and has no entry.
    HPARAM_SPECS = {"eps": {"min": 0.0}}

    def __init__(
        self,
        band_nm: dict[str, float],
        colormap_min: float = -1.0,
        colormap_max: float = 1.0,
        eps: float = 1.0e-6,
        band_tolerance_nm: float = 50.0,
        **kwargs: Any,
    ) -> None:
        eps = require_eps(eps)
        if colormap_max <= colormap_min:
            raise ValueError("colormap_max must be greater than colormap_min")
        self._pop_ignored_normalization_settings(kwargs)
        super().__init__(
            colormap_min=float(colormap_min),
            colormap_max=float(colormap_max),
            eps=float(eps),
            band_tolerance_nm=float(band_tolerance_nm),
            **kwargs,
        )
        self.band_nm = {name: float(nm) for name, nm in band_nm.items()}
        self.eps = float(eps)
        self.band_tolerance_nm = float(band_tolerance_nm)
        self._bands_warned: set[str] = set()
        self.colormap = "hsv"
        self.colormap_min = float(colormap_min)
        self.colormap_max = float(colormap_max)
        self._colormap_range = self.colormap_max - self.colormap_min

    @property
    @abstractmethod
    def index_name(self) -> str:
        """Canonical strategy / index name."""

    @abstractmethod
    def _compute_index(self, bands: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute the scalar index map [B, H, W] from resolved band tensors."""

    def _resolve_band_indices(self, wavelengths: Any) -> tuple[np.ndarray, dict[str, int]]:
        """Resolve nearest spectral indices for every named band (eager, numpy)."""
        wavelengths_np = _wavelengths_array(wavelengths)

        indices = {
            name: self._nearest_band_index(wavelengths_np, nm) for name, nm in self.band_nm.items()
        }
        return wavelengths_np, indices

    def _resolve_band_indices_tensor(
        self, wavelengths: Any, cube: torch.Tensor
    ) -> tuple[torch.Tensor, list[str], torch.Tensor]:
        """Resolve every named band's index as one tensor on ``cube``'s device.

        Returns the wavelength tensor, the band names in a fixed order and the
        ``[len(names)]`` int64 indices in that order. ``wavelengths`` arrives as
        numpy (the cu3s loaders' convention) or as a CPU tensor regardless of where
        the cube itself lives, so the lookup is built on ``cube.device`` explicitly:
        an index tensor left on the CPU fails ``index_select`` against a CUDA cube.
        """
        wavelengths_t = _wavelengths_tensor(wavelengths, device=cube.device)
        names = list(self.band_nm.keys())
        targets = torch.tensor(
            [self.band_nm[name] for name in names], dtype=torch.float32, device=cube.device
        )
        indices = self._nearest_band_indices_tensor(wavelengths_t, targets)
        return wavelengths_t, names, indices

    def _compute_index_image(self, cube: torch.Tensor, wavelengths: Any) -> torch.Tensor:
        """Compute the raw scalar index image [B, H, W, 1]."""
        _, names, indices = self._resolve_band_indices_tensor(wavelengths, cube)
        bands = {
            name: torch.index_select(cube, -1, indices[i : i + 1]).squeeze(-1)
            for i, name in enumerate(names)
        }
        index = self._compute_index(bands)
        return index.unsqueeze(-1)

    def _render_rgb_from_index(self, index_image: torch.Tensor) -> torch.Tensor:
        """Render the scalar index image using the Blood_OXY HSV colormap."""
        return _render_hsv_index(index_image, self.colormap_min, self._colormap_range)

    def _compute_raw_rgb(self, cube: torch.Tensor, wavelengths: Any) -> torch.Tensor:
        """Render the scalar index image into RGB."""
        index_image = self._compute_index_image(cube, wavelengths)
        return self._render_rgb_from_index(index_image)

    def forward(
        self,
        cube: torch.Tensor,
        wavelengths: Any,
        context: Context | None = None,  # noqa: ARG002
        **_: Any,
    ) -> dict[str, Any]:
        """Compute the vegetation index plus a colour-mapped RGB output."""
        wavelengths_t, names, indices = self._resolve_band_indices_tensor(wavelengths, cube)
        index_image = self._compute_index_image(cube, wavelengths_t)
        rgb = self._render_rgb_from_index(index_image)

        # Eager-only: the out-of-tolerance warning and band_info read Python
        # scalars out of tensors, which torch.export cannot trace, and band_info
        # is not a tensor output so skipping it under compilation changes nothing
        # the traced graph produces.
        if not torch.compiler.is_compiling():
            wavelengths_np = wavelengths_t.detach().cpu().numpy()
            band_indices = [int(i) for i in indices.tolist()]
            self._warn_bands_out_of_tolerance(
                wavelengths_np,
                names,
                [self.band_nm[name] for name in names],
                band_indices,
            )
            band_info = {
                "strategy": self.index_name,
                "band_labels": names,
                "band_indices": band_indices,
                "requested_wavelengths_nm": [self.band_nm[name] for name in names],
                "resolved_wavelengths_nm": [float(wavelengths_np[idx]) for idx in band_indices],
                "rendering": f"{self.colormap}_colormap",
                "colormap": self.colormap,
                "colormap_min": self.colormap_min,
                "colormap_max": self.colormap_max,
            }
        else:
            band_info = {}
        return {
            "index_image": index_image,
            "rgb_image": rgb,
            "band_info": band_info,
        }

    def export_module(self) -> torch.nn.Module:
        """Adapter taking ``wavelengths`` as a tensor; see ``_BandLookupExportAdapter``.

        The span exporter feeds a node's own ``forward`` a numpy array on the
        ``wavelengths`` port (its declared dtype), which the base class's nearest-band
        lookup cannot trace even though it is tensor ops otherwise; the adapter runs
        the same lookup with a tensor instead.
        """
        return _BandLookupExportAdapter(self)


class EVISelector(_VegetationIndexBase):
    """Enhanced Vegetation Index renderer.

    Computes ``2.5 * (NIR - Red) / (NIR + 6 * Red - 7.5 * Blue + 1)`` over bands
    resolved by nearest sensor wavelength. The raw index map is returned via
    ``index_image`` and ``rgb_image`` carries an HSV colour-mapped render.

    The additive ``+1`` constant is only meaningful for reflectance in [0, 1];
    feed reflectance-calibrated cubes, not raw radiance/DN.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    def __init__(
        self,
        blue_nm: float = 460.0,
        red_nm: float = 660.0,
        nir_nm: float = 800.0,
        colormap_min: float = -1.0,
        colormap_max: float = 1.0,
        eps: float = 1.0e-6,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            band_nm={"blue": blue_nm, "red": red_nm, "nir": nir_nm},
            colormap_min=colormap_min,
            colormap_max=colormap_max,
            eps=eps,
            blue_nm=float(blue_nm),
            red_nm=float(red_nm),
            nir_nm=float(nir_nm),
            **kwargs,
        )
        self.blue_nm = float(blue_nm)
        self.red_nm = float(red_nm)
        self.nir_nm = float(nir_nm)

    @property
    def index_name(self) -> str:
        """Canonical EVI strategy name."""
        return "evi"

    def _compute_index(self, bands: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute the EVI map from resolved blue/red/nir bands."""
        nir, red, blue = bands["nir"], bands["red"], bands["blue"]
        numerator = nir - red
        denominator = nir + 6.0 * red - 7.5 * blue + 1.0
        denominator = _safe_denominator(denominator, self.eps)
        return 2.5 * numerator / denominator


class EVI2Selector(_VegetationIndexBase):
    """Two-band Enhanced Vegetation Index renderer.

    Computes ``2.5 * (NIR - Red) / (NIR + 2.4 * Red + 1)`` over bands resolved by
    nearest sensor wavelength. The raw index map is returned via ``index_image``
    and ``rgb_image`` carries an HSV colour-mapped render.

    The additive ``+1`` constant is only meaningful for reflectance in [0, 1];
    feed reflectance-calibrated cubes, not raw radiance/DN.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    def __init__(
        self,
        red_nm: float = 660.0,
        nir_nm: float = 800.0,
        colormap_min: float = -1.0,
        colormap_max: float = 1.0,
        eps: float = 1.0e-6,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            band_nm={"red": red_nm, "nir": nir_nm},
            colormap_min=colormap_min,
            colormap_max=colormap_max,
            eps=eps,
            red_nm=float(red_nm),
            nir_nm=float(nir_nm),
            **kwargs,
        )
        self.red_nm = float(red_nm)
        self.nir_nm = float(nir_nm)

    @property
    def index_name(self) -> str:
        """Canonical EVI2 strategy name."""
        return "evi2"

    def _compute_index(self, bands: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute the EVI2 map from resolved red/nir bands."""
        nir, red = bands["nir"], bands["red"]
        numerator = nir - red
        denominator = nir + 2.4 * red + 1.0
        denominator = _safe_denominator(denominator, self.eps)
        return 2.5 * numerator / denominator


class SAVISelector(_VegetationIndexBase):
    """Soil Adjusted Vegetation Index renderer.

    Computes ``(1 + L) * (NIR - Red) / (NIR + Red + L)`` over bands resolved by
    nearest sensor wavelength, where ``L`` is the soil-brightness correction. The
    raw index map is returned via ``index_image`` and ``rgb_image`` carries an HSV
    colour-mapped render.

    The additive ``L`` constant is only meaningful for reflectance in [0, 1];
    feed reflectance-calibrated cubes, not raw radiance/DN.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    def __init__(
        self,
        red_nm: float = 660.0,
        nir_nm: float = 800.0,
        soil_factor: float = 0.5,
        colormap_min: float = -1.0,
        colormap_max: float = 1.0,
        eps: float = 1.0e-6,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            band_nm={"red": red_nm, "nir": nir_nm},
            colormap_min=colormap_min,
            colormap_max=colormap_max,
            eps=eps,
            red_nm=float(red_nm),
            nir_nm=float(nir_nm),
            soil_factor=float(soil_factor),
            **kwargs,
        )
        self.red_nm = float(red_nm)
        self.nir_nm = float(nir_nm)
        self.soil_factor = float(soil_factor)

    @property
    def index_name(self) -> str:
        """Canonical SAVI strategy name."""
        return "savi"

    def _compute_index(self, bands: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute the SAVI map from resolved red/nir bands."""
        nir, red = bands["nir"], bands["red"]
        soil = self.soil_factor
        numerator = nir - red
        denominator = nir + red + soil
        denominator = _safe_denominator(denominator, self.eps)
        return (1.0 + soil) * numerator / denominator


class MSAVISelector(_VegetationIndexBase):
    """Modified Soil Adjusted Vegetation Index renderer.

    Computes ``0.5 * (2*NIR + 1 - sqrt((2*NIR + 1)^2 - 8*(NIR - Red)))`` over
    bands resolved by nearest sensor wavelength. The raw index map is returned via
    ``index_image`` and ``rgb_image`` carries an HSV colour-mapped render.

    The additive ``+1`` constants are only meaningful for reflectance in [0, 1];
    feed reflectance-calibrated cubes, not raw radiance/DN.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    def __init__(
        self,
        red_nm: float = 660.0,
        nir_nm: float = 800.0,
        colormap_min: float = -1.0,
        colormap_max: float = 1.0,
        eps: float = 1.0e-6,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            band_nm={"red": red_nm, "nir": nir_nm},
            colormap_min=colormap_min,
            colormap_max=colormap_max,
            eps=eps,
            red_nm=float(red_nm),
            nir_nm=float(nir_nm),
            **kwargs,
        )
        self.red_nm = float(red_nm)
        self.nir_nm = float(nir_nm)

    @property
    def index_name(self) -> str:
        """Canonical MSAVI strategy name."""
        return "msavi"

    def _compute_index(self, bands: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute the MSAVI map from resolved red/nir bands."""
        nir, red = bands["nir"], bands["red"]
        term = 2.0 * nir + 1.0
        radicand = (term * term - 8.0 * (nir - red)).clamp_min(0.0)
        return 0.5 * (term - torch.sqrt(radicand))


class CIRedEdgeSelector(_VegetationIndexBase):
    """Chlorophyll Index Red Edge renderer.

    Computes ``NIR / RedEdge - 1`` over bands resolved by nearest sensor
    wavelength. The raw index map is returned via ``index_image`` and
    ``rgb_image`` carries an HSV colour-mapped render.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    def __init__(
        self,
        red_edge_nm: float = 720.0,
        nir_nm: float = 800.0,
        colormap_min: float = -1.0,
        colormap_max: float = 1.0,
        eps: float = 1.0e-6,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            band_nm={"red_edge": red_edge_nm, "nir": nir_nm},
            colormap_min=colormap_min,
            colormap_max=colormap_max,
            eps=eps,
            red_edge_nm=float(red_edge_nm),
            nir_nm=float(nir_nm),
            **kwargs,
        )
        self.red_edge_nm = float(red_edge_nm)
        self.nir_nm = float(nir_nm)

    @property
    def index_name(self) -> str:
        """Canonical CIRedEdge strategy name."""
        return "ci_red_edge"

    def _compute_index(self, bands: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute the CIRedEdge map from resolved red-edge/nir bands."""
        nir, red_edge = bands["nir"], bands["red_edge"]
        denominator = _safe_denominator(red_edge, self.eps)
        return nir / denominator - 1.0


class MCARISelector(_VegetationIndexBase):
    """Modified Chlorophyll Absorption in Reflectance Index renderer.

    Computes ``((RE - Red) - 0.2 * (RE - Green)) * (RE / Red)`` over bands
    resolved by nearest sensor wavelength, where ``RE`` is the red-edge band. The
    raw index map is returned via ``index_image`` and ``rgb_image`` carries an HSV
    colour-mapped render.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    def __init__(
        self,
        green_nm: float = 550.0,
        red_nm: float = 670.0,
        red_edge_nm: float = 700.0,
        colormap_min: float = -1.0,
        colormap_max: float = 1.0,
        eps: float = 1.0e-6,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            band_nm={"green": green_nm, "red": red_nm, "red_edge": red_edge_nm},
            colormap_min=colormap_min,
            colormap_max=colormap_max,
            eps=eps,
            green_nm=float(green_nm),
            red_nm=float(red_nm),
            red_edge_nm=float(red_edge_nm),
            **kwargs,
        )
        self.green_nm = float(green_nm)
        self.red_nm = float(red_nm)
        self.red_edge_nm = float(red_edge_nm)

    @property
    def index_name(self) -> str:
        """Canonical MCARI strategy name."""
        return "mcari"

    def _compute_index(self, bands: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute the MCARI map from resolved green/red/red-edge bands."""
        green, red, red_edge = bands["green"], bands["red"], bands["red_edge"]
        red_safe = _safe_denominator(red, self.eps)
        return ((red_edge - red) - 0.2 * (red_edge - green)) * (red_edge / red_safe)


class PRISelector(_VegetationIndexBase):
    """Photochemical Reflectance Index renderer.

    Computes ``(R531 - R570) / (R531 + R570)`` over bands resolved by nearest
    sensor wavelength. The raw index map is returned via ``index_image`` and
    ``rgb_image`` carries an HSV colour-mapped render.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    def __init__(
        self,
        band1_nm: float = 531.0,
        band2_nm: float = 570.0,
        colormap_min: float = -1.0,
        colormap_max: float = 1.0,
        eps: float = 1.0e-6,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            band_nm={"band1": band1_nm, "band2": band2_nm},
            colormap_min=colormap_min,
            colormap_max=colormap_max,
            eps=eps,
            band1_nm=float(band1_nm),
            band2_nm=float(band2_nm),
            **kwargs,
        )
        self.band1_nm = float(band1_nm)
        self.band2_nm = float(band2_nm)

    @property
    def index_name(self) -> str:
        """Canonical PRI strategy name."""
        return "pri"

    def _compute_index(self, bands: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute the PRI map from resolved 531/570 nm bands."""
        b1, b2 = bands["band1"], bands["band2"]
        numerator = b1 - b2
        denominator = b1 + b2
        denominator = _safe_denominator(denominator, self.eps)
        return numerator / denominator


class FixedWavelengthSelector(ChannelSelectorBase):
    """Fixed wavelength band selection — picks the nearest band for each target wavelength.

    For the standard 3-channel case (default) this produces a "true color-ish" RGB image.
    For ``n > 3`` target wavelengths the node stacks ``n`` bands into a
    ``[B, H, W, n]`` output — useful for multi-channel hyperspectral models (e.g.
    a 6-channel VIS+SWIR input to a Dinomaly detector).

    Parameters
    ----------
    target_wavelengths : tuple[float, ...]
        Target wavelengths in nanometers, in the order they should be stacked.
        Must contain at least one wavelength.
        Default: (650.0, 550.0, 450.0) — standard false-RGB.
    normalize_output : bool
        The ``ChannelSelectorBase`` switch (default ``True``): apply the selector
        normalisation to produce a 0-1 output. Normalization (running bounds +
        optional sRGB gamma) is only available for the 3-channel case
        (``len(target_wavelengths) == 3``). For ``n != 3`` the bands are stacked raw
        regardless of this flag; a single warning is emitted at construction so
        callers know to pass ``normalize_output=False`` to silence it. ``norm_mode``
        settings of ``running`` / ``statistical`` rely on 3-element running buffers
        and a hard ``reshape(-1, 3)`` and are therefore rejected at construction for
        ``n != 3``; pass ``norm_mode="per_frame"`` (the only mode the n-channel path
        supports today).

    Ports
    -----
    OUTPUT_SPECS
        ``rgb_image`` : float32, shape ``(-1, -1, -1, -1)``
            Stacked selected bands ``[B, H, W, len(target_wavelengths)]``.
            Port name kept as ``rgb_image`` for graph compatibility with
            downstream consumers. For the 3-channel default the output is the
            normalised RGB image; for ``n != 3`` or ``normalize_output=False`` it
            is the raw stacked bands.
        ``band_info`` : dict
            See ``forward`` for keys.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    # Override the base class's tight 3-channel contract so this selector can
    # emit an n-channel stack. Keep the rest of the base spec dict intact.
    OUTPUT_SPECS = {
        **ChannelSelectorBase.OUTPUT_SPECS,
        "rgb_image": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Composed image [B, H, W, C] in 0-1 range, or the raw stacked bands "
            "when normalize_output=False. "
            "C == 3 for the standard RGB default; "
            "C == len(target_wavelengths) for FixedWavelengthSelector with n > 3.",
        ),
    }

    def __init__(
        self,
        target_wavelengths: tuple[float, ...] = (650.0, 550.0, 450.0),
        normalize_output: bool = True,
        **kwargs: Any,
    ) -> None:
        target_wavelengths = tuple(float(w) for w in target_wavelengths)
        if len(target_wavelengths) < 1:
            raise ValueError(
                "FixedWavelengthSelector: target_wavelengths must contain at least one wavelength"
            )
        n = len(target_wavelengths)

        # The base class's running/statistical normalisation machinery assumes a
        # 3-channel output: running_min/running_max are 3-element buffers, and
        # statistical_initialization does `reshape(-1, 3)`.
        # For n != 3 those modes either silently mix unrelated channels (e.g.
        # n=6 reshapes into (-1, 3) and pairs c0+c3, c1+c4, c2+c5 per row), or
        # raise RuntimeError on non-divisible totals (n=4). Reject them at
        # construction so the failure mode is obvious. ``per_frame`` (which
        # operates only on the forward path's branch below) is the only mode
        # supported for the n != 3 case today.
        norm_mode_arg = kwargs.get("norm_mode", NormMode.RUNNING)
        norm_mode_resolved = NormMode(
            str(norm_mode_arg) if isinstance(norm_mode_arg, NormMode) else norm_mode_arg
        )
        if n != 3 and norm_mode_resolved in (NormMode.STATISTICAL, NormMode.RUNNING):
            raise ValueError(
                f"FixedWavelengthSelector: norm_mode={norm_mode_resolved.value!r} requires "
                f"exactly 3 target wavelengths (got n={n}). The running/statistical paths "
                f"rely on 3-element buffers and reshape(-1, 3). Pass "
                f"norm_mode='per_frame' (the only mode supported for n != 3) or use "
                f"len(target_wavelengths) == 3."
            )

        super().__init__(
            target_wavelengths=target_wavelengths,
            normalize_output=normalize_output,
            **kwargs,
        )
        self.target_wavelengths = target_wavelengths

        # Whether the forward path will actually normalise. The band_info flag
        # downstream MUST mirror this — `normalize_output=True` with n != 3
        # silently returns raw bands, so any consumer that trusts the flag
        # would skip a normalisation it still needs.
        self._effective_normalize_output = self.normalize_output and n == 3

        # Warn ONCE at construction (not per forward call — n and
        # normalize_output are both known here and don't change later).
        if self.normalize_output and n != 3:
            logger.warning(
                "FixedWavelengthSelector: normalize_output=True is only supported for "
                "3-channel selection; got {} target wavelengths. The forward path will "
                "return raw stacked bands; pass normalize_output=False to suppress this "
                "warning.",
                n,
            )

    def _resolve_band_indices_tensor(
        self, wavelengths: Any, cube: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve every target wavelength's index as one tensor on ``cube``'s device.

        ``wavelengths`` arrives as numpy (the cu3s loaders' convention) or as a CPU
        tensor regardless of where the cube itself lives, so the lookup is built on
        ``cube.device`` explicitly: an index tensor left on the CPU fails
        ``index_select`` against a CUDA cube.
        """
        wavelengths_t = _wavelengths_tensor(wavelengths, device=cube.device)
        targets = torch.tensor(
            list(self.target_wavelengths), dtype=torch.float32, device=cube.device
        )
        indices = self._nearest_band_indices_tensor(wavelengths_t, targets)
        return wavelengths_t, indices

    def _compute_raw_rgb(self, cube: torch.Tensor, wavelengths: Any) -> torch.Tensor:
        """Select the nearest spectral band for each target wavelength."""
        _, indices = self._resolve_band_indices_tensor(wavelengths, cube)
        return torch.index_select(cube, -1, indices)

    def forward(
        self,
        cube: torch.Tensor,
        wavelengths: Any,
        context: Context | None = None,  # noqa: ARG002
        **_: Any,
    ) -> dict[str, Any]:
        """Select bands and compose RGB image.

        Parameters
        ----------
        cube : torch.Tensor
            Hyperspectral cube [B, H, W, C].
        wavelengths : torch.Tensor
            Wavelength array [C].

        Returns
        -------
        dict[str, Any]
            Dictionary with "rgb_image" and "band_info" keys.
        """
        wavelengths_t, indices = self._resolve_band_indices_tensor(wavelengths, cube)

        # 3-channel path goes through the (running / statistical / per-frame)
        # normalisation machinery in ChannelSelectorBase. For n != 3 we always
        # stack raw bands — the construction-time guard guarantees we only see
        # `per_frame` mode here, and the n != 3 + normalize_output=True warning
        # was emitted once in __init__.
        if self._effective_normalize_output:
            rgb = self._compose_rgb(cube, indices)
        else:
            rgb = torch.index_select(cube, -1, indices)

        # Eager-only: band_info reads Python scalars out of tensors, which
        # torch.export cannot trace; it is not a tensor output, so skipping it
        # under compilation changes nothing the traced graph produces.
        if not torch.compiler.is_compiling():
            wavelengths_np = wavelengths_t.detach().cpu().numpy()
            index_list = [int(i) for i in indices.tolist()]
            n = len(self.target_wavelengths)
            band_info = {
                "strategy": "baseline_false_rgb" if n == 3 else "stacked_bands",
                "band_indices": index_list,
                "band_wavelengths_nm": [float(wavelengths_np[i]) for i in index_list],
                "target_wavelengths_nm": list(self.target_wavelengths),
                # Mirror what actually happened — `normalize_output=True` with
                # n != 3 returns raw bands, so this MUST be False there.
                "normalized_output": self._effective_normalize_output,
            }
        else:
            band_info = {}

        return {"rgb_image": rgb, "band_info": band_info}

    def export_module(self) -> torch.nn.Module:
        """Adapter taking ``wavelengths`` as a tensor; see ``_BandLookupExportAdapter``.

        The span exporter feeds a node's own ``forward`` a numpy array on the
        ``wavelengths`` port (its declared dtype), which the base class's nearest-band
        lookup cannot trace even though it is tensor ops otherwise; the adapter runs
        the same lookup with a tensor instead.
        """
        return _BandLookupExportAdapter(self)


class RangeAverageFalseRGBSelector(ChannelSelectorBase):
    """Range-based false RGB selection by averaging bands per channel.

    For each output channel (R/G/B), all spectral bands within the configured
    wavelength range are averaged per pixel. Channels with no matching bands are
    filled with zeros.

    Parameters
    ----------
    red_range : tuple[float, float]
        Inclusive wavelength range for red channel in nanometers.
    green_range : tuple[float, float]
        Inclusive wavelength range for green channel in nanometers.
    blue_range : tuple[float, float]
        Inclusive wavelength range for blue channel in nanometers.
    **kwargs : Any
        ``ChannelSelectorBase`` settings (``norm_mode``, ``apply_gamma``, ...);
        ``normalize_output=False`` returns the three averaged bands without
        rescaling or gamma.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {NodeTag.HYPERSPECTRAL, NodeTag.DIM_REDUCTION, NodeTag.PREPROCESSING, NodeTag.NUMPY}
    )

    def __init__(
        self,
        red_range: tuple[float, float] = (580.0, 650.0),
        green_range: tuple[float, float] = (500.0, 580.0),
        blue_range: tuple[float, float] = (420.0, 500.0),
        **kwargs: Any,
    ) -> None:
        for name, rng in {
            "red_range": red_range,
            "green_range": green_range,
            "blue_range": blue_range,
        }.items():
            if len(rng) != 2 or rng[0] > rng[1]:
                raise ValueError(f"{name} must be (min_nm, max_nm) with min_nm <= max_nm")

        super().__init__(
            red_range=red_range, green_range=green_range, blue_range=blue_range, **kwargs
        )
        self.red_range = red_range
        self.green_range = green_range
        self.blue_range = blue_range

        # Static channel range boundaries [3, 2]; buffer so .to(device) moves it.
        self.register_buffer(
            "_ranges",
            torch.tensor(
                [
                    [red_range[0], red_range[1]],
                    [green_range[0], green_range[1]],
                    [blue_range[0], blue_range[1]],
                ],
                dtype=torch.float32,
            ),
        )
        # Wavelength-dependent channel weights; lazily computed on first forward.
        self.register_buffer("_avg_weights", None, persistent=False)
        self.register_buffer("_avg_mask", None, persistent=False)
        self._cached_wl_key: tuple[float, ...] | None = None

    def _build_channel_weights(
        self, wavelengths_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build per-channel averaging weights and inclusion mask from wavelength ranges."""
        # Use pre-registered _ranges buffer (moves with .to(device)).
        ranges_t = self._ranges.to(device=wavelengths_t.device, dtype=wavelengths_t.dtype)
        low = ranges_t[:, 0:1]  # [3,1]
        high = ranges_t[:, 1:2]  # [3,1]

        # channel_mask[k, c] == True iff wavelength c belongs to channel k range.
        channel_mask = (wavelengths_t.unsqueeze(0) >= low) & (wavelengths_t.unsqueeze(0) <= high)

        counts = channel_mask.sum(dim=1, keepdim=True)  # [3,1]
        weights = channel_mask.to(torch.float32) / counts.clamp_min(1).to(torch.float32)
        return weights, channel_mask

    def _ensure_weights(self, wavelengths: Any, device: torch.device) -> None:
        """Lazily compute & cache channel weights when wavelengths change."""
        wavelengths_t = _wavelengths_tensor(wavelengths, device)
        wl_key = tuple(wavelengths_t.tolist())
        if self._avg_weights is None or self._cached_wl_key != wl_key:
            self._avg_weights, self._avg_mask = self._build_channel_weights(wavelengths_t)
            self._cached_wl_key = wl_key

    def _compute_raw_rgb(self, cube: torch.Tensor, wavelengths: Any) -> torch.Tensor:
        """Compute RGB by weighted averaging of bands within each spectral range."""
        self._ensure_weights(wavelengths, cube.device)
        return torch.einsum("bhwc,kc->bhwk", cube, self._avg_weights)

    def forward(
        self,
        cube: torch.Tensor,
        wavelengths: Any,
        context: Context | None = None,  # noqa: ARG002
        **_: Any,
    ) -> dict[str, Any]:
        """Average spectral bands inside RGB ranges and compose normalized RGB."""
        wavelengths_t = _wavelengths_tensor(wavelengths, cube.device)

        # Vectorized channel averaging:
        # cube [B,H,W,C] and weights [3,C] -> rgb [B,H,W,3]
        rgb = self._compute_raw_rgb(cube, wavelengths)
        rgb = self._normalize_rgb(rgb)

        channel_indices = [
            torch.where(self._avg_mask[i])[0].tolist() for i in range(self._avg_mask.shape[0])
        ]
        channel_names = ["red", "green", "blue"]
        missing_channels = [
            channel_names[i] for i, indices in enumerate(channel_indices) if len(indices) == 0
        ]

        band_info = {
            "strategy": "range_average_false_rgb",
            "band_indices": channel_indices,  # [R, G, B]
            "band_wavelengths_nm": [wavelengths_t[idxs].tolist() for idxs in channel_indices],
            "ranges_nm": {
                "red": [float(self.red_range[0]), float(self.red_range[1])],
                "green": [float(self.green_range[0]), float(self.green_range[1])],
                "blue": [float(self.blue_range[0]), float(self.blue_range[1])],
            },
            "aggregation": "mean",
            "missing_channels": missing_channels,
            "normalized_output": self.normalize_output,
        }
        return {"rgb_image": rgb, "band_info": band_info}


class FastRGBSelector(ChannelSelectorBase):
    """cuvis-next parity FastRGB renderer.

    This selector mirrors the cuvis `fast_rgb` user-plugin behavior:

    - Per-channel contiguous spectral range averaging.
    - Dynamic per-frame normalization by global RGB mean when enabled.
    - Static reflectance-style scaling when normalization is disabled.
    - 8-bit quantization before returning float RGB in [0, 1].
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {NodeTag.HYPERSPECTRAL, NodeTag.DIM_REDUCTION, NodeTag.PREPROCESSING, NodeTag.NUMPY}
    )

    _REFLECTANCE_100 = 10000.0

    OUTPUT_SPECS = {**ChannelSelectorBase.OUTPUT_SPECS, "rgb_image": _UNIT_RANGE_RGB_IMAGE_SPEC}

    # FastRGB has its own scaling path and never uses the base normalisation.
    _USES_BASE_NORMALIZATION = False
    _IGNORED_NORMALIZATION_DEFAULTS = {"norm_mode": NormMode.PER_FRAME, "apply_gamma": False}
    HPARAM_EXCLUDE = _BASE_NORMALIZATION_KEYS

    def __init__(
        self,
        red_range: tuple[float, float] = (580.0, 650.0),
        green_range: tuple[float, float] = (500.0, 580.0),
        blue_range: tuple[float, float] = (420.0, 500.0),
        normalization_strength: float = 0.75,
        **kwargs: Any,
    ) -> None:
        for name, rng in {
            "red_range": red_range,
            "green_range": green_range,
            "blue_range": blue_range,
        }.items():
            if len(rng) != 2 or rng[0] > rng[1]:
                raise ValueError(f"{name} must be (min_nm, max_nm) with min_nm <= max_nm")

        self._pop_ignored_normalization_settings(kwargs)
        super().__init__(
            red_range=red_range,
            green_range=green_range,
            blue_range=blue_range,
            normalization_strength=float(normalization_strength),
            **kwargs,
        )
        self.red_range = red_range
        self.green_range = green_range
        self.blue_range = blue_range
        self.normalization_strength = float(normalization_strength)

        self.register_buffer(
            "_ranges",
            torch.tensor(
                [
                    [red_range[0], red_range[1]],
                    [green_range[0], green_range[1]],
                    [blue_range[0], blue_range[1]],
                ],
                dtype=torch.float32,
            ),
        )
        self.register_buffer("_channel_bounds", None, persistent=False)
        self.register_buffer("_channel_valid", None, persistent=False)
        self._cached_wl_key: tuple[float, ...] | None = None

    def _ensure_channel_bounds(self, wavelengths: Any, device: torch.device) -> None:
        """Resolve and cache contiguous index bounds for each RGB range."""
        wavelengths_t = _wavelengths_tensor(wavelengths, device)
        wl_key = tuple(wavelengths_t.tolist())
        if self._channel_bounds is not None and self._cached_wl_key == wl_key:
            return

        ranges_t = self._ranges.to(device=wavelengths_t.device, dtype=wavelengths_t.dtype)
        bounds = torch.zeros((3, 2), dtype=torch.int64, device=device)
        valid = torch.zeros((3,), dtype=torch.bool, device=device)

        for c in range(3):
            low_nm = ranges_t[c, 0]
            high_nm = ranges_t[c, 1]
            mask = (wavelengths_t >= low_nm) & (wavelengths_t <= high_nm)
            idx = torch.where(mask)[0]
            if idx.numel() > 0:
                valid[c] = True
                bounds[c, 0] = idx[0].to(torch.int64)
                bounds[c, 1] = idx[-1].to(torch.int64)

        self._channel_bounds = bounds
        self._channel_valid = valid
        self._cached_wl_key = wl_key

    def _compute_raw_rgb(self, cube: torch.Tensor, wavelengths: Any) -> torch.Tensor:
        """Compute unscaled FastRGB channel means from contiguous wavelength ranges."""
        self._ensure_channel_bounds(wavelengths, device=cube.device)

        channels: list[torch.Tensor] = []
        for c in range(3):
            if bool(self._channel_valid[c].item()):
                low = int(self._channel_bounds[c, 0].item())
                high = int(self._channel_bounds[c, 1].item())
                channels.append(cube[..., low : high + 1].mean(dim=-1))
            else:
                channels.append(torch.zeros_like(cube[..., 0]))
        return torch.stack(channels, dim=-1)

    @staticmethod
    def _quantize_to_u8(rgb_scaled: torch.Tensor) -> torch.Tensor:
        """Round-to-nearest-even and clamp to uint8 domain."""
        return torch.round(rgb_scaled).clamp_(0.0, 255.0).to(torch.uint8)

    def _fast_rgb_scale(self, raw_rgb: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Apply cuvis parity scaling and return quantized float RGB in [0,1]."""
        if self.normalization_strength > 1.0e-3:
            avg_val = float(raw_rgb.mean().item())
            factor = 0.0 if avg_val <= 1.0e-12 else (self.normalization_strength * 128.0) / avg_val
        else:
            factor = 255.0 / self._REFLECTANCE_100

        rgb_u8 = self._quantize_to_u8(raw_rgb * factor)
        rgb = rgb_u8.to(dtype=torch.float32) / 255.0
        return rgb, factor

    def forward(
        self,
        cube: torch.Tensor,
        wavelengths: Any,
        context: Context | None = None,  # noqa: ARG002
        **_: Any,
    ) -> dict[str, Any]:
        """Render fast_rgb output with cuvis-next parity scaling."""
        wavelengths_t = _wavelengths_tensor(wavelengths, cube.device)
        raw_rgb = self._compute_raw_rgb(cube, wavelengths_t)
        rgb, factor = self._fast_rgb_scale(raw_rgb)

        channel_indices: list[list[int]] = []
        missing_channels: list[str] = []
        channel_names = ["red", "green", "blue"]
        for c in range(3):
            if bool(self._channel_valid[c].item()):
                low = int(self._channel_bounds[c, 0].item())
                high = int(self._channel_bounds[c, 1].item())
                channel_indices.append(list(range(low, high + 1)))
            else:
                channel_indices.append([])
                missing_channels.append(channel_names[c])

        band_info = {
            "strategy": "fast_rgb",
            "band_indices": channel_indices,
            "band_wavelengths_nm": [wavelengths_t[idxs].tolist() for idxs in channel_indices],
            "ranges_nm": {
                "red": [float(self.red_range[0]), float(self.red_range[1])],
                "green": [float(self.green_range[0]), float(self.green_range[1])],
                "blue": [float(self.blue_range[0]), float(self.blue_range[1])],
            },
            "aggregation": "mean",
            "normalization_strength": float(self.normalization_strength),
            "applied_scale_factor": float(factor),
            "missing_channels": missing_channels,
        }
        return {"rgb_image": rgb, "band_info": band_info}


class HighContrastSelector(ChannelSelectorBase):
    """Data-driven band selection using spatial variance + Laplacian energy.

    For each wavelength window, selects the band with the highest score based on:
    score = variance + alpha * Laplacian_energy

    This produces "high contrast" images that may work better for visual
    anomaly detection.

    Parameters
    ----------
    windows : Sequence[tuple[float, float]]
        Wavelength windows for Blue, Green, Red channels.
        Default: ((440, 500), (500, 580), (610, 700)) for visible spectrum.
    alpha : float
        Weight for Laplacian energy term. Default: 0.1
    **kwargs : Any
        ``ChannelSelectorBase`` settings (``norm_mode``, ``apply_gamma``, ...);
        ``normalize_output=False`` returns the three selected bands without
        rescaling or gamma.

    Notes
    -----
    Does not export with the dynamo exporter: ``_select_indices`` picks the band
    per window from the batch's own pixel values (variance, Laplacian energy) with
    numpy and scipy, round-tripping through ``cube[0].cpu().numpy()``. Unlike the
    other selectors' band lookup, the choice is content-dependent, not a function
    of ``wavelengths`` alone, so caching a traced lookup from one eager call (as
    :class:`CIETristimulusRGBSelector` does for its wavelength-dependent weights)
    would freeze the band choice to whatever the priming frame happened to select.
    No ``NodeTag.ONNX``.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {NodeTag.HYPERSPECTRAL, NodeTag.DIM_REDUCTION, NodeTag.PREPROCESSING, NodeTag.NUMPY}
    )

    def __init__(
        self,
        windows: Sequence[tuple[float, float]] = ((440, 500), (500, 580), (610, 700)),
        alpha: float = 0.1,
        **kwargs,
    ) -> None:
        super().__init__(windows=windows, alpha=alpha, **kwargs)
        self.windows = list(windows)
        self.alpha = alpha

    def forward(
        self,
        cube: torch.Tensor,
        wavelengths: Any,
        context: Context | None = None,  # noqa: ARG002
        **_: Any,
    ) -> dict[str, Any]:
        """Select high-contrast bands and compose RGB image.

        Parameters
        ----------
        cube : torch.Tensor
            Hyperspectral cube [B, H, W, C].
        wavelengths : torch.Tensor
            Wavelength array [C].

        Returns
        -------
        dict[str, Any]
            Dictionary with "rgb_image" and "band_info" keys.
        """
        wavelengths_np = np.asarray(wavelengths, dtype=np.float32)
        selected_indices = self._select_indices(cube, wavelengths_np)
        rgb = self._compose_rgb(cube, selected_indices)

        band_info = {
            "strategy": "high_contrast",
            "band_indices": selected_indices,
            "band_wavelengths_nm": [float(wavelengths_np[i]) for i in selected_indices],
            "windows_nm": [[float(s), float(e)] for s, e in self.windows],
            "alpha": self.alpha,
            "normalized_output": self.normalize_output,
        }

        return {"rgb_image": rgb, "band_info": band_info}

    def _select_indices(self, cube: torch.Tensor, wavelengths_np: np.ndarray) -> list[int]:
        """Select the highest-contrast band per window (variance + Laplacian energy)."""
        # Use first batch item for band selection
        cube_np = cube[0].cpu().numpy()

        selected_indices: list[int] = []
        for start, end in self.windows:
            mask = (wavelengths_np >= start) & (wavelengths_np <= end)
            window_indices = np.where(mask)[0]

            if len(window_indices) == 0:
                # Fallback to nearest single wavelength
                nearest = self._nearest_band_index(wavelengths_np, (start + end) / 2.0)
                selected_indices.append(int(nearest))
                continue

            scores = []
            for idx in window_indices:
                band = cube_np[..., idx]
                variance = float(np.var(band))
                lap_energy = float(np.mean(np.abs(laplace(band))))
                scores.append(variance + self.alpha * lap_energy)

            best_idx = int(window_indices[int(np.argmax(scores))])
            selected_indices.append(best_idx)

        return selected_indices

    def _compute_raw_rgb(self, cube: torch.Tensor, wavelengths: Any) -> torch.Tensor:
        """Compose unnormalized RGB from the selected high-contrast bands."""
        wavelengths_np = np.asarray(wavelengths, dtype=np.float32)
        selected_indices = self._select_indices(cube, wavelengths_np)
        bands = [cube[..., idx] for idx in selected_indices]  # each [B, H, W]
        return torch.stack(bands, dim=-1)  # [B, H, W, 3], unnormalized


class CIRSelector(ChannelSelectorBase):
    """Color Infrared (CIR) false color composition.

    Maps NIR to Red, Red to Green, Green to Blue for false-color composites.
    This is useful for highlighting vegetation and certain anomalies.

    Parameters
    ----------
    nir_nm : float
        Near-infrared wavelength in nm. Default: 860.0
    red_nm : float
        Red wavelength in nm. Default: 670.0
    green_nm : float
        Green wavelength in nm. Default: 560.0
    **kwargs : Any
        ``ChannelSelectorBase`` settings (``norm_mode``, ``apply_gamma``, ...);
        ``normalize_output=False`` returns the three raw bands without rescaling or
        gamma, for a cube an upstream node (for example ``MinMaxNormalizer``) has
        already scaled.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    def __init__(
        self,
        nir_nm: float = 860.0,
        red_nm: float = 670.0,
        green_nm: float = 560.0,
        **kwargs,
    ) -> None:
        super().__init__(nir_nm=nir_nm, red_nm=red_nm, green_nm=green_nm, **kwargs)
        self.nir_nm = nir_nm
        self.red_nm = red_nm
        self.green_nm = green_nm

    def _resolve_band_indices(self, wavelengths: Any) -> tuple[int, int, int]:
        """Resolve nearest spectral indices for CIR channel mapping (eager, numpy)."""
        wavelengths_np = np.asarray(wavelengths, dtype=np.float32).ravel()
        # CIR mapping: NIR -> R, Red -> G, Green -> B
        nir_idx = self._nearest_band_index(wavelengths_np, self.nir_nm)
        red_idx = self._nearest_band_index(wavelengths_np, self.red_nm)
        green_idx = self._nearest_band_index(wavelengths_np, self.green_nm)
        return nir_idx, red_idx, green_idx

    def _resolve_band_indices_tensor(
        self, wavelengths: Any, cube: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve the NIR/Red/Green indices as a ``[3]`` int64 tensor on ``cube``'s device.

        ``wavelengths`` arrives as numpy (the cu3s loaders' convention) or as a CPU
        tensor regardless of where the cube itself lives, so the lookup is built on
        ``cube.device`` explicitly: an index tensor left on the CPU fails
        ``index_select`` against a CUDA cube.
        """
        wavelengths_t = _wavelengths_tensor(wavelengths, device=cube.device)
        targets = torch.tensor(
            [self.nir_nm, self.red_nm, self.green_nm], dtype=torch.float32, device=cube.device
        )
        indices = self._nearest_band_indices_tensor(wavelengths_t, targets)
        return wavelengths_t, indices

    def _compute_raw_rgb(self, cube: torch.Tensor, wavelengths: Any) -> torch.Tensor:
        """Compose unnormalized CIR RGB tensor [B, H, W, 3]."""
        _, indices = self._resolve_band_indices_tensor(wavelengths, cube)
        return torch.index_select(cube, -1, indices)

    def forward(
        self,
        cube: torch.Tensor,
        wavelengths: Any,
        context: Context | None = None,  # noqa: ARG002
        **_: Any,
    ) -> dict[str, Any]:
        """Select CIR bands and compose false-color image.

        Parameters
        ----------
        cube : torch.Tensor
            Hyperspectral cube [B, H, W, C].
        wavelengths : torch.Tensor
            Wavelength array [C].

        Returns
        -------
        dict[str, Any]
            Dictionary with "rgb_image" and "band_info" keys.
        """
        wavelengths_t, indices = self._resolve_band_indices_tensor(wavelengths, cube)
        rgb = self._normalize_rgb(self._compute_raw_rgb(cube, wavelengths_t))

        # Eager-only: band_info reads Python scalars out of tensors, which
        # torch.export cannot trace; it is not a tensor output, so skipping it
        # under compilation changes nothing the traced graph produces.
        if not torch.compiler.is_compiling():
            wavelengths_np = wavelengths_t.detach().cpu().numpy()
            index_list = [int(i) for i in indices.tolist()]
            band_info = {
                "strategy": "cir_false_color",
                "band_indices": index_list,
                "band_wavelengths_nm": [float(wavelengths_np[i]) for i in index_list],
                "target_wavelengths_nm": [self.nir_nm, self.red_nm, self.green_nm],
                "channel_mapping": {"R": "NIR", "G": "Red", "B": "Green"},
                "normalized_output": self.normalize_output,
            }
        else:
            band_info = {}

        return {"rgb_image": rgb, "band_info": band_info}

    def export_module(self) -> torch.nn.Module:
        """Adapter taking ``wavelengths`` as a tensor; see ``_BandLookupExportAdapter``.

        The span exporter feeds a node's own ``forward`` a numpy array on the
        ``wavelengths`` port (its declared dtype), which the base class's nearest-band
        lookup cannot trace even though it is tensor ops otherwise; the adapter runs
        the same lookup with a tensor instead.
        """
        return _BandLookupExportAdapter(self)


class CIETristimulusRGBSelector(ChannelSelectorBase):
    """CIE 1931 tristimulus-based RGB rendering.

    Treats the cube as reflectance, renders it under an illuminant by
    integrating each pixel's spectrum with the CIE 1931 2-degree standard
    observer color matching functions (x_bar, y_bar, z_bar), and converts
    from CIE XYZ to linear sRGB (Rec. 709 primaries, D65 white).

    With ``illuminant="D65"`` (default) the integrand is weighted with the CIE
    standard illuminant D65 spectrum and the result is white normalised: a
    perfect white reflector (reflectance 1.0 in every band) has Y = 1 and maps
    to linear sRGB (1, 1, 1), and reflectance scales linearly from there.

    The sensor grid rarely covers the full CMF range of 380 to 780 nm (an
    XMR camera starts at 430 nm and so misses part of z_bar). The white
    normalisation is computed on the sensor grid itself: the white the
    covered bands can see is adapted to the D65 white with the Bradford
    transform, so white and greys stay neutral. Colours whose energy sits in
    the uncovered part of the range (violets below the first band) are still
    rendered without that energy. ``band_info`` reports the share of the full
    range D65 white that the sensor bands capture, per tristimulus component,
    as ``white_xyz_coverage`` (about 0.98, 1.00, 0.91 on an XMR grid), and a
    warning is logged once when any component is below 99 %. When any
    component is below 50 % (a grid starting at 500 nm sees about 5 % of
    z_bar) the white is not adapted, because that would amplify a near zero
    cone response: only Y of the white is normalised to 1, white and greys
    are not neutral, and ``band_info["white_adapted"]`` is False.

    ``illuminant="E"`` keeps the behaviour of cuvis-ai 0.18.1 and earlier:
    reflectance integrated with the bare CMFs (equal energy illuminant E), no
    white normalisation and no chromatic adaptation. A perfect white then
    renders warm in linear sRGB (about (1.00, 0.81, 0.67) relative on an XMR
    grid). Use it only to reproduce outputs of older pipelines. The running
    bounds of ``ChannelSelectorBase`` are fitted on the raw scale of one
    illuminant, so a checkpoint whose bounds were fitted under another
    illuminant than the configured one (every checkpoint written before the
    illuminant option existed was fitted under E) drops them on load with a
    warning: in ``running`` mode the node warms up again, in ``statistical``
    mode it renders per frame until it is re-fitted. With
    ``normalize_output=False`` the bounds play no part and the reset is silent.

    The rendered linear sRGB is clamped at 0, then normalised to [0, 1] per
    channel and optionally gamma encoded by ``ChannelSelectorBase`` (see
    ``norm_mode`` and ``apply_gamma``); with ``normalize_output=False`` the
    clamped linear sRGB is returned as is. Because that normalisation is per
    channel, the absolute white scale only shows in ``_compute_raw_rgb``, and
    the per channel bounds act as a scene dependent white balance: a white or
    grey pixel in ``rgb_image`` is neutral only when the channel bounds happen
    to be. The illuminant choice still changes the colour balance of the
    output, because D65 reweights the wavelengths within each channel.

    For wavelengths outside the visible range (approx. >780 nm), the CMFs are
    zero, so NIR bands do not contribute to the output.

    Parameters
    ----------
    illuminant : {"D65", "E"}
        Illuminant the reflectance is rendered under. Default: "D65".
    **kwargs : Any
        Passed to ``ChannelSelectorBase`` (``norm_mode``, ``apply_gamma``, ...);
        ``normalize_output=False`` returns the clamped linear sRGB as is, without
        rescaling or gamma.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    # CIE 1931 2-degree observer CMFs at 5 nm intervals, 380-780 nm.
    # Source: CIE 015:2004, Table 1 (standard tabulation).
    # fmt: off
    _CMF_WAVELENGTHS = np.array([
        380, 385, 390, 395, 400, 405, 410, 415, 420, 425,
        430, 435, 440, 445, 450, 455, 460, 465, 470, 475,
        480, 485, 490, 495, 500, 505, 510, 515, 520, 525,
        530, 535, 540, 545, 550, 555, 560, 565, 570, 575,
        580, 585, 590, 595, 600, 605, 610, 615, 620, 625,
        630, 635, 640, 645, 650, 655, 660, 665, 670, 675,
        680, 685, 690, 695, 700, 705, 710, 715, 720, 725,
        730, 735, 740, 745, 750, 755, 760, 765, 770, 775, 780,
    ], dtype=np.float64)

    _X_BAR = np.array([
        0.0014, 0.0022, 0.0042, 0.0076, 0.0143, 0.0232, 0.0435, 0.0776,
        0.1344, 0.2148, 0.2839, 0.3285, 0.3483, 0.3481, 0.3362, 0.3187,
        0.2908, 0.2511, 0.1954, 0.1421, 0.0956, 0.0580, 0.0320, 0.0147,
        0.0049, 0.0024, 0.0093, 0.0291, 0.0633, 0.1096, 0.1655, 0.2257,
        0.2904, 0.3597, 0.4334, 0.5121, 0.5945, 0.6784, 0.7621, 0.8425,
        0.9163, 0.9786, 1.0263, 1.0567, 1.0622, 1.0456, 1.0026, 0.9384,
        0.8544, 0.7514, 0.6424, 0.5419, 0.4479, 0.3608, 0.2835, 0.2187,
        0.1649, 0.1212, 0.0874, 0.0636, 0.0468, 0.0329, 0.0227, 0.0158,
        0.0114, 0.0081, 0.0058, 0.0041, 0.0029, 0.0020, 0.0014, 0.0010,
        0.0007, 0.0005, 0.0003, 0.0002, 0.0002, 0.0001, 0.0001, 0.0001,
        0.0000,
    ], dtype=np.float64)

    _Y_BAR = np.array([
        0.0000, 0.0001, 0.0001, 0.0002, 0.0004, 0.0006, 0.0012, 0.0022,
        0.0040, 0.0073, 0.0116, 0.0168, 0.0230, 0.0298, 0.0380, 0.0480,
        0.0600, 0.0739, 0.0910, 0.1126, 0.1390, 0.1693, 0.2080, 0.2586,
        0.3230, 0.4073, 0.5030, 0.6082, 0.7100, 0.7932, 0.8620, 0.9149,
        0.9540, 0.9803, 0.9950, 1.0000, 0.9950, 0.9786, 0.9520, 0.9154,
        0.8700, 0.8163, 0.7570, 0.6949, 0.6310, 0.5668, 0.5030, 0.4412,
        0.3810, 0.3210, 0.2650, 0.2170, 0.1750, 0.1382, 0.1070, 0.0816,
        0.0610, 0.0446, 0.0320, 0.0232, 0.0170, 0.0119, 0.0082, 0.0057,
        0.0041, 0.0029, 0.0021, 0.0015, 0.0010, 0.0007, 0.0005, 0.0004,
        0.0002, 0.0002, 0.0001, 0.0001, 0.0001, 0.0000, 0.0000, 0.0000,
        0.0000,
    ], dtype=np.float64)

    _Z_BAR = np.array([
        0.0065, 0.0105, 0.0201, 0.0362, 0.0679, 0.1102, 0.2074, 0.3713,
        0.6456, 1.0391, 1.3856, 1.6230, 1.7471, 1.7826, 1.7721, 1.7441,
        1.6692, 1.5281, 1.2876, 1.0419, 0.8130, 0.6162, 0.4652, 0.3533,
        0.2720, 0.2123, 0.1582, 0.1117, 0.0782, 0.0573, 0.0422, 0.0298,
        0.0203, 0.0134, 0.0087, 0.0057, 0.0039, 0.0027, 0.0021, 0.0018,
        0.0017, 0.0014, 0.0011, 0.0010, 0.0008, 0.0006, 0.0003, 0.0002,
        0.0002, 0.0001, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
        0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
        0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
        0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
        0.0000,
    ], dtype=np.float64)

    # CIE standard illuminant D65 relative spectral power, same 5 nm grid.
    # Source: CIE S 014-2 / ISO 11664-2 (normalised to 100 at 560 nm).
    _D65_SPD = np.array([
        49.9755, 52.3118, 54.6482, 68.7015, 82.7549, 87.1204, 91.4860, 92.4589,
        93.4318, 90.0570, 86.6823, 95.7736, 104.865, 110.936, 117.008, 117.410,
        117.812, 116.336, 114.861, 115.392, 115.923, 112.367, 108.811, 109.082,
        109.354, 108.578, 107.802, 106.296, 104.790, 106.239, 107.689, 106.047,
        104.405, 104.225, 104.046, 102.023, 100.000, 98.1671, 96.3342, 96.0611,
        95.7880, 92.2368, 88.6856, 89.3459, 90.0062, 89.8026, 89.5991, 88.6489,
        87.6987, 85.4936, 83.2886, 83.4939, 83.6992, 81.8630, 80.0268, 80.1207,
        80.2146, 81.2462, 82.2778, 80.2810, 78.2842, 74.0027, 69.7213, 70.6652,
        71.6091, 72.9790, 74.3490, 67.9765, 61.6040, 65.7448, 69.8856, 72.4863,
        75.0870, 69.3398, 63.5927, 55.0054, 46.4182, 56.6118, 66.8054, 65.0941,
        63.3828,
    ], dtype=np.float64)
    # fmt: on

    # Bradford cone response matrix (XYZ -> LMS), for adapting the white the
    # sensor grid sees to the sRGB (D65) white.
    _BRADFORD = np.array(
        [
            [0.8951, 0.2664, -0.1614],
            [-0.7502, 1.7135, 0.0367],
            [0.0389, -0.0685, 1.0296],
        ],
        dtype=np.float64,
    )

    _ILLUMINANTS = ("D65", "E")
    _MIN_WHITE_XYZ_COVERAGE = 0.99
    _MIN_ADAPTABLE_XYZ_COVERAGE = 0.5

    # XYZ -> linear sRGB matrix (IEC 61966-2-1 / Rec. 709 primaries, D65).
    _XYZ_TO_SRGB = np.array(
        [
            [3.2406255, -1.5372080, -0.4986286],
            [-0.9689307, 1.8757561, 0.0415175],
            [0.0557101, -0.2040211, 1.0569959],
        ],
        dtype=np.float64,
    )

    def __init__(self, illuminant: Literal["D65", "E"] = "D65", **kwargs: Any) -> None:
        if illuminant not in self._ILLUMINANTS:
            raise ValueError(f"illuminant must be one of {self._ILLUMINANTS}, got {illuminant!r}")
        super().__init__(illuminant=illuminant, **kwargs)
        self.illuminant = illuminant

        # Static XYZ -> linear sRGB matrix; buffer so .to(device) moves it.
        self.register_buffer(
            "_xyz_to_srgb_matrix",
            torch.from_numpy(self._XYZ_TO_SRGB.astype(np.float32)),
        )
        # Wavelength-dependent CMF integration weights; lazily computed on first forward.
        self.register_buffer("_cmf_weights", None, persistent=False)
        self._cached_wl_key: tuple[float, ...] | None = None
        self._cached_n_visible: int = 0
        self._cached_white_xyz_coverage: list[float] | None = None
        self._cached_white_adapted: bool | None = None
        self._coverage_warned = False
        # The rendering the running bounds were fitted under (index into _ILLUMINANTS). The raw
        # linear sRGB scale differs about 100x between the two, so bounds fitted under
        # another rendering than the configured one are discarded on load.
        self.register_buffer(
            "_bounds_illuminant", torch.tensor(self._ILLUMINANTS.index(illuminant))
        )
        self._discarded_fitted_bounds = False

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        """Load the buffers; discard running bounds fitted under another illuminant."""
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        # Checkpoints written before the marker existed were all fitted under E.
        marker_key = prefix + "_bounds_illuminant"
        loaded_min = state_dict.get(prefix + "running_min")
        fitted = loaded_min is not None and not bool(torch.isnan(loaded_min).any())
        if marker_key in missing_keys:
            missing_keys.remove(marker_key)
            fitted_under = "E" if fitted else self.illuminant
        else:
            fitted_under = self._ILLUMINANTS[int(self._bounds_illuminant.item())]
        self._bounds_illuminant.fill_(self._ILLUMINANTS.index(self.illuminant))
        if not fitted or fitted_under == self.illuminant:
            return
        self.running_min.fill_(float("nan"))
        self.running_max.fill_(float("nan"))
        self._norm_frame_count.zero_()
        self._discarded_fitted_bounds = True
        if self.norm_mode == NormMode.PER_FRAME or not self.normalize_output:
            return
        consequence = (
            "re-warming over the next frames"
            if self.norm_mode == NormMode.RUNNING
            else "rendering per frame until the node is re-fitted (restore-trainrun validate or test)"
        )
        logger.warning(
            f"CIETristimulusRGBSelector: the checkpoint's running bounds were fitted under "
            f"illuminant {fitted_under}, but the node renders under {self.illuminant}; the bounds "
            f"are discarded, {consequence}. Set illuminant: {fitted_under} to keep them."
        )

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False) -> Any:
        """Load the state dict; a node whose fitted bounds were discarded is not fitted."""
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        # Node.load_state_dict marks the node as fitted after the hooks ran.
        if self._discarded_fitted_bounds:
            self._statistically_initialized = False
            self._discarded_fitted_bounds = False
        return result

    def _interpolate_cmfs(
        self,
        wavelengths_nm: np.ndarray,
    ) -> np.ndarray:
        """Interpolate CIE CMFs to the sensor's wavelength grid.

        Parameters
        ----------
        wavelengths_nm : np.ndarray
            Sensor wavelengths in nm, shape (C,).

        Returns
        -------
        np.ndarray
            CMF weights, shape (3, C) — rows are x_bar, y_bar, z_bar.
        """
        return np.stack(
            [
                np.interp(wavelengths_nm, self._CMF_WAVELENGTHS, bar, left=0.0, right=0.0)
                for bar in (self._X_BAR, self._Y_BAR, self._Z_BAR)
            ],
            axis=0,
        )  # (3, C)

    def _ensure_cmf_weights(self, wavelengths: Any, device: torch.device) -> None:
        """Lazily compute & cache CMF integration weights when wavelengths change.

        The interpolation (``np.interp`` against the CIE tables) is numpy-only and
        keyed by the exact wavelength values, which ``torch.export`` cannot trace.
        A deployed sensor's wavelength grid is fixed, so under compilation this
        reuses whatever weights an earlier eager call already cached instead of
        recomputing them; the span exporter always runs that eager call first on
        the same wavelengths before it traces the copy (see
        ``cuvis_ai_core.pipeline.export.PipelineSpanModule``).
        """
        if torch.compiler.is_compiling():
            if self._cmf_weights is None:
                raise RuntimeError(
                    "CIETristimulusRGBSelector: no cached CMF weights to export; run the node "
                    "eagerly on the deployment wavelengths before exporting its span."
                )
            return
        wavelengths_np = np.asarray(wavelengths, dtype=np.float64).ravel()
        wl_key = tuple(wavelengths_np.tolist())
        if self._cmf_weights is None or self._cached_wl_key != wl_key:
            cmfs = self._interpolate_cmfs(wavelengths_np)
            spacing = np.gradient(wavelengths_np)
            iw = cmfs * spacing[np.newaxis, :]
            if self.illuminant == "D65":
                iw = self._d65_white_normalised_weights(wavelengths_np, iw)
            self._cmf_weights = torch.from_numpy(iw.astype(np.float32)).to(device=device)
            self._cached_wl_key = wl_key
            self._cached_n_visible = int((cmfs.sum(axis=0) > 1e-6).sum())

    def _d65_white_normalised_weights(
        self, wavelengths_nm: np.ndarray, cmf_weights: np.ndarray
    ) -> np.ndarray:
        """Weight the CMF integration weights with D65 and map a perfect white to sRGB white.

        Parameters
        ----------
        wavelengths_nm : np.ndarray
            Sensor wavelengths in nm, shape (C,).
        cmf_weights : np.ndarray
            Bare CMF integration weights (CMF times band spacing), shape (3, C).

        Returns
        -------
        np.ndarray
            XYZ integration weights, shape (3, C), that map reflectance 1.0 in
            every band to the XYZ of the sRGB white (Y = 1, linear sRGB (1, 1, 1)).
        """
        spd = np.interp(wavelengths_nm, self._CMF_WAVELENGTHS, self._D65_SPD)
        weights = cmf_weights * spd[np.newaxis, :]
        white_xyz = weights.sum(axis=1)

        full_range_white = np.array(
            [np.sum(self._D65_SPD * bar) * 5.0 for bar in (self._X_BAR, self._Y_BAR, self._Z_BAR)]
        )
        coverage = white_xyz / full_range_white
        self._cached_white_xyz_coverage = [round(float(c), 4) for c in coverage]
        # Adapting a white the bands barely see would amplify a near zero cone response.
        self._cached_white_adapted = bool(coverage.min() >= self._MIN_ADAPTABLE_XYZ_COVERAGE)
        if coverage.min() < self._MIN_WHITE_XYZ_COVERAGE and not self._coverage_warned:
            self._coverage_warned = True
            consequence = (
                "white stays neutral after adaptation, but colours with energy outside the "
                "sensor range are rendered without it."
                if self._cached_white_adapted
                else "too little to adapt the white, so only Y is normalised and white and "
                "greys are not neutral."
            )
            logger.warning(
                f"CIETristimulusRGBSelector: the sensor bands ({wavelengths_nm[0]:.0f} to "
                f"{wavelengths_nm[-1]:.0f} nm) capture X, Y, Z = "
                f"{', '.join(f'{100.0 * c:.1f} %' for c in coverage)} of the D65 white over the "
                f"380 to 780 nm CMF range; {consequence}"
            )
        if white_xyz[1] <= 0.0:
            # No band inside the CMF range: nothing to normalise, the output stays black.
            self._cached_white_adapted = False
            return weights
        if not self._cached_white_adapted:
            return weights / white_xyz[1]

        # sRGB white in XYZ (Y = 1), taken from the matrix so it maps to (1, 1, 1) exactly.
        target_white = np.linalg.solve(self._XYZ_TO_SRGB, np.ones(3))
        lms_gain = (self._BRADFORD @ target_white) / (self._BRADFORD @ white_xyz)
        adaptation = np.linalg.solve(self._BRADFORD, lms_gain[:, np.newaxis] * self._BRADFORD)
        return adaptation @ weights

    def _compute_raw_rgb(self, cube: torch.Tensor, wavelengths: Any) -> torch.Tensor:
        """Convert spectral cube to linear sRGB via CIE XYZ tristimulus integration."""
        self._ensure_cmf_weights(wavelengths, cube.device)
        xyz = torch.einsum("bhwc,kc->bhwk", cube, self._cmf_weights)
        rgb_linear = torch.einsum("bhwj,ij->bhwi", xyz, self._xyz_to_srgb_matrix)
        return rgb_linear.clamp_min(0.0)

    def forward(
        self,
        cube: torch.Tensor,
        wavelengths: Any,
        context: Context | None = None,  # noqa: ARG002
        **_: Any,
    ) -> dict[str, Any]:
        """Convert HSI cube to sRGB via CIE 1931 tristimulus integration.

        Parameters
        ----------
        cube : torch.Tensor
            Hyperspectral cube [B, H, W, C].
        wavelengths : torch.Tensor | np.ndarray
            Wavelength array [C] in nanometers.

        Returns
        -------
        dict[str, Any]
            Dictionary with "rgb_image" [B, H, W, 3] and "band_info".
        """
        # Compute unnormalized linear sRGB, then normalize + gamma via base class.
        rgb = self._normalize_rgb(self._compute_raw_rgb(cube, wavelengths))

        # Eager-only: band_info reads Python scalars out of wavelengths, which
        # torch.export cannot trace; it is not a tensor output, so skipping it
        # under compilation changes nothing the traced graph produces.
        if not torch.compiler.is_compiling():
            wavelengths_np = np.asarray(wavelengths, dtype=np.float64).ravel()
            band_info = {
                "strategy": "cie_tristimulus",
                "illuminant": self.illuminant,
                "white_normalised": self.illuminant == "D65",
                "white_adapted": self._cached_white_adapted,
                "white_xyz_coverage": self._cached_white_xyz_coverage,
                # The gamma that was applied: none when the normalisation is switched off.
                "apply_gamma": self.apply_gamma and self.normalize_output,
                "normalized_output": self.normalize_output,
                "sensor_bands_total": len(wavelengths_np),
                "sensor_bands_visible": self._cached_n_visible,
                "wavelength_range_nm": [float(wavelengths_np[0]), float(wavelengths_np[-1])],
            }
        else:
            band_info = {}

        return {"rgb_image": rgb, "band_info": band_info}


class CameraEmulationFalseRGBSelector(ChannelSelectorBase):
    """Camera-emulation false RGB using smooth Gaussian sensitivity curves.

    Defines three broad, smooth Gaussian weighting curves over the spectral
    bands that mimic R/G/B camera sensitivity (peaks at configurable
    wavelengths). The weight matrix W is [3, num_bands], applied as
    ``rgb = W @ spectrum``. Non-negativity is enforced by construction.

    This is simple, stable, and requires no training. Good middle ground
    between single-band selection and learned mapping.

    Parameters
    ----------
    r_peak : float
        Red channel peak wavelength in nm. Default: 610.0
    g_peak : float
        Green channel peak wavelength in nm. Default: 540.0
    b_peak : float
        Blue channel peak wavelength in nm. Default: 460.0
    r_sigma : float
        Red channel Gaussian sigma in nm. Default: 40.0
    g_sigma : float
        Green channel Gaussian sigma in nm. Default: 35.0
    b_sigma : float
        Blue channel Gaussian sigma in nm. Default: 30.0
    **kwargs : Any
        ``ChannelSelectorBase`` settings (``norm_mode``, ``apply_gamma``, ...);
        ``normalize_output=False`` returns the three weighted sums without
        rescaling or gamma.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    def __init__(
        self,
        r_peak: float = 610.0,
        g_peak: float = 540.0,
        b_peak: float = 460.0,
        r_sigma: float = 40.0,
        g_sigma: float = 35.0,
        b_sigma: float = 30.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            r_peak=r_peak,
            g_peak=g_peak,
            b_peak=b_peak,
            r_sigma=r_sigma,
            g_sigma=g_sigma,
            b_sigma=b_sigma,
            **kwargs,
        )
        self.peaks = (r_peak, g_peak, b_peak)
        self.sigmas = (r_sigma, g_sigma, b_sigma)

        # Wavelength-dependent Gaussian weights; lazily computed on first forward.
        self.register_buffer("_channel_weights", None, persistent=False)
        self._cached_wl_key: tuple[float, ...] | None = None

    def _build_weights(self, wavelengths_np: np.ndarray) -> np.ndarray:
        """Build [3, C] Gaussian weight matrix, each row sums to 1."""
        w = np.zeros((3, len(wavelengths_np)), dtype=np.float64)
        for i, (peak, sigma) in enumerate(zip(self.peaks, self.sigmas, strict=False)):
            w[i] = np.exp(-0.5 * ((wavelengths_np - peak) / sigma) ** 2)
        # Normalize each row so weights sum to 1
        row_sums = w.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1e-10)
        w /= row_sums
        return w

    def _ensure_channel_weights(self, wavelengths: Any, device: torch.device) -> None:
        """Lazily compute & cache Gaussian weights when wavelengths change.

        The Gaussian weights are numpy-only and keyed by the exact wavelength
        values, which ``torch.export`` cannot trace. A deployed sensor's
        wavelength grid is fixed, so under compilation this reuses whatever
        weights an earlier eager call already cached instead of recomputing
        them; the span exporter always runs that eager call first on the same
        wavelengths before it traces the copy (see
        ``cuvis_ai_core.pipeline.export.PipelineSpanModule``).
        """
        if torch.compiler.is_compiling():
            if self._channel_weights is None:
                raise RuntimeError(
                    "CameraEmulationFalseRGBSelector: no cached channel weights to export; "
                    "run the node eagerly on the deployment wavelengths before exporting its "
                    "span."
                )
            return
        wavelengths_np = np.asarray(wavelengths, dtype=np.float64).ravel()
        wl_key = tuple(wavelengths_np.tolist())
        if self._channel_weights is None or self._cached_wl_key != wl_key:
            weights = self._build_weights(wavelengths_np)
            self._channel_weights = torch.from_numpy(weights.astype(np.float32)).to(device=device)
            self._cached_wl_key = wl_key

    def _compute_raw_rgb(self, cube: torch.Tensor, wavelengths: Any) -> torch.Tensor:
        """Compute RGB using Gaussian camera sensitivity response functions."""
        self._ensure_channel_weights(wavelengths, cube.device)
        return torch.einsum("bhwc,kc->bhwk", cube, self._channel_weights)

    def forward(
        self,
        cube: torch.Tensor,
        wavelengths: Any,
        context: Context | None = None,  # noqa: ARG002
        **_: Any,
    ) -> dict[str, Any]:
        """Convert HSI cube to false RGB using Gaussian camera sensitivity.

        Parameters
        ----------
        cube : torch.Tensor
            Hyperspectral cube [B, H, W, C].
        wavelengths : torch.Tensor | np.ndarray
            Wavelength array [C] in nanometers.

        Returns
        -------
        dict[str, Any]
            Dictionary with "rgb_image" [B, H, W, 3] and "band_info".
        """
        rgb = self._compute_raw_rgb(cube, wavelengths)
        rgb = self._normalize_rgb(rgb)

        # Eager-only: band_info reads a Python scalar out of wavelengths, which
        # torch.export cannot trace; it is not a tensor output, so skipping it
        # under compilation changes nothing the traced graph produces.
        if torch.compiler.is_compiling():
            return {"rgb_image": rgb, "band_info": {}}
        wavelengths_np = np.asarray(wavelengths, dtype=np.float64).ravel()

        band_info = {
            "strategy": "camera_emulation",
            "peaks_nm": {"R": self.peaks[0], "G": self.peaks[1], "B": self.peaks[2]},
            "sigmas_nm": {"R": self.sigmas[0], "G": self.sigmas[1], "B": self.sigmas[2]},
            "sensor_bands_total": len(wavelengths_np),
            "normalized_output": self.normalize_output,
        }

        return {"rgb_image": rgb, "band_info": band_info}


# ---------------------------------------------------------------------------
# Supervised band selection helpers
# ---------------------------------------------------------------------------


def _compute_fisher_score(class0_intensities: np.ndarray, class1_intensities: np.ndarray) -> float:
    """Compute Fisher score for class separation."""
    mu0 = float(np.mean(class0_intensities))
    mu1 = float(np.mean(class1_intensities))
    sigma0_sq = float(np.var(class0_intensities))
    sigma1_sq = float(np.var(class1_intensities))
    denominator = sigma0_sq + sigma1_sq
    if denominator < 1e-10:
        return 0.0
    return float((mu1 - mu0) ** 2 / denominator)


def _compute_band_auc(band_intensities: np.ndarray, binary_labels: np.ndarray) -> float:
    """Compute ROC AUC using band intensity as score for binary classification."""
    if len(np.unique(binary_labels)) < 2:
        return 0.0
    try:
        return float(roc_auc_score(binary_labels, band_intensities))
    except ValueError:
        return 0.0


def _compute_mutual_information(
    band_intensities: np.ndarray,
    binary_labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute mutual information between discretized band intensities and labels."""
    if len(np.unique(binary_labels)) < 2:
        return 0.0
    try:
        band_min = float(np.min(band_intensities))
        band_max = float(np.max(band_intensities))
        if not np.isfinite(band_min) or not np.isfinite(band_max) or band_max <= band_min:
            return 0.0
        band_discrete = np.digitize(
            band_intensities,
            bins=np.linspace(band_min, band_max, n_bins, endpoint=True),
        )
        # Joint and marginal distributions
        joint = np.histogram2d(band_discrete, binary_labels, bins=(n_bins, 2))[0] + 1e-10
        joint = joint / np.sum(joint)
        marginal_band = np.sum(joint, axis=1)
        marginal_label = np.sum(joint, axis=0)
        mi = 0.0
        for i in range(n_bins):
            for j in range(2):
                if joint[i, j] > 0:
                    mi += joint[i, j] * np.log2(
                        joint[i, j] / (marginal_band[i] * marginal_label[j])
                    )
        return float(mi)
    except Exception:
        return 0.0


def _compute_band_scores_supervised(
    training_cubes: list[np.ndarray],
    training_masks: list[np.ndarray],
    wavelengths: np.ndarray,
    weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute discriminative scores for each band using supervised metrics.

    We assume binary masks y ∈ {0,1} where 1 = positive (stone) and 0 = negative (lentil/background).
    Returns: (combined_scores, fisher_scores, auc_scores, mi_scores)
    """
    n_bands = len(wavelengths)
    fisher_scores = np.zeros(n_bands, dtype=np.float64)
    auc_scores = np.zeros(n_bands, dtype=np.float64)
    mi_scores = np.zeros(n_bands, dtype=np.float64)

    # Combine all training data
    all_intensities_per_band: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for cube, mask in zip(training_cubes, training_masks, strict=True):
        h, w, c = cube.shape
        cube_flat = cube.reshape(-1, c)  # [H*W, C]
        mask_flat = mask.reshape(-1)  # [H*W]

        # Only use pixels that are positive (1) or negative (0)
        valid_mask = (mask_flat == 0) | (mask_flat == 1)
        if np.sum(valid_mask) == 0:
            continue

        cube_valid = cube_flat[valid_mask]  # [N, C]
        labels_valid = mask_flat[valid_mask]  # [N]

        all_intensities_per_band.append(cube_valid)
        all_labels.append(labels_valid)

    if len(all_intensities_per_band) == 0:
        return (
            np.zeros(n_bands, dtype=np.float64),
            np.zeros(n_bands, dtype=np.float64),
            np.zeros(n_bands, dtype=np.float64),
            np.zeros(n_bands, dtype=np.float64),
        )

    # Stack all training data
    all_intensities = np.vstack(all_intensities_per_band)  # [total_pixels, C]
    all_labels_combined = np.hstack(all_labels)  # [total_pixels]

    # Compute scores for each band
    for band_idx in range(n_bands):
        band_intensities = all_intensities[:, band_idx]

        # Split by class
        class0_mask = all_labels_combined == 0
        class1_mask = all_labels_combined == 1
        if np.sum(class0_mask) == 0 or np.sum(class1_mask) == 0:
            continue

        class0_intensities = band_intensities[class0_mask]
        class1_intensities = band_intensities[class1_mask]

        fisher_scores[band_idx] = _compute_fisher_score(class0_intensities, class1_intensities)
        auc_scores[band_idx] = _compute_band_auc(band_intensities, all_labels_combined)
        mi_scores[band_idx] = _compute_mutual_information(band_intensities, all_labels_combined)

    # Normalize scores (z-score) to comparable scales
    def normalize_scores(scores: np.ndarray) -> np.ndarray:
        """Z-score normalize scores to zero mean and unit variance.

        Parameters
        ----------
        scores : np.ndarray
            Input scores to normalize.

        Returns
        -------
        np.ndarray
            Normalized scores. If std is near zero, only centers the scores.
        """
        mean = np.mean(scores)
        std = np.std(scores)
        if std < 1e-10:
            return scores - mean
        return (scores - mean) / std

    fisher_norm = normalize_scores(fisher_scores)
    auc_norm = normalize_scores(auc_scores)
    mi_norm = normalize_scores(mi_scores)

    w_fisher, w_auc, w_mi = weights
    combined_scores = w_fisher * fisher_norm + w_auc * auc_norm + w_mi * mi_norm
    return combined_scores, fisher_scores, auc_scores, mi_scores


def _compute_band_correlation_matrix(
    training_cubes: list[np.ndarray], num_bands: int
) -> np.ndarray:
    """Compute absolute correlation matrix across bands from training cubes.

    Uses a single-pass ``WelfordAccumulator`` with covariance tracking to
    compute mean, variance, and covariance in one streaming pass over all
    cubes, then derives the absolute correlation matrix.
    """
    if len(training_cubes) == 0:
        return np.eye(num_bands, dtype=np.float64)

    acc = WelfordAccumulator(num_bands, track_covariance=True)
    for cube in training_cubes:
        h, w, c = cube.shape
        assert c == num_bands, "num_bands must match cube.shape[2]"
        flat = torch.from_numpy(cube.reshape(-1, c))  # (N, C)
        acc.update(flat)

    if acc.count <= 1:
        return np.eye(num_bands, dtype=np.float64)

    return acc.corr.numpy()


def _mrmr_band_selection(
    scores: np.ndarray,
    wavelengths: np.ndarray,
    windows: Sequence[tuple[float, float]],
    corr_matrix: np.ndarray,
    lambda_penalty: float = 0.5,
) -> list[int]:
    """Select bands using mRMR (max relevance, min redundancy) within windows."""
    selected_indices: list[int] = []

    for window_start, window_end in windows:
        window_mask = (wavelengths >= window_start) & (wavelengths <= window_end)
        window_indices = np.where(window_mask)[0]

        if len(window_indices) == 0:
            center = (window_start + window_end) / 2.0
            nearest = int(np.argmin(np.abs(wavelengths - center)))
            selected_indices.append(nearest)
            continue

        if len(selected_indices) == 0:
            best_in_window = window_indices[int(np.argmax(scores[window_indices]))]
            selected_indices.append(int(best_in_window))
        else:
            best_idx = None
            best_adjusted_score = -np.inf
            for candidate_idx in window_indices:
                max_corr = max(corr_matrix[candidate_idx, sel] for sel in selected_indices)
                adjusted_score = scores[candidate_idx] - lambda_penalty * max_corr
                if adjusted_score > best_adjusted_score:
                    best_adjusted_score = adjusted_score
                    best_idx = candidate_idx
            if best_idx is not None:
                selected_indices.append(int(best_idx))

    return selected_indices


def _select_top_k_bands(
    scores: np.ndarray,
    corr_matrix: np.ndarray,
    k: int = 3,
    lambda_penalty: float = 0.5,
) -> list[int]:
    """Select top-k bands globally with redundancy penalty."""
    selected: list[int] = []
    available = set(range(len(scores)))

    while len(selected) < k and available:
        best_idx = None
        best_adjusted = -np.inf
        for idx in available:
            if len(selected) == 0:
                adjusted = scores[idx]
            else:
                max_corr = max(corr_matrix[idx, sel] for sel in selected)
                adjusted = scores[idx] - lambda_penalty * max_corr
            if adjusted > best_adjusted:
                best_adjusted = adjusted
                best_idx = idx
        if best_idx is None:
            break
        selected.append(int(best_idx))
        available.remove(best_idx)

    return selected


class SupervisedSelectorBase(ChannelSelectorBase):
    """Base class for supervised band selection strategies.

    This class adds an optional ``mask`` input port and implements common
    logic for statistical initialization via :meth:`fit`.

    The mask is assumed to be binary (0/1), where 1 denotes the positive
    class (e.g. stone) and 0 denotes the negative class (e.g. lentil/background).

    In ``statistical`` mode the fit also fixes the display bounds of the three chosen bands
    (the percentiles over the training cubes, reset on every fit); a checkpoint written by
    cuvis-ai up to 0.18.3 carries no bounds and renders per frame, with one warning at load,
    until the node is fitted again.
    """

    _category = NodeCategory.MODEL
    _tags = frozenset(
        {
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.LEARNABLE,
            NodeTag.TORCH,
        }
    )

    INPUT_SPECS = {
        **ChannelSelectorBase.INPUT_SPECS,
        "mask": PortSpec(
            dtype=torch.bool,
            shape=(-1, -1, -1, 1),
            description="Binary mask [B, H, W, 1] with 1=positive, 0=negative",
            optional=True,
        ),
    }

    # num_spectral_bands: a negative size fails in torch when the score buffers are made
    # below; nothing checks for zero.
    HPARAM_SPECS = {"num_spectral_bands": {"min": 0}}

    def __init__(
        self,
        num_spectral_bands: int,
        score_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
        lambda_penalty: float = 0.5,
        **kwargs: Any,
    ) -> None:
        # the fit takes one weight each for the Fisher score, the AUC and the mutual
        # information
        weights = require_numbers("score_weights", score_weights, 3)
        # Call super().__init__ FIRST so Serializable captures hparams correctly
        super().__init__(
            num_spectral_bands=num_spectral_bands,
            score_weights=weights,
            lambda_penalty=lambda_penalty,
            **kwargs,
        )
        # Then set instance attributes
        self.num_spectral_bands = num_spectral_bands
        self.score_weights = tuple(weights)
        self.lambda_penalty = lambda_penalty
        # Initialize buffers with correct shapes (not empty)
        # selected_indices: always 3 for RGB
        # score buffers: num_spectral_bands
        self.register_buffer("selected_indices", torch.zeros(3, dtype=torch.long), persistent=True)
        self.register_buffer(
            "band_scores", torch.zeros(num_spectral_bands, dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "fisher_scores", torch.zeros(num_spectral_bands, dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "auc_scores", torch.zeros(num_spectral_bands, dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "mi_scores", torch.zeros(num_spectral_bands, dtype=torch.float32), persistent=True
        )

    def _collect_training_data(
        self,
        input_stream: InputStream,
    ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        """Collect training cubes, masks, and wavelengths from an InputStream."""
        training_cubes: list[np.ndarray] = []
        training_masks: list[np.ndarray] = []
        wavelengths_np: np.ndarray | None = None

        for batch in input_stream:
            cube = batch.get("cube")
            mask = batch.get("mask")
            wavelengths = batch.get("wavelengths")
            if cube is None or mask is None:
                continue

            cube_np = cube.detach().cpu().numpy()  # [B, H, W, C]
            mask_np = mask.detach().cpu().numpy()  # [B, H, W, 1] or [B, H, W]
            if mask_np.ndim == 4:
                mask_np = mask_np[..., 0]

            B = cube_np.shape[0]
            for b in range(B):
                training_cubes.append(cube_np[b])
                training_masks.append(mask_np[b])

            if wavelengths is not None and wavelengths_np is None:
                if isinstance(wavelengths, torch.Tensor):
                    wavelengths_np = wavelengths.detach().cpu().numpy()
                else:
                    wavelengths_np = np.asarray(wavelengths)
                wavelengths_np = wavelengths_np.astype(np.float32, copy=False)
                # DataLoader stacks per-sample [C] wavelengths into [B, C];
                # we only need the 1-D channel vector.
                if wavelengths_np.ndim > 1:
                    wavelengths_np = wavelengths_np[0]

        if wavelengths_np is None:
            raise RuntimeError("SupervisedBandSelector requires wavelengths in the input stream.")

        return training_cubes, training_masks, wavelengths_np

    def _store_scores_and_indices(
        self,
        band_scores: np.ndarray,
        fisher_scores: np.ndarray,
        auc_scores: np.ndarray,
        mi_scores: np.ndarray,
        selected_indices: list[int],
    ) -> None:
        """Store scores and selected indices into buffers.

        Buffers are already initialized with correct shapes in __init__,
        so we just update their values using copy_.
        """
        # Verify shapes match
        if len(band_scores) != self.num_spectral_bands:
            raise ValueError(
                f"band_scores length {len(band_scores)} != num_spectral_bands {self.num_spectral_bands}"
            )
        if len(selected_indices) != 3:
            raise ValueError(f"selected_indices must have 3 elements, got {len(selected_indices)}")

        # Update buffer values (buffers already exist with correct shapes)
        # .copy_() handles cross-device transfer automatically
        self.band_scores.copy_(torch.from_numpy(band_scores.astype(np.float32)))
        self.fisher_scores.copy_(torch.from_numpy(fisher_scores.astype(np.float32)))
        self.auc_scores.copy_(torch.from_numpy(auc_scores.astype(np.float32)))
        self.mi_scores.copy_(torch.from_numpy(mi_scores.astype(np.float32)))
        self.selected_indices.copy_(torch.as_tensor(selected_indices, dtype=torch.long))

        self._statistically_initialized = True

    # -- Hooks for subclasses ------------------------------------------------

    _strategy_name: str = ""
    """Strategy identifier included in ``band_info``. Subclasses must set this."""

    def _select_bands(
        self,
        band_scores: np.ndarray,
        wavelengths: np.ndarray,
        corr_matrix: np.ndarray,
    ) -> list[int]:
        """Select 3 band indices from scored bands. Subclasses must implement."""
        raise NotImplementedError

    def _extra_band_info(self, wavelengths_np: np.ndarray) -> dict[str, Any]:
        """Return additional ``band_info`` entries (e.g., windows). Override as needed."""
        return {}

    # -- Common implementations ----------------------------------------------

    def statistical_initialization(self, input_stream: InputStream) -> None:
        """Initialize band selection using supervised scoring.

        Computes Fisher, AUC, and MI scores for each band, delegates to
        :meth:`_select_bands` for strategy-specific selection, and stores
        the 3 selected bands.

        Parameters
        ----------
        input_stream : InputStream
            Training data stream with cube, mask, and wavelengths.

        Raises
        ------
        ValueError
            If band selection doesn't return exactly 3 bands.
        """
        cubes, masks, wavelengths = self._collect_training_data(input_stream)
        band_scores, fisher_scores, auc_scores, mi_scores = _compute_band_scores_supervised(
            cubes,
            masks,
            wavelengths,
            self.score_weights,
        )
        corr_matrix = _compute_band_correlation_matrix(cubes, len(wavelengths))
        selected_indices = self._select_bands(band_scores, wavelengths, corr_matrix)
        if len(selected_indices) != 3:
            raise ValueError(f"{type(self).__name__} expected 3 bands, got {len(selected_indices)}")
        self._store_scores_and_indices(
            band_scores, fisher_scores, auc_scores, mi_scores, selected_indices
        )
        if self.norm_mode == NormMode.STATISTICAL and self.normalize_output:
            # The band choice may differ from the last fit, so the bounds start over. The
            # training cubes are already in memory: one more pass over them, not over the
            # stream.
            self.running_min.fill_(float("nan"))
            self.running_max.fill_(float("nan"))
            for cube in cubes:
                self._accumulate_statistical_bounds(
                    self._compute_raw_rgb(torch.from_numpy(cube)[None], wavelengths)
                )

    def _compute_raw_rgb(self, cube: torch.Tensor, wavelengths: Any) -> torch.Tensor:  # noqa: ARG002
        """The three learned bands of ``cube`` stacked as [B, H, W, 3]; needs a fitted selection."""
        if not self._statistically_initialized or self.selected_indices.numel() != 3:
            raise RuntimeError(f"{type(self).__name__} not fitted")
        return torch.stack([cube[..., idx] for idx in self.selected_indices.tolist()], dim=-1)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False) -> Any:
        """Load the state dict; a statistical checkpoint without usable bounds says so once.

        The band choice stays fitted (the base guard skips this class on purpose) and the
        node renders per frame until it is fitted again, which fills the bounds.
        """
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        if (
            self.norm_mode == NormMode.STATISTICAL
            and self.normalize_output
            and self._statistically_initialized
            and not self._has_statistical_bounds()
        ):
            logger.warning(
                f"{type(self).__name__}: the checkpoint carries no usable normalisation bounds "
                "(the band choice was fitted without them: cuvis-ai up to 0.18.3, or "
                "normalize_output=False at fit time); rendering per frame until the node is "
                "fitted again."
            )
        return result

    def forward(
        self,
        cube: torch.Tensor,
        wavelengths: np.ndarray,
        mask: torch.Tensor | None = None,  # noqa: ARG002
        context: Context | None = None,  # noqa: ARG002
        **_: Any,
    ) -> dict[str, Any]:
        """Generate false-color RGB from selected bands.

        Parameters
        ----------
        cube : torch.Tensor
            Hyperspectral cube [B, H, W, C].
        wavelengths : np.ndarray
            Wavelengths for each channel [C].
        mask : torch.Tensor, optional
            Ground truth mask (unused in forward, required for initialization).
        context : Context, optional
            Pipeline execution context (unused).
        **_ : Any
            Additional unused keyword arguments.

        Returns
        -------
        dict[str, Any]
            Dictionary with "rgb_image" [B, H, W, 3] and "band_info" metadata.

        Raises
        ------
        RuntimeError
            If the node has not been statistically initialized.
        """
        wavelengths_np = np.asarray(wavelengths, dtype=np.float32)
        rgb = self._normalize_rgb(self._compute_raw_rgb(cube, wavelengths_np))
        indices = self.selected_indices.tolist()

        band_info = {
            "strategy": self._strategy_name,
            "band_indices": indices,
            "band_wavelengths_nm": [float(wavelengths_np[i]) for i in indices],
            "score_weights": list(self.score_weights),
            "lambda_penalty": float(self.lambda_penalty),
            "normalized_output": self.normalize_output,
            **self._extra_band_info(wavelengths_np),
        }
        return {"rgb_image": rgb, "band_info": band_info}


class _SupervisedWindowSelectorBase(SupervisedSelectorBase):
    """Supervised selection of one band per spectral window with an mRMR-style penalty."""

    _category = NodeCategory.MODEL
    _tags = frozenset(
        {
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.LEARNABLE,
            NodeTag.TORCH,
        }
    )

    def __init__(
        self,
        windows: Sequence[tuple[float, float]],
        score_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
        lambda_penalty: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            score_weights=score_weights,
            lambda_penalty=lambda_penalty,
            windows=list(windows),
            **kwargs,
        )
        self.windows = list(windows)

    def _select_bands(
        self,
        band_scores: np.ndarray,
        wavelengths: np.ndarray,
        corr_matrix: np.ndarray,
    ) -> list[int]:
        """Select one band per window using mRMR-penalized supervised scores."""
        return _mrmr_band_selection(
            band_scores, wavelengths, self.windows, corr_matrix, self.lambda_penalty
        )

    def _extra_band_info(self, wavelengths_np: np.ndarray) -> dict[str, Any]:
        """Return the spectral window boundaries as metadata."""
        return {"windows_nm": [[float(s), float(e)] for s, e in self.windows]}


class SupervisedCIRSelector(_SupervisedWindowSelectorBase):
    """Supervised CIR/NIR band selection with window constraints.

    Windows are typically set to:

        - NIR: 840-910 nm
        - Red: 650-720 nm
        - Green: 500-570 nm

    The selector chooses one band per window using a supervised score
    (Fisher + AUC + MI) with an mRMR-style redundancy penalty.
    ``normalize_output=False`` returns the three learned bands raw, see
    ``ChannelSelectorBase``. In ``statistical`` mode the fit also fixes the display
    bounds of the chosen bands, see ``SupervisedSelectorBase``.
    """

    _category = NodeCategory.MODEL
    _tags = frozenset(
        {
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.LEARNABLE,
            NodeTag.TORCH,
        }
    )

    _strategy_name = "supervised_cir"

    def __init__(
        self,
        windows: Sequence[tuple[float, float]] = ((840.0, 910.0), (650.0, 720.0), (500.0, 570.0)),
        score_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
        lambda_penalty: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            windows=windows,
            score_weights=score_weights,
            lambda_penalty=lambda_penalty,
            **kwargs,
        )


class SupervisedWindowedSelector(_SupervisedWindowSelectorBase):
    """Supervised band selection constrained to visible RGB windows.

    Similar to :class:`HighContrastSelector`, but uses label-driven scores.
    Default windows:

        - Blue: 440-500 nm
        - Green: 500-580 nm
        - Red: 610-700 nm

    ``normalize_output=False`` returns the three learned bands raw, see
    ``ChannelSelectorBase``. In ``statistical`` mode the fit also fixes the display
    bounds of the chosen bands, see ``SupervisedSelectorBase``.
    """

    _category = NodeCategory.MODEL
    _tags = frozenset(
        {
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.LEARNABLE,
            NodeTag.TORCH,
        }
    )

    _strategy_name = "supervised_windowed_false_rgb"

    def __init__(
        self,
        windows: Sequence[tuple[float, float]] = ((440.0, 500.0), (500.0, 580.0), (610.0, 700.0)),
        score_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
        lambda_penalty: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            windows=windows,
            score_weights=score_weights,
            lambda_penalty=lambda_penalty,
            **kwargs,
        )


class SupervisedFullSpectrumSelector(SupervisedSelectorBase):
    """Supervised selection without window constraints.

    Picks the top-3 discriminative bands globally with an mRMR-style
    redundancy penalty applied over the full spectrum. ``normalize_output=False``
    returns the three learned bands raw, see ``ChannelSelectorBase``. In
    ``statistical`` mode the fit also fixes the display bounds of the chosen bands,
    see ``SupervisedSelectorBase``.
    """

    _category = NodeCategory.MODEL
    _tags = frozenset(
        {
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.LEARNABLE,
            NodeTag.TORCH,
        }
    )

    _strategy_name = "supervised_full_spectrum"

    def __init__(
        self,
        score_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
        lambda_penalty: float = 0.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(score_weights=score_weights, lambda_penalty=lambda_penalty, **kwargs)

    def _select_bands(
        self,
        band_scores: np.ndarray,
        wavelengths: np.ndarray,  # noqa: ARG002
        corr_matrix: np.ndarray,
    ) -> list[int]:
        """Select top-3 bands globally using mRMR redundancy penalty over the full spectrum."""
        return _select_top_k_bands(
            band_scores, corr_matrix, k=3, lambda_penalty=self.lambda_penalty
        )


class SoftChannelSelector(Node):
    """Soft channel selector with temperature-based Gumbel-Softmax selection.

    This is a **selector** node — it gates/reweights individual channels independently:
    ``output[c] = weight[c] * input[c]`` (diagonal operation, preserves channel count).

    For cross-channel linear projection that reduces channel count, see
    :class:`cuvis_ai.node.channel_mixer.ConcreteChannelMixer` or
    :class:`cuvis_ai.node.channel_mixer.LearnableChannelMixer`.

    This node learns to select a subset of input channels using differentiable
    channel selection with temperature annealing. Supports:

    - Statistical initialization (uniform or importance-based)
    - Gradient-based optimization with temperature scheduling
    - Entropy and diversity regularization
    - Hard selection at inference time

    Parameters
    ----------
    n_select : int
        Number of channels to select
    input_channels : int
        Number of input channels
    init_method : {"uniform", "variance"}, optional
        Initialization method for channel weights (default: "uniform")
    temperature_init : float, optional
        Initial temperature for Gumbel-Softmax (default: 5.0)
    temperature_min : float, optional
        Minimum temperature (default: 0.1)
    temperature_decay : float, optional
        Temperature decay factor per epoch (default: 0.9)
    hard : bool, optional
        If True, use hard selection at inference (default: False)
    eps : float, optional
        Small constant for numerical stability (default: 1e-6)

    Attributes
    ----------
    channel_logits : nn.Parameter or Tensor
        Unnormalized channel importance scores [n_channels]
    temperature : float
        Current temperature for Gumbel-Softmax
    """

    _category = NodeCategory.MODEL
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.LEARNABLE,
            NodeTag.TORCH,
        }
    )

    INPUT_SPECS = {
        "data": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Input hyperspectral cube (BHWC format)",
        )
    }

    OUTPUT_SPECS = {
        "selected": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Channel-weighted output (same shape as input)",
        ),
        "weights": PortSpec(
            dtype=torch.float32,
            shape=(-1,),
            description="Current channel selection weights",
        ),
    }

    TRAINABLE_BUFFERS = ("channel_logits",)

    # input_channels: the size of the logits (`torch.zeros(self._n_channels)` below), which
    # torch refuses below zero. That `n_select` may not exceed it is a rule across hyperparameters.
    # eps: enforced by `require_eps` below. temperature_init and temperature_min have to be
    # above zero, open bounds without an entry.
    HPARAM_SPECS = {"input_channels": {"min": 0}, "eps": {"min": 0.0}}

    def __init__(
        self,
        n_select: int,
        input_channels: int,
        init_method: Literal["uniform", "variance"] = "uniform",
        temperature_init: float = 5.0,
        temperature_min: float = 0.1,
        temperature_decay: float = 0.9,
        hard: bool = False,
        eps: float = 1e-6,
        **kwargs,
    ) -> None:
        # The weights divide the logits by the temperature and take the logarithm of
        # eps: at zero or below every weight is NaN. The schedule never goes below
        # temperature_min, whatever the decay, so a floor above zero keeps it there.
        temperature_init = require_finite("temperature_init", temperature_init, positive=True)
        temperature_min = require_finite("temperature_min", temperature_min, positive=True)
        # The logits are float32: a temperature that rounds to 0 there divides by zero too.
        for name, value in (
            ("temperature_init", temperature_init),
            ("temperature_min", temperature_min),
        ):
            if np.float32(value) == 0:
                raise ValueError(
                    f"{name} is 0 in float32, the precision of the logits; got {value!r}"
                )
        eps = require_eps(eps)
        self.n_select = n_select
        self.input_channels = input_channels
        self.init_method = init_method
        self.temperature_init = temperature_init
        self.temperature_min = temperature_min
        self.temperature_decay = temperature_decay
        self.hard = hard
        self.eps = eps

        super().__init__(
            n_select=n_select,
            input_channels=input_channels,
            init_method=init_method,
            temperature_init=temperature_init,
            temperature_min=temperature_min,
            temperature_decay=temperature_decay,
            hard=hard,
            eps=eps,
            **kwargs,
        )

        # Temperature tracking (not a parameter, managed externally)
        self.temperature = temperature_init
        self._n_channels = input_channels

        # Validate selection size
        if self.n_select > self._n_channels:
            raise ValueError(
                f"Cannot select {self.n_select} channels from {self._n_channels} available channels"  # nosec B608
            )

        # Initialize channel logits based on method - always as buffer
        if self.init_method == "uniform":
            # Uniform initialization
            logits = torch.zeros(self._n_channels)
        elif self.init_method == "variance":
            # Random initialization - will be refined with fit if called
            logits = torch.randn(self._n_channels) * 0.01
        else:
            raise ValueError(f"Unknown init_method: {self.init_method}")

        # Store as buffer initially
        self.register_buffer("channel_logits", logits)

    def statistical_initialization(self, input_stream: InputStream) -> None:
        """Initialize channel selection weights from data.

        Parameters
        ----------
        input_stream : InputStream
            Iterator yielding dicts matching INPUT_SPECS (port-based format)
            Expected format: {"data": tensor} where tensor is BHWC
        """
        # Collect statistics from first batch to determine n_channels
        first_batch = next(iter(input_stream))
        x = first_batch["data"]

        if x is None:
            raise ValueError("No data provided for selector initialization")

        self._n_channels = x.shape[-1]
        # Keep everything computed here on the data's device so the
        # accumulator and logits match channel_logits' device when the
        # pipeline has been moved to GPU for training.
        device = x.device

        if self.n_select > self._n_channels:
            raise ValueError(
                f"Cannot select {self.n_select} channels from {self._n_channels} available channels"  # nosec B608
            )

        # Initialize channel logits based on method
        if self.init_method == "uniform":
            # Uniform initialization
            logits = torch.zeros(self._n_channels, device=device)
        elif self.init_method == "variance":
            # Importance-based initialization using channel variance
            acc = WelfordAccumulator(self._n_channels).to(device)
            acc.update(x.reshape(-1, x.shape[-1]))
            for batch_data in input_stream:
                x_batch = batch_data["data"]
                if x_batch is not None:
                    acc.update(x_batch.reshape(-1, x_batch.shape[-1]))

            variance = acc.var  # [C]

            # Use log variance as initial logits (high variance = high importance)
            logits = torch.log(variance + self.eps)
        else:
            raise ValueError(f"Unknown init_method: {self.init_method}")

        # copy_ writes into the buffer and handles any residual device
        # difference between the computed logits and channel_logits.
        self.channel_logits.data.copy_(logits)
        self._statistically_initialized = True

    def update_temperature(self, epoch: int | None = None) -> None:
        """Update temperature with decay schedule.

        Parameters
        ----------
        epoch : int, optional
            Current epoch number (used for per-epoch decay)
        """
        if epoch is not None:
            # Exponential decay per epoch
            self.temperature = max(
                self.temperature_min, self.temperature_init * (self.temperature_decay**epoch)
            )

    def get_selection_weights(self, hard: bool | None = None) -> Tensor:
        """Get current channel selection weights.

        Parameters
        ----------
        hard : bool, optional
            If True, use hard selection (top-k). If None, uses self.hard.

        Returns
        -------
        Tensor
            Selection weights [n_channels] summing to n_select
        """
        if hard is None:
            hard = self.hard and not self.training

        if hard:
            # Hard selection: top-k channels
            _, top_indices = torch.topk(self.channel_logits, self.n_select)
            weights = torch.zeros_like(self.channel_logits)
            weights[top_indices] = 1.0
        else:
            # Soft selection with Gumbel-Softmax
            # First, compute selection probabilities
            probs = F.softmax(self.channel_logits / self.temperature, dim=-1)

            # Scale to sum to n_select instead of 1
            weights = probs * self.n_select

        return weights

    def forward(self, data: Tensor, **_: Any) -> dict[str, Tensor]:
        """Apply soft channel selection to input.

        Parameters
        ----------
        data : Tensor
            Input tensor [B, H, W, C]

        Returns
        -------
        dict[str, Tensor]
            Dictionary with "selected" key containing reweighted channels
            and optional "weights" key containing selection weights
        """
        # Get selection weights
        weights = self.get_selection_weights()

        # Apply channel-wise weighting: [B, H, W, C] * [C]
        selected = data * weights.view(1, 1, 1, -1)

        # Prepare output dictionary - weights always exposed for loss/metric nodes
        outputs = {"selected": selected, "weights": weights}

        return outputs


class TopKIndices(Node):
    """Utility node that surfaces the top-k channel indices from selector weights.

    This node extracts the indices of the top-k weighted channels from a selector's
    weight vector. Useful for introspection and reporting which channels were selected.

    Parameters
    ----------
    k : int
        Number of top indices to return

    Attributes
    ----------
    k : int
        Number of top indices to return
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.NUMPY,
        }
    )

    INPUT_SPECS = {
        "weights": PortSpec(
            dtype=torch.float32,
            shape=(-1,),
            description="Channel selection weights",
        )
    }
    OUTPUT_SPECS = {
        "indices": PortSpec(
            dtype=torch.int64,
            shape=(-1,),
            description="Top-k channel indices",
        )
    }

    # k: enforced by `if int(k) < 0` below.
    HPARAM_SPECS = {"k": {"min": 0}}

    def __init__(self, k: int, **kwargs: Any) -> None:
        # torch.topk refuses a negative count on the first weights it gets.
        if int(k) < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        self.k = int(k)
        super().__init__(k=self.k, **kwargs)

    def forward(self, weights: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
        """Return the indices of the top-k weighted channels.

        Parameters
        ----------
        weights : torch.Tensor
            Channel selection weights [n_channels]

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary with "indices" key containing top-k indices
        """
        top_k = min(self.k, weights.shape[-1]) if weights.numel() else 0
        if top_k == 0:
            return {"indices": torch.zeros(0, dtype=torch.int64, device=weights.device)}

        _, indices = torch.topk(weights, top_k)
        return {"indices": indices}


__all__ = [
    "CameraEmulationFalseRGBSelector",
    "ChannelSelectorBase",
    "CIETristimulusRGBSelector",
    "CIRedEdgeSelector",
    "CIRSelector",
    "EVI2Selector",
    "EVISelector",
    "FastRGBSelector",
    "FixedWavelengthSelector",
    "GNDVISelector",
    "HighContrastSelector",
    "MCARISelector",
    "MSAVISelector",
    "NBRSelector",
    "NDRESelector",
    "NDVISelector",
    "NDWISelector",
    "NormMode",
    "PRISelector",
    "RangeAverageFalseRGBSelector",
    "SAVISelector",
    "SoftChannelSelector",
    "SupervisedCIRSelector",
    "SupervisedFullSpectrumSelector",
    "SupervisedSelectorBase",
    "SupervisedWindowedSelector",
    "TopKIndices",
]
