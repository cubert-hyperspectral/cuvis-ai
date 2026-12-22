"""DD-SIMCA decision: two distances in, the combined distance and a decision out."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from cuvis_ai_schemas.enums import NodeCategory, NodeTag
from cuvis_ai_schemas.execution import InputStream
from cuvis_ai_schemas.pipeline import PortSpec
from torch import Tensor

from cuvis_ai.node._dtypes import keep_dtype
from cuvis_ai.utils.welford import WelfordAccumulator
from cuvis_ai_core.node import Node

# Bounds of the degrees of freedom, as in the reference implementations of DD-SIMCA.
_MIN_DOF = 1.0
_MAX_DOF = 250.0
_DISTANCE_PORTS = ("score_distance", "orthogonal_distance")
# The doubling and the halving of the bracket each end in far fewer steps for any finite
# degrees of freedom; the cap only keeps a corrupted value from looping.
_MAX_BRACKET_STEPS = 4096


def _chi2_upper_quantile(alpha: float, dof: float) -> float:
    """Return ``x`` with ``P(chi2(dof) > x) = alpha``, the upper ``alpha`` quantile.

    torch has no inverse of the chi-square tail, so the quantile is found by bisection on the
    tail ``Q(dof / 2, x / 2)`` (``torch.special.gammaincc``) in float64. The tail falls with
    ``x``: the bracket is doubled until the tail at its top is at most ``alpha``, then halved
    until float64 cannot split it. Reading the upper tail keeps the limit finite for a tiny
    ``alpha``, where ``1 - alpha`` rounds to 1. It equals ``scipy.stats.chi2.isf`` to 1e-10
    relative for every ``alpha`` down to the smallest normal float64; for a subnormal ``alpha``
    the tail underflows first and the limit comes out a few percent low, still finite.
    """
    if not (math.isfinite(dof) and dof > 0):
        raise ValueError(
            f"SIMCADecision: the degrees of freedom must be a finite number above 0, got {dof!r}; "
            "check the loaded weights."
        )
    half_dof = torch.tensor(dof / 2.0, dtype=torch.float64)
    target = torch.tensor(alpha, dtype=torch.float64)

    def tail(x: Tensor) -> Tensor:
        return torch.special.gammaincc(half_dof, x / 2.0)

    low = torch.zeros((), dtype=torch.float64)
    high = torch.tensor(max(dof, 1.0), dtype=torch.float64)
    for _ in range(_MAX_BRACKET_STEPS):
        if tail(high) <= target:
            break
        low, high = high, 2.0 * high
    for _ in range(_MAX_BRACKET_STEPS):
        middle = (low + high) / 2.0
        if middle <= low or middle >= high:
            break
        if tail(middle) > target:
            low = middle
        else:
            high = middle
    return float((low + high) / 2.0)


def _valid_alpha(value: Any) -> float:
    """Return ``alpha`` as a float, or raise when it is no number strictly between 0 and 1."""
    try:
        alpha = float(value)
    except (TypeError, ValueError, OverflowError):
        alpha = math.nan
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"SIMCADecision: alpha must lie strictly between 0 and 1, got {value!r}.")
    return alpha


class SIMCADecision(Node):
    """Combine a score distance and an orthogonal distance into one decision (DD-SIMCA).

    Each distance ``u`` of normal data is modeled as a scaled chi-square variable,
    ``N u / u0 ~ chi2(N)``. The statistical fit estimates both parameters per distance by the
    method of moments: ``u0`` is the mean and ``N = 2 (u0 / sd)^2``, rounded and kept within
    1 to 250. The combined distance

        ``f = N_h h / h0 + N_q q / q0``

    then follows ``chi2(N_h + N_q)`` for normal pixels, as far as the two distances are
    independent, and a pixel is flagged when ``f`` exceeds the ``1 - alpha`` quantile of that
    distribution. ``alpha`` is the share of normal pixels the limit gives up: at 0.01 one
    normal pixel in a hundred is flagged.

    ``combined_distance`` is the anomaly score (larger is more anomalous) and works without
    the limit, for a ranking metric or for an empirical limit read from normal frames the fit
    has not seen (``ScoreThreshold`` on ``combined_distance`` in place of ``decisions``).

    The node takes any two non-negative distances, so a different model of normal can supply
    either. The fit must see normal data only. The limit is recomputed from ``alpha`` whenever
    weights are loaded, so changing ``alpha`` in a saved pipeline changes the decisions
    without a new fit.

    Parameters
    ----------
    alpha : float
        Significance level, strictly between 0 and 1 (default 0.01).

    References
    ----------
    Pomerantsev, A. L., and Rodionova, O. Ye. (2014). Concept and role of extreme objects in
    PCA/SIMCA. Journal of Chemometrics, 28, 429-438.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.ANOMALY,
            NodeTag.CLASSIFICATION,
            NodeTag.POSTPROCESSING,
            NodeTag.STATEFUL,
            NodeTag.TORCH,
        }
    )

    INPUT_SPECS = {
        "score_distance": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 1),
            description="Distance inside the model of normal, e.g. Hotelling T2 [B, H, W, 1]",
        ),
        "orthogonal_distance": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 1),
            description="Distance off the model of normal, e.g. the Q residual [B, H, W, 1]",
        ),
    }

    OUTPUT_SPECS = {
        "combined_distance": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 1),
            description="Anomaly score f = N_h h / h0 + N_q q / q0, larger is more anomalous "
            "[B, H, W, 1]",
        ),
        "decisions": PortSpec(
            dtype=torch.bool,
            shape=(-1, -1, -1, 1),
            description="Pixels whose combined distance exceeds the limit at alpha [B, H, W, 1]",
        ),
    }

    # alpha: enforced by `_valid_alpha`, open at both ends. A bound in a spec is inclusive, so
    # neither end can be declared; the manifest sync test lists the parameter as open.
    def __init__(self, alpha: float = 0.01, **kwargs: Any) -> None:
        self.alpha = _valid_alpha(alpha)

        super().__init__(alpha=self.alpha, **kwargs)

        for name in ("h0", "n_h", "q0", "n_q", "threshold"):
            self.register_buffer(name, torch.ones((), dtype=torch.float32))

    def statistical_initialization(self, input_stream: InputStream) -> None:
        """Fit the scaled chi-square parameters of both distances on normal data.

        Parameters
        ----------
        input_stream : InputStream
            Batches keyed by input port name, each carrying both distances.

        Raises
        ------
        ValueError
            The stream holds no pixels, a distance is not finite, or a distance is not
            positive on average.
        """
        # A refit that raises must not leave the earlier limits in use.
        self._statistically_initialized = False
        accumulator: WelfordAccumulator | None = None
        for batch in input_stream:
            score = batch.get("score_distance")
            orthogonal = batch.get("orthogonal_distance")
            if score is None or orthogonal is None:
                continue
            _require_same_shape(score, orthogonal)
            pair = torch.stack((score.reshape(-1), orthogonal.reshape(-1)), dim=1)
            if accumulator is None:
                # On the stream's device: the accumulator merges each batch into its own buffers.
                accumulator = WelfordAccumulator(2, dtype=torch.float64).to(pair.device)
            accumulator.update(pair)

        if accumulator is None or accumulator.count < 2:
            raise ValueError("SIMCADecision received no pixels to fit on (it needs at least two).")

        mean = accumulator.mean
        variance = accumulator.var
        if not (torch.isfinite(mean).all() and torch.isfinite(variance).all()):
            raise ValueError(
                "SIMCADecision found non-finite distances in the fit data; check the upstream "
                "nodes for NaN or inf."
            )
        # The node stores the means in float32 and divides by them: a mean above zero in the
        # float64 statistics can be zero there.
        scale = mean.to(self.h0.dtype)
        for index, port in enumerate(_DISTANCE_PORTS):
            if scale[index] <= 0:
                raise ValueError(
                    f"SIMCADecision: `{port}` is not positive in float32 on the fit data (mean "
                    f"{mean[index].item():.3g}), so it cannot be scaled. A residual that is "
                    "zero everywhere usually means the subspace spans the whole data space; "
                    "lower the number of components."
                )

        # No spread gives an infinite estimate, which the reference convention sets to 1.
        dof = 2.0 * mean.square() / variance
        dof = torch.where(torch.isfinite(dof), dof, torch.ones_like(dof))
        dof = dof.round().clamp(_MIN_DOF, _MAX_DOF)

        self.h0.copy_(scale[0])
        self.q0.copy_(scale[1])
        self.n_h.copy_(dof[0].to(self.n_h.dtype))
        self.n_q.copy_(dof[1].to(self.n_q.dtype))
        self._refresh_threshold()
        self._statistically_initialized = True

    def _refresh_threshold(self) -> None:
        """Set the limit to the ``1 - alpha`` quantile of ``chi2(N_h + N_q)``, read from the
        upper tail by :func:`_chi2_upper_quantile`."""
        dof = float(self.n_h) + float(self.n_q)
        # A new tensor, not a write into the old one: after ``load_state_dict(assign=True)``
        # the buffer is the tensor of the state dict, which another model may still hold.
        self.threshold = torch.full_like(self.h0, _chi2_upper_quantile(self.alpha, dof))

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Load the fitted parameters, then derive the limit from this node's ``alpha``.

        The degrees of freedom come from the weights and the significance level from the
        node's hparams, so an ``alpha`` edited in the pipeline yaml takes effect on restore.
        Torch calls this for the node itself and for the node inside a parent module, whose
        ``load_state_dict`` never reaches the node's own.
        """
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if f"{prefix}n_h" in state_dict and f"{prefix}n_q" in state_dict:
            self._refresh_threshold()

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> SIMCADecision:
        """Move the fitted scales, degrees of freedom and limit with the module, but keep
        them in float32: a ``q0`` of a few 1e-9 rounds to 0 in float16."""
        return super()._apply(keep_dtype(fn), recurse)

    def forward(
        self, score_distance: Tensor, orthogonal_distance: Tensor, **_: Any
    ) -> dict[str, Tensor]:
        """Return the combined distance and the decision at ``alpha``.

        Parameters
        ----------
        score_distance : Tensor
            Distance inside the model of normal [B, H, W, 1].
        orthogonal_distance : Tensor
            Distance off the model of normal [B, H, W, 1].

        Returns
        -------
        dict[str, Tensor]
            ``combined_distance`` (float32) and ``decisions`` (bool), each [B, H, W, 1].
        """
        if not self._statistically_initialized:
            raise RuntimeError(
                "SIMCADecision is not fitted. Run statistical_initialization() on normal data "
                "first."
            )

        _require_same_shape(score_distance, orthogonal_distance)
        # Divided by the fitted mean first, so a large distance cannot overflow float32 before
        # its scale cancels.
        score_term = score_distance.float() / self.h0 * self.n_h
        combined = score_term + orthogonal_distance.float() / self.q0 * self.n_q
        # Only a finite distance at or below the limit passes: NaN and infinity of either sign
        # say nothing about resemblance to the product.
        accepted = torch.isfinite(combined) & (combined <= self.threshold)
        return {"combined_distance": combined, "decisions": ~accepted}


def _require_same_shape(score_distance: Tensor, orthogonal_distance: Tensor) -> None:
    """Raise unless both distance maps cover the same pixels; broadcasting would pair others."""
    if score_distance.shape != orthogonal_distance.shape:
        raise ValueError(
            f"SIMCADecision: `score_distance` {tuple(score_distance.shape)} and "
            f"`orthogonal_distance` {tuple(orthogonal_distance.shape)} must have the same shape."
        )


__all__ = ["SIMCADecision"]
