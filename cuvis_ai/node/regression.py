"""Linear regression from spectra to reference values: PLS and ridge.

Both nodes fit once, on the mean spectrum of every frame against its reference values, and
then predict a map: the fitted line applied to every pixel. The component count of the PLS
fit, or the penalty of the ridge fit, is given or chosen on held-out folds.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Sequence
from typing import Any

import torch
from cuvis_ai_schemas.enums import NodeCategory, NodeTag
from cuvis_ai_schemas.execution import InputStream
from cuvis_ai_schemas.pipeline import PortSpec
from loguru import logger
from torch import Tensor

from cuvis_ai.node._checks import (
    require_finite,
    require_fold_ids,
    require_input_channels,
    require_int,
)
from cuvis_ai.node._dtypes import keep_dtype
from cuvis_ai.node._fit_samples import collect_frames
from cuvis_ai.node._linear_fit import (
    HOLDOUT_EACH,
    CenteredFit,
    center,
    held_out_rows,
    kernel_pls,
    ridge_path,
    select_by_folds,
)
from cuvis_ai_core.node import Node
from cuvis_ai_core.node.fit_utils import require_fitted

_TAGS = frozenset(
    {
        NodeTag.ONNX,
        NodeTag.HYPERSPECTRAL,
        NodeTag.REGRESSION,
        NodeTag.STATEFUL,
        NodeTag.TORCH,
    }
)


def _require_holdout_folds(value: Any) -> str | list[int]:
    """Return ``holdout_folds`` as ``"each"`` or a list of fold ids, or raise."""
    if isinstance(value, str):
        if value != HOLDOUT_EACH:
            raise ValueError(f"holdout_folds must be 'each' or a list of fold ids, got {value!r}")
        return value
    return require_fold_ids("holdout_folds", value)


class _LinearRegression(Node):
    """Fit, choice and prediction that the linear regression nodes share.

    A subclass names its candidates (component counts or penalties) by their number, gives the
    coefficients of all of them for the choice, and fits the chosen one.
    """

    _category = NodeCategory.MODEL
    _tags = _TAGS

    INPUT_SPECS = {
        "cube": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, "input_channels"),
            description="Input hyperspectral cube [B, H, W, C]",
        ),
        "target": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1),
            description="Reference values per frame [B, T]; the fit needs them",
            optional=True,
        ),
        "fold": PortSpec(
            dtype=torch.int32,
            shape=(-1,),
            description="Fold id per frame [B]; a fit with holdout_folds needs it",
            optional=True,
        ),
        "fit_mask": PortSpec(
            dtype=torch.int32,
            shape=(-1, -1, -1),
            description="Pixels above 0 enter the mean spectrum of the fit [B, H, W]; "
            "all without it. The prediction ignores it",
            optional=True,
        ),
    }

    OUTPUT_SPECS = {
        "prediction": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Predicted values per pixel [B, H, W, T]",
        )
    }

    def __init__(
        self,
        input_channels: int,
        n_targets: int,
        holdout_folds: str | list[int] | None,
        refit_on_holdout: bool,
        scale: bool,
        *,
        n_candidates: int,
        **kwargs: Any,
    ) -> None:
        self.input_channels = require_int("input_channels", input_channels, 1)
        self.n_targets = require_int("n_targets", n_targets, 1)
        self.holdout_folds = (
            None if holdout_folds is None else _require_holdout_folds(holdout_folds)
        )
        self.refit_on_holdout = bool(refit_on_holdout)
        if self.holdout_folds == HOLDOUT_EACH and not self.refit_on_holdout:
            raise ValueError(
                "refit_on_holdout=False keeps the fit without the held-out folds, and "
                "holdout_folds='each' holds out every fold: no rows would be left"
            )
        self.scale = bool(scale)
        super().__init__(
            input_channels=self.input_channels,
            n_targets=self.n_targets,
            holdout_folds=self.holdout_folds,
            refit_on_holdout=self.refit_on_holdout,
            scale=self.scale,
            **kwargs,
        )
        self._n_candidates = n_candidates
        channels, targets = self.input_channels, self.n_targets
        self.register_buffer("x_mean", torch.zeros(channels, dtype=torch.float32))
        self.register_buffer("y_mean", torch.zeros(targets, dtype=torch.float32))
        self.register_buffer("coef", torch.zeros(channels, targets, dtype=torch.float32))
        errors = (0 if self.holdout_folds is None else n_candidates, targets)
        self.register_buffer("cv_sse", torch.full(errors, float("nan"), dtype=torch.float32))

    @abstractmethod
    def _candidates(self, xtx: Tensor, xty: Tensor) -> Tensor:
        """Return the coefficients ``[K, C, T]`` of every candidate."""

    @abstractmethod
    def _fit_candidate(self, fit: CenteredFit, choice: int) -> Tensor:
        """Return the coefficients ``[C, T]`` of candidate ``choice`` and record it."""

    @torch.no_grad()
    def statistical_initialization(self, input_stream: InputStream) -> None:
        """Fit on the mean spectrum of every frame.

        Parameters
        ----------
        input_stream : InputStream
            Batches with ``cube`` and ``target``, with ``fold`` when ``holdout_folds`` is set,
            and optionally with ``fit_mask``
        """
        self._statistically_initialized = False
        fold_port = None if self.holdout_folds is None else "fold"
        samples = collect_frames(self, input_stream, target="target", fold=fold_port)
        x, y = samples.x, samples.target
        self._check_table(x, y)

        choice = self._n_candidates - 1
        if self.holdout_folds is not None:
            try:
                choice, errors = select_by_folds(
                    x, y, samples.fold, self.holdout_folds, self._candidates, scale=self.scale
                )
                if not self.refit_on_holdout:
                    (held_out,) = held_out_rows(samples.fold, self.holdout_folds)
                    x, y = x[~held_out], y[~held_out]
            except ValueError as error:
                raise ValueError(f"{self.name}: {error}") from error
            self.cv_sse.copy_(errors)

        fit = center(x, y, scale=self.scale)
        unexplained = (fit.xty == 0).all(dim=0).nonzero().flatten().tolist()
        if unexplained:
            logger.warning(
                f"{self.name}: target columns {unexplained} do not vary with the spectra in the "
                "fit; their prediction is the mean"
            )
        self.coef.copy_(fit.in_units(self._fit_candidate(fit, choice)))
        self.x_mean.copy_(fit.x_mean)
        self.y_mean.copy_(fit.y_mean)
        if not all(bool(torch.isfinite(b).all()) for b in (self.coef, self.x_mean, self.y_mean)):
            raise RuntimeError(
                f"{self.name}: the fitted coefficients do not fit into float32; the spectra and "
                "the target are in units too far apart"
            )
        self._statistically_initialized = True

    def _check_table(self, x: Tensor, y: Tensor) -> None:
        """Raise unless the frames fit the hyperparameters and there are enough of them."""
        require_input_channels(self.name, self.input_channels, x.shape[1])
        if y.shape[1] != self.n_targets:
            raise ValueError(
                f"{self.name}: n_targets={self.n_targets}, but 'target' has {y.shape[1]} values "
                "per frame"
            )
        if x.shape[0] < 2:
            raise RuntimeError(f"{self.name}: the fit needs at least 2 frames, got {x.shape[0]}")

    def forward(self, cube: Tensor, **_: Any) -> dict[str, Tensor]:
        """Predict the reference values at every pixel.

        Parameters
        ----------
        cube : Tensor
            Input cube [B, H, W, C]

        Returns
        -------
        dict[str, Tensor]
            ``prediction`` [B, H, W, T]
        """
        require_fitted(self)
        require_input_channels(self.name, self.input_channels, cube.shape[-1])
        # Large coefficients of opposite sign cancel, so the product stays in float32 also under
        # autocast, where a 16-bit one would miss by more than the error of the model.
        with torch.autocast(device_type=cube.device.type, enabled=False):
            return {"prediction": (cube - self.x_mean) @ self.coef + self.y_mean}

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> _LinearRegression:
        """Move the fitted line with the module, but keep it in float32."""
        return super()._apply(keep_dtype(fn), recurse)


class PLSRegression(_LinearRegression):
    """Partial least squares regression from spectra to reference values.

    PLS compresses the spectra into a few latent components, chosen for their covariance with
    the reference values, and regresses on those. It handles spectra with more channels than
    samples and strongly correlated channels. Several targets are fitted together and share
    their components (PLS2).

    The number of components is ``n_components``. With ``max_components`` and ``holdout_folds``
    the fit chooses it instead, by the smallest squared error on held-out folds:

    - ``holdout_folds="each"`` leaves out every fold in turn and sums the errors.
    - ``holdout_folds=[2, 3]`` holds out these folds together and fits on the others once.

    Center and scale come from the rows of each fit, so a held-out fold stays unseen. That does
    not hold for a fitted node in front, such as ``Standardize``: it has seen every fold.
    Use ``scale`` here instead.

    Parameters
    ----------
    input_channels : int
        Number of channels C of the cube.
    n_targets : int, optional
        Number of reference values T per frame (default: 1).
    n_components : int, optional
        Number of latent components; not used with ``max_components`` (default: 2).
    max_components : int or None, optional
        Largest number of latent components to try. Turns the choice on held-out folds on and
        needs ``holdout_folds`` (default: None).
    holdout_folds : str | list[int] | None, optional
        ``"each"`` or the ids of the folds to hold out; needs ``max_components``
        (default: None).
    refit_on_holdout : bool, optional
        Fit the chosen count on all rows. ``False`` keeps the held-out folds out of the final
        fit too, which needs a list of folds (default: True).
    scale : bool, optional
        Divide every channel and every target by its standard deviation. Without it a target in
        large units decides the shared components, and the choice of their number, almost
        alone (default: False).

    Attributes
    ----------
    x_mean, y_mean, coef : torch.Tensor
        The fitted line: ``prediction = (cube - x_mean) @ coef + y_mean``.
    n_selected : torch.Tensor
        Number of latent components in use. It is below the number asked for when the training
        frames do not hold that many.
    cv_sse : torch.Tensor
        Squared error on the held-out folds per component count and target
        ``[max_components, T]``; NaN before the fit, empty without ``holdout_folds``.
    """

    _category = NodeCategory.MODEL
    _tags = _TAGS

    # Enforced by `require_int` below and in the base class.
    HPARAM_SPECS = {
        "input_channels": {"min": 1},
        "n_targets": {"min": 1},
        "n_components": {"min": 1},
        "max_components": {"min": 1},
    }

    def __init__(
        self,
        input_channels: int,
        n_targets: int = 1,
        n_components: int = 2,
        max_components: int | None = None,
        holdout_folds: str | list[int] | None = None,
        refit_on_holdout: bool = True,
        scale: bool = False,
        **kwargs: Any,
    ) -> None:
        if (max_components is None) != (holdout_folds is None):
            raise ValueError("max_components and holdout_folds go together; give both or none")
        self.n_components = require_int("n_components", n_components, 1)
        self.max_components = (
            None if max_components is None else require_int("max_components", max_components, 1)
        )
        super().__init__(
            input_channels=input_channels,
            n_targets=n_targets,
            holdout_folds=holdout_folds,
            refit_on_holdout=refit_on_holdout,
            scale=scale,
            n_candidates=self.max_components or self.n_components,
            n_components=self.n_components,
            max_components=self.max_components,
            **kwargs,
        )
        self.register_buffer("n_selected", torch.zeros((), dtype=torch.int64))

    def _candidates(self, xtx: Tensor, xty: Tensor) -> Tensor:
        return kernel_pls(xtx, xty, self._n_candidates)[0]

    def _fit_candidate(self, fit: CenteredFit, choice: int) -> Tensor:
        path, used = kernel_pls(fit.xtx, fit.xty, choice + 1)
        self.n_selected.fill_(used)
        return path[-1]


class RidgeRegression(_LinearRegression):
    """Ridge regression from spectra to reference values.

    Least squares on all channels, with a penalty ``alpha`` on the squared size of the
    coefficients that keeps them stable for correlated channels. The larger ``alpha``, the
    smoother and the closer to the mean the prediction. The objective is that of
    scikit-learn's ``Ridge``.

    The penalty is ``alpha``. With ``alphas`` and ``holdout_folds`` the fit chooses it instead,
    by the smallest squared error on held-out folds:

    - ``holdout_folds="each"`` leaves out every fold in turn and sums the errors.
    - ``holdout_folds=[2, 3]`` holds out these folds together and fits on the others once.

    Center and scale come from the rows of each fit, so a held-out fold stays unseen. That does
    not hold for a fitted node in front, such as ``Standardize``: it has seen every fold.
    Use ``scale`` here instead.

    Parameters
    ----------
    input_channels : int
        Number of channels C of the cube.
    n_targets : int, optional
        Number of reference values T per frame (default: 1).
    alpha : float, optional
        Penalty, above 0; not used with ``alphas`` (default: 1.0).
    alphas : list of float or None, optional
        Penalties to try, each above 0. Turns the choice on held-out folds on and needs
        ``holdout_folds`` (default: None).
    holdout_folds : str | list[int] | None, optional
        ``"each"`` or the ids of the folds to hold out; needs ``alphas`` (default: None).
    refit_on_holdout : bool, optional
        Fit the chosen penalty on all rows. ``False`` keeps the held-out folds out of the final
        fit too, which needs a list of folds (default: True).
    scale : bool, optional
        Divide every channel and every target by its standard deviation, so the penalty treats
        all channels alike and the targets count the same in the choice of the penalty
        (default: False).

    Attributes
    ----------
    x_mean, y_mean, coef : torch.Tensor
        The fitted line: ``prediction = (cube - x_mean) @ coef + y_mean``.
    alpha_selected : torch.Tensor
        The penalty in use.
    cv_sse : torch.Tensor
        Squared error on the held-out folds per penalty and target ``[len(alphas), T]``; NaN
        before the fit, empty without ``holdout_folds``.
    """

    _category = NodeCategory.MODEL
    _tags = _TAGS

    # Enforced by `require_int` in the base class. alpha has an exclusive lower bound, which a
    # spec cannot hold; `require_finite` below enforces it, for the items of alphas too.
    HPARAM_SPECS = {"input_channels": {"min": 1}, "n_targets": {"min": 1}}

    def __init__(
        self,
        input_channels: int,
        n_targets: int = 1,
        alpha: float = 1.0,
        alphas: list[float] | None = None,
        holdout_folds: str | list[int] | None = None,
        refit_on_holdout: bool = True,
        scale: bool = False,
        **kwargs: Any,
    ) -> None:
        if (alphas is None) != (holdout_folds is None):
            raise ValueError("alphas and holdout_folds go together; give both or none")
        alpha = require_finite("alpha", alpha, positive=True)
        if alphas is not None:
            if isinstance(alphas, str) or not isinstance(alphas, Sequence) or not alphas:
                raise ValueError(f"alphas must be a list of penalties, got {alphas!r}")
            alphas = [require_finite("alphas", value, positive=True) for value in alphas]
        self.alpha = alpha
        self.alphas = alphas
        self._penalties = alphas or [alpha]
        super().__init__(
            input_channels=input_channels,
            n_targets=n_targets,
            holdout_folds=holdout_folds,
            refit_on_holdout=refit_on_holdout,
            scale=scale,
            n_candidates=len(self._penalties),
            alpha=alpha,
            alphas=alphas,
            **kwargs,
        )
        self.register_buffer("alpha_selected", torch.full((), float("nan"), dtype=torch.float32))

    def _candidates(self, xtx: Tensor, xty: Tensor) -> Tensor:
        return ridge_path(xtx, xty, self._penalties)

    def _fit_candidate(self, fit: CenteredFit, choice: int) -> Tensor:
        self.alpha_selected.fill_(self._penalties[choice])
        return ridge_path(fit.xtx, fit.xty, self._penalties[choice : choice + 1])[0]
