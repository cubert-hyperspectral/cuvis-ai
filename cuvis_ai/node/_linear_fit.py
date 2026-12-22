"""Linear fits that the regression nodes share: PLS, ridge and the choice over folds.

Every fit starts from the cross products of centered data, ``X'X`` and ``X'Y``. They are
small (channels by channels), so the number of rows matters only while they are formed,
and one pass gives the coefficients of every candidate: all component counts of a PLS fit,
or all penalties of a ridge fit.

The functions work in float64 on the device of their input.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

#: The value of ``holdout_folds`` that leaves out every fold in turn.
HOLDOUT_EACH = "each"

# The ports carry float32. A column whose spread is below that resolution holds rounding
# and no signal, and dividing by its spread would turn the rounding into a channel.
_CONSTANT_RTOL = torch.finfo(torch.float32).eps

# A PLS step stops the fit when what is left is this small against what was there at the
# start. float64 rounding leaves about 1e-15 behind.
_EXHAUSTED_RTOL = 1e-12


@dataclass(frozen=True)
class CenteredFit:
    """Cross products of centered data, and what brings coefficients back to its units."""

    xtx: Tensor
    xty: Tensor
    x_mean: Tensor
    y_mean: Tensor
    x_scale: Tensor
    y_scale: Tensor

    def in_units(self, coef: Tensor) -> Tensor:
        """Return ``coef`` ``[..., C, T]`` for predictors and targets in their own units."""
        return coef * self.y_scale / self.x_scale[:, None]


def _center_columns(values: Tensor, scale: bool) -> tuple[Tensor, Tensor, Tensor]:
    """Return the centered columns, their mean and their scale (1 without ``scale``).

    A column that does not vary becomes exactly zero and keeps the scale 1.
    """
    values = values.to(torch.float64)
    mean = values.mean(dim=0)
    centered = values - mean
    spread = centered.square().mean(dim=0).sqrt()
    constant = spread <= _CONSTANT_RTOL * mean.abs()
    centered = centered.masked_fill(constant, 0.0)
    if not scale:
        return centered, mean, torch.ones_like(spread)
    spread = spread.masked_fill(constant, 1.0)
    return centered / spread, mean, spread


def center(x: Tensor, y: Tensor, *, scale: bool = False) -> CenteredFit:
    """Center ``x`` ``[N, C]`` and ``y`` ``[N, T]`` and form their cross products.

    With ``scale``, every channel and every target is also divided by its standard
    deviation over these rows.
    """
    x_centered, x_mean, x_scale = _center_columns(x, scale)
    y_centered, y_mean, y_scale = _center_columns(y, scale)
    return CenteredFit(
        xtx=x_centered.T @ x_centered,
        xty=x_centered.T @ y_centered,
        x_mean=x_mean,
        y_mean=y_mean,
        x_scale=x_scale,
        y_scale=y_scale,
    )


def kernel_pls(xtx: Tensor, xty: Tensor, n_components: int) -> tuple[Tensor, int]:
    """Fit PLS on cross products and return the coefficients of every component count.

    Kernel PLS after Dayal and MacGregor, "Improved PLS algorithms", Journal of
    Chemometrics 11 (1997) 73-85: only ``X'Y`` is deflated, and the rotations give the
    scores straight from the predictors, so the rows are never needed again. The weight of
    a component is the direction of the predictors with the largest covariance to the
    targets, the first left singular vector of the deflated ``X'Y``.

    Parameters
    ----------
    xtx : Tensor
        ``X'X`` of the centered predictors, ``[C, C]``.
    xty : Tensor
        ``X'Y`` of the centered predictors and targets, ``[C, T]``.
    n_components : int
        Largest component count.

    Returns
    -------
    tuple[Tensor, int]
        The coefficients ``[n_components, C, T]``, where entry ``k`` uses ``k + 1``
        components, and the number of components that exist. The fit ends early when the
        covariance or the predictors are used up; later entries repeat the last one.
    """
    path = xty.new_zeros((n_components, *xty.shape))
    rotations = xty.new_zeros((xty.shape[0], n_components))
    loadings = torch.zeros_like(rotations)
    covariance = xty
    least_covariance = _EXHAUSTED_RTOL * torch.linalg.matrix_norm(xty)
    least_variance = _EXHAUSTED_RTOL * xtx.trace()

    for step in range(n_components):
        if torch.linalg.matrix_norm(covariance) <= least_covariance:
            return path, step
        weight = torch.linalg.svd(covariance, full_matrices=False).U[:, 0]
        rotation = weight - rotations @ (loadings.T @ weight)
        projected = xtx @ rotation
        variance = rotation @ projected
        if variance <= least_variance * (rotation @ rotation):
            return path, step
        loading = projected / variance
        target_loading = covariance.T @ rotation / variance
        covariance = covariance - variance * torch.outer(loading, target_loading)
        path[step:] += torch.outer(rotation, target_loading)
        rotations[:, step] = rotation
        loadings[:, step] = loading
    return path, n_components


def ridge_path(xtx: Tensor, xty: Tensor, alphas: Sequence[float]) -> Tensor:
    """Return the ridge coefficients ``[len(alphas), C, T]`` for every penalty, each above 0.

    Each entry minimizes ``||Y - XB||^2 + alpha * ||B||^2``, the objective of scikit-learn's
    ``Ridge``. One eigendecomposition of ``X'X`` serves all penalties.
    """
    eigenvalues, eigenvectors = torch.linalg.eigh(xtx)
    rotated = eigenvectors.T @ xty
    penalties = torch.tensor(alphas, dtype=xtx.dtype, device=xtx.device)
    shrunk = rotated / (eigenvalues.clamp(min=0.0) + penalties[:, None])[..., None]
    return eigenvectors @ shrunk


def held_out_rows(fold: Tensor, holdout_folds: str | Sequence[int]) -> list[Tensor]:
    """Return one boolean row mask ``[N]`` per split, true for the rows held out.

    ``"each"`` holds out every fold in turn. A list of fold ids is one split: these folds
    are held out together, and the fit sees none of them.
    """
    present = fold.unique().tolist()
    if holdout_folds == HOLDOUT_EACH:
        if len(present) < 2:
            raise ValueError(
                f"holdout_folds='each' needs at least two folds in the training split, got {present}"
            )
        return [fold == held_out for held_out in present]
    missing = sorted(set(holdout_folds) - set(present))
    if missing:
        raise ValueError(
            f"holdout_folds names folds {missing}, the training split has only {present}"
        )
    held_out = torch.isin(fold, torch.tensor(holdout_folds, dtype=fold.dtype, device=fold.device))
    if held_out.all():
        raise ValueError(
            f"holdout_folds={list(holdout_folds)} leaves no rows to fit on: "
            f"the training split has only folds {present}"
        )
    return [held_out]


def select_by_folds(
    x: Tensor,
    y: Tensor,
    fold: Tensor,
    holdout_folds: str | Sequence[int],
    solve: Callable[[Tensor, Tensor], Tensor],
    *,
    scale: bool = False,
) -> tuple[int, Tensor]:
    """Choose the candidate with the smallest squared error on held-out folds.

    Center, scale and coefficients come only from the rows outside the split's folds.

    Parameters
    ----------
    x, y : Tensor
        Predictors ``[N, C]`` and targets ``[N, T]``.
    fold : Tensor
        Fold id of every row, ``[N]``.
    holdout_folds : str or sequence of int
        See :func:`held_out_rows`.
    solve : callable
        Takes ``X'X`` and ``X'Y`` and returns the coefficients ``[K, C, T]`` of ``K``
        candidates, as :func:`kernel_pls` and :func:`ridge_path` do.
    scale : bool, optional
        Divide channels and targets by their standard deviation in every fit. The errors of
        the targets then count relative to the variance of each target, so their units do
        not decide the choice (default: False).

    Returns
    -------
    tuple[int, Tensor]
        Position of the chosen candidate, the first one among equal errors, and the summed
        squared error ``[K, T]`` of every candidate in the units of the targets.
    """
    x, y = x.to(torch.float64), y.to(torch.float64)
    errors = torch.zeros((), dtype=torch.float64, device=x.device)
    for held_out in held_out_rows(fold, holdout_folds):
        fit = center(x[~held_out], y[~held_out], scale=scale)
        coef = fit.in_units(solve(fit.xtx, fit.xty))
        predicted = (x[held_out] - fit.x_mean) @ coef + fit.y_mean
        errors = errors + (predicted - y[held_out]).square().sum(dim=1)
    total = (errors / _center_columns(y, scale)[2].square()).sum(dim=1)
    return int((total == total.min()).nonzero()[0]), errors
