"""PLS and ridge fits on cross products, and the choice over folds, against scikit-learn."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest
import torch
from sklearn.cross_decomposition import PLSRegression as SklearnPLS
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cuvis_ai.node._linear_fit import (
    center,
    held_out_rows,
    kernel_pls,
    ridge_path,
    select_by_folds,
)

pytestmark = pytest.mark.unit


def _reference_pls(count: int, scale: bool) -> SklearnPLS:
    """scikit-learn's PLS, iterated far enough that its power iteration is no source of error."""
    return SklearnPLS(count, scale=scale, tol=1e-20, max_iter=100_000)


def _spectra(
    rows: int, channels: int, targets: int, *, noise: float = 1e-3, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth, collinear spectra from six absorption bands, and targets that depend on them."""
    rng = np.random.default_rng(seed)
    axis = np.linspace(0.0, 1.0, channels)
    bands = np.stack([np.exp(-(((axis - c) / 0.12) ** 2)) for c in np.linspace(0.05, 0.95, 6)])
    amounts = rng.uniform(0.2, 1.0, size=(rows, 6))
    x = 0.4 + amounts @ bands + noise * rng.standard_normal((rows, channels))
    y = 10.0 + amounts @ rng.standard_normal((6, targets)) * 3.0
    return x, y + 0.05 * rng.standard_normal(y.shape)


def _pls_predictions(x: np.ndarray, y: np.ndarray, new: np.ndarray, count: int, scale: bool):
    fit = center(torch.from_numpy(x), torch.from_numpy(y), scale=scale)
    path, used = kernel_pls(fit.xtx, fit.xty, count)
    coef = fit.in_units(path)
    return torch.einsum("nc,kct->knt", torch.from_numpy(new) - fit.x_mean, coef) + fit.y_mean, used


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("targets", [1, 3])
@pytest.mark.parametrize(("rows", "channels"), [(100, 200), (30, 120), (200, 12)])
def test_every_component_count_matches_scikit_learn(rows, channels, targets, scale) -> None:
    x, y = _spectra(rows, channels, targets)
    new, _ = _spectra(20, channels, targets, seed=1)

    ours, used = _pls_predictions(x, y, new, 10, scale)

    assert used == 10
    for count in range(1, 11):
        reference = _reference_pls(count, scale).fit(x, y)
        expected = reference.predict(new).reshape(20, targets)
        np.testing.assert_allclose(ours[count - 1].numpy(), expected, rtol=0, atol=1e-7)


def test_all_components_of_a_full_rank_matrix_give_least_squares() -> None:
    rng = np.random.default_rng(2)
    x, y = rng.standard_normal((60, 8)), rng.standard_normal((60, 2))

    ours, used = _pls_predictions(x, y, x, 8, scale=False)

    design = np.column_stack([np.ones(60), x])
    expected = design @ np.linalg.lstsq(design, y, rcond=None)[0]
    assert used == 8
    np.testing.assert_allclose(ours[-1].numpy(), expected, atol=1e-9)


@pytest.mark.parametrize("targets", [1, 2])
def test_counts_past_the_rank_repeat_the_last_coefficients(targets) -> None:
    """Ten centered rows have rank nine, so the tenth component does not exist."""
    rng = np.random.default_rng(3)
    x, y = rng.standard_normal((10, 40)), rng.standard_normal((10, targets))

    fit = center(torch.from_numpy(x), torch.from_numpy(y))
    path, used = kernel_pls(fit.xtx, fit.xty, 20)

    assert used == 9
    assert torch.isfinite(path).all()
    assert torch.equal(path[9:], path[8].expand(11, -1, -1))
    np.testing.assert_allclose(
        ((torch.from_numpy(x) - fit.x_mean) @ path[-1] + fit.y_mean).numpy(), y, atol=1e-9
    )


@pytest.mark.parametrize("factor", [1e-6, 1e6])
def test_the_stop_does_not_depend_on_the_units(factor) -> None:
    rng = np.random.default_rng(4)
    x, y = rng.standard_normal((12, 30)), rng.standard_normal((12, 1))

    ours, used = _pls_predictions(x * factor, y / factor, x * factor, 20, scale=False)
    plain, plain_used = _pls_predictions(x, y, x, 20, scale=False)

    assert used == plain_used == 11
    np.testing.assert_allclose((ours * factor).numpy(), plain.numpy(), atol=1e-8)


@pytest.mark.parametrize("scale", [False, True])
def test_a_constant_target_gets_its_mean_and_leaves_the_others_alone(scale) -> None:
    x, y = _spectra(40, 30, 1)
    both = np.column_stack([y, np.full(40, 0.1)])

    ours, _ = _pls_predictions(x, both, x, 4, scale)
    alone, _ = _pls_predictions(x, y, x, 4, scale)

    np.testing.assert_allclose(ours[..., 1].numpy(), 0.1, atol=1e-12)
    np.testing.assert_allclose(ours[..., :1].numpy(), alone.numpy(), atol=1e-9)


def test_only_constant_targets_leave_no_component() -> None:
    x, _ = _spectra(40, 30, 1)

    ours, used = _pls_predictions(x, np.full((40, 1), 0.1), x, 4, scale=True)

    assert used == 0
    np.testing.assert_allclose(ours.numpy(), 0.1, atol=1e-12)


def test_a_constant_channel_is_not_blown_up_by_the_scaling() -> None:
    """A channel held at 1 by a reference division varies only in the last float32 digit."""
    x, y = _spectra(40, 30, 1)
    rng = np.random.default_rng(5)
    x[:, 7] = 1.0 + rng.choice([-1, 0, 1], 40) * 2.0**-24

    fit = center(torch.from_numpy(x), torch.from_numpy(y), scale=True)

    assert fit.x_scale[7] == 1.0
    assert not fit.xtx[7].any()
    assert not fit.xty[7].any()


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize(("rows", "channels"), [(60, 25), (20, 80)])
def test_ridge_matches_scikit_learn(rows, channels, scale) -> None:
    x, y = _spectra(rows, channels, 2)
    new, _ = _spectra(15, channels, 2, seed=1)
    alphas = [1e-3, 0.1, 10.0, 1e4]

    fit = center(torch.from_numpy(x), torch.from_numpy(y), scale=scale)
    coef = fit.in_units(ridge_path(fit.xtx, fit.xty, alphas))

    for position, alpha in enumerate(alphas):
        model = make_pipeline(StandardScaler(), Ridge(alpha)) if scale else Ridge(alpha)
        ours = (torch.from_numpy(new) - fit.x_mean) @ coef[position] + fit.y_mean
        np.testing.assert_allclose(ours.numpy(), model.fit(x, y).predict(new), atol=1e-7)


def test_each_fold_is_held_out_once() -> None:
    fold = torch.tensor([2, 0, 2, 5, 0], dtype=torch.int32)

    masks = held_out_rows(fold, "each")

    assert [mask.tolist() for mask in masks] == [
        [False, True, False, False, True],
        [True, False, True, False, False],
        [False, False, False, True, False],
    ]


def test_listed_folds_are_held_out_together() -> None:
    fold = torch.tensor([2, 0, 2, 5, 0], dtype=torch.int32)

    masks = held_out_rows(fold, [0, 5])

    assert [mask.tolist() for mask in masks] == [[False, True, False, True, True]]


@pytest.mark.parametrize(
    ("holdout", "message"),
    [
        ([0, 7], r"\[7\].*\[0, 1\]"),
        ([0, 1], "no rows"),
    ],
)
def test_listed_folds_must_exist_and_leave_rows(holdout, message) -> None:
    with pytest.raises(ValueError, match=message):
        held_out_rows(torch.tensor([0, 1, 1]), holdout)


def test_each_needs_two_folds() -> None:
    with pytest.raises(ValueError, match="at least two folds"):
        held_out_rows(torch.tensor([3, 3, 3]), "each")


def _reference_errors(x, y, masks, models) -> np.ndarray:
    """Held-out squared error per model and target, one scikit-learn fit per fold."""
    errors = np.zeros((len(models), y.shape[1]))
    for held_out in masks:
        for position, model in enumerate(models):
            predicted = model.fit(x[~held_out], y[~held_out]).predict(x[held_out])
            errors[position] += ((predicted.reshape(-1, y.shape[1]) - y[held_out]) ** 2).sum(0)
    return errors


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("holdout", ["each", [1, 3]])
def test_the_held_out_error_matches_a_refit_per_fold(holdout, scale) -> None:
    """Center, scale and coefficients come from the rows outside the fold, every time."""
    x, y = _spectra(60, 40, 2)
    fold = np.arange(60) % 4
    masks = [fold == f for f in range(4)] if holdout == "each" else [np.isin(fold, holdout)]

    best, errors = select_by_folds(
        torch.from_numpy(x),
        torch.from_numpy(y),
        torch.from_numpy(fold),
        holdout,
        lambda xtx, xty: kernel_pls(xtx, xty, 8)[0],
        scale=scale,
    )

    models = [_reference_pls(count, scale) for count in range(1, 9)]
    expected = _reference_errors(x, y, masks, models)
    np.testing.assert_allclose(errors.numpy(), expected, rtol=1e-6)
    weight = y.var(axis=0) if scale else np.ones(2)
    assert best == int((expected / weight).sum(1).argmin())


def test_ridge_selection_matches_a_refit_per_fold() -> None:
    x, y = _spectra(60, 40, 1)
    fold = np.arange(60) % 3
    alphas = [1e-4, 1e-2, 1.0, 100.0]

    best, errors = select_by_folds(
        torch.from_numpy(x),
        torch.from_numpy(y),
        torch.from_numpy(fold),
        "each",
        partial(ridge_path, alphas=alphas),
    )

    expected = _reference_errors(x, y, [fold == f for f in range(3)], [Ridge(a) for a in alphas])
    np.testing.assert_allclose(errors.numpy(), expected, rtol=1e-6)
    assert best == int(expected.sum(1).argmin())


def test_scaled_targets_count_the_same_in_the_choice() -> None:
    """The noisy target wants fewer components. In large units its error would decide alone."""
    x, y = _spectra(60, 40, 2, seed=7)
    y[:, 1] += 2.0 * np.random.default_rng(107).standard_normal(60)

    def choose(target: np.ndarray) -> tuple[int, torch.Tensor]:
        return select_by_folds(
            torch.from_numpy(x),
            torch.from_numpy(target),
            torch.arange(60) % 4,
            "each",
            lambda xtx, xty: kernel_pls(xtx, xty, 8)[0],
            scale=True,
        )

    plain, _ = choose(y)
    in_large_units, errors = choose(y * np.array([1.0, 1e4]))

    assert int(errors.sum(dim=1).argmin()) != plain
    assert in_large_units == plain


def test_equal_errors_go_to_the_first_candidate() -> None:
    """Noise-free targets of rank two: every count from two on has the same coefficients."""
    rng = np.random.default_rng(6)
    x = rng.standard_normal((30, 2)) @ rng.standard_normal((2, 20))
    y = x @ rng.standard_normal((20, 1))

    best, errors = select_by_folds(
        torch.from_numpy(x),
        torch.from_numpy(y),
        torch.arange(30) % 3,
        "each",
        lambda xtx, xty: kernel_pls(xtx, xty, 6)[0],
    )

    assert torch.equal(errors[1:], errors[1].expand(5, -1))
    assert best == 1


def test_folds_of_different_rank_are_compared_at_every_count() -> None:
    """One fold holds most rows, so the fit without it runs out of components early."""
    x, y = _spectra(20, 40, 1)
    fold = torch.tensor([0] * 15 + [1] * 5)

    best, errors = select_by_folds(
        torch.from_numpy(x),
        torch.from_numpy(y),
        fold,
        "each",
        lambda xtx, xty: kernel_pls(xtx, xty, 10)[0],
    )

    assert errors.shape == (10, 1)
    assert torch.isfinite(errors).all()
    assert 0 <= best < 10
