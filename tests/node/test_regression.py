"""PLSRegression and RidgeRegression: fit from frames, choice over folds, prediction maps."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from loguru import logger
from sklearn.cross_decomposition import PLSRegression as SklearnPLS
from sklearn.linear_model import Ridge

from cuvis_ai.node.regression import PLSRegression, RidgeRegression
from tests.node.test_linear_fit import _reference_errors, _reference_pls, _spectra

pytestmark = pytest.mark.unit

CHANNELS = 30
ALPHAS = [1e-3, 1e-1, 10.0]
BOTH = pytest.mark.parametrize(
    ("node_class", "fixed", "selecting"),
    [
        (PLSRegression, {"n_components": 4}, {"max_components": 8}),
        (RidgeRegression, {"alpha": 0.1}, {"alphas": ALPHAS}),
    ],
    ids=["pls", "ridge"],
)


def _data(rows: int = 48, targets: int = 1) -> dict[str, np.ndarray]:
    x, y = _spectra(rows, CHANNELS, targets)
    return {"x": x.astype(np.float32), "y": y.astype(np.float32), "fold": np.arange(rows) % 4}


def _batches(data: dict[str, np.ndarray], size: int = 7, **extra: Any) -> list[dict[str, Any]]:
    """1 x 1 frames in uneven batches."""
    tensors = {
        "cube": torch.from_numpy(data["x"])[:, None, None, :],
        "target": torch.from_numpy(data["y"]),
        "fold": torch.from_numpy(data["fold"].astype(np.int32)),
        **extra,
    }
    rows = len(data["x"])
    return [{k: v[i : i + size] for k, v in tensors.items()} for i in range(0, rows, size)]


def _predict(node, x: np.ndarray) -> np.ndarray:
    return node.forward(torch.from_numpy(x)[:, None, None, :])["prediction"][:, 0, 0].numpy()


def _models(node_class: type, scale: bool = False) -> list[Any]:
    """The scikit-learn models behind the candidates of ``selecting``."""
    if node_class is PLSRegression:
        return [_reference_pls(count, scale) for count in range(1, 9)]
    return [Ridge(alpha) for alpha in ALPHAS]


def _fixed_model(node_class: type) -> Any:
    return _reference_pls(4, False) if node_class is PLSRegression else Ridge(0.1)


def _warnings(run) -> list[str]:
    messages: list[str] = []
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    try:
        run()
    finally:
        logger.remove(sink)
    return messages


@BOTH
@pytest.mark.parametrize("targets", [1, 3])
def test_a_fixed_fit_matches_scikit_learn(node_class, fixed, selecting, targets) -> None:
    data = _data(targets=targets)
    node = node_class(CHANNELS, n_targets=targets, **fixed)

    node.statistical_initialization(iter(_batches(data)))

    new = _data(10, targets)["x"]
    expected = _fixed_model(node_class).fit(data["x"].astype(float), data["y"]).predict(new)
    np.testing.assert_allclose(_predict(node, new), expected.reshape(10, targets), atol=2e-4)
    assert node.cv_sse.numel() == 0


@BOTH
@pytest.mark.parametrize("scale", [False, True])
def test_each_fold_is_left_out_and_the_choice_refitted_on_all(
    node_class, fixed, selecting, scale
) -> None:
    data = _data(targets=2)
    x, y, fold = data["x"].astype(float), data["y"].astype(float), data["fold"]
    node = node_class(CHANNELS, n_targets=2, holdout_folds="each", scale=scale, **selecting)

    node.statistical_initialization(iter(_batches(data)))

    if scale and node_class is RidgeRegression:
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        models = [make_pipeline(StandardScaler(), model) for model in _models(node_class)]
    else:
        models = _models(node_class, scale)
    errors = _reference_errors(x, y, [fold == f for f in range(4)], models)
    np.testing.assert_allclose(node.cv_sse.numpy(), errors, rtol=1e-4)
    best = int((errors / (y.var(axis=0) if scale else 1.0)).sum(1).argmin())
    np.testing.assert_allclose(
        _predict(node, data["x"]), models[best].fit(x, y).predict(x), atol=2e-4
    )
    if node_class is PLSRegression:
        assert int(node.n_selected) == best + 1
    else:
        assert float(node.alpha_selected) == pytest.approx(ALPHAS[best])


@BOTH
@pytest.mark.parametrize("refit", [True, False])
def test_listed_folds_never_reach_the_fit_that_scores_them(
    node_class, fixed, selecting, refit
) -> None:
    """Folds 1 and 3 are held out together. Without a refit the model never sees them."""
    data = _data()
    x, y, held_out = data["x"].astype(float), data["y"].astype(float), data["fold"] % 2 == 1
    node = node_class(CHANNELS, holdout_folds=[1, 3], refit_on_holdout=refit, **selecting)

    node.statistical_initialization(iter(_batches(data)))

    models = _models(node_class)
    errors = _reference_errors(x, y, [held_out], models)
    np.testing.assert_allclose(node.cv_sse.numpy(), errors, rtol=1e-4)
    rows = slice(None) if refit else ~held_out
    model = models[int(errors.sum(1).argmin())].fit(x[rows], y[rows])
    np.testing.assert_allclose(
        _predict(node, data["x"]), model.predict(x).reshape(-1, 1), atol=2e-4
    )


@BOTH
def test_larger_frames_fit_on_their_mean_and_predict_every_pixel(
    node_class, fixed, selecting
) -> None:
    data = _data()
    noise = 0.05 * torch.randn(48, 3, 4, CHANNELS, generator=torch.Generator().manual_seed(0))
    cube = torch.from_numpy(data["x"])[:, None, None, :] + noise
    node = node_class(CHANNELS, **fixed)

    node.statistical_initialization(iter(_batches(data, cube=cube)))
    prediction = node.forward(cube)["prediction"]

    x = cube.double().mean(dim=(1, 2)).numpy()
    model = _fixed_model(node_class).fit(x, data["y"])
    expected = model.predict(cube.double().reshape(-1, CHANNELS).numpy())
    assert prediction.shape == (48, 3, 4, 1)
    assert prediction.dtype == torch.float32
    np.testing.assert_allclose(prediction.reshape(-1).numpy(), expected.reshape(-1), atol=2e-4)


@BOTH
def test_the_fit_mask_limits_the_fit_and_not_the_prediction(node_class, fixed, selecting) -> None:
    data = _data()
    cube = torch.from_numpy(data["x"])[:, None, None, :].repeat(1, 2, 2, 1)
    cube[:, 1] = float("nan")
    mask = torch.zeros(48, 2, 2, dtype=torch.int32)
    mask[:, 0] = 1
    node, plain = node_class(CHANNELS, **fixed), node_class(CHANNELS, **fixed)

    node.statistical_initialization(iter(_batches(data, cube=cube, fit_mask=mask)))
    plain.statistical_initialization(iter(_batches(data)))

    np.testing.assert_allclose(_predict(node, data["x"]), _predict(plain, data["x"]), atol=1e-5)
    full = torch.ones(2, 2, 2, CHANNELS)
    torch.testing.assert_close(node.forward(full, fit_mask=mask[:2]), node.forward(full))


def test_pls_reports_the_components_that_exist() -> None:
    """Six frames have five components at most, whatever the hyperparameter asks for."""
    data = _data(6)
    node = PLSRegression(CHANNELS, n_components=12)

    node.statistical_initialization(iter(_batches(data)))

    assert int(node.n_selected) == 5
    np.testing.assert_allclose(_predict(node, data["x"]), data["y"], atol=1e-3)


@BOTH
def test_a_target_that_does_not_vary_is_named_and_gets_its_mean(
    node_class, fixed, selecting
) -> None:
    data = _data(targets=2)
    data["y"][:, 1] = 7.5
    node = node_class(CHANNELS, n_targets=2, name="model", **fixed)

    messages = _warnings(lambda: node.statistical_initialization(iter(_batches(data))))

    assert len(messages) == 1
    assert "model" in messages[0]
    assert "[1]" in messages[0]
    np.testing.assert_allclose(_predict(node, data["x"])[:, 1], 7.5)
    assert not _warnings(
        lambda: node_class(CHANNELS, **fixed).statistical_initialization(iter(_batches(_data())))
    )


@BOTH
def test_a_failed_fit_leaves_the_node_unfitted(node_class, fixed, selecting) -> None:
    data = _data()
    node = node_class(CHANNELS, **fixed)
    with pytest.raises(RuntimeError, match="statistical_initialization"):
        node.forward(torch.rand(1, 1, 1, CHANNELS))
    node.statistical_initialization(iter(_batches(data)))
    data["y"][3] = np.nan

    with pytest.raises(RuntimeError, match="target"):
        node.statistical_initialization(iter(_batches(data)))

    with pytest.raises(RuntimeError, match="statistical_initialization"):
        node.forward(torch.rand(1, 1, 1, CHANNELS))


@BOTH
@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"target": None}, "target"),
        ({"fold": None}, "fold"),
        ({"target": torch.rand(48, 2)}, "n_targets=1.* 2"),
        ({"cube": torch.rand(48, 1, 1, 9)}, "input_channels=30.* 9"),
    ],
)
def test_a_batch_that_does_not_fit_the_node_is_named(
    node_class, fixed, selecting, change, message
) -> None:
    batches = _batches(_data())
    for key, value in change.items():
        for index, batch in enumerate(batches):
            batch[key] = None if value is None else value[7 * index : 7 * index + 7]
    node = node_class(CHANNELS, holdout_folds="each", name="model", **selecting)

    with pytest.raises((RuntimeError, ValueError), match=f"model.*{message}"):
        node.statistical_initialization(iter(batches))


@BOTH
def test_folds_that_do_not_fit_the_data_name_the_node(node_class, fixed, selecting) -> None:
    node = node_class(CHANNELS, holdout_folds=[0, 9], name="model", **selecting)

    with pytest.raises(ValueError, match=r"model: .*\[9\]"):
        node.statistical_initialization(iter(_batches(_data())))
    assert not node._statistically_initialized


def test_coefficients_too_large_for_float32_are_an_error() -> None:
    """Spectra in tiny units against a large target: the slope is finite in float64 alone."""
    data = _data()
    data["x"], data["y"] = data["x"] * 1e-30, data["y"] * 1e10
    node = PLSRegression(CHANNELS, name="model")

    with pytest.raises(RuntimeError, match="model: .*float32"):
        node.statistical_initialization(iter(_batches(data)))
    assert not node._statistically_initialized


@BOTH
def test_one_frame_is_too_few(node_class, fixed, selecting) -> None:
    with pytest.raises(RuntimeError, match="at least 2 frames"):
        node_class(CHANNELS, **fixed).statistical_initialization(iter(_batches(_data(1))))


@BOTH
def test_a_fixed_fit_needs_no_folds(node_class, fixed, selecting) -> None:
    batches = _batches(_data())
    for batch in batches:
        del batch["fold"]
    node = node_class(CHANNELS, **fixed)

    node.statistical_initialization(iter(batches))

    assert node._statistically_initialized


@BOTH
def test_weights_and_hyperparameters_survive_a_save(node_class, fixed, selecting) -> None:
    data = _data()
    node = node_class(CHANNELS, holdout_folds=[2], refit_on_holdout=False, **selecting)
    node.statistical_initialization(iter(_batches(data)))

    copy = node_class(**node.hparams)
    copy.load_state_dict(node.state_dict())

    np.testing.assert_array_equal(_predict(copy, data["x"]), _predict(node, data["x"]))


@BOTH
def test_the_errors_are_nan_until_the_fit(node_class, fixed, selecting) -> None:
    """Zeros would read as a perfect score."""
    node = node_class(CHANNELS, holdout_folds="each", **selecting)

    assert node.cv_sse.shape[1] == 1
    assert node.cv_sse.isnan().all()


@BOTH
def test_the_prediction_traces_and_keeps_its_gradient(node_class, fixed, selecting) -> None:
    node = node_class(CHANNELS, **fixed)
    node.statistical_initialization(iter(_batches(_data())))
    cube = torch.rand(1, 2, 3, CHANNELS, requires_grad=True)

    program = torch.export.export(node.eval(), (), {"cube": cube.detach()})
    torch.testing.assert_close(program.module()(cube=cube), node.forward(cube))
    node.forward(cube)["prediction"].sum().backward()
    assert cube.grad.abs().sum() > 0


@BOTH
def test_mixed_precision_leaves_the_prediction_in_float32(node_class, fixed, selecting) -> None:
    """The coefficients cancel, so a 16-bit product would miss by more than the model error."""
    data = _data()
    node = node_class(CHANNELS, **fixed)
    node.statistical_initialization(iter(_batches(data)))
    cube = torch.from_numpy(data["x"])[:, None, None, :]

    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = node.forward(cube)["prediction"]

    assert mixed.dtype == torch.float32
    assert torch.equal(mixed, node.forward(cube)["prediction"])


@BOTH
def test_a_model_in_half_precision_keeps_the_fitted_values(node_class, fixed, selecting) -> None:
    """Lightning's "16-true" converts the whole model; rounded coefficients would not cancel."""
    data = _data()
    node = node_class(CHANNELS, **fixed)
    node.statistical_initialization(iter(_batches(data)))
    before = _predict(node, data["x"])

    np.testing.assert_array_equal(_predict(node.half(), data["x"]), before)


@BOTH
@pytest.mark.parametrize("channels", [1, CHANNELS - 1])
def test_a_cube_with_other_channels_is_refused(node_class, fixed, selecting, channels) -> None:
    """One channel would broadcast over all coefficients and give a plausible number."""
    node = node_class(CHANNELS, name="model", **fixed)
    node.statistical_initialization(iter(_batches(_data())))

    with pytest.raises(ValueError, match=rf"model: input_channels={CHANNELS}.* {channels}"):
        node.forward(torch.rand(1, 2, 2, channels))


@BOTH
def test_the_fitted_values_are_float32_whatever_the_default(node_class, fixed, selecting) -> None:
    data = _data()
    torch.set_default_dtype(torch.float64)
    try:
        node = node_class(CHANNELS, **fixed)
    finally:
        torch.set_default_dtype(torch.float32)
    node.statistical_initialization(iter(_batches(data)))

    prediction = node.forward(torch.from_numpy(data["x"])[:, None, None, :])["prediction"]
    assert prediction.dtype == torch.float32


REFUSED = [
    (PLSRegression, {"n_components": 0}, "n_components"),
    (PLSRegression, {"max_components": 0, "holdout_folds": "each"}, "max_components"),
    (PLSRegression, {"max_components": 5}, "holdout_folds"),
    (PLSRegression, {"n_components": 2, "holdout_folds": "each"}, "holdout_folds"),
    (PLSRegression, {"n_components": 2, "n_targets": 0}, "n_targets"),
    (RidgeRegression, {"alpha": 0.0}, "alpha"),
    (RidgeRegression, {"alpha": float("nan")}, "alpha"),
    (RidgeRegression, {"alphas": [], "holdout_folds": "each"}, "alphas"),
    (RidgeRegression, {"alphas": 3.0, "holdout_folds": "each"}, "alphas"),
    (RidgeRegression, {"alphas": [1.0, -1.0], "holdout_folds": "each"}, "alphas"),
    (RidgeRegression, {"alphas": [1.0, 2.0]}, "holdout_folds"),
    (RidgeRegression, {"alpha": 1.0, "holdout_folds": "each"}, "holdout_folds"),
]


@pytest.mark.parametrize(("node_class", "arguments", "message"), REFUSED)
def test_values_that_cannot_work_are_refused_when_built(node_class, arguments, message) -> None:
    with pytest.raises(ValueError, match=message):
        node_class(CHANNELS, **arguments)


@BOTH
@pytest.mark.parametrize("folds", ["all", "0", [], 3, [0.5], [True], [2**31], {0, 1}])
def test_holdout_folds_is_each_or_a_list_of_ids(node_class, fixed, selecting, folds) -> None:
    with pytest.raises(ValueError, match="holdout_folds"):
        node_class(CHANNELS, holdout_folds=folds, **selecting)


@BOTH
def test_no_refit_needs_rows_that_every_split_keeps(node_class, fixed, selecting) -> None:
    """With "each", every fold is held out once, so nothing would be left to fit on."""
    with pytest.raises(ValueError, match="refit_on_holdout"):
        node_class(CHANNELS, holdout_folds="each", refit_on_holdout=False, **selecting)


@BOTH
def test_the_choice_on_folds_replaces_the_fixed_value(node_class, fixed, selecting) -> None:
    """A form passes every default, so the fixed value is there also when the fit chooses."""
    data = _data()
    alone = node_class(CHANNELS, holdout_folds="each", **selecting)
    with_fixed = node_class(CHANNELS, holdout_folds="each", **selecting, **fixed)
    for node in (alone, with_fixed):
        node.statistical_initialization(iter(_batches(data)))

    np.testing.assert_array_equal(_predict(alone, data["x"]), _predict(with_fixed, data["x"]))


def test_the_defaults_are_those_of_scikit_learn() -> None:
    assert PLSRegression(CHANNELS).n_components == SklearnPLS().n_components
    assert RidgeRegression(CHANNELS).alpha == Ridge().alpha


@BOTH
def test_input_channels_is_a_count(node_class, fixed, selecting) -> None:
    with pytest.raises(ValueError, match="input_channels"):
        node_class(0, **fixed)


def test_numbers_written_as_text_are_taken() -> None:
    """PyYAML reads ``1e-3`` as text."""
    node = RidgeRegression(CHANNELS, alphas=["1e-3", "10"], holdout_folds=["0", 1])

    assert node.alphas == [1e-3, 10.0]
    assert node.holdout_folds == [0, 1]
    assert node.hparams["alphas"] == [1e-3, 10.0]
