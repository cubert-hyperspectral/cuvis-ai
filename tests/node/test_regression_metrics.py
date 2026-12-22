"""RegressionMetrics and RegressionMSELoss: frame values against scikit-learn on all frames."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from cuvis_ai_schemas.enums import ExecutionStage
from cuvis_ai_schemas.execution import Context
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from cuvis_ai.node.losses import RegressionMSELoss
from cuvis_ai.node.metrics import RegressionMetrics

pytestmark = pytest.mark.unit

NAMES = ["protein", "moisture"]


def _ctx(batch_idx: int, stage: ExecutionStage = ExecutionStage.TEST) -> Context:
    return Context(stage=stage, epoch=3, batch_idx=batch_idx)


def _frames(count: int, targets: int = 2, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Maps of 3 x 4 pixels whose frame means miss the targets by some noise."""
    generator = torch.Generator().manual_seed(seed)
    target = 12.0 + 2.0 * torch.randn(count, targets, generator=generator)
    noise = 0.5 * torch.randn(count, 3, 4, targets, generator=generator)
    offset = 0.7 * torch.randn(count, 1, 1, targets, generator=generator)
    return target[:, None, None, :] + offset + noise, target


def _expected(prediction: torch.Tensor, target: torch.Tensor, names=()) -> dict[str, float]:
    """The metrics of scikit-learn on the frame means of all frames at once."""
    p, t = prediction.mean(dim=(1, 2)).double().numpy(), target.double().numpy()
    values = {
        "rmse": root_mean_squared_error(t, p),
        "r2": r2_score(t, p),
        "mae": mean_absolute_error(t, p),
    }
    for column, name in enumerate(names):
        values[f"rmse_{name}"] = root_mean_squared_error(t[:, column], p[:, column])
        values[f"r2_{name}"] = r2_score(t[:, column], p[:, column])
        values[f"mae_{name}"] = mean_absolute_error(t[:, column], p[:, column])
    return values


def _run(node: RegressionMetrics, prediction, target, sizes, **kwargs) -> list[dict[str, float]]:
    """Send the frames in batches of ``sizes``; return the values each batch reports."""
    reported, start = [], 0
    for batch_idx, size in enumerate(sizes):
        rows = slice(start, start + size)
        extra = {key: value[rows] for key, value in kwargs.items()}
        out = node.forward(prediction[rows], target[rows], context=_ctx(batch_idx), **extra)
        reported.append({metric.name: metric.value for metric in out["metrics"]})
        start += size
    return reported


@pytest.mark.parametrize("sizes", [(11,), (5, 5, 1), (1,) * 11])
@pytest.mark.parametrize("names", [None, NAMES])
def test_a_pass_equals_scikit_learn_on_all_frames(sizes, names) -> None:
    prediction, target = _frames(11)
    node = RegressionMetrics(target_names=names)

    _run(node, prediction, target, sizes)

    assert node.compute() == pytest.approx(_expected(prediction, target, names or ()), rel=1e-5)
    assert set(node.compute()) == node.POOLED_METRIC_NAMES
    pooled = {name: float(metric.compute()) for name, metric in node.pooled_metrics().items()}
    assert pooled == node.compute()


def test_each_batch_reports_its_own_values() -> None:
    """A batch of one frame has no R2, so it reports the two errors alone."""
    prediction, target = _frames(5)
    node = RegressionMetrics()

    first, second = _run(node, prediction, target, (4, 1))

    assert first == pytest.approx(_expected(prediction[:4], target[:4]), rel=1e-5)
    alone = _expected(prediction[4:].repeat(2, 1, 1, 1), target[4:].repeat(2, 1))
    assert second == pytest.approx({"rmse": alone["rmse"], "mae": alone["mae"]}, rel=1e-5)


def test_the_metric_records_carry_the_context() -> None:
    prediction, target = _frames(3)

    out = RegressionMetrics().forward(prediction, target, context=_ctx(2, ExecutionStage.VAL))

    assert {(m.stage, m.epoch, m.batch_idx) for m in out["metrics"]} == {(ExecutionStage.VAL, 3, 2)}


def test_batch_zero_starts_a_new_pass() -> None:
    prediction, target = _frames(9)
    node = RegressionMetrics()

    _run(node, prediction[:6], target[:6], (3, 3))
    _run(node, prediction[6:], target[6:], (2, 1))

    assert node.compute() == pytest.approx(_expected(prediction[6:], target[6:]), rel=1e-5)


def test_a_loader_may_refill_its_target_tensor() -> None:
    """The pass keeps its own copy, so a later batch cannot change an earlier one."""
    prediction, target = _frames(6)
    node, buffer = RegressionMetrics(), torch.empty(2, 2)

    for index in range(3):
        buffer.copy_(target[2 * index : 2 * index + 2])
        node.forward(prediction[2 * index : 2 * index + 2], buffer, context=_ctx(index))

    assert node.compute() == pytest.approx(_expected(prediction, target), rel=1e-5)


def test_a_score_per_target_keeps_only_its_own_target() -> None:
    """With the whole table in each, the memory would grow with the square of the targets."""
    prediction, target = _frames(6, targets=5)
    node = RegressionMetrics(target_names=list("abcde"))

    node.forward(prediction, target)

    kept = [sum(part.numel() for part in m.target) for m in node.pooled_metrics().values()]
    assert kept == [6 * 5] * 3 + [6] * 15


def test_calls_without_a_context_pool_until_reset() -> None:
    prediction, target = _frames(9)
    node = RegressionMetrics()

    node.forward(prediction[:4], target[:4])
    node.forward(prediction[4:], target[4:])
    assert node.compute() == pytest.approx(_expected(prediction, target), rel=1e-5)

    node.reset()
    node.forward(prediction[4:], target[4:])
    assert node.compute() == pytest.approx(_expected(prediction[4:], target[4:]), rel=1e-5)


def test_a_pass_of_one_frame_has_no_r2() -> None:
    prediction, target = _frames(1)
    node = RegressionMetrics()

    _run(node, prediction, target, (1,))

    values = node.compute()
    assert math.isnan(values["r2"])
    assert math.isfinite(values["rmse"])
    assert math.isfinite(values["mae"])


def test_a_run_with_several_processes_is_refused(monkeypatch) -> None:
    """A process without frames would not join the gather the others wait in."""
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    with pytest.raises(RuntimeError, match=r"score: RegressionMetrics .*one process.*2 processes"):
        RegressionMetrics(name="score").forward(*_frames(2))


def test_nothing_is_pooled_before_the_first_batch() -> None:
    node = RegressionMetrics()

    assert node.pooled_metrics() == {}
    assert all(math.isnan(value) for value in node.compute().values())


def test_a_target_far_from_zero_keeps_its_digits() -> None:
    """Yields near 8000 that vary by 1: sums of squares in float32 would lose the variance."""
    prediction, target = _frames(40, targets=1)
    prediction, target = prediction + 8000.0, target + 8000.0
    node = RegressionMetrics()

    _run(node, prediction, target, (8,) * 5)

    assert node.compute()["r2"] == pytest.approx(_expected(prediction, target)["r2"], abs=1e-3)


@pytest.mark.parametrize(("error", "expected"), [(0.0, 1.0), (0.5, 0.0)])
def test_a_constant_target_scores_as_in_scikit_learn(error, expected) -> None:
    target = torch.full((6, 1), 0.1)
    prediction = target[:, None, None, :] + error
    node = RegressionMetrics()

    _run(node, prediction, target, (6,))

    assert node.compute()["r2"] == expected
    assert r2_score(target.numpy(), prediction[:, 0, 0].numpy()) == expected


def _masked(count: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Frames whose left half counts; the right half is NaN, as a masked reference leaves it."""
    prediction, target = _frames(count)
    mask = torch.zeros(count, 3, 4, dtype=torch.int32)
    mask[:, :, :2] = 7
    kept = prediction[:, :, :2]
    prediction = prediction.clone()
    prediction[:, :, 2:] = float("nan")
    return prediction, target, mask, kept


def test_the_mask_limits_the_frame_mean() -> None:
    prediction, target, mask, kept = _masked(6)
    node = RegressionMetrics()

    _run(node, prediction, target, (4, 2), pixel_mask=mask)

    assert node.compute() == pytest.approx(_expected(kept, target), rel=1e-5)


@pytest.mark.parametrize("node", [RegressionMetrics(name="score"), RegressionMSELoss(name="score")])
def test_a_frame_without_a_mask_pixel_is_an_error(node) -> None:
    prediction, target, mask, _ = _masked(4)
    mask[2] = 0

    with pytest.raises(ValueError, match=r"score: .*'pixel_mask'.*\[2\]"):
        node.forward(prediction, target, pixel_mask=mask)


@pytest.mark.parametrize("node", [RegressionMetrics(name="score"), RegressionMSELoss(name="score")])
@pytest.mark.parametrize("shape", [(4, 1, 1), (1, 3, 4), (4, 3, 1), (4, 6, 8)])
def test_a_mask_of_another_size_is_an_error(node, shape) -> None:
    """[4, 1, 1] would broadcast over the map and divide its sum by one pixel."""
    prediction, target = _frames(4)

    with pytest.raises(ValueError, match=r"score: 'pixel_mask' .*\[4, 3, 4\]"):
        node.forward(prediction, target, pixel_mask=torch.ones(shape, dtype=torch.int32))


@pytest.mark.parametrize("node", [RegressionMetrics(name="score"), RegressionMSELoss(name="score")])
def test_a_half_precision_map_does_not_overflow(node) -> None:
    """A masked sum of 128 x 128 pixels near 12 is past the largest float16."""
    prediction = torch.full((2, 128, 128, 1), 12.0, dtype=torch.float16)
    target, mask = torch.full((2, 1), 11.0), torch.ones(2, 128, 128, dtype=torch.int32)

    out = node.forward(prediction, target, pixel_mask=mask)

    value = out["loss"] if "loss" in out else {m.name: m.value for m in out["metrics"]}["rmse"]
    assert float(value) == pytest.approx(1.0)


@pytest.mark.parametrize("node", [RegressionMetrics(name="score"), RegressionMSELoss(name="score")])
def test_another_number_of_targets_is_an_error(node) -> None:
    """[B, 1] against [B, 2] would broadcast and score the one prediction twice."""
    prediction, target = _frames(4)

    with pytest.raises(ValueError, match=r"score: .*1.*2"):
        node.forward(prediction[..., :1], target)


def test_target_names_must_match_the_targets() -> None:
    prediction, target = _frames(4)

    with pytest.raises(ValueError, match="target_names"):
        RegressionMetrics(target_names=["protein"]).forward(prediction, target)


@pytest.mark.parametrize("names", ["protein", {"a", "b"}, {"a": 1}, [], ["a", "a"], ["a", ""], [1]])
def test_target_names_are_a_list_of_distinct_names(names) -> None:
    with pytest.raises(ValueError, match="target_names"):
        RegressionMetrics(target_names=names)


@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_the_loss_compares_frame_means(reduction) -> None:
    prediction, target = _frames(5)

    loss = RegressionMSELoss(weight=0.5, reduction=reduction).forward(prediction, target)["loss"]

    error = (prediction.mean(dim=(1, 2)) - target).numpy() ** 2
    assert loss.shape == ()
    assert float(loss) == pytest.approx(0.5 * getattr(np, reduction)(error), rel=1e-5)


def test_the_loss_reaches_only_the_mask_pixels() -> None:
    prediction, target, mask, kept = _masked(4)
    prediction.requires_grad_()

    loss = RegressionMSELoss().forward(prediction, target, pixel_mask=mask)["loss"]
    loss.backward()

    expected = (kept.mean(dim=(1, 2)) - target).square().mean()
    torch.testing.assert_close(loss, expected)
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad[:, :, :2].abs().min() > 0
    assert not prediction.grad[:, :, 2:].any()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_the_loss_trains_when_prediction_and_target_are_16_bit(dtype) -> None:
    """Lightning's true half precision converts the batch as well as the model."""
    prediction, target = _frames(4)
    prediction = prediction.to(dtype).requires_grad_()

    loss = RegressionMSELoss().forward(prediction, target.to(dtype))["loss"]
    loss.backward()

    assert loss.dtype == torch.float32
    assert prediction.grad.dtype == dtype
    assert torch.isfinite(prediction.grad).all()


@pytest.mark.parametrize("reduction", ["none", "median"])
def test_the_loss_takes_only_reductions_that_give_one_value(reduction) -> None:
    with pytest.raises(ValueError, match="reduction"):
        RegressionMSELoss(reduction=reduction)
