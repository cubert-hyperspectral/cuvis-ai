"""RegressionMetrics through ``evaluate_split`` and ``GradientTrainer``: both log pooled values.

Integration tests: they build a ``CuvisPipeline`` and run a Lightning trainer. The frames and
the scikit-learn reference come from ``tests/node/test_regression_metrics.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from cuvis_ai_schemas.enums import ExecutionStage, NodeCategory, NodeTag
from cuvis_ai_schemas.pipeline import PortSpec

from cuvis_ai.node.losses import RegressionMSELoss
from cuvis_ai.node.metrics import RegressionMetrics
from cuvis_ai_core.node.node import Node
from tests.node.test_regression_metrics import NAMES, _expected, _frames

pytestmark = pytest.mark.integration


class _Offset(Node):
    """Adds one trainable value per target; untrained, the map passes through unchanged."""

    _category = NodeCategory.MODEL
    _tags = frozenset({NodeTag.REGRESSION, NodeTag.TORCH})

    INPUT_SPECS = {"map": PortSpec(dtype=torch.float32, shape=(-1, -1, -1, -1), description="Map")}
    OUTPUT_SPECS = {
        "prediction": PortSpec(dtype=torch.float32, shape=(-1, -1, -1, -1), description="Map")
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.offset = torch.nn.Parameter(torch.zeros(2))

    def forward(self, map: torch.Tensor, **_: object) -> dict[str, torch.Tensor]:
        return {"prediction": map + self.offset}


def _pipeline():
    from cuvis_ai_core.pipeline.pipeline import CuvisPipeline

    model = _Offset(name="model")
    score = RegressionMetrics(name="score", target_names=NAMES)
    loss = RegressionMSELoss(name="loss")
    pipe = CuvisPipeline("regression")
    pipe.connect(
        (model.outputs.prediction, score.inputs.prediction),
        (model.outputs.prediction, loss.inputs.prediction),
    )
    return pipe, score, loss


def _batches(prediction, target, sizes) -> list[dict[str, torch.Tensor]]:
    parts = zip(prediction.split(sizes), target.split(sizes), strict=True)
    return [{"map": p, "target": t} for p, t in parts]


def _trainer(pipe, score, loss, batches, root: Path, **config):
    from cuvis_ai_schemas.training import TrainingConfig
    from pytorch_lightning import LightningDataModule
    from torch.utils.data import DataLoader

    from cuvis_ai_core.training.trainers import GradientTrainer

    class _Data(LightningDataModule):
        def train_dataloader(self) -> DataLoader:
            return DataLoader(batches, batch_size=None)

        val_dataloader = test_dataloader = train_dataloader

    return GradientTrainer(
        pipeline=pipe,
        datamodule=_Data(),
        loss_nodes=[loss],
        metric_nodes=[score],
        training_config=TrainingConfig(
            accelerator="cpu",
            devices=1,
            default_root_dir=str(root),
            enable_progress_bar=False,
            **config,
        ),
    )


@pytest.mark.parametrize("sizes", [[4, 4, 1], [1] * 9])
def test_evaluate_split_finds_the_node_and_reports_the_pooled_values(sizes) -> None:
    from cuvis_ai_core.training.evaluation import default_metric_nodes, evaluate_split

    prediction, target = _frames(9)
    pipe, score, _ = _pipeline()
    assert default_metric_nodes(pipe) == [score]

    for _pass in range(2):
        summary = evaluate_split(
            pipe,
            _batches(prediction, target, sizes),
            stage=ExecutionStage.TEST,
            metric_nodes=default_metric_nodes(pipe),
        )

    expected = {f"score/{k}": v for k, v in _expected(prediction, target, NAMES).items()}
    assert summary.metrics == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("batch_mask", [0, 1])
def test_the_mask_of_a_data_module_does_not_reach_the_nodes(batch_mask) -> None:
    """A batch key fills every port of its name. cu3s batches always hold a ``mask``: class
    labels, or zeros for a recording without a labels file."""
    from cuvis_ai_schemas.execution import Context

    prediction, target = _frames(9)
    pipe, _, _ = _pipeline()
    labels = torch.zeros(9, 3, 4, dtype=torch.int32)
    labels[:, 0, 0] = batch_mask

    out = pipe.forward(
        batch={"map": prediction, "target": target, "mask": labels},
        context=Context(stage=ExecutionStage.TEST),
    )

    values = {metric.name: metric.value for metric in out[("score", "metrics")]}
    assert values == pytest.approx(_expected(prediction, target, NAMES), rel=1e-5)
    error = (prediction.mean(dim=(1, 2)) - target).square().mean()
    assert float(out[("loss", "loss")]) == pytest.approx(float(error), rel=1e-5)


def test_the_trainer_logs_the_pooled_values(tmp_path) -> None:
    prediction, target = _frames(9)
    pipe, score, loss = _pipeline()

    trainer = _trainer(pipe, score, loss, _batches(prediction, target, [4, 4, 1]), tmp_path)
    (logged,) = trainer.test(ckpt_path=None)

    for name, value in _expected(prediction, target, NAMES).items():
        assert logged[f"score/{name}"] == pytest.approx(value, rel=1e-5), name


def test_the_loss_trains_a_regression_head(tmp_path) -> None:
    """The offset that the maps carry is learned."""
    from cuvis_ai_schemas.training import OptimizerConfig

    _, target = _frames(12)
    prediction = target[:, None, None, :].expand(-1, 3, 4, -1) - torch.tensor([1.5, -0.5])
    pipe, score, loss = _pipeline()
    pipe.unfreeze_nodes_by_name(["model"])

    trainer = _trainer(
        pipe,
        score,
        loss,
        _batches(prediction, target, [4, 4, 4]),
        tmp_path,
        max_epochs=60,
        optimizer=OptimizerConfig(name="adam", lr=0.1),
    )
    trainer.fit()

    model = next(node for node in pipe.nodes() if node.name == "model")
    torch.testing.assert_close(
        model.offset.detach().cpu(), torch.tensor([1.5, -0.5]), atol=1e-2, rtol=0
    )
