"""A PLS pipeline from the raw cube to the metrics: fitted by the trainer, evaluated, reloaded."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from cuvis_ai_schemas.enums import ExecutionStage
from torch.utils.data import DataLoader, Dataset

from cuvis_ai.node.dimensionality_reduction import DatasetPCA
from cuvis_ai.node.metrics import RegressionMetrics
from cuvis_ai.node.pretreatments import Logarithm, SavitzkyGolay, SpectralBinning
from cuvis_ai.node.regression import PLSRegression, RidgeRegression
from cuvis_ai_core.data.datamodule import BaseCuvisAIDataModule
from cuvis_ai_core.pipeline.pipeline import CuvisPipeline
from cuvis_ai_core.training.evaluation import default_metric_nodes, evaluate_split
from cuvis_ai_core.training.trainers import StatisticalTrainer

pytestmark = pytest.mark.integration

CHANNELS = 61
DEVICES = pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
            ],
        ),
    ],
)


class _Samples(Dataset):
    """Reflectance frames of 4 x 5 pixels whose absorbance grows with the reference value.

    A second band varies on its own, every frame has its own brightness, and the lower half is
    background that the fit mask leaves out.
    """

    def __init__(self, count: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        axis = np.linspace(0.0, 1.0, CHANNELS)
        value = rng.uniform(5.0, 15.0, count)
        nuisance = rng.uniform(0.0, 1.0, count)
        absorbance = 0.03 * value[:, None] * np.exp(-(((axis - 0.4) / 0.08) ** 2))
        absorbance += 0.3 * nuisance[:, None] * np.exp(-(((axis - 0.55) / 0.15) ** 2))
        cube = np.repeat(10.0**-absorbance, 20, axis=0).reshape(count, 4, 5, CHANNELS)
        cube *= rng.uniform(0.7, 1.3, (count, 1, 1, 1))
        cube += 1e-3 * rng.standard_normal(cube.shape)
        cube[:, 2:] = rng.uniform(0.1, 1.0, (count, 2, 5, CHANNELS))
        self.cube = cube.astype(np.float32)
        self.target = value.astype(np.float32)[:, None]
        self.mask = np.zeros((count, 4, 5), dtype=np.int32)
        self.mask[:, :2] = 1
        self.fold = (np.arange(count) % 5).astype(np.int32)

    def __len__(self) -> int:
        return len(self.cube)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "cube": self.cube[index],
            "target": self.target[index],
            "fold": self.fold[index],
            "fit_mask": self.mask[index],
            "pixel_mask": self.mask[index],
        }


class _Data(BaseCuvisAIDataModule):
    def __init__(self) -> None:
        super().__init__()
        self.train, self.test = _Samples(60, seed=0), _Samples(21, seed=1)

    def prepare_data(self) -> None:
        pass

    def setup(self, stage: str | None = None) -> None:
        pass

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.train, batch_size=7)

    def test_dataloader(self) -> DataLoader:
        # The last batch holds one frame.
        return DataLoader(self.test, batch_size=4)


def _pipeline(model: PLSRegression | RidgeRegression) -> CuvisPipeline:
    binning = SpectralBinning(bin_size=2, name="binning")
    log = Logarithm(name="log")
    smooth = SavitzkyGolay(window_length=7, deriv=1, mode="interp", name="smooth")
    score = RegressionMetrics(name="score")
    pipeline = CuvisPipeline("regression")
    pipeline.connect(
        (binning.outputs.cube, log.inputs.cube),
        (log.outputs.cube, smooth.inputs.cube),
        (smooth.outputs.cube, model.inputs.cube),
        (model.outputs.prediction, score.inputs.prediction),
    )
    return pipeline


def _evaluate(pipeline: CuvisPipeline, data: _Data) -> dict[str, float]:
    return evaluate_split(
        pipeline,
        data.test_dataloader(),
        stage=ExecutionStage.TEST,
        metric_nodes=default_metric_nodes(pipeline),
    ).metrics


@DEVICES
@pytest.mark.parametrize(
    "model",
    [
        lambda: PLSRegression(31, max_components=8, holdout_folds="each", name="model"),
        lambda: RidgeRegression(31, alphas=[1e-4, 1e-2, 1.0], holdout_folds=[0], name="model"),
    ],
    ids=["pls", "ridge"],
)
def test_fit_evaluate_save_and_reload(model, device, tmp_path) -> None:
    data = _Data()
    pipeline = _pipeline(model()).to(device)

    StatisticalTrainer(pipeline=pipeline, datamodule=data).fit()
    metrics = _evaluate(pipeline, data)

    assert metrics["score/r2"] > 0.98
    assert set(metrics) == {"score/rmse", "score/r2", "score/mae"}

    path = tmp_path / "regression.yaml"
    pipeline.save_to_file(str(path))
    reloaded = CuvisPipeline.load_pipeline(
        path, weights_path=path.with_suffix(".pt"), device=device
    )
    assert _evaluate(reloaded, data) == metrics


@pytest.mark.parametrize("node_class", [PLSRegression, RidgeRegression, DatasetPCA])
def test_a_channel_count_that_does_not_match_is_refused_when_connected(node_class) -> None:
    arguments = {"n_components": 2} if node_class is DatasetPCA else {}
    pca = DatasetPCA(CHANNELS, n_components=4, name="pca")
    pipeline = CuvisPipeline("mismatch")

    with pytest.raises(Exception, match="(?i)shape|dimension|incompatible"):
        pipeline.connect((pca.outputs.cube, node_class(5, name="next", **arguments).inputs.cube))
    pipeline.connect((pca.outputs.cube, node_class(4, name="next", **arguments).inputs.cube))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("node_class", [PLSRegression, RidgeRegression])
def test_a_fit_on_the_gpu_predicts_as_one_on_the_cpu(node_class) -> None:
    arguments = (
        {"max_components": 8} if node_class is PLSRegression else {"alphas": [1e-3, 1e-1, 10.0]}
    )
    batches = list(DataLoader(_Samples(60, seed=0), batch_size=7))
    predictions = []
    for device in ("cpu", "cuda"):
        node = node_class(CHANNELS, holdout_folds="each", **arguments).to(device)
        moved = [{key: value.to(device) for key, value in batch.items()} for batch in batches]
        node.statistical_initialization(iter(moved))
        predictions.append(node.forward(moved[0]["cube"])["prediction"].cpu())

    torch.testing.assert_close(predictions[0], predictions[1], atol=1e-3, rtol=0)
