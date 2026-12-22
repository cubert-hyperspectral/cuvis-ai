"""DatasetPCA: one PCA over the training split, against scikit-learn."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.decomposition import PCA as SklearnPCA

from cuvis_ai.node.dimensionality_reduction import DatasetPCA
from tests.node.test_linear_fit import _spectra

pytestmark = pytest.mark.unit

CHANNELS = 20


def _frames(count: int = 12, seed: int = 0) -> torch.Tensor:
    """Frames of 3 x 4 pixels with spectra near 0.4 to 2, noise well below the signal."""
    x, _ = _spectra(count * 12, CHANNELS, 1, noise=1e-2, seed=seed)
    return torch.from_numpy(x.astype(np.float32)).reshape(count, 3, 4, CHANNELS)


def _batches(cube: torch.Tensor, size: int = 5, **extra: torch.Tensor) -> list[dict]:
    ports = {"cube": cube, **extra}
    return [{k: v[i : i + size] for k, v in ports.items()} for i in range(0, len(cube), size)]


def _reference(cube: torch.Tensor, count: int) -> tuple[SklearnPCA, np.ndarray]:
    """scikit-learn's PCA on all pixels, and its components with the sign rule of the node."""
    pca = SklearnPCA(count, svd_solver="full").fit(cube.double().reshape(-1, CHANNELS).numpy())
    peak = np.abs(pca.components_).argmax(axis=1)
    return pca, np.sign(pca.components_[np.arange(count), peak])


def test_the_scores_match_scikit_learn_on_all_pixels() -> None:
    cube, new = _frames(), _frames(2, seed=1)
    node = DatasetPCA(CHANNELS, n_components=4)

    node.statistical_initialization(iter(_batches(cube)))
    out = node.forward(new)

    pca, sign = _reference(cube, 4)
    expected = pca.transform(new.double().reshape(-1, CHANNELS).numpy()) * sign
    assert out["cube"].shape == (2, 3, 4, 4)
    assert out["cube"].dtype == torch.float32
    np.testing.assert_allclose(out["cube"].reshape(-1, 4).numpy(), expected, atol=2e-5)
    np.testing.assert_allclose(
        out["explained_variance_ratio"].numpy(), pca.explained_variance_ratio_, rtol=1e-4
    )


def test_the_fit_does_not_depend_on_the_batches() -> None:
    cube, nodes = _frames(), []
    for size in (1, 5, 12):
        node = DatasetPCA(CHANNELS, n_components=3)
        node.statistical_initialization(iter(_batches(cube, size)))
        nodes.append(node.forward(cube)["cube"])

    torch.testing.assert_close(nodes[0], nodes[1], atol=1e-5, rtol=0)
    torch.testing.assert_close(nodes[0], nodes[2], atol=1e-5, rtol=0)


def test_the_largest_entry_of_every_component_is_positive() -> None:
    """Mirrored spectra have the same components up to their sign, and the rule fixes that."""
    node, mirrored = DatasetPCA(CHANNELS, 5), DatasetPCA(CHANNELS, 5)
    node.statistical_initialization(iter(_batches(_frames())))
    mirrored.statistical_initialization(iter(_batches(-_frames())))

    peak = node._components.gather(1, node._components.abs().argmax(dim=1, keepdim=True))
    assert (peak > 0).all()
    torch.testing.assert_close(node._components, mirrored._components, atol=1e-5, rtol=0)


def test_excluded_folds_stay_out_of_the_fit() -> None:
    cube = _frames()
    fold = torch.arange(12, dtype=torch.int32) % 4
    cube[fold == 2] *= 5.0
    node, reference = DatasetPCA(CHANNELS, 3, exclude_folds=[2, 3]), DatasetPCA(CHANNELS, 3)

    # In batches of one frame, so some batches hold only excluded frames.
    node.statistical_initialization(iter(_batches(cube, 1, fold=fold)))
    reference.statistical_initialization(iter(_batches(cube[fold < 2])))

    torch.testing.assert_close(node.state_dict(), reference.state_dict(), atol=1e-5, rtol=1e-5)


def test_the_ratio_is_the_share_of_the_total_variance() -> None:
    """Small reflectances: a constant added to the total would lower the ratio."""
    cube = 1e-3 * _frames()
    node = DatasetPCA(CHANNELS, CHANNELS)

    node.statistical_initialization(iter(_batches(cube)))

    ratio = node.forward(cube)["explained_variance_ratio"]
    assert float(ratio.sum()) == pytest.approx(1.0, abs=1e-5)


def test_constant_spectra_explain_nothing() -> None:
    cube = torch.full((2, 2, 2, CHANNELS), 0.25)
    node = DatasetPCA(CHANNELS, 2)

    node.statistical_initialization(iter(_batches(cube)))

    out = node.forward(cube)
    assert not out["cube"].any()
    assert not out["explained_variance_ratio"].any()


@pytest.mark.parametrize(
    ("batches", "message"),
    [
        ([], "at least 2 pixels"),
        ([{"cube": torch.rand(1, 1, 1, CHANNELS)}], "at least 2 pixels"),
        ([{"cube": torch.full((1, 2, 2, CHANNELS), float("nan"))}], "'cube'.*not finite"),
        ([{"cube": torch.rand(1, 2, 2, 7)}], "input_channels=20.* 7"),
    ],
)
def test_data_that_gives_no_fit_leaves_the_node_unfitted(batches, message) -> None:
    node = DatasetPCA(CHANNELS, 2, name="pca")
    node.statistical_initialization(iter(_batches(_frames())))

    with pytest.raises((RuntimeError, ValueError), match=f"pca: .*{message}"):
        node.statistical_initialization(iter(batches))

    with pytest.raises(RuntimeError, match="statistical_initialization"):
        node.forward(_frames(1))


@pytest.mark.parametrize("channels", [1, CHANNELS - 1])
def test_a_cube_with_other_channels_is_refused(channels) -> None:
    node = DatasetPCA(CHANNELS, 2, name="pca")
    node.statistical_initialization(iter(_batches(_frames())))

    with pytest.raises(ValueError, match=rf"pca: input_channels={CHANNELS}.* {channels}"):
        node.forward(torch.rand(1, 2, 2, channels))


def test_the_component_scores_are_float32_whatever_the_default() -> None:
    torch.set_default_dtype(torch.float64)
    try:
        node = DatasetPCA(CHANNELS, 2)
    finally:
        torch.set_default_dtype(torch.float32)
    node.statistical_initialization(iter(_batches(_frames())))

    out = node.forward(_frames(1))
    assert {value.dtype for value in out.values()} == {torch.float32}


def test_exclude_folds_needs_the_fold_port() -> None:
    with pytest.raises(RuntimeError, match="'fold'"):
        DatasetPCA(CHANNELS, 2, exclude_folds=[1]).statistical_initialization(
            iter(_batches(_frames()))
        )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"input_channels": 0, "n_components": 1}, "input_channels"),
        ({"input_channels": 4, "n_components": 0}, "n_components"),
        ({"input_channels": 4, "n_components": 5}, "n_components=5"),
        ({"input_channels": 4, "n_components": 2, "exclude_folds": []}, "exclude_folds"),
        ({"input_channels": 4, "n_components": 2, "exclude_folds": 3}, "exclude_folds"),
        ({"input_channels": 4, "n_components": 2, "exclude_folds": [2**31]}, "exclude_folds"),
    ],
)
def test_values_that_cannot_work_are_refused_when_built(arguments, message) -> None:
    with pytest.raises(ValueError, match=message):
        DatasetPCA(**arguments)


def test_it_survives_a_save_traces_and_ignores_16_bit_precision() -> None:
    cube = _frames(1)
    node = DatasetPCA(CHANNELS, 3, exclude_folds=[7])
    node.statistical_initialization(
        iter(_batches(_frames(), fold=torch.zeros(12, dtype=torch.int32)))
    )
    expected = node.forward(cube)["cube"]

    copy = DatasetPCA(**node.hparams)
    copy.load_state_dict(node.state_dict())
    program = torch.export.export(copy.eval(), (), {"cube": cube})
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = copy.forward(cube)["cube"]

    assert torch.equal(copy.forward(cube)["cube"], expected)
    torch.testing.assert_close(program.module()(cube=cube)["cube"], expected)
    assert torch.equal(mixed, expected)
    assert torch.equal(copy.half().forward(cube)["cube"], expected)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_fit_on_the_gpu_projects_as_one_on_the_cpu() -> None:
    cube, fold = _frames(), torch.arange(12, dtype=torch.int32) % 3
    scores = []
    for device in ("cpu", "cuda"):
        node = DatasetPCA(CHANNELS, 3, exclude_folds=[1]).to(device)
        node.statistical_initialization(iter(_batches(cube.to(device), fold=fold.to(device))))
        scores.append(node.forward(cube.to(device))["cube"].cpu())

    torch.testing.assert_close(scores[0], scores[1], atol=1e-5, rtol=0)
