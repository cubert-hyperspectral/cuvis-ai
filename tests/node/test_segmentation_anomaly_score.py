"""SegmentationAnomalyScore: segmentation logits to a foreground score map and frame scores."""

from __future__ import annotations

import pytest
import torch
from cuvis_ai_schemas.enums import ExecutionStage, NodeCategory, NodeTag

from cuvis_ai.node.conversion import SegmentationAnomalyScore

pytestmark = pytest.mark.unit

B, H, W, K = 2, 16, 12, 2


def _hot_pixels(count: int, h: int = H, w: int = W) -> torch.Tensor:
    """Two-class logits [1, h, w, 2]: ``count`` foreground pixels (probability ~1), rest ~0."""
    logits = torch.zeros(1, h, w, 2)
    logits[..., 0] = 20.0
    logits.view(-1, 2)[:count] = torch.tensor([0.0, 20.0])  # the first ``count`` pixels, row-major
    return logits


def test_contract_and_stages() -> None:
    assert set(SegmentationAnomalyScore.INPUT_SPECS) == {"logits", "targets"}
    assert SegmentationAnomalyScore.INPUT_SPECS["targets"].optional is True
    assert set(SegmentationAnomalyScore.OUTPUT_SPECS) == {
        "scores",
        "anomaly_score",
        "targets_bool",
        "valid",
    }
    assert SegmentationAnomalyScore.OUTPUT_SPECS["valid"].optional is True
    assert SegmentationAnomalyScore.get_category() == NodeCategory.TRANSFORM
    assert NodeTag.ONNX in SegmentationAnomalyScore.get_tags()
    expected = {ExecutionStage.VAL, ExecutionStage.TEST, ExecutionStage.INFERENCE}
    assert SegmentationAnomalyScore.EXECUTION_STAGES == expected
    assert SegmentationAnomalyScore().execution_stages == expected


@pytest.mark.parametrize(
    ("output", "metrics_input"),
    [("scores", "logits"), ("targets_bool", "targets"), ("valid", "valid")],
)
def test_the_outputs_connect_to_anomaly_detection_metrics(output: str, metrics_input: str) -> None:
    """The ports the docs tell a segmentation pipeline to wire into AnomalyDetectionMetrics."""
    from cuvis_ai.node.metrics import AnomalyDetectionMetrics

    score, metrics = SegmentationAnomalyScore(), AnomalyDetectionMetrics()
    spec = SegmentationAnomalyScore.OUTPUT_SPECS[output]
    ok, message = spec.is_compatible_with(
        AnomalyDetectionMetrics.INPUT_SPECS[metrics_input], score, metrics
    )
    assert ok, message


def test_port_contract_without_targets() -> None:
    node = SegmentationAnomalyScore()
    out = node.forward(logits=torch.randn(B, H, W, K))
    assert set(out) == {"scores", "anomaly_score"}  # no mask connected
    for port in ("scores", "anomaly_score"):
        spec = node.OUTPUT_SPECS[port]
        assert out[port].dtype == spec.dtype
        assert out[port].dim() == len(spec.shape)
    assert out["scores"].shape == (B, H, W, 1)
    assert out["anomaly_score"].shape == (B,)


def test_scores_stay_at_or_below_one() -> None:
    """A float32 sum of the softmax can round above 1, and an AUROC reads a batch that holds a
    value above 1 as logits and puts the whole batch through a sigmoid. These logits sum to
    1.0000001 on CPU; the random sweep covers other roundings."""
    one_pixel = torch.tensor([-40.0, 0.75275886, 0.4047578, 0.17846599])
    sweep = torch.randn(1, 500, 500, 4, generator=torch.Generator().manual_seed(0)) * 3
    for logits in (one_pixel.expand(1, 16, 16, 4).contiguous(), sweep):
        out = SegmentationAnomalyScore().forward(logits=logits)
        assert out["scores"].max().item() <= 1.0
        assert out["anomaly_score"].max().item() <= 1.0


def test_targets_give_a_bool_foreground_mask() -> None:
    targets = torch.randint(0, 4, (B, H, W), dtype=torch.int32)
    out = SegmentationAnomalyScore().forward(logits=torch.randn(B, H, W, K), targets=targets)
    assert out["targets_bool"].dtype == torch.bool
    assert out["targets_bool"].shape == (B, H, W, 1)
    assert torch.equal(out["targets_bool"][..., 0], targets >= 1)
    # no target id is the default void label, so every pixel is valid
    assert out["valid"].dtype == torch.bool and out["valid"].shape == (B, H, W, 1)
    assert bool(out["valid"].all())


def test_void_pixels_are_no_foreground_and_not_valid() -> None:
    """The scores stay a function of the logits: a deployed model sees no targets, and a
    threshold calibrated on val has to see the score it meets at inference."""
    logits = torch.randn(B, H, W, K)
    targets = torch.randint(0, 4, (B, H, W), dtype=torch.int32)
    targets[:, :2] = 255  # a void border
    plain = SegmentationAnomalyScore().forward(logits=logits)
    out = SegmentationAnomalyScore(ignore_index=255).forward(logits=logits, targets=targets)

    valid = targets != 255
    assert torch.equal(out["valid"][..., 0], valid)
    assert torch.equal(out["targets_bool"][..., 0], (targets >= 1) & valid)
    assert torch.equal(out["scores"], plain["scores"])
    assert torch.equal(out["anomaly_score"], plain["anomaly_score"])


def test_ignore_index_1_folds_every_object_id_into_the_void_label() -> None:
    """The rule of OHEMCrossEntropyLoss on two-class logits: the ids above 1 fold into 1 first."""
    targets = torch.tensor([[[0, 1, 2, 7]]], dtype=torch.int32)
    out = SegmentationAnomalyScore(ignore_index=1).forward(
        logits=torch.randn(1, 1, 4, K), targets=targets
    )
    assert out["valid"][..., 0].tolist() == [[[True, False, False, False]]]
    assert not bool(out["targets_bool"].any())


@pytest.mark.parametrize("ignore_index", [255, -100])
def test_a_negative_id_other_than_the_void_label_raises(ignore_index: int) -> None:
    """A stray -1 counted as background before; now the node names the ids."""
    targets = torch.zeros(1, 4, 4, dtype=torch.int32)
    targets[0, 0, :2] = torch.tensor([-1, 255])
    with pytest.raises(ValueError, match="target ids span -1 to"):
        SegmentationAnomalyScore(ignore_index=ignore_index).forward(
            logits=torch.randn(1, 4, 4, K), targets=targets
        )


@pytest.mark.parametrize("k", [2, 4])
def test_scores_are_the_softmax_mass_of_the_object_classes(k: int) -> None:
    torch.manual_seed(k)
    logits = torch.randn(3, 7, 4, k)
    out = SegmentationAnomalyScore().forward(logits)
    background = torch.softmax(logits, dim=-1)[..., 0]
    assert torch.allclose(out["scores"][..., 0], 1.0 - background, atol=1e-6)


def test_k1_binary_logits_score_with_sigmoid() -> None:
    # A softmax over one channel is always 1 and the [..., 1:] slice empty: silent zeros.
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 5, 1)
    out = SegmentationAnomalyScore(top_frac=0.5).forward(logits)
    assert torch.allclose(out["scores"], torch.sigmoid(logits))
    expected = torch.sort(torch.sigmoid(logits).reshape(2, -1), dim=1).values[:, 15:].mean(dim=1)
    assert torch.allclose(out["anomaly_score"], expected)


def test_frame_score_follows_the_foreground_probability() -> None:
    hot = SegmentationAnomalyScore().forward(_hot_pixels(H * W))["anomaly_score"]
    cold = SegmentationAnomalyScore().forward(_hot_pixels(0))["anomaly_score"]
    assert torch.allclose(hot, torch.ones(1), atol=1e-6)
    assert torch.allclose(cold, torch.zeros(1), atol=1e-6)


@pytest.mark.parametrize(
    ("top_frac", "expected"),
    [
        (1 / (H * W), 1.0),  # the one hottest pixel
        (10 / (H * W), 1.0),  # exactly the 10 hot pixels
        (20 / (H * W), 0.5),  # 10 hot and 10 cold pixels
        (1.0, 10 / (H * W)),  # every pixel
    ],
)
def test_top_frac_averages_an_exact_pixel_count(top_frac: float, expected: float) -> None:
    out = SegmentationAnomalyScore(top_frac=top_frac).forward(_hot_pixels(10))
    assert out["anomaly_score"].item() == pytest.approx(expected, abs=1e-6)


def test_the_deployed_frame_size_keeps_400_pixels() -> None:
    """987 x 405 at the default 0.001: the mean of exactly the 400 hottest pixels."""
    h, w = 987, 405
    out = SegmentationAnomalyScore().forward(_hot_pixels(400, h, w))
    assert out["anomaly_score"].item() == pytest.approx(1.0, abs=1e-6)
    out = SegmentationAnomalyScore().forward(_hot_pixels(399, h, w))
    assert out["anomaly_score"].item() == pytest.approx(399 / 400, abs=1e-6)


@pytest.mark.parametrize("top_frac", [0.0, -0.1, 1.5, float("nan"), True])
def test_top_frac_outside_the_open_unit_interval_raises(top_frac: float) -> None:
    """A boolean is refused too: ``true`` in a YAML would read as 1.0."""
    with pytest.raises(ValueError, match="top_frac must be in"):
        SegmentationAnomalyScore(top_frac=top_frac)


@pytest.mark.parametrize("k", [1, 3])
def test_export_reproduces_forward(k: int) -> None:
    """torch.export traces forward at fixed shapes and reproduces it on a second example.

    K=1 takes the sigmoid branch, K>=2 the softmax branch.
    """

    class _Probe(torch.nn.Module):
        def __init__(self, node: SegmentationAnomalyScore) -> None:
            super().__init__()
            self.node = node

        def forward(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.node.forward(logits)
            return out["scores"], out["anomaly_score"]

    probe = _Probe(SegmentationAnomalyScore(top_frac=0.05)).eval()
    torch.manual_seed(0)
    first, second = torch.randn(B, H, W, k), torch.randn(B, H, W, k)
    program = torch.export.export(probe, (first,))
    for got, want in zip(program.module()(second), probe(second), strict=True):
        assert torch.allclose(got, want, atol=1e-6)


@pytest.mark.parametrize("k", [1, 3])
def test_export_with_targets_reproduces_forward(k: int) -> None:
    """With targets connected the trace holds the void mask too; the id check reads values out
    of the tensor, so it stays out of the trace."""
    names = ("scores", "anomaly_score", "targets_bool", "valid")

    class _Probe(torch.nn.Module):
        def __init__(self, node: SegmentationAnomalyScore) -> None:
            super().__init__()
            self.node = node

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, ...]:
            out = self.node.forward(logits, targets)
            return tuple(out[name] for name in names)

    probe = _Probe(SegmentationAnomalyScore(top_frac=0.05, ignore_index=255)).eval()
    torch.manual_seed(0)
    ids = torch.tensor([0, 1, 2, 255], dtype=torch.int32)
    first = (torch.randn(B, H, W, k), ids[torch.randint(0, 4, (B, H, W))])
    second = (torch.randn(B, H, W, k), ids[torch.randint(0, 4, (B, H, W))])
    program = torch.export.export(probe, first)
    got, want = program.module()(*second), probe(*second)
    assert want[3].logical_not().any()  # the second example holds void pixels
    for name, g, w in zip(names, got, want, strict=True):
        assert g.dtype == w.dtype, name
        assert torch.allclose(g.float(), w.float(), atol=1e-6), name


def test_reload_keeps_the_hparams(tmp_path) -> None:
    from cuvis_ai_core.pipeline.factory import PipelineBuilder

    config = {
        "metadata": {"name": "score_reload"},
        "nodes": [
            {
                "name": "score",
                "class_name": "cuvis_ai.node.conversion.SegmentationAnomalyScore",
                "hparams": {"top_frac": 0.01, "ignore_index": 255},
            }
        ],
        "connections": [],
    }
    yaml_path = tmp_path / "score.yaml"
    PipelineBuilder().build_from_config(config).save_to_file(yaml_path, save_weights=False)
    (loaded,) = PipelineBuilder().build_from_config(yaml_path).nodes
    assert isinstance(loaded, SegmentationAnomalyScore)
    assert loaded.top_frac == 0.01 and loaded.ignore_index == 255
