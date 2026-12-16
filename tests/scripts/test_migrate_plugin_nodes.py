"""migrate-plugin-nodes: class, hparam, connection and state rewrites, the reports, and that a
migrated pipeline builds from the built-ins and reproduces the former arithmetic."""

from __future__ import annotations

import importlib
import math
from pathlib import Path

import pytest
import torch
import yaml
from click.testing import CliRunner

from cuvis_ai.node.fusion import ScoreMapFusion
from cuvis_ai.node.normalization import PercentileNormalizer
from scripts.migrate_plugin_nodes import (
    PERCENTILE,
    RENAMED,
    SCORE_FUSION,
    SCORE_INTERSECTION,
    SCORE_MAP_FUSION,
    SCORE_RANGE,
    STRETCH,
    MigrationError,
    Report,
    main,
    migrate_doc,
    migrate_file,
)

pytestmark = pytest.mark.unit


def _doc() -> dict:
    """A pipeline with one node of every rewrite kind (the sources are plain built-ins)."""
    return {
        "plugins": ["patchcore", "steervit", "rfdetr_seg"],
        "nodes": [
            {"name": "src", "class_name": "cuvis_ai.node.data.CU3SDataNode", "hparams": {}},
            {
                "name": "sel",
                "class_name": "cuvis_ai.node.channel_selector.FixedWavelengthSelector",
                "hparams": {},
            },
            {
                "name": "stretch",
                "class_name": STRETCH,
                "hparams": {
                    "low": 2.0,
                    "high": 98.0,
                    "per_channel": False,
                    "quantize_levels": 255,
                    "eps": 1e-6,
                },
            },
            {
                "name": "norm",
                "class_name": SCORE_RANGE,
                "hparams": {
                    "n_channels": 1,
                    "low": 1.0,
                    "high": 99.0,
                    "floor": True,
                    "fit_subsample": 4,
                    "max_fit_values": 4000000,
                    "seed": 0,
                    "eps": 1e-9,
                    "invert": False,
                },
            },
            {
                "name": "fuse",
                "class_name": SCORE_FUSION,
                "hparams": {"mode": "mean", "weight": 0.5},
            },
            {"name": "tap", "class_name": SCORE_FUSION, "hparams": {"mode": "max", "weight": 0.5}},
            {"name": "inter", "class_name": SCORE_INTERSECTION, "hparams": {}},
            {
                "name": "gate",
                "class_name": "cuvis_ai_patchcore.node.gate.FrameScoreGate",
                "hparams": {"threshold": 1.0, "topk_frac": 0.001},
            },
            {
                "name": "pc",
                "class_name": "cuvis_ai_patchcore.node.patchcore.PatchCoreDetector",
                "hparams": {},
            },
            {
                "name": "persist",
                "class_name": "cuvis_ai_patchcore.node.temporal.MaskPersistence",
                "hparams": {"radius_px": 40},
            },
        ],
        "connections": [
            {"source": "src.outputs.cube", "target": "sel.inputs.cube"},
            {"source": "sel.outputs.rgb_image", "target": "stretch.inputs.data"},
            {"source": "pc.outputs.scores", "target": "norm.inputs.scores"},
            {"source": "norm.outputs.normalized", "target": "fuse.inputs.b"},
            {"source": "pc.outputs.scores", "target": "fuse.inputs.a"},
            {"source": "fuse.outputs.scores", "target": "tap.inputs.a"},
            {"source": "fuse.outputs.scores", "target": "tap.inputs.b"},
            {"source": "fuse.outputs.scores", "target": "inter.inputs.a"},
            {"source": "norm.outputs.normalized", "target": "inter.inputs.b"},
            {"source": "fuse.outputs.scores", "target": "gate.inputs.scores"},
        ],
    }


def _state() -> dict:
    return {
        "sel": {
            "running_min": torch.zeros(4),
            "running_max": torch.ones(4),
            "_norm_frame_count": torch.tensor(3),
        },
        "stretch": {},
        "norm": {"lo": torch.tensor([0.25]), "hi": torch.tensor([2.5])},
        "fuse": {},
        "pc": {"memory": torch.arange(6.0)},
    }


def _migrate():
    report = Report(yaml_path=Path("p.yaml"))
    doc, state = migrate_doc(_doc(), _state(), report)
    return doc, state, report, {n["name"]: n for n in doc["nodes"]}


# ----- classes and hparams ------------------------------------------------------------------


def test_renamed_classes_keep_their_hparams():
    _, _, report, nodes = _migrate()
    gate = nodes["gate"]
    assert gate["class_name"] == RENAMED["cuvis_ai_patchcore.node.gate.FrameScoreGate"]
    assert gate["hparams"] == {"threshold": 1.0, "topk_frac": 0.001}
    assert "gate" in report.renamed


@pytest.mark.parametrize(
    ("plugin_class", "notes"),
    [
        # the unet Dice clamped an id out of range, took only id 1 on a single logit and counted
        # a negative id as background
        ("cuvis_ai_unet.node.losses.DiceLoss", ("clamped", "negative id")),
        # the built-in losses refuse a single-logit head; the unet losses raised on the first
        # batch that held an object
        ("cuvis_ai_unet.node.losses.CrossEntropyLoss", ("single-logit", "IndexError", "CUDA")),
        ("cuvis_ai_unet.node.losses.OHEMCrossEntropyLoss", ("single-logit", "IndexError", "CUDA")),
        # the built-in metric refuses a single-logit head; the unet one scored all background,
        # and up to unet 0.5.0 it logged its foreground metrics per batch
        (
            "cuvis_ai_unet.node.seg_metrics.SegMetrics",
            ("single-logit", "every pixel as background", "per batch"),
        ),
        # the built-in score can average one pixel fewer at a top_frac other than 0.001
        ("cuvis_ai_unet.node.scoring.SegmentationAnomalyScore", ("recheck frame thresholds",)),
    ],
)
def test_unet_segmentation_nodes_become_the_builtins(plugin_class, notes):
    hparams = {"top_frac": 0.01} if plugin_class.endswith("Score") else {}
    doc = {
        "plugins": ["unet"],
        "nodes": [{"name": "n", "class_name": plugin_class, "hparams": dict(hparams)}],
        "connections": [],
    }
    report = Report(yaml_path=Path("p.yaml"))
    new_doc, _ = migrate_doc(doc, {}, report)
    (node,) = new_doc["nodes"]
    builtin = node["class_name"]
    assert builtin.startswith("cuvis_ai.node.")
    assert builtin.rsplit(".", 1)[1] == plugin_class.rsplit(".", 1)[1]
    assert node["hparams"] == hparams
    module, name = builtin.rsplit(".", 1)
    assert hasattr(importlib.import_module(module), name)
    assert len(report.notes) == 1
    for note in notes:
        assert note in report.notes[0]
    assert "logged zeros" not in report.notes[0]


def test_score_range_becomes_the_pooled_statistical_normalizer():
    _, _, _, nodes = _migrate()
    norm = nodes["norm"]
    assert norm["class_name"] == PERCENTILE
    assert norm["hparams"] == {
        "n_channels": 1,
        "norm_mode": "statistical",
        "statistical_fit": "pooled",
        "quantile_low": 0.01,
        "quantile_high": 0.99,
        "clamp": "floor",
        "eps": 1e-9,
        "fit_subsample": 4,
        "max_fit_values": 4000000,
        "seed": 0,
        "invert": False,
    }
    PercentileNormalizer(**norm["hparams"])  # valid hparams


def test_stretch_becomes_the_per_frame_normalizer_with_the_source_channels():
    _, _, report, nodes = _migrate()
    hp = nodes["stretch"]["hparams"]
    assert nodes["stretch"]["class_name"] == PERCENTILE
    assert hp["n_channels"] == 4  # from the selector's fitted bounds
    assert hp["norm_mode"] == "per_frame" and hp["per_frame_quantiles"] and hp["joint_channels"]
    assert (hp["quantile_low"], hp["quantile_high"], hp["quantize_levels"]) == (0.02, 0.98, 255)
    PercentileNormalizer(**hp)
    assert "4 channels" in report.rewritten["stretch"]


def test_fusion_nodes_become_score_map_fusion():
    _, _, _, nodes = _migrate()
    assert nodes["fuse"]["class_name"] == SCORE_MAP_FUSION
    assert nodes["fuse"]["hparams"] == {"mode": "mean"}
    assert nodes["inter"]["hparams"] == {"mode": "min"}


def test_classes_without_a_rewrite_stay_and_are_reported():
    _, _, report, nodes = _migrate()
    assert nodes["pc"]["class_name"].startswith("cuvis_ai_patchcore")
    assert nodes["persist"]["class_name"].startswith("cuvis_ai_patchcore")
    assert "MaskPersistence" in report.kept["persist"] and "PatchCoreDetector" in report.kept["pc"]


# ----- connections and plugins --------------------------------------------------------------


def test_connections_a_before_b_and_the_renamed_input():
    doc, _, report, _ = _migrate()
    targets = [(c["source"], c["target"]) for c in doc["connections"]]
    assert ("pc.outputs.scores", "norm.inputs.data") in targets
    fuse_in = [s for s, t in targets if t == "fuse.inputs.scores"]
    assert fuse_in == [
        "pc.outputs.scores",
        "norm.outputs.normalized",
    ]  # a first, though b was listed first
    assert [s for s, t in targets if t == "tap.inputs.scores"] == ["fuse.outputs.scores"]
    assert any("tap: a and b came from" in n for n in report.notes)
    assert not any(t.endswith((".inputs.a", ".inputs.b")) for _, t in targets)


def test_builtin_plugin_is_added():
    doc, _, _, _ = _migrate()
    assert doc["plugins"][0] == "cuvis_ai_builtin"


def test_plugins_without_remaining_classes_are_dropped(tmp_path):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    for name, classes in {
        "patchcore": ["cuvis_ai_patchcore.node.patchcore.PatchCoreDetector"],
        "steervit": ["cuvis_ai_steervit.node.stretch.JointPercentileStretch"],
    }.items():
        (plugins / f"{name}.yaml").write_text(
            yaml.safe_dump({"name": name, "capabilities": [{"class_name": c} for c in classes]})
        )
    src = tmp_path / "p.yaml"
    src.write_text(yaml.safe_dump(_doc()))
    report = migrate_file(src, tmp_path / "out", plugins)
    doc = yaml.safe_load((tmp_path / "out" / "p.yaml").read_text())
    assert "steervit" not in doc["plugins"] and "patchcore" in doc["plugins"]
    assert "rfdetr_seg" in doc["plugins"]  # no manifest given: kept
    assert any("steervit dropped" in n for n in report.notes)


_TRAINABLE = "cuvis_ai_rfdetr.node.rfdetr_trainable.RFDETRTrainable"
_LOSS = "cuvis_ai_rfdetr.node.rfdetr_loss.RFDETRCriterionLoss"
_COMPOSITE = "cuvis_ai_rfdetr.node.percentile_composite.PercentileComposite"


@pytest.mark.parametrize(
    ("classes", "plugins", "expected"),
    [
        # training only: rfdetr provides none of the nodes any more and is pruned
        ([_TRAINABLE, _LOSS], ["rfdetr"], ["rfdetr_train"]),
        # training plus another rfdetr node: both manifests stay, the variant after rfdetr
        ([_COMPOSITE, _TRAINABLE], ["rfdetr"], ["rfdetr", "rfdetr_train"]),
        # already listed: nothing to add
        ([_TRAINABLE], ["rfdetr_train"], ["rfdetr_train"]),
    ],
    ids=["training-only", "training-and-inference", "already-listed"],
)
def test_rfdetr_training_nodes_get_the_rfdetr_train_plugin(tmp_path, classes, plugins, expected):
    nodes = [{"name": f"n{i}", "class_name": c, "hparams": {}} for i, c in enumerate(classes)]
    src = tmp_path / "p.yaml"
    src.write_text(yaml.safe_dump({"plugins": plugins, "nodes": nodes, "connections": []}))
    report = migrate_file(src, tmp_path / "out", Path("cuvis_ai/configs/plugins"))
    doc = yaml.safe_load((tmp_path / "out" / "p.yaml").read_text())
    assert doc["plugins"] == expected
    added = any("rfdetr_train added" in n for n in report.notes)
    assert added == ("rfdetr_train" not in plugins)


def _app_style_plugins(tmp_path: Path, with_train_manifest: bool) -> Path:
    """A plugins folder whose rfdetr.yaml still lists the training nodes (and asks for train)."""
    plugins = tmp_path / "app_plugins"
    plugins.mkdir()
    caps = [{"class_name": c} for c in (_COMPOSITE, _TRAINABLE, _LOSS)]
    (plugins / "rfdetr.yaml").write_text(
        yaml.safe_dump({"name": "rfdetr", "extras": ["train"], "capabilities": caps})
    )
    if with_train_manifest:
        (plugins / "rfdetr_train.yaml").write_text(
            yaml.safe_dump({"name": "rfdetr_train", "capabilities": caps[1:]})
        )
    return plugins


@pytest.mark.parametrize("with_train_manifest", [False, True], ids=["no-variant", "both-list"])
def test_rfdetr_train_is_not_added_where_rfdetr_still_lists_the_training_nodes(
    tmp_path, with_train_manifest
):
    plugins = _app_style_plugins(tmp_path, with_train_manifest)
    nodes = [{"name": "rf", "class_name": _TRAINABLE, "hparams": {}}]
    src = tmp_path / "p.yaml"
    src.write_text(yaml.safe_dump({"plugins": ["rfdetr"], "nodes": nodes, "connections": []}))
    report = migrate_file(src, tmp_path / "out", plugins)
    doc = yaml.safe_load((tmp_path / "out" / "p.yaml").read_text())
    assert doc["plugins"] == ["rfdetr"]
    assert any("rfdetr_train not added" in n for n in report.notes)


def test_rfdetr_train_is_not_added_next_to_another_provider(tmp_path):
    """A local manifest that provides the training nodes: two sources of one package would
    make the composer refuse the migrated pipeline."""
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    for name in ("rfdetr_train", "local_training"):
        (plugins / f"{name}.yaml").write_text(
            yaml.safe_dump({"name": name, "capabilities": [{"class_name": _TRAINABLE}]})
        )
    nodes = [{"name": "rf", "class_name": _TRAINABLE, "hparams": {}}]
    src = tmp_path / "p.yaml"
    src.write_text(
        yaml.safe_dump({"plugins": ["local_training"], "nodes": nodes, "connections": []})
    )
    report = migrate_file(src, tmp_path / "out", plugins)
    doc = yaml.safe_load((tmp_path / "out" / "p.yaml").read_text())
    assert doc["plugins"] == ["local_training"]
    assert any("rfdetr_train not added" in n for n in report.notes)


def test_rfdetr_train_is_added_without_a_plugins_dir():
    doc = {"plugins": ["rfdetr"], "nodes": [{"name": "rf", "class_name": _TRAINABLE}]}
    report = Report(yaml_path=Path("p.yaml"))
    migrated, _ = migrate_doc(doc, None, report)
    assert migrated["plugins"] == ["rfdetr", "rfdetr_train"]


def test_a_trainrun_is_reported_not_migrated(tmp_path):
    """Core writes a trainrun with its pipeline as a path to a sibling file, never inlined."""
    from cuvis_ai_schemas.training.data import DataConfig
    from cuvis_ai_schemas.training.run import TrainRunConfig

    run = TrainRunConfig(name="run", pipeline="run_pipeline.yaml", data=DataConfig())
    src = tmp_path / "run.yaml"
    src.write_text(yaml.safe_dump(run.to_dict(), sort_keys=False))
    with pytest.raises(MigrationError, match="run_pipeline.yaml"):
        migrate_file(src, tmp_path / "out")
    result = CliRunner().invoke(main, [str(src), "--out-dir", str(tmp_path / "out")])
    assert result.exit_code == 1
    assert "NOT migrated" in result.output and "trainrun" in result.output
    assert not (tmp_path / "out" / "run.yaml").exists()


# ----- state ----------------------------------------------------------------------------------


def test_state_moves_lo_hi_and_adds_the_normalizer_buffers():
    _, state, _, nodes = _migrate()
    assert torch.equal(state["norm"]["running_min"], torch.tensor([0.25]))
    assert torch.equal(state["norm"]["running_max"], torch.tensor([2.5]))
    assert set(state["stretch"]) == {"running_min", "running_max", "_norm_frame_count"}
    assert torch.isnan(state["stretch"]["running_min"]).all()
    assert torch.equal(state["pc"]["memory"], torch.arange(6.0))  # untouched
    for name in ("norm", "stretch"):  # loads strictly into the built-in
        PercentileNormalizer(**nodes[name]["hparams"]).load_state_dict(state[name], strict=True)


def test_inputs_are_not_modified():
    doc, state = _doc(), _state()
    migrate_doc(doc, state, Report(yaml_path=Path("p.yaml")))
    assert doc == _doc() and set(state["norm"]) == {"lo", "hi"}


# ----- the arithmetic carries over ------------------------------------------------------------


def test_migrated_score_range_reproduces_the_former_formula():
    _, state, _, nodes = _migrate()
    node = PercentileNormalizer(**nodes["norm"]["hparams"])
    node.load_state_dict(state["norm"])
    x = torch.rand(2, 9, 7, 1, generator=torch.Generator().manual_seed(0)) * 5 - 1
    lo, hi = torch.tensor([0.25]), torch.tensor([2.5])
    former = ((x - lo) / (hi - lo).clamp_min(1e-9)).clamp_min(0.0)  # ScoreRangeNormalizer.forward
    assert torch.equal(node(data=x)["normalized"], former)


@pytest.mark.parametrize(
    ("mode", "former"),
    [("mean", lambda a, b: 0.5 * (a + b)), ("max", torch.maximum), ("min", torch.minimum)],
)
def test_migrated_fusion_reproduces_the_two_input_node(mode, former):
    g = torch.Generator().manual_seed(1)
    a, b = torch.rand(2, 8, 8, 1, generator=g), torch.rand(2, 8, 8, 1, generator=g)
    assert torch.equal(ScoreMapFusion(mode=mode)(scores=[a, b])["scores"], former(a, b))
    assert torch.equal(ScoreMapFusion(mode=mode)(scores=[a])["scores"], a)  # the identity tap


# ----- refusals and the CLI -------------------------------------------------------------------


def test_inexact_fusion_mode_is_refused():
    doc = _doc()
    doc["nodes"][4]["hparams"]["mode"] = "gmean"
    with pytest.raises(MigrationError, match="gmean"):
        migrate_doc(doc, None, Report(yaml_path=Path("p.yaml")))


def test_fusion_without_both_inputs_is_refused():
    doc = _doc()
    doc["connections"] = [c for c in doc["connections"] if c["target"] != "fuse.inputs.b"]
    with pytest.raises(MigrationError, match="a and b"):
        migrate_doc(doc, None, Report(yaml_path=Path("p.yaml")))


def test_a_guessed_stretch_channel_count_is_reported():
    """Without fitted bounds on the stretch's source the channel count is a guess; say so."""
    report = Report(yaml_path=Path("p.yaml"))
    doc, _ = migrate_doc(_doc(), None, report)
    stretch = next(n for n in doc["nodes"] if n["name"] == "stretch")
    assert stretch["hparams"]["n_channels"] == 3
    assert any(note.startswith("stretch: n_channels=3 guessed") for note in report.notes)
    _, _, fitted, _ = _migrate()
    assert not any("guessed" in note for note in fitted.notes)


def _write(folder: Path, doc: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    src = folder / "p.yaml"
    src.write_text(yaml.safe_dump(doc))
    return src


def test_cli_writes_the_pair_and_reports(tmp_path):
    src = _write(tmp_path, _doc())
    torch.save({"state_dict": _state(), "metadata": {"name": "p"}}, tmp_path / "p.pt")
    result = CliRunner().invoke(main, [str(src), "--out-dir", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output
    saved = torch.load(tmp_path / "out" / "p.pt", weights_only=True)
    assert saved["metadata"] == {"name": "p"} and "running_min" in saved["state_dict"]["norm"]
    assert "rewritten: norm" in result.output
    bad = _doc()
    bad["nodes"][4]["hparams"]["mode"] = "gmean"
    src.write_text(yaml.safe_dump(bad))
    result = CliRunner().invoke(main, [str(src), "--out-dir", str(tmp_path / "out2")])
    assert result.exit_code == 1
    assert "NOT migrated" in result.output


def test_cli_keeps_same_named_pipelines_of_different_folders_apart(tmp_path):
    """The catalog repeats file names across folders; each output keeps its folder."""
    other = _doc()
    other["nodes"][4]["hparams"]["mode"] = "max"
    a = _write(tmp_path / "catalog" / "best", _doc())
    b = _write(tmp_path / "catalog" / "best_80ms", other)
    out = tmp_path / "out"
    result = CliRunner().invoke(main, [str(a), str(b), "--out-dir", str(out)])
    assert result.exit_code == 0, result.output
    modes = {
        folder: next(
            n["hparams"]["mode"]
            for n in yaml.safe_load((out / folder / "p.yaml").read_text())["nodes"]
            if n["name"] == "fuse"
        )
        for folder in ("best", "best_80ms")
    }
    assert modes == {"best": "mean", "best_80ms": "max"}


def test_migrated_yaml_keeps_the_key_order(tmp_path):
    """A migrated preset differs from its source only where it was rewritten."""
    doc = {"metadata": {"name": "p"}, **_doc()}
    gate = next(n for n in doc["nodes"] if n["name"] == "gate")
    gate["hparams"] = {"topk_frac": 0.001, "threshold": 1.0}
    src = tmp_path / "p.yaml"
    src.write_text(yaml.safe_dump(doc, sort_keys=False))
    migrate_file(src, tmp_path / "out")
    out = yaml.safe_load((tmp_path / "out" / "p.yaml").read_text())
    assert list(out) == ["metadata", "plugins", "nodes", "connections"]
    gate = next(n for n in out["nodes"] if n["name"] == "gate")
    assert list(gate) == ["name", "class_name", "hparams"]
    assert list(gate["hparams"]) == ["topk_frac", "threshold"]


@pytest.mark.parametrize("width", [80, 100, math.inf])  # 100: the script's own earlier outputs
def test_migrated_yaml_keeps_the_source_line_width(tmp_path, width):
    """A long description stays folded, or on one line, as the source wrote it."""
    description = " ".join(["a long description of the preset"] * 8)
    doc = {"metadata": {"name": "p", "description": description}, **_doc()}
    src = tmp_path / "p.yaml"
    src.write_text(yaml.safe_dump(doc, sort_keys=False, width=width))
    migrate_file(src, tmp_path / "out")
    migrated = (tmp_path / "out" / "p.yaml").read_text()
    assert migrated.split("plugins:")[0] == src.read_text().split("plugins:")[0]
