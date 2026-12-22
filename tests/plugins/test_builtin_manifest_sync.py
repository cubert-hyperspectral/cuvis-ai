"""Guard the built-in manifest's port declarations against the live classes.

``cuvis_ai_builtin.yaml`` is hand-maintained, and the docs catalog skips it in
favour of live introspection, so nothing else checks it against the classes it
mirrors. This asserts the anomaly data nodes' declared ports match the live
``INPUT_SPECS`` / ``OUTPUT_SPECS`` key sets, catching a manifest that drifts
behind a class change (e.g. a newly added port), and that every channel
selector's port names and descriptions equal the live ``PortSpec`` entries,
catching a description that changes on a base class without the manifest. Every
other entry's port names are checked against its class as well, so a renamed or
added port on any built-in node fails here. The other direction is guarded too: every public ``Node`` subclass defined in
``cuvis_ai.node.channel_selector`` has a manifest entry, catching a new selector
that ships unlisted.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import math
import sys
from functools import cache
from pathlib import Path

import pytest
from cuvis_ai_schemas.plugin import load_plugin_manifest

from cuvis_ai_core.utils.hparam_specs import derive_hparam_specs

pytestmark = pytest.mark.unit

BUILTIN_MANIFEST_PATH = Path("cuvis_ai/configs/plugins/cuvis_ai_builtin.yaml")
ONNX_MANIFEST_PATH = Path("cuvis_ai/configs/plugins/cuvis_ai_onnx.yaml")


@cache
def _manifest(manifest_path: Path):
    """A manifest of this repository, parsed once per test session."""
    return load_plugin_manifest(manifest_path)


def _manifest_capability(class_name: str):
    """Return the built-in manifest capability entry for ``class_name``."""
    try:
        return _capabilities_by_class()[class_name]
    except KeyError:
        raise AssertionError(f"{class_name} not found in {BUILTIN_MANIFEST_PATH}") from None


@pytest.mark.parametrize(
    "class_name",
    [
        "cuvis_ai.node.data.AnomalyDataNode",
        "cuvis_ai.node.data.LentilsAnomalyDataNode",
    ],
)
def test_anomaly_data_node_ports_match_live_class(class_name: str) -> None:
    """The manifest's input/output port names match the live class introspection."""
    from cuvis_ai.node import data as data_module

    cls = getattr(data_module, class_name.rsplit(".", 1)[1])
    cap = _manifest_capability(class_name)

    assert set(cap.input_specs) == set(cls.INPUT_SPECS), (
        f"{class_name}: manifest input ports out of sync with the live class"
    )
    assert set(cap.output_specs) == set(cls.OUTPUT_SPECS), (
        f"{class_name}: manifest output ports out of sync with the live class"
    )
    # class_mask is the port this guard was added for; assert it explicitly.
    assert "class_mask" in cap.input_specs and "class_mask" in cap.output_specs


def _channel_selector_class_names() -> list[str]:
    manifest = _manifest(BUILTIN_MANIFEST_PATH)
    prefix = "cuvis_ai.node.channel_selector."
    return [cap.class_name for cap in manifest.capabilities if cap.class_name.startswith(prefix)]


def _public_node_classes() -> set[str]:
    """Every public ``Node`` subclass defined in ``cuvis_ai.node.channel_selector``."""
    from cuvis_ai.node import channel_selector
    from cuvis_ai_core.node import Node

    return {
        name
        for name, obj in vars(channel_selector).items()
        if inspect.isclass(obj)
        and issubclass(obj, Node)
        and obj.__module__ == channel_selector.__name__
        and not name.startswith("_")
    }


def _classes_without_manifest_entry() -> set[str]:
    listed = {name.rsplit(".", 1)[1] for name in _channel_selector_class_names()}
    return _public_node_classes() - listed


@pytest.mark.parametrize(
    "class_name", _channel_selector_class_names(), ids=lambda name: name.rsplit(".", 1)[1]
)
def test_channel_selector_ports_match_live_class(class_name: str) -> None:
    """Port names and descriptions of every channel selector equal the live PortSpecs.

    The selectors inherit most ports from ``ChannelSelectorBase``; a description that
    changes on the base reaches every subclass that does not override it, so the manifest
    text of each entry is checked, not only the base's.
    """
    from cuvis_ai.node import channel_selector

    cls = getattr(channel_selector, class_name.rsplit(".", 1)[1])
    cap = _manifest_capability(class_name)

    for side, live in (("input_specs", cls.INPUT_SPECS), ("output_specs", cls.OUTPUT_SPECS)):
        declared = getattr(cap, side)
        assert set(declared) == set(live), f"{class_name}: manifest {side} port names out of sync"
        for port, spec in declared.items():
            assert spec.description == live[port].description, (
                f"{class_name}.{port}: manifest description out of sync with the live PortSpec"
            )


def test_every_public_channel_selector_class_has_a_manifest_entry() -> None:
    """A new public selector class cannot ship without its manifest entry."""
    assert _classes_without_manifest_entry() == set()


def test_the_guard_reports_a_public_class_without_an_entry(monkeypatch) -> None:
    from cuvis_ai.node import channel_selector

    extra = type(
        "ExtraSelector",
        (channel_selector.ChannelSelectorBase,),
        {"__module__": channel_selector.__name__},
    )
    monkeypatch.setattr(channel_selector, "ExtraSelector", extra, raising=False)
    assert _classes_without_manifest_entry() == {"ExtraSelector"}


CALIBRATABLE_DECIDERS = (
    "cuvis_ai.node.deciders.binary_decider.BinaryDecider",
    "cuvis_ai.node.deciders.binary_decider.QuantileBinaryDecider",
    "cuvis_ai.node.deciders.two_stage_decider.TwoStageBinaryDecider",
)


@pytest.mark.parametrize(
    "class_name", CALIBRATABLE_DECIDERS, ids=lambda name: name.rsplit(".", 1)[1]
)
def test_calibratable_decider_entries_match_the_live_class(class_name: str) -> None:
    """Port names and tags of the calibratable deciders equal the live class.

    A client finds these deciders by their ``calibration`` tag and previews thresholds through
    their optional input ports, so a manifest that lags behind either one hides them.
    """
    import importlib

    module_name, name = class_name.rsplit(".", 1)
    cls = getattr(importlib.import_module(module_name), name)
    cap = _manifest_capability(class_name)

    assert set(cap.input_specs) == set(cls.INPUT_SPECS), f"{class_name}: input ports out of sync"
    assert set(cap.output_specs) == set(cls.OUTPUT_SPECS), f"{class_name}: output ports out of sync"
    declared = {str(getattr(tag, "value", tag)) for tag in cap.tags}
    assert declared == {tag.value for tag in cls.get_tags()}, f"{class_name}: tags out of sync"


@cache
def _capabilities_by_class() -> dict:
    """Every manifest capability keyed by class name, parsed once for the whole module."""
    manifest = _manifest(BUILTIN_MANIFEST_PATH)
    return {cap.class_name: cap for cap in manifest.capabilities}


def _all_capability_class_names() -> list[str]:
    return list(_capabilities_by_class())


@pytest.mark.parametrize("class_name", _all_capability_class_names())
def test_every_entry_port_names_match_the_live_class(class_name: str) -> None:
    """Each manifest entry declares the same input and output port names as its class."""
    module_name, attr = class_name.rsplit(".", 1)
    cls = getattr(importlib.import_module(module_name), attr)
    cap = _capabilities_by_class()[class_name]

    assert set(cap.input_specs) == set(cls.INPUT_SPECS), (
        f"{class_name}: manifest input ports out of sync with the live class"
    )
    assert set(cap.output_specs) == set(cls.OUTPUT_SPECS), (
        f"{class_name}: manifest output ports out of sync with the live class"
    )


# ---------------------------------------------------------------------------
# hparams: every node entry of both manifests equals derive_hparam_specs of
# the live class, and the pipeline designer's defaults-only construction
# actually builds the node.
# ---------------------------------------------------------------------------
@cache
def _manifest_entries(manifest_path: Path) -> list:
    """Node capability entries of a manifest, parsed once per path."""
    manifest = _manifest(manifest_path)
    return [cap for cap in manifest.capabilities if cap.kind == "node"]


def _own_node_entries() -> list:
    """One case per node entry of this repository's two manifests, named by its class."""
    return [
        pytest.param(cap, id=cap.class_name.rsplit(".", 1)[1])
        for manifest_path in (BUILTIN_MANIFEST_PATH, ONNX_MANIFEST_PATH)
        for cap in _manifest_entries(manifest_path)
    ]


@pytest.mark.parametrize("cap", _own_node_entries())
def test_entry_hparams_match_derive_hparam_specs(cap) -> None:
    """A manifest entry's ``hparams`` equal a fresh derivation of the live class.

    Runs for every node entry of the built-in and the ONNX manifest. Checks the spec for
    each hyperparameter name, in the same signature order, and that deriving the class
    leaves no hyperparameter undescribed.
    """
    class_name = cap.class_name
    module_name, attr = class_name.rsplit(".", 1)
    cls = getattr(importlib.import_module(module_name), attr)
    derived = derive_hparam_specs(cls)

    assert derived.not_described == (), (
        f"{class_name}: derive_hparam_specs could not describe {derived.not_described}"
    )
    assert cap.hparams is not None, f"{class_name}: manifest entry has no 'hparams' key"
    assert list(cap.hparams) == list(derived.specs), (
        f"{class_name}: hparams out of order or out of sync with the live class"
    )
    for name, spec in derived.specs.items():
        assert cap.hparams[name] == spec, f"{class_name}.{name}: manifest hparam spec differs"


# Classes that cannot be constructed from their own spec in a plain unit test: abstract
# bases (never instantiated directly; every concrete subclass is checked on its own) and
# classes that read the file a required path names while they are constructed. Each row
# states its reason; `test_unbuildable_table_holds_no_class_that_actually_constructs`
# fails when a row no longer holds.
_ABSTRACT = "abstract base class, never instantiated directly"
_READS_A_FILE = "reads the file its required path names at construction"
UNBUILDABLE_FROM_SPECS: dict[str, str] = {
    "cuvis_ai.node.anomaly.rx_detector.RXBase": _ABSTRACT,
    "cuvis_ai.node.anomaly_visualization.ImageArtifactVizBase": _ABSTRACT,
    "cuvis_ai.node.channel_selector.ChannelSelectorBase": _ABSTRACT,
    "cuvis_ai.node.losses.LossNode": _ABSTRACT,
    "cuvis_ai.node.occlusion.OcclusionNodeBase": _ABSTRACT,
    "cuvis_ai.node.dimensionality_reduction.FixedPCAProjection": _READS_A_FILE,
    "cuvis_ai.node.json_file.DetectionJsonReader": _READS_A_FILE,
    "cuvis_ai.node.json_file.TrackingResultsReader": _READS_A_FILE,
    "cuvis_ai.node.numpy_file.NpyReader": _READS_A_FILE,
    "cuvis_ai.node.occlusion.PoissonCubeOcclusionNode": _READS_A_FILE,
    "cuvis_ai.node.occlusion.PoissonOcclusionNode": _READS_A_FILE,
    "cuvis_ai.node.occlusion.SolidOcclusionNode": _READS_A_FILE,
    "cuvis_ai.node.prompts.BBoxPrompt": _READS_A_FILE,
    "cuvis_ai.node.prompts.MaskPrompt": _READS_A_FILE,
}

# A required hparam has no default to pass, so the tests below give it a value by its
# type. Where a class checks more than the type, its value is written out here, in the
# JSON form a pipeline YAML carries (lists, not tuples or arrays).
REQUIRED_VALUES: dict[str, dict[str, object]] = {
    "cuvis_ai.node.compositing.LegendStrip": {"entries": [["defect", [255, 0, 0]]]},
    "cuvis_ai.node.spectrum_plot.SpectrumPlotNode": {
        "wavelengths": [450.0, 550.0],
        "reference_wavelengths": [450.0, 550.0],
    },
}


# A declared choice or bound that the constructor takes only together with another
# parameter, keyed by (class, parameter, the choice or "min" / "max"). The spec says which
# values a parameter knows; which combinations make sense is a rule across parameters that
# no spec carries, so the tests below pass the companion along. A row for a bound on a
# list may also give the list itself, whose middle item the bound test then moves.
_FUSION = "cuvis_ai.node.fusion.ScoreMapFusion"
_PERCENTILE = "cuvis_ai.node.normalization.PercentileNormalizer"
_POOLED = {"norm_mode": "statistical", "statistical_fit": "pooled"}
_OBJECT_MASK = "cuvis_ai.node.spectral_angle_mapper.SpectralObjectMask"
COMPANION_VALUES: dict[tuple[str, str, object], dict[str, object]] = {
    (_FUSION, "mode", "wmean"): {"weights": [0.5, 0.5]},
    (_FUSION, "mode", "softmin"): {"beta": 1.0},
    (_FUSION, "weights", "min"): {"mode": "wmean", "weights": [0.5, 0.5]},
    ("cuvis_ai.node.channel_selector.SoftChannelSelector", "input_channels", "min"): {
        "n_select": 0
    },
    ("cuvis_ai.node.channel_mixer.LearnableChannelMixer", "reduction_scheme", "min"): {
        "reduction_scheme": [4, 2, 4]
    },
    ("cuvis_ai.node.pretreatments.savitzky_golay.SavitzkyGolay", "window_length", "min"): {
        "polyorder": 0
    },
    ("cuvis_ai.node.blob_detector.BlobDetector", "max_area", "min"): {"min_area": 1},
    ("cuvis_ai.node.pretreatments.standardize.Standardize", "stats", "given"): {
        "mean": [0.0],
        "std": [1.0],
    },
    (_PERCENTILE, "statistical_fit", "pooled"): {"norm_mode": "statistical"},
    (_PERCENTILE, "clamp", "floor"): {"norm_mode": "statistical"},
    (_PERCENTILE, "clamp", "none"): {"norm_mode": "statistical"},
    (_PERCENTILE, "fit_subsample", "min"): _POOLED,
    (_PERCENTILE, "max_fit_values", "min"): _POOLED,
    (_OBJECT_MASK, "otsu_floor_deg", "max"): {"otsu_ceiling_deg": 180.0},
    (_OBJECT_MASK, "otsu_ceiling_deg", "min"): {"otsu_floor_deg": 0.0},
    ("cuvis_ai.node.regression.PLSRegression", "max_components", "min"): {"holdout_folds": "each"},
    ("cuvis_ai.node.dimensionality_reduction.DatasetPCA", "input_channels", "min"): {
        "n_components": 1
    },
}

# A value a spec admits that the constructor still refuses, because no bound and no choice
# list can say the rule. Keyed by the class whose constructor holds the check and the
# parameter; a subclass that inherits the check inherits the row.
# `test_refused_within_spec_rows_still_hold` fails for a row no probe value is refused for.
_OPEN = "an open bound: the limit itself is refused, and a bound in a spec is inclusive"
_JOINT = "a rule across two parameters"
_ORDER = "a rule on the order of the items of a list"
_COLOUR = "a colour matplotlib knows: a name, a hex code or a grey level"
REFUSED_WITHIN_SPEC: dict[tuple[str, str], str] = {
    ("DeepSVDDCenterTracker", "alpha"): _OPEN,
    ("DeepSVDDSoftBoundaryLoss", "nu"): _OPEN,
    ("FrameScoreGate", "topk_frac"): _OPEN,
    ("SegmentationAnomalyScore", "top_frac"): _OPEN,
    ("TwoStageBinaryDecider", "top_k_fraction"): _OPEN,
    ("ConcreteChannelMixer", "tau_start"): _OPEN,
    ("ConcreteChannelMixer", "tau_end"): _OPEN,
    ("BBoxSpectralExtractor", "center_crop_scale"): _OPEN,
    ("BBoxSpectralExtractor", "trim_fraction"): _OPEN,
    ("SpectralSignatureExtractor", "trim_fraction"): _OPEN,
    ("ToVideoNode", "frame_rate"): _OPEN,
    ("BandCrosstalkCorrector", "eps"): _OPEN,
    ("SoftChannelSelector", "temperature_init"): _OPEN,
    ("SoftChannelSelector", "temperature_min"): _OPEN,
    ("OneClassSVMDetector", "nu"): _OPEN,
    ("SIMCADecision", "alpha"): _OPEN,
    ("RidgeRegression", "alpha"): _OPEN,
    ("RidgeRegression", "alphas"): "needs holdout_folds, and an open bound on every item",
    ("PLSRegression", "max_components"): _JOINT,
    ("DatasetPCA", "input_channels"): _JOINT,
    ("ScalarHSVColormapNode", "value_min"): _JOINT,
    ("ScalarHSVColormapNode", "value_max"): _JOINT,
    ("NDVISelector", "colormap_min"): _JOINT,
    ("NDVISelector", "colormap_max"): _JOINT,
    ("_ColormappedNormalizedDifferenceSelector", "colormap_min"): _JOINT,
    ("_ColormappedNormalizedDifferenceSelector", "colormap_max"): _JOINT,
    ("_VegetationIndexBase", "colormap_min"): _JOINT,
    ("_VegetationIndexBase", "colormap_max"): _JOINT,
    ("SoftChannelSelector", "input_channels"): _JOINT,
    ("ScoreMapFusion", "beta"): _JOINT,
    ("PercentileNormalizer", "quantile_low"): _JOINT,
    ("PercentileNormalizer", "quantile_high"): _JOINT,
    ("SpectralObjectMask", "otsu_ceiling_deg"): _JOINT,
    ("IntensityThresholdSegmenter", "low"): _JOINT,
    ("IntensityThresholdSegmenter", "high"): _JOINT,
    ("ToImage", "filename_pattern"): "a format: the name needs an image extension",
    ("LearnableChannelMixer", "reduction_scheme"): _JOINT,
    ("ScoreMapFusion", "weights"): _JOINT,
    ("Standardize", "mean"): _JOINT,
    ("Standardize", "std"): _JOINT,
    ("MaskComposite", "levels"): _JOINT,
    ("FastRGBSelector", "red_range"): _ORDER,
    ("FastRGBSelector", "green_range"): _ORDER,
    ("FastRGBSelector", "blue_range"): _ORDER,
    ("RangeAverageFalseRGBSelector", "red_range"): _ORDER,
    ("RangeAverageFalseRGBSelector", "green_range"): _ORDER,
    ("RangeAverageFalseRGBSelector", "blue_range"): _ORDER,
    ("MultiRangeSlicer", "edges"): _ORDER,
    ("SpectralValidity", "roi_reference_hw"): "a length: height and width, two items",
    # A declared bound the node builds on only together with another parameter.
    ("PercentileNormalizer", "fit_subsample"): _JOINT,
    ("PercentileNormalizer", "max_fit_values"): _JOINT,
    ("SpectralObjectMask", "otsu_floor_deg"): _JOINT,
    ("SavitzkyGolay", "window_length"): "odd, and above polyorder",
    ("BlobDetector", "max_area"): _JOINT,
    ("MaskComposite", "labels"): _JOINT,
    ("SegMetrics", "class_names"): "needs num_classes and one distinct name per class id",
    ("ScoreHeatmapVisualizer", "cmap"): (
        "a name out of matplotlib's colormap registry, which differs between its versions"
    ),
    ("SpectrumPlotNode", "tracked_color"): _COLOUR,
    ("SpectrumPlotNode", "reference_color"): _COLOUR,
    ("SpectrumPlotNode", "bg_color"): _COLOUR,
    ("SpectrumPlotNode", "fg_color"): _COLOUR,
    ("SpectraPlot", "bg_color"): _COLOUR,
    ("SpectraPlot", "fg_color"): _COLOUR,
}

# What counts as a constructor refusing a value: a check of the node's own (ValueError,
# TypeError) or torch refusing a size (RuntimeError). Any other error is a crash, and a
# test that meets one fails with it.
_REFUSALS = (ValueError, TypeError, RuntimeError)


def _node_class(class_name: str) -> type:
    """The live class behind a manifest entry."""
    module_name, attr = class_name.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), attr)


@cache
def _derived(class_name: str):
    """``derive_hparam_specs`` of a built-in class, once per test session."""
    return derive_hparam_specs(_node_class(class_name))


def _spec_kwargs(class_name: str, scratch: Path) -> dict:
    """Keyword arguments a pipeline designer would pass.

    Each optional hparam at its own default (a nullable one without a default as
    ``None``), each required one with a small value of its type: a count of 4, a rate of
    0.5, a path below ``scratch``.
    """
    written_out = REQUIRED_VALUES.get(class_name, {})
    kwargs = {}
    for name, spec in _derived(class_name).specs.items():
        if not spec.required:
            kwargs[name] = spec.default
        elif name in written_out:
            kwargs[name] = written_out[name]
        elif spec.type == "str":
            kwargs[name] = str(scratch / f"{name}.out")
        elif spec.type in ("int", "float"):
            value = 4 if spec.type == "int" else 0.5
            kwargs[name] = [value] if spec.is_list else value
        else:
            kwargs[name] = []
    return kwargs


def _buildable_classes() -> list[str]:
    """Every node entry of the built-in manifest that a unit test can construct."""
    return [
        cap.class_name
        for cap in _manifest_entries(BUILTIN_MANIFEST_PATH)
        if cap.class_name not in UNBUILDABLE_FROM_SPECS
    ]


def _short(value: object) -> str:
    """A readable parametrize id: the class name without its module."""
    return str(value).rsplit(".", 1)[-1]


@pytest.mark.parametrize("class_name", _buildable_classes(), ids=_short)
def test_node_constructs_from_its_own_specs(class_name: str, tmp_path: Path) -> None:
    """A pipeline designer builds a node by passing what its specs say.

    Every hparam with a default is passed as that default, a nullable one without a
    default as ``None``, a required one with a value of its type. The class must construct
    without raising.
    """
    _node_class(class_name)(**_spec_kwargs(class_name, tmp_path))


def _enum_choice_cases() -> list[tuple[str, str, object]]:
    """Every (class, parameter, choice) of a buildable built-in class, lists included."""
    return [
        (class_name, name, choice)
        for class_name in _buildable_classes()
        for name, spec in _derived(class_name).specs.items()
        if spec.type == "enum"
        for choice in spec.choices
    ]


@pytest.mark.parametrize(("class_name", "param", "choice"), _enum_choice_cases(), ids=_short)
def test_node_constructs_with_every_choice_its_spec_offers(
    class_name: str, param: str, choice: object, tmp_path: Path
) -> None:
    """A choice in a spec is a value the constructor takes.

    Choices come from a ``Literal``, an ``Enum`` or a list kept by hand in ``HPARAM_SPECS``;
    the last kind can drift from the check in the constructor, and this test catches it.
    """
    kwargs = _spec_kwargs(class_name, tmp_path)
    kwargs.update(COMPANION_VALUES.get((class_name, param, choice), {}))
    kwargs[param] = [choice] if _derived(class_name).specs[param].is_list else choice

    _node_class(class_name)(**kwargs)  # must not raise


def _declares_choices(node_class: type, param: str) -> bool:
    """Whether a class of the chain keeps a choice list for ``param`` by hand."""
    return any(
        "choices" in vars(klass).get("HPARAM_SPECS", {}).get(param, {})
        for klass in node_class.__mro__
    )


def _declared_choice_cases() -> list[tuple[str, str]]:
    """Every (class, parameter) of a buildable built-in class with a hand-kept choice list."""
    return [
        (class_name, name)
        for class_name in _buildable_classes()
        for name, spec in _derived(class_name).specs.items()
        if spec.type == "enum" and _declares_choices(_node_class(class_name), name)
    ]


@pytest.mark.parametrize(("class_name", "param"), _declared_choice_cases(), ids=_short)
def test_declared_choices_are_the_ones_the_constructor_enforces(
    class_name: str, param: str, tmp_path: Path
) -> None:
    """A choice list in ``HPARAM_SPECS`` mirrors a check: a value outside it is refused.

    For a list parameter the stranger stands next to a valid item. A choice list that comes
    from a ``Literal`` or an ``Enum`` alone is the annotation's word and not checked here.
    """
    spec = _derived(class_name).specs[param]
    numbers = [choice for choice in spec.choices if isinstance(choice, (int, float))]
    stranger = max(numbers) + 1 if len(numbers) == len(spec.choices) else _UNKNOWN_WORD
    value = [spec.choices[0], stranger] if spec.is_list else stranger

    with pytest.raises(_REFUSALS):
        _node_class(class_name)(**{**_spec_kwargs(class_name, tmp_path), param: value})


def _bound_cases() -> list[tuple[str, str, str]]:
    """Every (class, parameter, ``"min"`` or ``"max"``) a buildable built-in class declares."""
    return [
        (class_name, name, side)
        for class_name in _buildable_classes()
        for name, spec in _derived(class_name).specs.items()
        for side in ("min", "max")
        if getattr(spec, side) is not None
    ]


@pytest.mark.parametrize(("class_name", "param", "side"), _bound_cases(), ids=_short)
def test_declared_bound_is_the_one_the_constructor_enforces(
    class_name: str, param: str, side: str, tmp_path: Path
) -> None:
    """A bound in a spec is inclusive and enforced: the value on it builds, the next one out raises.

    Bounds are kept by hand in ``HPARAM_SPECS``. One that is wider than the constructor's
    check lets a form offer a value the node refuses; one the constructor does not check
    at all hides valid values for no reason. A refusal is one of ``_REFUSALS``: a negative
    size fails in torch, not in a check of the node's own. A bound on a list holds for each
    item, so there the middle item is moved and the others stay as the node is built with.
    """
    spec = _derived(class_name).specs[param]
    bound = getattr(spec, side)
    outward = -1 if side == "min" else 1
    if spec.type == "int":
        on_it, past_it = int(bound), int(bound) + outward
    else:
        on_it, past_it = float(bound), math.nextafter(float(bound), outward * math.inf)
    cls = _node_class(class_name)
    kwargs = _spec_kwargs(class_name, tmp_path)
    kwargs.update(COMPANION_VALUES.get((class_name, param, side), {}))
    if spec.is_list:
        items = list(kwargs[param] or [on_it, on_it])
        middle = len(items) // 2
        on_it, past_it = (
            [*items[:middle], value, *items[middle + 1 :]] for value in (on_it, past_it)
        )

    cls(**{**kwargs, param: on_it})  # must not raise
    with pytest.raises(_REFUSALS):
        cls(**{**kwargs, param: past_it})


_UNKNOWN_WORD = "not-a-choice"


def _admitted_probe_values(spec, current: object) -> list:
    """A few values the spec admits that a constructor check typically refuses.

    A declared bound is such a value too: the spec admits it, and where the node builds on
    it only together with another parameter, that rule needs its row. For a list of numbers
    a probe takes the place of the first or of the last item of ``current``, the value the
    construction test passes; where that is empty, the probe stands alone and as a pair.
    """
    if spec.type in ("int", "float"):
        cast = int if spec.type == "int" else float
        probes = [0, -1] if spec.type == "int" else [0.0, -1.0, 1.5]
        probes += [cast(bound) for bound in (spec.min, spec.max) if bound is not None]
        numbers: list = []
        for value in probes:
            admitted = (spec.min is None or value >= spec.min) and (
                spec.max is None or value <= spec.max
            )
            if admitted and value not in numbers:
                numbers.append(value)
        if not spec.is_list:
            return numbers
        items = list(current or [])
        lists: list[list] = []
        for number in numbers:
            shapes = (
                ([number, *items[1:]], [*items[:-1], number])
                if items
                else ([number], [number, number])
            )
            lists.extend(shape for shape in shapes if shape not in lists)
        return lists
    if spec.type == "str":
        return [[_UNKNOWN_WORD]] if spec.is_list else [_UNKNOWN_WORD]
    return []


@pytest.fixture(scope="session")
def refusals_of(tmp_path_factory):
    """Per class, the admitted probe values its constructor refuses; probed once a session."""
    scratch = tmp_path_factory.mktemp("admitted")

    @cache
    def refusals(class_name: str) -> dict[str, list[str]]:
        cls = _node_class(class_name)
        kwargs = _spec_kwargs(class_name, scratch)
        specs = _derived(class_name).specs
        refused: dict[str, list[str]] = {}
        # A probe word in a path parameter is a relative path. A writer node makes its
        # folder when it is built, so the probes run inside the scratch folder.
        with contextlib.chdir(scratch):
            for name, spec in specs.items():
                for value in _admitted_probe_values(spec, kwargs.get(name)):
                    try:
                        cls(**{**kwargs, name: value})
                    except _REFUSALS as error:
                        refused.setdefault(name, []).append(f"{value!r}: {error}")
        return refused

    return refusals


@pytest.mark.parametrize("class_name", _buildable_classes(), ids=_short)
def test_constructor_takes_what_its_specs_admit(class_name: str, refusals_of) -> None:
    """A node builds with any value its specs admit, as far as a few probes can tell.

    Each parameter in turn is set to 0 and -1 (a number), 1.5 (a float), its own declared
    bounds or an unknown word (a string), where its spec admits the value, with every other
    parameter as the construction test passes it; in a list of numbers one item is set that
    way. A refusal means a bound or a choice list is missing from ``HPARAM_SPECS``, or,
    where no spec can say the rule, a row in ``REFUSED_WITHIN_SPEC``. No probe looks for an
    upper bound that is not declared (a large int), and none changes the length of a list:
    no spec field can state a length, so a fixed one is said in the spec's description
    ("Exactly 3 values") and a constructor that refuses another length has no row here.
    """
    explained = {
        param
        for base in _node_class(class_name).__mro__
        for owner, param in REFUSED_WITHIN_SPEC
        if owner == base.__name__
    }
    unexplained = {
        param: values for param, values in refusals_of(class_name).items() if param not in explained
    }
    assert unexplained == {}, (
        f"{_short(class_name)} refuses values its specs admit. Declare the bound or the "
        f"choices in HPARAM_SPECS, or add a row to REFUSED_WITHIN_SPEC: {unexplained}"
    )


def test_refused_within_spec_rows_still_hold(refusals_of) -> None:
    """A row of ``REFUSED_WITHIN_SPEC`` that no probe value is refused for is a stale row."""
    refused = {
        (base.__name__, param)
        for class_name in _buildable_classes()
        for param in refusals_of(class_name)
        for base in _node_class(class_name).__mro__
    }
    assert set(REFUSED_WITHIN_SPEC) <= refused, set(REFUSED_WITHIN_SPEC) - refused


def test_unbuildable_table_holds_no_class_that_actually_constructs(tmp_path: Path) -> None:
    """Every class in ``UNBUILDABLE_FROM_SPECS`` really does fail to build this way.

    A class that construction stops failing for (a dependency becomes available, a
    bug gets fixed) must be dropped from the table, not left as a stale skip.
    """
    builds = []
    for class_name in UNBUILDABLE_FROM_SPECS:
        cls = _node_class(class_name)
        if inspect.isabstract(cls):
            continue
        try:
            cls(**_spec_kwargs(class_name, tmp_path))
        except Exception:
            continue
        builds.append(class_name)
    assert builds == [], f"UNBUILDABLE_FROM_SPECS holds a class that now constructs: {builds}"
    listed = {cap.class_name for cap in _manifest_entries(BUILTIN_MANIFEST_PATH)}
    assert set(UNBUILDABLE_FROM_SPECS) <= listed and set(REQUIRED_VALUES) <= listed


def test_companion_values_name_declarations_that_exist() -> None:
    """A row of ``COMPANION_VALUES`` whose choice or bound is gone is a stale row."""
    declared = {(*case[:2], case[2]) for case in _enum_choice_cases()} | set(_bound_cases())
    assert set(COMPANION_VALUES) <= declared, set(COMPANION_VALUES) - declared


def test_admitted_value_probes_write_nothing_where_the_tests_run(refusals_of) -> None:
    """A probe sets a path parameter to a relative word, and a writer node makes its folder.

    That folder has to land in the scratch folder of the probes, not in the directory the
    tests run in, which is the checkout.
    """
    for class_name in _buildable_classes():
        refusals_of(class_name)
    assert not Path(_UNKNOWN_WORD).exists()


def test_each_manifest_is_parsed_once(monkeypatch) -> None:
    """The lookup helpers of this module parse a manifest file once, however often they run.

    The built-in manifest is about 300 kB; parsed for each of its entries it took most of
    this module's run time.
    """
    parse = load_plugin_manifest
    parsed: list[Path] = []

    def counting_parse(manifest_path: Path):
        parsed.append(manifest_path)
        return parse(manifest_path)

    monkeypatch.setattr(sys.modules[__name__], "load_plugin_manifest", counting_parse)
    for cached in (_manifest, _capabilities_by_class, _manifest_entries):
        cached.cache_clear()
    for _ in range(2):
        _manifest_capability("cuvis_ai.node.data.AnomalyDataNode")
        _manifest_entries(BUILTIN_MANIFEST_PATH)
        _manifest_entries(ONNX_MANIFEST_PATH)
        _channel_selector_class_names()
    assert sorted(parsed) == sorted([BUILTIN_MANIFEST_PATH, ONNX_MANIFEST_PATH])
