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

import importlib
import inspect
from functools import cache
from pathlib import Path

import pytest
from cuvis_ai_schemas.plugin import load_plugin_manifest

from cuvis_ai_core.utils.hparam_specs import derive_hparam_specs

pytestmark = pytest.mark.unit

BUILTIN_MANIFEST_PATH = Path("cuvis_ai/configs/plugins/cuvis_ai_builtin.yaml")
ONNX_MANIFEST_PATH = Path("cuvis_ai/configs/plugins/cuvis_ai_onnx.yaml")


def _manifest_capability(class_name: str):
    """Return the built-in manifest capability entry for ``class_name``."""
    manifest = load_plugin_manifest(BUILTIN_MANIFEST_PATH)
    for cap in manifest.capabilities:
        if cap.class_name == class_name:
            return cap
    raise AssertionError(f"{class_name} not found in {BUILTIN_MANIFEST_PATH}")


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
    manifest = load_plugin_manifest(BUILTIN_MANIFEST_PATH)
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
    manifest = load_plugin_manifest(BUILTIN_MANIFEST_PATH)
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
def _manifest_entries(manifest_path: Path) -> list:
    """Node capability entries of a manifest, parsed once per path."""
    manifest = load_plugin_manifest(manifest_path)
    return [cap for cap in manifest.capabilities if cap.kind == "node"]


def _entry_ids(manifest_path: Path) -> list[str]:
    """Short class names of a manifest's node entries, for readable parametrize ids."""
    return [cap.class_name.rsplit(".", 1)[1] for cap in _manifest_entries(manifest_path)]


@pytest.mark.parametrize(
    "class_name",
    [cap.class_name for cap in _manifest_entries(BUILTIN_MANIFEST_PATH)],
    ids=_entry_ids(BUILTIN_MANIFEST_PATH),
)
def test_builtin_entry_hparams_match_derive_hparam_specs(class_name: str) -> None:
    """A builtin manifest entry's ``hparams`` equal a fresh derivation of the live class.

    Checks the spec for each parameter name, in the same signature order, and that
    deriving the class leaves no parameter undescribed.
    """
    module_name, attr = class_name.rsplit(".", 1)
    cls = getattr(importlib.import_module(module_name), attr)
    cap = _manifest_capability(class_name)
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


@pytest.mark.parametrize(
    "class_name",
    [cap.class_name for cap in _manifest_entries(ONNX_MANIFEST_PATH)],
    ids=_entry_ids(ONNX_MANIFEST_PATH),
)
def test_onnx_entry_hparams_match_derive_hparam_specs(class_name: str) -> None:
    """Same guard as the builtin manifest, for cuvis_ai_onnx.yaml's one entry."""
    module_name, attr = class_name.rsplit(".", 1)
    cls = getattr(importlib.import_module(module_name), attr)
    manifest = load_plugin_manifest(ONNX_MANIFEST_PATH)
    cap = next(c for c in manifest.capabilities if c.class_name == class_name)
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


# Classes whose manifest entry has no required hparam but which still cannot be
# constructed from their own spec defaults in a plain unit test: abstract bases
# (never instantiated directly; every concrete subclass is checked on its own),
# or a class that needs a file on disk, a downloaded model, or a GPU. Each row
# names the class and the reason; a class that *does* construct here must not
# appear in this table (checked below).
UNBUILDABLE_FROM_DEFAULTS: dict[str, str] = {
    "cuvis_ai.node.anomaly.rx_detector.RXBase": "abstract base class, never instantiated directly",
    "cuvis_ai.node.anomaly_visualization.ImageArtifactVizBase": (
        "abstract base class, never instantiated directly"
    ),
    "cuvis_ai.node.channel_selector.ChannelSelectorBase": (
        "abstract base class, never instantiated directly"
    ),
    "cuvis_ai.node.losses.LossNode": "abstract base class, never instantiated directly",
    # OcclusionNodeBase is NOT listed here: its manifest entry has four required hparams
    # (tracking_json_path, track_ids, occlusion_start_frame, occlusion_end_frame), so
    # _constructible_without_required_hparam never offers it to either test below and a row
    # here would be unreachable dead weight, not a working safety net. It is still abstract
    # (inspect.isabstract is True), so the second test's own isabstract() branch covers it.
}


def _defaults_only_kwargs(derived) -> dict:
    """Keyword arguments a pipeline designer would pass: each optional hparam at its own
    default, a nullable hparam without a default passed as ``None``."""
    kwargs = {}
    for name, spec in derived.specs.items():
        if spec.required:
            continue
        kwargs[name] = spec.default
    return kwargs


def _constructible_without_required_hparam(manifest_path: Path) -> list[str]:
    """Class names whose manifest entry has no required hparam (the construction test's scope)."""
    names = []
    for cap in _manifest_entries(manifest_path):
        module_name, attr = cap.class_name.rsplit(".", 1)
        cls = getattr(importlib.import_module(module_name), attr)
        derived = derive_hparam_specs(cls)
        if not any(spec.required for spec in derived.specs.values()):
            names.append(cap.class_name)
    return names


@pytest.mark.parametrize(
    "class_name",
    _constructible_without_required_hparam(BUILTIN_MANIFEST_PATH),
    ids=lambda name: name.rsplit(".", 1)[1],
)
def test_node_constructs_from_its_own_spec_defaults(class_name: str) -> None:
    """A pipeline designer builds a node by passing each hparam's own default.

    Every manifest parameter with a default is passed as that default; a nullable
    parameter without a default is passed as ``None``. A class listed in
    ``UNBUILDABLE_FROM_DEFAULTS`` is skipped here (its row says why); every other
    class must construct without raising.
    """
    if class_name in UNBUILDABLE_FROM_DEFAULTS:
        pytest.skip(UNBUILDABLE_FROM_DEFAULTS[class_name])

    module_name, attr = class_name.rsplit(".", 1)
    cls = getattr(importlib.import_module(module_name), attr)
    derived = derive_hparam_specs(cls)
    kwargs = _defaults_only_kwargs(derived)

    cls(**kwargs)  # must not raise


def _enum_choice_cases() -> list[tuple[str, str, object]]:
    """Every (class, parameter, choice) of a builtin class that builds from its defaults."""
    cases: list[tuple[str, str, object]] = []
    for class_name in _constructible_without_required_hparam(BUILTIN_MANIFEST_PATH):
        if class_name in UNBUILDABLE_FROM_DEFAULTS:
            continue
        module_name, attr = class_name.rsplit(".", 1)
        cls = getattr(importlib.import_module(module_name), attr)
        for name, spec in derive_hparam_specs(cls).specs.items():
            if spec.type == "enum" and not spec.is_list:
                cases.extend((class_name, name, choice) for choice in spec.choices)
    return cases


@pytest.mark.parametrize(
    ("class_name", "param", "choice"),
    _enum_choice_cases(),
    ids=lambda value: str(value).rsplit(".", 1)[-1],
)
def test_node_constructs_with_every_choice_its_spec_offers(
    class_name: str, param: str, choice: object
) -> None:
    """A choice in a spec is a value the constructor takes.

    Choices come from a ``Literal``, an ``Enum`` or a list kept by hand in ``HPARAM_SPECS``;
    the last kind can drift from the check in the constructor, and this test catches it.
    """
    module_name, attr = class_name.rsplit(".", 1)
    cls = getattr(importlib.import_module(module_name), attr)
    kwargs = _defaults_only_kwargs(derive_hparam_specs(cls))
    kwargs[param] = choice

    cls(**kwargs)  # must not raise


def test_unbuildable_table_holds_no_class_that_actually_constructs() -> None:
    """Every class in ``UNBUILDABLE_FROM_DEFAULTS`` really does fail to build this way.

    A class that construction stops failing for (a dependency becomes available, a
    bug gets fixed) must be dropped from the table, not left as a stale skip.
    """
    still_failing = set()
    for class_name in UNBUILDABLE_FROM_DEFAULTS:
        module_name, attr = class_name.rsplit(".", 1)
        cls = getattr(importlib.import_module(module_name), attr)
        if inspect.isabstract(cls):
            still_failing.add(class_name)
            continue
        derived = derive_hparam_specs(cls)
        kwargs = _defaults_only_kwargs(derived)
        try:
            cls(**kwargs)
        except Exception:
            still_failing.add(class_name)
    assert still_failing == set(UNBUILDABLE_FROM_DEFAULTS), (
        "UNBUILDABLE_FROM_DEFAULTS holds a class that now constructs fine: "
        f"{set(UNBUILDABLE_FROM_DEFAULTS) - still_failing}"
    )
