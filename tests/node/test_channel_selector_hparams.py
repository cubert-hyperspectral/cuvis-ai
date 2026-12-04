"""Hparam derivation rules for the channel selector module.

Two rules are checked for every ``ChannelSelectorBase`` subclass of
``cuvis_ai.node.channel_selector`` (the private bases included):

1. The five ``ChannelSelectorBase.__init__`` normalisation settings
   (``_BASE_NORMALIZATION_KEYS``) are offered by ``derive_hparam_specs`` exactly
   when the class actually uses them (``_USES_BASE_NORMALIZATION`` is true). A
   class that renders its own output ignores the five settings at runtime (see
   ``_pop_ignored_normalization_settings``), so offering them as hparams would
   let a caller set a value that silently does nothing.
2. Every parameter a selector class fixes itself before forwarding to its base
   (for example the normalized-difference selectors deriving ``primary_nm`` /
   ``secondary_nm`` from their own wavelength hparams) is excluded from the
   derivation, since passing it back in would conflict with the class's own
   value.

A handful of classes also get their full derived spec set compared against a
hand-written expectation, so a change to the derivation or to the module's
docstrings is caught even if it does not touch the exclusion list.
"""

from __future__ import annotations

import inspect

import pytest

from cuvis_ai.node import channel_selector as cs
from cuvis_ai_core.utils.hparam_specs import derive_hparam_specs

pytestmark = pytest.mark.unit

# Every ChannelSelectorBase subclass defined in the module, private bases included,
# in the order they appear in the file.
ALL_SELECTOR_CLASSES = [
    cs._NormalizedDifferenceIndexBase,
    cs.NDVISelector,
    cs._ColormappedNormalizedDifferenceSelector,
    cs.NDWISelector,
    cs.NBRSelector,
    cs.GNDVISelector,
    cs.NDRESelector,
    cs._VegetationIndexBase,
    cs.EVISelector,
    cs.EVI2Selector,
    cs.SAVISelector,
    cs.MSAVISelector,
    cs.CIRedEdgeSelector,
    cs.MCARISelector,
    cs.PRISelector,
    cs.FixedWavelengthSelector,
    cs.RangeAverageFalseRGBSelector,
    cs.FastRGBSelector,
    cs.HighContrastSelector,
    cs.CIRSelector,
    cs.CIETristimulusRGBSelector,
    cs.CameraEmulationFalseRGBSelector,
    cs.SupervisedSelectorBase,
    cs._SupervisedWindowSelectorBase,
    cs.SupervisedCIRSelector,
    cs.SupervisedWindowedSelector,
    cs.SupervisedFullSpectrumSelector,
]


@pytest.mark.parametrize("selector_cls", ALL_SELECTOR_CLASSES, ids=lambda c: c.__name__)
def test_base_normalization_keys_offered_iff_used(selector_cls: type) -> None:
    """The five base normalisation hparams appear exactly when the class uses them."""
    derived = derive_hparam_specs(selector_cls)
    offered = {name for name in cs._BASE_NORMALIZATION_KEYS if name in derived.specs}

    if selector_cls._USES_BASE_NORMALIZATION:
        assert offered == set(cs._BASE_NORMALIZATION_KEYS), (
            f"{selector_cls.__name__} uses the base normalisation but is missing "
            f"{set(cs._BASE_NORMALIZATION_KEYS) - offered} from its derived hparams"
        )
    else:
        assert offered == set(), (
            f"{selector_cls.__name__} does not use the base normalisation (renders its own "
            f"output) but derive_hparam_specs still offers {offered}, which have no effect "
            "when set"
        )


def test_fast_rgb_selector_offers_no_norm_mode() -> None:
    """FastRGBSelector renders its own output: norm_mode must not be offered."""
    derived = derive_hparam_specs(cs.FastRGBSelector)
    assert "norm_mode" not in derived.specs


@pytest.mark.parametrize(
    ("selector_cls", "fixed_names"),
    [
        (cs.NDVISelector, ("primary_nm", "secondary_nm")),
        (cs.NDWISelector, ("primary_nm", "secondary_nm")),
        (cs.NBRSelector, ("primary_nm", "secondary_nm")),
        (cs.GNDVISelector, ("primary_nm", "secondary_nm")),
        (cs.NDRESelector, ("primary_nm", "secondary_nm")),
        (cs.EVISelector, ("band_nm",)),
        (cs.EVI2Selector, ("band_nm",)),
        (cs.SAVISelector, ("band_nm",)),
        (cs.MSAVISelector, ("band_nm",)),
        (cs.CIRedEdgeSelector, ("band_nm",)),
        (cs.MCARISelector, ("band_nm",)),
        (cs.PRISelector, ("band_nm",)),
    ],
    ids=[
        "NDVISelector",
        "NDWISelector",
        "NBRSelector",
        "GNDVISelector",
        "NDRESelector",
        "EVISelector",
        "EVI2Selector",
        "SAVISelector",
        "MSAVISelector",
        "CIRedEdgeSelector",
        "MCARISelector",
        "PRISelector",
    ],
)
def test_derived_wavelengths_do_not_leak_the_base_names(
    selector_cls: type, fixed_names: tuple[str, ...]
) -> None:
    """A selector that derives its base's wavelength args does not also offer them.

    Each of these selectors computes ``primary_nm``/``secondary_nm`` (or
    ``band_nm``) from its own named wavelength hparams and fixes them explicitly
    in its own ``super().__init__(...)`` call; they must not appear a second
    time in the derived specs under the base's own parameter name.
    """
    derived = derive_hparam_specs(selector_cls)
    leaked = set(fixed_names) & set(derived.specs)
    assert not leaked, f"{selector_cls.__name__} leaks the base names {leaked}"


def _expected_defaults(derived_names: list[str], specs) -> dict[str, object]:
    """Keyword arguments built from each spec's own default, skipping required ones."""
    return {name: specs[name].default for name in derived_names if not specs[name].required}


@pytest.mark.parametrize("selector_cls", ALL_SELECTOR_CLASSES, ids=lambda c: c.__name__)
def test_every_derived_default_constructs(selector_cls: type) -> None:
    """Every offered parameter, passed at its own derived default, must construct the class.

    A ``TypeError`` here (``unexpected keyword argument`` or ``got multiple values``)
    means ``derive_hparam_specs`` offers a name the class cannot actually take as a
    constructor keyword, which must be excluded with ``HPARAM_EXCLUDE`` instead.
    Abstract classes and classes with a required parameter this probe cannot
    synthesize (``SupervisedSelectorBase`` and its subclasses need
    ``num_spectral_bands``, which has no single "right" default) are skipped; those
    classes are exercised through their own dedicated construction tests instead.
    """
    if inspect.isabstract(selector_cls):
        pytest.skip(f"{selector_cls.__name__} is abstract")
    if issubclass(selector_cls, cs.SupervisedSelectorBase):
        pytest.skip(
            f"{selector_cls.__name__} requires num_spectral_bands (no file/model needed, "
            "but no single default is meaningful); covered by "
            "test_supervised_selector_statistical_bounds.py instead"
        )

    derived = derive_hparam_specs(selector_cls)
    kwargs = _expected_defaults(list(derived.specs), derived.specs)
    try:
        selector_cls(**kwargs)
    except TypeError as exc:
        pytest.fail(
            f"{selector_cls.__name__} cannot be constructed from its own derived defaults: {exc}"
        )


def test_fast_rgb_selector_expected_specs() -> None:
    """Hand-written expected hparam specs for FastRGBSelector."""
    derived = derive_hparam_specs(cs.FastRGBSelector)
    assert set(derived.specs) == {
        "red_range",
        "green_range",
        "blue_range",
        "normalization_strength",
    }

    red_range = derived.specs["red_range"]
    assert red_range.type == "float"
    assert red_range.is_list is True
    assert red_range.default == [580.0, 650.0]
    assert red_range.required is False

    green_range = derived.specs["green_range"]
    assert green_range.type == "float"
    assert green_range.is_list is True
    assert green_range.default == [500.0, 580.0]

    blue_range = derived.specs["blue_range"]
    assert blue_range.type == "float"
    assert blue_range.is_list is True
    assert blue_range.default == [420.0, 500.0]

    normalization_strength = derived.specs["normalization_strength"]
    assert normalization_strength.type == "float"
    assert normalization_strength.is_list is False
    assert normalization_strength.default == 0.75
    assert normalization_strength.required is False


def test_ndvi_selector_expected_specs() -> None:
    """Hand-written expected hparam specs for NDVISelector."""
    derived = derive_hparam_specs(cs.NDVISelector)
    assert set(derived.specs) == {
        "nir_nm",
        "red_nm",
        "colormap_min",
        "colormap_max",
        "eps",
        "band_tolerance_nm",
    }

    nir_nm = derived.specs["nir_nm"]
    assert nir_nm.type == "float"
    assert nir_nm.default == 827.0
    assert nir_nm.required is False

    red_nm = derived.specs["red_nm"]
    assert red_nm.type == "float"
    assert red_nm.default == 668.0

    colormap_min = derived.specs["colormap_min"]
    assert colormap_min.type == "float"
    assert colormap_min.default == -0.7

    colormap_max = derived.specs["colormap_max"]
    assert colormap_max.type == "float"
    assert colormap_max.default == 0.5

    eps = derived.specs["eps"]
    assert eps.type == "float"
    assert eps.default == 1.0e-6

    band_tolerance_nm = derived.specs["band_tolerance_nm"]
    assert band_tolerance_nm.type == "float"
    assert band_tolerance_nm.default == 50.0

    # Renders its own output: none of the five base normalisation hparams leak in.
    assert not set(cs._BASE_NORMALIZATION_KEYS) & set(derived.specs)


def test_range_average_false_rgb_selector_expected_specs() -> None:
    """Hand-written expected hparam specs for RangeAverageFalseRGBSelector."""
    derived = derive_hparam_specs(cs.RangeAverageFalseRGBSelector)
    assert set(derived.specs) == {
        "red_range",
        "green_range",
        "blue_range",
        "norm_mode",
        "apply_gamma",
        "freeze_running_bounds_after_frames",
        "running_warmup_frames",
        "normalize_output",
    }

    red_range = derived.specs["red_range"]
    assert red_range.type == "float"
    assert red_range.is_list is True
    assert red_range.default == [580.0, 650.0]

    green_range = derived.specs["green_range"]
    assert green_range.default == [500.0, 580.0]

    blue_range = derived.specs["blue_range"]
    assert blue_range.default == [420.0, 500.0]

    norm_mode = derived.specs["norm_mode"]
    assert norm_mode.type == "enum"
    assert norm_mode.default == "running"
    assert set(norm_mode.choices) == {"per_frame", "running", "statistical"}

    apply_gamma = derived.specs["apply_gamma"]
    assert apply_gamma.type == "bool"
    assert apply_gamma.default is True

    freeze = derived.specs["freeze_running_bounds_after_frames"]
    assert freeze.type == "int"
    assert freeze.default == 20
    assert freeze.nullable is True

    warmup = derived.specs["running_warmup_frames"]
    assert warmup.type == "int"
    assert warmup.default == 10

    normalize_output = derived.specs["normalize_output"]
    assert normalize_output.type == "bool"
    assert normalize_output.default is True
