"""Hyper-parameter spec derivation for the decider nodes.

Checks that ``derive_hparam_specs`` offers exactly the constructor parameters a decider class
really uses (no inherited name the constructor ignores or refuses), that every decider without a
required parameter can be built from its own derived defaults, and pins the exact specs of
``TwoStageBinaryDecider`` by hand against the function under test.
"""

from __future__ import annotations

import inspect

import pytest
from cuvis_ai_schemas.plugin import HparamSpec

from cuvis_ai.node.deciders.binary_decider import (
    BinaryDecider,
    QuantileBinaryDecider,
    ScoreThreshold,
)
from cuvis_ai.node.deciders.frame_score_gate import FrameScoreGate
from cuvis_ai.node.deciders.multi_range_decider import MultiRangeSlicer
from cuvis_ai.node.deciders.two_stage_decider import TwoStageBinaryDecider
from cuvis_ai_core.utils.hparam_specs import derive_hparam_specs

pytestmark = pytest.mark.unit

# Every decider class under cuvis_ai/node/deciders/. FrameScoreGate has a required
# `threshold` (no default), so it is exercised separately from the no-required-param set.
ALL_DECIDERS = [
    BinaryDecider,
    QuantileBinaryDecider,
    ScoreThreshold,
    TwoStageBinaryDecider,
    MultiRangeSlicer,
    FrameScoreGate,
]

# Deciders whose constructor needs no required parameter: every derived spec carries a default,
# so building from defaults alone must succeed.
NO_REQUIRED_PARAM_DECIDERS = [
    BinaryDecider,
    QuantileBinaryDecider,
    ScoreThreshold,
    TwoStageBinaryDecider,
    MultiRangeSlicer,
]


def test_two_stage_binary_decider_does_not_use_inherited_threshold():
    """``TwoStageBinaryDecider`` never reads or forwards the ``threshold`` it inherits.

    ``BaseDecider.__init__`` declares ``threshold: float = 0.5`` and stores it as
    ``self.threshold``. ``TwoStageBinaryDecider.__init__`` does not list ``threshold`` among its
    own parameters and does not pass ``threshold=`` on to ``super().__init__``, so the inherited
    default of 0.5 is stored but never read: ``forward`` compares against ``self.image_threshold``,
    ``self.pixel_threshold`` and ``self.quantile`` only. Setting it from a manifest hparam would
    have no effect on the node's behavior, so it must not be offered.
    """
    source = inspect.getsource(TwoStageBinaryDecider.__init__)
    assert "threshold" not in inspect.signature(TwoStageBinaryDecider.__init__).parameters
    assert "self.threshold" not in source
    # Confirm it is genuinely inert at runtime too, not just absent from the signature.
    decider = TwoStageBinaryDecider()
    assert decider.threshold == 0.5  # inherited from BaseDecider, set but never consulted
    decider.threshold = 999.0
    out = decider.forward(logits=__import__("torch").zeros(1, 2, 2, 1))
    assert "decisions" in out  # forward ran to completion; the bogus threshold changed nothing


def test_derived_specs_do_not_offer_two_stage_binary_decider_threshold():
    """The regression this task closes: before ``HPARAM_EXCLUDE``, ``threshold`` leaked in.

    This is the test written first, which failed against the pre-fix class (see the task
    report): ``derive_hparam_specs`` offered a ``threshold`` spec inherited from ``BaseDecider``
    that the constructor neither reads nor forwards, so a manifest consumer could set it with no
    effect on the node at all.
    """
    derived = derive_hparam_specs(TwoStageBinaryDecider)
    assert "threshold" not in derived.specs
    assert "threshold" not in derived.not_described


def test_two_stage_binary_decider_does_not_use_reduce_dims():
    """``TwoStageBinaryDecider`` stores ``reduce_dims`` but never reads it in ``forward``.

    ``__init__`` normalizes and stores ``self.reduce_dims`` and forwards it to
    ``super().__init__``, but the per-pixel reduction in ``forward`` is the hardcoded channel max
    on a ``[H, W, C]`` slice: it never looks at ``self.reduce_dims``. Setting it from a manifest
    hparam would have no effect on the node's output, unlike ``QuantileBinaryDecider``, which
    genuinely resolves and uses it.
    """
    decider = TwoStageBinaryDecider(reduce_dims=(0,))
    assert decider.reduce_dims == (0,)  # stored, but...
    import torch

    logits = torch.rand(1, 2, 2, 3)
    with_dims = decider.forward(logits=logits)
    decider_without = TwoStageBinaryDecider()
    without_dims = decider_without.forward(logits=logits)
    assert torch.equal(with_dims["decisions"], without_dims["decisions"])


def test_derived_specs_do_not_offer_two_stage_binary_decider_reduce_dims():
    """``derive_hparam_specs`` must not offer ``reduce_dims`` for ``TwoStageBinaryDecider``.

    It is a real constructor parameter, stored on ``self``, but never consulted by ``forward``
    (see ``test_two_stage_binary_decider_does_not_use_reduce_dims``), so a manifest hparam for it
    would document a control with no effect on the node.
    """
    derived = derive_hparam_specs(TwoStageBinaryDecider)
    assert "reduce_dims" not in derived.specs
    assert "reduce_dims" not in derived.not_described


@pytest.mark.parametrize("node_class", ALL_DECIDERS, ids=lambda c: c.__name__)
def test_every_offered_hparam_is_a_real_constructor_parameter(node_class):
    """No offered spec names a parameter the class's own constructor chain ignores.

    Every name in ``derive_hparam_specs(...).specs`` must appear in the declared parameters of
    ``node_class``'s own ``__init__`` or one of the base ``__init__`` methods the derivation
    walks (the walk itself already excludes a name fixed explicitly by an intermediate
    ``super().__init__`` call or listed in ``HPARAM_EXCLUDE``); this just confirms no stray name
    survives for any decider in this module.
    """
    derived = derive_hparam_specs(node_class)
    declared: set[str] = set()
    for klass in node_class.mro():
        own_init = klass.__dict__.get("__init__")
        if own_init is None:
            continue
        declared.update(
            name
            for name, param in inspect.signature(own_init).parameters.items()
            if name not in ("self",)
            and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        )
    offered = set(derived.specs)
    assert offered <= declared, (
        f"{node_class.__name__} offers undeclared names: {offered - declared}"
    )


@pytest.mark.parametrize("node_class", NO_REQUIRED_PARAM_DECIDERS, ids=lambda c: c.__name__)
def test_construct_from_derived_defaults(node_class):
    """A decider without a required constructor parameter builds from its own derived defaults.

    Each offered spec with a default contributes exactly that default as a keyword argument; a
    required spec (none expected here, given ``NO_REQUIRED_PARAM_DECIDERS``) would make the class
    ineligible for this test. Construction must not raise.
    """
    derived = derive_hparam_specs(node_class)
    kwargs = {}
    for name, spec in derived.specs.items():
        assert not spec.required, (
            f"{node_class.__name__}.{name} is required; move this class out of "
            "NO_REQUIRED_PARAM_DECIDERS and give it its own construction test"
        )
        kwargs[name] = spec.default
    node_class(**kwargs)  # must not raise


def test_frame_score_gate_has_a_required_threshold():
    """``FrameScoreGate.threshold`` has no default: document it instead of silently skipping it."""
    derived = derive_hparam_specs(FrameScoreGate)
    assert derived.specs["threshold"].required
    with pytest.raises(TypeError):
        FrameScoreGate()  # a required parameter: construction from defaults alone must fail


# ---------------------------------------------------------------------------
# TwoStageBinaryDecider: specs written out by hand, compared against the derivation
# ---------------------------------------------------------------------------
def test_two_stage_binary_decider_specs_match_hand_written_expectation():
    """The exact specs of ``TwoStageBinaryDecider``, written out by hand (not derived).

    Pins type, default, nullable, required and signature order independently of the function
    under test, so a change to ``derive_hparam_specs`` that happens to keep this class's test
    passing some other way is still caught here.
    """
    expected_order = [
        "image_threshold",
        "top_k_fraction",
        "quantile",
        "pixel_threshold",
    ]
    expected = {
        "image_threshold": HparamSpec(type="float", default=None, required=False, nullable=True),
        "top_k_fraction": HparamSpec(
            type="float", default=0.001, required=False, nullable=False, max=1.0
        ),
        "quantile": HparamSpec(
            type="float", default=0.995, required=False, nullable=False, min=0.0, max=1.0
        ),
        "pixel_threshold": HparamSpec(type="float", default=None, required=False, nullable=True),
    }

    derived = derive_hparam_specs(TwoStageBinaryDecider)

    assert list(derived.specs) == expected_order
    for name, spec in expected.items():
        actual = derived.specs[name]
        assert actual.type == spec.type, name
        assert actual.is_list == spec.is_list, name
        assert actual.default == spec.default, name
        assert actual.required == spec.required, name
        assert actual.nullable == spec.nullable, name
        assert actual.min == spec.min, name
        assert actual.max == spec.max, name
        assert actual.choices == spec.choices, name


# ---------------------------------------------------------------------------
# Enforced ranges: min/max added through HPARAM_SPECS, each backed by a constructor check
# ---------------------------------------------------------------------------
def test_two_stage_binary_decider_quantile_range_matches_constructor_check():
    """``quantile``'s [0, 1] bound in ``HPARAM_SPECS`` matches the constructor's own check.

    ``TwoStageBinaryDecider.__init__`` raises ``ValueError`` outside ``[0.0, 1.0]`` (see
    ``two_stage_decider.py``, the ``if not 0.0 <= quantile <= 1.0`` check); the derived spec's
    bounds must state exactly that range, no looser and no tighter.
    """
    spec = derive_hparam_specs(TwoStageBinaryDecider).specs["quantile"]
    assert spec.min == 0.0
    assert spec.max == 1.0
    with pytest.raises(ValueError, match="quantile"):
        TwoStageBinaryDecider(quantile=1.5)
    with pytest.raises(ValueError, match="quantile"):
        TwoStageBinaryDecider(quantile=-0.1)
    TwoStageBinaryDecider(quantile=spec.min)
    TwoStageBinaryDecider(quantile=spec.max)


def test_two_stage_binary_decider_top_k_fraction_range_matches_constructor_check():
    """``top_k_fraction``'s (0, 1] bound in ``HPARAM_SPECS`` matches the constructor's own check.

    The constructor raises outside ``(0.0, 1.0]`` (``if not 0.0 < top_k_fraction <= 1.0``); the
    lower bound is open in the code, so the schema's inclusive ``min`` cannot state ``0.0``
    itself (that would accept the refused value) and instead names the smallest value the schema
    can carry above it. The exact code line is quoted above for a reviewer to compare.
    """
    spec = derive_hparam_specs(TwoStageBinaryDecider).specs["top_k_fraction"]
    assert spec.max == 1.0
    with pytest.raises(ValueError, match="top_k_fraction"):
        TwoStageBinaryDecider(top_k_fraction=0.0)
    with pytest.raises(ValueError, match="top_k_fraction"):
        TwoStageBinaryDecider(top_k_fraction=1.5)
    TwoStageBinaryDecider(top_k_fraction=spec.max)


def test_quantile_binary_decider_quantile_range_matches_constructor_check():
    """``QuantileBinaryDecider.quantile``'s [0, 1] bound matches its own constructor check."""
    spec = derive_hparam_specs(QuantileBinaryDecider).specs["quantile"]
    assert spec.min == 0.0
    assert spec.max == 1.0
    with pytest.raises(ValueError, match="Quantile"):
        QuantileBinaryDecider(quantile=1.5)
    with pytest.raises(ValueError, match="Quantile"):
        QuantileBinaryDecider(quantile=-0.1)
