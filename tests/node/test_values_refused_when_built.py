"""Values that built a node and then failed, or misled, when the node was fitted or run.

Each is refused when the node is built, so a pipeline that carries one stops at load and
not in the middle of a run, and the manifest can state the limit a form has to keep.
"""

from __future__ import annotations

import inspect

import pytest
import torch
import yaml
from matplotlib.colors import ListedColormap

from cuvis_ai.node.anomaly.lad_detector import LADGlobal
from cuvis_ai.node.anomaly.rx_detector import RXGlobal
from cuvis_ai.node.anomaly.subspace_distances import SubspaceDistances
from cuvis_ai.node.anomaly_visualization import (
    ChannelSelectorFalseRGBViz,
    ChannelWeightsViz,
    ScoreHeatmapVisualizer,
    TrackingOverlayNode,
)
from cuvis_ai.node.channel_mixer import ConcreteChannelMixer, LearnableChannelMixer
from cuvis_ai.node.channel_selector import (
    EVISelector,
    NDVISelector,
    SoftChannelSelector,
    SupervisedCIRSelector,
    SupervisedFullSpectrumSelector,
    TopKIndices,
)
from cuvis_ai.node.clustering.gmm import GaussianMixtureClusterer
from cuvis_ai.node.clustering.kmeans import KMeansClusterer
from cuvis_ai.node.colormap import ClassMapToRGB
from cuvis_ai.node.compositing import LegendStrip, TitleOverlay
from cuvis_ai.node.deciders.simca_decision import SIMCADecision
from cuvis_ai.node.dimensionality_reduction import PCA
from cuvis_ai.node.losses import (
    AnomalyBCEWithLogits,
    CrossEntropyLoss,
    DiceLoss,
    DistinctnessLoss,
    ForegroundContrastLoss,
    MSEReconstructionLoss,
    OHEMCrossEntropyLoss,
    SelectorEntropyRegularizer,
)
from cuvis_ai.node.mask_ops import MaskComposite
from cuvis_ai.node.metrics import AnomalyDetectionMetrics, SelectorEntropyMetric
from cuvis_ai.node.normalization import MinMaxNormalizer, PercentileNormalizer, PerPixelUnitNorm
from cuvis_ai.node.occlusion import PoissonCubeOcclusionNode, PoissonOcclusionNode
from cuvis_ai.node.patch_inference import PatchSampler
from cuvis_ai.node.pipeline_visualization import PipelineComparisonVisualizer
from cuvis_ai.node.preprocessors import BBoxRoiCropNode
from cuvis_ai.node.pretreatments.continuum_removal import ContinuumRemoval
from cuvis_ai.node.pretreatments.crosstalk import BandCrosstalkCorrector
from cuvis_ai.node.pretreatments.logarithm import Logarithm
from cuvis_ai.node.pretreatments.savitzky_golay import SavitzkyGolay
from cuvis_ai.node.pretreatments.standardize import Standardize
from cuvis_ai.node.spectral_angle_mapper import SpectralAngleMapper
from cuvis_ai.node.spectrum_plot import SpectraPlot, SpectrumPlotNode
from cuvis_ai.node.svm import OneClassSVMDetector
from cuvis_ai.node.unmixing.nmf import NMFUnmixing
from cuvis_ai_core.utils.hparam_specs import derive_hparam_specs

pytestmark = pytest.mark.unit

ENTRIES = [["a", [255, 0, 0]], ["b", [0, 255, 0]]]
INT32_MAX = 2**31 - 1
SEED_MAX = 2**32 - 1
MIXER = {"input_channels": 4, "output_channels": 3}
BANDS = {"num_spectral_bands": 5}
PLOT = {"wavelengths": [500.0, 700.0, 900.0], "reference_wavelengths": [500.0, 700.0, 900.0]}

# class, the keyword arguments, the parameter the refusal has to name
REFUSED = [
    # no thresholds: a perfect ranking scored an average precision of -0.0
    (AnomalyDetectionMetrics, {"ap_thresholds": 0}, "ap_thresholds"),
    (AnomalyDetectionMetrics, {"ap_thresholds": 1}, "ap_thresholds"),
    # a fraction got past the count check and failed inside torchmetrics
    (AnomalyDetectionMetrics, {"ap_thresholds": 2.9}, "ap_thresholds"),
    # torch.topk refused the count on the first weights it saw
    (TopKIndices, {"k": -1}, "k"),
    # torch checks a loss's reduction only when the loss is computed
    (AnomalyBCEWithLogits, {"reduction": "median"}, "reduction"),
    (MSEReconstructionLoss, {"reduction": "median"}, "reduction"),
    # the label map is int32
    (MaskComposite, {"labels": [INT32_MAX + 1, 2]}, "labels"),
    # matplotlib refused the name when the first heatmap was drawn
    (ScoreHeatmapVisualizer, {"cmap": "no-such-colormap"}, "cmap"),
    # the blend refused the factor on the first frame with a mask
    (TrackingOverlayNode, {"alpha": -0.1}, "alpha"),
    (TrackingOverlayNode, {"alpha": 1.5}, "alpha"),
    # a boolean converts to 1.0 or 0.0 (`alpha: true` in a YAML)
    (TrackingOverlayNode, {"alpha": True}, "alpha"),
    # the swatch is 4 pixels shorter than its tile, and PIL draws no negative box
    (LegendStrip, {"entries": ENTRIES, "tile_height_px": 3}, "tile_height_px"),
    (LegendStrip, {"entries": ENTRIES, "swatch_width_px": -1}, "swatch_width_px"),
    # PIL draws a colour of three or four channels; TitleOverlay adds its own alpha, so it
    # takes three
    (LegendStrip, {"entries": ENTRIES, "background_color": [0.1, 0.1]}, "background_color"),
    (LegendStrip, {"entries": ENTRIES, "text_color": [240, 240]}, "text_color"),
    (LegendStrip, {"entries": ENTRIES, "dim_text_color": [110] * 5}, "dim_text_color"),
    (TitleOverlay, {"text_color": [255, 255]}, "text_color"),
    (TitleOverlay, {"box_color": [0, 0, 0, 0]}, "box_color"),
    # a class colour is matched against the RGB label image: a pair failed to unpack on the
    # first frame with labels
    (LegendStrip, {"entries": [["a", [255, 0]]]}, "entries"),
    (LegendStrip, {"entries": [*ENTRIES, ["c", [0, 0, 255, 255]]]}, "entries"),
    # the palette fills an RGB image: four channels gave a four-channel label_rgb on a port
    # that declares three
    (ClassMapToRGB, {"palette": [[255, 0, 0], [0, 0, 255, 255]]}, "palette"),
    (ClassMapToRGB, {"palette": [[255, 0]]}, "palette"),
    # a colour that is no sequence raised a TypeError without the parameter's name
    (ClassMapToRGB, {"palette": [5, 6]}, "palette"),
    (TitleOverlay, {"text_color": 5}, "text_color"),
    # text, a mapping and a set can have three items and still be no colour
    (TitleOverlay, {"text_color": "abc"}, "text_color"),
    (TitleOverlay, {"text_color": {"r": 1, "g": 2, "b": 3}}, "text_color"),
    (TitleOverlay, {"box_color": {1, 2, 3}}, "box_color"),
    (LegendStrip, {"entries": [["a", 5]]}, "entries"),
    # a channel outside the colour's scale gave label colours outside [0, 1] without an
    # error, or a draw PIL refuses; a channel that is no number has no colour either
    (ClassMapToRGB, {"palette": [[300, 0, 0]]}, "palette"),
    (ClassMapToRGB, {"palette": [[0, -5, 0]]}, "palette"),
    (TitleOverlay, {"box_color": [0, 0, 256]}, "box_color"),
    (LegendStrip, {"entries": ENTRIES, "text_color": [240, 240, 300]}, "text_color"),
    (LegendStrip, {"entries": ENTRIES, "dim_text_color": [110, "x", 110]}, "dim_text_color"),
    (LegendStrip, {"entries": [["a", [255, 0, -1]]]}, "entries"),
    # the background is a fraction of full intensity, so 255 is far outside it
    (LegendStrip, {"entries": ENTRIES, "background_color": [0.1, 0.1, 1.5]}, "background"),
    (LegendStrip, {"entries": ENTRIES, "background_color": [0, 0, 0, 255]}, "background"),
    # a channel that is text and no number built and then failed in the int conversion
    # without the name
    (TitleOverlay, {"text_color": ["red", 0, 0]}, "text_color"),
    (ClassMapToRGB, {"palette": [["red", 0, 0]]}, "palette"),
    # a negative crop side failed in torch on the first box, another count of sides when
    # the size was unpacked
    (BBoxRoiCropNode, {"output_size": [-1, 128]}, "output_size"),
    (BBoxRoiCropNode, {"output_size": [256, -1]}, "output_size"),
    # a side of 0 gave an empty crop that every later node received
    (BBoxRoiCropNode, {"output_size": [0, 128]}, "output_size"),
    (BBoxRoiCropNode, {"output_size": [256, 0]}, "output_size"),
    (BBoxRoiCropNode, {"output_size": [256]}, "output_size"),
    (BBoxRoiCropNode, {"output_size": [256, 128, 64]}, "output_size"),
    # a number, None or text is no pair of sides, and a side that is no integer has no
    # size: each raised a TypeError or a conversion error that did not name the parameter
    (BBoxRoiCropNode, {"output_size": 256}, "output_size"),
    (BBoxRoiCropNode, {"output_size": None}, "output_size"),
    (BBoxRoiCropNode, {"output_size": "ab"}, "output_size"),
    (BBoxRoiCropNode, {"output_size": ["one", 128]}, "output_size"),
    # a fraction passed an int() check, was stored as it was and failed in torch on the
    # first batch without boxes
    (BBoxRoiCropNode, {"output_size": [2.5, 2]}, "output_size"),
    (BBoxRoiCropNode, {"output_size": [True, 2]}, "output_size"),
    # the same for the logging interval, the modulus of the first logging decision
    (ChannelWeightsViz, {"log_every_n_batches": 1.5}, "log_every_n_batches"),
    (PipelineComparisonVisualizer, {"log_every_n_batches": "1.5"}, "log_every_n_batches"),
    # a layer without channels built and failed in the first convolution
    (LearnableChannelMixer, {**MIXER, "output_channels": 0}, "output_channels"),
    (LearnableChannelMixer, {**MIXER, "input_channels": 0}, "input_channels"),
    (LearnableChannelMixer, {**MIXER, "reduction_scheme": [4, 0, 3]}, "reduction_scheme"),
    # the logarithm of a negative number: every output was NaN while training
    (ConcreteChannelMixer, {"input_channels": 4, "eps": -1.0}, "eps"),
    (SoftChannelSelector, {"n_select": 2, "input_channels": 4, "eps": -1.0}, "eps"),
    # a division by the temperature, at the start or once the schedule reaches its floor
    (SoftChannelSelector, {"n_select": 2, "input_channels": 4, "temperature_init": 0.0}, "temp"),
    (
        SoftChannelSelector,
        {"n_select": 2, "input_channels": 4, "temperature_min": 0.0},
        "temperature_min",
    ),
    # NaN is never at or below 0, and infinity passes the same check; a boolean converts
    # to 1.0 or 0.0 (`temperature_init: true` in a YAML)
    *(
        (SoftChannelSelector, {"n_select": 2, "input_channels": 4, name: value}, name)
        for name in ("temperature_init", "temperature_min")
        for value in (float("nan"), float("inf"), True)
    ),
    # positive, but 0 in the float32 of the logits: every weight was NaN at once
    *(
        (SoftChannelSelector, {"n_select": 2, "input_channels": 4, name: 1e-50}, name)
        for name in ("temperature_init", "temperature_min")
    ),
    *(
        (node_class, {name: value}, name)
        for node_class, name in (
            (GaussianMixtureClusterer, "reg_covar"),
            (OneClassSVMDetector, "gamma"),
        )
        for value in (float("nan"), float("inf"), True)
    ),
    # scikit-learn checks its parameters when the node is fitted
    (KMeansClusterer, {"n_clusters": 0}, "n_clusters"),
    (KMeansClusterer, {"init": "no-such-init"}, "init"),
    (KMeansClusterer, {"n_init": 0}, "n_init"),
    (KMeansClusterer, {"max_iter": 0}, "max_iter"),
    (KMeansClusterer, {"random_state": -1}, "random_state"),
    # a negative cap dropped that many pixels of the draw instead of limiting it
    (KMeansClusterer, {"max_fit_pixels": -1}, "max_fit_pixels"),
    (KMeansClusterer, {"random_state": SEED_MAX + 1}, "random_state"),
    (GaussianMixtureClusterer, {"n_components": 0}, "n_components"),
    (GaussianMixtureClusterer, {"reg_covar": -1.0}, "reg_covar"),
    (GaussianMixtureClusterer, {"max_iter": -1}, "max_iter"),
    (GaussianMixtureClusterer, {"n_init": 0}, "n_init"),
    (GaussianMixtureClusterer, {"random_state": -1}, "random_state"),
    (NMFUnmixing, {"n_components": 0}, "n_components"),
    (NMFUnmixing, {"init": "custom"}, "init"),
    # the solver the node uses takes the Frobenius loss alone
    (NMFUnmixing, {"beta_loss": "kullback-leibler"}, "beta_loss"),
    (NMFUnmixing, {"max_iter": 0}, "max_iter"),
    (NMFUnmixing, {"random_state": -1}, "random_state"),
    # the scoring in forward is written for the RBF kernel
    (OneClassSVMDetector, {"kernel": "linear"}, "kernel"),
    (OneClassSVMDetector, {"nu": 0.0}, "nu"),
    (OneClassSVMDetector, {"nu": 1.5}, "nu"),
    # scikit-learn takes a nu of 1 and then finds no finite offset, whatever the data
    (OneClassSVMDetector, {"nu": 1.0}, "nu"),
    (OneClassSVMDetector, {"gamma": "no-such-preset"}, "gamma"),
    (OneClassSVMDetector, {"gamma": -1.0}, "gamma"),
    # an RBF kernel of gamma 0 is 1 for every pair: every pixel gets the same score
    (OneClassSVMDetector, {"gamma": 0.0}, "gamma"),
    # the fit takes one weight each for the Fisher score, the AUC and the mutual information
    (SupervisedFullSpectrumSelector, {**BANDS, "score_weights": [1.0, 1.0]}, "score_weights"),
    (SupervisedCIRSelector, {**BANDS, "score_weights": [1.0, 1.0, 1.0, 1.0]}, "score_weights"),
    # a number or None raised a TypeError without the name; text of three letters built
    (SupervisedFullSpectrumSelector, {**BANDS, "score_weights": 5}, "score_weights"),
    (SupervisedFullSpectrumSelector, {**BANDS, "score_weights": None}, "score_weights"),
    (SupervisedFullSpectrumSelector, {**BANDS, "score_weights": "abc"}, "score_weights"),
    # an item that is no number failed at fit; NaN or infinity gave NaN band scores, and a
    # boolean weighed as 1.0
    (SupervisedFullSpectrumSelector, {**BANDS, "score_weights": [1, "a", 1]}, "score_weights"),
    (SupervisedFullSpectrumSelector, {**BANDS, "score_weights": [1, 1, "nan"]}, "score_weights"),
    (SupervisedFullSpectrumSelector, {**BANDS, "score_weights": ["1e309", 1, 1]}, "score_weights"),
    (SupervisedFullSpectrumSelector, {**BANDS, "score_weights": [True, 1, 1]}, "score_weights"),
    # an integer too large for a float raised an OverflowError without the name
    (SupervisedFullSpectrumSelector, {**BANDS, "score_weights": [10**400, 1, 1]}, "score_weights"),
    (ClassMapToRGB, {"palette": [[10**400, 0, 0]]}, "palette"),
    # a size past 64 bits built and failed in torch on the first batch
    (BBoxRoiCropNode, {"output_size": [10**400, 128]}, "output_size"),
    (BBoxRoiCropNode, {"output_size": [1e300, 128]}, "output_size"),
    (ChannelWeightsViz, {"log_every_n_batches": 2**63}, "log_every_n_batches"),
    # None or a number failed in list() with a TypeError that did not name the parameter
    (LegendStrip, {"entries": None}, "entries"),
    (LegendStrip, {"entries": 5}, "entries"),
    # text, a mapping or a row that is no (label, colour) pair failed to unpack, unnamed
    (LegendStrip, {"entries": "ab"}, "entries"),
    (LegendStrip, {"entries": {"a": [255, 0, 0]}}, "entries"),
    (LegendStrip, {"entries": [["a"]]}, "entries"),
    (LegendStrip, {"entries": [["a", [255, 0, 0], "x"]]}, "entries"),
    # finite in Python, but infinity or 0 in the float32 of the fitted model: every score
    # was NaN, or every pixel scored the same
    (OneClassSVMDetector, {"gamma": 1e40}, "gamma"),
    (OneClassSVMDetector, {"gamma": "1e40"}, "gamma"),
    (OneClassSVMDetector, {"gamma": 1e-50}, "gamma"),
    # text that is no preset and no number
    (OneClassSVMDetector, {"gamma": "nan"}, "gamma"),
    (OneClassSVMDetector, {"gamma": "Scale"}, "gamma"),
    # below 4 dots per inch a label of 10 points has no pixel, and matplotlib could not
    # set its font on the first frame
    (SpectraPlot, {"dpi": 3}, "dpi"),
    (SpectrumPlotNode, {**PLOT, "dpi": 3}, "dpi"),
    # matplotlib refused the colour when the first frame was drawn
    (SpectrumPlotNode, {**PLOT, "tracked_color": "no-such-colour"}, "tracked_color"),
    (SpectrumPlotNode, {**PLOT, "reference_color": "no-such-colour"}, "reference_color"),
    (SpectrumPlotNode, {**PLOT, "bg_color": "no-such-colour"}, "bg_color"),
    (SpectraPlot, {"fg_color": "no-such-colour"}, "fg_color"),
    (SpectraPlot, {"palette": [[255, 0]]}, "palette"),
    (SpectraPlot, {"palette": [[256, 0, 0]]}, "palette"),
    # an entry that is no sequence, or text, failed in the int conversion without the name
    (SpectraPlot, {"palette": [5, 6]}, "palette"),
    (SpectraPlot, {"palette": ["abc"]}, "palette"),
    # a polynomial without a term: the filter returned a cube of zeros
    (SavitzkyGolay, {"polyorder": -1}, "polyorder"),
    # a boolean or a fraction: True made class 1 void (int() in the two cross-entropy losses, a
    # comparison in DiceLoss), int(2.5) made id 2 void
    (OHEMCrossEntropyLoss, {"ignore_index": True}, "ignore_index"),
    (OHEMCrossEntropyLoss, {"ignore_index": 2.5}, "ignore_index"),
    (CrossEntropyLoss, {"ignore_index": True}, "ignore_index"),
    (CrossEntropyLoss, {"ignore_index": 2.5}, "ignore_index"),
    (DiceLoss, {"ignore_index": True}, "ignore_index"),
    (DiceLoss, {"ignore_index": 2.5}, "ignore_index"),
    (PatchSampler, {"ignore_index": True}, "ignore_index"),
    (PatchSampler, {"ignore_index": 2.5}, "ignore_index"),
    # only DiceLoss has a mask without void pixels; int(None) raised a TypeError here
    (OHEMCrossEntropyLoss, {"ignore_index": None}, "ignore_index"),
    (CrossEntropyLoss, {"ignore_index": None}, "ignore_index"),
    # a fraction was cut to the integer below it, and `true` gave one component, so the
    # node built a model of another size than the YAML names
    (SubspaceDistances, {"n_components": 0}, "n_components"),
    (SubspaceDistances, {"n_components": 2.5}, "n_components"),
    (SubspaceDistances, {"n_components": True}, "n_components"),
    # the limit is the 1 - alpha quantile: infinite at 0, zero at 1
    (SIMCADecision, {"alpha": 0.0}, "alpha"),
    (SIMCADecision, {"alpha": 1.0}, "alpha"),
    (SIMCADecision, {"alpha": True}, "alpha"),
    (SIMCADecision, {"alpha": float("nan")}, "alpha"),
    # no number at all: the conversion raised a TypeError, or a ValueError without the name
    (SIMCADecision, {"alpha": None}, "alpha"),
    (SIMCADecision, {"alpha": "abc"}, "alpha"),
]


def _case_id(value: object) -> str:
    # cut, since an integer too large for a float has 401 digits
    return getattr(value, "__name__", str(value)[:80])


@pytest.mark.parametrize(("node_class", "kwargs", "named"), REFUSED, ids=_case_id)
def test_a_value_that_failed_on_the_first_batch_is_refused_when_built(
    node_class: type, kwargs: dict, named: str
) -> None:
    with pytest.raises(ValueError, match=named):
        node_class(**kwargs)


# class, keyword arguments that have to keep building
STILL_BUILDS = [
    (AnomalyBCEWithLogits, {"reduction": "none"}),
    (AnomalyBCEWithLogits, {"reduction": "sum"}),
    (MSEReconstructionLoss, {"reduction": "none"}),
    (MSEReconstructionLoss, {"reduction": "sum"}),
    (AnomalyDetectionMetrics, {"ap_thresholds": 2}),
    # the forms torchmetrics takes besides a count: exact curve, and a grid of one's own
    (AnomalyDetectionMetrics, {"ap_thresholds": None}),
    (AnomalyDetectionMetrics, {"ap_thresholds": [0.0, 0.5, 1.0]}),
    # matplotlib's default colormap, and a colormap object
    (ScoreHeatmapVisualizer, {"cmap": None}),
    (ScoreHeatmapVisualizer, {"cmap": ListedColormap(["black", "white"])}),
    (LearnableChannelMixer, {"input_channels": 1, "output_channels": 1}),
    (LearnableChannelMixer, {**MIXER, "reduction_scheme": [4, 1, 3]}),
    (ConcreteChannelMixer, {"input_channels": 4, "eps": 0.0}),
    (KMeansClusterer, {"n_clusters": 1, "init": "random", "n_init": 1, "max_iter": 1}),
    (KMeansClusterer, {"random_state": SEED_MAX}),
    (GaussianMixtureClusterer, {"n_components": 1, "reg_covar": 0.0, "max_iter": 0}),
    (NMFUnmixing, {"n_components": 1, "init": "nndsvdar", "max_iter": 1}),
    (OneClassSVMDetector, {"nu": 0.99, "gamma": "auto"}),
    (OneClassSVMDetector, {"gamma": 1e-3}),
    (BBoxRoiCropNode, {"output_size": [1, 1]}),
    (SoftChannelSelector, {"n_select": 2, "input_channels": 4, "temperature_min": 1e-3}),
    (SoftChannelSelector, {"n_select": 2, "input_channels": 4, "temperature_min": 1e-30}),
    # PIL and matplotlib take an alpha channel too
    (LegendStrip, {"entries": ENTRIES, "background_color": [0.1, 0.1, 0.1, 1.0]}),
    (LegendStrip, {"entries": ENTRIES, "text_color": [240, 240, 240, 255]}),
    (SpectraPlot, {"palette": [[255, 0, 0, 128]]}),
    (SavitzkyGolay, {"polyorder": 0}),
    # a void label written as a whole float or as text, as a YAML form may give it
    (OHEMCrossEntropyLoss, {"ignore_index": 255.0}),
    (OHEMCrossEntropyLoss, {"ignore_index": "255"}),
    (CrossEntropyLoss, {"ignore_index": 255.0}),
    (CrossEntropyLoss, {"ignore_index": "255"}),
    (DiceLoss, {"ignore_index": 255.0}),
    (DiceLoss, {"ignore_index": "255"}),
    (PatchSampler, {"ignore_index": 255.0}),
    (PatchSampler, {"ignore_index": "255"}),
    # DiceLoss without a void label
    (DiceLoss, {"ignore_index": None}),
    (SupervisedFullSpectrumSelector, {**BANDS, "score_weights": [0.0, 0.0, 1.0]}),
    # the other ways matplotlib takes a colour: a hex code, a grey level
    (SpectrumPlotNode, {**PLOT, "tracked_color": "#ff8800", "bg_color": "0.2"}),
    (SpectraPlot, {"palette": [[0, 0, 0], [255, 255, 255]], "fg_color": "#202020"}),
    # the limits of each colour's scale
    (ClassMapToRGB, {"palette": [[0, 0, 0], [255, 255, 255]]}),
    (TitleOverlay, {"text_color": [0, 0, 0], "box_color": [255, 255, 255]}),
    (LegendStrip, {"entries": [["a", [0, 0, 0]]], "background_color": [0.0, 0.0, 1.0]}),
    (LegendStrip, {"entries": ENTRIES, "text_color": (0, 0, 0), "dim_text_color": [255] * 3}),
    # a tuple of sides and of weights, as the defaults are written
    (BBoxRoiCropNode, {"output_size": (256, 128)}),
    (SupervisedFullSpectrumSelector, {**BANDS, "score_weights": (1.0, 0.5, 0.0)}),
    # a negative weight counts a score against a band; a weight written as text is a number
    (SupervisedFullSpectrumSelector, {**BANDS, "score_weights": [-1.0, "1e-1", 2]}),
    # the smallest model, a whole number written as text or as a float, and an alpha that
    # PyYAML reads as text
    (SubspaceDistances, {"n_components": 1}),
    (SubspaceDistances, {"n_components": "3"}),
    (SubspaceDistances, {"n_components": 3.0}),
    (SIMCADecision, {"alpha": "1e-3"}),
]


@pytest.mark.parametrize(("node_class", "kwargs"), STILL_BUILDS, ids=_case_id)
def test_a_value_on_the_limit_or_of_another_form_still_builds(
    node_class: type, kwargs: dict
) -> None:
    node_class(**kwargs)


def test_top_k_of_zero_still_returns_no_index() -> None:
    out = TopKIndices(k=0).forward(weights=torch.ones(3))
    assert out["indices"].numel() == 0


def test_the_largest_label_still_reaches_the_label_map() -> None:
    node = MaskComposite(labels=[INT32_MAX, 2])
    masks = [torch.ones(1, 2, 2, 1, dtype=torch.bool)] * 2
    assert int(node.forward(decisions=masks)["mask"].max()) == INT32_MAX


def test_the_smallest_legend_tile_and_swatch_still_draw() -> None:
    frame = torch.full((1, 30, 120, 3), 0.2, dtype=torch.float32)
    out = LegendStrip(entries=ENTRIES, tile_height_px=4, swatch_width_px=0).forward(frame=frame)
    assert out["frame"].shape[2] == 120


def test_a_mixer_of_one_channel_per_layer_still_runs() -> None:
    node = LearnableChannelMixer(input_channels=4, output_channels=1, reduction_scheme=[4, 1, 1])
    out = node.forward(data=torch.rand(1, 2, 2, 4))
    assert out["rgb"].shape[-1] == 1


def test_the_cube_only_occlusion_node_keeps_its_parents_signature() -> None:
    """Tools that read a constructor's parameters have to see the same names on both."""
    own = inspect.signature(PoissonCubeOcclusionNode.__init__).parameters
    parent = inspect.signature(PoissonOcclusionNode.__init__).parameters
    assert list(own) == list(parent)
    assert "tracking_json_path" in own


def test_the_lowest_dpi_still_draws_its_labels() -> None:
    size = {"dpi": 4, "plot_width": 32, "plot_height": 32}
    spectra = SpectraPlot(title="spectra", **size).forward(
        signatures=torch.rand(1, 2, 3), wavelengths=torch.tensor([500, 700, 900])
    )
    tracked = SpectrumPlotNode(**PLOT, tracked_label="a", reference_label="b", **size).forward(
        tracked_spectrum=torch.rand(1, 3),
        reference_spectrum=torch.rand(1, 1, 1, 3),
        frame_id=torch.tensor([7]),
    )
    assert spectra["rgb_image"].shape == tracked["rgb_image"].shape == (1, 32, 32, 3)


# Every node that checks its eps, with the arguments it needs.
EPS_NODES = [
    # refuses 0 as well: it divides by the trace it compares with eps
    (BandCrosstalkCorrector, {"input_channels": 4}),
    (LADGlobal, {"num_channels": 4}),
    (RXGlobal, {"num_channels": 4}),
    (LearnableChannelMixer, MIXER),
    (ConcreteChannelMixer, {"input_channels": 4}),
    (SoftChannelSelector, {"n_select": 2, "input_channels": 4}),
    (PCA, {"n_components": 2}),
    (DistinctnessLoss, {}),
    (SelectorEntropyRegularizer, {}),
    (ForegroundContrastLoss, {}),
    (DiceLoss, {}),
    (SelectorEntropyMetric, {}),
    (MinMaxNormalizer, {}),
    (PerPixelUnitNorm, {}),
    (PercentileNormalizer, {"n_channels": 4}),
    (ContinuumRemoval, {}),
    (Logarithm, {}),
    (Standardize, {}),
    (SpectralAngleMapper, {}),
    # the two bases of the index selectors checked eps before this branch
    (NDVISelector, {}),
    (EVISelector, {}),
]


@pytest.mark.parametrize(("node_class", "kwargs"), EPS_NODES, ids=_case_id)
def test_an_eps_written_without_a_decimal_point_is_checked_as_a_number(
    node_class: type, kwargs: dict
) -> None:
    """PyYAML reads ``eps: 1e-8`` as text: it builds as before, and its negative is refused."""
    written = yaml.safe_load("eps: 1e-8\nnegative: -1e-8")
    assert isinstance(written["eps"], str)
    node_class(**kwargs, eps=written["eps"])
    with pytest.raises(ValueError, match="eps"):
        node_class(**kwargs, eps=written["negative"])


@pytest.mark.parametrize(("node_class", "kwargs"), EPS_NODES, ids=_case_id)
@pytest.mark.parametrize(
    "eps",
    [
        "nan",
        "1e309",
        float("nan"),
        float("inf"),
        "small",
        None,
        True,
        False,
        pytest.param(10**400, id="int-past-float"),
    ],
)
def test_an_eps_that_is_no_finite_number_is_refused(node_class: type, kwargs: dict, eps) -> None:
    """``nan`` and ``1e309`` convert to NaN and infinity, which pass a check for a negative.

    A boolean converts too, ``eps: true`` to 1.0. An integer too large for a float raised
    an ``OverflowError`` that did not name the parameter.
    """
    with pytest.raises(ValueError, match="eps"):
        node_class(**kwargs, eps=eps)


def test_a_colour_channel_written_as_a_number_in_text_is_converted() -> None:
    """PyYAML reads ``1e-1`` and ``1e2`` as text; 0.23.0 converted them, and so does 0.23.1."""
    written = yaml.safe_load("background: [1e-1, 1e-1, 1e-1]\ntext: [1e2, 0, 0]")
    assert isinstance(written["background"][0], str)
    assert isinstance(written["text"][0], str)
    legend = LegendStrip(
        entries=[["a", written["text"]]],
        background_color=written["background"],
        text_color=written["text"],
    )
    assert legend.background_color == pytest.approx((0.1, 0.1, 0.1))
    assert legend.text_color == (100, 0, 0)
    assert TitleOverlay(text_color=written["text"]).text_color == (100, 0, 0)
    out = ClassMapToRGB(palette=[written["text"]]).forward(class_map=torch.tensor([[[0]]]))
    assert out["label_rgb"][0, 0, 0].tolist() == pytest.approx([100 / 255, 0.0, 0.0])
    SpectraPlot(palette=[written["text"]])


def test_the_legend_takes_its_entries_from_an_iterator() -> None:
    """The check reads the entries once and the node keeps them; an iterator is not used up."""
    legend = LegendStrip(entries=zip(["a", "b"], [(255, 0, 0), (0, 255, 0)], strict=True))
    assert [name for name, _ in legend._entries] == ["a", "b"]


def test_score_weights_are_stored_as_numbers() -> None:
    node = SupervisedFullSpectrumSelector(**BANDS, score_weights=["1e-1", 1, -2])
    assert node.score_weights == (0.1, 1.0, -2.0)


def test_a_fractional_palette_channel_draws_what_the_rebuilt_node_draws() -> None:
    """The palette is kept as the integers it is saved as, the ones a legend entry matches.

    The lookup table took 127.9 as it came, the saved palette 127: the node rebuilt from
    its hyperparameters drew another colour, and a legend entry of it counted no pixel.
    """
    class_map = torch.tensor([[[0]]])
    for channel in (127.9, "127.9"):
        node = ClassMapToRGB(palette=[[channel, 0, 0]])
        drawn = node.forward(class_map=class_map)["label_rgb"]
        rebuilt = ClassMapToRGB(**node.hparams).forward(class_map=class_map)["label_rgb"]
        assert torch.equal(drawn, rebuilt)
        assert drawn[0, 0, 0, 0].item() == pytest.approx(127 / 255)


def test_the_logging_interval_survives_a_rebuild_from_the_hyperparameters() -> None:
    """The base visualizer passed neither value on, so the saved node logged every batch."""
    for node_class in (ChannelSelectorFalseRGBViz, ChannelWeightsViz):
        node = node_class(log_every_n_batches=2, max_samples=3)
        assert node.hparams["log_every_n_batches"] == 2
        rebuilt = node_class(**node.hparams)
        assert (rebuilt.log_every_n_batches, rebuilt.max_samples) == (2, 3)


def test_the_weights_heatmap_keeps_its_cell_size_through_a_rebuild() -> None:
    """``ChannelWeightsViz`` kept neither cell size in its hyperparameters either."""
    node = ChannelWeightsViz(cell_height=20, cell_width=5)
    rebuilt = ChannelWeightsViz(**node.hparams)
    assert (rebuilt.cell_height, rebuilt.cell_width) == (20, 5)


def test_a_whole_number_is_stored_as_an_integer() -> None:
    """A size or interval written as text or as a float is stored as the integer it names."""
    assert BBoxRoiCropNode(output_size=["2", 2.0]).output_size == (2, 2)
    for node_class in (ChannelSelectorFalseRGBViz, ChannelWeightsViz, PipelineComparisonVisualizer):
        assert node_class(log_every_n_batches="2").log_every_n_batches == 2
    assert SubspaceDistances(n_components="3").n_components == 3


def test_whole_number_text_is_read_exactly_up_to_the_int64_maximum() -> None:
    """Text of the largest int64 is taken as written; through a float it rounded past it."""
    largest = 2**63 - 1
    for value in (largest, str(largest)):
        assert ChannelWeightsViz(log_every_n_batches=value).log_every_n_batches == largest
    for value in (largest + 1, str(largest + 1)):
        with pytest.raises(ValueError, match="log_every_n_batches"):
            ChannelWeightsViz(log_every_n_batches=value)


def test_a_gamma_written_without_a_decimal_point_is_taken_as_a_number() -> None:
    """PyYAML reads ``gamma: 1e-3`` as text, as it reads ``eps: 1e-8``; both are numbers."""
    written = yaml.safe_load("gamma: 1e-3")["gamma"]
    assert isinstance(written, str)
    assert OneClassSVMDetector(gamma=written).gamma == pytest.approx(1e-3)
    assert OneClassSVMDetector(gamma="scale").gamma == "scale"
    assert OneClassSVMDetector(gamma="auto").gamma == "auto"


def test_legend_and_spectra_draw_a_colour_with_alpha() -> None:
    frame = torch.full((1, 30, 120, 3), 0.2, dtype=torch.float32)
    legend = LegendStrip(
        entries=ENTRIES,
        background_color=[0.1, 0.1, 0.1, 1.0],
        text_color=[240, 240, 240, 255],
        dim_text_color=[110, 110, 110, 255],
    ).forward(frame=frame)
    assert legend["frame"].shape[2] == 120
    spectra = SpectraPlot(palette=[[255, 0, 0, 128]], plot_width=64, plot_height=64).forward(
        signatures=torch.rand(1, 1, 3), wavelengths=torch.tensor([500, 700, 900])
    )
    assert spectra["rgb_image"].shape == (1, 64, 64, 3)


def test_the_specs_admit_the_colour_lengths_the_nodes_take() -> None:
    """A spec for a colour of three or four channels does not say "exactly 3 values"."""
    legend = derive_hparam_specs(LegendStrip).specs
    for name in ("background_color", "text_color", "dim_text_color"):
        assert "Exactly 3 values" not in legend[name].description
        assert "alpha channel is taken and ignored" in legend[name].description
    assert "RGBA" in derive_hparam_specs(SpectraPlot).specs["palette"].description
    LegendStrip(entries=ENTRIES, background_color=legend["background_color"].default + [1.0])


def test_the_legend_ignores_the_alpha_of_its_colours() -> None:
    """The strip is drawn on an RGB image: a clear colour draws as the opaque one."""
    frame = torch.zeros((1, 30, 120, 3), dtype=torch.float32)

    def strip(alpha: float, text_alpha: int) -> torch.Tensor:
        node = LegendStrip(
            entries=ENTRIES,
            background_color=[1.0, 0.0, 0.0, alpha],
            text_color=[0, 0, 255, text_alpha],
        )
        return node.forward(frame=frame)["frame"]

    assert torch.equal(strip(0.0, 0), strip(1.0, 255))


def test_one_rgb_palette_serves_the_plot_the_legend_and_the_class_map() -> None:
    """The palette the SpectraPlot docstring offers to share works in all three nodes."""
    palette = [[255, 0, 0], [0, 128, 255]]
    SpectraPlot(palette=palette)
    LegendStrip(entries=[[f"class {i}", rgb] for i, rgb in enumerate(palette)])
    out = ClassMapToRGB(palette=palette).forward(class_map=torch.tensor([[[0, 1]]]))
    assert out["label_rgb"].shape == (1, 1, 2, 3)


def test_the_temperature_schedule_stays_above_zero() -> None:
    """A floor above 0 keeps every weight finite, even when the decay drops to 0 at once."""
    node = SoftChannelSelector(
        n_select=2, input_channels=4, temperature_min=1e-3, temperature_decay=0.0
    )
    node.update_temperature(epoch=1)
    assert node.temperature > 0
    assert torch.isfinite(node.get_selection_weights()).all()
