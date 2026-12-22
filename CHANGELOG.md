# Changelog

## Unreleased

- Behavior change: `KMeansClusterer`, `GaussianMixtureClusterer`, `NMFUnmixing` and `OneClassSVMDetector` draw their `max_fit_pixels` training pixels while the stream runs. Before, they held every pixel of the stream in memory and drew at the end. On 20 frames of 500 x 500 x 61 the fit's peak memory falls from 2.5 GB to 0.16 GB, on the CPU and on the GPU alike. The draw stays uniform, without replacement and fixed by `fit_seed`, but the same seed now picks other pixels, so a node fitted again on more than `max_fit_pixels` pixels gets slightly different values. Saved weights and fits below the limit keep theirs.
- These four nodes refuse a negative `max_fit_pixels` when they are built, where it dropped that many pixels of the draw. A NaN or infinity among the drawn pixels raises an error that names the node and the port, and a fit that fails leaves the node unfitted, also when an earlier fit had succeeded.
- `cuvis_ai.node._fit_samples` (internal) gathers the rows of a fit: `collect_pixels` gives the draw above, and it can balance the draw over classes and return the target and the fold of each pixel; `collect_frames` gives the mean spectrum per frame with its target and fold. No node uses `collect_frames`, targets or folds yet; the regression and classification nodes to come will.
- Product names in capitals (CUVIS.AI, CUVIS.NEXT) in the pipeline and trainrun configs, `CLAUDE.md` and the test docstrings; identifiers keep their spelling.
- New nodes `PLSRegression` and `RidgeRegression` (`cuvis_ai.node.regression`): regression from spectra to one or several reference values per frame. The statistical fit takes the mean spectrum of every frame, over the pixels of `fit_mask` when it is connected, and `target` `[B, T]`; `forward` applies the fitted line to every pixel and returns `prediction` `[B, H, W, T]`. The number of latent components (`n_components`, default 2) or the penalty (`alpha`, default 1.0) is given, or chosen by the squared error on held-out folds: `max_components` or `alphas` together with `holdout_folds`, which is `"each"` to leave out every fold in turn or a list of folds to hold out together. `refit_on_holdout: false` keeps the listed folds out of the final fit too. `scale` divides channels and targets by their standard deviation inside every fit, so a held-out fold stays unseen, which a `Standardize` in front cannot do. PLS is fitted by the kernel algorithm of Dayal and MacGregor (1997) in float64 torch and stops when the training frames hold no further component; `n_selected` reports the count in use. A target that does not vary is predicted by its mean, with a warning. The prediction and the fitted values stay in float32 under autocast and through `Module.half()`: a 16-bit product missed by more than the error of the model. Both match scikit-learn and carry the `onnx` tag.
- New node `RegressionMetrics` (`cuvis_ai.node.metrics`): RMSE, R2 and MAE between the mean of the predicted map per frame and its reference value, over the pixels of an optional `pixel_mask`. All values are pooled over a validation or test pass, so they do not depend on the batch size and equal scikit-learn's on all frames at once. `target_names` adds the three values per target. A batch of one frame reports no R2. As `SegMetrics`, it runs in one process only and refuses a run with more.
- New node `RegressionMSELoss` (`cuvis_ai.node.losses`): the squared error of the same frame means, to train a regression head.
- New node `DatasetPCA` (`cuvis_ai.node.dimensionality_reduction`): one PCA over the training split with a fixed sign per component, so the component scores of different frames and of repeated fits can be compared. `exclude_folds` leaves folds out of the fit that a later node holds out. `explained_variance_ratio` is the share of the total variance.
- New node `SpectralBinning` (`cuvis_ai.node.pretreatments`): the mean of `bin_size` adjacent channels, wavelengths alike. A short last group is kept.
- `SavitzkyGolay` takes `mode="interp"`, the default edge handling of `scipy.signal.savgol_filter`: the polynomial of the first and the last full window gives the bands at the edges, with nothing padded. The other modes are unchanged.
- `cuvis_ai_builtin.yaml` lists the six nodes and the new mode, generated with `emit_metadata`.
- `GLOSSARY.md` adds Reference value, Fold and Latent component.
- Product names in capitals (CUVIS.AI, CUVIS.NEXT, CUVIS.SDK) in the docs pages, docstrings and comments that still had the old spelling; identifiers keep theirs.

## 0.24.5 - 2026-12-22

- New node `SubspaceDistances` (`cuvis_ai.node.anomaly`): takes the cube, the component scores and the reconstruction of a reduction node and returns `score_distance` (squared Mahalanobis distance of the component scores, Hotelling T2 for PCA) and `orthogonal_distance` (squared residual, Q), each `[B, H, W, 1]`. The statistical fit learns mean and covariance of the component scores on normal data and inverts through the correlation matrix, so the score distance is the same for whitened and unwhitened component scores. `n_components` is part of the `projected` port, so a count that differs from the PCA's is refused when the nodes are connected. An `n_components` that is no whole number of 1 or more is refused when the node is built; a whole number written as text or as a float is stored as the integer. The fit refuses a component without variance and component scores that are exact combinations of each other: both leave a direction that neither distance sees. It also refuses scores so small that the whitening it stores overflows float32. It computes in float32 on the input's device with autocast off, keeps its fitted mean and whitening in float32 through `Module.half()`, and refuses inputs whose pixel grids or shapes differ or whose `projected` has another number of components than the fit.
- New node `SIMCADecision` (`cuvis_ai.node.deciders`): the DD-SIMCA decision. It models each of two distances as a scaled chi-square (method of moments, degrees of freedom rounded and kept within 1 to 250), returns `combined_distance` (`f = N_h h / h0 + N_q q / q0`, larger is more anomalous) and `decisions` at `alpha`. The limit is derived from `alpha` whenever weights are loaded, so `alpha` in a saved pipeline can change without a new fit. An `alpha` outside the open interval (0, 1), a boolean, NaN or a value that is no number is refused when the node is built. The node runs in torch alone: the chi-square quantile is found by bisection on `torch.special.gammaincc` and equals scipy's to 1e-10 relative down to the smallest normal float64. A pixel whose combined distance is not finite is flagged. The node keeps its fitted values in float32 through `Module.half()`, refuses distance maps of different shapes and degrees of freedom that are not finite on load, and derives the limit from `alpha` also when it is restored inside a parent module. A restore with `assign=True` leaves the limit of the model the state came from unchanged. The fit refuses a distance whose mean is zero once stored in float32.
- `cuvis_ai_builtin.yaml` lists both nodes with their hyperparameter specs, generated with `emit_metadata`, and the `reconstructed` output of `TrainablePCA`.
- `TrainablePCA` has a new optional output `reconstructed` `[B, H, W, C]`: the mean plus the unwhitened scores times the components. The existing outputs are unchanged. `FixedPCAProjection` still exposes `projected` only and does not compute the reconstruction, which on a 1000 x 1080 x 61 frame costs 57 ms on the CPU (0.8 ms on the GPU) and a 264 MB tensor. Every `TrainablePCA` forward pays that cost now, whether a node reads `reconstructed` or not. Projection and reconstruction of a float32 cube are computed in float32 also under autocast, where a 16-bit product hides a small residual; `FixedPCAProjection` shares that path. A cube given in half precision is still projected in half precision. The node is now tested against sklearn PCA.
- `TrainablePCA` fits on CUDA over more than one batch. Its accumulator was created on the CPU, so the second CUDA batch failed with a device mismatch. A refit that raises now leaves the node unfitted, as it leaves `SubspaceDistances` and `SIMCADecision`, so `forward` refuses instead of running on the earlier fit.
- New pipeline `anomaly/simca/simca_statistical.yaml` with the trainrun `simca_statistical.yaml`, and a tutorial page, SIMCA Anomaly Detection. The page says what the nodes did on the lentils dataset: the component count a variance rule picks, how far the chi-square limit holds (to `alpha` 0.01, with 4.2 times too many false alarms at 0.001), how the false alarms follow the lamp configuration, and that the chain still missed most foreign pixels (66.9 % at `alpha` 0.01 on the test split). The packaged pipeline keeps 3 components and `alpha: 0.01` on that basis. The trainrun uses the new data config `lentils_normals`, which trains on the three frames of the lentils demo recording that hold no foreign object; the shared `lentils` config trains on frames with stones.
- `WelfordAccumulator` takes `dtype` (default `torch.float32`, as before) for the tensors its getters return. With `dtype=torch.float64` the mean, variance and covariance come back without the rounding to float32, which matters before a covariance is inverted.
- `GLOSSARY.md` adds Class model, Component scores, Score distance, Orthogonal distance, Combined distance and Limit, the words of the SIMCA nodes and their docs page.
- Product names in capitals (CUVIS.AI, CUVIS.NEXT) in the site name and descriptions of `mkdocs.yml`, in `docs/tutorials/statistical/rx-anomaly.md` and in a comment of `cuvis_ai/node/dimensionality_reduction.py`; identifiers keep their spelling.
- Lock: docutils 0.22.4 to 0.23.2 (CVE-2026-144963, CVE-2026-144966), two of the four advisories pip-audit started flagging after the 0.24.4 release. docutils comes in through `twine` (`dev` extra) and `pytest-check-links` (`docs` extra) only. No other entry of `uv.lock` changes.
- CI: the pip-audit step of Security Scanning ignores the other two advisories, each with its reason in the workflow. CVE-2026-137940 (pillow 13.0.0, an ImageMath divide or modulo of `INT32_MIN` by -1) has no fixed release yet, and cuvis-ai uses no ImageMath. CVE-2026-145808 (the `serve` command of transformers before 5.25.0) is fixed in a release that needs huggingface-hub 2, so the lock would move a major line and the `transformers` and `huggingface-hub` floors of the package would follow it; cuvis-ai imports nothing from transformers and starts no serve command.
- `.github/copilot-instructions.md` writes the product name as CUVIS.AI.

## 0.24.4 - 2026-12-21

- Added the `rfdetr_tensorrt` manifest for `RFDETRSegmenter` with `backend: tensorrt`. It pins the same cuvis-ai-rfdetr release as `rfdetr` (v0.7.0) with the plugin's `tensorrt` extra, so a pipeline that lists `plugins: [rfdetr, rfdetr_tensorrt]` gets `cuvis-ai-rfdetr[tensorrt]` (tensorrt-cu12 10.15.1.29 and onnx on Windows and Linux x86_64, about 2.5 GB). Pipelines without it, Jetson ones included, keep running `RFDETRSegmenter` on torch. With the node in two manifests, `suggest-plugins-fix` reports it as ambiguous and suggests nothing for a pipeline that uses it.
- `scripts/regenerate_plugin_manifests.py` regenerates `rfdetr_tensorrt` without its `tensorrt` extra (`EXTRAS_NOT_INSTALLED`, names compared per PEP 685), so no TensorRT download.

## 0.24.3 - 2026-12-21

- Breaking for pipelines that use `SteerViTExtractor` without a `checkpoint`, or with the original one: moved the `steervit` manifest's pinned tag from v0.4.0 to v0.5.1 and regenerated its node metadata and `weights:` block from that tag. `SteerViTExtractor` now defaults to `steervit_dinov2_commercial_base.pth` from `cubert-gmbh/steervit-commercial` at 8c2a0918 (Apache-2.0), and that row becomes the default for its `checkpoint` hyperparameter, so CUVIS.NEXT and `download-model` provision the commercial file. The original `steervit_dinov2_base` row leaves the manifest and `weights.index.json`: its upstream model card marks the file for research use, and CUVIS.NEXT provisions only files whose license allows commercial use. The plugin still declares the row, so a pipeline that records the original loads it where the plugin can download the file, but `download-model` and the CUVIS.NEXT weights download no longer offer it. A hand-written pipeline that sets no `checkpoint` now runs on the commercial features, so its memory banks have to be fitted again. cuvis-ai-steervit 0.5.1 also corrects the vendored `NOTICE`, which still called the original file Apache-2.0.
- `scripts.regenerate_plugin_manifests` reads the steervit rows through `scripts/commercial_weights_steervit.py`, which keeps the plugin's rows whose license allows commercial use (`COMMERCIAL_LICENSES` in `scripts/commercial_weights.py`), so the weights check still compares every other steervit row with the plugin. `tests/plugins/test_weights_declarations.py` fails when a third-party row in `weights.index.json` carries a license outside that list, and the model-weights page explains the left-out row.
- Product names in capitals (CUVIS.NEXT, CUVIS.AI) in the prose, docstrings, comments and help texts of `docs/workflows/`, `scripts/calibrate_thresholds.py`, `scripts/generate_dataset_catalog.py`, `scripts/weights_index.py` and `tests/plugins/test_weights_declarations.py`; identifiers keep their spelling.
- Bumped the `wafer_thickness` manifest pin v0.3.2 to v0.4.0 and regenerated its node metadata from that tag. The manifest lists the new `WaferRoiMask`, a fixed circle `[cx, cy, r]` or rectangle `[x0, y0, x1, y1]` in pixels as the wafer mask, for a rig that holds the wafer at a known place: it replaces `WaferSegmentation` in front of `WaferThickness.inputs.mask`. On a recording from a trade-show rig, `WaferSegmentation` picked the bright background at the image edge and read a plausible 519 nm; the fixed circle reads the wafer. The six wafer presets are unchanged (they match v0.4.0); no fixed-circle preset ships, because the coordinates belong to one rig.

## 0.24.2 - 2026-12-16

- Breaking for pipelines that name one of unet's segmentation nodes: moved the `unet` manifest's pinned tag from v0.6.0 to v0.7.0 and regenerated its node metadata from that tag. cuvis-ai-unet 0.7.0 ships `DynUNet` only; its `DiceLoss`, `CrossEntropyLoss`, `OHEMCrossEntropyLoss`, `SegMetrics` and `SegmentationAnomalyScore` were plugin copies of the built-ins `cuvis_ai.node.losses.DiceLoss`, `cuvis_ai.node.losses.CrossEntropyLoss`, `cuvis_ai.node.losses.OHEMCrossEntropyLoss`, `cuvis_ai.node.segmentation_metrics.SegMetrics` and `cuvis_ai.node.conversion.SegmentationAnomalyScore`. A pipeline that names one of the five under `cuvis_ai_unet` is refused with the classes named; it loads after `migrate-plugin-nodes <pipeline>.yaml --out-dir <dir>`, which rewrites the class paths, adds `cuvis_ai_builtin` to its `plugins:` and prints a note for each node whose numbers can move. `STILL_SHIPPED` leaves `scripts/migrate_plugin_nodes.py`, so the test that no plugin manifest lists a removed plugin class now covers the unet manifest too. unet 0.7.0 also changes `DynUNet`: it returns float32 logits under `16-mixed` and `bf16-mixed`, where training stopped at the first batch before, and its CUDA tiles follow the caller's precision, so passes outside an autocast (inference over gRPC, scripts that call the pipeline directly) tile in float32 instead of float16. That takes about twice the activation memory and runs slower, and val and test numbers of tiled CUDA runs can move slightly.
- `migrate-plugin-nodes` notes on unet's nodes say what the unet nodes did: on a single-logit head the unet `CrossEntropyLoss` and `OHEMCrossEntropyLoss` raised `IndexError` (on CUDA a device-side assert) on the first batch that held an object and the unet `SegMetrics` scored every pixel as background, where the notes said they logged zeros. The `DiceLoss` note adds that on one or two logits the built-in raises on a negative id other than `ignore_index`, where the unet node counted it as background. The `SegMetrics` note adds that up to unet 0.5.0 the node logged `fg_iou`, `fg_dice` and `pixel_acc` per batch, so curves logged then are not comparable with the built-in's pooled values.
- `tests/plugins/test_unet_manifest_sync.py` pins the unet manifest's node list, and `tests/plugins/test_no_plugin_class_shadows_a_builtin.py` checks that no plugin manifest that ships with cuvis-ai lists a class under a built-in node's class name. cuvis-ai-inspecscrap's `ClassMapAccumulator` and `PatchSampler` are named exemptions until that plugin renames or drops them.
- `GLOSSARY.md` adds Plugin copy, with the rule that a plugin node takes a built-in node's class name only as a plugin copy, Pinned tag, Runtime environment and Class id; Plugins directory now also covers a command-line run's folder and the one that ships with cuvis-ai. `CONTRIBUTING.md` states the plugin rule.
- `GLOSSARY.md` and `CONTRIBUTING.md` write the product names as CUVIS.AI and CUVIS.NEXT.

## 0.24.1 - 2026-12-16

- Bumped the `sam3` manifest pin v0.6.1 to v0.7.0 and regenerated its node metadata from that tag. `SAM31TextPropagation` gains the optional input `new_det_thresh` and the output `new_det_thresh_range`, so CUVIS.NEXT offers the score limit as a slider on a running live view; objects below the limit are hidden and come back when it is lowered. Without the input the node gives the same masks as 0.6.1. Behavior change for pipelines that send several prompts into one `SAM3TextPropagation` stream: a new prompt now replaces the running one, where 0.6.1 added its objects to the old ones. The same nodes and the same weights rows are listed as before.
- The header comments of five plugin manifests write the product names as CUVIS.NEXT and CUVIS.AI.

## 0.24.0 - 2026-12-15

- Breaking for pipelines that use an RF-DETR training node and list only `rfdetr`: the new `rfdetr_train` manifest (`cuvis_ai/configs/plugins/rfdetr_train.yaml`) takes the training nodes `RFDETRTrainable`, `RFDETRCriterionLoss` and `RFDETRMapMetric`, and they leave `rfdetr.yaml`. It pins the same cuvis-ai-rfdetr release as `rfdetr` (v0.7.0) and asks for the plugin's `train` and `augment` extras, so a composed environment installs `cuvis-ai-rfdetr[augment,train]`; `augment` brings the Albumentations that `aug_config="rfdetr_1_8"` and Albumentations dict configs need. Before, the `rfdetr` manifest listed the three nodes without an extra: a fresh environment built from it had no `rfdetr[train]`, and `RFDETRTrainable` failed with an `ImportError` when the pipeline was built. With one manifest per RF-DETR node, a tool that picks a plugin by node finds the one with the extras. A pipeline that uses a training node lists `rfdetr_train` (with `rfdetr` next to it when it also uses another RF-DETR node); with `rfdetr` alone it now fails at load and names the missing classes. A trainrun references its pipeline by path, so the change goes into that pipeline file. `migrate-plugin-nodes` adds `rfdetr_train` to such a pipeline, after `rfdetr`: `migrate-plugin-nodes <pipeline>.yaml --out-dir migrated/ --plugins-dir cuvis_ai/configs/plugins`. With `--plugins-dir` it adds it only when that folder has `rfdetr_train.yaml` and no plugin of the pipeline lists a training node there (an older `rfdetr.yaml`, a local manifest), and then drops `rfdetr` when no other RF-DETR node is left. It reports a trainrun as not migrated and names the pipeline file to migrate instead. No packaged pipeline or trainrun uses the training nodes.
- Bumped the `rfdetr` and `rfdetr_train` manifest pins v0.6.0 to v0.7.0 and regenerated their node metadata from that tag. With v0.6.0, a fresh environment gets rfdetr 1.12 or later and segmentation training stops at the first validation batch ("carry no pred_masks"); v0.7.0 fixes that. `rfdetr.yaml` lists the new `RFDETRScoreMap`, which turns `RFDETRTrainable` outputs into a `scores` map so a training pipeline also shows predictions; it needs no extra. `RFDETRCriterionLoss` gains an optional `context` input.
- `scripts/bump_plugin_pins.py` compares a new plugin release once per repository with the nodes of all its manifests, so `rfdetr` and `rfdetr_train` do not each report the other's nodes as missing. It reads the node list the release declares under each of the manifests' names, and takes a repo URL that ends in `.git/`. `scripts/regenerate_plugin_manifests.py` installs a manifest's `extras`, and the weights compatibility workflow checks `rfdetr_train` too.
- Three segmentation nodes of the cuvis-ai-unet plugin become built-in nodes, so a pipeline that trains or scores any segmentation head needs no plugin for its metric, its OHEM loss or its anomaly score. They need torch and torchmetrics only. Each keeps its unet name, hyperparameters and ports, so a unet pipeline switches by changing the class path; `migrate-plugin-nodes` now makes that change and notes, for each `SegMetrics` and `OHEMCrossEntropyLoss` it renames, that the built-in refuses a single-logit head, and for each `SegmentationAnomalyScore` that its frame thresholds need a recheck at a `top_frac` other than 0.001. The docs node catalog lists only the built-ins.
  - `SegMetrics` (`cuvis_ai.node.segmentation_metrics`): foreground IoU and Dice, pixel accuracy and the false-alarm rates on the frames without objects; with `num_classes` also the IoU of every object class, their mean `miou_objects` and a confusion matrix. Every value is pooled over the pass with torchmetrics, so the logged values do not depend on the batch size. It runs at validation and test, in one process, and refuses single-logit heads, where the argmax would never pick foreground. A pass starts at batch 0 of the context; calls without a context (a notebook, a script) pool until `reset()`. A two-class head trained on a mask of category ids leaves `num_classes` unset, so every id from 1 up counts as foreground; there is no void label, so an id such as 255 counts as foreground too. In deterministic mode and on Apple MPS the class-wise counts go to torchmetrics in chunks, which bounds their memory at any number of classes. Under Lightning's true half precision (`16-true`, `bf16-true`) its sums and counts keep their float32 and int64 dtypes and their values, also in a node built while the default dtype is half, and its rates divide in float32.
  - `OHEMCrossEntropyLoss` (`cuvis_ai.node.losses`): cross-entropy over every foreground pixel and the hardest background pixels (`ratio`, `min_kept`, `ignore_index`). On two-class logits it folds every target id above 1 into 1, as the unet loss does, so a COCO category-id mask trains as background against any object. It refuses single-logit heads with a `ValueError`, as it does a target id that is no class of the logits and not `ignore_index` (a negative id, or on more than two classes an id of K or more), where torch raised an `IndexError` or, on CUDA, a device-side assert; when it is built a `ratio` that is negative, not finite or a boolean, and a `min_kept` that is negative or no whole number. A finite `ratio` so large that its product with the foreground count overflows keeps the whole background. A batch without foreground keeps `max(ratio, min_kept)` background pixels; when nothing is kept, the loss is the mean over the pixels that are not void, where the unet loss also counted the void pixels.
  - `SegmentationAnomalyScore` (`cuvis_ai.node.conversion`): turns segmentation logits into the `scores` map and the `anomaly_score` of an anomaly node, the mean of the top `top_frac` of a frame's pixels. It counts the pixels with `topk_mean` of cuvis-ai-core, the rule `FrameScoreGate` uses. At the default `top_frac` of 0.001 and at 987 x 405 pixels that is the count the unet node took; at other fractions it can be one pixel lower. A `top_frac` outside (0, 1] or a boolean raises a `ValueError` when it is built. The foreground probability is clamped at 1: a float32 sum of the softmax can round above 1, and an AUROC reads a batch that holds such a value as logits, which the unet node let through. Unlike the unet node it carries the `onnx` tag: it passes the ONNX export contract.
- `cuvis_ai_builtin.yaml` lists the three nodes, generated with `emit_metadata`.
- Behavior change: the built-in `DiceLoss` and `CrossEntropyLoss` read the mask ids the way `OHEMCrossEntropyLoss` does, through one rule (`void_mask` in `cuvis_ai.node.losses`).
  - On two-class logits, and for `DiceLoss` also on one logit, every target id above 1 folds into 1, so a COCO category-id mask trains as background against any object. A two-class head that raised on such ids now trains on them. On a single-logit head `DiceLoss` counts every id other than 0 and `ignore_index` as the object, where it took id 1 only. On more classes the ids are class indices.
  - A target id that is no class and not `ignore_index` (a negative id, or on more than two classes an id of K or more) raises one `ValueError` that names the ids in all three losses, where `DiceLoss` and `CrossEntropyLoss` stopped with torch's `RuntimeError` or `IndexError`, or on CUDA with a device-side assert. While torch traces, as in an ONNX export, the check is left out.
  - On one or two logits the fold comes before the void test, so `ignore_index=1` makes every object id void.
  - `DiceLoss`'s `ignore_index` default becomes -100, PyTorch's and the default of the other two; on a real mask, which holds no -100, the loss is the same. `None` still means a mask without void pixels, and then every id goes through the check.
  - The three losses refuse an `ignore_index` that is a boolean or a fraction when they are built. `CrossEntropyLoss` and `OHEMCrossEntropyLoss` stored `int(True)`, which is 1, and `DiceLoss` compared `True` as 1, so every object pixel was void; `int(2.5)` made id 2 void. A whole number written as a float or as text still builds.
  - `CrossEntropyLoss` on a batch whose weighted pixel count is exactly 0 (every pixel void, every valid pixel's class weighted 0, or signed class weights that cancel) gives 0 with a zero gradient (as `OHEMCrossEntropyLoss` does when every pixel is void), where the mean of `F.cross_entropy` divided by 0 and gave NaN or inf. It sums in at least float32 (float64 logits keep float64), so float16 logits (true half precision) on a frame of more than 65504 pixels give the loss instead of NaN.
- `PatchSampler` refuses an `ignore_index` that is a boolean or a fraction when it is built, as the segmentation losses do: `int(True)` made class 1 its void label, so no pixel of class 1 was ever sampled.
- `migrate-plugin-nodes` renames unet's `DiceLoss` and `CrossEntropyLoss` to the built-ins too. For each `CrossEntropyLoss` it notes that the built-in refuses a single-logit head, where the unet loss gave 0. For each `DiceLoss` it notes what the built-in reads differently: on more than two classes an id outside 0 to K-1 raises where the unet loss clamped it into range, on one logit every id other than 0 is the object, and on one or two logits `ignore_index=1` voids every object id where the unet loss voided id 1 only.
- `cuvis_ai_builtin.yaml` carries the new `ignore_index` default and descriptions of `DiceLoss` and `CrossEntropyLoss`, regenerated with `emit_metadata`.
- `tests/plugins/test_no_removed_plugin_classes.py` lets the `unet` manifest list its five copies (`DiceLoss`, `CrossEntropyLoss` and the three nodes above) while the pinned v0.6.0 ships them, and fails once that manifest stops listing one, so the exemption cannot go stale.
- `GLOSSARY.md` gains four terms of cuvis-ai-core's training and server: Module mode, Evaluation pass, Post-fit steps and Train stream.
- The README banner follows the reader's light or dark theme, and the dataset pages mirrored from Hugging Face show the banner that matches the docs color scheme: `scripts/sync_hf_readmes.py` turns the card's light and dark banner into Material's `#only-light` / `#only-dark` images and fails a card whose dark banner has no light partner. The README writes the product names as CUVIS.AI and CUVIS.SDK.

## 0.23.3 - 2026-12-07

- Bumped the `unet` manifest pin v0.5.0 to v0.6.0 and regenerated its node metadata from that tag. `SegMetrics` gains the hyperparameters `num_classes`, `class_names` and `aggregation_level`: with `num_classes` set it reports the IoU of every object class and their mean, and every pass reports the false-alarm rates on the clean frames. It logs `fg_iou`, `fg_dice` and `pixel_acc` pooled over the pass, where 0.5.0 logged a mean of batch values, so curves logged with 0.5.0 are not comparable with new ones. It also stops with a `RuntimeError` when the run has more than one process. `CrossEntropyLoss` and `OHEMCrossEntropyLoss` on two-class logits fold target ids above 1 into 1. The plugin now depends on `torchmetrics>=1.8.0`. No port changes, and the manifest lists the same six nodes.
- The lock moves `filelock` from 4.2.4 to 4.3.3. pip-audit reported 30 advisories against 4.2.4, which failed the Security Scanning job on every pull request. `filelock` reaches the lock through cuvis-ai-core, torch and huggingface-hub; no other package version moves.
- The contributor notes in `CLAUDE.md` name codegraph instead of GitNexus for the local code index, and `.gitignore` ignores its `.codegraph/` folder.

## 0.23.2 - 2026-12-05

- The adaclip manifest no longer carries a `weights:` block, so the three AdaCLIP heads and the CLIP ViT-L/14 at 336 px backbone leave `weights.index.json`, `download-model list`, the CuvisNEXT installer's weights step and its "Download missing". Their mirrors, `cubert-gmbh/adaclip` and `cubert-gmbh/clip`, are gated: no licence covers the weights, and the heads' training data includes MVTec AD, which is non-commercial. Registry downloads are anonymous and would fail on them. The plugin keeps its rows; its README says how to get access and provision the files.
- The adaclip manifest pins cuvis-ai-adaclip v0.6.2 (was v0.6.1). When an AdaCLIP head or the CLIP backbone is neither cached nor downloadable, its node now explains the gate and prints the `download-model download --repo-id` commands that provision the missing files into the cache the runtime reads. The node metadata is unchanged.
- `scripts.regenerate_plugin_manifests`, which `weights_compat` runs, keeps checking the adaclip manifest's node metadata and hyperparameter specs: `WEIGHTS_MODULE_OVERRIDES` points emit_metadata at a weights module the plugin does not have, so the weights comparison is skipped for adaclip and a regeneration no longer writes its weights block back.
- `tests/plugins/test_weights_declarations.py` fails when a row in `weights.index.json` points at a gated mirror.
- The model-weights page explains the gated AdaCLIP weights, and the AdaCLIP tutorial and the two notebook run guides (`docs/tutorials/running-notebooks.md`, `notebooks/use_cases/README.md`) say they need access first.

## 0.23.1 - 2026-12-04

- Behaviour change: the built-in nodes refuse, with a `ValueError` that names the parameter when the node is built, the values below. Each of them built a node that then failed, gave NaN or misled when it ran. A pipeline YAML that carries one now fails at load instead of on the first batch.
  - `KMeansClusterer`, `GaussianMixtureClusterer`, `NMFUnmixing`, `OneClassSVMDetector`: what scikit-learn refused only at fit (counts below 1, an unknown `init`, a seed outside 32 bits, a `reg_covar` that is negative, not finite or a boolean, a `gamma` that is no preset and no number). `NMFUnmixing` offers the Frobenius loss alone, the only one its solver takes. `OneClassSVMDetector` refuses a kernel other than `rbf` at build instead of at fit, a `nu` at or outside 0 and 1, and a `gamma` at or below 0, not finite, a boolean, or infinite or 0 in float32, the precision of the fitted model (with gamma 0 the RBF kernel is 1 for every pair, so every pixel got the same score; `1e40` is infinity there, which gave every new pixel the same score and a pixel equal to a support vector NaN).
  - A negative or non-finite `eps` (`nan`, `inf`, or `1e309` written as text), an integer too large for a float, or a boolean (`eps: true` was 1.0) in every node that takes one, `BandCrosstalkCorrector` included, which refused only 0 and below. In `ConcreteChannelMixer`, `SoftChannelSelector`, `ForegroundContrastLoss` and `SelectorEntropyRegularizer` a negative one gave NaN without an error, and a non-finite one gave NaN or 0 in the index selectors.
  - `SoftChannelSelector`: `temperature_init` or `temperature_min` at or below 0, not finite, a boolean or so small that it is 0 in float32, the precision of the logits (the schedule reached a temperature of 0 once the decay brought it down to its floor; `1e-50` gave NaN weights at once). `LearnableChannelMixer`: `input_channels`, `output_channels` or a `reduction_scheme` item below 1.
  - `AnomalyDetectionMetrics`: an `ap_thresholds` count below 2 or a fraction (with fewer than two thresholds a perfect ranking scored an average precision of -0.0). `None` and a list of thresholds work as before.
  - `TopKIndices`: a negative `k`. `AnomalyBCEWithLogits`, `MSEReconstructionLoss`: a `reduction` other than `none`, `mean` or `sum`. `MaskComposite`: a label above the int32 maximum.
  - `TrackingOverlayNode`: `alpha` outside 0 to 1, not finite or a boolean. `LegendStrip`: `tile_height_px` below 4, a negative `swatch_width_px`, a colour with other than three or four channels, a colour in `entries` with other than three (it is matched against the RGB label image, and a pair failed on the first frame). `TitleOverlay`: a colour with other than three channels (it adds its own alpha). `ClassMapToRGB`: a palette colour with other than three channels (an RGBA one gave a four-channel `label_rgb` on a port that declares three). In all three a colour that is no sequence, or that is text, a mapping or a set, is refused the same way; before, it failed with a message that did not name the parameter. So is a channel outside the colour's scale, 0 to 1 for the `LegendStrip` background and 0 to 255 for every other colour, or a channel that is no number: a palette channel of 300 gave a `label_rgb` value above 1 without an error. A channel written as a number in text (PyYAML reads `1e-1` as text) is converted to a number. `LegendStrip` refuses by name `entries` that are `None`, a number, text, a mapping or a set, and a row that is no (label, colour) pair; each failed to unpack with a message that did not name the parameter. It still takes its entries from an iterator. `ClassMapToRGB` draws a fractional palette channel as the integer it saves (127.9 as 127): the node rebuilt from its hyperparameters drew another colour, and a `LegendStrip` entry of the same colour counted no pixel.
  - `BBoxRoiCropNode`: an `output_size` with a side below 1 (a side of 0 gave an empty crop) or past 64 bits (torch failed on the first batch) or that is no pair of integers (a number, `None` or text failed with a `TypeError` that did not name the parameter, and a fraction built and failed in torch on the first batch without boxes). A whole number written as text or as a float is stored as the integer. `PoissonCubeOcclusionNode`: `input_key="rgb_image"` (the class has a `cube` port only).
  - `ScoreHeatmapVisualizer`: a `cmap` name matplotlib does not know. `None` and a colormap object work as before.
  - `SavitzkyGolay`: a `polyorder` below 0 (the filter returned a cube of zeros). The supervised selectors: `score_weights` that is no sequence of three finite numbers (text of three letters built; an item that is no number failed at fit, NaN or infinity gave NaN band scores, `true` weighed as 1.0). A negative weight still builds, and a weight written as text is stored as a number.
  - `SpectrumPlotNode`, `SpectraPlot`: a `dpi` below 4, a colour matplotlib does not know, a palette entry that is no RGB or RGBA value in 0 to 255 (an entry that is no sequence, or text, failed in the conversion to integers with a message that did not name the parameter).
  - `ChannelSelectorFalseRGBViz`, `ChannelWeightsViz`, `PipelineComparisonVisualizer`: `log_every_n_batches` below 1 or no whole number (a modulo by zero on the first batch; a negative value logged every batch; `"2"` was stored as text and failed the first logging decision, and is stored as 2 now). `ChannelSelectorFalseRGBViz` and `ChannelWeightsViz` keep `log_every_n_batches` and `max_samples` in their saved hyperparameters; a node rebuilt from them logged every batch.
  - `TextPrompt`, `MaskPrompt`, `BBoxPrompt`: a `prompt_specs` item that is no string. A stray `null` in a pipeline YAML became the prompt "None".
- An `eps` written without a decimal point (`eps: 1e-8`, which PyYAML reads as text) is taken as a number by every node that checks it, the index selectors included; on 0.23.0 the index selectors refused it with a `TypeError`, and some nodes stored the text and failed on the first batch. The same holds for the `gamma` of `OneClassSVMDetector` (`gamma: 1e-3`), which scikit-learn refused at fit.
- `HPARAM_SPECS` declares the new bounds and choice lists, and the built-in manifest carries them; nothing outside `hparams` changes. A rule no spec field can state (an open bound, a rule across two parameters, a format) has a row with its reason in `REFUSED_WITHIN_SPEC` of `tests/plugins/test_builtin_manifest_sync.py`.
- `tests/node/test_values_refused_when_built.py` lists the refused values and the forms that have to keep building.

## 0.23.0 - 2026-12-04

- Every node entry of the plugin manifests carries `hparams`, one hyperparameter spec per constructor parameter: `type`, `list`, `default`, `required`, `nullable`, `min`, `max`, `choices` and a `description` read from the docstring. `emit_metadata` of cuvis-ai-core 0.21.0 writes them from the live classes: 642 specs on the 167 entries of `cuvis_ai_builtin.yaml`, 3 on `cuvis_ai_onnx.yaml`, and 359 on the 63 node entries of the fifteen external plugin manifests, each generated with the plugin at its pinned tag. A client reads them through `ListAvailableNodes` and can show a form for a node without importing its code. The manifests need cuvis-ai-schemas 0.15.0 or later to parse: an older schemas refuses the `hparams` key.
- The built-in nodes state what their constructors enforce. `HPARAM_SPECS` declares the inclusive bounds and the choice lists (a bound on 159 hyperparameters and a choice list on 62, on 93 classes, the choice lists of a `Literal` or an `Enum` included), and `HPARAM_EXCLUDE` leaves out what a caller cannot set: the base normalization settings of the selectors that normalize themselves, `threshold` and `reduce_dims` of `TwoStageBinaryDecider`, `threshold` of `QuantileBinaryDecider`, `init_method` of `TrainablePCA` and `max_samples` of `ChannelWeightsViz`. A bound on a list hyperparameter holds for each item. An open bound such as `0 < x` on a float has no entry.
- `tests/plugins/test_builtin_manifest_sync.py` compares every built-in entry with a fresh derivation and holds the declarations in both directions for every class a unit test can build: the value on a declared bound builds and the next one out is refused, every published choice builds, a value outside a hand-kept choice list is refused, and a value a spec admits (0, -1, 1.5, an unknown word; one item of a list) builds the node. A rule no spec field can state (an open bound, a rule across two hyperparameters, a format, the order of a list) has a row with its reason in the test's `REFUSED_WITHIN_SPEC` table.
- `TextPrompt.prompt_mode` is annotated as `Literal["repeat", "scheduled"]` and published as an enum.
- Behaviour change: `TitleOverlay` and `LegendStrip` refuse a `font_size` below 1 and `LegendStrip` refuses `n_columns` below 1, with a `ValueError` when the node is built. Where Arial is installed PIL already refused such a size at that point; where it is missing, the fallback font took any size. A column count of zero divided by zero in the layout.
- New `scripts/regenerate_plugin_manifests.py` (`--plugin`, `--check`, `--core`, `--envs-dir`): for each external plugin it builds one scratch environment with the plugin at its pinned tag and the cuvis-ai-core version of `uv.lock`, and runs `emit_metadata --strict` there; `--check` verifies the committed manifest and writes nothing. A manifest that names a repo without a tag is an error. `weights_compat.yml` runs the helper with `--check` for thirteen plugins (it checked five) and also when `uv.lock`, the helper or the workflow changes. Two manifests are checked on a developer machine only: cuvis-ai-wafer-thickness, whose repository is private, and patchcore, whose manifest leaves the weights block out on purpose, which the check reports as drift.
- Outside `hparams` the regeneration wrote what the classes declare today: the `onnx` tag on 64 built-in entries, the `decisions` input as optional on `AnomalyMask`, `RGBAnomalyMask`, `AnomalyDetectionMetrics` and `AnomalyPixelStatisticsMetric`, summary and icon of `ExportedSpan`, the `onnx` tag on `DynUNet`, and icons without carriage returns in the deepeiou and trackeval manifests.
- The augment manifest pins cuvis-ai-augment `v0.6.0`, lists its new node `ScoreUncrop`, and takes the summaries and the transform icon that `AugmentationCompose` and `Crop` declare since that release.
- Docs: the plugin development overview and guide describe `hparams`, `HPARAM_SPECS`, `HPARAM_EXCLUDE` and the helper, and the manifest example in the contributing guide shows the current manifest shape.
- Dependencies: `cuvis-ai-core>=0.21.0` and `cuvis-ai-schemas[full]>=0.15.1,<0.16`, the versions the lock holds.
- `cuvis_ai_builtin.yaml` and `cuvis_ai_onnx.yaml` pin v0.23.0.

## 0.22.11 - 2026-12-04

- `GLOSSARY.md` at the repo root defines the terms of cuvis-ai, cuvis-ai-core and cuvis-ai-schemas, each once and with the words to avoid; `README.md` and `CLAUDE.md` point to it. Prose, docs and new names use these words; existing code names stay.

## 0.22.10 - 2026-12-01

- The rfdetr, steervit and patchcore manifests pin the plugin releases that removed their copies of cuvis-ai built-ins: cuvis-ai-rfdetr `v0.6.0` (without `ScoreFusion`, `ScoreIntersection` and `FixedPCAProjection`; with the new metric node `RFDETRMapMetric` and the optional `ema_outputs` output of `RFDETRTrainable`), cuvis-ai-steervit `v0.4.0` (without `JointPercentileStretch`, `ImageTiler` and `GridStitcher`) and cuvis-ai-patchcore `v0.5.1` (`PatchCoreDetector` only: the fourteen score, mask and gate nodes and `MaskPersistence` are gone). A pipeline that still names a removed class loads after `migrate-plugin-nodes` rewrites it to the built-in; `ScoreFusion` in `gmean` or `wmean` mode and `MaskPersistence` need a rewrite by hand. The capabilities are regenerated with `emit_metadata`, and no packaged pipeline used a removed class.
- The patchcore detector entry gains its `onnx` tag, which the `v0.4.0` pin had not picked up. The manifest still has no `weights:` block: the plugin's six walnut pipeline rows sit in a gated repository, which cuvis-ai-core's anonymous registry downloads cannot fetch, and they share aux files that removing one row would delete. The manifest header says so, since `emit_metadata` writes the block back on every regeneration.
- `tests/plugins/test_no_removed_plugin_classes.py` fails when a manifest of the catalog lists one of the 21 plugin classes those releases removed.
- `object_selection_point_expansion.ipynb` selects the person the tracking tutorials follow: its two default positive points sit on the hoodie and the trousers of the hooded person at the right edge of frame 11 whose hoodie stays dark in CIR (one point selects only the hoodie). The frame centre it used lies on the pavement beside the sign post, so SAM3 expanded the paved ground into the object mask and step B propagated that instead of a person. On a Colab T4 the expansion now masks the whole person and the 100-frame propagation stays on them.
- The last cell of `lentils_dinomaly.ipynb` shows the three overlay videos on Colab: it passes each path to `Video` positionally. Colab's IPython 7.34 called `os.path.exists(None)` for `Video(filename=...)` and the cell stopped with a `TypeError`.
- `object_tracking_passive.ipynb` says that it needs a GPU with more than 15 GB (an L4 or A100 on Colab), in its prerequisites and in section 7, and its Colab bootstrap warns on a smaller GPU instead of recommending the T4. On Colab's free T4 the SAM3 text propagation of section 7 runs out of GPU memory at frame 6 of 90, also with the Cuvis SDK on the CPU, so a shorter run does not help either. The new `SDK_ON_GPU` variable reaches all five cu3s data modules, as in `channel_selector_lentils`; `False` moves about 2 GB of SDK memory off the GPU. Sections 3 and 7 give the 90 frames the run processes (they said 200).
- Lock: mistune 3.3.3 to 3.4.0 (CVE-2026-97698, CVE-2026-97699), the advisories pip-audit started flagging after the 0.22.9 release. mistune comes in through nbconvert, in the `dev` and `docs` extras only. No other entry of `uv.lock` changes.
- `DistinctnessLoss` averages the pairwise cosines over all C * (C - 1) / 2 pairs i < j, the formula in its docstring, instead of over the nonzero ones. A hard one-hot selection of different bands, which `ConcreteChannelMixer(use_hard_inference=True)` gives at VAL and TEST, has every cosine at 0, so the loss was NaN and with it the total `val_loss` of the Concrete band selector + AdaCLIP pipeline; it is 0 now. A pair with cosine 0 next to nonzero ones no longer drops out of the mean. During training the loss and gradient are unchanged as long as every pairwise cosine stays above 0, which the softmax selection normally keeps; a softmax saturated at a low temperature can round rows to exact one-hot, and those pairs now count as 0 instead of dropping out.
- The reduce-on-plateau scheduler of `concrete_adaclip.yaml` watches the validation IoU loss (`val/iou_loss`, mode `min`) instead of `metrics_anomaly/iou`. The `TwoStageBinaryDecider` of the pipeline it trains (`concrete_adaclip_gradient_two_stage.yaml`) sets the image gate but no pixel threshold, so since 0.20 it gives no decisions until the trainer calibrates it on val after the fit; during training `AnomalyDetectionMetrics` then reports only `average_precision`, and Lightning stopped after the first validation because the monitored metric did not exist. The other trainruns that monitor `metrics_anomaly/iou` (`channel_selector`, `deep_svdd`, `drcnn_adaclip_trainrun`) keep it: their `BinaryDecider` or `QuantileBinaryDecider` decides at every stage. The training concept page now says that a decider with only the image gate set holds back its decisions too.
- `concrete_adaclip.yaml` loads in `restore-trainrun`: it names the pipeline it trains (`concrete_adaclip_gradient_two_stage.yaml`) and drops the `debug:` block that only its removed script read, which `TrainRunConfig` refused as an unknown key.
- Removed `drcnn_adaclip.yaml`, `pca_adaclip_baseline.yaml` and `channel_selector_false_rgb.yaml`. They were written for scripts that left with the cookbook and none of them loaded in `restore-trainrun`. `drcnn_adaclip_trainrun.yaml` trains the same DRCNN + AdaCLIP pipeline; the PCA baseline and the false-RGB channel selector had no pipeline yaml, and the data config of the latter (`tracking_cap_and_car`) went in 0.16.0.
- `tests/configs/test_trainrun_configs_valid.py` loads every packaged trainrun the way `restore-trainrun` does (Hydra composition when it has a `defaults` block) and checks that it validates as a `TrainRunConfig` and names a pipeline yaml that exists. A second test in the same file fails when a trainrun's scheduler, checkpoint or early stopping monitors a thresholded `AnomalyDetectionMetrics` key (`iou`, `precision`, `f1_score` and the other decision-based metrics) whose `decisions` come from a `TwoStageBinaryDecider` without both thresholds, the mistake `concrete_adaclip.yaml` had.
- The trainrun schema page and the YAML pipeline how-to reference the pipeline by path, the form `TrainRunConfig` accepts, instead of a Hydra `@pipeline` default, and no longer use the removed `tracking_cap_and_car` data config. The SAM3 example on the schema page gives way to a note that inference-only pipelines run with `restore-pipeline`.
- The Hydra configuration pages (`config-groups.md`, `hydra-basics.md`, `hydra-inheritance.md`, `hydra-sweeps.md`) and the trainrun example in `docs/workflows/monitoring.md` name the pipeline yaml by path (`pipeline: ../pipeline/<area>/<name>.yaml`) instead of composing it through a Hydra `@pipeline` default, which `TrainRunConfig` refuses. The examples that chose or swept the pipeline through Hydra (`pipeline=` sweeps, a `pipeline_name` variable, hierarchical pipeline groups, generated experiments) give way to a note: `pipeline=` on the command line is read as a config group override and refused, so each pipeline gets its own trainrun, and the sweeps page shows a base trainrun with one variant per pipeline. The pipeline override example on the config groups page and the `${pipeline.metadata.name}` references are gone, since `pipeline` is a path string.
- `cuvis_ai_builtin.yaml` and `cuvis_ai_onnx.yaml` pin v0.22.10.

## 0.22.9 - 2026-11-18

- New pipelines `SAM31_Text_Propagation` (`cuvis_ai/configs/pipeline/sam3/sam31_text_propagation.yaml`, cu3s source) and `SAM31_Text_Propagation_Video` (`sam31_text_propagation_video.yaml`, RGB video frames): text-prompt tracking with `SAM31TextPropagation` of cuvis-ai-sam3 (new in its 0.6.0), the SAM 3.1 Object Multiplex node, where a frame costs about the same for one object as for sixteen (the model tracks the objects of a prompt in buckets of sixteen). The wiring is that of the SAM 3 text pipelines. The thresholds are the SAM 3.1 defaults (`score_threshold_detection: 0.4`, `new_det_thresh: 0.65`), `max_num_objects` is 64, and `weight_name: sam3.1` names the weights the node loads. The node needs a CUDA device.
- The `sam3` plugin manifest pins cuvis-ai-sam3 `v0.6.1` and lists `SAM31TextPropagation` and a second weights row, `sam3.1` (`cubert-gmbh/sam3.1`, 3.5 GB). Both rows are selected by the hparam `weight_name` and `sam3` is the default row of the group: a pipeline on the SAM 3 nodes, which set no `weight_name`, keeps needing `sam3` alone, and a pipeline whose node sets `weight_name: sam3.1` needs `sam3.1` alone. `weights.index.json` is regenerated.
- New pipelines `SAM3_Text_Propagation_View` and `SAM31_Text_Propagation_View` (`cuvis_ai/configs/pipeline/sam3/sam3_text_propagation_view.yaml`, `sam31_text_propagation_view.yaml`), tagged `cuvisnext`: the text tracker alone, with the thresholds of the full presets and `weight_name: sam3.1` on the SAM 3.1 one. CuvisNEXT supplies the displayed frame, the frame id and the text prompt, and its pipeline pickers list tagged presets by default. In Live Inference on a camera simulated at 1 fps (RTX 5070 Ti Laptop) the SAM 3.1 preset needed 0.5 s per inference for `bus` and 0.6 s for `person`, the SAM 3 preset 1.8 s and 6.8 s. The SAM 3.1 preset stops picking up new objects once it has tracked 64; a new prompt or a new Live start begins again.
- CI: every job that runs in the `cuvis_pyil` Ubuntu 24.04 container runs on `ubuntu-24.04` instead of `ubuntu-latest`. `ubuntu-latest` became Ubuntu 26.04, and `actions/setup-python` mounts the host's Python into the container, where `import ssl` then failed (`libcrypto.so.3: version OPENSSL_3.3.0 not found`). That broke Test Suite and Documentation Build on every pull request, and would have broken the release workflow, the docs deploy, the docs prune, the ONNX export sweep and the plugin runtime smoke test the same way.
- Lock: soupsieve 2.9.2 to 4.1.1 (CVE-2026-126190, CVE-2026-126191, CVE-2026-126192, CVE-2026-126193) and tornado 6.6 to 6.6.1 (CVE-2026-126347), the advisories pip-audit started flagging on main. Both come in through the `dev` and `docs` extras only. soupsieve 3 and later need Python 3.11.5, so `uv.lock` now resolves for Python 3.11.5 and newer (`environments` under `[tool.uv]`): a development checkout on Python 3.11.0 to 3.11.4 needs a newer patch release. `requires-python` stays `>=3.11`, so installing the package is not affected.
- `PerPixelUnitNorm` takes `center` (default `True`, as before). With `center=False` each pixel spectrum is divided by its own L2 norm without subtracting its mean first, so a positive gain drops out and a constant offset stays in.
- `Standardize` takes `axis="location"`: one mean and one standard deviation per pixel position and band, fitted over the frames of the training stream (`stats="fit"` only). The statistics are tied to one frame size, so the fit and `forward` refuse a frame of another shape.
- New node `BandCrosstalkCorrector` (`cuvis_ai.node.pretreatments`): applies a learned square band-mixing matrix to every pixel spectrum, `cube` in and `cube` out. The matrix starts as the identity and trains after `unfreeze`. `normalize_trace=True` rescales the applied matrix so that its trace equals the band count, and `clip_negative` (on by default) clips the output at zero.
- `cuvis_ai_builtin.yaml` and `cuvis_ai_onnx.yaml` pin v0.22.9.

## 0.22.8 - 2026-11-10

- `KMeansClusterer` emits its fitted centroids on a new `spectral_signature` port, `[K, 1, 1, C]` float32 on the cube's device, the layout `SpectralAngleMapper.spectral_signature` reads. A pipeline can now fit k-means on normal frames with the statistical trainer and use the centroids as spectral angle references, with no reference file. `class_mask`, `scores` and the saved state are unchanged.
- `KMeansClusterer` and `GaussianMixtureClusterer` take their optional fit mask on `fit_mask` instead of `mask`. A pipeline fills every unconnected input whose name is a batch key, and the cu3s loaders send their annotation mask as `mask`, all zero on normal frames, so a fit on normal frames got no pixels at all and a fit on annotated frames used only the annotated objects. A pipeline that connected `<clusterer>.inputs.mask` connects `<clusterer>.inputs.fit_mask` now.
- New notebook `notebooks/use_cases/lentils_simple_routes.ipynb`: the two plainest foreign-object routes on the lentils recordings, built from built-in nodes in its cells. Route 1 takes the smallest spectral angle to three k-means reference spectra, route 2 the RX distance to one Gaussian background. Both are fitted on twelve normal frames by the statistical trainer, their `BinaryDecider` is calibrated on the validation split of `splits/dinomaly.json`, a 227 px area filter follows, and `AnomalyDetectionMetrics` reports pixel and frame metrics on its test split. The same test pass writes every test frame to one mp4 per route through `DecisionOutcomeOverlay`, `ImageConcatenator` and `ToVideoNode`. The notebook also saves both fitted pipelines for `restore-pipeline`.
- New node `DecisionOutcomeOverlay` (`cuvis_ai.node.anomaly_visualization`): paints each pixel's detection outcome onto RGB frames, kept and annotated (green), kept outside any annotation (red), annotated and missed (yellow) by default, the colours of the anomaly mask visualizers' confusion overlay, blended with `alpha`; without `targets` every kept pixel counts as a false alarm. Its output is an image tensor, so the frames can go on to `ImageConcatenator` or `ToVideoNode`. Tagged ONNX; listed in `cuvis_ai_builtin.yaml`.
- `cuvis_ai_builtin.yaml` and `cuvis_ai_onnx.yaml` pin v0.22.8.

## 0.22.7 - 2026-11-09

- The docs Nodes catalog is compact on phones and desktops: each row shows the name with its plugin and category pills, the module path, the summary and the tags as one line of coloured words, and becomes three columns on wide lists. Rows lose the admonition border, gaps and empty icon column Material gave every `<details>`, and an opened row shows its docstring at full width.
- Category colours reach the catalog rows and the Catalogs overview tiles again: `scripts/_node_catalog_assets.py` targeted `.node-card`, a class no page has. Tag text and tile labels reach 4.5:1 contrast in light and dark.
- `BinaryDecider`, `QuantileBinaryDecider`, `HighContrastSelector` and `ShapeMorphology` docstrings put their trailing paragraph under `Notes`, so `mkdocs build --strict` passes again.
- `cuvis_ai_builtin.yaml` and `cuvis_ai_onnx.yaml` pin v0.22.7.

## 0.22.6 - 2026-11-06

- cuvis-ai-core floor 0.20.2 (was 0.20.0); the lock moves to 0.20.2. `download-model` fetches the three `dinomaly_lentils_*` trained pipelines from the Hub revision whose yamls name `cuvis_ai.node.deciders.two_stage_decider.TwoStageBinaryDecider` (at the old revision they named the `cuvis_ai.deciders` path that 0.18.0 retired and failed to load), and counts them present after a download. `weights.index.json` is regenerated against it: the three rows point at `2b6d2164` with the new yaml sizes and sha256.
- `cuvis_ai_builtin.yaml` and `cuvis_ai_onnx.yaml` pin v0.22.6.

## 0.22.5 - 2026-11-06

- `lentils_dinomaly.ipynb` finds the dinomaly plugin manifest on Colab: `utils.resolve_default_config` takes the manifest packaged with cuvis-ai instead of building the path from the repository root, which is `/` when Colab fetches `utils.py` on its own. The Colab cells of `lentils_dinomaly` and `channel_selector_lentils` fetch `utils.py` from that commit.
- The provisioning cells of `lentils_dinomaly`, `object_selection_point_expansion` and `object_tracking_passive` ask for a restart only when they installed or changed a package, as `channel_selector_lentils` does. Before, Colab printed "Installed N plugin(s) ... Restart the kernel" on every run: the data module's spec carries extras, so it is installed on every run.
- docs.cuvis.ai keeps one docs folder per minor release (a patch release replaces its minor's docs; an older patch is refused), and the manual `docs-prune-patch-versions` workflow folds the old patch folders into symlinks to the newest version of each minor. The `mike` floor is 2.0.
- `cuvis_ai_builtin.yaml` and `cuvis_ai_onnx.yaml` pin v0.22.5.

## 0.22.4 - 2026-11-06

- The docs node catalog lists only nodes a pipeline can use. Private helper classes and abstract bases (`RXBase`, `ChannelSelectorBase`, `LossNode` and ten more) are gone from the built-in rows, and plugin copies of nodes that 0.19 moved into the built-ins (14 from patchcore, 3 from steervit, 3 from rfdetr) are hidden; `migrate-plugin-nodes` rewrites a pipeline that still names them, except a `ScoreFusion` in `gmean` or `wmean` mode, which needs a manual rewrite to `ScoreMapFusion`. The Catalogs overview gives the plugin count, takes the dataset count from the dataset registry, and reads 222 nodes (161 built-in, 61 from plugins) and 16 plugins. The four `cuvis_ai_inspecscrap` data modules have descriptions.
- New `rfdetr` manifest (`cuvis_ai/configs/plugins/rfdetr.yaml`) pins `cuvis-ai-rfdetr` v0.5.2 with its 11 node classes generated by `emit_metadata`, so `plugins: [rfdetr]` resolves from the packaged plugins directory and the catalog lists RF-DETR detection and segmentation.
- `cuvis_ai_builtin.yaml` and `cuvis_ai_onnx.yaml` pin v0.22.4.

## 0.22.3 - 2026-11-06

- `notebooks/use_cases/channel_selector_lentils.ipynb` reads the lentils cu3s recordings directly with `cu3s_multi` instead of converting them to per-frame NPZ first: it takes the `universe.csv` and `splits/adaclip.json` the Hugging Face dataset ships (its former `splits.csv` was folded into `universe.csv`, so the conversion cell no longer found its input), which drops the ~8 h conversion and its ~155 GB NPZ copy. `FRAME_LIMIT` replaces `CONVERT_LIMIT` for a dry run (a trimmed copy of the split file with a few frames from every recording of a split, so its val and test carry object frames), and `MAX_OPEN_SESSIONS` / `READ_AHEAD` set the reader (3 and 1, which leave room for AdaCLIP on a 12 GB card).
- `channel_selector_lentils.ipynb` runs again on 0.20: its reduce-on-plateau scheduler watches the validation IoU loss (`val/iou_loss`, mode `min`) instead of `metrics_anomaly/iou`. The notebook's `TwoStageBinaryDecider` sets the image gate but no pixel threshold, so since 0.20 it withholds its decisions until the trainer calibrates it on val after the gradient phase; during training `AnomalyDetectionMetrics` then reports only `average_precision`, and Lightning stopped at the first validation because the monitored metric did not exist. Section 8 also releases the graph structure before it attaches the test-time `AnomalyAUROCMetrics` node (`pipeline.unfreeze_structure()`): since cuvis-ai-core 0.18.0 a `GradientTrainer` freezes the structure it trains, and `connect()` after `fit()` raised. Its text no longer calls the decider's image gate (0.24) and pixel quantile (0.995) hand-set values behind the reported IoU: the trainer calibrates both thresholds on the val split after the gradient phase.
- `channel_selector_lentils.ipynb` gains section 9: Dinomaly trained twice with identical settings, once on the band triple the paper reports (542 / 902 / 886 nm) and once on the triple the selector learned in the run, both on the object-free train frames of `splits/dinomaly.json` and scored on the same test frames as section 8 (pixel AUROC, image AUROC and average precision read off the metric nodes). `DINOMALY_EPOCHS` (20 at full scale, 1 in the dry run) sits with the other knobs. The text keeps to what the paper's abstract states.
- On Colab the bootstrap shows only the last lines of the SDK install, and the provisioning cell keeps pandas below 2.4 (the plugins ask for pandas>=2.3, and pandas 3 breaks Colab's own cuDF) and prints its restart hint once, and only when it installed or changed a package.
- `channel_selector_lentils.ipynb` installs the C++ Cuvis SDK on Colab: the bootstrap cell fetches Cubert's public SDK 3.6.1 packages (the ones `cubert-hyperspectral/cuvis.docker` installs) for the image's Ubuntu release, 24.04 on Colab today, points `CUVIS` at them, skips the download when the SDK is already installed and stops if the install failed. The bootstrap installs `cuvis-ai>=0.22.1`, whose plugin pins install on Colab's Python 3.13. pip ships only the `cuvis` binding, so on Colab the notebook could not read a recording before.
- `channel_selector_lentils.ipynb` has an `SDK_ON_GPU` variable next to the reader settings that reaches all of its data modules; `False` processes the cubes on the CPU (no SDK memory on the GPU, slower). Section 8 starts by closing the training run's train and val readers and the result frames' reader, and every reader keeps at most `MAX_OPEN_SESSIONS` recordings open, so their SDK memory is free for the test pass and section 9.
- The trainrun schema reference shows a `cu3s_multi` data section with the reader options (and that every loader keeps its own open recordings, so 3 open fit an 8 GB GPU), and the Data Splits concept page notes that a Hugging Face dataset's `universe.csv` and `splits/*.json` train as they are.
- `cuvis_ai_builtin.yaml` and `cuvis_ai_onnx.yaml` pin v0.22.3.

## 0.22.2 - 2026-11-06

- `lentils_dinomaly`, `object_selection_point_expansion` and `object_tracking_passive` install the Cuvis SDK on Colab (Cubert's public 3.6.1 packages for the image's Ubuntu release) and `cuvis-ai>=0.22.1`, whose plugin pins install on Colab's Python 3.13. Their cu3s data module could not read a recording on Colab without the SDK.
- The `huggingface-hub` floor is 1.33.0 (`hf-xet` 1.8.0), above the 1.27.0 that `cuvis-ai-core[hf]` requires. Provisioning `dinomaly` v0.10.0 into an env synced from the old 1.12.0 lock installed huggingface-hub 2.4.0, and `transformers` 5.16.1 then refused to import.
- `cuvis_ai_builtin.yaml` and `cuvis_ai_onnx.yaml` pin v0.22.2.

## 0.22.1 - 2026-11-05

- `Standardize` with per-sample statistics (`stats: sample`) keeps no state: its `mean` and `std` placeholders are no longer saved, and its weights entry loads strictly whether it is empty (a pipeline `.pt` written with a removed per-sample class, `ZScoreNormalizer` or `SNVCorrection`) or holds the two empty placeholders that 0.21.0 and 0.22.0 saved. Before, such a pipeline failed to load with `Missing key(s): "mean", "std"`. It stays that way after `unfreeze()`, which no longer turns the two placeholders into parameters. Fitted and given statistics are unchanged.
- The weekly ONNX export sweep (`.github/workflows/onnx_export_sweep.yml`) runs the contract: its first run on 2026-11-05 skipped all 67 tests (`-m slow` without `--runslow`) and reported green; the job now passes `--runslow` and fails when no report was written or a node failed. The contract test registers the node subpackages too (`anomaly`, `deciders`, `pretreatments`, `unmixing`, `clustering`, `segmentation`), which brings `Standardize` into the set (66 nodes; it exports and matches ONNX Runtime), and `tests/node/test_onnx_export_contract_coverage.py` refuses on every PR an ONNX-tagged export of `cuvis_ai.node` that the contract does not cover.
- The `cuvis_ai_inspecscrap` manifest pins `v0.4.0`, which drops the plugin's `PerChannelStandardizer` for the built-in `Standardize` and has its patch data modules serve the batch key `cube` instead of `patches`; the manifest's node list is regenerated. The metal-scrap notebook builds its standardizer as `Standardize(axis="channel", ddof=0, eps=1e-6, eps_mode="add")` and wires `standardizer.outputs.cube` into the classifier.
- Manifest pins: `cuvis_ai_dataloader` v0.8.1 to v0.9.1 (`cu3s_multi` takes `crop` margins; the cu3s reader reads a recording's frame rate on first use), `augment` v0.4.3 to v0.5.0 (`RandomForegroundBiasedCrop` takes `samples_per_input`), `dinomaly` v0.9.0 to v0.10.0 (`PerClassAnomalyAUROC` takes the class ids on an optional `category_mask` port, `class_mask` becomes optional), `sam3` v0.5.2 to v0.5.3 and `adaclip` v0.6.0 to v0.6.1. The dataloader, sam3, adaclip and dinomaly releases install on Python 3.12 and 3.13, which Colab now runs, so the Colab notebooks that provision these plugins from the packaged manifests no longer need `--ignore-requires-python`. The `adaclip` and `dinomaly` manifests are regenerated with `emit_metadata`, so the Weights Compatibility check passes again: `AdaCLIPDetector` and `DinomalyDetector` carry the `onnx` tag, `AdaCLIPSemanticFusion` its icon and the summary from its docstring.

## 0.22.0 - 2026-11-05

- `ExportedSpan(backend="tensorrt")` runs the exported span through a TensorRT engine instead of ONNX Runtime: the engine is found or built at `prepare_inference()`, keyed by the sidecar's fingerprint and the GPU, and cached under the cuvis-ai model cache (or `CUVIS_AI_TRT_ENGINE_DIR`) for reuse across runs. Needs a CUDA device and the TensorRT Python package matching torch's CUDA build; the ONNX Runtime backend is unchanged. See `docs/deployment/onnx-span.md`.
- `tests/node/test_onnx_export_contract.py` writes a per-node JSON line (name, outcome, max abs diff, seconds) when `CUVIS_ONNX_CONTRACT_REPORT` names a file, and `.github/workflows/onnx_export_sweep.yml` runs the sweep weekly (and on demand), turning the report into the job summary and uploading it as an artifact.
- `tests/grpc/test_deploy_folder_grpc.py` drives cuvis-ai-core's production gRPC servicers in process (the in-memory orchestrator, no subprocess) over a deploy folder: `LoadPipeline`, `LoadPipelineWeights` and `Inference` reproduce the canonical pipeline's own forward pass, and a load with no `CUVIS_AI_DEPLOY_DIR` and no pipeline-file folder fails naming the three places `ExportedSpan` can resolve the ONNX file from.
- `compare-deploy` (`scripts/compare_deploy.py`) checks a deploy folder against its canonical pipeline on real frames: per exported-span output port the max abs diff against the canonical node, pixel decisions differing when a decider sits downstream, and the per-frame median time for each pipeline. Frames come from `--frame` (`.npz` files) or a data module (`--data-module` / `--data-arg`, the way `export-pipeline` takes them); the canonical node defaults to the one the deploy yaml's sidecar names. Prints a short table and writes the full report as json.
- The wavelength-lookup selectors (`NDVISelector`, `NDWISelector`, `NBRSelector`, `GNDVISelector`, `NDRESelector`, `EVISelector`, `EVI2Selector`, `SAVISelector`, `MSAVISelector`, `CIRedEdgeSelector`, `MCARISelector`, `PRISelector`, `CIRSelector`, `FixedWavelengthSelector`), `CIETristimulusRGBSelector`, `CameraEmulationFalseRGBSelector`, `MinMaxNormalizer` and `PercentileNormalizer` export with the dynamo exporter: band resolution, the fitted-state guards and the running-bounds accumulator now go through tensor ops or an `export_module()` adapter that a traced graph can carry, with the same band choice, tolerance warnings and output values as before. `NodeTag.ONNX` now marks every one of them plus the 47 builtin nodes that already exported cleanly (65 total). `ShapeMorphology` and `HighContrastSelector` stay untagged; their docstrings say why.
- `tests/node/test_onnx_export_contract.py` checks every `NodeTag.ONNX` node against ONNX Runtime from its registry contract defaults. `docs/deployment/onnx-span.md` documents the tag and how to make a node exportable.
- Manifest pins: `dinomaly` v0.8.0 to v0.9.0 (export adapter, exact antialiased resize, image score top-k in rounds), `patchcore` v0.3.0 to v0.4.0 (exact nearest-coreset distance, export at the default tolerance), `unet` v0.4.0 to v0.5.0 (`DynUNet.export_module()` for untiled configurations), `adaclip` v0.5.1 to v0.6.0 (`semantic_fusion` and `integer_preprocess` hparams, export adapter). The `adaclip` manifest gains the `AdaCLIPSemanticFusion` node and the detector's `patch_tokens`, `image_feature` and `text_feature` outputs.
- Requires cuvis-ai-core 0.20.0: `calibrate-thresholds` discovers plugin directories through the public `discover_plugins_dirs`, and a pipeline that connects two incompatible ports now answers `FAILED_PRECONDITION` over gRPC.

## 0.21.0 - 2026-11-04

- Bumped the `unet` manifest pin v0.3.0 to v0.4.0: `DynUNet` tiles with cuvis-ai-core's `utils.tiling` (core 0.18.5 or later) and the plugin's own `cuvis_ai_unet.tiling` module is removed; the nodes and their ports are unchanged.
- `migrate-plugin-nodes` (`scripts/migrate_plugin_nodes.py`) rewrites a pipeline yaml and its fitted `.pt` from the node copies of cuvis-ai-patchcore, cuvis-ai-steervit and cuvis-ai-rfdetr to the built-ins that took them over in 0.19.
  - Sixteen classes only change `class_name`.
  - `ScoreRangeNormalizer` becomes `PercentileNormalizer` with the pooled statistical fit: `low` / `high` become fractions, `floor` becomes `clamp`, the input port `scores` becomes `data`, the buffers `lo` / `hi` become `running_min` / `running_max`.
  - `JointPercentileStretch` becomes `PercentileNormalizer` with the per-frame options; the channel count comes from the source node's fitted bounds.
  - `ScoreFusion` and `ScoreIntersection` become `ScoreMapFusion`: the inputs `a` and `b` become two connections to `scores`, `a` first, or one when both come from the same port. Only `mean`, `min` and `max` are rewritten, the modes the built-in reproduces bit for bit.
  - Classes without a built-in stay on their plugin and are listed in the report; with `--plugins-dir` a plugin none of whose classes remains leaves the `plugins:` list.
  - The yaml keeps its key order (`metadata`, `plugins`, `nodes`, `connections`, and each node's hparams as written) and is written at the line width of its source (80, 100 or unlimited, whichever comes closest), so long strings stay folded or unfolded and a migrated preset differs from its source only where it was rewritten.
  - Each output keeps its folder below the pipelines' common parent, so same-named pipelines of different catalog folders do not overwrite each other in `--out-dir`. A stretch whose channel count could not be read from its source's fitted bounds gets 3 and a report note.
- `Standardize` (`cuvis_ai.node.pretreatments.standardize`) is the one node for `(x - mean) / std`. `axis` picks what the statistics are taken over: `channel` (per band over every pixel, autoscaling), `spectrum` (per spectrum over its bands, SNV), `global` (one scalar), `spatial` (per band over each sample's height and width) or a list of dims. `stats` picks where they come from: `fit` (statistical initialization, kept as buffers that travel with the weights; the default for `channel` and `global`), `sample` (per sample in `forward`; the default for `spectrum`, `spatial` and a list of dims) or `given` (`mean` and `std` hparams). `with_mean=False` only scales and `with_std=False` only centres; `ddof` (0 or 1, default 1) sets the divisor of the variance; `eps` (default 1e-8) floors the std, or with `eps_mode: add` is added to it; `layout: nchw` takes `[N, C, H, W]` images; a fit pools over height and width, so `stats: fit` refuses `spectrum` and dim lists without both spatial dims; with `stats: fit`, `exclude_folds` leaves frames of the listed folds out of the fit through an optional `fold` input, and `max_initialization_frames` caps the frames the fit reads (the cap and the fitted per-band and scalar modes come from the running-statistics mode `ZScoreNormalizer` gained in #53). `mean` and `std` are trainable buffers, so a trainrun that unfreezes the node fine-tunes them. The fit takes each batch's moments with one `var_mean` and merges them in float64: on a 2 x 1024 x 1024 x 61 cube that is 2.4 times faster on the CPU and 16 times on CUDA than streaming through `WelfordAccumulator`, without its 3 GB float64 copy, at the same numbers. `IMAGENET_MEAN` and `IMAGENET_STD` sit next to it.
- Removed, breaking: `MeanCenter`, `UnitVarianceScaling`, `SNVCorrection`, `ZScoreNormalizer`, `ChannelNormalizeNode` and `ZScoreNormalizerGlobal`, with no deprecated copies. Their replacements: `MeanCenter` is `Standardize(axis="channel", with_std=False)`, `UnitVarianceScaling` is `Standardize(axis="channel", with_mean=False)`, the two together are `Standardize(axis="channel")`, `SNVCorrection` is `Standardize(axis="spectrum")`, `ZScoreNormalizer(dims=..., eps=...)` is `Standardize(axis=dims, ddof=0, eps=eps, eps_mode="add")` (default dims: `axis="spatial"`, default eps 1e-6; its running-statistics mode is `stats="fit"` with `axis="channel"` per band or `axis="global"`), `ChannelNormalizeNode` is `Standardize(stats="given", layout="nchw", mean=IMAGENET_MEAN, std=IMAGENET_STD)` and `ZScoreNormalizerGlobal` is `Standardize(axis="channel", eps_mode="add")`. The ports are `cube` in and `cube` out for every one of them: a pipeline that wired `data`/`normalized` or `images`/`normalized` renames those ends, and `num_channels` is gone. The `deep_svdd` preset and trainrun use a node named `standardize`. Weights saved for the removed classes (`mean_c`, `std_c`, `zscore_mean`, `zscore_std`) do not load into `Standardize`; refit the node.
- For former `ZScoreNormalizer` and `ZScoreNormalizerGlobal` users: `eps_mode: add` keeps their `(x - mean) / (std + eps)`, and a per-sample `ZScoreNormalizer` migrated that way gives bit-identical outputs. Without it `eps` is a floor on the std, and outputs move by at most `eps / std` relative.

## 0.20.2 - 2026-11-04

- `ExportedSpan` declares each port with the dtype the sidecar records as `port_dtype` (cuvis-ai-core 0.19.2: the dtype the original port declared, `numpy.int32` for a wavelength grid), so a deploy yaml connects a data node's numpy-typed output the way the canonical yaml did instead of failing the port check with a torch dtype; a sidecar without the field keeps the tensor dtype. The node takes a numpy array on an input or a constant port and converts it, so the wavelength grid the cu3s loaders emit runs through it.
- `ExportedSpan` opens the CUDA session with `use_tf32: 0`: ONNX Runtime's CUDA provider runs matmuls in TF32 by default, which moved the nearest-coreset distance of a PatchCore graph by 0.4 and Dinomaly scores by 7e-5 against the CPU provider; with TF32 off both sit within 1e-5 and the speed is the same.

## 0.20.1 - 2026-11-03

- `TwoStageBinaryDecider`, `BinaryDecider` and `QuantileBinaryDecider` calibrate to a precision or recall target. The trainrun's `calibration:` block (cuvis-ai-schemas 0.14.4) names it, and cuvis-ai-core 0.19.1 hands it to `calibrate(scores, targets, objective=...)`: `objective` (`f1`, the default, `precision` or `recall`), `target` (a value in [0, 1]) and `level` (`pixels`, the default, or `frames`). `QuantileBinaryDecider` flags pixels in every frame and serves the pixel level only; a frame-level block raises, and the calibration phase records that as the decider's failure. A recall target lands on the most precise thresholds whose recall reaches it, a precision target on the thresholds with the highest recall whose precision does; ties go to the higher F1 at the other level, then to the higher thresholds, the image gate first. At the frame level the candidate grid is exact (every distinct image score and every frame's maximum pixel score); at the pixel level the sweep's quantiles are mirrored below the median and the search is refined around the best cell over every distinct score, so a target the split cannot reach is reported as such after an exact search and the thresholds land on the closest point. The report carries `objective` and `level`, under a target also `target` and `reached` (1 or 0), and at the applied thresholds the precision, recall, F1 and IoU on the pixels (`pixel_*`) and on the frames (`frame_*`, a frame counting as flagged when one of its decision pixels is set, the definition of `AnomalyDetectionMetrics`) with the counts behind them (`pixel_tp`, `pixel_fp`, `pixel_fn`, `frame_tp`, `frame_fp`, `frame_fn`), `frames` and `anomalous_frames`. Without a block, or with the f1 one, the deciders keep today's sweep and report the same numbers, so existing pipelines are unchanged. The block stays in the trainrun, and the pipeline yaml carries only the thresholds it produced.
- The threshold search lives in cuvis-ai-core 0.19.1 (`cuvis_ai_core.deciders.threshold_search`). The three deciders declare their rule and the hparams it moves on core's `BinaryDecider` (`TwoStageBinaryDecider`: the image gate and the pixel cutoff, at the pixel or the frame level; `BinaryDecider`: `threshold` on the sigmoid probabilities; `QuantileBinaryDecider`: `quantile`, pixels only) and hold no `calibrate` of their own; the fitted values and the reports are the ones 0.20.0 produced, with `on_point` keyed by hparam name for every decider. `cuvis_ai.node.deciders._calibration` is gone and `calibrate-thresholds` imports the search from core. Requires cuvis-ai-core 0.19.1.
- `calibrate-thresholds` takes `--objective`, `--target` and `--level`, which name a target the way the trainrun's block does; the pipeline's own decider then picks the point, so the CLI and a training run agree on the same scores. Without them the F1 sweep and its report are unchanged.
- `BinaryDecider` takes `threshold` and `QuantileBinaryDecider` takes `quantile` as optional inputs of shape `[1]` (float32): a value on the port replaces the hparam for that call only. A value of another shape, a non-finite value, or a quantile outside [0, 1] is refused with the port's name. The built-in manifest lists both ports.
- The three deciders carry the `calibration` node tag, in the built-in manifest too: it marks a decider whose thresholds a client sets through precision and recall targets.
- The Dinomaly presets (`dinomaly_cir`, `dinomaly_custom`, `dinomaly_rgb`) set no `pixel_stride` on their `AnomalyDetectionMetrics` node any more, so the evaluation's pixel precision and recall count the pixels the calibration counted and a target set on them reads the same in the results; the AUROC node keeps `pixel_stride: 2`.
- Bumped the `sam3` manifest pin v0.5.1 to v0.5.2: the SAM3 image nodes and the streaming trackers restore the autocast state after their model build (the sam3 library left a bfloat16 autocast open, so after `pipeline.to("cuda")` the next float32 port downstream failed its dtype check), and every forward returns `mask`, `object_ids` and `detection_scores` on the device of the incoming `rgb_image`; the plugin lock also moves anyio to 4.14.2 and cryptography to 50.0.1.
- Bumped the `ultralytics` manifest pin v0.1.4 to v0.1.5: `YOLOPreprocess` keeps the RGB order of its input instead of swapping it to BGR (ultralytics models take RGB, so every model behind the node saw swapped colours and missed colour-defined objects), and gets an opt-in `imgsz` letterbox that reproduces an ultralytics predict call at its default 640 px; the manifest's port descriptions are regenerated from the plugin.

## 0.20.0 - 2026-10-28

- `ExportedSpan` (`cuvis_ai.node.exported_span`) runs a span that cuvis-ai-core's `export-pipeline` wrote to ONNX in place of the nodes it was cut from. The ports come from the sidecar next to the file: one input per span input, one per constant baked into the graph (its run-time value must equal the baked one, so a different wavelength grid is refused), one output per span output; shapes are the export's example shapes with a free batch dimension and the node runs the graph once per batch element, refusing another resolution with the exported shape in the message. The ONNX file must hash to the sidecar's `onnx_md5`. ONNX Runtime runs on the device the pipeline moved the node to (`device` overrides): on CUDA the torch tensors are bound to the session directly, and a CUDA request whose session lands on the CPU provider is refused. Validation and test stages run; a training stage is refused with a pointer to the canonical yaml. A relative `onnx_path` resolves under `CUVIS_AI_DEPLOY_DIR`, then the folder of the pipeline file being loaded (cuvis-ai-core 0.19), then the working directory; the error names all three.
- `cuvis_ai_onnx` plugin manifest: the same package as `cuvis_ai_builtin` behind the `onnx` extra, with `ExportedSpan` as its one capability, so a composed environment installs ONNX Runtime only for a deploy yaml. The pin test covers both manifests.
- `[onnx]` extra: `onnxruntime-gpu`, `onnx` and `onnxscript`. PyPI builds `onnxruntime-gpu` with CUDA 13 from 1.27 on, so on x86_64 the extra takes the CUDA 12.8 build from ONNX Runtime's own feed (`onnxruntime-cuda-12`, an explicit index like the torch ones), which finds torch cu128's CUDA libraries; Linux aarch64 keeps the PyPI build next to torch cu130. One environment holds one onnxruntime flavour: do not add `cuvis-ai-core[onnx]` (the CPU wheel) on top.
- Docs: `deployment/onnx-span.md`, how a deploy folder is produced, where the ONNX file is looked up, and what the node refuses.
- Dependencies: the lock moves past the pip-audit advisories (pillow 13.0.0, aiohttp 3.14.5, gitpython 3.2.1, hydra-core 1.3.8, certifi 2026.10.23, msgpack 1.2.4, filelock 4.2.4), and the floors that follow the lock move with it: `gitpython>=3.2.1`, `hydra-core>=1.3.8`, `cuvis-ai-schemas>=0.14.2`. The setuptools advisory GHSA-xmj3-9gf7-h52w stays ignored in CI while the torch cu128 wheel caps setuptools below 82.
- Docs: the profiling guide describes the compute cost per node that cuvis-ai-core 0.18.7 counts next to the timing (the `GFLOP` and `GFLOP/s` columns, what counts and what counts nothing, the synchronized timing GFLOP/s needs on a GPU, the `CUVIS_PROFILE_FLOPS=0` switch), with the example tables regenerated from a run of that version; the gRPC API page carries `NodeProfilingStats.flops_per_call` (field 11, cuvis-ai-schemas 0.14.3).
- Requires `cuvis-ai-core>=0.19.0`: `export-pipeline`, `pipeline_source_dir()` and the composer's CUDA 12 feed for `onnxruntime-gpu` ship there, and the two `ExportedSpan` tests that skipped on 0.18.x run again. The lock takes `cuvis-ai-schemas` 0.14.3 with it and the floor follows (`>=0.14.3,<0.15`). The `cuvis_ai_builtin` and `cuvis_ai_onnx` manifest tags move to v0.20.0.

## 0.19.3 - 2026-10-22

- `AnomalyDetectionMetrics`: `precision`, `recall`, `f1_score` and `iou` are pooled over the split (one confusion count per `(stage, epoch)`, computed over every pixel seen), no longer the mean of per-batch values, which a split of mostly normal frames pulled towards zero. Three frame-level metrics join them: `image_precision`, `image_recall` and `image_f1`, a frame counting as anomalous when any pixel of its decisions or of its mask is set, computed on the full-resolution masks before `pixel_stride` thins them. `POOLED_METRIC_NAMES` lists all eight pooled names; the per-batch values on the `metrics` port are the running values of the epoch.
- `decisions` is an optional input of `AnomalyDetectionMetrics`, `AnomalyPixelStatisticsMetric`, `AnomalyMask` and `RGBAnomalyMask`: without it the metrics node reports average precision only, the statistics metric reports nothing, and the visualizers draw the heatmap and the ground truth without a mask overlay. `AnomalyDetectionMetrics.forward` takes `targets` and `context` first and `decisions` behind them with a default of `None`, since the pipeline passes no argument for an optional port nothing feeds; a registry-wide test holds every builtin node to that rule.
- `TwoStageBinaryDecider` with both thresholds `null` emits no `decisions` at the TRAIN, VAL and TEST stages (its `decisions` output is optional, `is_calibrated` says whether it holds thresholds); the per-frame quantile fallback survives at INFERENCE and without an execution context. The thresholded metrics therefore do not exist before the post-fit calibration, in TensorBoard too, and `restore-trainrun --mode test` on an uncalibrated pipeline reports none of them instead of the fallback's numbers. A trainrun that monitors `metrics_anomaly/iou` on such a pipeline fails at its first checkpoint; monitor `metrics_auroc/auroc_pixel` instead.
- `TwoStageBinaryDecider` takes `image_threshold` and `pixel_threshold` as optional inputs of shape `[1]` (float32): a value on the port replaces the hparam for that call only, and a value on a `null` `image_threshold` turns the gate on for the call, so a GUI slider needs no pipeline reload and the yaml keeps the default (the `ScoreThreshold` pattern). Beside `decisions` the node reports five per-frame statistics named after the port they describe, the convention for any tunable port `<p>` (`<p>_range` `[B, 2]`, `<p>_value` `[B]` with NaN while the stage is off, `<p>_score` `[B]`): `pixel_threshold_range` (the finite per-pixel score span after the channel max, `[0, 0]` without a finite score), `pixel_threshold_value` (the stage-2 cutoff in effect: input, hparam or the frame's quantile, reported for gated-out frames too), `image_threshold_range` (0 and the frame's maximum score, ordered), `image_threshold_value` (the gate, NaN while off) and `image_threshold_score` (the top-k mean, now computed for every frame). All five are optional outputs, absent exactly when `decisions` is; decisions without the inputs are unchanged. The built-in manifest lists the new ports.
- Docs: the training concept page describes the post-fit lifecycle (best-checkpoint restore, calibration on the validation split, evaluation of validation and test, the standalone calibration phase) and the deployment pages the typed `TrainResponse.event` of the Train stream, the fit's own events included (the statistical pass per node, the epoch start, the train and validation batches with frame counts, the epoch pair).

## 0.19.2 - 2026-10-16

- `SpectralAngleMapper` computes its dot products with one matrix product instead of a `[B, H, W, N, C]` temporary: on a 1000 x 1080 x 61 frame with 16 references the extra memory drops from 4343 MB to 586 MB and a forward takes 5 ms on an RTX 5070 Ti Laptop GPU (61 ms on its CPU); the three outputs keep their values within float32 summation order.
- `SpectralAngleMapper.num_channels` is optional (`None` accepts any channel count, a set value refuses a cube with another one); an empty `spectral_signature` or references with another channel count than the cube raise a `ValueError` that names the counts. A zero reference, as `SignaturesToReferences` passes for an object absent from the frame, still scores pi / 2.
- `ScoreThreshold` in `cuvis_ai.node.deciders`: marks the pixels of a raw score map at or below (`keep: below`) or above (`keep: above`) a threshold, without the sigmoid of `BinaryDecider`; NaN scores are never marked. An optional `threshold` input of shape `[1]` replaces the hparam for one call, so a slider needs no pipeline reload.
- `SpectralValidity` in `cuvis_ai.node.preprocessors`: flags non-finite pixels, spectra below `norm_floor`, saturated bands (`saturation_value`, off by default) and a border margin, and reports `frame_status` and `valid_fraction` per frame; `n_features` defaults to `None` (any band count).
- Presets `spectral_match/spectral_match.yaml` and `spectral_match/spectral_match_validity.yaml`: the spectral angle of every pixel to the nearest of N signature spectra sent with the request (`spectral_signature` `[N, 1, 1, C]`), `ScoreThreshold` and `MaskMinArea`; the validity variant ANDs `SpectralValidity`'s mask into the result. Both take an optional `threshold` per frame and need the cube's wavelengths; they carry no `cuvisnext` tag, so the CuvisNEXT picker does not list them.
- The `steervit` plugin manifest moves to v0.3.1 and carries the plugin's `weights:` block: the SteerViT checkpoint `steervit_dinov2_base` (the default, labelled "Research use only", served from `JonaRuthardt/SteerViT` at `4468b691`), the Apache-2.0 commercial checkpoints `steervit_dinov2_commercial_small` and `_base` as options from `cubert-gmbh/steervit-commercial`, the DINOv2 ViT-B/14 trunk and RoBERTa-large from the `cubert-gmbh` mirrors. `download-model` and CuvisNEXT provision them from this catalog without `--plugins-dir`; `weights.index.json` is regenerated.
- The built-in plugin manifest pins `v0.19.2`.

## 0.19.1 - 2026-10-14

- cuvis-ai-core floor 0.18.5 (was 0.18.1): the shared helpers the next node families import (`metric_utils.topk_count` and `topk_mean`, `fit_utils.random_cap`, `utils.tiling`); the lock moves to 0.18.5. `weights.index.json` is regenerated against it: the three `dinomaly_lentils_*` pipelines point at the Hub revision `3602a04e` core pins since 0.18.4.
- `ImageTiler` and `GridStitcher` in the new `cuvis_ai.node.tiling`, the built-in homes of cuvis-ai-steervit's tiling nodes, code unchanged: `ImageTiler(tiles=T)` cuts every image of a batch into T x T equal tiles stacked along the batch (image-major, then row-major), so a batched per-image node such as a ViT feature extractor runs on them unchanged, and `GridStitcher(tiles=T)` reassembles the per-tile grids into one grid per image. Both are pure reshapes: stateless and differentiable. Overlapping tiles with blended seams stay with cuvis-ai-core's `utils.tiling`.
- `FrameScoreGate` in `cuvis_ai.node.deciders`, the built-in home of cuvis-ai-patchcore's gate: it blanks a display map unless the mean of its top `topk_frac` pixels (or those of an optional `alarm_scores` map) exceeds `threshold`, and returns the gated map, the frame score, the pass flag, the `decisions` mask above `mask_threshold` and its confident `core` (`core_ratio`, above 1 only on a cutoff >= 0); `smooth_k` gates on the rolling median of the last frame scores, `log_scores` logs each frame for a live calibration. `TwoStageBinaryDecider` is unchanged. The frame score takes `k = max(1, ceil(topk_frac * n))` from cuvis-ai-core's `metric_utils.topk_count`, the decider's rule; at the deployed map sizes (1,080,000, 270,000 and 576 values at 0.001) it is the plugin's `k`, and the gate gives the plugin's bits.
- `PercentileNormalizer` in `statistical` mode takes `statistical_fit` (`batch_bounds`, the default and today's min-of-lows / max-of-highs fit, or `pooled`: the quantiles of the values of all fit batches, every `fit_subsample`-th pixel, at most `max_fit_values` rows by a cap seeded with `seed`), `clamp` (`both`, the default, `floor` or `none`) and `invert` (fit and normalise `-x`, for maps where higher means more normal). Together they reproduce cuvis-ai-patchcore's `ScoreRangeNormalizer` bit for bit: `statistical_fit: pooled`, `quantile_low: 0.01`, `quantile_high: 0.99`, `clamp: floor`, `eps: 1e-9`, its `lo` / `hi` buffers as `running_min` / `running_max`. The new options raise outside `statistical` mode, and `fit_subsample`, `max_fit_values` and `seed` also outside `statistical_fit: pooled`; the defaults keep the former behaviour.

## 0.19.0 - 2026-10-14

- `ScoreMapFusion` and `DecisionFusion` in the new `cuvis_ai.node.fusion`, the built-in homes of the fusion nodes the walnut plugins carried (`ScoreMapFusion` and `DecisionFusion` of cuvis-ai-patchcore, `ScoreFusion` and `ScoreIntersection` of cuvis-ai-rfdetr). `ScoreMapFusion` takes any number of score maps of one shape through one variadic `scores` port and combines them by `mode`: `mean`, `min`, `max`, `wmean` (normalised `weights`), `gmean` (geometric mean of the maps floored at 0), `first` (per frame the first map that is not all zero, in connection order) or `softmin` (`beta`, optional `weights`). `DecisionFusion` combines boolean masks with `any`, `all` or `first`. For two maps `mean`, `min` and `max` give the bits of the former two-input node (`0.5 * (a + b)`, `torch.minimum`, `torch.maximum`) on CPU and CUDA, so pipelines move over without a change in their outputs; `ScoreIntersection` is `ScoreMapFusion` with `min`.
- `PercentileNormalizer` takes three more hparams: `per_frame_quantiles` (in `per_frame` mode the frame's `quantile_low` / `quantile_high` quantiles instead of its min and max), `joint_channels` (in `per_frame` mode one pair of bounds over all channels together, which keeps the ratios between channels) and `quantize_levels` (truncate the output to that many levels in any mode, `255` as a `uint8` cast does). Together they reproduce the per-frame percentile stretch of cuvis-ai-steervit's `JointPercentileStretch` bit for bit; the frame quantiles use one sort and numpy's linear interpolation with the position in double precision. The defaults keep the former behaviour, and the two `per_frame` options raise for the other modes.
- The mask nodes the walnut plugin cuvis-ai-patchcore carried move into the built-in library under their own names, code unchanged: `MaskMinArea` (drop the 8-connected blobs below `min_area` pixels), `MaskBlobGate` (keep the blobs that hold `min_px` pixels of a second mask, or with `invert` the others), `MaskPeakGate` (keep the blobs whose peak score reaches `ratio` x the peak of the reference blob they lie in), `MaskBlobFilter` (the size test and a spectral object test in one labelling pass), `MaskComposite` (several masks into one label map and one level map) and `ScoreMapSuppression` (scale a score map inside an eroded mask) in `cuvis_ai.node.mask_ops`, and `SpectralObjectMask` (pixels whose spectral angle to the frame's median spectrum exceeds a fixed or Otsu threshold, optionally filled and dilated) in `cuvis_ai.node.spectral_angle_mapper`. The blob filters label a coarse cell grid (`cell`, default 4) with exact pixel counts; their helpers (`cell_sums`, `cell_max`, `label_cell_grid`, `keep_blobs`, `segment_max`, `peak_keep`, `expand_cells`, `filter_blobs`) join `label_connected_components` in `cuvis_ai.utils.connected_components`. On six 1000 x 1080 x 61 reference cubes every setting the walnut pipelines use gives the plugin's bits on CPU and CUDA; `MaskRobustifier` is unchanged.
- The spatial nodes of cuvis-ai-patchcore and the fixed PCA of cuvis-ai-rfdetr move into the built-in library under their own names: `GridSubsample` (every `stride`-th pixel of a cube in both axes, through cuvis-ai-core's `subsample_hw`), `ScoreUpsample` (a coarse score map resized to the height and width of a reference tensor, bilinear, bicubic or nearest) and `ScoreMapSmoothing` (a separable Gaussian of `sigma_px` pixels with a mirrored border) in the new `cuvis_ai.node.spatial`, and `FixedPCAProjection` (a `TrainablePCA` whose mean, components and percentile range come from an `.npz` file, with an optional global min-max of the input, the fixed scaling and a [0, 1] clamp) in `cuvis_ai.node.dimensionality_reduction`. On six 1000 x 1080 x 61 reference cubes every setting the walnut pipelines use gives the plugins' bits on CPU and CUDA. One deliberate difference: `FixedPCAProjection` opts out of the statistical fit, so a training run no longer refits the projection from the file (the plugin's class inherited the fit of `TrainablePCA`, which replaced mean and components but kept the file's scaling range).

## 0.18.4 - 2026-10-13

- Fix: `SupervisedCIRSelector`, `SupervisedWindowedSelector` and `SupervisedFullSpectrumSelector` with `norm_mode: statistical` rendered an all-NaN `rgb_image` after their fit, which chose the bands and never filled the normalisation bounds. The fit now also fixes the display bounds of the three chosen bands (the 0.5 and 99.5 percentiles over the training cubes, reset on every fit), so the render is finite and frozen and the bounds travel with the checkpoint. A checkpoint written by cuvis-ai up to 0.18.3, or saved with `normalize_output: false` and loaded with the switch on, carries no usable bounds: it keeps its band choice, renders per frame and says so once at load; fitting it again fills the bounds. Bounds count as usable only when both are finite in every channel: a base selector loaded with a finite minimum beside a NaN maximum, or an infinite bound, is not fitted either (0.18.3 looked at the minimum only), and a fit that finds an unusable pair starts over instead of widening it.
- `NDVISelector`, `NDWISelector`, `NBRSelector`, `GNDVISelector` and `NDRESelector`: the warning for a saved `primary_nm` or `secondary_nm` that differs from the selector's own wavelength names the own key (`uses nir_nm=777.0 nm`); a value that is not a number or null raises `ValueError` with the class and key instead of the interpreter's message; a subclass that declares one of the two derived names as its own argument and passes a differing value through is refused with `TypeError` at construction (the derived value used to replace it silently), while a subclass that maps the name to its own wavelength itself keeps working.
- The built-in manifest guard checks the other direction too: every public node class defined in `cuvis_ai.node.channel_selector` needs a manifest entry.
- Docs: `mkdocs build --strict` passes again; 0.18.3 documented `normalize_output` as a parameter of five selectors whose constructor takes it through `**kwargs`, which the docs build flagged.

## 0.18.3 - 2026-10-12

- Re-synced the mirrored catalog page of `XMR_Industrial_Foreign_Object_Detection_Lentils` from the Hub README at `ce3a213e` (splits without `leakage_check`, one README per day, the class table with id 0, the note on reassigned day-level annotation ids); the registry pins follow with the next cuvis-ai-core release.
- Added the `patchcore`, `steervit` and `efficientad` plugin manifests at v0.3.0, the walnut foreign-object stack: HSI-PatchCore with its score, gate and mask nodes, SteerViT with the torch or TensorRT backend plus stretch and tiling, EfficientAD with the torch or TensorRT backend. Each manifest is the plugin's own `plugins.yaml` in `repo:` + `tag:` form; the walnut presets follow with the catalog.
- `normalize_output` is a `ChannelSelectorBase` hparam on every selector that uses the base normalisation (`FixedWavelengthSelector`, `RangeAverageFalseRGBSelector`, `HighContrastSelector`, `CIRSelector`, `CIETristimulusRGBSelector`, `CameraEmulationFalseRGBSelector` and the supervised selectors; default `true`). `false` returns the raw composed bands and skips the running bounds, the fit pass for the bounds and the gamma, for a cube an upstream node such as `MinMaxNormalizer` has already scaled; `band_info["normalized_output"]` reports it on all of these nodes, and `CIETristimulusRGBSelector` reports the gamma that was applied. Anything but a bool raises `ValueError` (`FixedWavelengthSelector` used to coerce the value with `bool()`, so `0`, `null` and the string `"false"` loaded, the string meaning `true`; they now raise). `FixedWavelengthSelector` keeps its n != 3 rule. An older cuvis-ai loads a YAML carrying the key and ignores it. A statistical selector loaded with NaN bounds (saved before its fit, or with the switch off) no longer counts as fitted: it renders per frame and keeps its fit scheduled; the supervised selectors, which fit their band choice and not the bounds, are unchanged. `CIETristimulusRGBSelector` resets bounds fitted under the other illuminant without a warning when the switch is off.
- `FastRGBSelector`, the normalised-difference and the vegetation index selectors render their own output: the five normalisation hparams (`norm_mode`, `apply_gamma`, `running_warmup_frames`, `freeze_running_bounds_after_frames`, `normalize_output`) are no longer saved or shown for them, and a passed value that differs from the class default is dropped with one warning. Saved pipelines keep loading, because the values they carry equal the class defaults; the shipped `ndvi.yaml` no longer carries the four keys.
- Fix: `NDVISelector`, `NDWISelector`, `NBRSelector`, `GNDVISelector` and `NDRESelector` rebuild from their saved hparams. Their base forwarded the derived `primary_nm` and `secondary_nm` beside the selector's own wavelength names, so a pipeline saved by cuvis-ai with one of these nodes failed to restore with `TypeError: got multiple values for keyword argument 'primary_nm'`; hand-written YAMLs were unaffected. Pipelines saved by those versions, which carry `primary_nm` and `secondary_nm` beside the selector's own names, load as well: the two keys are dropped, a differing value is reported once. A subclass that declares the two names as its own arguments keeps saving the values it was built with.

## 0.18.2 - 2026-10-08

- Lock: fsspec 2026.3.0 to 2026.9.0 (CVE-2026-104851), multidict 6.7.1 to 6.9.1 (CVE-2026-104874) and werkzeug 3.1.8 to 3.1.9 (CVE-2026-102598), the advisories pip-audit started flagging on main after 0.18.1. All three are transitive (torch, lightning and huggingface-hub pull fsspec; aiohttp and yarl pull multidict; tensorboard pulls werkzeug), so no floor changes.
- `CIETristimulusRGBSelector` renders reflectance under illuminant D65 with white normalisation, as its docstring and `band_info` claimed: the colour matching function weights are multiplied by the D65 spectrum, Y of a perfect white is 1 and the white the sensor bands see is Bradford adapted to the sRGB white, so a perfect white maps to linear sRGB (1, 1, 1) and greys stay neutral. Up to 0.18.1 it integrated the bare CMFs (illuminant E) and a perfect white came out warm (about 1.00, 0.81, 0.67 relative on a 430 to 910 nm XMR grid). New hparam `illuminant: D65 | E`; `E` restores the old rendering bit for bit, unknown values raise `ValueError`.
- Partial band ranges: `band_info` reports `white_xyz_coverage` (the share of the D65 white each tristimulus component captures, about 0.98, 1.00, 0.91 on XMR), `white_normalised` and `white_adapted`; one warning when a component is under 99 %; a grid that sees under half of a component (one starting at 500 nm sees about 5 % of z_bar) is only Y normalised and not adapted.
- Behaviour change for every pipeline that uses the node with default hparams, including the SAM3 and rtSAM2 presets. The base class normalises `rgb_image` per channel, so the white scale cancels and only the colour balance moves (2.0 8-bit levels on average, 48 at most, on synthetic XMR reflectances). Running bounds fitted before this change (saved pipelines with weights) are on the old raw scale and are discarded on load with a warning: running mode warms up again, statistical mode renders per frame until re-fitted; `illuminant: E` keeps the old rendering and the bounds.

## 0.18.1 - 2026-10-02

- Bumped the `wafer_thickness` manifest pin v0.3.1 -> v0.3.2: the torch backend smooths the spectrum ends like the numpy reference again (the reference 300 nm wafer read 308.10 nm instead of 292.94 nm), the 500 and 1000 nm results are bit-identical, and the lightweight tag provisions on cuvis-ai-core 0.17.x too.
- Added the wafer-thickness 300 nm presets `wafer_thickness_pipeline_300nm.yaml` and `wafer_thickness_pipeline_300nm_cuvisnext_cube.yaml`: one order `[[1, 800, 905]]` covering about 276 to 312 nm, so `uncertainty` is always 0.
- Renamed the wafer-thickness 1000 nm presets to `wafer_thickness_pipeline_1000nm.yaml` and `wafer_thickness_pipeline_1000nm_cuvisnext_cube.yaml` (display names `WaferThicknessMapping1000nm` and `WaferThicknessMapping1000nmCuvisNextCube`, writer output `outputs/wafer_thickness_1000nm`), so the 300, 500 and 1000 nm presets read alike in the CuvisNEXT picker; breaking for anything that loads the old paths or names.
- Plugin development guide: a node plugin's optional backend (TensorRT) is a pip extra that a second, minimal manifest requests with a manifest-level `extras:` (cuvis-ai-schemas 0.13.0, cuvis-ai-core 0.18.1); the guide states the merge-by-package rule, the reuse rule (TensorRT pipelines list both manifests), the compose-time refusal of an unknown extra and the `provision` dry run that shows the requirement, and no longer claims that data-module extras are the only manifest-level knob.
- Profiling guide (`docs/workflows/profiling.md`): the `Data loading (outside the nodes)` block cuvis-ai-core 0.18.1 prints after the node table (`data_load`, `to_device`, `batch_loop` per stage, the excluded first batch, the per-batch line in host wall time or CUDA-synchronized), `CuvisPipeline.iter_profiled_batches()` for your own loops, `get_data_profiling_summary()`, `restore-pipeline --profile-sync`, and `Predictor.predict(max_batches=)` stopping before the fetch; the example block comes from a synthetic run and says so.
- Requires `cuvis-ai-core>=0.18.1` and `cuvis-ai-schemas[full]>=0.14.0,<0.15` (lock 0.17.3 -> 0.18.1 and 0.12.0 -> 0.14.0; the `hydra-core` floor and lock move 1.3.5 -> 1.3.7 because core 0.18.1 floors it there). 0.18.1 is the first cuvis-ai-core that accepts schemas 0.14.x, and the explicit core floor keeps 0.17.3 and 0.17.4 (no schemas cap, but a server that cannot start on 0.14.0) from resolving this release. A host on cuvis-ai-core 0.17.x keeps composing the cuvis-ai its installed builtin manifest tag names (v0.17.2 on CuvisNEXT 0.6.0); moving a host to this release means moving it to core 0.18.1 and schemas 0.14.0 together.

## 0.18.0 - 2026-10-02

- Removed, breaking (the next release is 0.18.0): the public names the 0.17.3 simplification pass kept for an API decision. None of them is referenced by the plugins, the notebooks, the skills, the UI catalog or CuvisNEXT.
  - `ScoreToLogit.get_threshold`, `set_threshold` and `predict_anomalies`.
  - `cuvis_ai.utils.vis_helpers.tensor_to_uint8`, `object_color` and `render_multi_object_overlay` (`OBJECT_PALETTE` stays).
  - `RXGlobal.finalize` returns `None` like `LADGlobal.finalize`; nothing chained it.
  - The `requires_initial_fit` overrides of `ZScoreNormalizerGlobal`, `DeepSVDDCenterTracker` and the supervised band selectors: the core derives the flag from the overridden `statistical_initialization`, and a test pins it for the supervised selectors.
  - `PerPixelUnitNorm.forward` (the base implementation is line for line the same).
  - `SoftChannelSelector.update_temperature(step=)`, which was never read.
  - `TrackingPointerOverlayNode(alpha=, draw_contours=, draw_ids=)`: the node draws pointers only and has no rendering knobs; a saved pipeline that still passes them fails to load (no shipped preset does).
  - `scripts/weights_index.generate(plugins_dir=)`; the finished one-off scripts `scripts/rewire_internal_links.py` and `scripts/backfill_pipeline_plugins.py`; the stale `baseline_coverage.txt`.
- `ToImage` and `TrackingPointerOverlayNode` are listed in their modules' `__all__`, and the pre-0.8 re-export modules under `cuvis_ai.anomaly` and `cuvis_ai.deciders` say "Removed in a future release" instead of the wrong "Removed in v0.8" (their removal is a separate, staged change).
- Tidy-ups with no behaviour change: the COCO track writer no longer builds a per-frame category map it never read, the video title overlay keeps one set of text metrics instead of a candidate and a chosen copy, the label node drops an unused dtype attribute, `ConcreteChannelMixer.forward` drops an unused shape unpack, and the NNLS unmixing node masks low-abundance pixels with `masked_fill`.
- `docs/concepts/pipeline.md`: the `save_to_file` example no longer passes `include_optimizer` / `include_scheduler`; cuvis-ai-core removes both parameters in its next minor release (nothing ever set an optimizer or scheduler on a pipeline, so a checkpoint never carried their state).
- Removed, breaking: the pre-0.8 re-export packages `cuvis_ai.anomaly` and `cuvis_ai.deciders` (seven modules that re-exported `cuvis_ai.node.anomaly` and `cuvis_ai.node.deciders` with a deprecation warning). 0.17.3 is the last release that carries them. cuvis-ai-adaclip v0.5.1 is the first tag that works without them (its pipelines and examples use the `cuvis_ai.node` paths; the manifest here pins it since 0.17.3); adaclip tags up to v0.5.0 import the re-exports and are unsupported with this release, so upgrade adaclip rather than pinning it back. The twelve tests that still imported the old paths use the real ones.
- Docstrings and comments caught up with the code: the TensorBoard monitor's `log` no longer claims a trainer calls it, the normalization overview lists `PercentileNormalizer`, `DisplayNormalizer` and `NormMode`, the preprocessing module names the nodes it holds, the RX and LAD detectors describe the Welford accumulator they use (and `RXGlobal` no longer points at a docs page that does not exist), the two-stage decider's module docstring matches its optional gate and calibrated pixel threshold, `ChannelWeightsViz` documents its real cell defaults and that `wavelengths` labels the x-axis, `AnomalyMask.forward` documents `scores`, the `fig_to_array` example is a runnable doctest, and the `.gitignore` comment names only the script that exists. Dead `# noqa` markers for rules the configuration does not select are gone. One-line docstrings on the prompt-schedule helpers, the mask operators, the spectrum plot, the masked mean spectrum and the ffmpeg bootstrap raise docstring coverage from 96.8 % to 99.3 %. No behaviour change.
- Names that said the wrong thing: the normalizer base class is `_NormalizerBase` (it normalizes any BHWC tensor, not only scores), the notebook video stripper's predicate is `_output_has_embedded_video`, the unused batch and channel counts of the unmixing solvers are unpacked into throwaway names, and `CubeRGBVisualizer.forward` is annotated (`cube` and `weights` tensors, `wavelengths` array, `context`). No behaviour change.
- Duplicated blocks with one home each: the two spectral extractors share one trimmed-statistics helper (crop floor, norm cut and aggregation as parameters), `MeanCenter` and `UnitVarianceScaling` read the Welford accumulator that the statistical-fit base streams, the two prompt schedule loaders iterate one lazy generator over the selected annotations, `calibrate-thresholds` counts pixels through one helper, `bump-plugin-pins` requests through one GitHub GET, and the object palette is defined once in `cuvis_ai.utils.torch_draw` (`vis_helpers.OBJECT_PALETTE` re-exports it). No behaviour change.
- The visualizers share their duplicated blocks too: the two tracking overlays filter object ids through one helper, the two anomaly mask visualizers compute the per-image average precision and the green/red/yellow confusion overlay through one helper each and label their panels through one call, and the two spectrum plots build, style and render their figures through three shared helpers. Same calls in the same order; no behaviour change.
- The COCO JSON writers and readers share theirs as well: the scalar frame-id, mask and vector parsers live on the JSON writer base every writer derives from, the detection and tracked-box writers build their detections and their documents through one helper each (the track id and the info description are the only differences), and the two readers parse an annotation's box, category and score through one helper. Files written and tensors emitted are unchanged.
- The channel selectors last: the wavelength normalisers (tensor and array form), the eps-safe denominator of the six vegetation indices and the Blood_OXY index render are module-level helpers, and `SupervisedCIRSelector` and `SupervisedWindowedSelector` derive from a private window-selector base that holds their constructor body, mRMR band selection and window metadata; each keeps its own defaults, docstring, tags and strategy name, and their hparams and saved YAML are unchanged. No behaviour change.
- The node simplifications the 0.17.3 pass could not make without a test now have one each: the TensorBoard monitor flattens its two variadic ports through one helper, the selector diversity regularizer is the negative population variance of the weights (`torch.var` with `correction=0`; same value within float tolerance), the quantile decider checks its range inline, the label offset casts once, the video title overlay and the ffmpeg write error drop a dead `max` and a dead `None` branch, the bbox prompt drops a frame-size guard the loaders make unreachable, six statistical nodes stop re-assigning the initialization flag the core constructor sets, `WelfordAccumulator.n_features` is public (the RX detector read the private field), and the mask-based signature extractor unpacks its shapes and batch axes inline. `IdentityNormalizer` and `SigmoidTransform` keep their forwarding-only constructors: without them the recorded hparams gain `name: null`, which the saved YAML would carry. No behaviour change.
- The selectors that had no test of their own have one now, and their blocked edits follow: `CIETristimulusRGBSelector` interpolates its three colour matching functions in one comprehension, its cache refresh returns nothing (the one caller discarded the value) and its forward drops a rank check a ravelled array cannot fail; `CIRSelector` drops the same check; `RangeAverageFalseRGBSelector.forward` no longer refreshes its channel weights twice per call. No behaviour change.
- `pipeline_visualization` tidy-ups the pass listed, all under the existing artifact tests: `hsv_to_rgb` is imported once at module level, the PCA figure computes each component's range once for the image and the statistics text, the progress line is logged directly, the false-colour channel clamp is one `min`, and the score heatmap normalizes the 2D map without a singleton axis. No behaviour change.
- The script helpers the pass listed have a test each and their smaller form: the gRPC workflow's config search paths de-duplicate through `dict.fromkeys`, the threshold calibrator probes the pipeline device through `_pipeline_device`, the node catalog takes the first docstring line with one `next`, the port-stub generator filters, gathers and exports nodes in one expression each, and the plugin pin bumper reads a release manifest's `capabilities` only (at the pinned tags no manifest declares `provides` or nested `plugins`). No behaviour change.
- One rotation table for `ToVideoNode`, `ToImage` and `SpatialRotateNode` (`cuvis_ai.utils.rotation`): the same eight accepted spellings, one canonical form and one quarter-turn lookup for `torch.rot90`. An out-of-range value is rejected with the same message at all three constructors (`<parameter> must be one of None, 0, 90, -90, 180, -180, 270, -270, got <value>`); the video writers listed the values after a colon and the rotate node listed them sorted. Accepted values, canonical forms and recorded hparams are unchanged.
- CI: the registry audit (`registry_compat`) fetches the pinned plugins' pyprojects into the runner's temp directory (`scripts/fetch_plugin_pyprojects.py --out`, default `.plugin_pyprojects/`, gitignored) and passes it to `audit-plugin-deps --pyproject-cache` instead of writing to `~/.cuvis_plugins`, the clone cache cuvis-ai-core 0.18.0 dropped. The job fetches the audit script from core's `main` and excludes the `cuvis_ai_builtin` manifest (`--exclude`): it points at this repository, whose floors equal its own lock (the dependency-floor audit enforces that) and so run ahead of core's lock; the host check of this repository covers them.
- Lock upgrades past the advisories published 2026-10-01: jupyterlab 4.6.4 (PYSEC-2026-4055, PYSEC-2026-4056, PYSEC-2026-4057) and notebook 7.6.3 (PYSEC-2026-4112); both are unpinned direct dependencies, no floor changes.

## 0.17.3 - 2026-10-01

- Bumped the `adaclip` manifest pin v0.5.0 -> v0.5.1: the plugin's eight shipped pipelines and its examples address the decider nodes by their `cuvis_ai.node.deciders` module path, so they keep working once the deprecated top-level re-export packages are removed; 0.5.1 also carries the plugin's security lock refresh.
- Simplification pass over `cuvis_ai/` and `scripts/` (33 files, -772/+237 lines): no public name, port or YAML manifest changed; three public attributes went (`ScoreToLogit.init_scale`, `ScoreToLogit.init_bias`, `TrainablePCA.init_method`), `PostprocessError` takes its message positionally only, and the generated docs pages (node catalog, utilities reference, `llms-full.txt`, search index) differ where they render source; every chunk ran the full test suite before it was committed. Per area:
  - json_file: `DetectionJsonReader.forward` and `TrackingResultsReader._emit_coco_bbox` build their category, score and track-id tensors without a separate empty-list branch.
  - losses: `OrthogonalityLoss.forward` and `AnomalyBCEWithLogits.forward` drop single-use temporaries and comments that restated the class docstrings.
  - monitor: `TensorBoardMonitorNode` calls the module-level `SummaryWriter` directly (still monkeypatchable through the module), `_get_next_run_dir` uses `max(..., default=0)` and a comprehension, and a commented-out alternative `tag` line is gone.
  - prompts: `_build_track_centric_frame_metadata` builds its four annotation sequences in one unpacking statement; `resolve_text_prompt_for_frame` picks the latest frame with `max(key=int)`.
  - spectral_extractor: `BBoxSpectralExtractor.forward` unpacks `cube.shape` directly and drops a validity guard that duplicated `is_valid`.
  - channel_selector: `_ColormappedNormalizedDifferenceSelector` no longer re-declares the three abstract properties of its base, `SupervisedSelectorBase.__init__` no longer re-assigns a flag the base already sets, and `NDVISelector` calls `render_scalar_hsv_colormap` directly.
  - anomaly_visualization: `RGBAnomalyMask` drops an unreachable single-column branch, the batch-IoU plumbing that was computed but never rendered and the unread keys of `_compute_metrics`; the two tracking overlay nodes de-duplicate track ids with `dict.fromkeys`.
  - metrics and pipeline_visualization: the score-statistics, anomaly-detection, component-orthogonality, explained-variance and anomaly-pixel-statistics metrics build their `Metric` lists from one name-to-value table each instead of repeated constructor blocks (same names, same order); `PipelineComparisonVisualizer` builds its four artifacts from one table.
  - video and compositing: the title overlay drops dead initializers and an unused padding value; rotation aliases and quarter turns are dictionary lookups, as is the `_pad_cross` alignment.
  - normalization and preprocessors: `PercentileNormalizer` inlines a one-line bounds forwarder, `NormMode(...)` relies on `Enum` accepting a member directly, and `SpatialRotateNode` maps rotation aliases through one dictionary.
  - channel_mixer and mask_ops: a commented-out debug-tensor stub and the `_debug` prints are gone from the learnable mixer, the concrete mixer drops a guard and clamp that `_get_tau` already applies, `MaskRobustifier` no longer copies a mask to the host only to read its shape, and `MaskToBBoxKalman` resets a track in one place.
  - blob_detector and colormap: `_finalize` numbers components with `enumerate`, and `render_scalar_hsv_colormap` walks a sector table (one `torch.where` per channel; bit-identical to the six unrolled blocks at the same speed, pinned by a reference test).
  - labels and statistical fit: `mask_anomaly` is returned directly; `_StatisticalFitNode._collect_pixels` drops the `port` and `mask_port` parameters no caller passed.
  - deciders: `BinaryDecider.forward` inlines two single-use locals; `QuantileBinaryDecider.forward` takes its quantile on a flattened view instead of permuting twice.
  - pretreatments: `MeanCenter` and `UnitVarianceScaling` keep their Welford accumulator as a local of `statistical_initialization`; the Savitzky-Golay filter drops a constant-padding branch that matched the `torch.nn.functional.pad` default.
  - utils: `_cg_solve` drops an initial-guess parameter nobody passed, `torch.full_like` replaces explicit shape and device arguments, `overlay_instances` drops a dead branch and a throwaway glyph render, and `WelfordAccumulator` registers its `_M2` buffer once with the shape `track_covariance` selects.
  - scripts: `calibrate_thresholds.py` drops a duplicate local; `generate_node_catalog.py` uses `html.escape(..., quote=False)` and no longer probes a pre-packaging `configs/plugins` layout.
  - conversion and dimensionality reduction: `ScoreToLogit.__init__` and `TrainablePCA.__init__` no longer store constructor arguments as attributes nothing reads (the hparams come from the constructor signature; the public attributes `init_scale`, `init_bias` and `init_method` are gone); `TrainablePCA.forward` drops a dead `isinstance` branch and a redundant device move.
  - anomaly: `RXGlobal.__init__` loses a commented-out constructor call and a repeated `eps` assignment, and the two `_flatten_bhwc` call sites are inlined; `RXGlobal.update` now rejects a batch that is not BHWC up front with a `ValueError`, where it used to accept it and fail at the first inference batch.
  - scripts: `docs_postprocess_gh_pages.py` drops a forwarding-only `PostprocessError.__init__` (the message is positional only now), turns `_banner_html()` into the constant `BANNER_HTML` and lets `_inject_noindex` decide the unsupported-page branch on its own; `strip_notebook_videos.py` folds `_output_has_embedded_video` into `_output_has_video`.
- `cuvis-ai-schemas[full]` is capped below 0.13 for the 0.17 line: the composer pins only core and torch to the host, so a child environment composed on a core 0.17.x host would otherwise pick up a schemas release that drops the `ClearPluginCache` messages those cores dereference at import.
- `mypy` is part of the `dev` extra, so CI's Type Checking job runs it (the step failed to spawn before and `continue-on-error` kept the job green).
- The last mentions of the retired cookbook repository are gone from the maintainer notes, the deepeiou manifest comment, the adaclip tutorial and the pyproject comments; `tests/docs/test_no_private_repo_links.py` keeps only its blob-link check.
- Lock upgrades past the advisories published 2026-10-01: tornado 6.5.10 (GHSA-3hv7-mjh2-fv65, GHSA-c2m8-h5v5-343r, GHSA-chx6-46f5-w4vp) and urllib3 2.8.0 (CVE-2026-97687, CVE-2026-97688, CVE-2026-97689); both are transitive, no floor changes.
- Bumped the `cuvis_ai_builtin` manifest pin v0.17.2 -> v0.17.3 so composed child environments install this release (a lightweight tag: core resolves an annotated tag to the tag object, which current uv rejects).

## 0.17.2 - 2026-09-24

- `cuvis_ai_dataloader` manifest pin v0.8.0 -> v0.8.1: a recording without a labels file beside it is label-free, every frame of it carries an all-zero mask and the `normal` tag, and the cu3s data modules log one WARNING per val/test stage that holds such a recording. The CuvisNEXT training wizard's split designer places such recordings in val and test like any other since its 2026-09-18 build; with v0.8.0 their batches carried no mask, so the wizard's run died at its first validation frame with `Node 'metrics_auroc' missing required input 'targets'` (after the threshold calibration had already seen 93 scores against 53 targets, a mismatch it survived). `tests/configs/test_trainrun_reader_flags.py` now also refuses a manifest older than 0.8.1. Stated plainly: an unlabelled anomaly in val or test scores as normal; the wizard preset's `params:` say so.
- Bumped the `cuvis_ai_builtin` manifest pin v0.17.1 -> v0.17.2 so composed child environments install this release.

## 0.17.1 - 2026-09-23

- torch and torchvision resolve from the cu130 wheel index on aarch64 Linux checkouts (Jetson Thor, JetPack 7). The cu128 index serves an SBSA aarch64 wheel whose kernels stop at sm_120, so `uv sync` on a Thor installed cleanly and every CUDA kernel failed with "no kernel image is available for execution on the device". Other platforms keep cu128. Both index pins stay scoped to the `cuda` dependency group, and the torch/torchvision floors are declared once per platform fork because uv assigns one index per fork.
- torchcodec is no longer a dependency. cuvis-ai imports it nowhere; it was declared so `cuvis-ai-core`'s video reader could decode on the GPU. Its shared library is built per torch release and fails at import next to any other torch, and that import error is not the one core catches, so a plain `pip install cuvis-ai` (PyPI's torch 2.14 beside torchcodec 0.11) broke video input instead of falling back. Core now reads video with OpenCV unless a torchcodec matching the installed torch is present; the OpenCV path reopens the file per frame, so long MP4 inputs read slower without one (the installation page shows how to add it). `tests/test_pyproject_torch_sources.py` asserts it stays out of the dependencies, the extras and the lock.
- `tests/test_pyproject_torch_sources.py` guards the fork: the markers parse and partition Jetson / Linux x86_64 / Windows, the base requirements mirror them, the lock's resolution markers select exactly one torch and torchvision entry per platform and Python minor, the cu130 entries ship an aarch64 wheel and the cu128 entries an x86_64 and a Windows wheel for every supported CPython. `tests/plugins/test_builtin_manifest_pin.py` ties the `cuvis_ai_builtin` manifest tag to the newest CHANGELOG version; the pin had stayed at v0.16.0 through six releases.
- Installation page: Python 3.11 to 3.13 (the page said 3.10 minimum). A Jetson / aarch64 section states that the cu130 wheels need a CUDA 13 driver, that JetPack 6 is not covered for that reason, and that an aarch64 host still on a CUDA 12 driver has to reinstall torch from the cu128 index by hand and run with `uv run --no-sync`, because the lock binds aarch64 Linux to cu130 whichever dependency groups are synced.
- The `no-local-sources` CI guard also inspects list-form `[tool.uv.sources]` entries, the shape the torch fork introduces; a `path` inside a fork list failed to trip it.
- Lock upgrades past published advisories: anyio 4.14.2 (CVE-2026-63374, CVE-2026-64847), gitpython 3.1.62 (PYSEC-2026-3982/3983/3984; the floor follows the lock), jupyter-server 2.21.1 (CVE-2026-86049), soupsieve 2.9.2 (CVE-2026-85999, CVE-2026-86000), mkdocs-material 9.7.7 (PYSEC-2026-3864, docs extra).
- Bumped the `cuvis_ai_builtin` manifest pin v0.16.0 -> v0.17.1 so composed child environments install this release.
- `sam3` manifest pin v0.5.0 -> v0.5.1: `SAM3PointExpansion` no longer raises on a prompt without a positive point; the plugin floors `pytorch-lightning>=2.6.6` (PYSEC-2026-3967) and `cuvis-ai-core>=0.17.3`.
- `cuvis-ai-core>=0.17.3` floor and lock (0.17.3 differs from 0.17.2 only by the `pytorch-lightning>=2.6.6` floor this lock already meets). A composed child environment pins the host's exact core version, so a sam3 v0.5.1 child from a host on core 0.17.2 had no resolution.
- The CuvisNEXT wizard preset reads one frame ahead of the model step: `read_ahead: 1` in `dinomaly_custom_cuvisnext.yaml`. At `batch_size: 1` the SDK read of the next frame used to wait for the model step on the current one; cuvis-ai-dataloader 0.8.0 (manifest pin v0.8.0) overlaps the two on a reader thread inside the training child. On the tester dataset (96 training and 84 validation frames of 1000x1080x61 Reflectance, RTX 5070 Ti laptop, 12 GB) the training step falls from 0.24 to 0.165 s, a 3-epoch run from 365 to 297 s and the wizard's run (20 epochs with early stopping, which ended every run after 7) from 631 to 488 s, with the identical AUROC curve and the same peak device memory as before (5365 MiB), because depth 1 reads on the recording's own SDK handle. Depth 2 was worth 2 percent more for four extra handles and 354 MiB; `cuda_cubes` on top another 9 percent for 294 MiB, which waits for the 8 GB acceptance run. `tests/configs/test_trainrun_reader_flags.py` refuses a shipped trainrun that sets a reader lever the pinned dataloader does not know or that needs `num_workers` above 0; where the dataloader is installed, a second test runs every shipped trainrun through the plugin's own option parser as a cross-check of that table.
- `FixedWavelengthSelector` and `PercentileNormalizer` count frames, not batches, in `running` mode. Both nodes took one percentile over the whole batch and advanced their counter once per forward call, so `running_warmup_frames` and `freeze_running_bounds_after_frames` meant batches at `batch_size > 1`, a boundary could only fall between batches, and a batch mixed its frames' percentiles. The shared per-frame step (`cuvis_ai/node/_running_bounds.py`) counts every frame, folds each frame's own percentiles into the bounds and scales warmup frames with their own quantiles, so four frames in one batch give the same bounds and outputs as the same frames one at a time. Batch-1 runs and their checkpoints are unchanged; a checkpoint saved at `batch_size > 1` before its bounds froze carries a count in batches and resumes with that integer read as frames (it freezes later, bounds intact), which no shipped trainrun produces.
- The running modes take one `torch.quantile` call per batch (both quantiles from one sort) and none for frames past the warmup and the freeze, where the result was discarded; the frame counter is read once per batch instead of once per frame. On a 1000x1080x3 frame on CPU that halves the per-frame cost during the accumulation window and removes it afterwards; checkpoints and outputs are unchanged.

## 0.17.0 - 2026-09-17

- **The `cu3s` data module moves to cuvis-ai-dataloader 0.7.0, which requires the C++ Cuvis SDK 3.6.0.** The plugin manifest pins `v0.7.0`; its `cu3s` extra installs the `cuvis` 3.6.0.0 binding, which fails at import against a 3.5.x runtime (`DLL load failed while importing _cuvis_pyil`), so a machine that reads cu3s files needs SDK 3.6.0 installed before this release. That requirement is why this is a minor version: CuvisNEXT's managed environment pins `cuvis-ai<0.17` and lifts the cap with its next release, which provisions SDK 3.6.0. The installation page names the 3.6.0 requirement and checks the binding with `cuvis.version()`.
- **What 0.7.0 brings to cu3s pipelines and training**, all off by default and documented in the dataloader README: `read_threads` reads a batch on several session handles sharing one `ProcessingContext` (about 4x on a GPU at eight threads; `batch_size` is the lever, `num_workers` stays 0); `sdk_cuda` selects the SDK's processing device (default GPU, which restores what the SDK did on its own before 3.6.0, where a process that never asks processes on the host); `cuda_cubes` hands out device-resident cubes as CUDA tensors, which `CU3SDataNode` consumes unchanged (verified with the blood-perfusion NDVI preset on the Lentils recording). The shipped trainruns keep all three at their defaults.

## 0.16.5 - 2026-09-17

- **The `cuvis_ai_dataloader` plugin manifest pins v0.6.4**, which floors the Windows cu3s
  bindings to the 3.6.0 Cuvis SDK. The `cuvis` wrapper loads its native DLLs from the
  machine-wide SDK (`%CUVIS%`), so the binding version must match the installed DLLs; the
  dataloader's old `cuvis-il<3.5.4` win32 cap left 3.5.3.2 bindings loading the 3.6.0 DLLs
  the CuvisNEXT installer ships. No other change; the composed cu3s child env now resolves
  matched 3.6.0 bindings on Windows.

## 0.16.4 - 2026-09-15

- **The public docs are runnable for anonymous readers again.** Every link into the private `cuvis-ai-cookbook` repo is replaced by the packaged pipeline/trainrun YAML or the notebook it stood for (the gRPC client-example links, which had no public equivalent, are dropped). The quickstart is one verified flow: `uv run provision` for the `cu3s` data module (a fresh `uv sync` does not install `cuvis-ai-dataloader`), `dataset download lentils`, inspect the RX pipeline, fit it with `restore-trainrun --trainrun-path configs/trainrun/rx_statistical.yaml --mode train`, then `restore-pipeline` on the fitted `outputs/rx_statistical/trained_models/RX_Statistical_restored.yaml`; every command names `Lentils_000.cu3s`, the file the dataset ships. The statistical-training recipe declares its train split (`DataSplitConfig` + a `file_indices` `Selector`), which the cu3s module requires before it fits. Commands for pipelines under the packaged `configs/` tree no longer pass `--plugins-dir cuvis_ai/configs/plugins`: `restore-pipeline` discovers that sibling catalog itself and, given the same directory twice, rejected every manifest as a duplicate plugin name, so all 13 documented commands failed. The 12 trainruns the docs point at write `outputs/<name>` instead of a literal `outputs\<name>` directory, and the 13 pipeline presets with a TensorBoard sink plus the three trainruns with a checkpoint `dirpath` get the same forward slashes. `tests/docs/test_no_private_repo_links.py` guards both the cookbook links and that every `github.com/.../cuvis-ai` blob or tree link resolves to a path in the repo.
- **`configs/trainrun/rx_statistical.yaml` is statistical-only.** Its `training:` block sent `restore-trainrun` down the gradient path, which failed with an empty optimizer parameter list because the RX pipeline has nothing to train by gradient; without the block the run fits the statistical nodes on the Lentils train split, scores the test split and saves the pipeline with its weights.
- **`TensorBoardMonitorNode` closes its writer through an `atexit` hook instead of `__del__`.** Closing during interpreter shutdown blocked forever in TensorBoard's event-writer `stop()`, so `restore-trainrun` on a pipeline with the TensorBoard sink never returned after logging "Complete"; `__del__` now skips the close while the interpreter finalizes.
- **Docs SEO: `docs.cuvis.ai/latest/` is the one indexable copy.** `site_url` moves to `docs.cuvis.ai` (was the `github.io` host) with mike's `canonical_version: latest`, `overrides/main.html` fills the outdated-version banner Material rendered empty, and the new `scripts/docs_postprocess_gh_pages.py` runs after every `mike deploy` from the shared `.github/actions/deploy-docs` action used by the release and the manual redeploy workflows: it validates the `gh-pages` tree (one `latest` alias, on the highest version), injects `noindex` and the banner into every non-latest version's HTML, removes `llms.txt`, `llms-full.txt` and the sitemaps from old versions, and writes a root `robots.txt` pointing at `/latest/sitemap.xml`. `pyproject.toml`'s Documentation URL is `https://docs.cuvis.ai/latest/`.

## 0.16.3 - 2026-09-11

- **Every shipped preset carries one category tag, the word the CuvisNEXT pipeline pickers filter on.** `metadata.tags` of all 42 presets under `configs/pipeline/` now hold exactly one of `anomaly`, `segmentation`, `tracking`, `thickness`, `medical`: 28 already did; `anomaly` joins the adaclip, rx and deep_svdd presets beside their existing tags, `medical` the blood-perfusion NDVI preset. The seven sam3/rtsam2 `*_view` presets are tagged `cuvisnext`, the tag the pickers list by default, alongside the two wafer `_cuvisnext_cube` presets. Nothing is removed: `anomaly_detection` stays on the three presets that carried it, so `filter_tag="anomaly_detection"` discovery queries keep their results. `tests/configs/test_pipeline_preset_metadata.py` pins the vocabulary (cuvis-next mirrors it), one category per preset and the `cuvisnext` set; the pipeline concepts page documents both tags. No dependency floor changes.

## 0.16.2 - 2026-09-10

- **The cu3s data module opens only the recordings a run uses.** `configs/plugins/cuvis_ai_dataloader.yaml` moves to `v0.6.3`, which takes the assigned recordings as an explicit `files` list (what CuvisNEXT now sends) and, without one, narrows a folder by the sources the split's selectors name. Enumeration previously built a full reader for every `*.cu3s` under `data_dir` before any selector was applied: an SDK session, a processing context and a read of measurement 0 each. `configs/trainrun/dinomaly_custom_cuvisnext.yaml` documents the list next to `data_dir`; the key stays absent so the preset still runs against an older data module.
- **Security: `pytorch-lightning>=2.6.6`** (PYSEC-2026-3967). Through 2.6.5, `_load_state` imports and executes module names taken from a checkpoint's `_instantiator` hyperparameters, which gets past `weights_only=True`, so `LightningModule.load_from_checkpoint` on a checkpoint from an untrusted source was remote code execution. Every trainrun restore path loads checkpoints that way.
- Floor `cuvis-ai-core>=0.17.2`, which warns when a selector matches some of what it asked for but not all: a `file_indices` selector naming frames a recording does not have used to train on the subset silently.

## 0.16.1 - 2026-09-09

- **One training preset for the CuvisNEXT Train wizard: `dinomaly_custom`.** New `configs/pipeline/anomaly/dinomaly/dinomaly_custom.yaml` is the Dinomaly training pipeline on a fixed 542/902/886 nm three-band projection (`FixedWavelengthSelector` named `custom_selector`: the bands AdaCLIP's concrete channel selector converged to on the lentils dataset), the recipe of the 2026-09-01 user training, brought onto the current preset contract: `TwoStageBinaryDecider` with `image_threshold: null` and `pixel_threshold: null`, `pixel_stride: 2` on both metric nodes. New `configs/trainrun/dinomaly_custom_cuvisnext.yaml` runs it for the gRPC `RestoreTrainRun` path: 20 epochs, AdamW 2e-3, `reduce_on_plateau` (patience 3) and early stopping (patience 5) on `metrics_auroc/auroc_pixel`, the checkpoint on the same metric with `save_last`, `release_cuda_cache_on_validation: true`. The wizard offers this trainrun and starts it with these values unless its Advanced step edits them.
- **Removed `dinomaly_rgb_cuvisnext.yaml`, `dinomaly_cir_cuvisnext.yaml` and `adaclip_supervised_cir_cuvisnext.yaml`.** The wizard no longer lists them and nothing else consumed the flat trainruns; their training pipelines (`dinomaly_rgb.yaml`, `dinomaly_cir.yaml`, `adaclip_supervised_cir.yaml`) stay, and the recipes remain in the history. `tests/configs/test_cuvisnext_training_presets.py` now guards the one trainrun and the three Dinomaly pipelines' pixel stride; `test_pipeline_presets_valid.py` pins the custom preset's spine node names, wavelengths and decider (a trainrun checkpoint is keyed by node name).

## 0.16.0 - 2026-09-07

- Plugin manifests carry the weights their plugins need: `emit_metadata` projected the `WEIGHTS` tuples of sam3, rtsam2, adaclip and dinomaly into a `weights:` block of `sam3.yaml`, `rtsam2.yaml`, `adaclip.yaml` and `dinomaly.yaml` (pins, sizes, licences, `used_for` labels, selector and explicit-path hparams), and `cuvis_ai/configs/plugins/weights.index.json` is the registry cuvis-ai-core builds from them (`download-model list --json`), regenerated with `uv run python -m scripts.weights_index` and kept byte-exact by `tests/plugins/test_weights_declarations.py`; the new `weights_compat` workflow installs each plugin at its pinned tag and runs `emit_metadata --check` whenever a manifest changes. Plugin pins: sam3, rtsam2 and adaclip `v0.5.0`, dinomaly `v0.8.0`. Floors `cuvis-ai-core>=0.17.1` (plugin-declared registry, `download-model status/export/import/remove/schema` with `--plugins-dir` and `--progress-json`, datasets marker contract; the built-in plugin rows left core, so upgrade the plugins together with core) and `cuvis-ai-schemas[full]>=0.12.0` (`PluginWeightEntry`).
- The Model Weights page covers the cache contract, `status --verify`, the export/import runbook for training rooms and air-gapped sites, `remove`, the CuvisNEXT path, a troubleshooting table and the plugin-author contract (`weights.py`, `ModelWeights.register`, `emit_metadata`, the index and the release step); the plugin development guide points at it.
- Datasets catalog in sync with the `cubert-gmbh` Hugging Face organisation: pages for `XMR_Lentils`, `XMR_Industrial_FOD_Lentils` and `X4_SWIR_Industrial_FOD_Bedding` join the three demo pages, and the catalog index is generated from cuvis-ai-core's dataset registry (`scripts/generate_dataset_catalog.py`: camera, size, files, task, licence and the `uv run dataset download` command per dataset) so it cannot drift again.
- Data manifests for the annotated public datasets: `industrial_fod_lentils.yaml` (the declared train 808 / val 148 / test 180), `industrial_fod_lentils_normals.yaml` (the train-on-normals 308 / 148 / 180 the dataset bakes for Dinomaly) and `industrial_fod_bedding.yaml` (193 normal train frames, 59 val), with the universe CSVs the `cu3s_multi` data module reads under `configs/data/universes/` (copy one beside the downloaded data; `dataset download` does not write it yet) and `tests/configs/test_data_configs_valid.py` checking every source against the datasets' pinned file lists. `tracking_cap_and_car.yaml` is gone: it pointed at absolute paths of a private 2024 capture and ran for nobody.
- The rtsam2 presets say where the EfficientTAM checkpoint comes from when `model_dir` is not set (`download-model download efficienttam_s`).

## 0.15.2 - 2026-09-07

- **`AnomalyDetectionMetrics` gains a `pixel_stride` hparam: the pixel metrics score every s-th row and column instead of every pixel.** `decisions`, `targets` and `logits` are subsampled on H and W before anything is flattened and before the AP sigmoid, so the transient copies a validation step allocated (measured ~20 MiB per step at 1000x1080, from the flattened copies and the duplicate sigmoid) shrink by about `sÂ²`. The default is `1`, so an existing pipeline is bit-for-bit unchanged; the `scores` grid is never touched, so the decider, the mask overlay and the score heatmap still see the full frame. The five torchmetrics objects are also constructed with `validate_args=False` (the per-call check sorted the whole input to prove it was binary, which the typed ports already guarantee), and bool targets are fed as bool instead of being promoted to int64. A `pixel_stride` that is not an int >= 1 is refused by name at construction.
- **The Dinomaly training presets set `pixel_stride: 2` on both metric nodes.** `dinomaly_rgb.yaml` and `dinomaly_cir.yaml` stride the `AnomalyDetectionMetrics` node and the plugin's `AnomalyAUROCMetrics` node, which leaves 270 000 pixels per frame at 1000x1080. That is deliberately still above 50 000: under that count torchmetrics takes a vectorized path that allocates an `[N, thresholds]` int64 matrix (stride 5 measured 198 MiB), so a more aggressive stride would cost more memory than a mild one. The node warns once when a stride drops it below that cutoff. `dinomaly_cir_lentils.yaml` is inference-only and carries no metric nodes, so it is unchanged.
- **The three CuvisNEXT trainruns opt into `release_cuda_cache_on_validation: true`** (`dinomaly_rgb_cuvisnext.yaml`, `dinomaly_cir_cuvisnext.yaml`, `adaclip_supervised_cir_cuvisnext.yaml`). The flag is off by default in the schema; with it on, cuvis-ai-core collects and empties the CUDA cache around each validation pass so the validation activations reuse freed blocks instead of growing the reserved pool. This is the in-app path that ran out of memory on 8 GB laptops at the first validation pass.
- Bumped the `dinomaly` manifest pin v0.7.0 -> v0.7.1 for the matching `pixel_stride` on `AnomalyAUROCMetrics`.
- Requires `cuvis-ai-core>=0.16.3` (the shared `subsample_hw` / `warn_below_vectorized_cutoff` helpers and the validation-memory callbacks) and `cuvis-ai-schemas[full]>=0.11.0` (`release_cuda_cache_on_validation`, plus the forwarded `limit_train_batches` / `limit_val_batches` / `num_sanity_val_steps` trainer keys).
- Docs: the training concept page describes the threshold calibration phase that follows the fit (which deciders re-fit what, where it runs, what the trainrun reports, when it is skipped, the val-on-val caveat) and notes that calibrated thresholds live in the pipeline yaml.

## 0.15.1 - 2026-09-04

- `BinaryDecider`, `QuantileBinaryDecider` and `TwoStageBinaryDecider` gain `calibrate(scores, targets)`: re-fit the decider's own decision rule to F1-max on a labelled validation split, written to the live attribute and to `hparams`, so the saved pipeline yaml carries the value (the `.pt` is unchanged). This is the node half of the in-training calibration phase; the trainrun hook lands in cuvis-ai-core.
- The F1-max sweep math moved from `scripts/calibrate_thresholds.py` into the shared `cuvis_ai/node/deciders/_calibration.py`; the CLI and the new methods run the same code and report the same values.
- Calibrated thresholds are exact in float32 (the space the deciders compare in) and sit at the midpoint of the F1-max plateau instead of on a validation sample; the two-stage gate reuses the exact stage-1 statistic of `forward`.
- `BinaryDecider` calibration sweeps float32 sigmoid probabilities directly, so saturated logits no longer map to an unreachable threshold; the CLI binary mode follows.
- `CalibrationError` (a `ValueError`) names the bad input: mismatched shapes, non-finite scores, single-class targets, or a `QuantileBinaryDecider.reduce_dims` the sweep cannot honour.
- The sweeps count true and false positives for all candidates in one pass per frame (sorted scores plus `searchsorted`), so calibration on a large validation split no longer scans every pixel once per candidate.

## 0.15.0 - 2026-09-04

- **Plugin model weights come from the public `cubert-gmbh` Hugging Face mirrors; no Hugging Face account or token is needed any more.** The manifest pins move to the plugin releases that resolve their weights through the cuvis-ai-core 0.16.0 registry: `sam3` v0.4.0 (SAM3 checkpoint from `cubert-gmbh/sam3`), `rtsam2` v0.4.0 (EfficientTAM from `cubert-gmbh/efficient-track-anything`, now including the 512x512 variants), `adaclip` v0.4.0 (CLIP backbone and AdaCLIP heads from `cubert-gmbh/clip` and `cubert-gmbh/adaclip`, `gdown` dropped) and `dinomaly` v0.7.0 (DINOv2 backbone from `cubert-gmbh/dinov2`). Core floor raised to `cuvis-ai-core>=0.16.0`. The cache folder names change (`models--cubert-gmbh--*`), so an existing install downloads its weights once more; `uv run download-model download <name>` provisions them ahead of an offline gRPC run.
- **New docs page [Model Weights](docs/workflows/model-weights.md)**: which weights each plugin downloads, `download-model list` and `download` usage, provisioning for the offline child runtime, custom or private weights, and the licence of every mirrored file. `.env.example` now says `HF_TOKEN` is only needed for private or custom repos.

## 0.14.0 - 2026-09-04

- **`TwoStageBinaryDecider.image_threshold` is optional and defaults to `None` (gate off).** With no gate every frame reaches stage 2; with `pixel_threshold` also unset the node produces the same decisions as `QuantileBinaryDecider` for `[B, H, W, 1]` input (tested bit for bit). A value that is not a finite number (a string, a bool) is refused by name instead of being coerced; the same check now covers `pixel_threshold`. Behaviour change only for `TwoStageBinaryDecider()` with no arguments (the old default gated at 0.5 in raw score space); every shipped preset that uses the class sets `image_threshold` explicitly. Per-frame debug logging is lazy, so a live camera path no longer pays whole-tensor `.item()` syncs when debug is off.
- **Training presets ship the two-stage decider with both thresholds unset.** `dinomaly_cir.yaml`, `dinomaly_rgb.yaml` and `adaclip_supervised_cir.yaml` (the pipelines behind the `*_cuvisnext` trainruns) replace `QuantileBinaryDecider` with `TwoStageBinaryDecider` carrying `image_threshold: null`, `top_k_fraction: 0.001`, `quantile: 0.995`, `pixel_threshold: null`; the adaclip node is renamed `decider`. A CuvisNEXT-saved run therefore exposes the two keys an operator sets after training. Runs trained before this release keep their always-on quantile decider and cannot be gated from the picker: retrain them (a 1-epoch run takes minutes). `tests/configs/test_cuvisnext_training_presets.py` guards the keys.
- **Execution stages are declared on the node class** (cuvis-ai-core 0.15.0, `EXECUTION_STAGES`). Losses, metrics, the TensorBoard sink and the artifact visualizers declare their stages on the class body; the copied `consume_base_kwargs` blocks, the `LossNode` assert and the `execution_stages` forwarding in `TopKIndices` are gone. A node's stages are exactly its class declaration: a pipeline yaml cannot move a node per instance (the inert `execution_stages: null` that older presets carried is accepted and dropped; any other value fails at load with a `TypeError` naming the node). The 15 `execution_stages: null` keys are stripped from the shipped presets.
- **Stage and lifecycle-tag audit of the builtin nodes.** `TensorBoardMonitorNode` runs in train/val/test (was ALWAYS) and creates its log directory and `SummaryWriter` on first use instead of in `__init__`, so loading a pipeline for inference writes no TensorBoard directory; it gains the `TRAINING` tag and a `cleanup()` hook. `ScoreHeatmapVisualizer`, `AnomalyMask`, `RGBAnomalyMask` and `CubeRGBVisualizer` run in val/test (they claimed INFERENCE although the TensorBoard sink is their only consumer) and gain `EVALUATION`; `PCAVisualization`, `PipelineComparisonVisualizer`, `ChannelWeightsViz`, `ChannelSelectorFalseRGBViz` and `ImageArtifactVizBase` gain lifecycle tags; `DistinctLabelCount` and `DeepSVDDCenterTracker` gain `INFERENCE` because they deliberately run there. New `tests/test_node_lifecycle_consistency.py` enforces: losses/regularizers never run at inference; a node pruned at inference carries `TRAINING`/`EVALUATION`; a `TRAINING`/`EVALUATION` node without `INFERENCE` is pruned at inference (augmentations exempt, they sit inline); an `INFERENCE` node runs there. The builtin manifest is regenerated so the exposed tags match (the regen also picks up doc summaries, an icon colour and a `caption` port that had drifted since the last regen).
- **CLI inference writes no TensorBoard artifacts for these visualizers any more** (`Predictor`, `restore-pipeline`). There is no yaml opt-in; `Predictor.predict(stage=ExecutionStage.TEST)` runs the val/test nodes over a labeled split when their output is wanted.
- **A restored channel selector no longer replays its warmup.** `ChannelSelectorBase._norm_frame_count` is a buffer (as in `PercentileNormalizer`), so the running-normalization warmup/freeze state is saved with the weights. Checkpoints written before this release carry no counter: strict loading accepts them and treats a fitted checkpoint as warm and frozen, an unfitted one keeps warming up. Measured on one Dinomaly run, re-warming had cut the clean/contaminated score separation from 0.082 to 0.009.
- `calibrate-thresholds` handles a two-stage decider whose gate is off (`image_threshold: null`): the current-preset row scores every frame and prints "gate off" instead of failing on `float(None)`.
- Relocked `tornado` 6.5.7 -> 6.5.8 and `transformers` 5.7.0 -> 5.16.1 (floor raised to match, `tokenizers` and `safetensors` follow) for the pip-audit advisories GHSA-8423-8fgw-73vq, CVE-2026-82397 and CVE-2026-9856; torch stays on the cu128 2.11.0 wheels.
- Bumped the plugin manifest pins to the releases that declare their execution stages on the class: `adaclip` v0.3.1 -> v0.3.2, `dinomaly` v0.6.3 -> v0.6.4, `cuvis_ai_inspecscrap` v0.2.4 -> v0.3.0 (the `execution_stages` constructor parameter of `MulticlassSegmentationMetrics` and `RgbLabelToClassIndex` is gone), `unet` v0.2.2 -> v0.3.0 (the same for `SegMetrics`; the profiling examples drop the file-reading source from the config instead of muting it), `augment` v0.4.2 -> v0.4.3.
- Bumped the `cuvis_ai_builtin` manifest pin v0.13.8 -> v0.14.0 so composed child environments install this release.
- Regenerated the `cuvis_ai_inspecscrap` manifest capabilities with `emit_metadata` against v0.3.0: the hand-written compact list becomes full entries with icons, port specs and doc summaries, so `emit_metadata --check` passes for it again.
- The metal-scrap notebook follows the plugin: it installs `cuvis-ai-inspecscrap` v0.3.0, drops the `execution_stages` argument from its dense-inference metrics sink and runs that pass with `Predictor.predict(stage=ExecutionStage.TEST)`, so the val/test metrics node scores the held-out frame instead of being pruned at inference.
- Added the `channel_selector_lentils` use-case notebook: a `ConcreteChannelMixer` learns the 3-band custom selector through frozen AdaCLIP on the lentils dataset; baked from a full 20-epoch run with the test metrics read off the metric nodes.
- Every `notebooks/use_cases` notebook now provisions its plugins through one standard cell (`uv run provision` against the packaged manifests, `%pip` on Colab); the Colab bootstraps install only `cuvis-ai` and manifest lookups use the packaged `cuvis_ai/configs`.
- Rewrote `notebooks/use_cases/README.md` and `docs/tutorials/running-notebooks.md` around the provisioning cell and removed the hand-written `git+` install lines.
- Requires `cuvis-ai-core>=0.15.0`.

## 0.13.8 - 2026-08-31

- `TwoStageBinaryDecider` gains an optional `pixel_threshold` hparam: when set, stage 2 applies the absolute raw-score-space cutoff instead of the per-frame `quantile`, so the flagged region follows the anomaly's size instead of a fixed per-frame pixel budget. Default `None` keeps the quantile fallback, so every shipped preset is unchanged. The `image_threshold` validation is relaxed from `[0, 1]` to any finite value - the gate compares raw-space top-k means, which are unbounded.
- Added the `calibrate-thresholds` CLI (`scripts/calibrate_thresholds.py`): runs a trained pipeline (CuvisNEXT GUI `saved/` layout or `restore-trainrun` layout) over a labeled val/test split and reports F1-optimal decider hparams plus before/after metrics and a JSON report. The sweep dispatches on the pipeline's decider class - 2-D image/pixel grid for `TwoStageBinaryDecider`, sigmoid-space threshold for `BinaryDecider`, flagged-pixel-fraction quantile for `QuantileBinaryDecider` - and collects scores from the port wired into the decider's `logits` input; `--decider-node`, `--scores-port` and `--mask-port` cover ambiguous pipelines.
- Bumped the `cuvis_ai_builtin` manifest pin v0.13.7 -> v0.13.8 so composed child environments install this release.

## 0.13.7 - 2026-08-31

- Added a `unet` plugin manifest to the default catalog (`cuvis_ai/configs/plugins/unet.yaml`, git-tag form pinned to cuvis-ai-unet v0.2.2). The catalog shipped manifests for `augment`, `dinomaly`, `adaclip`, `detr`, `sam3`, etc. but not `unet`, so any pipeline declaring `plugins: [unet]` (e.g. a DynUNet segmentation pipeline) failed with "required plugin 'unet' not found in catalog" even though cuvis-ai-unet is a released plugin; the manifest lets it resolve and auto-provision like the other bundled plugins. Capabilities (verified with `scripts/emit_metadata --check` against v0.2.2): `DynUNet`, `DiceLoss`, `CrossEntropyLoss`, `OHEMCrossEntropyLoss`, `SegMetrics`, `SegmentationAnomalyScore`. The pin required cuvis-ai-unet v0.2.2, which scopes its torch cu128 index pin to a `cuda` dependency group (0.13.4 pattern): v0.2.0/v0.2.1 still carried the unscoped `[tool.uv.sources]` pin that the 0.13.5 sweep removed from every other cataloged plugin, and cataloging it would have re-introduced the conflicting-torch-indexes child-environment failure on non-cu128 hosts (Jetson Thor cu130). unet's base dependencies audited clean for aarch64 wheel coverage.
- Bumped the `cuvis_ai_builtin` pin v0.13.6 -> v0.13.7 so composed child environments install this release.

## 0.13.6 - 2026-08-31

- Bumped the `dinomaly` manifest pin v0.6.2 -> v0.6.3: `DinomalyDetector` now aligns the returned anomaly map to the input pixel grid (new `align_map_to_input` hparam, default on), removing the radially outward shift caused by anomalib's `align_corners=True` patch upsample (up to ~12 px at the frame edge at 448). Score values are unchanged, only where they land; a deployed decider `image_threshold` tuned on the old maps is worth a re-check, and `align_map_to_input: false` reproduces the previous behaviour. No port or dependency changes.
- Added `ValNormalAnomalyMean` to the `dinomaly` manifest capabilities: the label-free monitoring metric (running mean of the image-level `anomaly_score` per stage/epoch, shipped by the plugin since v0.6.0) was missing from this repo's copy of the manifest, so it never appeared in the node catalog. Entry generated with `scripts/emit_metadata` (category `metric`, tags `[anomaly, evaluation]`); the regeneration also normalized the embedded `icon_svg` strings of the four existing entries from CRLF to LF, so `emit_metadata --check` passes again.
- Bumped the `cuvis_ai_builtin` pin v0.13.5 -> v0.13.6 so composed child environments install this release.

## 0.13.5 - 2026-08-31

- Thor/aarch64 plugin sweep. Bumped the `sam3` manifest pin v0.3.2 -> v0.3.3: decord 0.6.0 ships no aarch64 wheel and no sdist, so the sam3 child environment failed to install on Jetson Thor; v0.3.3 gates the dependency to the platforms decord ships wheels for (only upstream video-file loaders import it, the nodes and REST API use the cv2 path).
- Bumped the `cuvis_ai_dataloader` pin v0.6.1 -> v0.6.2, `augment` v0.4.1 -> v0.4.2, `cuvis_ai_inspecscrap` v0.2.3 -> v0.2.4, and `wafer_thickness` v0.3.0 -> v0.3.1: these four still carried the unscoped torch cu128 index pin that 0.13.4 removed from cuvis-ai itself, so any composed child environment declaring them failed with conflicting torch indexes on non-cu128 hosts (Jetson Thor, cu130). All four now scope the pin to a `cuda` dependency group, which consumers never install.
- Bumped the `cuvis_ai_builtin` pin v0.13.4 -> v0.13.5 so composed child environments install this release.
- Remaining plugins audited for aarch64 wheel coverage of their base dependencies (wheels-only resolution for `aarch64-manylinux_2_39`): dinomaly v0.6.2, adaclip v0.3.1, deepeiou v0.2.2, trackeval v0.1.4, and ultralytics v0.1.4 are clean; decord was the only wheel gap across the catalog. The dataloader `[cu3s]` extra still requires cuvis-il, which has no aarch64 build.

## 0.13.4 - 2026-08-27

- Scoped the torch / torchvision cu128 index pin to a `cuda` dependency group (installed by default in this checkout). uv reads a git dependency's `[tool.uv.sources]`, so the unscoped pin reached every composed child environment through the `cuvis_ai_builtin` manifest and made `uv lock` fail with conflicting torch indexes on any host whose torch is not cu128 (Jetson Thor, cu130); every pipeline failed there, not only RTSAM2. CuvisNEXT's managed environment picks this up once its env spec moves to cuvis-ai-schemas 0.10 / cuvis-ai-core 0.13+.
- Bumped the `rtsam2` manifest pin v0.3.0 -> v0.3.1 (the same fix on the plugin side) and the `cuvis_ai_builtin` pin v0.13.3 -> v0.13.4 so composed child environments install this release (the first one whose pyproject carries no unscoped torch index pin).
- Plugin-development guide: corrected the claim that `[tool.uv.sources]` / `[[tool.uv.index]]` never travel; uv does read them from git and path dependencies, so a plugin must scope any torch index pin to a dependency group.

## 0.13.3 - 2026-08-27

- Bumped the `cuvis_ai_dataloader` manifest pin v0.6.0 -> v0.6.1: composed child environments could resolve dataclass-wizard >= 1.0 through the open floor and then silently rasterize every RLE-object COCO `segmentation` to 0 px (lost ground truth); 0.6.1 carries the payload verbatim on every wizard version, fails loudly on unrecognized payloads, and caps `dataclass-wizard<1.0` in the `coco` extra.
- Bumped the `cuvis_ai_builtin` manifest pin v0.13.1 -> v0.13.2 so composed child environments install the released cuvis-ai matching the host.

## 0.13.2 - 2026-08-26

- `MinMaxNormalizer` now implements `max_initialization_frames: int | None = None`: `statistical_initialization` consumes at most that many frames (slicing the final batch and stopping the stream early) instead of always scanning the whole training stream. The kwarg was previously swallowed into hparams as a silent no-op, so configs that already set it (the shipped `dinomaly_rgb` / `dinomaly_cir` presets with `max_initialization_frames: 20`, and the dinomaly plugin's trainrun configs and notebooks) now take effect.

- Bumped the `dinomaly` manifest pin v0.6.1 -> v0.6.2: `AnomalyAUROCMetrics` now opts into the trainer's pooled epoch-end reduction (`POOLED_METRIC_NAMES` / `pooled_metrics()`), so the reported val/test AUROC is one exact pooled `compute()` per epoch instead of the batch-size-biased mean of per-batch running values.

- Added `rtsam2_point_expansion_postprocess_view.yaml`: the RTSAM2 point-expansion view
  pipeline with a `MaskRobustifier` cleanup pass (same open/close, `min_area`, and
  keep-every-component settings as the SAM3 postprocess variant).
- Bumped the `cuvis_ai_builtin` manifest pin v0.13.0 -> v0.13.1 so composed child environments install the released cuvis-ai matching the host.
- Raised the `cuvis-ai-core` floor to 0.13.0 (and `cuvis-ai-schemas[full]` to 0.10.0): the release that forwards `SetProfiling` / `GetProfilingSummary` to the child runtime. Profiling had been dead for every plugin pipeline since core 0.7.0's child-env orchestrator - the parent holds no pipeline, so both RPCs always failed with FAILED_PRECONDITION and profiling summaries came back empty.

## 0.13.1 - 2026-08-24

- Added the `wafer_thickness` plugin manifest (pinned `v0.3.0`, the release that renames the
  `WaferThickness` uncertainty output from `order_disagreement` to `uncertainty`) and the four
  wafer SiO2 thickness presets under `configs/pipeline/wafer_thickness/` (1000 nm and 500 nm
  regimes, each as a base pipeline and a `_cuvisnext_cube` variant).
- Bumped the `cuvis_ai_builtin` manifest pin v0.12.1 -> v0.13.0 so composed child environments install the released cuvis-ai matching the host.

## 0.13.0 - 2026-08-24

- Security: bumped hydra-core 1.3.2 -> 1.3.5 (floor >=1.3.5, lock-aligned; CVE-2026-68508 fixed in 1.3.4, arbitrary code
  execution when untrusted config reaches `hydra.utils.instantiate()` â€” 1.3.4 adds a
  dangerous-target blacklist).
- **Breaking: `CocoTrackMaskWriter` now defaults to standard image-keyed COCO output.**
  The mask-tracking writer previously emitted a YouTube-VIS-shaped track dialect
  (top-level `videos`, one annotation per track with per-frame parallel arrays, no
  `image_id`) that pycocotools â€” and with it the training-side `CocoLabeler`, plus
  `cuvis-ai-trackeval`, the occlusion nodes, and `append_tracking_metrics` â€” cannot read.
  The default output is now standard COCO: per-frame `images` records plus one annotation
  per (track, frame) carrying an RLE `segmentation`, `bbox`/`area`, `iscrowd: 1`, and
  additive `score`/`track_id` keys, with per-frame image dimensions. All pipeline configs
  that wire the writer inherit the new default. The legacy shape stays available as an
  explicit opt-in via the new `dialect` parameter (`dialect: video`); files already on
  disk keep working everywhere (`TrackingResultsReader`, the prompt nodes, and
  cuvis-ai-dataloader >= 0.6.0 read both dialects).
- `TrackingResultsReader`: the image-dialect (`coco_bbox`) path now also reconstructs the
  `mask` label map and `object_ids` from per-annotation RLE `segmentation` dicts (pixel
  value = `track_id`, annotation id when track_id is missing or negative; overlaps painted
  in ascending annotation-id order; RLE dimensions validated against the image record), and
  derives `bbox` from the RLE for bbox-less annotations. Pure bbox files behave exactly as
  before.
- Bumped the cuvis_ai_dataloader manifest pin v0.5.1 -> v0.6.0: `CocoLabeler` reads both
  COCO label dialects (legacy track-dialect files convert in memory) and rasterizes
  standard RLE-object segmentations, so tracked-session annotations train end to end.
- Security: refreshed the `pip` lock to 26.2 (PYSEC-2026-3721, doubly-encoded index URLs allowing arbitrary file placement).
- Bumped the rtsam2 plugin manifest pin v0.2.1 -> v0.3.0 and added its new `RTSAM2PointExpansion` capability: interactive single-frame point expansion (positive/negative clicks to one object mask), port-compatible with `SAM3PointExpansion` and re-promptable in place (every clicked frame re-seeds the predictor, so updated point sets refresh the mask deterministically; runs on CPU-only machines too). Added the matching `rtsam2_point_expansion.yaml` / `rtsam2_point_expansion_view.yaml` pipeline presets.
- Bumped the `cuvis_ai_builtin` manifest pin v0.12.0 -> v0.12.1 so composed child environments install the released cuvis-ai matching the host.

## 0.12.1 - 2026-08-20

- Bumped the plugin manifest pins to the uv-index-sweep releases: sam3 v0.3.1 -> v0.3.2, adaclip v0.3.0 -> v0.3.1, rtsam2 v0.2.0 -> v0.2.1, dinomaly v0.5.0 -> v0.6.1 (also picking up the 0.6.0 conformance release), cuvis_ai_dataloader v0.5.0 -> v0.5.1, deepeiou v0.2.1 -> v0.2.2, augment v0.4.0 -> v0.4.1, cuvis_ai_inspecscrap v0.2.2 -> v0.2.3. These releases clarify the plugins' `[tool.uv.sources]` / `[[tool.uv.index]]` tables as local-development-only: installs as a git dependency never read them, and composed child environments get their torch build from the host (cuvis-ai-core >= 0.12.1).
- Documented dependency resolution in composed child environments in the plugin development guide: what a plugin can and cannot influence (dependencies and version floors yes, resolver configuration no, `extras` on data-module capabilities as the only manifest knob), how cuvis-ai-core 0.12.1 mirrors the host's torch build into the child, and the failure modes (no host torch, unrecognized or mixed local version tags, a plugin torch floor above the host).
- **Added `DiceLoss` and `CrossEntropyLoss` segmentation loss nodes.** Multiclass-capable soft Dice (with an `include_background` toggle) and cross-entropy over BHWC logits `[B,H,W,K]` with integer targets `[B,H,W]`, subclassing the existing `LossNode` base (train/val/test stages) and registered in `cuvis_ai/configs/plugins/cuvis_ai_builtin.yaml`. Ports the two losses out of the cuvis-ai-unet plugin so it can drop its local copies.
- Bumped the `cuvis_ai_builtin` manifest pin v0.11.5 -> v0.12.0 so composed child environments install the released cuvis-ai matching the host.

## 0.12.0 - 2026-08-20

- Fixed the `cuvis_ai_builtin` plugin manifest to source this repo from a git tag pin (`repo` + `tag` + `package_name: cuvis-ai`) instead of a relative `path`: the path resolved against the manifest's own directory, which is `<site-packages>` in a wheel install, so composing a gRPC child env from a pip-installed cuvis-ai failed outright. A regression test keeps the manifest source location-independent; the pin-bump workflow tracks the tag across releases.
- Raised the dependency floors to `cuvis-ai-core>=0.12.1` (composed child envs now mirror the host's CUDA torch build instead of resolving CPU-only Windows wheels) and `cuvis-ai-schemas[full]>=0.9.0`.
- Migrated every config with an inline `splits:` block from the removed `leakage_check` field to schemas 0.9.0's typed `constraints` list, declaring `no_split_overlap` explicitly (warn for intentional small-dataset reuse, error where the old implicit default guard applied; absent constraints now mean no checks). `splits_path`-only presets are unchanged: their constraints are owned by the loaded `splits.json`.
- Added `configs/pipeline/anomaly/dinomaly/dinomaly_cir_lentils.yaml`, an inference-only preset matching the published lentils checkpoint (two-stage decider calibration, checkpoint-owned normalizer stats); `dinomaly_cir.yaml` stays the training preset the `dinomaly_cir_cuvisnext` trainrun resolves its loss and metric nodes against.
- Removed a stale `sample_metrics` entry from `configs/trainrun/rx_statistical.yaml` (its pipeline has no such node; restore silently dropped it). A new guard test requires trainrun node lists and checkpoint monitors to name real nodes in the referenced pipeline.
- Bumped the augment plugin manifest pin v0.3.3 -> v0.4.0 and added its new `Crop` capability (`cuvis_ai_augment.node.crop.Crop`): a deterministic fixed-rectangle spatial crop of the cube and optional paired mask that runs identically at every execution stage, unlike the TRAIN-only stochastic crops inside `AugmentationCompose`. v0.4.0 also adds the nnU-Net-style `RandomForegroundBiasedCrop` transform inside the compose.
- Widened the `setuptools` requirement to `>=81.0.0,<85`.
- Bumped the `pymdown-extensions` lock to 11.0.1, clearing three published advisories in the docs stack.
- Fixed `MinMaxNormalizer`, `SigmoidNormalizer`, and `PerPixelUnitNorm` crashing on non-contiguous BHWC inputs (e.g. spatially cropped or sliced upstream tensors): the data-tensor flatten/un-flatten now uses `reshape` instead of `view`. Contiguous inputs keep the zero-copy fast path.
- Security: raised the `gitpython` floor to >=3.1.59 and refreshed the `jupyterlab` (4.6.3), `aiohttp` (3.14.3), and `cryptography` (50.0.0) locks, clearing the freshly published advisories that failed the CI security scan.

## 0.11.5 - 2026-07-29

- Bumped the sam3 plugin manifest pin v0.3.0 -> v0.3.1: streaming propagation survives a failed stream (explicit needs-seed recovery surfacing the original error once, instead of poisoning the session with "generator exhausted early"), prompt-frame image features are pinned against all three eviction paths until consolidated (fixes "Image features for frame N are not cached" mid-stream), and `SAM3PointExpansion`'s embedding cache keys on frame content in addition to `frame_id` so repeated ids across videos can no longer serve stale embeddings.

## 0.11.4 - 2026-07-28

- Added the Dinomaly CIR anomaly-detection preset: `configs/pipeline/anomaly/dinomaly/dinomaly_cir.yaml` (AnomalyDataNode â†’ MinMaxNormalizer â†’ FixedWavelengthSelector 860/670/560 nm NIR/R/G false-color â†’ DinomalyDetector, with QuantileBinaryDecider, AnomalyDetectionMetrics, the plugin's AUROC metrics, and per-epoch score heatmaps into TensorBoardMonitorNode). Sibling of the 0.11.2 `dinomaly_rgb` preset for SWIR-leaning scenes where CIR separates anomalies better than visible RGB.
- Added the matching flat trainrun preset `configs/trainrun/dinomaly_cir_cuvisnext.yaml` for the gRPC `RestoreTrainRun` path (gradient: adamw lr 2e-3, checkpoint on `metrics_anomaly/iou` max; `cu3s` data block with `frames: measurements` + `recursive: true` and empty `data_dir` / `splits.splits_path` the caller fills per run).
- Bumped the sam3 plugin manifest pin v0.2.1 -> v0.3.0: process-level shared ViT+text backbone registry, so all SAM3 nodes in one child process share one resident backbone and annotateâ†”propagate pipeline switches stay warm.
- Bumped the cuvis-ai-dataloader plugin manifest pin v0.4.0 -> v0.5.0: both `cu3s_multi` and `npz_multi` now speak one `universe.csv` vocabulary (shared `source, index` selector keys), `cu3s` folder mode gains per-measurement enumeration for GUI-authored `splits.json`, and the manifest exposes the `npz_multi` capability. Documented the unified vocabulary across the data-splits / get-started / workflow docs.
- Added the missing `package_name` to the deepeiou, dinomaly, and trackeval plugin manifests: for git-pinned manifests the child-env composer needs the real installable name (`cuvis-ai-<x>` vs the logical `<x>`) for uv's metadata check to pass.

## 0.11.3 - 2026-07-22

- Bumped the adaclip plugin manifest pin v0.2.0 -> v0.3.0 and regenerated its capabilities: `AdaCLIPDetector` now carries `category: model` + anomaly tags and `AdaCLIPFocalDiceLoss` its `category: loss` + tags, both node-backed as of adaclip 0.3.0 (previously the detector showed as `unspecified` in the node catalog and the loss metadata was hand-written).

## 0.11.2 - 2026-07-22

- Added the Dinomaly false-RGB anomaly-detection preset: `configs/pipeline/anomaly/dinomaly/dinomaly_rgb.yaml` (AnomalyDataNode â†’ MinMaxNormalizer â†’ FixedWavelengthSelector 650/550/450 nm â†’ DinomalyDetector, with QuantileBinaryDecider, AnomalyDetectionMetrics, the plugin's AUROC metrics, and a ScoreHeatmapVisualizer feeding per-epoch score heatmaps into TensorBoardMonitorNode; `plugins: [dinomaly, cuvis_ai_builtin]`). Mirrors the lentils RGB training notebook graph as a packaged, parent-resolvable preset.
- Added two flat (non-Hydra) trainrun presets consumed verbatim by the gRPC `RestoreTrainRun` path: `configs/trainrun/dinomaly_rgb_cuvisnext.yaml` (gradient: adamw lr 2e-3, checkpoint on `metrics_anomaly/iou` max) and `configs/trainrun/adaclip_supervised_cir_cuvisnext.yaml` (statistical-only, no loss nodes). Both carry a `cu3s` data block with `frames: measurements` + `recursive: true` (one sample per measurement over a dataset folder, canonical absolute sources), `num_workers: 0`, and empty `data_dir` / `splits.splits_path` fields the caller fills per run â€” the shape the CuvisNEXT training wizard drives.
- Bumped the dinomaly plugin manifest pin v0.4.1 -> v0.5.0 and regenerated its capabilities: added the `PerClassAnomalyAUROC` metric node (streaming one-vs-background per-class pixel AUROC over `class_mask`) and refreshed `DinomalyDetector`'s catalog metadata (category/tags plus the n-channel `rgb_image` spec).

## 0.11.1 - 2026-07-21

- Bumped plugin manifest pins: adaclip v0.1.5 -> v0.2.0, augment v0.3.2 -> v0.3.3, cuvis_ai_dataloader v0.2.0 -> v0.4.0, cuvis_ai_inspecscrap v0.2.1 -> v0.2.2, deepeiou v0.2.0 -> v0.2.1, dinomaly v0.2.0 -> v0.4.1, trackeval v0.1.3 -> v0.1.4, ultralytics v0.1.3 -> v0.1.4.

- **Raised the dependency floors to `cuvis-ai-core>=0.11.2` and `cuvis-ai-schemas[full]>=0.8.0`,** the versions carrying the folded `TrainingConfig` and the current plugin / registry contracts.

- **Compacted the docs node-catalog filter into a one-row toolbar.** The `/catalogs/nodes/` filter
  bar (previously a sticky block with three always-open chip rows) is now a single sticky row:
  search field, foldable Category/Tags/Source buttons with active-count badges, a prerendered item
  count, and a state-aware Clear. Active facet filters render as a removable chip strip under the
  bar; zero matches show an empty state with a recovery action; facet panels cap at `min(40vh, 16rem)`
  with internal scroll. Tag filtering now combines **OR within the facet** (AND across facets).
  Hardening while touching the code: a malformed URL hash (`#q=%`) no longer crashes the filter,
  stale hash values render as removable raw-value chips, `init()` is guarded against double-binding
  under instant navigation, and the toolbar is screen-reader friendly (labelled controls,
  `aria-pressed`/`aria-expanded`, debounced `aria-live` result announcements). Covered by a new
  generator contract test and a Playwright E2E suite (`tests/docs/test_node_catalog_e2e.py`,
  `slow`-marked; `playwright`/`pytest-playwright` added to the dev group).

- **Excluded unreleased local-path prototype manifests from the node catalog.** The catalog generator
  now lists only released (git-tagged) plugins alongside the built-in nodes; local `path:` prototype
  manifests (`detr`, `turbovec`, `bytetrack`) that carry no installable pin no longer render as
  repo-less, uninstallable rows.

- **Generalized `LentilsAnomalyDataNode` into `AnomalyDataNode`** (nothing lentils-specific remained);
  the old class name stays as a deprecated alias so saved pipelines keep loading.

- **`AnomalyDataNode` gained a `class_mask` input and output port** so downstream per-class metrics can read the multi-class ground truth as a pipeline port instead of reloading it from disk. The new optional `class_mask` input binds to the data module's separate `class_mask` batch key (per-pixel category id) and is re-emitted channel-last (`[B, H, W, 1]` int32); the output is no longer derived from the binary `mask`, which had collapsed every class to `{0, 1}`. The input port is a generic tensor so the module's `uint8` category ids bind without a strict-dtype rejection.

- **Fixed the built-in plugin manifest's local `path` so the gRPC child-env compose can install it.** `configs/plugins/cuvis_ai_builtin.yaml` set `path: "../.."`, which resolves to the `cuvis_ai` package directory (no `pyproject.toml`), so composing a child env from a source checkout could not resolve the `cuvis-ai` project. Corrected to `../../..` (the repo root); any gRPC-from-source pipeline listing `cuvis_ai_builtin` now composes.

- **Packaged `configs/` into the wheel so `CONFIG_ROOT` resolves on a pip install.** The
  `cuvis_ai/configs/**/*.yaml` manifests (pipeline / plugin / training / data) now ship as package
  data, not only in a source checkout; local model weights under `configs/pipeline` stay gitignored
  and are never bundled.

- **Flattened the trainrun/training configs for the folded `TrainingConfig` (needs `cuvis-ai-core>=0.11.2` / `cuvis-ai-schemas>=0.8.0`).** The nested `trainer:` block is gone: its `pytorch_lightning.Trainer` fields now sit directly under `training:` in every `configs/trainrun/*.yaml` and in `configs/training/default.yaml`, and the dead `training.batch_size` / `training.num_workers` keys are dropped. Hydra overrides change from `training.trainer.<field>=â€¦` to `training.<field>=â€¦`. Added `tests/configs/test_trainrun_configs_valid.py`, which validates every shipped training block against the flat schema.

- **`ChannelSelector` skips the `StatisticalTrainer` pass in `RUNNING` / `PER_FRAME` modes.** Those
  modes need no fit, but `ChannelSelectorBase.statistical_initialization` made core's
  `requires_initial_fit` auto-detect force one; the override is now `False` for those modes, and only
  when the subclass uses the base initialization (a subclass with its own init keeps the auto-detect).

- **Unified the SAM3 RGB input port on `rgb_image`.** Renamed `rgb_frame` -> `rgb_image` in
  `configs/plugins/sam3.yaml` and every `configs/pipeline/sam3/*` connection target and view-preset
  description, matching the sam3 nodes' renamed port and the `rgb_image` name every other RGB
  producer/consumer in the library already uses.
- **Exposed the SAM3 tracker thresholds on every propagation preset.** The `configs/pipeline/sam3/*`
  propagation presets now list `score_threshold_detection`, `new_det_thresh`, `det_nms_thresh`,
  `overlap_suppress_thresh`, and `max_tracker_states` in the tracker node's `hparams`, so they render
  as editable knobs in the host pipeline picker. Mask- and bbox-seeded propagation default
  `new_det_thresh` to `0.95` (was `0.7`) so a seeded track is not swamped by newly detected objects;
  text propagation keeps the detection-driven `0.7`.
- **Added the `ToImage` sink and a `write_mode` option on `ToVideoNode`.** `ToImage` writes each
  incoming RGB frame to its own image file; `ToVideoNode`'s `write_mode` (`full` / `partial`) selects
  the ffmpeg `movflags`, so a streaming/session run can emit a progressively-playable file.
- **`ToVideoNode` now finalizes its video on `cleanup()`.** The sink flushes the ffmpeg trailer when
  the hosting pipeline is torn down (session close / pipeline replacement / run stop), so it produces a
  playable file in a gRPC/session context that has no explicit driver `close()` call. `close()` stays
  idempotent, so an explicit driver `close()` is still fine. A finalize failure at teardown is logged
  at ERROR and recorded on the node rather than lost as a swallowed pipeline warning.
- **Added `PointPrompt`, an interactive point-prompt source node.** Emits a scheduled per-frame list
  of `{element_id, x, y, type}` dicts (`type` in `positive` / `negative` / `neutral`) on a configured
  `prompt_frame_id`, and an empty list on every other frame. Accepts `(x, y[, type])` tuples or
  dicts, validates the type, and defaults to `positive`. Registered in
  `configs/plugins/cuvis_ai_builtin.yaml`. Its output dict shape matches `SAM3PointExpansion`'s
  `points` input, so it drives point expansion in a scripted (non-interactive) pipeline.
- **Added the SAM3 single-frame point-expansion use case.** Two pipeline configs
  (`configs/pipeline/sam3/sam3_point_expansion.yaml`, cu3s-sourced, and `â€¦_video.yaml`, video-frame
  sourced) plus the `notebooks/use_cases/object_selection_point_expansion.ipynb` walkthrough.
- **Pinned the sam3 plugin to `v0.2.1`.** `configs/plugins/sam3.yaml` uses a `repo:` + `tag: v0.2.1`
  pin (restored from the temporary local `path:` checkout), the first tagged sam3 release to ship
  `SAM3PointExpansion` and the `rgb_frame` -> `rgb_image` port rename.
- **Registered the rtsam2 plugin.** Added `configs/plugins/rtsam2.yaml` pinned to
  `cuvis-ai-rtsam2` `v0.2.0`, exposing the `RTSAM2BboxPropagation` and `RTSAM2MaskPropagation`
  streaming tracker nodes (SAM2.1 / EfficientTAM camera predictors; prompt once on the first
  frame, then track frame by frame).
- **Added the rtsam2 mask-propagation pipelines.** The
  `configs/pipeline/rtsam2/rtsam2_mask_propagation{,_view}.yaml` pair mirrors the sam3
  mask-propagation set: a cu3s source (or the host, in the `_view` preset) feeds
  `RTSAM2MaskPropagation`, seeded at runtime through the tracker's optional `mask` port (the
  builtin `MaskPrompt` node is the drop-in producer), with tracked masks written by
  `CocoTrackMaskWriter`.
- **Dropped the abstract `SAM3TrackerInference` entry from `configs/plugins/sam3.yaml`.** Base
  classes are not instantiable from pipelines, so the manifest now lists only concrete nodes.

## 0.11.0 - 2026-07-14

- **Docs: the node catalog now lists plugin capabilities.** The Catalogs Ã¢â€ â€™ Nodes generator reads
  the plugin manifests (`configs/plugins/*.yaml`) instead of the never-created
  `docs/data/plugin_sources.yaml` that left the published catalog at "0 from plugins". Plugin nodes
  render manifest-driven I/O port tables, data modules get their own rows and pill, and the filter
  gains a Source facet (built-in / plugin / data module). An unparseable manifest or an empty
  plugin collection now fails the docs build instead of silently shipping an empty list.
- **Added a Savitzky-Golay / pretreatment node family.** Seven composable `cube -> cube` spectral
  pretreatments under `cuvis_ai/node/pretreatments/`: `SavitzkyGolay` (frozen-kernel `conv1d`,
  validated against `scipy.signal.savgol_filter`), `ContinuumRemoval` (convex-hull), `SpectralDerivative`,
  `SNVCorrection`, `Logarithm`, and the fit-required `MeanCenter` / `UnitVarianceScaling` (streaming
  Welford). All chain into any existing cube consumer.
- **Added 11 vegetation-index selectors.** `EVI`, `EVI2`, `SAVI`, `MSAVI`, `NDWI`, `NBR`, `GNDVI`,
  `NDRE`, `CIRedEdge`, `MCARI`, and `PRI` selectors, reusing `NDVISelector`'s `index_image` /
  `rgb_image` colormap machinery.
- **Added spectral unmixing nodes.** `NNLSUnmixing` (stateless projected-gradient NNLS, validated
  against `scipy.optimize.nnls`) and the fit-required `NMFUnmixing` (blind, learns endmembers via
  sklearn NMF then solves per-pixel abundances in pure torch).
- **Added clustering nodes.** `KMeansClusterer` and `GaussianMixtureClusterer` fit with scikit-learn
  during statistical initialization, freeze the result as torch buffers, and run a pure-torch
  `forward` (nearest-centroid / closed-form Gaussian posterior).
- **Added a one-class SVM detector.** `OneClassSVMDetector` fits `sklearn.svm.OneClassSVM`, persists
  the support vectors and resolved gamma, and evaluates the RBF decision function in chunked pure
  torch (emits `scores` + `decisions`).
- **Added a shape-morphology descriptor.** `ShapeMorphology` derives per-object area / centroid /
  axes / eccentricity / orientation in torch (`scatter_reduce` + closed-form covariance), reusing a
  shared OpenCV connected-components helper factored out of `MaskRobustifier`.
- **Added saturated-pixel, multi-range slicer, and intensity-threshold nodes.**
  `SaturatedPixelDetector` (`scores` + `decisions`), `MultiRangeSlicer` (`torch.bucketize` into a
  `class_mask`), and `IntensityThresholdSegmenter` (`cube` -> binary `mask`).
- **Added object-level inspection nodes.** `BlobDetector` (brightness reduction + Otsu/quantile/fixed
  threshold + morphological clean + the shared OpenCV connected-components helper, with an area
  filter and `keep_largest` count-pinning, emitting a blob label map plus bboxes / centroids /
  count), `SignaturesToReferences` (per-object signatures `[1, N, C]` -> Spectral Angle Mapper
  references `[N, 1, 1, C]`), and `MajorityVoteByBlob` (collapse a noisy per-pixel label map to one
  majority label per blob). `SpectralSignatureExtractor` is now also exported from `cuvis_ai.node`.
- **Added image-assembly nodes.** `ImageConcatenator` (variadic fan-in of RGB frames into one
  side-by-side or stacked strip, padding to a common size with a background colour) and `PngWriter`
  (a sink that writes RGB frames to PNG via `torchvision.io.write_png`), so a result image can be
  composed and written entirely inside a pipeline.
- **Clustering nodes can fit on a foreground mask.** `KMeansClusterer` and `GaussianMixtureClusterer`
  take an optional `mask` input; when connected, the statistical fit uses only pixels where the mask
  is non-zero while inference still labels every pixel. Other statistical-fit nodes are unaffected.
- **Added `scipy` as a direct dependency floor** (`>=1.17.1`, tracking the lock) for the
  Savitzky-Golay coefficient build.
- **Added two patch-inference nodes.** `PatchSampler` extracts labelled center-pixel patches from a
  cube plus an integer target map (for training a classifier); `ClassMapAccumulator` (a sink)
  scatters per-patch predictions back into per-frame class maps. They are separate nodes, not a
  directly wired pair: `ClassMapAccumulator` consumes a `frame_id`/`y`/`x`/`height`/`width`
  provenance contract supplied by a patch-tiler data module (not emitted by `PatchSampler`), runs as
  `reset()` -> `forward()*` -> `close()`, and retains one map per frame until `reset()` (finished
  maps read from `class_maps`).
- **`TitleOverlay` gained a per-frame caption port.** An optional `caption` input (a `list[str]`,
  one entry per batch element) lets a DataModule title each frame independently; it falls back to
  the `text=` forward argument and then the constructor default. Captions render through the
  pure-torch `draw_text` bitmap font.
- **Added a metal-scrap classification cookbook notebook.**
  `notebooks/use_cases/metal_scrap_classification.ipynb` rebuilds the Gursch et al. 2026 SWIR
  steel-scrap classifier as a Cuvis.AI pipeline (per-band standardizer, 3D-CNN, weighted
  cross-entropy and segmentation metrics), derives the inverse-frequency class weights in the
  statistical-training phase, runs dense per-pixel inference, and adds a mask-cleanup stage. It runs
  on Colab: the dataset is provisioned from Zenodo (DOI 10.5281/zenodo.17076238) and training is
  gated on a CUDA GPU.

## 0.10.2 - 2026-07-13

- `AnomalyDetectionMetrics.average_precision` is now epoch-pooled through the trainer's native
  metric-object logging: the node exposes the live `BinaryAveragePrecision` via `pooled_metrics()`
  (replacing `compute_epoch_metrics()`), and the trainer logs it once per epoch with `on_epoch=True`,
  so the reported AP is the exact pooled value rather than the per-batch running value. Floors
  `cuvis-ai-core` to `>=0.10.1` (the release carrying the native `pooled_metrics()` logging).

## 0.10.1 - 2026-06-24

- **Refreshed plugin manifest pins to the latest releases.** Bumped the `configs/plugins/` tags to
  the published standards-adoption releases: adaclip `v0.1.5`, dinomaly `v0.2.0`, deepeiou `v0.2.0`,
  trackeval `v0.1.3`, ultralytics `v0.1.3`, and the `cuvis_ai_dataloader` data-module plugin
  `v0.2.0`. These are tag-only bumps; the releases carried no node or port changes, so each
  manifest's `capabilities:` block is unchanged.
- **Pinned sam3 to its first co-installable release.** `configs/plugins/sam3.yaml` swaps from the
  local dev `path:` to `repo:` + `tag: v0.1.7`; v0.1.7 relaxes `setuptools<83`, resolving the
  `setuptools>=81` conflict that had forced the local checkout.
- **Registered the augment plugin.** Added `configs/plugins/augment.yaml` (capabilities format,
  `tag: v0.3.1`) exposing `AugmentationCompose` for training-time cube/mask augmentation, plus a
  manifest-sync test.
- **Added a no-local-sources CI gate.** `.github/workflows/no-local-sources.yml` fails if
  `pyproject.toml` declares a local `[tool.uv.sources]` path entry, so a machine-specific editable
  path can never ship in a release.
- **Added a plugin-pin auto-bump workflow.** `.github/workflows/plugin_pin_bump.yml` +
  `scripts/bump_plugin_pins.py` open a PR whenever a pinned plugin publishes a newer release. The
  bump is tag-only, so it also compares the plugin's declared node set at the new tag against the
  manifest's `capabilities` and flags the PR (title + `needs-capabilities-review` label) when the
  release declares a node the manifest is missing (or the node set can't be verified), prompting a
  manual capabilities regen. The per-plugin
  manifest-sync tests now assert the pinned tag's *shape* (a well-formed `vX.Y.Z`) instead of a
  frozen value, so a routine refresh only touches YAML. Also fixed
  `scripts/fetch_plugin_pyprojects.py` to read the one-file manifest format (it had silently skipped
  every manifest in the registry-compat audit).

## 0.10.0 - 2026-06-24

- **`FixedWavelengthSelector` generalized to n-channel output.** `OUTPUT_SPECS["rgb_image"]` is
  relaxed to `(-1, -1, -1, -1)` and `target_wavelengths` accepts any tuple of length `>= 1`, so the
  node can emit any number of bands (e.g. a 6-channel VIS+SWIR stack) instead of exactly three. The
  3-channel default and its running/gamma normalization path are unchanged; `STATISTICAL` /
  `RUNNING` normalization stays 3-channel only and raises for `n != 3`, while `per_frame` works for
  any `n`. The contract stays tight on `ChannelSelectorBase` (the 11 fixed-3-channel selectors keep
  their `(-1, -1, -1, 3)` validation); only `FixedWavelengthSelector` overrides it.
- **Added `PercentileNormalizer` and `DisplayNormalizer`.** Per-channel percentile / min-max
  normalization for any channel count (`per_frame`, `running`, or `statistical` modes), plus a thin
  stateless sRGB gamma step, factored out of `ChannelSelectorBase` so a selector can be a pure
  band-picker and normalization composes downstream. `NormMode` moves to `normalization.py` and is
  re-exported from `channel_selector` for backward compatibility. Both nodes are registered in the
  built-in catalog.

## 0.9.0 - 2026-06-23

- **Trainrun configs reference their pipeline by path.** Following the schemas/core change to a `pipeline:` reference, the bundled trainrun configs no longer inline or Hydra-compose a pipeline: the twelve `@pipeline`-group configs drop that `defaults` entry for a top-level `pipeline: ../pipeline/<group>/<name>.yaml` reference, and the two resolved snapshot configs (`drcnn_adaclip_trainrun`, `adaclip_cir_false_color_optimal_threshold`) extract their inline pipeline to a `<name>_pipeline.yaml` sibling and reference it. The migration-equivalence test now also asserts every string `pipeline` reference resolves to a loadable `PipelineConfig`. Script-driven configs that use `pipeline:` as a parameter-override mapping are unchanged.
- **Plugin registration is import-only via `register_plugin(path)`.** Core dropped the
  in-process clone / install plugin loader and collapsed registration to a single file-path
  front door, so call sites in the use-case notebooks, `scripts/render_pipelines.py`, the plugin
  contract / runtime-smoke tests, and the docs move to `registry.register_plugin(<manifest.yaml>)`
  (in-memory manifests register via `register_plugins_installed`).
  Plugins must be provisioned into the environment first (see the new `provision` CLI in core); the
  runtime-smoke test `importorskip`s the plugin package so it skips cleanly when unprovisioned.
  Floors `cuvis-ai-core>=0.10.0` (renamed plugin API) and `cuvis-ai-schemas[full]>=0.7.0`.
- **Dropped the `cuvis` SDK (and `cuvis-il`, `ftfy`) from base dependencies.** The SDK now lives only
  in the `cuvis-ai-dataloader` plugin behind its `[cu3s]` extra. Builtin/RGB pipelines no longer pull `cuvis` / `cuvis-il`,
  closing the Windows `cuvis-il` no-`win_amd64`-wheel gap. The node library imports neither `cuvis`
  nor `ftfy` (grep-verified); `rle.py` consumers (`occlusion`, `json_file`, `prompts`) are unchanged.
- **Pinned the `cuvis_ai_dataloader` plugin manifest to the published `v0.1.0` tag.**
  `configs/plugins/cuvis_ai_dataloader.yaml` moves from a local dev `path:` to `repo:` + `tag: v0.1.0`,
  matching the sibling plugin manifests now that the data plugin is released.
- **Migrated to the module-agnostic `DataConfig`.** The test data fixture and the
  `configs/data/*.yaml` + `configs/trainrun/*.yaml` data blocks move from the flat cu3s shape to
  `{data_module, splits, params}`. cu3s loading imports moved from `cuvis_ai_core.data.datasets` to
  `cuvis_ai_dataloader.data` (the `SingleCu3sDataModule` / `SingleCu3sDataset` names survive as
  back-compat aliases, so call sites change only the import path). Docs/notebooks repointed.
- **`apply_trainrun_config` forwards the data-module name on `LoadPipeline`.** The gRPC example
  helper now sets `LoadPipelineRequest.data_module` from the trainrun's `data.data_module` (a bare
  name) instead of copying the whole `DataConfig`, so the server composes the child env with that
  module's plugin. Only a pipeline run needs a data module, the pipeline graph does not.
- **`load_manifest_bytes` sends one bare manifest with an absolute local path.** The gRPC example
  helper now loads a single bare plugin manifest (`name` + source + `capabilities`) for a `LoadPlugin`
  call and resolves a local plugin's relative `path` to absolute against the manifest file's
  directory, since the server runs elsewhere and `LoadPlugin` rejects a client-relative path. Git
  manifests (`repo` + `tag`) are sent unchanged.
- **Refreshed the `cuvis_ai_version` metadata stamps in the bundled configs.** The pipeline
  library under `configs/pipeline/**` and the two `configs/trainrun/*_pipeline.yaml` snapshots
  carried stale `0.1.x` dev-version stamps (down to a hardcoded `0.1.0`); bumped to `0.5.3` to
  match the current schemas line. Pairs with the schemas fix that auto-stamps freshly serialized
  pipelines with the installed version.
- **Dropped the `cuvis-ai-dataloader` dev/test dependency entirely.** cuvis-ai no longer depends on
  the data plugin (or, transitively, the cuvis SDK) at all. Tests mock the data layer
  (`SyntheticAnomalyDataModule` / `create_test_cube`); the real cu3s reader is covered by the
  plugin's own suite. Removed the unused real-cube fixtures (`data_config_factory`,
  `test_data_files_cached`) and the plugin's `[tool.uv.sources]` editable entry. The default test
  env is now fully SDK-free (no Windows `cuvis-il` wheel gap); notebooks that load `.cu3s` provision
  the plugin themselves.
- **Use-case notebooks updated for the plugin-based data layer.** The four `notebooks/use_cases/`
  notebooks now install `cuvis-ai-dataloader[cu3s,coco]` in their Colab bootstrap (cuvis-ai no longer
  bundles the cu3s reader) and select frames via `measurement_indices` instead of the removed
  `predict_ids` id-lists. Added `notebooks/use_cases/README.md` covering the env setup (install the
  data plus model plugins, then `uv run jupyter lab`).
- **Bumped the `cuvis-ai-core` floor to `>=0.8.0` and consume core + schemas from PyPI.** The floor
  matches the adopted `cuvis-ai-dataloader` / `Cu3sDataModule` APIs (0.8.0 dropped
  `SingleCu3sDataModule` / `load_plugins`) and pairs with `cuvis-ai-schemas[full]>=0.6.0`. The
  dev-only editable `[tool.uv.sources]` for core and the unpublished `plugins` extra are kept as a
  commented local-dev scaffold, so the committed lock resolves both libs from their published
  releases instead of sibling working copies (which a CI checkout cannot resolve).
- **Security:** upgraded dev/doc tooling to clear `pip-audit` advisories: `bleach 6.4.0`,
  `cryptography 49.0.0`, `jupyter-server 2.20.0`, `jupyterlab 4.6.0`, `msgpack 1.2.1`, and
  `tornado 6.5.7` (lock-only; these are dev/doc transitive dependencies, not runtime deps).

## 0.8.0 - 2026-06-11

- Bumped the `cuvis-ai-core` floor to `>=0.7.1` and `cuvis-ai-schemas[full]` to `>=0.5.2` for the reworked `NodeRegistry`: the plugin contract / runtime-smoke tests now read a loaded plugin's config from `registry.plugin_catalog[name]` (core dropped the redundant `plugin_configs` dict; `plugin_registry` became `loaded_plugin_nodes`, which `cuvis_ai_schemas.is_plugin` reads as of 0.5.1). The `>=0.7.1` floor also inherits core's transitive security patches, pulling `aiohttp` to `3.14.1` (CVE-2026-34993, CVE-2026-47265) and `idna` to `3.18` in the lock.
- **Security:** raised the dependency floors that lagged the lock so the floor audit and `pip-audit` pass: `cuvis>=3.5.1.0`, `ftfy>=6.3.1`, `setuptools>=81.0.0,<83`, a Windows `cuvis-il>=3.5.0` lower bound, and `pip>=26.1.2` (PYSEC-2026-196) for the release-tooling extra.
- Backfilled a bare-name **`plugins:` block** into every pipeline YAML (e.g. `- cuvis_ai_builtin`) so each pipeline declares its plugin set explicitly; `scripts/backfill_pipeline_plugins.py` seeds the field, delegating to core's `reorder_pipeline_with_plugins` helper.
- Carried the **inline node catalog** in each plugin manifest: `configs/plugins/<name>.yaml` `provides:` now lists `CatalogNodeEntry` items directly. Added the `turbovec` manifest, declared `package_name` overrides, and imported `PluginManifest` from `cuvis_ai_schemas.plugin`.
- Regenerated all plugin manifests to the single-`CatalogPortSpec`-per-port shape and removed the per-manifest `*.metadata.json` sidecars; updated the manifest-contract tests and the port/node docs for the `variadic` flag.
- Marked `TensorBoardMonitorNode` `artifacts` / `metrics` inputs as single `PortSpec`s with `variadic=True` (was the implicit `list[PortSpec]` fan-in form).
- Fixed the gRPC train flow and made `SoftChannelSelector`'s statistical initialization device-safe â€” it now computes on the same device as `channel_logits`, so it survives a pipeline moved to GPU.
- **Security/docs:** removed the `https://polyfill.io/v3/polyfill.min.js` include from `mkdocs.yml`. The `polyfill.io` domain is hijacked and was injecting a credential-phishing "Sign in" prompt on the docs site; MathJax 3 needs no polyfill on supported browsers. Added a `Redeploy docs (manual)` workflow (`workflow_dispatch` with a version input) so the gh-pages site can be republished without cutting a PyPI release.
- Fixed `AnomalyDetectionMetrics` average precision: switched to histogram-based `BinaryAveragePrecision(thresholds=N)` so state is bounded by construction, and reset only on `(stage, epoch)` boundaries so the metric accumulates across batches via `update()` within a validation epoch â€” the per-batch emitted value is a running AP that converges to true epoch-level AP, instead of a leak-prone cumulative or a noisy per-batch AP.
- Added dependency-compatibility CI: `.github/workflows/dep_compat.yml` (host-floor audit) and `registry_compat.yml` (plugin-vs-core audit); pinned dependency floors; documented plugin loading via `--plugins-dir`.
- Added pipeline render tooling: `scripts/render_pipelines.py` emits transparent PNG renders of every pipeline YAML. Stopped tracking the generated render artifacts.
- Made `scripts/` a PEP 420 namespace package (dropped its `__init__.py`) so it merges with `cuvis-ai-core`'s `scripts/`; unblocked the orchestrator smoke on Windows.
- Docs: aligned the plugin docs to the bare-name `plugins:` model and clarified that runnable examples live as notebooks in `cuvis-ai-cookbook` (datasets on Hugging Face).
- Docs: fixed the README documentation links broken by the docs IA restructure (`user-guide/installation` and `user-guide/quickstart` to `get-started/`, `node-catalog` to `catalogs/nodes`, `plugin-system` to `reference/plugin-development`, `api` to `reference/python-api`, `development/contributing` to `reference/contributing`).

## 0.7.3 - 2026-05-18

- Added GoatCounter page-view analytics to the docs site via Material's custom-analytics partial (`overrides/partials/integrations/analytics/custom.html`, `extra.analytics.provider: custom`). No cookies, no consent banner; tracked at `https://cuvis-ai.goatcounter.com`.

## 0.7.2 - 2026-05-11

- **CI:** run the gh-pages `deploy-docs` job inside `cubertgmbh/cuvis_pyil:3.5.0-ubuntu24.04` with `libgl1` / `libglib2.0-0` / `ffmpeg` installed, matching the working `doc-build` job in `ci.yml`. The 0.7.1 deploy failed because the auto-generated Nodes-catalog generator imports `cuvis_ai.node`, which transitively initializes the `cuvis` package and aborts on a vanilla runner. No `cuvis_ai` code changes â€” this release exists solely to re-trigger the release pipeline so gh-pages actually updates.

## 0.7.1 - 2026-05-11

- **Docs IA restructure** (ALL-5655). Nine top-level sections â€” Home, Get Started, Concepts, Tutorials, Catalogs, Workflows, Agentic Integration, Deployment, Reference â€” ordered as a learning path. Major moves: `user-guide/{installation,quickstart}` â†’ `get-started/`; `how-to/*` â†’ `workflows/`; `node-catalog/*` â†’ `catalogs/nodes/*`; `config/*` â†’ `reference/configuration/`; `api/*` â†’ `reference/python-api/`; `plugin-system/*` â†’ `reference/plugin-development/`; `development/*` â†’ `reference/contributing/`; `grpc/*` + `use_cases/grpc-workflow.md` â†’ `deployment/`. New: agentic-integration section, datasets catalog mirrored from HuggingFace, notebook tutorial gallery, `get-started/first-pipeline.md`, `workflows/{statistical,gradient}-training.md`. Removed `docs/use_cases/`, `user-guide/configuration.md` stub, duplicate `plugin-system/overview.md`. **All URLs change â€” no redirects.** `mkdocs build --strict` clean.
- **Auto-generated Nodes catalog.** `mkdocs-gen-files` + `scripts/generate_node_catalog.py` build a category-grouped index page from `NodeRegistry` with per-category SVG icons (`docs/images/node-categories/`) and a client-side filter (`docs/javascripts/node_catalog_filter.js`). Replaces nine hand-maintained `docs/catalogs/nodes/*.md` pages. Added `scripts/math_directive_hook.py` MkDocs hook (RST `.. math::` â†’ MathJax; auto-hide TOC on catalog pages).
- **Lentils Dinomaly use-case notebook** (`notebooks/use_cases/lentils_dinomaly.ipynb`) â€” HF dataset integration and H.264 video export.
- **Helper-scripts package renamed** `tools/` â†’ `scripts/`. Updated `[project.scripts]` (`create-stubs = "scripts.generate_node_port_stubs:main"`), MkDocs macros, codecov ignore, `.gitignore`, git hooks, copilot-instructions.
- **Removed `configs/plugins/registry.yaml`.** Use per-plugin manifests (`configs/plugins/<plugin>.yaml`).
- **Bundled ffmpeg via `imageio-ffmpeg`.** `ToVideoNode` resolves the binary from the wheel by default â€” no system install needed. Override with `CUVIS_AI_FFMPEG_BIN` for `h264_nvenc` / `vaapi` / `amf`. Blood-perfusion notebook MP4 export gains `+faststart`.
- **Site rebrand to Cubert CI.** `palette: custom` lets `docs/stylesheets/extra.css` drive both Material schemes; Rajdhani headings via Google Fonts `@import`, Roboto / Roboto Mono for body and code. Mermaid theme variables updated to match. Mermaid diagrams in `docs/concepts/*.md` switched from inline `style X fill:` to `classDef` so node colors stay legible in dark mode.
- **mkdocs plugin swap.** Dropped `mkdocs-literate-nav`; added `mkdocs-macros-plugin` (drives `scripts/docs_macros.py`) and `mkdocs-llmstxt` (emits `llms-full.txt`). `mkdocs-gen-files` re-added for the Nodes-catalog generator. API reference consolidated into the Nodes catalog. Install guide gains a Cuvis SDK section.
- **Renamed local blood-perfusion dataset folder** `data/XMR_Blood_Perfusion/` â†’ `data/XMR_Demo_Blood_Perfusion/` following the HuggingFace rename to `cubert-gmbh/XMR_Demo_Blood_Perfusion`. Users with the old folder can rename it in place; otherwise `uv run dataset download blood_perfusion` re-fetches ~7 GB.
- **Fixed broken cross-doc links** surfaced by `mkdocs build --strict`.
- **Dependency floors:** `cuvis-ai-core>=0.5.3` (Blood_Perfusion registry repoint), `cuvis-ai-schemas[full]>=0.4.1`. Locked dev deps bumped to clear pip-audit CVEs.

## 0.7.0 - 2026-05-04

- Extracted the `examples/` tree (70 files) into a new sister repo, [`cuvis-ai-cookbook`](https://github.com/cubert-hyperspectral/cuvis-ai-cookbook). Removed `docs/grpc/example-clients.md` (now redundant) and rerouted all in-doc `examples/...` links to cookbook GitHub URLs.
- Renamed `CIETristimulusFalseRGBSelector` â†’ `CIETristimulusRGBSelector`. The CIE 1931 tristimulus integration produces a faithful RGB rendering, not a false-color rendering â€” the previous name was misleading. Updated the plugin registry (`configs/plugins/cuvis_ai_builtin.yaml`), the four SAM3 pipeline configs (`configs/pipeline/sam3/sam3_*.yaml`, including `name: false_rgb` â†’ `name: true_rgb`, edge references, and `false-rgb` metadata tags/description), and the object-tracking notebooks under `notebooks/use_cases/`. No deprecation shim â€” direct rename.
- Added `_category` (`NodeCategory`) and `_tags` (`frozenset[NodeTag]`) ClassVars on every auto-registered `Node` subclass across `cuvis_ai/node`, `cuvis_ai/anomaly`, and `cuvis_ai/deciders` (105 classes, including private/base classes such as `_ScoreNormalizerBase` and `_BaseJsonWriterNode`). New `tests/test_node_categories.py` enforces per-class declarations (via `__dict__`), requires at least one modality or lifecycle tag per node, and rejects any single category covering >70% of the catalog.
- Added `assets/node_icons/*.svg` to package-data and bumped `cuvis-ai-schemas[full]>=0.4.0`.
- Added Windows FFmpeg DLL bootstrap (`cuvis_ai/__init__.py`): walks `PATH` at import time and registers every directory containing an `avcodec-*.dll` via `os.add_dll_directory`, so torchcodec can load `libtorchcodec_core*.dll` on Python 3.8+ where `PATH` is no longer consulted for DLL dependencies. No-op on non-Windows.
- Refactored `cuvis_ai.anomaly` and `cuvis_ai.deciders` modules into `cuvis_ai.node.anomaly` and `cuvis_ai.node.deciders`; the legacy locations now emit `DeprecationWarning` and re-export. `cuvis_ai.node` namespace exposes `BinaryDecider`, `DeepSVDDProjection`, `LADGlobal`, `QuantileBinaryDecider`, `RXGlobal`, `RXPerBatch`, `TwoStageBinaryDecider`, and `ZScoreNormalizerGlobal` directly. Plugin manifest and 15 pipeline YAMLs updated to the new `class_name` paths.
- Added `InsetComposer` (`cuvis_ai/node/compositing.py`): pastes a fixed-size inset frame into a corner of a larger base frame for picture-in-picture video output. Pairs with `ROIZoomNode` (the inset is expected at final pixel size). Configurable corner (`top-left` / `top-right` / `bottom-left` / `bottom-right`), `margin_px`, `border_px`, and `border_color`; per-frame `valid` port leaves the base untouched when the ROI is stale.
- Changed `ToVideoNode` to drop its unused `video_path` output port â€” it is a SINK and now matches the canonical contract used by `NumpyFeatureWriterNode` and the JSON writers (empty `OUTPUT_SPECS`, `forward()` returns `{}`).
- Bumped pinned plugin tags to latest published patches: adaclip `v0.1.2 â†’ v0.1.3`, ultralytics `v0.1.0 â†’ v0.1.1`, deepeiou `v0.1.0 â†’ v0.1.1`, trackeval `v0.1.0 â†’ v0.1.1`, sam3 `v0.1.3 â†’ v0.1.5`. Picks up `_category` / `_tags` palette annotations and the `cuvis-ai-schemas>=0.4.0` floor across all upstream plugins.
- Removed `imantics` from runtime deps (no longer used).
- Added `notebook` to the `dev` extra so `uv sync --extra dev` is sufficient to run the use-case notebooks locally.
- Synchronized the plugin-manifest test-tag expectations to `v0.1.1` (`tests/test_plugin_manifest.py`) to match the latest published plugin tags.
- Removed three orphaned test files that imported helpers from the extracted `examples/object_tracking/` and `examples/export_cu3s_false_rgb_video.py` (now in `cuvis-ai-cookbook`); coverage now belongs in the cookbook repo.
- Renamed `docs/tutorials/` â†’ `docs/usecases/` â†’ `docs/use_cases/` (mkdocs nav heading and 9 doc pages); rewrote `docs/use_cases/blood-perfusion.md` to mirror the notebook section-for-section (NDVI flow + custom-node SpO2 example), dropping the unused PCA+HSV and band-limited PCA sections.
- Moved `notebooks/blood_perfusion/nd_blood_perfusion.ipynb` to `notebooks/use_cases/blood_perfusion.ipynb` and split the object-tracking walkthrough into two notebooks under `notebooks/use_cases/`: `object_tracking_passive.ipynb` (text-prompt + SAM3 mask propagation on RGB and CIR video, sharing a cached `rgb_video.mp4` + COCO `tracking_results.json`) and `object_tracking_active.ipynb` (invisible-spectral-ink active tracking via SPAM). Both follow the prepare â†’ build â†’ run â†’ watch rhythm.
- Added an Open-in-Colab badge and a bootstrap install cell to every use-case notebook so they run end-to-end on `colab.research.google.com` without a pre-cloned checkout. Badges link the notebook on `main` so released revisions stay reproducible.
- Standardized "Cuvis.AI" casing across the docs (was a mix of "CUVIS.AI" / "cuvis.ai").
- Added `docs/javascripts/os-tab-sync.js` to keep OS-tabbed install snippets (Linux / macOS / Windows) in sync across the install guide.
- Documented the Graphviz system-binary requirement in `docs/installation.md` so `dot`-based pipeline visualization works out of the box on a fresh install (Python `graphviz` is just bindings).
- Refreshed the `README.md` status badges to flat-square style and added a link to the [`cuvis-ai-agentic-skills`](https://github.com/cubert-hyperspectral/cuvis-ai-agentic-skills) sister repo.
- Regenerated the docstring-coverage badge (`assets/interrogate_badge.svg`) at `96.0%`.
- Fixed `auto_register_package` registry-size floor regression after the anomaly/deciders move: pointed the auto-register walk at `cuvis_ai.node.{anomaly,deciders}` since the legacy shims re-export classes whose `__module__` now points at the new locations.
- Bumped `cuvis-ai-core` floor `>=0.3.4` â†’ `>=0.5.0` and `cuvis-ai-schemas[full]` `>=0.3.0` â†’ `>=0.4.0` to pick up the gRPC `list_available_nodes` metadata populator, the new `MissingNodeMetadataWarning` runtime check, and the `NodeCategory` / `NodeTag` / `NodeInfo.{category,tags,icon_svg}` schema additions. Widened `requires-python` from `>=3.11,<3.12` to `>=3.11,<3.14`. Removed `opencv-python-headless` from the docs extra (not required by the current mkdocs config).
- Updated the gRPC workflow helper docstring to describe the concrete session lifecycle (create / build / train / predict) instead of internal release vocabulary.

## 0.6.0 - 2026-04-27

- Removed `examples/hugging_face/` example scripts (`huggingface_api_demo.py`, `huggingface_local_demo.py`, `huggingface_gradient_training.py`, `test_huggingface_local_minimal.py`) and the in-tree `cuvis_ai/node/adaclip.py` (`AdaCLIPLocalNode`). The released AdaCLIP plugin (`cuvis_ai_adaclip` via `configs/plugins/adaclip.yaml`) is unaffected.
- Removed the `### AdaCLIP Nodes` autodoc section from `docs/api/nodes.md`; it pointed at the deleted in-tree module.
- Renamed `PipelineComparisonVisualizer` input port `adaclip_scores` â†’ `anomaly_scores` (and the corresponding TensorBoard heatmap artifact `adaclip_scores_heatmap_sample_*` â†’ `anomaly_scores_heatmap_sample_*`). The port is plugin-agnostic; updated `tests/node/test_pipeline_visualization.py`, `cuvis_ai/node/losses.py` docstring example, AdaCLIP pipeline/trainrun YAMLs, `examples/adaclip/*_training.py`, `docs/tutorials/adaclip-workflow.md`, and `docs/how-to/monitoring-and-viz.md`.
- Registered the previously-omitted built-in nodes `ROIZoomNode`, `MaskRobustifier`, `MaskToBBoxKalman`, `MaskedMeanSpectrum`, and `SpectrumPlotNode` in `configs/plugins/cuvis_ai_builtin.yaml` so they are discoverable when the gRPC server runs in a separate venv.
- Changed `ToVideoNode` encoder backend from OpenCV `cv2.VideoWriter` (FOURCC `mp4v`, uncontrollable bitrate, ~1.6 Mbps MPEG-4 Part 2 output) to a lazily-spawned `ffmpeg` subprocess that pipes raw `rgb24` frames over stdin. Produces H.264 (`libx264`) at a configurable target bitrate (default `12M`). Requires the `ffmpeg` binary on `PATH`.
- Added `video_codec` (default `"libx264"`) and `bitrate` (default `"12M"`) parameters to `ToVideoNode`. Hardcoded `-pix_fmt yuv420p` plus `-vf pad=ceil(iw/2)*2:ceil(ih/2)*2` to guarantee valid output dimensions for 4:2:0 chroma subsampling.
- Removed `ToVideoNode(codec=...)` (FourCC) parameter â€” renamed to `video_codec` (ffmpeg codec name) since the value namespace changed. Pipeline YAML configs do not set `codec=` explicitly, so no existing config files need updates.
- Added robust subprocess lifecycle handling to `ToVideoNode`: `close()` sends EOF, waits for mux completion, and raises `RuntimeError` with drained stderr on non-zero ffmpeg exit. Per-frame `stdin.write` catches `BrokenPipeError` and surfaces the encoder error rather than silently truncating the video.
- Relocated cu3s false-RGB video exporter from `examples/object_tracking/export_cu3s_false_rgb_video.py` to `examples/export_cu3s_false_rgb_video.py`; updated `tests/node/test_export_cu3s_false_rgb_video.py` and `tests/node/test_range_average_false_rgb_selector.py` imports accordingly.
- Added `ffmpeg` to CI apt-install steps (`ci.yml`, `plugin-runtime-smoke.yml`) so future integration tests can exercise the encoder end-to-end.
- Consolidated `NpyReader` and `NumpyFeatureWriterNode` into a single `cuvis_ai.node.numpy_file` module, mirroring the existing `json_file` pattern. Updated imports, plugin manifest, tests, docs, and examples.
- Registered `TrackingPointerOverlayNode`, `BBoxPrompt`, `MaskPrompt`, and `TextPrompt` in `configs/plugins/cuvis_ai_builtin.yaml` so they are discoverable via the plugin manifest.
- Added `ROIZoomNode` (`cuvis_ai/node/compositing.py`): crops a bbox region from an RGB frame and resizes to fixed dimensions for zoom-inset video streams.
- Added `MaskRobustifier` and `MaskToBBoxKalman` (`cuvis_ai/node/mask_ops.py`): morphological cleanup of binary masks and Kalman-smoothed bbox tracking from mask outputs.
- Added `SpectrumPlotNode` (`cuvis_ai/node/spectrum_plot.py`): renders per-frame matplotlib line plots (reference vs tracked spectrum) to RGB frames for secondary spectrum video export.
- Added `MaskedMeanSpectrum` (in `cuvis_ai/node/spectral_extractor.py`): computes per-frame mean spectrum of a hyperspectral cube over a binary mask; clarified batch semantics on `BBoxSpectralExtractor` / `SpectralSignatureExtractor` docstrings.
- Updated `examples/spectral_angle_mapper/spam_invisible_ink.py` to emit synchronized side videos (ROI zoom via `ROIZoomNode`, spectrum plot via `SpectrumPlotNode`) alongside the main overlay, with conditional profiling summary and refactored output-directory handling.
- Removed `--rgb-xml-path` argument from `spam_invisible_ink_every_where.py` and simplified downstream bootstrap dispatch.
- Added `--overlay-frame-id` flag to `examples/object_tracking/render_tracking_overlay.py`, which renders the frame index in the top-left corner of each output frame.
- Rewrote `.github/copilot-instructions.md` to clarify that this repo is the plugin node catalog (with `cuvis-ai-core` and `cuvis-ai-schemas` as sibling repos), and to document the Python 3.11 / uv / node-registration conventions.
- Updated `README.md` to use a locally-hosted banner (`docs/images/banner.png`) instead of an external CDN URL, and revised the project description to emphasize extensibility and video pipelines. Minor capitalization fixes in `CONTRIBUTING.md`.

## 0.5.0 - 2026-04-10

- Added `TextPrompt`, scheduled `--prompt <text@frame_id>` parsing, and updated local/gRPC SAM3 text-propagation examples to drive `SAM3TextPropagation` through a runtime `text_prompt` port instead of constructor hparams.
- Added SAM3 prompt-free segment-everything tooling: `SAM3SegmentEverything`, local CLI wiring, and CU3S/video pipeline YAMLs for per-frame automatic mask generation with overlay/video/JSON outputs.
- Added runtime SAM3 bbox propagation tooling: `BBoxPrompt`, local/gRPC bbox-propagation examples, and CU3S/video bbox-propagation pipeline YAMLs using scheduled `--prompt <object_id:detection_id@frame_id>` bbox updates from detection JSON.
- Added runtime SAM3 mask propagation tooling: `MaskPrompt`, local/gRPC mask-propagation examples, and CU3S/video mask-propagation pipeline YAMLs using scheduled `--prompt <object_id:detection_id@frame_id>` mask updates from detection JSON.
- Added SAM3 text-propagation pipeline configs and a new gRPC client (`examples/grpc/sam3/sam3_text_propagation_client.py`) supporting CU3S/video inputs plus plugin-manifest bootstrap.
- Added SAM3 tracking workflow updates across propagation scripts and examples, including batch processing for full-folder video runs, per-node profiling, threshold/name-suffix options, and frame-lookup support in `TrackingResultsReader`.
- Added `NDVISelector` for normalized-difference vegetation index band selection, `ScalarHSVColormapNode` for scalar-to-HSV colormap rendering, and `DetectionCocoJsonNode` for streaming COCO detection JSON output.
- Added per-frame `PCA` dimensionality reduction node alongside the existing trainable variant.
- Added Spectral Angle Mapper (SPAM) pipeline nodes and tooling for spectral-angle-based workflows.
- Added `BBoxSpectralExtractor`, sparkline visualization helpers, and richer `BBoxesOverlayNode` annotations (`draw_labels`, `frame_id`).
- Added occlusion and Poisson inpainting utilities with tests and object-tracking example integrations.
- Added ByteTrack and tracker workflow expansion: spectral-aware association, COCO JSON sinks, threshold/JSON sweep tooling, spectral re-ID validation, RT-DETR/YOLO integration points, and overlay/transcoding helpers for rendered tracking outputs.
- Added DeepEIOU plugin integration plus related preprocessing, NumPy writer, and tracking overlay renderer updates.
- Added TrackEval preparation/evaluation tooling updates for aligned HOTA benchmarking workflows, including prediction frame-id passthrough in evaluator pipelines when supported by the metric plugin.
- Added released tracking plugin manifests for ByteTrack, DeepEIOU, TrackEval, Ultralytics, RT-DETR, and a `cuvis_ai_builtin` manifest.
- Added blood perfusion tutorial (`docs/tutorials/blood-perfusion.md`) and four example scripts under `examples/blood_perfusion/` covering NDVI, PCA, and PCA-HSV visualizations.
- Added plugin node catalog documentation page listing all available plugin nodes.
- Added ~41 new test files covering PCA, NDVI, colormap, text prompt, manifest sync, spectral extractor, occlusion, video, tracking overlay, and more.
- Changed tracking JSON export so `CocoTrackMaskWriter` can consume optional `category_ids` and `category_semantics` inputs, preserving the old single-category behavior when they are absent and writing multi-category `categories` headers when they are present.
- Changed local SAM3 bbox propagation from the archived `--detection` single-seed flow to the same scheduled prompt contract used by mask propagation, including optional bbox prompt debug overlays.
- Changed local SAM3 mask propagation from archived PNG prompts to detection-JSON-driven label-map prompting, and clarified that gRPC mask propagation sends masks directly through `InputBatch.mask`.
- Renamed `CocoTrackMaskWriter(category_name=...)` to `CocoTrackMaskWriter(default_category_name=...)`, changed the default fallback label to `"object"`, and clarified that this constructor value is only the fallback label when `category_semantics` is absent.
- Refactored and consolidated video/tracking utilities (including `cuvis_ai/node/video.py`), moved SAM3 examples into a dedicated subdirectory, and adopted shorthand port syntax across updated examples.
- Refactored shared XML plugin helpers into `cuvis_ai/utils/xml_plugin_parser.py`.
- Refactored prompt specs, parsers, and frame-hw resolution to deduplicate shared logic across text/bbox/mask propagation modes.
- Reorganized AdaCLIP gRPC examples under `examples/grpc/adaclip/` and updated gRPC workflow/docs utilities around explicit config resolution and session search paths.
- Refined tracking output tooling with JSON IO/overlay updates, new CLI output-dir helpers, and expanded tracking regression tests.
- Updated SAM3 text-propagation pipeline YAMLs and example docs to match runtime text prompting plus category-aware tracking JSON output.
- Updated ByteTrack and tracking documentation, including multi-pipeline usage and FFmpeg/torchcodec setup guidance.
- Updated plugin/trainrun configs to match current SAM3 and channel-selector runtime paths.
- Updated SAM3 plugin to v0.1.3 and switched AdaCLIP plugin to released repository.
- Updated docs: removed 7 redundant pages and cleaned up stale references across the documentation site.
- Bumped cuvis-ai-schemas to >=0.3.0 and cuvis-ai-core to >=0.3.4.
- Consolidated `json_reader` and `json_writer` modules into a single `json_file` module; updated all node registrations, pipeline configs, imports, and documentation.
- Switched from `opencv-python` to `opencv-python-headless`.
- Fixed SAM3 batch-runner control flow and mask-overlay color handling.
- Fixed JSON reader robustness and pre-push regressions in manifest sync, CLI commands, and statistical-contract tests.
- Fixed video/tracking fallback and output handling: `VideoIterator` now falls back to OpenCV when torchcodec is unavailable, `output_video_path` naming is normalized, and ByteTrack JSON output path heuristics were hardened.

## 0.4.0 - 2026-02-27

- Added reusable `WelfordAccumulator` utility (`cuvis_ai.utils.welford`) for streaming mean/variance/covariance
- Added `resolve_reduce_dims()` as shared module-level utility in `binary_decider`
- Added `TRAINABLE_BUFFERS` class attribute â€” 5 nodes declare trainable buffers, base class handles bufferâ†”parameter conversion in freeze/unfreeze automatically
- Added `freeze()` for `LearnableChannelMixer` matching existing `unfreeze()` override
- Added `ConcreteChannelMixer` and `LearnableChannelMixer` exported from `cuvis_ai.node`
- Added all 6 visualization nodes exported from `cuvis_ai.node`: `AnomalyMask`, `RGBAnomalyMask`, `ScoreHeatmapVisualizer`, `CubeRGBVisualizer`, `PCAVisualization`, `PipelineComparisonVisualizer`
- Added insufficient-samples guard to `RXGlobal` and `ScoreToLogit` â€” raises early when training data has too few samples
- Added plugin runtime smoke CI workflow (`plugin-runtime-smoke.yml`) with slow plugin tests
- Added AdaCLIP standalone plugin manifest (`configs/plugins/adaclip.yaml`) and 6 example scripts
- Added plugin contract, manifest sync, and runtime smoke test files
- Added 8 new test files: `test_welford`, `test_freeze_unfreeze`, `test_channel_selector_coverage`, `test_concrete_channel_mixer`, `test_pipeline_visualization`, `test_binary_decider`, `test_data_node`, `test_rx_per_batch`
- Added pytest markers (`unit`/`integration`/`slow`) on all 30 test files; session-scoped fixtures for expensive operations; pytest config consolidated in `pytest.ini`
- Added SAM3 plugin integration scaffolding with plugin registry, pipeline configs, and example manifests
- Added CU3S video data support with restructured data nodes and CU3SDataNode
- Added RangeAverageFalseRGBSelector for wavelength-range-averaged false RGB
- Added CIETristimulusFalseRGBSelector using CIE 1931 2-degree observer color matching functions
- Added CameraEmulationFalseRGBSelector using Gaussian spectral response curves
- Added NormMode enum and unified percentile-based RGB normalization in ChannelSelectorBase (per_frame/running/statistical with warmup+accumulation)
- Added sRGB gamma, _compute_raw_rgb() hook, and statistical_initialization() to ChannelSelectorBase
- Added LearnableChannelMixer weights output port for loss/viz consumption
- Added ForegroundContrastLoss with OKLab color space and anchor_weight anti-gaming penalty
- Added OKLab perceptual color space utilities (rgb_to_oklab, linear_rgb_to_oklab, srgb_to_linear)
- Added ImageArtifactVizBase, ChannelSelectorFalseRGBViz, and ChannelWeightsViz visualization nodes
- Added MaskOverlayNode and create_mask_overlay shared PyTorch utility
- Added TrackingOverlayNode for per-object colored mask overlays with contour lines and ID labels
- Added multi-object overlay rendering utilities (render_multi_object_overlay)
- Added TrackingCocoJsonNode for streaming COCO instance-segmentation JSON with RLE masks and atomic writes
- Added ToVideoNode for streaming RGB frames to MP4 via OpenCV
- Added channel selector false RGB experiment with Hydra configs, inspect mode, and training pipeline
- Added sam3_hsi_tracker.py end-to-end SAM3 tracking example using CIE false RGB and core Predictor
- Added SAM3 pipeline configs: naive false RGB, learned projection, and spectral signature extraction
- Added mesu_index passthrough in CU3SDataNode and ChannelSelectorFalseRGBViz for frame tracking
- Added LR scheduling (reduce_on_plateau) wired to GradientTrainer
- Added unit tests for data, video, band selection, tracking COCO JSON, and tracking overlay nodes
- Changed RXGlobal, ScoreToLogit, LADGlobal to use `WelfordAccumulator` instead of inline Welford implementations
- Changed `_compute_band_correlation_matrix` to single-pass streaming with `WelfordAccumulator`
- Changed TrainablePCA and LearnableChannelMixer to use streaming covariance + `eigh` instead of concat + SVD
- Changed SoftChannelSelector variance init to use streaming `WelfordAccumulator`
- Changed ZScoreNormalizerGlobal to use streaming `WelfordAccumulator` instead of concat + subsample
- Changed supervised band selectors to use template method pattern
- Changed YAML configs and docs to use new schema field names (`hparams`, `class_name`)
- Changed LearnableChannelMixer output normalization from per-image min-max to BatchNorm2d + sigmoid
- Changed channel selector training config to max_epochs=200 with early stopping and LR scheduling
- Changed ForegroundContrastLoss to vectorized batch computation (no per-sample loop)
- Changed export_cu3s_false_rgb_video.py from argparse to Click CLI and DataLoader to core Predictor
- Changed plugin registry to use relative path for SAM3 and AdaCLIP repo tag v0.1.2
- **Breaking**: Reorganized channel selector and mixer nodes into separate files
- **Breaking**: Renamed 9 classes to reflect selector/mixer distinction
- **Breaking**: Deleted old files â€” no deprecation stubs or re-exports
- Removed redundant `.to(device)` calls â€” pipeline handles device placement
- Updated 13 pipeline + 17 trainrun YAML configs with new `class_name` paths
- Updated 11 example scripts with new import paths
- Updated 19 documentation files with new class names and import paths
- Fixed `pyproject.toml` uv source field (`develop` to `editable`)
- Fixed Werkzeug CVE-2026-27199 by bumping 3.1.5 â†’ 3.1.6
- Fixed ToVideoNode parameter typo: output__video_path renamed to output_video_path
- Fixed setuptools<82 pin for tensorboard pkg_resources compatibility
- Fixed Windows uv script path errors by using python -m in hooks and tests
- Fixed CU3SDataNode cube input spec to use torch.Tensor dtype
- Expanded training data splits in tracking_cap_and_car.yaml
- Pinned cuvis-ai-schemas to git main branch
- Removed examples/adaclip/plugins.yaml (consolidated into central registry)
- Removed Phase 1 scaffold files (sam3_example.md, sam3_tracking_example.py)

## 0.3.0 - 2026-02-11

- Fixed README documentation links to use docs.cuvis.ai with correct version prefix
- Fixed Pillow CVE-2026-25990 by bumping 12.1.0 to 12.1.1
- Added comprehensive documentation site with tutorials, API reference, and node catalog
- Added MkDocs Material theme with dark mode and versioned deployment via mike
- Added AnomalyPixelStatisticsMetric node replacing duplicate SampleCustomMetrics
- Added deep_svdd_factory utility module with ChannelConfig dataclass
- Added central plugin registry at configs/plugins/registry.yaml
- Added statistical-only training config (default_statistical.yaml)
- Added CI/CD pipeline with test, lint, security, and typecheck jobs
- Added PyPI release workflow with TestPyPI verification and docs deployment
- Added Dependabot configuration for GitHub Actions and pip dependencies
- Added automated test data downloader script with CLI entry point
- Added documentation test suite for link checking and code example validation
- Added Git hooks for ruff format and module case checking
- Added Apache-2.0 LICENSE file
- Changed TrainablePCA to require num_channels parameter (breaking)
- Changed type imports to use cuvis-ai-schemas package
- Changed RXLogitHead to ScoreToLogit and moved to cuvis_ai.node.conversion
- Changed BaseDecider import to BinaryDecider in deciders module
- Changed trainrun config into separate statistical and gradient variants
- Changed pyproject.toml for PyPI compliance and updated tooling configs
- Changed dependencies to add cuvis-ai-schemas and loosen cuvis version pin
- Changed restore-pipeline/restore-trainrun entry points to use cuvis_ai_core
- Improved README and CONTRIBUTING.md with plugin contribution workflow
- Improved docstring coverage to 95%+ across all public APIs
- Fixed LAD detector reset() initializing buffers with wrong shapes
- Fixed LAD detector unfreeze() losing device when converting buffers
- Fixed TrainablePCA with proper num_channels parameter and buffer shapes
- Fixed node import paths for cuvis-ai-schemas migration
- Fixed config references for trainrun and ScoreToLogit rename
- Fixed documentation links, module references, and placeholder content
- Fixed MkDocs build warnings and docstring formatting
- Fixed package metadata for PyPI submission
- Removed restore_pipeline.md from repo root
- Removed old changelog.md replaced by CHANGELOG.md
- Removed run_tests.yml replaced by ci.yml
- Removed outdated docs pages replaced by expanded docs sections

## 0.2.3 - 2026-01-29

- Added plugin system with Git repository and local filesystem support
- Added Pydantic plugin configuration with strict validation
- Added plugin caching in ~/.cuvis_plugins/ with version verification
- Added session-scoped plugin isolation for gRPC services
- Added plugin management gRPC RPCs (LoadPlugins, ListLoadedPlugins, GetPluginInfo, ClearPluginCache)
- Added JSON transport pattern for plugin manifests
- Added test migration infrastructure with 426 tests moved to cuvis-ai-core
- Changed repository architecture to split into cuvis-ai-core and cuvis-ai
- Changed import pattern to use cuvis_ai_core for framework components
- Fixed DataLoader access violation with num_workers=0
- Fixed gRPC servers to use single-threaded mode for cuvis SDK compatibility

## 0.2.2 - 2026-01-15

- Added restoration utilities in cuvis_ai.utils.restore module
- Added CLI entry points for restore-pipeline and restore-trainrun
- Added restore_pipeline.md guide with CLI and Python API examples
- Changed restoration utilities to auto-detect statistical vs gradient workflows
- Changed Python API surface to standardized imports
- Removed duplicate example scripts replaced with library utilities

## 0.2.1 - 2026-01-08

- Added Pydantic v2 config models as single source of truth with validation
- Added server-side Hydra composition with session-scoped search paths
- Added config RPCs: ResolveConfig, ValidateConfig, GetParameterSchema, SetSessionSearchPaths
- Added explicit 4-step workflow for gRPC API
- Changed terminology from Experiment to TrainRun across configs and RPCs
- Changed gRPC service into modular components
- Changed config transport to use config_bytes with central registry
- Fixed RPC surface for new config resolution flow
- Fixed tests and examples (596 tests passing, 65% coverage)

## 0.2.0 - 2025-12-20

- Added YAML-driven pipeline configuration with OmegaConf interpolation
- Added hybrid NodeRegistry for built-ins and custom nodes
- Added end-to-end pipeline serialization with YAML structure and .pt weights
- Added version/schema compatibility guards on load
- Added gRPC canvas management and discovery RPCs
- Added pipeline path resolution helpers with CUVIS_CANVAS_DIR environment variable
- Changed gRPC API to use PipelineConfig via config_bytes
- Changed Train RPC to require DataConfig and TrainingConfig
- Changed SaveCanvas/LoadCanvas to replace SaveCheckpoint/LoadCheckpoint
- Changed node state management to standard state_dict()
- Removed custom serialize/load patterns

## 0.1.5 - 2025-12-01

- Added gRPC service stack with proto definitions
- Added Buf Schema Registry integration for cross-language codegen
- Added session management and PipelineBuilder
- Added file-based data access via DataConfig
- Added two-phase training (statistical init then gradient fine-tuning)
- Added pipeline introspection RPCs and streaming training progress
- Changed output selection to use output_specs
- Changed node naming to deterministic counter-based scheme

## 0.1.3 - 2025-11-06

- Added port-based typed I/O system with PortSpec, InputPort, OutputPort
- Added graph connection API with auto-validation
- Added multi-input/output support for nodes
- Added training integration with PyTorch Lightning
- Changed nodes to declare INPUT_SPECS/OUTPUT_SPECS with auto-created ports
- Changed executor for port-based routing and stage-aware execution
