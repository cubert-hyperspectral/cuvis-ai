# Nodes Catalog

Every node available in cuvis-ai pipelines, in one place. Built-in nodes ship with the `cuvis_ai` package. Plugin nodes and data modules come from plugin packages installed separately; see [Plugin Development](https://docs.cuvis.ai/latest/reference/plugin-development/overview/index.md). Plugin copies of nodes that are now built-ins are not listed: `migrate-plugin-nodes` rewrites a pipeline that still names them. It refuses a `ScoreFusion` in `gmean` or `wmean` mode, which needs a manual rewrite to `ScoreMapFusion`.

CategoryTagsSource

237 items

Clear

lossmetricmodelregularizersinksourcetransformvisualizer

anomaugbatchedbboxcalibclassdetdiffdim-redembevalhsiimginferkplearnmaskmetanormnumpyonnxpostprereconregrgbsegstatefulstochstreamtexttorchtracktrainvid

Built-inPluginData module

`AdaCLIPFocalDiceLoss`adaclip[↗](https://github.com/cubert-hyperspectral/cuvis-ai-adaclip "Open plugin repo")losscuvis_ai_adaclip.node.lossesCombined Focal + Dice loss for AdaCLIP training.difftorchtrain

Combined Focal + Dice loss for AdaCLIP training.

Inputs

| Port                        | Dtype     | Shape              | Description                                              |
| --------------------------- | --------- | ------------------ | -------------------------------------------------------- |
| `predictions`               | `float32` | `[-1, -1, -1, 1]`  | Aggregated anomaly scores [B, H, W, 1] for fallback path |
| `targets`                   | `bool`    | `[-1, -1, -1, 1]`  | Ground truth binary masks [B, H, W, 1]                   |
| `per_layer_scores` optional | `float32` | `[-1, -1, -1, -1]` | Per-layer softmaxed maps [B, num_layers\*2, H, W]        |
| `image_score_2ch` optional  | `float32` | `[-1, -1]`         | Image-level score [B, 2] in [normal, anomaly] order      |

Outputs

| Port   | Dtype     | Shape | Description                |
| ------ | --------- | ----- | -------------------------- |
| `loss` | `float32` | `any` | Combined focal + dice loss |

[View plugin repo (v0.6.2)](https://github.com/cubert-hyperspectral/cuvis-ai-adaclip/tree/v0.6.2)

`AnomalyBCEWithLogits`losscuvis_ai.node.lossesBinary cross-entropy loss for anomaly detection with logits.anomdiffonnxtorchtrain

#### AnomalyBCEWithLogits

```python
AnomalyBCEWithLogits(
    weight=1.0, pos_weight=None, reduction="mean", **kwargs
)
```

Bases: `LossNode`

Binary cross-entropy loss for anomaly detection with logits.

Computes BCE loss between predicted anomaly scores and ground truth masks. Uses BCEWithLogitsLoss for numerical stability.

Parameters:

| Name         | Type    | Description                                                                   | Default  |
| ------------ | ------- | ----------------------------------------------------------------------------- | -------- |
| `weight`     | `float` | Overall weight for this loss component (default: 1.0)                         | `1.0`    |
| `pos_weight` | `float` | Weight for positive class (anomaly) to handle class imbalance (default: None) | `None`   |
| `reduction`  | `str`   | Reduction method: 'mean', 'sum', or 'none' (default: 'mean')                  | `'mean'` |

Source code in `cuvis_ai/node/losses.py`

```python
def __init__(
    self,
    weight: float = 1.0,
    pos_weight: float | None = None,
    reduction: str = "mean",
    **kwargs,
) -> None:
    _require_reduction(reduction)
    self.weight = weight
    self.pos_weight = pos_weight
    self.reduction = reduction

    super().__init__(
        weight=weight,
        pos_weight=pos_weight,
        reduction=reduction,
        **kwargs,
    )

    # Create loss function
    if pos_weight is not None:
        pos_weight_tensor = torch.tensor([pos_weight])
        self.register_buffer("_pos_weight", pos_weight_tensor)
        self.loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=self._pos_weight,
            reduction=reduction,
        )
    else:
        self.loss_fn = nn.BCEWithLogitsLoss(reduction=reduction)
```

##### forward

```python
forward(predictions, targets, **_)
```

Compute weighted BCE loss.

Parameters:

| Name          | Type     | Description                     | Default    |
| ------------- | -------- | ------------------------------- | ---------- |
| `predictions` | `Tensor` | Predicted scores [B, H, W, 1]   | *required* |
| `targets`     | `Tensor` | Ground truth masks [B, H, W, 1] | *required* |

Returns:

| Type                | Description                                       |
| ------------------- | ------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "loss" key containing scalar loss |

Source code in `cuvis_ai/node/losses.py`

```python
def forward(self, predictions: Tensor, targets: Tensor, **_: Any) -> dict[str, Tensor]:
    """Compute weighted BCE loss.

    Parameters
    ----------
    predictions : Tensor
        Predicted scores [B, H, W, 1]
    targets : Tensor
        Ground truth masks [B, H, W, 1]

    Returns
    -------
    dict[str, Tensor]
        Dictionary with "loss" key containing scalar loss
    """
    # Squeeze channel dimension to [B, H, W] for BCEWithLogitsLoss
    if predictions.dim() == 4 and predictions.shape[-1] == 1:
        predictions = predictions.squeeze(-1)
    if targets.dim() == 4 and targets.shape[-1] == 1:
        targets = targets.squeeze(-1)
    loss = self.loss_fn(predictions, targets.float())
    return {"loss": self.weight * loss}
```

`CrossEntropyLoss`losscuvis_ai.node.lossesPixel-wise cross-entropy over dense segmentation logits (`K >= 2`).diffonnxsegtorchtrain

#### CrossEntropyLoss

```python
CrossEntropyLoss(
    weight=1.0,
    class_weights=None,
    ignore_index=VOID_LABEL_DEFAULT,
    **kwargs,
)
```

Bases: `LossNode`

Pixel-wise cross-entropy over dense segmentation logits (`K >= 2`).

Consumes BHWC per-pixel class logits plus an integer class-index mask and emits a scalar loss. The class count is the logits' last axis; no `num_classes` hyperparameter is needed.

The ids are read as in `OHEMCrossEntropyLoss` (`void_mask`): on two-class logits every target id above 1 folds into 1, so a COCO category-id mask trains as background against any object; on more classes the ids are class indices.

Parameters:

| Name            | Type                    | Description                                                                                                                                                                         | Default              |
| --------------- | ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------- |
| `weight`        | `float`                 | Scalar multiplier applied to the loss (default: 1.0)                                                                                                                                | `1.0`                |
| `class_weights` | `list of float or None` | Per-class rescaling passed to F.cross_entropy; helps with strong class imbalance such as small foreground objects (default: None)                                                   | `None`               |
| `ignore_index`  | `int`                   | Target value of void pixels, which stay out of the loss (default: -100, PyTorch's default). On two-class logits the fold comes first, so ignore_index=1 makes every object id void. | `VOID_LABEL_DEFAULT` |

Raises:

| Type         | Description                                                                                                                                                                                                                                                                                                                           |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ValueError` | If the logits carry a single class channel (K == 1). Softmax over one logit is constant 1, so the loss would be identically zero; use DiceLoss or AnomalyBCEWithLogits for single-logit binary heads. Also when a target id other than ignore_index is no class of the logits: a negative id, or on K > 2 classes an id of K or more. |

Examples:

```pycon
>>> ce = CrossEntropyLoss(class_weights=[0.1, 1.0])
>>> loss = ce.forward(logits=logits_bhwk, targets=mask_bhw)["loss"]
```

Source code in `cuvis_ai/node/losses.py`

```python
def __init__(
    self,
    weight: float = 1.0,
    class_weights: list[float] | None = None,
    ignore_index: int = VOID_LABEL_DEFAULT,
    **kwargs,
) -> None:
    self.weight = float(weight)
    self.class_weights = class_weights
    self.ignore_index = require_ignore_index(ignore_index)
    super().__init__(
        weight=self.weight,
        class_weights=class_weights,
        ignore_index=self.ignore_index,
        **kwargs,
    )
    if class_weights is not None:
        self.register_buffer("_class_weights", torch.tensor(class_weights, dtype=torch.float32))
```

##### forward

```python
forward(logits, targets, **_)
```

Compute the weighted cross-entropy from BHWC logits and a mask.

Parameters:

| Name      | Type     | Description                                                                   | Default    |
| --------- | -------- | ----------------------------------------------------------------------------- | ---------- |
| `logits`  | `Tensor` | Per-pixel class logits [B, H, W, K]                                           | *required* |
| `targets` | `Tensor` | Integer class-index mask [B, H, W] (a trailing singleton channel is squeezed) | *required* |

Returns:

| Type                | Description                                                    |
| ------------------- | -------------------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "loss" key containing the scalar cross-entropy |

Source code in `cuvis_ai/node/losses.py`

```python
def forward(self, logits: Tensor, targets: Tensor, **_: Any) -> dict[str, Tensor]:
    """Compute the weighted cross-entropy from BHWC logits and a mask.

    Parameters
    ----------
    logits : Tensor
        Per-pixel class logits [B, H, W, K]
    targets : Tensor
        Integer class-index mask [B, H, W] (a trailing singleton channel
        is squeezed)

    Returns
    -------
    dict[str, Tensor]
        Dictionary with "loss" key containing the scalar cross-entropy
    """
    if logits.shape[-1] == 1:
        raise ValueError(
            "CrossEntropyLoss needs multiclass logits [B, H, W, K>=2]; softmax over a "
            "single logit is constant, so the loss would always be zero. Use DiceLoss or "
            "AnomalyBCEWithLogits for single-logit binary heads."
        )
    logits_bchw, targets_bhw = _to_bchw_targets(logits, targets)
    folds = logits_bchw.shape[1] == 2
    void = void_mask(
        self.name,
        targets_bhw,
        self.ignore_index,
        num_classes=None if folds else logits_bchw.shape[1],
    )
    if folds:
        targets_bhw = _fold_targets(targets_bhw, self.ignore_index)
    buf = getattr(self, "_class_weights", None)
    weights = buf.to(logits_bchw.dtype) if buf is not None else None
    per_pixel = F.cross_entropy(
        logits_bchw,
        targets_bhw,
        weight=weights,
        ignore_index=self.ignore_index,
        reduction="none",
    )
    # F.cross_entropy's mean: over the pixels that are not void, each counted with its class
    # weight; a void pixel counts 0, whatever the weight of the class its id would index.
    # Where that weighted count is exactly 0 (every pixel void, every valid pixel's class
    # weighted 0, or signed weights that cancel) it would divide by 0, so the loss is 0
    # instead, with a zero gradient. The sums run in at least float32: in float16 a frame of
    # more than 65504 pixels overflows them.
    acc = torch.promote_types(per_pixel.dtype, torch.float32)
    if weights is None:
        counted = (~void).to(acc)
    else:
        counted = weights.to(acc)[targets_bhw.masked_fill(void, 0)].masked_fill(void, 0)
    total = counted.sum()
    weighed = total != 0
    mean = per_pixel.to(acc).sum() / torch.where(weighed, total, torch.ones_like(total))
    loss = torch.where(weighed, mean, torch.zeros_like(mean)).to(per_pixel.dtype)
    return {"loss": self.weight * loss}
```

`DeepSVDDSoftBoundaryLoss`losscuvis_ai.node.lossesSoft-boundary Deep SVDD objective operating on BHWD embeddings.anomdiffonnxtorchtrain

#### DeepSVDDSoftBoundaryLoss

```python
DeepSVDDSoftBoundaryLoss(nu=0.05, weight=1.0, **kwargs)
```

Bases: `LossNode`

Soft-boundary Deep SVDD objective operating on BHWD embeddings.

Source code in `cuvis_ai/node/losses.py`

```python
def __init__(self, nu: float = 0.05, weight: float = 1.0, **kwargs) -> None:
    if not (0.0 < nu < 1.0):
        raise ValueError("nu must be in (0, 1)")
    self.nu = float(nu)
    self.weight = float(weight)

    super().__init__(nu=self.nu, weight=self.weight, **kwargs)

    self.r_unconstrained = nn.Parameter(torch.tensor(0.0))
```

##### forward

```python
forward(embeddings, center, **_)
```

Compute Deep SVDD soft-boundary loss.

The loss consists of the hypersphere radius R² plus a slack penalty for points outside the hypersphere. The radius R is learned via an unconstrained parameter with softplus activation.

Parameters:

| Name         | Type     | Description                                                     | Default    |
| ------------ | -------- | --------------------------------------------------------------- | ---------- |
| `embeddings` | `Tensor` | Embedded feature representations [B, H, W, D] from the network. | *required* |
| `center`     | `Tensor` | Center of the hypersphere [D] computed during initialization.   | *required* |
| `**_`        | `Any`    | Additional unused keyword arguments.                            | `{}`       |

Returns:

| Type                | Description                                                  |
| ------------------- | ------------------------------------------------------------ |
| `dict[str, Tensor]` | Dictionary with "loss" key containing the scalar loss value. |

Notes

The loss formula is: loss = weight * (R² + (1/ν) * mean(ReLU(dist - R²))) where dist is the squared distance from embeddings to the center.

Source code in `cuvis_ai/node/losses.py`

```python
def forward(self, embeddings: Tensor, center: Tensor, **_: Any) -> dict[str, Tensor]:
    """Compute Deep SVDD soft-boundary loss.

    The loss consists of the hypersphere radius R² plus a slack penalty
    for points outside the hypersphere. The radius R is learned via
    an unconstrained parameter with softplus activation.

    Parameters
    ----------
    embeddings : Tensor
        Embedded feature representations [B, H, W, D] from the network.
    center : Tensor
        Center of the hypersphere [D] computed during initialization.
    **_ : Any
        Additional unused keyword arguments.

    Returns
    -------
    dict[str, Tensor]
        Dictionary with "loss" key containing the scalar loss value.

    Notes
    -----
    The loss formula is: loss = weight * (R² + (1/ν) * mean(ReLU(dist - R²)))
    where dist is the squared distance from embeddings to the center.
    """
    B, H, W, D = embeddings.shape
    z = embeddings.reshape(B * H * W, D)
    R = torch.nn.functional.softplus(self.r_unconstrained, beta=10.0)
    dist = torch.sum((z - center.view(1, -1)) ** 2, dim=1)
    slack = torch.relu(dist - R**2)
    base_loss = R**2 + (1.0 / self.nu) * slack.mean()
    loss = self.weight * base_loss

    return {"loss": loss}
```

`DiceLoss`losscuvis_ai.node.lossesSoft Dice loss over dense segmentation logits.diffonnxsegtorchtrain

#### DiceLoss

```python
DiceLoss(
    weight=1.0,
    ignore_index=VOID_LABEL_DEFAULT,
    include_background=True,
    eps=1e-06,
    **kwargs,
)
```

Bases: `LossNode`

Soft Dice loss over dense segmentation logits.

Consumes BHWC per-pixel class logits (last axis = classes; the class count is inferred at runtime, `K == 1` is treated as sigmoid binary, `K > 1` as softmax multiclass over one-hot targets) plus an integer class-index mask, and emits a scalar loss `1 - mean(dice)`. Dice is accumulated per class over the whole batch (nnU-Net-style batch Dice) rather than averaged per sample.

The ids are read as in `OHEMCrossEntropyLoss` (`void_mask`): on one or two logits every target id above 1 folds into 1, so a COCO category-id mask trains as background against any object; on more classes the ids are class indices, and an id that is no class and not `ignore_index` raises `ValueError`, as does a negative id on one or two logits.

Parameters:

| Name                 | Type          | Description                                                                                                                                                                                                                                      | Default              |
| -------------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------- |
| `weight`             | `float`       | Scalar multiplier applied to the loss, for combining several losses (default: 1.0)                                                                                                                                                               | `1.0`                |
| `ignore_index`       | `int or None` | Target value of void pixels, excluded from both prediction and target, or None for a mask without void pixels (default: -100, PyTorch's default). On one or two logits the fold comes first, so ignore_index=1 makes every object id void.       | `VOID_LABEL_DEFAULT` |
| `include_background` | `bool`        | Whether class 0 contributes to the per-class Dice mean; multiclass only (default: True). Disabling it is the standard choice for heavily imbalanced segmentation, where the background Dice term is saturated and dilutes the foreground signal. | `True`               |
| `eps`                | `float`       | Smoothing constant for the Dice ratio (default: 1e-6)                                                                                                                                                                                            | `1e-06`              |

Examples:

```pycon
>>> dice = DiceLoss(weight=1.0, include_background=False)
>>> loss = dice.forward(logits=logits_bhwk, targets=mask_bhw)["loss"]
```

Source code in `cuvis_ai/node/losses.py`

```python
def __init__(
    self,
    weight: float = 1.0,
    ignore_index: int | None = VOID_LABEL_DEFAULT,
    include_background: bool = True,
    eps: float = 1e-6,
    **kwargs,
) -> None:
    eps = require_eps(eps)
    self.weight = float(weight)
    self.ignore_index = None if ignore_index is None else require_ignore_index(ignore_index)
    self.include_background = bool(include_background)
    self.eps = float(eps)
    super().__init__(
        weight=self.weight,
        ignore_index=self.ignore_index,
        include_background=self.include_background,
        eps=self.eps,
        **kwargs,
    )
```

##### forward

```python
forward(logits, targets, **_)
```

Compute the weighted soft Dice loss from BHWC logits and a mask.

Parameters:

| Name      | Type     | Description                                                                   | Default    |
| --------- | -------- | ----------------------------------------------------------------------------- | ---------- |
| `logits`  | `Tensor` | Per-pixel class logits [B, H, W, K]                                           | *required* |
| `targets` | `Tensor` | Integer class-index mask [B, H, W] (a trailing singleton channel is squeezed) | *required* |

Returns:

| Type                | Description                                                |
| ------------------- | ---------------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "loss" key containing the scalar Dice loss |

Raises:

| Type         | Description                                                                                                                |
| ------------ | -------------------------------------------------------------------------------------------------------------------------- |
| `ValueError` | When a target id other than ignore_index is no class of the logits: a negative id, or on K > 2 classes an id of K or more. |

Source code in `cuvis_ai/node/losses.py`

```python
def forward(self, logits: Tensor, targets: Tensor, **_: Any) -> dict[str, Tensor]:
    """Compute the weighted soft Dice loss from BHWC logits and a mask.

    Parameters
    ----------
    logits : Tensor
        Per-pixel class logits [B, H, W, K]
    targets : Tensor
        Integer class-index mask [B, H, W] (a trailing singleton channel
        is squeezed)

    Returns
    -------
    dict[str, Tensor]
        Dictionary with "loss" key containing the scalar Dice loss

    Raises
    ------
    ValueError
        When a target id other than ``ignore_index`` is no class of the logits: a
        negative id, or on K > 2 classes an id of K or more.
    """
    logits_bchw, targets_bhw = _to_bchw_targets(logits, targets)
    num_classes = logits_bchw.shape[1]
    folds = num_classes <= 2
    void = void_mask(
        self.name,
        targets_bhw,
        self.ignore_index,
        num_classes=None if folds else num_classes,
    )
    if folds:
        targets_bhw = _fold_targets(targets_bhw, self.ignore_index)
    loss = _soft_dice_loss(
        logits_bchw,
        targets_bhw,
        ~void,
        include_background=self.include_background,
        eps=self.eps,
    )
    return {"loss": self.weight * loss}
```

`DinomalyTrainLossBridge`dinomaly[↗](https://github.com/cubert-hyperspectral/cuvis-ai-dinomaly "Open plugin repo")losscuvis_ai_dinomaly.node.dinomaly_train_loss_bridgePasses through the scalar reconstruction loss from :class:`DinomalyDetector`.difftorchtrain

Passes through the scalar reconstruction loss from :class:`DinomalyDetector`.

Inputs

| Port                | Dtype     | Shape | Description                                |
| ------------------- | --------- | ----- | ------------------------------------------ |
| `raw_loss` optional | `float32` | `any` | Scalar training loss from DinomalyDetector |

Outputs

| Port   | Dtype     | Shape | Description                |
| ------ | --------- | ----- | -------------------------- |
| `loss` | `float32` | `any` | Weighted loss for backprop |

[View plugin repo (v0.10.0)](https://github.com/cubert-hyperspectral/cuvis-ai-dinomaly/tree/v0.10.0)

`DistinctnessLoss`losscuvis_ai.node.lossesRepulsion loss encouraging different selectors to choose different bands.diffonnxtorchtrain

#### DistinctnessLoss

```python
DistinctnessLoss(weight=0.1, eps=1e-06, **kwargs)
```

Bases: `LossNode`

Repulsion loss encouraging different selectors to choose different bands.

This loss is designed for band/channel selector nodes that output a 2D weight matrix `[output_channels, input_channels]`. It computes the mean pairwise cosine similarity between all pairs of selector weight vectors and penalizes high similarity:

.. math::

```text
L_\text{repel} = \frac{1}{N_\text{pairs}} \sum_{i < j}
    \cos(\mathbf{w}_i, \mathbf{w}_j)
```

Minimizing this loss encourages selectors to focus on different bands, preventing the common failure mode where all channels collapse onto the same band.

Parameters:

| Name     | Type    | Description                                                              | Default |
| -------- | ------- | ------------------------------------------------------------------------ | ------- |
| `weight` | `float` | Overall weight for this loss component (default: 0.1).                   | `0.1`   |
| `eps`    | `float` | Small constant for numerical stability when normalizing (default: 1e-6). | `1e-06` |

Source code in `cuvis_ai/node/losses.py`

```python
def __init__(self, weight: float = 0.1, eps: float = 1e-6, **kwargs) -> None:
    eps = require_eps(eps)
    self.weight = float(weight)
    self.eps = float(eps)

    super().__init__(weight=self.weight, eps=self.eps, **kwargs)
```

##### forward

```python
forward(selection_weights, **_)
```

Compute mean pairwise cosine similarity penalty.

Parameters:

| Name                | Type     | Description                                               | Default    |
| ------------------- | -------- | --------------------------------------------------------- | ---------- |
| `selection_weights` | `Tensor` | Weight matrix of shape [output_channels, input_channels]. | *required* |

Returns:

| Type                | Description                                                     |
| ------------------- | --------------------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with a single key "loss" containing the scalar loss. |

Source code in `cuvis_ai/node/losses.py`

```python
def forward(self, selection_weights: Tensor, **_: Any) -> dict[str, Tensor]:
    """Compute mean pairwise cosine similarity penalty.

    Parameters
    ----------
    selection_weights : Tensor
        Weight matrix of shape [output_channels, input_channels].

    Returns
    -------
    dict[str, Tensor]
        Dictionary with a single key ``"loss"`` containing the scalar loss.
    """
    # Normalize each selector vector to unit length
    w = selection_weights
    w_norm = F.normalize(w, p=2, dim=-1, eps=self.eps)  # [C, T]

    num_channels = w_norm.shape[0]
    if num_channels < 2:
        # Nothing to compare - no repulsion needed
        return {"loss": torch.zeros((), device=w_norm.device, dtype=w_norm.dtype)}

    # Compute all pairwise cosine similarities using matrix multiplication (optimized)
    similarity_matrix = w_norm @ w_norm.T  # [C, C] matrix of cosine similarities

    # Mean over the C * (C - 1) / 2 pairs i < j. A pair with cosine 0 counts as 0, so a
    # one-hot selection of different bands (a hard selection at VAL) gives 0, not NaN.
    # Dividing before summing keeps the running total at most 1, so float16 cannot overflow.
    upper_tri = torch.triu(similarity_matrix, diagonal=1)
    mean_cos = (upper_tri / (num_channels * (num_channels - 1) / 2)).sum()

    # Minimize mean cosine similarity (repulsion)
    loss = self.weight * mean_cos
    return {"loss": loss}
```

`ForegroundContrastLoss`losscuvis_ai.node.lossesMaximize visual separation between foreground and background mean colors.difftorchtrain

#### ForegroundContrastLoss

```python
ForegroundContrastLoss(
    weight=1.0,
    compactness_weight=0.0,
    anchor_weight=0.0,
    eps=1e-06,
    color_space="rgb",
    assume_srgb=True,
    **kwargs,
)
```

Bases: `LossNode`

Maximize visual separation between foreground and background mean colors.

Loss per image::

```text
-||mean_fg - mean_bg||_2

+ compactness_weight * Var_fg
+ anchor_weight * (||mean_fg - mean_img||^2 + ||mean_bg - mean_img||^2)
```

Parameters:

| Name                 | Type                             | Description                                                                                                                           | Default |
| -------------------- | -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `weight`             | `float`                          | Overall weight for this loss component (default: 1.0).                                                                                | `1.0`   |
| `compactness_weight` | `float`                          | Weight for foreground variance penalty (default: 0.0, disabled).                                                                      | `0.0`   |
| `anchor_weight`      | `float`                          | Anti-gaming penalty that keeps fg/bg means near the image mean, discouraging extreme color pushes (default: 0.0, disabled).           | `0.0`   |
| `eps`                | `float`                          | Small constant for numerical stability in sqrt (default: 1e-6).                                                                       | `1e-06` |
| `color_space`        | ``` ``"rgb"`` or ``"oklab"`` ``` | Color space in which to compute the fg/bg distance (default: "rgb").                                                                  | `'rgb'` |
| `assume_srgb`        | `bool`                           | When color_space="oklab", whether to apply inverse sRGB gamma before OKLab conversion. Ignored when color_space="rgb". Default: True. | `True`  |

Notes

- When `color_space="oklab"`, the OKLab conversion expects linear RGB in [0, 1]. If the upstream RGB has no sRGB gamma curve applied (e.g. output of `LearnableChannelMixer` with `normalize_output=True`), set `assume_srgb=False`.
- Vectorized over batch.
- Fallback loss uses `0.0 * rgb.sum()` so it remains connected to the model graph.

Source code in `cuvis_ai/node/losses.py`

```python
def __init__(
    self,
    weight: float = 1.0,
    compactness_weight: float = 0.0,
    anchor_weight: float = 0.0,
    eps: float = 1e-6,
    color_space: str = "rgb",
    assume_srgb: bool = True,
    **kwargs,
) -> None:
    eps = require_eps(eps)
    self.weight = float(weight)
    self.compactness_weight = float(compactness_weight)
    self.anchor_weight = float(anchor_weight)
    self.eps = float(eps)
    self.color_space = str(color_space)
    self.assume_srgb = bool(assume_srgb)

    if self.color_space not in ("rgb", "oklab"):
        raise ValueError(f"color_space must be 'rgb' or 'oklab', got '{self.color_space}'")

    super().__init__(
        weight=self.weight,
        compactness_weight=self.compactness_weight,
        anchor_weight=self.anchor_weight,
        eps=self.eps,
        color_space=self.color_space,
        assume_srgb=self.assume_srgb,
        **kwargs,
    )
```

##### forward

```python
forward(rgb, mask, **_)
```

Compute foreground/background contrast loss.

Parameters:

| Name   | Type     | Description                                                           | Default    |
| ------ | -------- | --------------------------------------------------------------------- | ---------- |
| `rgb`  | `Tensor` | RGB image tensor of shape [B, H, W, 3].                               | *required* |
| `mask` | `Tensor` | Segmentation mask of shape [B, H, W] where values > 0 are foreground. | *required* |

Returns:

| Type                | Description                                                     |
| ------------------- | --------------------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with a single key "loss" containing the scalar loss. |

Source code in `cuvis_ai/node/losses.py`

```python
def forward(self, rgb: Tensor, mask: Tensor, **_: Any) -> dict[str, Tensor]:
    """Compute foreground/background contrast loss.

    Parameters
    ----------
    rgb : Tensor
        RGB image tensor of shape [B, H, W, 3].
    mask : Tensor
        Segmentation mask of shape [B, H, W] where values > 0 are foreground.

    Returns
    -------
    dict[str, Tensor]
        Dictionary with a single key ``"loss"`` containing the scalar loss.
    """
    # Optionally convert to OKLab perceptual space
    if self.color_space == "oklab":
        from cuvis_ai.utils.color_spaces import rgb_to_oklab

        pixels = rgb_to_oklab(rgb.to(torch.float32), assume_srgb=self.assume_srgb)
    else:
        pixels = rgb.to(torch.float32)  # [B, H, W, 3]

    fg = (mask > 0).unsqueeze(-1).to(dtype=pixels.dtype)  # [B, H, W, 1]
    bg = 1.0 - fg

    fg_count = fg.sum(dim=(1, 2))  # [B, 1]
    bg_count = bg.sum(dim=(1, 2))  # [B, 1]
    valid = (fg_count.squeeze(-1) > 0) & (bg_count.squeeze(-1) > 0)  # [B]

    # Passthrough fallback (connected to model graph)
    if not valid.any():
        logger.warning(
            f"ForegroundContrastLoss: all frames skipped — "
            f"mask shape={list(mask.shape)}, dtype={mask.dtype}, "
            f"fg_pixels={(mask > 0).sum().item()}, "
            f"min={mask.min().item()}, max={mask.max().item()}"
        )
        return {"loss": 0.0 * rgb.sum()}

    # Masked means (vectorized)
    fg_sum = (pixels * fg).sum(dim=(1, 2))  # [B, 3]
    bg_sum = (pixels * bg).sum(dim=(1, 2))  # [B, 3]
    fg_mean = fg_sum / fg_count.clamp_min(1.0)  # [B, 3]
    bg_mean = bg_sum / bg_count.clamp_min(1.0)  # [B, 3]

    diff = fg_mean - bg_mean
    dist = torch.sqrt((diff * diff).sum(dim=-1) + self.eps)  # [B]
    frame_loss = -dist

    # Compactness (foreground variance): Var = E[x^2] - (E[x])^2
    if self.compactness_weight > 0.0:
        fg_sq_sum = ((pixels * pixels) * fg).sum(dim=(1, 2))  # [B, 3]
        ex2 = fg_sq_sum / fg_count.clamp_min(1.0)  # [B, 3]
        var = (ex2 - fg_mean * fg_mean).clamp_min(0.0).mean(dim=-1)  # [B]
        frame_loss = frame_loss + self.compactness_weight * var

    # Anti-gaming anchor: keep fg/bg means near the image mean
    if self.anchor_weight > 0.0:
        img_mean = pixels.mean(dim=(1, 2))  # [B, 3]
        anchor_pen = (fg_mean - img_mean).pow(2).mean(dim=-1) + (bg_mean - img_mean).pow(
            2
        ).mean(dim=-1)  # [B]
        frame_loss = frame_loss + self.anchor_weight * anchor_pen

    loss = self.weight * frame_loss[valid].mean()
    return {"loss": loss}
```

`IoULoss`losscuvis_ai.node.lossesDifferentiable IoU (Intersection over Union) loss.diffonnxsegtorchtrain

#### IoULoss

```python
IoULoss(
    weight=1.0,
    smooth=1e-06,
    normalize_method="sigmoid",
    **kwargs,
)
```

Bases: `LossNode`

Differentiable IoU (Intersection over Union) loss.

Computes: 1 - (|A ∩ B| + smooth) / (|A U B| + smooth) Works directly on continuous scores (not binary decisions), preserving gradients.

The scores are normalized to [0, 1] range using sigmoid or clamp before computing IoU, ensuring differentiability.

Parameters:

| Name               | Type                             | Description                                                                                                                                                                                                                                                                           | Default     |
| ------------------ | -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------- |
| `weight`           | `float`                          | Overall weight for this loss component (default: 1.0)                                                                                                                                                                                                                                 | `1.0`       |
| `smooth`           | `float`                          | Small constant for numerical stability (default: 1e-6)                                                                                                                                                                                                                                | `1e-06`     |
| `normalize_method` | `('sigmoid', 'clamp', 'minmax')` | Method to normalize predictions to [0, 1] range (default: "sigmoid") "sigmoid": Apply sigmoid activation (good for unbounded scores) "clamp": Clamp to [0, 1] (good for scores already in reasonable range) "minmax": Min-max normalization per batch (good for varying score ranges) | `"sigmoid"` |

Examples:

```pycon
>>> iou_loss = IoULoss(weight=1.0, smooth=1e-6)
>>> # Use with anomaly scores directly (no thresholding needed)
>>> loss = iou_loss.forward(predictions=anomaly_scores, targets=ground_truth_mask)
```

Source code in `cuvis_ai/node/losses.py`

```python
def __init__(
    self,
    weight: float = 1.0,
    smooth: float = 1e-6,
    normalize_method: str = "sigmoid",
    **kwargs,
) -> None:
    self.weight = weight
    self.smooth = smooth
    self.normalize_method = normalize_method

    if normalize_method not in ["sigmoid", "clamp", "minmax"]:
        raise ValueError(
            f"normalize_method must be one of ['sigmoid', 'clamp', 'minmax'], got {normalize_method}"
        )

    super().__init__(
        weight=weight,
        smooth=smooth,
        normalize_method=normalize_method,
        **kwargs,
    )
```

##### forward

```python
forward(predictions, targets, **_)
```

Compute differentiable IoU loss.

Parameters:

| Name          | Type     | Description                                             | Default    |
| ------------- | -------- | ------------------------------------------------------- | ---------- |
| `predictions` | `Tensor` | Predicted anomaly scores [B, H, W, 1] (any real values) | *required* |
| `targets`     | `Tensor` | Ground truth binary masks [B, H, W, 1]                  | *required* |

Returns:

| Type                | Description                                           |
| ------------------- | ----------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "loss" key containing scalar IoU loss |

Source code in `cuvis_ai/node/losses.py`

```python
def forward(self, predictions: Tensor, targets: Tensor, **_: Any) -> dict[str, Tensor]:
    """Compute differentiable IoU loss.

    Parameters
    ----------
    predictions : Tensor
        Predicted anomaly scores [B, H, W, 1] (any real values)
    targets : Tensor
        Ground truth binary masks [B, H, W, 1]

    Returns
    -------
    dict[str, Tensor]
        Dictionary with "loss" key containing scalar IoU loss
    """
    # Normalize predictions to [0, 1] range based on method
    if self.normalize_method == "sigmoid":
        # Sigmoid: good for unbounded scores (e.g., logits)
        pred = torch.sigmoid(predictions)
    elif self.normalize_method == "clamp":
        # Clamp: good for scores already in reasonable range
        pred = torch.clamp(predictions, 0.0, 1.0)
    elif self.normalize_method == "minmax":
        # Min-max normalization per batch
        pred_min = predictions.min()
        pred_max = predictions.max()
        if pred_max > pred_min:
            pred = (predictions - pred_min) / (pred_max - pred_min + self.smooth)
        else:
            pred = torch.ones_like(predictions) * 0.5
    else:
        raise ValueError(f"Unknown normalize_method: {self.normalize_method}")

    # Convert targets to float
    target = targets.float()

    # Flatten for computation
    pred_flat = pred.view(-1)  # [B*H*W]
    target_flat = target.view(-1)  # [B*H*W]

    # Compute IoU: intersection / union
    # intersection = |A ∩ B| = sum(pred * target)
    # union = |A ∪ B| = sum(pred) + sum(target) - intersection
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection

    # IoU coefficient
    iou = (intersection + self.smooth) / (union + self.smooth)

    # IoU loss: 1 - IoU (minimize loss = maximize IoU)
    loss = 1.0 - iou

    return {"loss": self.weight * loss}
```

`MSEReconstructionLoss`losscuvis_ai.node.lossesMean squared error reconstruction loss.diffonnxrecontorchtrain

#### MSEReconstructionLoss

```python
MSEReconstructionLoss(
    weight=1.0, reduction="mean", **kwargs
)
```

Bases: `LossNode`

Mean squared error reconstruction loss.

Computes MSE between reconstruction and target. Useful for autoencoder-style architectures.

Parameters:

| Name        | Type    | Description                                                  | Default  |
| ----------- | ------- | ------------------------------------------------------------ | -------- |
| `weight`    | `float` | Weight for this loss component (default: 1.0)                | `1.0`    |
| `reduction` | `str`   | Reduction method: 'mean', 'sum', or 'none' (default: 'mean') | `'mean'` |

Source code in `cuvis_ai/node/losses.py`

```python
def __init__(self, weight: float = 1.0, reduction: str = "mean", **kwargs) -> None:
    _require_reduction(reduction)
    self.weight = weight
    self.reduction = reduction
    super().__init__(
        weight=weight,
        reduction=reduction,
        **kwargs,
    )
    self.loss_fn = nn.MSELoss(reduction=reduction)
```

##### forward

```python
forward(reconstruction, target, **_)
```

Compute MSE reconstruction loss.

Parameters:

| Name             | Type     | Description                                                                   | Default    |
| ---------------- | -------- | ----------------------------------------------------------------------------- | ---------- |
| `reconstruction` | `Tensor` | Reconstructed data                                                            | *required* |
| `target`         | `Tensor` | Target for reconstruction                                                     | *required* |
| `**_`            | `Any`    | Additional arguments (e.g., context) - ignored but accepted for compatibility | `{}`       |

Returns:

| Type                | Description                                       |
| ------------------- | ------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "loss" key containing scalar loss |

Source code in `cuvis_ai/node/losses.py`

```python
def forward(self, reconstruction: Tensor, target: Tensor, **_: Any) -> dict[str, Tensor]:
    """Compute MSE reconstruction loss.

    Parameters
    ----------
    reconstruction : Tensor
        Reconstructed data
    target : Tensor
        Target for reconstruction
    **_ : Any
        Additional arguments (e.g., context) - ignored but accepted for compatibility

    Returns
    -------
    dict[str, Tensor]
        Dictionary with "loss" key containing scalar loss
    """
    # Ensure consistent shapes
    if target.shape != reconstruction.shape:
        raise ValueError(
            f"Shape mismatch: reconstruction {reconstruction.shape} vs target {target.shape}"
        )

    # Compute loss
    loss = self.loss_fn(reconstruction, target)

    # Apply weight
    return {"loss": self.weight * loss}
```

`OHEMCrossEntropyLoss`losscuvis_ai.node.lossesCross-entropy with online hard-example mining (OHEM) on the background.diffsegtorchtrain

#### OHEMCrossEntropyLoss

```python
OHEMCrossEntropyLoss(
    weight=1.0,
    ratio=3.0,
    min_kept=4096,
    ignore_index=VOID_LABEL_DEFAULT,
    **kwargs,
)
```

Bases: `LossNode`

Cross-entropy with online hard-example mining (OHEM) on the background.

Keeps every foreground pixel (class index `> 0`) plus the hardest background pixels, the top `k = min(max(ratio * max(n_fg, 1), min_kept), n_bg)` by per-pixel loss, rounded down, and averages the cross-entropy over that kept set only. The model then has to learn the background pixels it still fires on, instead of letting the large majority of easy background pixels average the signal away. A batch without foreground still mines the hardest `max(ratio, min_kept)` background pixels. When nothing can be kept, the loss is the mean over the pixels that are not void, and 0 when every pixel is void.

On two-class logits every target id above 1 folds into 1, so a COCO category-id mask trains as background against any object. Any other id that is no class of the logits and not `ignore_index` (a negative id, or on more than two classes an id of K or more) raises `ValueError`. Not exportable: the kept set depends on the targets, so `forward` indexes with boolean masks and picks `k` from a count. A loss runs in training and evaluation only, outside any exported span.

Parameters:

| Name           | Type    | Description                                                                                                                                                                                                                                                                                                                                                                                                | Default              |
| -------------- | ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------- |
| `weight`       | `float` | Scalar multiplier applied to the loss, for combining several losses (default: 1.0)                                                                                                                                                                                                                                                                                                                         | `1.0`                |
| `ratio`        | `float` | Number of hard background pixels kept per foreground pixel (default: 3.0)                                                                                                                                                                                                                                                                                                                                  | `3.0`                |
| `min_kept`     | `int`   | Lower bound on the number of background pixels kept, so batches with few or no foreground pixels still give a gradient (default: 4096)                                                                                                                                                                                                                                                                     | `4096`               |
| `ignore_index` | `int`   | Target value of void pixels, which stay out of the loss, out of the foreground and background split and out of the kept set (default: -100, PyTorch's default). Set it to the void label, such as 255: on two-class logits any other id above 1 trains as foreground. On two-class logits 0 or 1 removes a class: with 0 every background pixel is void, with 1 every object id folds into the void label. | `VOID_LABEL_DEFAULT` |

Examples:

```pycon
>>> ohem = OHEMCrossEntropyLoss(ratio=3.0, min_kept=4096, ignore_index=255)
>>> loss = ohem.forward(logits=logits_bhwk, targets=mask_bhw)["loss"]
```

Source code in `cuvis_ai/node/losses.py`

```python
def __init__(
    self,
    weight: float = 1.0,
    ratio: float = 3.0,
    min_kept: int = 4096,
    ignore_index: int = VOID_LABEL_DEFAULT,
    **kwargs,
) -> None:
    self.weight = float(weight)
    self.ratio = require_finite("ratio", ratio)
    self.min_kept = require_int("min_kept", min_kept, 0)
    self.ignore_index = require_ignore_index(ignore_index)
    super().__init__(
        weight=self.weight,
        ratio=self.ratio,
        min_kept=self.min_kept,
        ignore_index=self.ignore_index,
        **kwargs,
    )
```

##### forward

```python
forward(logits, targets, **_)
```

Compute the weighted OHEM cross-entropy from BHWC logits and a mask.

Parameters:

| Name      | Type     | Description                                                                   | Default    |
| --------- | -------- | ----------------------------------------------------------------------------- | ---------- |
| `logits`  | `Tensor` | Per-pixel class logits [B, H, W, K]                                           | *required* |
| `targets` | `Tensor` | Integer class-index mask [B, H, W] (a trailing singleton channel is squeezed) | *required* |

Returns:

| Type                | Description                                                         |
| ------------------- | ------------------------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "loss" key containing the scalar OHEM cross-entropy |

Raises:

| Type         | Description                                                                                                                                                |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ValueError` | When the logits have one channel, or a target id other than ignore_index is no class of the logits: a negative id, or on K > 2 classes an id of K or more. |

Source code in `cuvis_ai/node/losses.py`

```python
def forward(self, logits: Tensor, targets: Tensor, **_: Any) -> dict[str, Tensor]:
    """Compute the weighted OHEM cross-entropy from BHWC logits and a mask.

    Parameters
    ----------
    logits : Tensor
        Per-pixel class logits [B, H, W, K]
    targets : Tensor
        Integer class-index mask [B, H, W] (a trailing singleton channel
        is squeezed)

    Returns
    -------
    dict[str, Tensor]
        Dictionary with "loss" key containing the scalar OHEM cross-entropy

    Raises
    ------
    ValueError
        When the logits have one channel, or a target id other than ``ignore_index`` is
        no class of the logits: a negative id, or on K > 2 classes an id of K or more.
    """
    if logits.shape[-1] == 1:
        raise ValueError(
            "OHEMCrossEntropyLoss needs multiclass logits [B, H, W, K>=2]; softmax over a "
            "single logit is constant, so the loss would always be zero. Use DiceLoss or "
            "AnomalyBCEWithLogits for single-logit binary heads."
        )
    logits_bchw, targets_bhw = _to_bchw_targets(logits, targets)
    folds = logits_bchw.shape[1] == 2
    void = void_mask(
        self.name,
        targets_bhw,
        self.ignore_index,
        num_classes=None if folds else logits_bchw.shape[1],
    )
    if folds:
        targets_bhw = _fold_targets(targets_bhw, self.ignore_index)
    per_pixel = F.cross_entropy(
        logits_bchw, targets_bhw, reduction="none", ignore_index=self.ignore_index
    )
    # Void pixels stay out of both sets: their per-pixel loss is 0 and would dilute the
    # kept set whenever k is clamped to the pool size (small crops).
    valid = ~void
    fg = (targets_bhw > 0) & valid
    fg_losses = per_pixel[fg]
    bg_losses = per_pixel[(~fg) & valid]
    # Clamped as a float, so a large finite ratio whose product overflows to inf keeps the
    # whole background instead of failing in int().
    k = int(min(max(self.ratio * max(fg_losses.numel(), 1), self.min_kept), bg_losses.numel()))
    kept = torch.cat([fg_losses, torch.topk(bg_losses, k).values])
    if kept.numel():
        loss = kept.mean()
    elif bool(valid.any()):
        loss = per_pixel[valid].mean()
    else:  # every pixel is void: their losses are 0, so the sum is a zero with a graph
        loss = per_pixel.sum()
    return {"loss": self.weight * loss}
```

`RFDETRCriterionLoss`rfdetr_train[↗](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr "Open plugin repo")losscuvis_ai_rfdetr.node.rfdetr_lossWraps RF-DETR's `SetCriterion` (Hungarian matcher + weighted DETR losses: cls / bbox / giou, plus mask CE / Dice for segmentation variants) as a cuvis-ai loss node.detdifftorchtrain

Wraps RF-DETR's `SetCriterion` (Hungarian matcher + weighted DETR losses: cls / bbox / giou, plus mask CE / Dice for segmentation variants) as a cuvis-ai loss node.

Inputs

| Port               | Dtype | Shape | Description                                    |
| ------------------ | ----- | ----- | ---------------------------------------------- |
| `outputs`          | `any` | `any` | Raw RF-DETR outputs dict from RFDETRTrainable. |
| `targets`          | `any` | `any` | DETR targets list from RFDETRTrainable.        |
| `context` optional | `any` | `any` |                                                |

Outputs

| Port   | Dtype     | Shape | Description                |
| ------ | --------- | ----- | -------------------------- |
| `loss` | `float32` | `any` | Scalar weighted DETR loss. |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr/tree/v0.7.0)

`WeightedCrossEntropyLoss`cuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")losscuvis_ai_inspecscrap.node.lossesClass-weighted multi-class cross-entropy over flattened logits + integer targets.classdifftorchtrain

Class-weighted multi-class cross-entropy over flattened logits + integer targets.

Inputs

| Port                     | Dtype     | Shape      | Description                                                                                                                               |
| ------------------------ | --------- | ---------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `logits`                 | `float32` | `[-1, -1]` | Class logits [N, num_classes] (leading dims flattened to N)                                                                               |
| `targets`                | `int64`   | `[-1]`     | Integer class targets [N]; ignore_index entries are dropped                                                                               |
| `class_weights` optional | `float32` | `[-1]`     | Optional per-class weights [num_classes]; when connected they override the constructor weights (e.g. fed by InverseFrequencyClassWeights) |

Outputs

| Port   | Dtype     | Shape | Description             |
| ------ | --------- | ----- | ----------------------- |
| `loss` | `float32` | `any` | Scalar weighted CE loss |

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`AnomalyAUROCMetrics`dinomaly[↗](https://github.com/cubert-hyperspectral/cuvis-ai-dinomaly "Open plugin repo")metriccuvis_ai_dinomaly.node.auroc_metricsStreaming pixel/image AUROC via torchmetrics (val/test only).anomeval

Streaming pixel/image AUROC via torchmetrics (val/test only).

Inputs

| Port            | Dtype     | Shape             | Description                           |
| --------------- | --------- | ----------------- | ------------------------------------- |
| `scores`        | `float32` | `[-1, -1, -1, 1]` | Raw anomaly map [B, H, W, 1]          |
| `targets`       | `bool`    | `[-1, -1, -1, 1]` | Ground-truth pixel masks [B, H, W, 1] |
| `anomaly_score` | `float32` | `[-1]`            | Per-image anomaly score [B]           |

Outputs

| Port      | Dtype | Shape | Description                            |
| --------- | ----- | ----- | -------------------------------------- |
| `metrics` | `any` | `any` | List of Metric objects (running AUROC) |

[View plugin repo (v0.10.0)](https://github.com/cubert-hyperspectral/cuvis-ai-dinomaly/tree/v0.10.0)

`AnomalyDetectionMetrics`metriccuvis_ai.node.metricsCompute anomaly detection metrics (precision, recall, F1, etc.).anomeval

#### AnomalyDetectionMetrics

```python
AnomalyDetectionMetrics(
    ap_thresholds=200, pixel_stride=1, **kwargs
)
```

Bases: `Node`

Compute anomaly detection metrics (precision, recall, F1, etc.).

Uses torchmetrics for GPU-optimized, robust metric computation. Expects binary decisions and targets to be binary masks. Executes only during validation and test stages.

`precision`, `recall`, `f1_score` and `iou` are dataset-level pixel metrics: stateful torchmetrics objects that accumulate with `update()` over every batch of the split and are reduced once with a single `compute()`, reset only at the `(stage, epoch)` boundary. The value on the `metrics` port each batch is therefore a *running* value over the batches seen so far in the current epoch, not that batch's own value; the last batch of the epoch carries the true epoch-level number. This matches `average_precision`, which was already pooled the same way.

`image_precision`, `image_recall` and `image_f1` are frame-level: a frame counts as predicted anomalous when any of its decision pixels is true, and as anomalous when any of its target pixels is true, pooled the same way over every frame of the epoch. They are computed on the full-resolution `decisions`/`targets` before `pixel_stride` subsampling runs, so a small anomaly that falls between the retained pixels still marks its frame anomalous.

`decisions` is optional: without it (an uncalibrated decider upstream, outside inference) only `average_precision` is emitted, from `logits` alone, and the node does not fail.

`pixel_stride` subsamples the pixel grid on H and W before the pixel-level metrics see it, so a full-frame validation step no longer allocates flattened copies of every pixel. It changes only how many pixels those metrics score, never the `scores` grid a decider, overlay or heatmap reads, and never the frame-level image\_\* reduction above.

Source code in `cuvis_ai/node/metrics.py`

```python
def __init__(self, ap_thresholds: int = 200, pixel_stride: int = 1, **kwargs) -> None:
    if isinstance(pixel_stride, bool) or not isinstance(pixel_stride, int):
        raise ValueError(f"pixel_stride must be an int >= 1, got {type(pixel_stride).__name__}")
    if pixel_stride < 1:
        raise ValueError(f"pixel_stride must be an int >= 1, got {pixel_stride}")
    # torchmetrics asks for more than one threshold, in a check validate_args=False
    # switches off below: without any, a perfect ranking scored -0.0. A float is no count
    # either, a whole one such as 3.0 included.
    if isinstance(ap_thresholds, (int, float)) and (
        isinstance(ap_thresholds, (bool, float)) or ap_thresholds < 2
    ):
        raise ValueError(f"ap_thresholds must be an int >= 2, got {ap_thresholds!r}")

    self.ap_thresholds = ap_thresholds
    self.pixel_stride = pixel_stride
    super().__init__(ap_thresholds=ap_thresholds, pixel_stride=pixel_stride, **kwargs)

    # Every metric below keeps O(1) running confmat state (full_state_update=False
    # on the pixel ones) except BinaryAveragePrecision, which uses histogram-based
    # AP (thresholds=N) for O(N) state instead of O(n_pixels). All of them accumulate
    # via update() across batches within a (stage, epoch) and reset only at the
    # boundary, so the value emitted each batch is a *running* value across batches
    # seen so far in the current epoch — the last batch's value is the true
    # epoch-level number. validate_args=False skips torchmetrics' per-call input
    # check, which sorts the whole input to prove it is binary, pure overhead for
    # ports the pipeline already types as bool/float32.
    self.precision_metric = BinaryPrecision(validate_args=False)
    self.recall_metric = BinaryRecall(validate_args=False)
    self.f1_metric = BinaryF1Score(validate_args=False)
    self.iou_metric = BinaryJaccardIndex(validate_args=False)
    self.average_precision_metric = BinaryAveragePrecision(
        thresholds=ap_thresholds, validate_args=False
    )
    self.image_precision_metric = BinaryPrecision(validate_args=False)
    self.image_recall_metric = BinaryRecall(validate_args=False)
    self.image_f1_metric = BinaryF1Score(validate_args=False)
    self._ap_last_key: tuple[ExecutionStage, int] | None = None
    self._pixel_last_key: tuple[ExecutionStage, int] | None = None
    self._image_last_key: tuple[ExecutionStage, int] | None = None
    self._stride_warn_state: dict[str, bool] = {}
```

##### forward

```python
forward(targets, context, decisions=None, logits=None)
```

Compute anomaly detection metrics using torchmetrics.

With `pixel_stride` above 1 the pixel-level grids are subsampled to every s-th row and column first, so those metrics are computed on that subsample; the frame-level `image_*` metrics always see the full-resolution tensors.

The two optional ports default to `None` because the pipeline passes no argument at all for an optional port nothing feeds.

Parameters:

| Name        | Type      | Description                                    | Default                                                                                                                                                                      |
| ----------- | --------- | ---------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `targets`   | `Tensor`  | Ground truth binary masks [B, H, W, 1]         | *required*                                                                                                                                                                   |
| `context`   | `Context` | Execution context with stage, epoch, batch_idx | *required*                                                                                                                                                                   |
| `decisions` | \`Tensor  | None\`                                         | Binary anomaly decisions [B, H, W, 1]; absent while an uncalibrated decider upstream withholds them, in which case only average_precision (when logits is given) is emitted. |
| `logits`    | \`Tensor  | None\`                                         | Optional anomaly logits/probabilities for average_precision.                                                                                                                 |

Returns:

| Type             | Description                                                     |
| ---------------- | --------------------------------------------------------------- |
| `dict[str, Any]` | Dictionary with "metrics" key containing list of Metric objects |

Source code in `cuvis_ai/node/metrics.py`

```python
def forward(
    self,
    targets: Tensor,
    context: Context,
    decisions: Tensor | None = None,
    logits: Tensor | None = None,
) -> dict[str, Any]:
    """Compute anomaly detection metrics using torchmetrics.

    With ``pixel_stride`` above 1 the pixel-level grids are subsampled to every
    s-th row and column first, so those metrics are computed on that subsample; the
    frame-level ``image_*`` metrics always see the full-resolution tensors.

    The two optional ports default to ``None`` because the pipeline passes no
    argument at all for an optional port nothing feeds.

    Parameters
    ----------
    targets : Tensor
        Ground truth binary masks [B, H, W, 1]
    context : Context
        Execution context with stage, epoch, batch_idx
    decisions : Tensor | None
        Binary anomaly decisions [B, H, W, 1]; absent while an uncalibrated
        decider upstream withholds them, in which case only ``average_precision``
        (when ``logits`` is given) is emitted.
    logits : Tensor | None
        Optional anomaly logits/probabilities for ``average_precision``.

    Returns
    -------
    dict[str, Any]
        Dictionary with "metrics" key containing list of Metric objects
    """
    values: dict[str, float] = {}
    epoch_key = (context.stage, context.epoch)

    if decisions is not None:
        # Frame-level reduction first, on the full-resolution masks: a stride
        # subsample must never decide whether a frame counts as anomalous.
        frame_pred = decisions.flatten(1).any(dim=1).to(torch.int64)
        frame_gt = targets.flatten(1).any(dim=1).to(torch.int64)
        if self._image_last_key != epoch_key:
            self.image_precision_metric.reset()
            self.image_recall_metric.reset()
            self.image_f1_metric.reset()
            self._image_last_key = epoch_key
        values["image_precision"] = self.image_precision_metric(frame_pred, frame_gt).item()
        values["image_recall"] = self.image_recall_metric(frame_pred, frame_gt).item()
        values["image_f1"] = self.image_f1_metric(frame_pred, frame_gt).item()

        # Ensure consistent shapes and flatten spatial dimensions
        pixel_decisions = decisions.squeeze(-1)  # [B, H, W]
        pixel_targets = targets.squeeze(-1)  # [B, H, W]

        # Subsample the pixel grid before anything is flattened: every copy below
        # (and the AP sigmoid) then costs ceil(H/s)*ceil(W/s) per frame instead of H*W.
        full_elements = pixel_decisions.numel()
        pixel_decisions = subsample_hw(pixel_decisions, self.pixel_stride)
        pixel_targets = subsample_hw(pixel_targets, self.pixel_stride)
        warn_below_vectorized_cutoff(
            self.name, pixel_decisions.numel(), full_elements, self._stride_warn_state
        )

        # Flatten to [N] where N = B*ceil(H/s)*ceil(W/s) for torchmetrics
        preds_flat = pixel_decisions.flatten()
        targets_flat = pixel_targets.flatten()

        if self._pixel_last_key != epoch_key:
            self.precision_metric.reset()
            self.recall_metric.reset()
            self.f1_metric.reset()
            self.iou_metric.reset()
            self._pixel_last_key = epoch_key

        values["precision"] = self.precision_metric(preds_flat, targets_flat).item()
        values["recall"] = self.recall_metric(preds_flat, targets_flat).item()
        values["f1_score"] = self.f1_metric(preds_flat, targets_flat).item()
        values["iou"] = self.iou_metric(preds_flat, targets_flat).item()
    else:
        targets_flat = subsample_hw(targets.squeeze(-1), self.pixel_stride).flatten()

    if logits is not None:
        raw_scores = subsample_hw(logits.squeeze(-1), self.pixel_stride).flatten().float()
        probs_for_ap = torch.sigmoid(raw_scores)

        if self._ap_last_key != epoch_key:
            self.average_precision_metric.reset()
            self._ap_last_key = epoch_key

        self.average_precision_metric.update(probs_for_ap, targets_flat)
        values["average_precision"] = self.average_precision_metric.compute().item()

    metrics = [
        Metric(
            name=name,
            value=value,
            stage=context.stage,
            epoch=context.epoch,
            batch_idx=context.batch_idx,
        )
        for name, value in values.items()
    ]

    return {"metrics": metrics}
```

##### pooled_metrics

```python
pooled_metrics()
```

Live torchmetrics objects for the epoch-pooled metrics, keyed by name.

Every metric named in :data:`POOLED_METRIC_NAMES` accumulates across the epoch (reset only at the `(stage, epoch)` boundary), so the trainer logs each live object with `on_epoch=True` and Lightning computes a single pooled value and resets it at epoch end, exact and batch-size-invariant. A metric is present only once it has seen at least one batch: the pixel and frame-level ones once a batch with `decisions` has been seen, `average_precision` once a batch with `logits` has been seen. Returns an empty mapping until then, so nothing is logged for a run that never produced the matching input.

Source code in `cuvis_ai/node/metrics.py`

```python
def pooled_metrics(self) -> dict[str, TorchMetric]:
    """Live torchmetrics objects for the epoch-pooled metrics, keyed by name.

    Every metric named in :data:`POOLED_METRIC_NAMES` accumulates across the epoch
    (reset only at the ``(stage, epoch)`` boundary), so the trainer logs each live
    object with ``on_epoch=True`` and Lightning computes a single pooled value and
    resets it at epoch end, exact and batch-size-invariant. A metric is present
    only once it has seen at least one batch: the pixel and frame-level ones once a
    batch with ``decisions`` has been seen, ``average_precision`` once a batch with
    ``logits`` has been seen. Returns an empty mapping until then, so nothing is
    logged for a run that never produced the matching input.
    """
    pooled: dict[str, TorchMetric] = {}
    if self._pixel_last_key is not None:
        pooled["precision"] = self.precision_metric
        pooled["recall"] = self.recall_metric
        pooled["f1_score"] = self.f1_metric
        pooled["iou"] = self.iou_metric
    if self._image_last_key is not None:
        pooled["image_precision"] = self.image_precision_metric
        pooled["image_recall"] = self.image_recall_metric
        pooled["image_f1"] = self.image_f1_metric
    if self._ap_last_key is not None:
        pooled["average_precision"] = self.average_precision_metric
    return pooled
```

`AnomalyPixelStatisticsMetric`metriccuvis_ai.node.metricsCompute anomaly pixel statistics from binary decisions.anomeval

#### AnomalyPixelStatisticsMetric

```python
AnomalyPixelStatisticsMetric(**kwargs)
```

Bases: `Node`

Compute anomaly pixel statistics from binary decisions.

Calculates total pixels, anomalous pixels count, and anomaly percentage. Useful for monitoring the proportion of detected anomalies in batches. Executes only during validation and test stages. `decisions` is optional: an uncalibrated decider upstream emits none outside inference, and this node then emits no metrics at all rather than failing.

Source code in `cuvis_ai/node/metrics.py`

```python
def __init__(self, **kwargs) -> None:
    super().__init__(**kwargs)
```

##### forward

```python
forward(context, decisions=None)
```

Compute anomaly pixel statistics.

Parameters:

| Name        | Type      | Description                                    | Default                                                                                                                                  |
| ----------- | --------- | ---------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `context`   | `Context` | Execution context with stage, epoch, batch_idx | *required*                                                                                                                               |
| `decisions` | \`Tensor  | None\`                                         | Binary anomaly decisions [B, H, W, 1]; None while an uncalibrated decider upstream withholds them, in which case no metrics are emitted. |

Returns:

| Type             | Description                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------- |
| `dict[str, Any]` | Dictionary with "metrics" key containing list of Metric objects, empty without decisions. |

Source code in `cuvis_ai/node/metrics.py`

```python
def forward(self, context: Context, decisions: Tensor | None = None) -> dict[str, Any]:
    """Compute anomaly pixel statistics.

    Parameters
    ----------
    context : Context
        Execution context with stage, epoch, batch_idx
    decisions : Tensor | None
        Binary anomaly decisions [B, H, W, 1]; ``None`` while an uncalibrated decider
        upstream withholds them, in which case no metrics are emitted.

    Returns
    -------
    dict[str, Any]
        Dictionary with "metrics" key containing list of Metric objects, empty
        without ``decisions``.
    """
    if decisions is None:
        return {"metrics": []}

    # Calculate statistics
    total_pixels = decisions.numel()
    anomalous_pixels = int(decisions.sum().item())
    anomaly_percentage = (anomalous_pixels / total_pixels) * 100 if total_pixels > 0 else 0.0

    values = {
        "anomaly/total_pixels": float(total_pixels),
        "anomaly/anomalous_pixels": float(anomalous_pixels),
        "anomaly/anomaly_percentage": anomaly_percentage,
    }
    metrics = [
        Metric(
            name=name,
            value=value,
            stage=context.stage,
            epoch=context.epoch,
            batch_idx=context.batch_idx,
        )
        for name, value in values.items()
    ]

    return {"metrics": metrics}
```

`CLEARMetricNode`trackeval[↗](https://github.com/cubert-hyperspectral/cuvis-ai-trackeval "Open plugin repo")metriccuvis_ai_trackeval.nodeAccumulate per-frame tracking data and compute CLEAR metrics in finalize().bboxevalnumpytrack

Accumulate per-frame tracking data and compute CLEAR metrics in finalize().

Inputs

| Port                     | Dtype     | Shape        | Description |
| ------------------------ | --------- | ------------ | ----------- |
| `frame_id`               | `int64`   | `[1]`        |             |
| `pred_frame_id` optional | `int64`   | `[1]`        |             |
| `gt_bboxes`              | `float32` | `[1, -1, 4]` |             |
| `gt_track_ids`           | `int64`   | `[1, -1]`    |             |
| `pred_bboxes`            | `float32` | `[1, -1, 4]` |             |
| `pred_track_ids`         | `int64`   | `[1, -1]`    |             |

Outputs

| Port   | Dtype     | Shape | Description     |
| ------ | --------- | ----- | --------------- |
| `mota` | `float32` | `[1]` | MOTA            |
| `motp` | `float32` | `[1]` | MOTP            |
| `fp`   | `int64`   | `[1]` | False positives |
| `fn`   | `int64`   | `[1]` | False negatives |
| `idsw` | `int64`   | `[1]` | ID switches     |

[View plugin repo (v0.1.4)](https://github.com/cubert-hyperspectral/cuvis-ai-trackeval/tree/v0.1.4)

`ComponentOrthogonalityMetric`metriccuvis_ai.node.metricsTrack orthogonality of PCA components during training.dim-redeval

#### ComponentOrthogonalityMetric

```python
ComponentOrthogonalityMetric(**kwargs)
```

Bases: `Node`

Track orthogonality of PCA components during training.

Measures how close the component matrix is to being orthonormal. Executes only during validation and test stages.

Source code in `cuvis_ai/node/metrics.py`

```python
def __init__(self, **kwargs) -> None:
    super().__init__(**kwargs)
```

##### forward

```python
forward(components, context)
```

Compute component orthogonality metrics.

Parameters:

| Name         | Type      | Description                                      | Default    |
| ------------ | --------- | ------------------------------------------------ | ---------- |
| `components` | `Tensor`  | PCA components matrix [n_components, n_features] | *required* |
| `context`    | `Context` | Execution context with stage, epoch, batch_idx   | *required* |

Returns:

| Type             | Description                                                     |
| ---------------- | --------------------------------------------------------------- |
| `dict[str, Any]` | Dictionary with "metrics" key containing list of Metric objects |

Source code in `cuvis_ai/node/metrics.py`

```python
def forward(self, components: Tensor, context: Context) -> dict[str, Any]:
    """Compute component orthogonality metrics.

    Parameters
    ----------
    components : Tensor
        PCA components matrix [n_components, n_features]
    context : Context
        Execution context with stage, epoch, batch_idx

    Returns
    -------
    dict[str, Any]
        Dictionary with "metrics" key containing list of Metric objects
    """
    # Compute gram matrix: W @ W.T
    gram = components @ components.T
    n = components.shape[0]

    # Target: identity matrix
    eye = torch.eye(n, device=components.device, dtype=components.dtype)

    # Frobenius norm of difference
    orth_error = torch.norm(gram - eye, p="fro").item()

    # Average absolute deviation from identity
    avg_off_diagonal = (gram - eye).abs().mean().item()

    # Diagonal elements (should be close to 1)
    diagonal = torch.diagonal(gram)
    diagonal_mean = diagonal.mean().item()
    diagonal_std = diagonal.std().item()

    values = {
        "orthogonality_error": orth_error,
        "avg_off_diagonal": avg_off_diagonal,
        "diagonal_mean": diagonal_mean,
        "diagonal_std": diagonal_std,
    }
    metrics = [
        Metric(
            name=name,
            value=value,
            stage=context.stage,
            epoch=context.epoch,
            batch_idx=context.batch_idx,
        )
        for name, value in values.items()
    ]

    return {"metrics": metrics}
```

`DistinctLabelCount`metriccuvis_ai.node.metricsCount the distinct non-zero labels per frame in an integer label map.evalinfermaskonnx

#### DistinctLabelCount

```python
DistinctLabelCount(**kwargs)
```

Bases: `Node`

Count the distinct non-zero labels per frame in an integer label map.

Reports how many separate segments a label map contains, e.g. how many compartments survived a per-blob majority vote or how many clusters a frame holds. Emits the per-frame count both as a `count` tensor (for pipeline reads / notebook printing) and as `Metric` objects for training-time logging. Declares `ExecutionStage.ALWAYS` (and the `INFERENCE` tag) so it also runs under `Predictor` inference, not only validation / test.

Source code in `cuvis_ai/node/metrics.py`

```python
def __init__(self, **kwargs) -> None:
    super().__init__(**kwargs)
```

##### forward

```python
forward(mask, context)
```

Count distinct non-zero labels in each frame of *mask*.

Parameters:

| Name      | Type      | Description                                     | Default    |
| --------- | --------- | ----------------------------------------------- | ---------- |
| `mask`    | `Tensor`  | Integer label map [B, H, W]; 0 is background.   | *required* |
| `context` | `Context` | Execution context with stage, epoch, batch_idx. | *required* |

Returns:

| Type             | Description                                                                |
| ---------------- | -------------------------------------------------------------------------- |
| `dict[str, Any]` | count [B] int64 and a metrics list with one num_distinct_labels per frame. |

Source code in `cuvis_ai/node/metrics.py`

```python
def forward(self, mask: Tensor, context: Context) -> dict[str, Any]:
    """Count distinct non-zero labels in each frame of *mask*.

    Parameters
    ----------
    mask : Tensor
        Integer label map [B, H, W]; 0 is background.
    context : Context
        Execution context with stage, epoch, batch_idx.

    Returns
    -------
    dict[str, Any]
        ``count`` [B] int64 and a ``metrics`` list with one ``num_distinct_labels`` per frame.
    """
    counts = [int((torch.unique(mask[b]) != 0).sum().item()) for b in range(mask.shape[0])]
    count = torch.tensor(counts, dtype=torch.int64, device=mask.device)
    metrics = [
        Metric(
            name="num_distinct_labels",
            value=float(c),
            stage=context.stage,
            epoch=context.epoch,
            batch_idx=context.batch_idx,
        )
        for c in counts
    ]
    return {"count": count, "metrics": metrics}
```

`ExplainedVarianceMetric`metriccuvis_ai.node.metricsTrack explained variance ratio for PCA components.dim-redeval

#### ExplainedVarianceMetric

```python
ExplainedVarianceMetric(**kwargs)
```

Bases: `Node`

Track explained variance ratio for PCA components.

Executes only during validation and test stages.

Source code in `cuvis_ai/node/metrics.py`

```python
def __init__(self, **kwargs) -> None:
    super().__init__(**kwargs)
```

##### forward

```python
forward(explained_variance_ratio, context)
```

Compute explained variance metrics.

Parameters:

| Name                       | Type      | Description                                    | Default    |
| -------------------------- | --------- | ---------------------------------------------- | ---------- |
| `explained_variance_ratio` | `Tensor`  | Explained variance ratios from PCA node        | *required* |
| `context`                  | `Context` | Execution context with stage, epoch, batch_idx | *required* |

Returns:

| Type             | Description                                                     |
| ---------------- | --------------------------------------------------------------- |
| `dict[str, Any]` | Dictionary with "metrics" key containing list of Metric objects |

Source code in `cuvis_ai/node/metrics.py`

```python
def forward(self, explained_variance_ratio: Tensor, context: Context) -> dict[str, Any]:
    """Compute explained variance metrics.

    Parameters
    ----------
    explained_variance_ratio : Tensor
        Explained variance ratios from PCA node
    context : Context
        Execution context with stage, epoch, batch_idx

    Returns
    -------
    dict[str, Any]
        Dictionary with "metrics" key containing list of Metric objects
    """
    named_values = []

    # Per-component variance
    for i, ratio in enumerate(explained_variance_ratio):
        named_values.append((f"explained_variance_pc{i + 1}", ratio.item()))

    # Total variance explained
    named_values.append(("total_explained_variance", explained_variance_ratio.sum().item()))

    # Cumulative variance
    cumulative = torch.cumsum(explained_variance_ratio, dim=0)
    for i, cum_var in enumerate(cumulative):
        named_values.append((f"cumulative_variance_pc{i + 1}", cum_var.item()))

    metrics = [
        Metric(
            name=name,
            value=value,
            stage=context.stage,
            epoch=context.epoch,
            batch_idx=context.batch_idx,
        )
        for name, value in named_values
    ]

    return {"metrics": metrics}
```

`HOTAMetricNode`trackeval[↗](https://github.com/cubert-hyperspectral/cuvis-ai-trackeval "Open plugin repo")metriccuvis_ai_trackeval.nodeAccumulate per-frame tracking data and compute HOTA in finalize().bboxevalnumpytrack

Accumulate per-frame tracking data and compute HOTA in finalize().

Inputs

| Port                     | Dtype     | Shape        | Description |
| ------------------------ | --------- | ------------ | ----------- |
| `frame_id`               | `int64`   | `[1]`        |             |
| `pred_frame_id` optional | `int64`   | `[1]`        |             |
| `gt_bboxes`              | `float32` | `[1, -1, 4]` |             |
| `gt_track_ids`           | `int64`   | `[1, -1]`    |             |
| `pred_bboxes`            | `float32` | `[1, -1, 4]` |             |
| `pred_track_ids`         | `int64`   | `[1, -1]`    |             |
| `pred_scores` optional   | `float32` | `[1, -1]`    |             |

Outputs

| Port   | Dtype     | Shape | Description |
| ------ | --------- | ----- | ----------- |
| `hota` | `float32` | `[1]` | Mean HOTA   |
| `deta` | `float32` | `[1]` | Mean DetA   |
| `assa` | `float32` | `[1]` | Mean AssA   |
| `loca` | `float32` | `[1]` | Mean LocA   |

[View plugin repo (v0.1.4)](https://github.com/cubert-hyperspectral/cuvis-ai-trackeval/tree/v0.1.4)

`IdentityMetricNode`trackeval[↗](https://github.com/cubert-hyperspectral/cuvis-ai-trackeval "Open plugin repo")metriccuvis_ai_trackeval.nodeAccumulate per-frame tracking data and compute ID metrics in finalize().bboxevalnumpytrack

Accumulate per-frame tracking data and compute ID metrics in finalize().

Inputs

| Port                     | Dtype     | Shape        | Description |
| ------------------------ | --------- | ------------ | ----------- |
| `frame_id`               | `int64`   | `[1]`        |             |
| `pred_frame_id` optional | `int64`   | `[1]`        |             |
| `gt_bboxes`              | `float32` | `[1, -1, 4]` |             |
| `gt_track_ids`           | `int64`   | `[1, -1]`    |             |
| `pred_bboxes`            | `float32` | `[1, -1, 4]` |             |
| `pred_track_ids`         | `int64`   | `[1, -1]`    |             |

Outputs

| Port   | Dtype     | Shape | Description |
| ------ | --------- | ----- | ----------- |
| `idf1` | `float32` | `[1]` | IDF1        |
| `idp`  | `float32` | `[1]` | IDP         |
| `idr`  | `float32` | `[1]` | IDR         |

[View plugin repo (v0.1.4)](https://github.com/cubert-hyperspectral/cuvis-ai-trackeval/tree/v0.1.4)

`MulticlassSegmentationMetrics`cuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")metriccuvis_ai_inspecscrap.node.metricsPixel accuracy + macro precision/recall/F1 + per-class recall from logits or predictions.classeval

Pixel accuracy + macro precision/recall/F1 + per-class recall from logits or predictions.

Inputs

| Port                   | Dtype     | Shape      | Description                                                      |
| ---------------------- | --------- | ---------- | ---------------------------------------------------------------- |
| `logits` optional      | `float32` | `[-1, -1]` | Class logits [N, num_classes]; argmaxed internally (optional)    |
| `predictions` optional | `int64`   | `[-1]`     | Integer class predictions [N] (optional; provide this or logits) |
| `targets`              | `int64`   | `[-1]`     | Integer class targets [N]; ignore_index entries are dropped      |

Outputs

| Port      | Dtype | Shape | Description            |
| --------- | ----- | ----- | ---------------------- |
| `metrics` | `any` | `any` | List of Metric objects |

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`PerClassAnomalyAUROC`dinomaly[↗](https://github.com/cubert-hyperspectral/cuvis-ai-dinomaly "Open plugin repo")metriccuvis_ai_dinomaly.node.per_class_aurocStreaming one-vs-background pixel AUROC per class (val/test only).anomeval

Streaming one-vs-background pixel AUROC per class (val/test only).

Inputs

| Port                     | Dtype     | Shape             | Description                                                                                                                 |
| ------------------------ | --------- | ----------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `scores`                 | `float32` | `[-1, -1, -1, 1]` | Raw anomaly map [B, H, W, 1]                                                                                                |
| `class_mask` optional    | `int32`   | `[-1, -1, -1, 1]` | Multi-class ground-truth mask [B, H, W, 1] (background_id = normal)                                                         |
| `category_mask` optional | `int32`   | `[-1, -1, -1]`    | Per-pixel class ids [B, H, W] as the cu3s data modules deliver them in the batch mask; connect this or class_mask, not both |

Outputs

| Port      | Dtype | Shape | Description                                      |
| --------- | ----- | ----- | ------------------------------------------------ |
| `metrics` | `any` | `any` | List of Metric objects (running per-class AUROC) |

[View plugin repo (v0.10.0)](https://github.com/cubert-hyperspectral/cuvis-ai-dinomaly/tree/v0.10.0)

`RFDETRMapMetric`rfdetr_train[↗](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr "Open plugin repo")metriccuvis_ai_rfdetr.node.rfdetr_map_metricValidation COCO mAP for :class:`RFDETRTrainable`, as RF-DETR's own trainer computes it.detevalseg

Validation COCO mAP for :class:`RFDETRTrainable`, as RF-DETR's own trainer computes it.

Inputs

| Port                   | Dtype | Shape | Description                              |
| ---------------------- | ----- | ----- | ---------------------------------------- |
| `outputs`              | `any` | `any` | Raw RF-DETR outputs of the live weights. |
| `targets`              | `any` | `any` | DETR targets with orig_size per image.   |
| `ema_outputs` optional | `any` | `any` | Raw RF-DETR outputs of the EMA weights.  |
| `context` optional     | `any` | `any` |                                          |

Outputs

| Port      | Dtype | Shape | Description                                               |
| --------- | ----- | ----- | --------------------------------------------------------- |
| `metrics` | `any` | `any` | Empty per batch; the mAP values are pooled over the pass. |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr/tree/v0.7.0)

`ScoreStatisticsMetric`metriccuvis_ai.node.metricsCompute statistical properties of score distributions.anomeval

#### ScoreStatisticsMetric

```python
ScoreStatisticsMetric(**kwargs)
```

Bases: `Node`

Compute statistical properties of score distributions.

Tracks mean, std, min, max, median, and quantiles of scores. Executes only during validation and test stages.

Source code in `cuvis_ai/node/metrics.py`

```python
def __init__(self, **kwargs) -> None:
    super().__init__(**kwargs)
```

##### forward

```python
forward(scores, context)
```

Compute score statistics.

Parameters:

| Name      | Type      | Description                                    | Default    |
| --------- | --------- | ---------------------------------------------- | ---------- |
| `scores`  | `Tensor`  | Score values [B, H, W]                         | *required* |
| `context` | `Context` | Execution context with stage, epoch, batch_idx | *required* |

Returns:

| Type             | Description                                                     |
| ---------------- | --------------------------------------------------------------- |
| `dict[str, Any]` | Dictionary with "metrics" key containing list of Metric objects |

Source code in `cuvis_ai/node/metrics.py`

```python
def forward(self, scores: Tensor, context: Context) -> dict[str, Any]:
    """Compute score statistics.

    Parameters
    ----------
    scores : Tensor
        Score values [B, H, W]
    context : Context
        Execution context with stage, epoch, batch_idx

    Returns
    -------
    dict[str, Any]
        Dictionary with "metrics" key containing list of Metric objects
    """
    # Flatten scores
    scores_flat = scores.reshape(-1)

    values = {
        "scores/mean": scores_flat.mean().item(),
        "scores/std": scores_flat.std().item(),
        "scores/min": scores_flat.min().item(),
        "scores/max": scores_flat.max().item(),
        "scores/median": scores_flat.median().item(),
        "scores/q25": torch.quantile(scores_flat, 0.25).item(),
        "scores/q75": torch.quantile(scores_flat, 0.75).item(),
        "scores/q95": torch.quantile(scores_flat, 0.95).item(),
        "scores/q99": torch.quantile(scores_flat, 0.99).item(),
    }
    metrics = [
        Metric(
            name=name,
            value=value,
            stage=context.stage,
            epoch=context.epoch,
            batch_idx=context.batch_idx,
        )
        for name, value in values.items()
    ]

    return {"metrics": metrics}
```

`SegMetrics`metriccuvis_ai.node.segmentation_metricsForeground, class-wise and false-alarm segmentation metrics over per-pixel class logits.evalseg

#### SegMetrics

```python
SegMetrics(
    num_classes=None,
    class_names=None,
    aggregation_level="samplewise",
    **kwargs,
)
```

Bases: `Node`

Foreground, class-wise and false-alarm segmentation metrics over per-pixel class logits.

A frame is an object frame when its target holds a pixel `>= 1` and a clean frame otherwise. Foreground means class `>= 1` (`argmax >= 1` for the prediction).

Parameters:

| Name                | Type                  | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | Default        |
| ------------------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------- |
| `num_classes`       | `int or None`         | Number of classes K including background 0 (the torchmetrics name). None reports the foreground metrics and the false-alarm rates only. When set, logits must have K channels and every target id must lie in 0 to K-1, or forward raises ValueError. A two-class head trained on a mask of category ids (OHEMCrossEntropyLoss folds the ids above 1 into 1) keeps None: with 2 the ids above 1 raise, with None every id >= 1 counts as foreground. There is no void label: an id such as 255, OHEM's ignore_index, counts as foreground with None and raises with K set, so keep void pixels out of the targets this node sees (default: None) | `None`         |
| `class_names`       | `list of str or None` | One name per class id, background first (K names), used in the metric names iou\_<name>. A list or a tuple: a set or a dict has no order and raises. Needs num_classes; without names the classes are class\_<k> (default: None)                                                                                                                                                                                                                                                                                                                                                                                                                 | `None`         |
| `aggregation_level` | `str`                 | How fg_iou and fg_dice pool the object frames of a pass; the argument and values of torchmetrics.segmentation.DiceScore. "samplewise": IoU and Dice of each object frame, then their mean, so a small object counts as much as a large one. "global": the foreground pixels of all object frames summed first, IoU = TP / (TP + FP + FN) and Dice = 2TP / (2TP + FP + FN), the rule of iou\_<name>; large objects weigh more. The setting is saved in the pipeline yaml, not in the metric name, so compare runs with the same setting (default: "samplewise")                                                                                   | `'samplewise'` |

Metrics

`fg_iou`, `fg_dice` Foreground IoU and Dice over the object frames, pooled by `aggregation_level`. `fg_dice` is a `DiceScore` with that `aggregation_level`. `fg_iou` is a `MeanIoU` (`"samplewise"`) or a `BinaryJaccardIndex` (`"global"`): `MeanIoU` has no `aggregation_level` and always averages per sample. Only the object frames reach them. Fed a clean frame with a predicted pixel, both modes would count the false alarm: `"samplewise"` as one more frame scored 0, `"global"` as false-positive pixels. So the score would move with the number of clean frames. Clean frames count in the false-alarm rates instead. `pixel_acc` Foreground-binary pixel accuracy over every pixel of the pass, a `BinaryAccuracy`. With very little foreground it reads close to 1 for almost any model: a sanity floor, so rank models by IoU. `false_alarm_frame_rate` Fraction of the clean frames with at least one pixel predicted as foreground: the false-positive rate over the clean frames of the pass, one sample per frame. `false_alarm_pixel_rate` Fraction of the clean-frame pixels predicted as foreground: the false-positive rate over their pixels. `iou_<name>` (`num_classes` set) IoU of object class k (1 to K-1) on the object frames, the frame rule of `fg_iou`: a `BinaryJaccardIndex` of `argmax == k` against `target == k` sums the intersections and the unions of the pass. `miou_objects` (`num_classes` set) Mean of the `iou_<name>` values over the object classes whose union is not empty: a `MulticlassJaccardIndex` over the object frames gives the per-class values.

A value with nothing to count is NaN: `fg_iou` and `fg_dice` in `compute()` for a pass without object frames, the false-alarm rates for a pass without clean frames, `iou_<name>` of a class whose union over the pass is empty (no target pixel and no predicted pixel of that class on any object frame, such as a class the split does not contain) and `miou_objects` when every class is NaN. A NaN class is left out of `miou_objects`; a class that is only predicted has IoU 0 and stays in. `confusion_matrix()` returns the K x K pixel counts.

`forward` returns the batch's own values on the `metrics` port. A batch reports the false-alarm rates only when it holds clean frames, and `fg_iou`, `fg_dice`, `iou_<name>` and `miou_objects` only where its object frames give them a value, so no batch reports NaN.

With `torch.use_deterministic_algorithms(True)`, and on Apple MPS in any mode, torchmetrics counts pixels with a comparison table instead of `torch.bincount`: pixels times K * K entries for the class-wise counts, pixels times 4 for the binary ones. The node feeds the class-wise counts in chunks of at most 2\*\*24 table entries, so that table stays near 150 MB at any K; a binary table takes about 36 bytes per pixel of a batch.

Under Lightning's true half precision ("16-true", "bf16-true") the trainer converts the whole model to half floats. The metric states of this node keep their float32 sums and int64 counts with their values (see `_apply`), also in a node built while the default dtype is half, and every ratio divides in float32.

Not exportable: the node runs at validation and test only and returns Python `Metric` objects. It runs in one process only: in a run with more than one process `forward` raises `RuntimeError` (module docstring).

Examples:

```pycon
>>> seg = SegMetrics(num_classes=3, class_names=["bg", "stone", "husk"])
>>> out = seg.forward(logits=logits_bhwk, targets=mask_bhw, context=context)
>>> seg.compute()["miou_objects"]
```

Source code in `cuvis_ai/node/segmentation_metrics.py`

```python
def __init__(
    self,
    num_classes: int | None = None,
    class_names: list[str] | None = None,
    aggregation_level: str = "samplewise",
    **kwargs: Any,
) -> None:
    if aggregation_level not in _AGGREGATION_LEVELS:
        raise ValueError(
            f"aggregation_level must be 'samplewise' or 'global', got {aggregation_level!r}"
        )
    if num_classes is not None and (
        isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2
    ):
        raise ValueError(
            "num_classes must be an int >= 2 (background 0 and at least one object class), "
            f"got {num_classes!r}"
        )
    if class_names is not None:
        if isinstance(class_names, str):
            raise ValueError(
                f"class_names must be a list of names, got the string {class_names!r}"
            )
        if not isinstance(class_names, Sequence):
            # A set or a dict has no order to map the names to the class ids by.
            raise ValueError(
                "class_names must be a list of names in class id order, got a "
                f"{type(class_names).__name__}"
            )
        class_names = list(class_names)
        if num_classes is None:
            raise ValueError("class_names needs num_classes")
        if len(class_names) != num_classes:
            raise ValueError(
                f"class_names needs one name per class id 0 to {num_classes - 1}, background "
                f"first ({num_classes} names), got {len(class_names)}"
            )
        if len(set(class_names)) != len(class_names) or not all(
            isinstance(n, str) and n for n in class_names
        ):
            raise ValueError(f"class_names must be distinct, non-empty strings: {class_names}")
    super().__init__(
        num_classes=num_classes,
        class_names=class_names,
        aggregation_level=aggregation_level,
        **kwargs,
    )
    self.num_classes = num_classes
    self.class_names = class_names
    self.aggregation_level = aggregation_level

    # Every pooled metric is a registered torchmetrics module: the pipeline moves it with
    # the node, and Lightning finds it when the trainer logs it. torchmetrics states are not
    # persistent, so state_dict() stays empty and older checkpoints still load.
    # The foreground metrics see the binary mask as two class ids, background 0 left out.
    # Object frames always hold target pixels, so no ratio divides by zero.
    self.fg_dice_metric = DiceScore(
        num_classes=2,
        include_background=False,
        average="macro",  # one class left, so no effect; set to skip the micro-default warning
        aggregation_level=aggregation_level,
        input_format="index",
    )
    self.fg_iou_metric: TorchMetric
    if aggregation_level == "samplewise":
        self.fg_iou_metric = MeanIoU(
            num_classes=2, include_background=False, input_format="index"
        )
    else:  # MeanIoU has no global mode: the pixel-pooled IoU of iou_<name>
        self.fg_iou_metric = BinaryJaccardIndex(validate_args=False)
    # pixel_acc and the false-alarm rates count pixels and frames in int64 and divide in
    # float32: exact counts past 2**24, and no float64, which Apple MPS lacks.
    self.pixel_acc_metric = BinaryAccuracy(validate_args=False)
    self.false_alarm_frame_metric = _FalsePositiveRate()
    self.false_alarm_pixel_metric = _FalsePositiveRate()
    self.class_metrics = _ClassMetrics(num_classes) if num_classes is not None else None
    self._iou_names: list[str] = []
    if num_classes is not None:
        names = class_names or [f"class_{c}" for c in range(num_classes)]
        self._iou_names = [f"iou_{name}" for name in names[1:]]
    self.POOLED_METRIC_NAMES = frozenset(self._pooled_objects())
    # torchmetrics creates the float states in the default dtype, which is half when a
    # model is built under true half precision; the sums start as float32 whatever it is.
    super()._apply(lambda tensor: tensor.float() if tensor.is_floating_point() else tensor)
    self.reset()
```

##### reset

```python
reset()
```

Clear the pass state: every torchmetrics object.

Source code in `cuvis_ai/node/segmentation_metrics.py`

```python
def reset(self) -> None:
    """Clear the pass state: every torchmetrics object."""
    for module in self.modules():
        if isinstance(module, TorchMetric):
            module.reset()
```

##### forward

```python
forward(logits, targets, context=None, **_)
```

Score one batch and add it to the pass state.

Returns the batch's own values on the `metrics` port (which names a batch reports is in the class docstring) and updates the state that `compute()`, `pooled_metrics()` and `confusion_matrix()` read. The state resets when the context says `batch_idx == 0`, so every val or test pass starts fresh; calls without a context pool until `reset()`. A batch without pixels (no frames, or frames of size 0) adds nothing and reports no values.

Parameters:

| Name      | Type              | Description                                                                                                                                        | Default    |
| --------- | ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `logits`  | `Tensor`          | Per-pixel class logits [B, H, W, K]                                                                                                                | *required* |
| `targets` | `Tensor`          | Integer class targets [B, H, W]                                                                                                                    | *required* |
| `context` | `Context or None` | Execution context; its stage, epoch and batch_idx label the metrics, and batch 0 starts a new pass. Without a context the calls pool until reset() | `None`     |

Returns:

| Type             | Description                                     |
| ---------------- | ----------------------------------------------- |
| `dict[str, Any]` | metrics: one Metric per value the batch defines |

Raises:

| Type           | Description                                                                                                                               |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `RuntimeError` | In a run with more than one process.                                                                                                      |
| `ValueError`   | When the logits have one channel. With num_classes set, also when the logits do not have K channels or a target id lies outside 0 to K-1. |

Source code in `cuvis_ai/node/segmentation_metrics.py`

```python
@torch.no_grad()
def forward(
    self, logits: Tensor, targets: Tensor, context: Context | None = None, **_: Any
) -> dict[str, Any]:
    """Score one batch and add it to the pass state.

    Returns the batch's own values on the ``metrics`` port (which names a batch reports is
    in the class docstring) and updates the state that ``compute()``, ``pooled_metrics()``
    and ``confusion_matrix()`` read. The state resets when the context says
    ``batch_idx == 0``, so every val or test pass starts fresh; calls without a context pool
    until ``reset()``. A batch without pixels (no frames, or frames of size 0) adds
    nothing and reports no values.

    Parameters
    ----------
    logits : Tensor
        Per-pixel class logits [B, H, W, K]
    targets : Tensor
        Integer class targets [B, H, W]
    context : Context or None, optional
        Execution context; its ``stage``, ``epoch`` and ``batch_idx`` label the metrics, and
        batch 0 starts a new pass. Without a context the calls pool until ``reset()``

    Returns
    -------
    dict[str, Any]
        ``metrics``: one ``Metric`` per value the batch defines

    Raises
    ------
    RuntimeError
        In a run with more than one process.
    ValueError
        When the logits have one channel. With ``num_classes`` set, also when the logits
        do not have K channels or a target id lies outside 0 to K-1.
    """
    self._check_one_process()
    if logits.shape[-1] == 1:
        raise ValueError(
            "SegMetrics needs multiclass logits [B, H, W, K>=2]; the argmax over a single "
            "logit is always 0, so no pixel would count as foreground. For a single-logit "
            "binary head, use SegmentationAnomalyScore and the anomaly metrics."
        )
    batch_idx = getattr(context, "batch_idx", 0)
    if context is not None and batch_idx == 0:
        self.reset()
    if targets.numel() == 0:
        return {"metrics": []}
    if self.num_classes is not None:
        self._check_class_ids(self.num_classes, logits, targets)
    pred_cls = logits.argmax(dim=-1)  # [B, H, W]
    pred_fg = pred_cls >= 1
    tgt_fg = targets >= 1
    object_frame = tgt_fg.flatten(1).any(dim=1)  # [B]
    stage = getattr(context, "stage", ExecutionStage.VAL)
    epoch = getattr(context, "epoch", 0)

    values = self._update_foreground(pred_fg, tgt_fg, object_frame)
    values.update(self._update_false_alarms(pred_fg[~object_frame]))
    if self.class_metrics is not None:
        values.update(
            self._update_class_metrics(self.class_metrics, targets, pred_cls, object_frame)
        )
    return {
        "metrics": [
            Metric(name=n, value=v, stage=stage, epoch=epoch, batch_idx=batch_idx)
            for n, v in values.items()
            if not math.isnan(v)
        ]
    }
```

##### pooled_metrics

```python
pooled_metrics()
```

Live torchmetrics objects of the pooled metrics, keyed by name.

The trainer logs each of them with `on_epoch=True`, so Lightning computes one value over the epoch and then resets the object; `evaluate_split` computes them once after its pass. An object is listed once it has seen a batch in the current pass (the false-alarm rates once a batch had clean frames; `fg_iou`, `fg_dice` and the class-wise metrics once a batch had object frames), so a pass without such frames logs nothing for it.

Source code in `cuvis_ai/node/segmentation_metrics.py`

```python
def pooled_metrics(self) -> dict[str, TorchMetric]:
    """Live torchmetrics objects of the pooled metrics, keyed by name.

    The trainer logs each of them with ``on_epoch=True``, so Lightning computes one value
    over the epoch and then resets the object; ``evaluate_split`` computes them once after
    its pass. An object is listed once it has seen a batch in the current pass (the
    false-alarm rates once a batch had clean frames; ``fg_iou``, ``fg_dice`` and the
    class-wise metrics once a batch had object frames), so a pass without such frames logs
    nothing for it.
    """
    return {
        name: metric
        for name, metric in self._pooled_objects().items()
        if metric.update_count > 0
    }
```

##### compute

```python
compute()
```

Every metric pooled over the pass (NaN where there is nothing to count).

Read this after an `evaluate_split` pass, or a `Predictor` pass at the test or validation stage: every name computes its torchmetrics object, so the values equal what the trainer logs. After `GradientTrainer.validate` or `test` take the values the trainer logs or returns: Lightning resets the torchmetrics objects once it has logged them, so every name reads NaN here afterwards. `GradientTrainer.fit` ends with cuvis-ai-core's post-fit evaluation, an `evaluate_split` pass over the val and then the test split of the data module. After a fit the values are those of the last split evaluated there (the test split when there is one), and NaN when the data module has neither.

Source code in `cuvis_ai/node/segmentation_metrics.py`

```python
def compute(self) -> dict[str, float]:
    """Every metric pooled over the pass (NaN where there is nothing to count).

    Read this after an ``evaluate_split`` pass, or a ``Predictor`` pass at the test or
    validation stage: every name computes its
    torchmetrics object, so the values equal what the trainer logs. After
    ``GradientTrainer.validate`` or ``test`` take the values the trainer logs or returns:
    Lightning resets the torchmetrics objects once it has logged them, so every name reads
    NaN here afterwards. ``GradientTrainer.fit`` ends with cuvis-ai-core's post-fit
    evaluation, an ``evaluate_split`` pass over the val and then the test split of the data
    module. After a fit the values are those of the last split evaluated there (the test
    split when there is one), and NaN when the data module has neither.
    """
    nan = float("nan")
    return {
        name: float(metric.compute()) if metric.update_count > 0 else nan
        for name, metric in self._pooled_objects().items()
    }
```

##### confusion_matrix

```python
confusion_matrix(object_frames_only=False)
```

K x K pixel counts of the pass: rows are target classes, columns predicted classes.

Counts every frame by default; `object_frames_only=True` keeps the object frames, the counts behind `iou_<name>` and `miou_objects`. Returns an int64 CPU tensor, all zeros before the first batch. The counts survive `GradientTrainer.validate` and `test` (the trainer does not log them, so Lightning does not reset them) and reset when the next pass sends its first batch. A pass without batches, such as an empty split, keeps the counts of the pass before; `reset()` clears them. Needs `num_classes`.

Source code in `cuvis_ai/node/segmentation_metrics.py`

```python
def confusion_matrix(self, object_frames_only: bool = False) -> Tensor:
    """K x K pixel counts of the pass: rows are target classes, columns predicted classes.

    Counts every frame by default; ``object_frames_only=True`` keeps the object frames, the
    counts behind ``iou_<name>`` and ``miou_objects``. Returns an int64 CPU tensor, all zeros
    before the first batch. The counts survive ``GradientTrainer.validate`` and ``test``
    (the trainer does not log them, so Lightning does not reset them) and reset when the
    next pass sends its first batch. A pass without batches, such as an empty split, keeps
    the counts of the pass before; ``reset()`` clears them. Needs ``num_classes``.
    """
    cm = self.class_metrics
    if cm is None:
        raise RuntimeError(f"{self.name}: confusion_matrix() needs num_classes")
    parts = [cm.object_confmat] if object_frames_only else [cm.object_confmat, cm.clean_confmat]
    counts = torch.zeros_like(cm.object_confmat.confmat, device="cpu")
    for part in parts:
        if part.update_count > 0:
            counts += part.confmat.cpu()
    return counts
```

`SelectorDiversityMetric`metriccuvis_ai.node.metricsTrack diversity of channel selection.dim-redeval

#### SelectorDiversityMetric

```python
SelectorDiversityMetric(**kwargs)
```

Bases: `Node`

Track diversity of channel selection.

Measures how spread out the selection weights are across channels. Uses Gini coefficient - lower values indicate more diverse selection.

Executes only during validation and test stages.

Source code in `cuvis_ai/node/metrics.py`

```python
def __init__(self, **kwargs) -> None:
    super().__init__(**kwargs)
```

##### forward

```python
forward(weights, context)
```

Compute diversity metrics for selection weights.

Parameters:

| Name      | Type      | Description                                    | Default    |
| --------- | --------- | ---------------------------------------------- | ---------- |
| `weights` | `Tensor`  | Channel selection weights [n_channels]         | *required* |
| `context` | `Context` | Execution context with stage, epoch, batch_idx | *required* |

Returns:

| Type             | Description                                                     |
| ---------------- | --------------------------------------------------------------- |
| `dict[str, Any]` | Dictionary with "metrics" key containing list of Metric objects |

Source code in `cuvis_ai/node/metrics.py`

```python
def forward(self, weights: Tensor, context: Context) -> dict[str, Any]:
    """Compute diversity metrics for selection weights.

    Parameters
    ----------
    weights : Tensor
        Channel selection weights [n_channels]
    context : Context
        Execution context with stage, epoch, batch_idx

    Returns
    -------
    dict[str, Any]
        Dictionary with "metrics" key containing list of Metric objects
    """
    # Compute variance (measure of spread)
    mean_weight = weights.mean()
    variance = ((weights - mean_weight) ** 2).mean()

    # Compute Gini coefficient (0 = perfect equality, 1 = perfect inequality)
    # Lower Gini = more diverse selection
    sorted_weights, _ = torch.sort(weights)
    n = len(sorted_weights)
    index = torch.arange(1, n + 1, device=weights.device, dtype=weights.dtype)
    gini = (2 * (sorted_weights * index).sum()) / (n * sorted_weights.sum()) - (n + 1) / n

    metrics = [
        Metric(
            name="weight_variance",
            value=variance.item(),
            stage=context.stage,
            epoch=context.epoch,
            batch_idx=context.batch_idx,
        ),
        Metric(
            name="gini_coefficient",
            value=gini.item(),
            stage=context.stage,
            epoch=context.epoch,
            batch_idx=context.batch_idx,
        ),
    ]

    return {"metrics": metrics}
```

`SelectorEntropyMetric`metriccuvis_ai.node.metricsTrack entropy of channel selection distribution.dim-redeval

#### SelectorEntropyMetric

```python
SelectorEntropyMetric(eps=1e-06, **kwargs)
```

Bases: `Node`

Track entropy of channel selection distribution.

Measures the uncertainty/diversity in channel selection weights. Higher entropy indicates more uniform selection (less confident). Lower entropy indicates more peaked selection (more confident).

Executes only during validation and test stages.

Source code in `cuvis_ai/node/metrics.py`

```python
def __init__(self, eps: float = 1e-6, **kwargs) -> None:
    eps = require_eps(eps)
    self.eps = eps
    super().__init__(eps=eps, **kwargs)
```

##### forward

```python
forward(weights, context)
```

Compute entropy of selection weights.

Parameters:

| Name      | Type      | Description                                    | Default    |
| --------- | --------- | ---------------------------------------------- | ---------- |
| `weights` | `Tensor`  | Channel selection weights [n_channels]         | *required* |
| `context` | `Context` | Execution context with stage, epoch, batch_idx | *required* |

Returns:

| Type             | Description                                                     |
| ---------------- | --------------------------------------------------------------- |
| `dict[str, Any]` | Dictionary with "metrics" key containing list of Metric objects |

Source code in `cuvis_ai/node/metrics.py`

```python
def forward(self, weights: Tensor, context: Context) -> dict[str, Any]:
    """Compute entropy of selection weights.

    Parameters
    ----------
    weights : Tensor
        Channel selection weights [n_channels]
    context : Context
        Execution context with stage, epoch, batch_idx

    Returns
    -------
    dict[str, Any]
        Dictionary with "metrics" key containing list of Metric objects
    """
    # Normalize weights to probabilities
    probs = weights / (weights.sum() + self.eps)

    # Compute entropy: -sum(p * log(p))
    entropy = -(probs * torch.log(probs + self.eps)).sum()

    metrics = [
        Metric(
            name="selector/entropy",
            value=entropy.item(),
            stage=context.stage,
            epoch=context.epoch,
            batch_idx=context.batch_idx,
        ),
    ]

    return {"metrics": metrics}
```

`ValNormalAnomalyMean`dinomaly[↗](https://github.com/cubert-hyperspectral/cuvis-ai-dinomaly "Open plugin repo")metriccuvis_ai_dinomaly.node.val_anomaly_meanRunning mean of the image-level `anomaly_score` per `(stage, epoch)`.anomeval

Running mean of the image-level `anomaly_score` per `(stage, epoch)`.

Inputs

| Port            | Dtype     | Shape  | Description                 |
| --------------- | --------- | ------ | --------------------------- |
| `anomaly_score` | `float32` | `[-1]` | Per-image anomaly score [B] |

Outputs

| Port      | Dtype | Shape | Description                                          |
| --------- | ----- | ----- | ---------------------------------------------------- |
| `metrics` | `any` | `any` | List of Metric objects (running mean_anomaly_normal) |

[View plugin repo (v0.10.0)](https://github.com/cubert-hyperspectral/cuvis-ai-dinomaly/tree/v0.10.0)

`AdaCLIPDetector`adaclip[↗](https://github.com/cubert-hyperspectral/cuvis-ai-adaclip "Open plugin repo")modelcuvis_ai_adaclip.node.adaclip_nodeAdaCLIP zero-shot anomaly detector node (plugin version).anomimginferlearnmaskonnxrgbtorch

AdaCLIP zero-shot anomaly detector node (plugin version).

Inputs

| Port        | Dtype     | Shape             | Description                                            |
| ----------- | --------- | ----------------- | ------------------------------------------------------ |
| `rgb_image` | `float32` | `[-1, -1, -1, 3]` | RGB image [B, H, W, 3] in float32 (0-1 or 0-255 range) |

Outputs

| Port                        | Dtype     | Shape              | Description                                                                                                                                                                                                                                                                                 |
| --------------------------- | --------- | ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scores`                    | `float32` | `[-1, -1, -1, 1]`  | Pixel-level anomaly scores [B, H, W, 1]                                                                                                                                                                                                                                                     |
| `anomaly_score`             | `float32` | `[-1]`             | Image-level anomaly score [B]                                                                                                                                                                                                                                                               |
| `per_layer_scores` optional | `float32` | `[-1, -1, -1, -1]` | Per-layer softmaxed anomaly maps stacked as [B, num_layers\*2, H, W]. Only populated during training when training_aggregation=False. Empty (1×1) tensor otherwise.                                                                                                                         |
| `image_score_2ch` optional  | `float32` | `[-1, -1]`         | Image-level 2-channel score [B, 2] (softmaxed [normal, anomaly]). Only populated during training when training_aggregation=False.                                                                                                                                                           |
| `patch_tokens` optional     | `float32` | `[-1, -1, -1, -1]` | Projected patch tokens for every output layer, stacked as [B, num_layers, N, D] (N patches, D the text embedding width). At image_size=518 with the default backbone this is about 17 MB per frame in float32. Only populated when semantic_fusion=False; empty (1x1x1x1) tensor otherwise. |
| `image_feature` optional    | `float32` | `[-1, -1]`         | Pooled and projected image feature [B, D], before the k-means semantic fusion. Only populated when semantic_fusion=False; empty (1x1) tensor otherwise.                                                                                                                                     |
| `text_feature` optional     | `float32` | `[-1, -1, -1]`     | Text embedding [1, D, 2] (normal, anomaly) shared across the image batch, in the shape AdaCLIP's visual_text_similarity expects. Only populated when semantic_fusion=False; empty (1x1x1) tensor otherwise.                                                                                 |

[View plugin repo (v0.6.2)](https://github.com/cubert-hyperspectral/cuvis-ai-adaclip/tree/v0.6.2)

`AdaCLIPSemanticFusion`adaclip[↗](https://github.com/cubert-hyperspectral/cuvis-ai-adaclip "Open plugin repo")modelcuvis_ai_adaclip.node.semantic_fusionFuse AdaCLIP's k-means hybrid semantic feature into the image score.anominfertorch

Fuse AdaCLIP's k-means hybrid semantic feature into the image score.

Inputs

| Port            | Dtype     | Shape              | Description                                                         |
| --------------- | --------- | ------------------ | ------------------------------------------------------------------- |
| `patch_tokens`  | `float32` | `[-1, -1, -1, -1]` | Projected patch tokens [B, num_layers, N, D], from AdaCLIPDetector. |
| `image_feature` | `float32` | `[-1, -1]`         | Pooled and projected image feature [B, D], from AdaCLIPDetector.    |
| `text_feature`  | `float32` | `[-1, -1, -1]`     | Text embedding [1, D, 2] (normal, anomaly), from AdaCLIPDetector.   |

Outputs

| Port            | Dtype     | Shape  | Description                                                     |
| --------------- | --------- | ------ | --------------------------------------------------------------- |
| `anomaly_score` | `float32` | `[-1]` | Image-level anomaly score [B], with the k-means fusion applied. |

[View plugin repo (v0.6.2)](https://github.com/cubert-hyperspectral/cuvis-ai-adaclip/tree/v0.6.2)

`CarlSegmenter`rfdetr[↗](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr "Open plugin repo")modelcuvis_ai_rfdetr.node.carl_segmenterCARL hyperspectral semantic segmentation -> per-pixel score map of one class.hsiinfersegtorch

CARL hyperspectral semantic segmentation -> per-pixel score map of one class.

Inputs

| Port          | Dtype     | Shape              | Description                                                                              |
| ------------- | --------- | ------------------ | ---------------------------------------------------------------------------------------- |
| `cube`        | `float32` | `[-1, -1, -1, -1]` | Hyperspectral cube [B, H, W, C].                                                         |
| `wavelengths` | `int32`   | `[-1]`             | Channel wavelengths in nm, shape (C,) as emitted by CU3SDataNode ([B, C] also accepted). |

Outputs

| Port     | Dtype     | Shape             | Description                                                                      |
| -------- | --------- | ----------------- | -------------------------------------------------------------------------------- |
| `scores` | `float32` | `[-1, -1, -1, 1]` | Softmax probability of `score_class` per pixel [B, H, W, 1] at input resolution. |
| `labels` | `int32`   | `[-1, -1, -1]`    | Argmax class map [B, H, W] (class ids of the checkpoint).                        |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr/tree/v0.7.0)

`ConcreteChannelMixer`modelcuvis_ai.node.channel_mixerConcrete/Gumbel-Softmax channel mixer for hyperspectral cubes.dim-redhsilearnonnxpretorch

#### ConcreteChannelMixer

```python
ConcreteChannelMixer(
    input_channels,
    output_channels=3,
    tau_start=10.0,
    tau_end=0.1,
    max_epochs=20,
    use_hard_inference=True,
    eps=1e-06,
    **kwargs,
)
```

Bases: `Node`

Concrete/Gumbel-Softmax channel mixer for hyperspectral cubes.

Learns `K` categorical distributions over `T` input bands, and during training uses the Gumbel-Softmax trick to produce differentiable approximate one-hot selection weights that become increasingly peaked as the temperature :math:`\tau` is annealed.

For each output channel :math:`c \in {1, \dots, K}`, we learn logits `L_c in R^T` and sample:

.. math::

```text
w_c = \text{softmax}\left( \frac{L_c + g}{\tau} \right), \quad
g \sim \text{Gumbel}(0, 1)
```

The resulting weights are used to form K-channel RGB-like images:

.. math::

```text
Y[:, :, c] = \sum_{t=1}^T w_c[t] \cdot X[:, :, t]
```

where `X` is the input hyperspectral cube in `[0, 1]`.

Parameters:

| Name                 | Type    | Description                                                                                                                             | Default    |
| -------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `input_channels`     | `int`   | Number of input spectral channels (e.g., 61 for hyperspectral cube).                                                                    | *required* |
| `output_channels`    | `int`   | Number of output channels (default: 3 for RGB/AdaClip compatibility).                                                                   | `3`        |
| `tau_start`          | `float` | Initial temperature for Gumbel-Softmax (default: 10.0).                                                                                 | `10.0`     |
| `tau_end`            | `float` | Final temperature for Gumbel-Softmax (default: 0.1).                                                                                    | `0.1`      |
| `max_epochs`         | `int`   | Number of epochs over which to exponentially anneal :math:\\tau from tau_start to tau_end (default: 20).                                | `20`       |
| `use_hard_inference` | `bool`  | If True, uses hard argmax selection at inference/validation time (one-hot weights). If False, uses softmax over logits (default: True). | `True`     |
| `eps`                | `float` | Small constant for numerical stability (default: 1e-6).                                                                                 | `1e-06`    |

Notes

- During training (`context.stage == 'train'`), the node samples Gumbel noise and uses the Concrete relaxation with the current temperature :math:\`\\tau(\\text{epoch})\`\`.
- During validation/test/inference, it uses deterministic weights without Gumbel noise.
- The node exposes `selection_weights` so that repulsion penalties (e.g., DistinctnessLoss) can be attached in the pipeline.

Source code in `cuvis_ai/node/channel_mixer.py`

```python
def __init__(
    self,
    input_channels: int,
    output_channels: int = 3,
    tau_start: float = 10.0,
    tau_end: float = 0.1,
    max_epochs: int = 20,
    use_hard_inference: bool = True,
    eps: float = 1e-6,
    **kwargs: Any,
) -> None:
    self.input_channels = int(input_channels)
    self.output_channels = int(output_channels)
    self.tau_start = float(tau_start)
    self.tau_end = float(tau_end)
    self.max_epochs = int(max_epochs)
    self.use_hard_inference = bool(use_hard_inference)
    # The Gumbel noise takes the logarithm of eps: below zero every output is NaN.
    self.eps = require_eps(eps)

    if self.output_channels <= 0:
        raise ValueError(f"output_channels must be positive, got {output_channels}")
    if self.input_channels <= 0:
        raise ValueError(f"input_channels must be positive, got {input_channels}")
    if self.tau_start <= 0.0 or self.tau_end <= 0.0:
        raise ValueError("tau_start and tau_end must be positive.")

    super().__init__(
        input_channels=self.input_channels,
        output_channels=self.output_channels,
        tau_start=self.tau_start,
        tau_end=self.tau_end,
        max_epochs=self.max_epochs,
        use_hard_inference=self.use_hard_inference,
        eps=self.eps,
        **kwargs,
    )

    # Learnable logits for Categorical over input channels: [C_out, C_in]
    self.logits = nn.Parameter(torch.zeros(self.output_channels, self.input_channels))
```

##### get_selection_weights

```python
get_selection_weights(deterministic=True)
```

Return current selection weights without data dependency.

Parameters:

| Name            | Type   | Description                                                                                                                                                | Default |
| --------------- | ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `deterministic` | `bool` | If True, uses softmax over logits (no Gumbel noise) at a "midpoint" temperature (geometric mean of start/end). If False, uses current logits with tau_end. | `True`  |

Source code in `cuvis_ai/node/channel_mixer.py`

```python
def get_selection_weights(self, deterministic: bool = True) -> Tensor:
    """Return current selection weights without data dependency.

    Parameters
    ----------
    deterministic : bool, optional
        If True, uses softmax over logits (no Gumbel noise) at a
        "midpoint" temperature (geometric mean of start/end). If False,
        uses current logits with ``tau_end``.
    """
    if deterministic:
        tau = math.sqrt(self.tau_start * self.tau_end)
    else:
        tau = self.tau_end

    return F.softmax(self.logits / tau, dim=-1)
```

##### get_selected_bands

```python
get_selected_bands()
```

Return argmax band indices per output channel.

Source code in `cuvis_ai/node/channel_mixer.py`

```python
def get_selected_bands(self) -> Tensor:
    """Return argmax band indices per output channel."""
    with torch.no_grad():
        return torch.argmax(self.logits, dim=-1)
```

##### forward

```python
forward(data, context=None, **_)
```

Apply Concrete/Gumbel-Softmax channel mixing.

Parameters:

| Name      | Type      | Description                                         | Default    |
| --------- | --------- | --------------------------------------------------- | ---------- |
| `data`    | `Tensor`  | Input tensor [B, H, W, C_in] in BHWC format.        | *required* |
| `context` | `Context` | Execution context with stage and epoch information. | `None`     |

Returns:

| Type                | Description                                                                                                  |
| ------------------- | ------------------------------------------------------------------------------------------------------------ |
| `dict[str, Tensor]` | Dictionary with: "rgb": [B, H, W, C_out] RGB-like image. "selection_weights": [C_out, C_in] current weights. |

Source code in `cuvis_ai/node/channel_mixer.py`

```python
def forward(
    self,
    data: Tensor,
    context: Context | None = None,
    **_: Any,
) -> dict[str, Tensor]:
    """Apply Concrete/Gumbel-Softmax channel mixing.

    Parameters
    ----------
    data : Tensor
        Input tensor [B, H, W, C_in] in BHWC format.
    context : Context, optional
        Execution context with stage and epoch information.

    Returns
    -------
    dict[str, Tensor]
        Dictionary with:

        - ``"rgb"``: [B, H, W, C_out] RGB-like image.
        - ``"selection_weights"``: [C_out, C_in] current weights.
    """
    tau = self._current_tau(context)
    device = data.device

    if self.training and context is not None and context.stage == ExecutionStage.TRAIN:
        # Gumbel-Softmax sampling during training
        g = _sample_gumbel(self.logits.shape, device=device, eps=self.eps)
        weights = F.softmax((self.logits + g) / tau, dim=-1)  # [C_out, C_in]
    else:
        # Deterministic selection for val/test/inference
        if self.use_hard_inference:
            # Hard argmax → one-hot
            indices = torch.argmax(self.logits, dim=-1)  # [C_out]
            weights = torch.zeros_like(self.logits)
            weights.scatter_(1, indices.unsqueeze(-1), 1.0)
        else:
            # Softmax over logits at low temperature
            weights = F.softmax(self.logits / self.tau_end, dim=-1)

    # Weighted sum over spectral dimension: [B, H, W, C_in] x [C_out, C_in] -> [B, H, W, C_out]
    rgb = torch.einsum("bhwc,kc->bhwk", data, weights)

    return {
        "rgb": rgb,
        "selection_weights": weights,
    }
```

`DeepSVDDProjection`modelcuvis_ai.node.anomaly.deep_svddProjection head that maps per-pixel features to Deep SVDD embeddings.anomhsiinferlearntorch

#### DeepSVDDProjection

```python
DeepSVDDProjection(
    *,
    in_channels,
    rep_dim=32,
    hidden=128,
    kernel="linear",
    n_rff=2048,
    gamma=None,
    mlp_forward_batch_size=65536,
    **kwargs,
)
```

Bases: `Node`

Projection head that maps per-pixel features to Deep SVDD embeddings.

Source code in `cuvis_ai/node/anomaly/deep_svdd.py`

```python
def __init__(
    self,
    *,
    in_channels: int,
    rep_dim: int = 32,
    hidden: int = 128,
    kernel: str = "linear",
    n_rff: int = 2048,
    gamma: float | None = None,
    mlp_forward_batch_size: int = 65_536,
    **kwargs: Any,
) -> None:
    if in_channels <= 0:
        raise ValueError(f"in_channels must be positive, got {in_channels}")
    self.in_channels = int(in_channels)
    self.rep_dim = int(rep_dim)
    self.hidden = int(hidden)
    self.kernel = str(kernel)
    self.n_rff = int(n_rff)
    self.gamma = None if gamma is None else float(gamma)
    self.mlp_forward_batch_size = max(1, int(mlp_forward_batch_size))

    super().__init__(
        in_channels=self.in_channels,
        rep_dim=self.rep_dim,
        hidden=self.hidden,
        kernel=self.kernel,
        n_rff=self.n_rff,
        gamma=self.gamma,
        mlp_forward_batch_size=self.mlp_forward_batch_size,
        **kwargs,
    )

    # Build projection network eagerly with known in_channels
    self._build_network()
```

##### forward

```python
forward(data, **_)
```

Project BHWC features into a latent embedding space.

Source code in `cuvis_ai/node/anomaly/deep_svdd.py`

```python
def forward(self, data: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    """Project BHWC features into a latent embedding space."""
    B, H, W, C = data.shape
    if C != self.in_channels:
        raise ValueError(f"Expected {self.in_channels} channels, got {C}")

    flat = data.contiguous().reshape(B * H * W, C)

    batch_size = self.mlp_forward_batch_size
    embeddings = []
    for start in range(0, flat.shape[0], batch_size):
        chunk = flat[start : start + batch_size]
        embeddings.append(self.net(chunk))
    z = torch.cat(embeddings, dim=0).reshape(B, H, W, self.rep_dim)

    return {"embeddings": z}
```

`DeepSVDDScores`modelcuvis_ai.node.anomaly.deep_svddConvert Deep SVDD embeddings + center vector into anomaly scores.anominferlearntorch

#### DeepSVDDScores

Bases: `Node`

Convert Deep SVDD embeddings + center vector into anomaly scores.

##### forward

```python
forward(embeddings, center, **_)
```

Compute anomaly scores as squared distance from center.

Parameters:

| Name         | Type     | Description                                                | Default    |
| ------------ | -------- | ---------------------------------------------------------- | ---------- |
| `embeddings` | `Tensor` | Deep SVDD embeddings [B, H, W, D] from projection network. | *required* |
| `center`     | `Tensor` | Center vector [D] from DeepSVDDCenterTracker.              | *required* |
| `**_`        | `Any`    | Additional unused keyword arguments.                       | `{}`       |

Returns:

| Type                | Description                                                             |
| ------------------- | ----------------------------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "scores" key containing squared distances [B, H, W, 1]. |

Source code in `cuvis_ai/node/anomaly/deep_svdd.py`

```python
def forward(
    self, embeddings: torch.Tensor, center: torch.Tensor, **_: Any
) -> dict[str, torch.Tensor]:
    """Compute anomaly scores as squared distance from center.

    Parameters
    ----------
    embeddings : torch.Tensor
        Deep SVDD embeddings [B, H, W, D] from projection network.
    center : torch.Tensor
        Center vector [D] from DeepSVDDCenterTracker.
    **_ : Any
        Additional unused keyword arguments.

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary with "scores" key containing squared distances [B, H, W, 1].
    """
    scores = ((embeddings - center.view(1, 1, 1, -1)) ** 2).sum(dim=-1, keepdim=True)
    return {"scores": scores}
```

`DinomalyDetector`dinomaly[↗](https://github.com/cubert-hyperspectral/cuvis-ai-dinomaly "Open plugin repo")modelcuvis_ai_dinomaly.node.dinomaly_detectorPixel-level anomaly detection using Anomalib's `DinomalyModel`.anomhsilearnonnxrecontorch

Pixel-level anomaly detection using Anomalib's `DinomalyModel`.

Inputs

| Port        | Dtype     | Shape              | Description                                                                                                           |
| ----------- | --------- | ------------------ | --------------------------------------------------------------------------------------------------------------------- |
| `rgb_image` | `float32` | `[-1, -1, -1, -1]` | Channel-stacked image [B, H, W, C] in float32 (0–1 or 0–255). C must equal the detector's input_channels (default 3). |

Outputs

| Port                     | Dtype     | Shape             | Description                                           |
| ------------------------ | --------- | ----------------- | ----------------------------------------------------- |
| `scores`                 | `float32` | `[-1, -1, -1, 1]` | Pixel-wise anomaly scores [B, H, W, 1]                |
| `anomaly_score`          | `float32` | `[-1]`            | Image-level anomaly score [B]                         |
| `training_loss` optional | `float32` | `any`             | Scalar Dinomaly training loss (train/val/test stages) |

[View plugin repo (v0.10.0)](https://github.com/cubert-hyperspectral/cuvis-ai-dinomaly/tree/v0.10.0)

`DynUNet`unet[↗](https://github.com/cubert-hyperspectral/cuvis-ai-unet "Open plugin repo")modelcuvis_ai_unet.node.dynunetConfigurable U-Net for hyperspectral segmentation (2D / factorised 2.5D / 3D).diffhsiinferlearnonnxsegtorch

Configurable U-Net for hyperspectral segmentation (2D / factorised 2.5D / 3D).

Inputs

| Port   | Dtype     | Shape              | Description                           |
| ------ | --------- | ------------------ | ------------------------------------- |
| `data` | `float32` | `[-1, -1, -1, -1]` | Hyperspectral cube [B, H, W, C_bands] |

Outputs

| Port     | Dtype     | Shape              | Description                                   |
| -------- | --------- | ------------------ | --------------------------------------------- |
| `logits` | `float32` | `[-1, -1, -1, -1]` | Per-pixel class logits [B, H, W, num_classes] |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-unet/tree/v0.7.0)

`EfficientAdDetector`efficientad[↗](https://github.com/cubert-hyperspectral/cuvis-ai-efficientad "Open plugin repo")modelcuvis_ai_efficientad.node.efficientadEfficientAD student-teacher + autoencoder anomaly map and image score of an RGB frame.anomimgtorch

EfficientAD student-teacher + autoencoder anomaly map and image score of an RGB frame.

Inputs

| Port        | Dtype     | Shape             | Description                                                                                                                                                  |
| ----------- | --------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `rgb_image` | `float32` | `[-1, -1, -1, 3]` | RGB frame [B, H, W, 3] in [0, 1], e.g. a stretched false-RGB projection; resized to `image_size` internally (the model normalises with ImageNet statistics). |

Outputs

| Port            | Dtype     | Shape             | Description                                                                                                                                              |
| --------------- | --------- | ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scores`        | `float32` | `[-1, -1, -1, 1]` | Anomaly map \[B, H, W, 1\]: anomalib's anomaly_map (mean of the quantile-normalised student-teacher and student-autoencoder maps), resized to the input. |
| `anomaly_score` | `float32` | `[-1]`            | Image-level score \[B\]: mean of the top topk_frac pixels of `scores`.                                                                                   |

[View plugin repo (v0.3.0)](https://github.com/cubert-hyperspectral/cuvis-ai-efficientad/tree/v0.3.0)

`ExportedSpan`modelcuvis_ai.node.exported_spanRun a span exported to ONNX in place of the nodes it was cut from.infer

#### ExportedSpan

```python
ExportedSpan(
    onnx_path, backend="onnxruntime", device=None, **kwargs
)
```

Bases: `Node`

Run a span exported to ONNX in place of the nodes it was cut from.

`export-pipeline` (cuvis-ai-core) writes `<name>.onnx`, the sidecar `<name>.onnx.json` and a deploy yaml in which this node stands where the span's nodes were. The ports come from the sidecar: one input per span input, one per constant baked into the graph (its run-time value must equal the baked one), one output per span output. Shapes are fixed at the export's example shapes with a free batch dimension; the node runs the graph once per batch element. The ONNX file must hash to the sidecar's `onnx_md5`.

ONNX Runtime runs on the device the pipeline moved the node to (`device` overrides it). On CUDA the torch tensors are bound to the session directly, and a CUDA request whose session lands on the CPU provider is refused. Inference, validation and test stages run; a training stage is refused: train the canonical yaml and export again.

Source code in `cuvis_ai/node/exported_span.py`

```python
def __init__(
    self,
    onnx_path: str,
    backend: str = "onnxruntime",
    device: str | None = None,
    **kwargs: Any,
) -> None:
    if backend not in ("onnxruntime", "tensorrt"):
        raise ValueError(
            f"ExportedSpan backend must be 'onnxruntime' or 'tensorrt', got {backend!r}."
        )
    resolved = resolve_deploy_path(onnx_path)
    sidecar = read_sidecar(resolved)
    span = sidecar["span"]
    # The ports are per file, so the instance shadows the empty class-level dicts
    # before the base class creates the port proxies.
    self.INPUT_SPECS = {
        **{entry["name"]: _batched_spec(entry) for entry in span["inputs"]},
        **{entry["name"]: _fixed_spec(entry) for entry in span["constants"]},
    }
    self.OUTPUT_SPECS = {entry["name"]: _batched_spec(entry) for entry in span["outputs"]}
    super().__init__(onnx_path=onnx_path, backend=backend, device=device, **kwargs)
    self.onnx_path = onnx_path
    self.backend = backend
    self.device_override = device
    self.resolved_onnx_path = resolved
    self.sidecar = sidecar
    self._inputs: list[dict[str, Any]] = list(span["inputs"])
    self._outputs: list[dict[str, Any]] = list(span["outputs"])
    self._constant_entries: list[dict[str, Any]] = list(span["constants"])
    self._constants: dict[str, tuple[str, Tensor]] = {
        entry["name"]: (
            entry["port"],
            torch.tensor(entry["value"], dtype=_DTYPES[entry["dtype"]]).reshape(entry["shape"]),
        )
        for entry in span["constants"]
    }
    # Follows ``pipeline.to(device)``; not part of the state dict.
    self.register_buffer("_device_anchor", torch.zeros(0), persistent=False)
    self.session: Any = None
    self._session_device: torch.device | None = None
```

##### prepare_inference

```python
prepare_inference()
```

Check the file against the sidecar and open the session on the node's device.

Source code in `cuvis_ai/node/exported_span.py`

```python
def prepare_inference(self) -> None:
    """Check the file against the sidecar and open the session on the node's device."""
    self._check_files()
    device = self._target_device()
    if self.session is not None and self._session_device == device:
        return
    if self.backend == "tensorrt":
        self._prepare_tensorrt(device)
        return
    ort = _onnxruntime()
    if device.type == "cuda":
        # The CUDA and cuDNN libraries come with torch; ONNX Runtime finds them once
        # torch is imported, and preload_dlls() makes that lookup explicit.
        preload = getattr(ort, "preload_dlls", None)
        if preload is not None:
            preload(cuda=True, cudnn=True)
        # The provider runs matmuls in TF32 by default, which moves a nearest-neighbour
        # distance by 0.4 on a PatchCore graph; the span keeps the fp32 the export
        # was checked with.
        providers: list[Any] = [
            ("CUDAExecutionProvider", {"device_id": device.index, "use_tf32": 0})
        ]
    else:
        providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(self.resolved_onnx_path), providers=providers)
    active = list(session.get_providers())
    if device.type == "cuda" and (not active or active[0] != "CUDAExecutionProvider"):
        raise RuntimeError(
            f"Node {self.name!r} was asked to run on {device} but ONNX Runtime opened "
            f"the session with {active}: the CUDA provider is not available (it needs "
            "onnxruntime-gpu with its CUDA libraries). Set device='cpu' on the node to "
            "run on the CPU on purpose."
        )
    self.session = session
    self._session_device = device
```

##### cleanup

```python
cleanup()
```

Drop the session.

Source code in `cuvis_ai/node/exported_span.py`

```python
def cleanup(self) -> None:
    """Drop the session."""
    self.session = None
    self._session_device = None
```

##### forward

```python
forward(*, context=None, **ports)
```

Run the exported graph once per batch element.

Source code in `cuvis_ai/node/exported_span.py`

```python
def forward(self, *, context: Context | None = None, **ports: Any) -> dict[str, Tensor]:
    """Run the exported graph once per batch element."""
    if context is not None and context.stage == ExecutionStage.TRAIN:
        raise RuntimeError(
            f"Node {self.name!r} runs an exported span and cannot train. Train the "
            "canonical pipeline yaml and export it again."
        )
    self._check_constants(ports)
    tensors = self._check_inputs(ports)
    if self.session is None or self._session_device != self._target_device():
        self.prepare_inference()
    device = self._session_device
    assert device is not None
    batch = tensors[0].shape[0] if tensors else 1
    runs = [self._run_one([t[i : i + 1] for t in tensors], device) for i in range(batch)]
    return {
        entry["name"]: torch.cat([run[k] for run in runs], dim=0)
        for k, entry in enumerate(self._outputs)
    }
```

`GaussianMixtureClusterer`modelcuvis_ai.node.clustering.gmmCluster pixel spectra with a Gaussian mixture model.classhsistatefultorch

#### GaussianMixtureClusterer

```python
GaussianMixtureClusterer(
    n_components=3,
    covariance_type="full",
    reg_covar=1e-06,
    max_iter=100,
    n_init=1,
    random_state=0,
    **kwargs,
)
```

Bases: `_StatisticalFitNode`

Cluster pixel spectra with a Gaussian mixture model.

The node is fitted once via `statistical_initialization` (scikit-learn's `GaussianMixture`). The means, mixture weights, and Cholesky factors of the precision matrices fully determine the Gaussian log-probabilities, so they are frozen as torch buffers and the forward pass needs no sklearn.

Only `covariance_type="full"` is supported: the torch forward assumes a `[K, C, C]` Cholesky factor, so `__init__` rejects any other value with `ValueError` rather than failing later at inference.

Parameters:

| Name              | Type    | Description                                                                                                                | Default  |
| ----------------- | ------- | -------------------------------------------------------------------------------------------------------------------------- | -------- |
| `n_components`    | `int`   | Number of mixture components (default: 3).                                                                                 | `3`      |
| `covariance_type` | `str`   | scikit-learn covariance parametrization; only "full" is supported and any other value raises ValueError (default: "full"). | `'full'` |
| `reg_covar`       | `float` | Non-negative regularization added to the covariance diagonals at fit for numerical stability (default: 1e-6).              | `1e-06`  |
| `max_iter`        | `int`   | Maximum EM iterations at fit (default: 100).                                                                               | `100`    |
| `n_init`          | `int`   | Number of seeded EM re-initializations at fit (default: 1).                                                                | `1`      |
| `random_state`    | `int`   | Seed for the sklearn fit, for reproducible parameters (default: 0).                                                        | `0`      |
| `**kwargs`        | `Any`   | Forwarded to \_StatisticalFitNode (max_fit_pixels, fit_seed) and the Node base.                                            | `{}`     |

Attributes:

| Name              | Type     | Description                                                                              |
| ----------------- | -------- | ---------------------------------------------------------------------------------------- |
| `means`           | `Tensor` | Component means, shape [K, C] after fit.                                                 |
| `precisions_chol` | `Tensor` | Cholesky factors of the precision matrices, shape [K, C, C] after fit (full covariance). |
| `weights`         | `Tensor` | Mixture weights, shape [K] after fit; sum to 1.                                          |

Store mixture hyperparameters and register the fitted-state buffers.

Source code in `cuvis_ai/node/clustering/gmm.py`

```python
def __init__(
    self,
    n_components: int = 3,
    covariance_type: str = "full",
    reg_covar: float = 1e-6,
    max_iter: int = 100,
    n_init: int = 1,
    random_state: int = 0,
    **kwargs: Any,
) -> None:
    """Store mixture hyperparameters and register the fitted-state buffers."""
    self.n_components = int(n_components)
    self.covariance_type = str(covariance_type)
    if self.covariance_type != "full":
        raise ValueError(
            "GaussianMixtureClusterer only supports covariance_type='full'; "
            f"got {self.covariance_type!r}. Other parametrizations produce a "
            "differently shaped precisions_cholesky_ that the torch forward "
            "cannot evaluate."
        )
    self.reg_covar = require_finite("reg_covar", reg_covar)
    self.max_iter = int(max_iter)
    self.n_init = int(n_init)
    self.random_state = int(random_state)
    for name, floor in (("n_components", 1), ("max_iter", 0), ("n_init", 1)):
        if getattr(self, name) < floor:
            raise ValueError(f"{name} must be >= {floor}, got {getattr(self, name)}")
    _require_sklearn_seed(self.random_state)
    super().__init__(
        n_components=self.n_components,
        covariance_type=self.covariance_type,
        reg_covar=self.reg_covar,
        max_iter=self.max_iter,
        n_init=self.n_init,
        random_state=self.random_state,
        **kwargs,
    )
    self.register_buffer("means", torch.zeros(0, dtype=torch.float32))
    self.register_buffer("precisions_chol", torch.zeros(0, dtype=torch.float32))
    self.register_buffer("weights", torch.zeros(0, dtype=torch.float32))
```

##### forward

```python
forward(cube, **_)
```

Evaluate the mixture posterior for every pixel.

Parameters:

| Name   | Type     | Description                                                      | Default    |
| ------ | -------- | ---------------------------------------------------------------- | ---------- |
| `cube` | `Tensor` | Input hyperspectral cube [B, H, W, C].                           | *required* |
| `**_`  | `Any`    | Additional unused keyword arguments (e.g. the pipeline context). | `{}`       |

Returns:

| Type                | Description                                                                                                                                                                             |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `dict[str, Tensor]` | class_mask int32 [B, H, W] (argmax component), abundances float32 [B, H, W, K] (responsibilities, sum to 1 over K), and scores float32 [B, H, W, 1] (per-pixel mixture log-likelihood). |

Source code in `cuvis_ai/node/clustering/gmm.py`

```python
@torch.no_grad()
def forward(self, cube: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    """Evaluate the mixture posterior for every pixel.

    Parameters
    ----------
    cube : torch.Tensor
        Input hyperspectral cube ``[B, H, W, C]``.
    **_ : Any
        Additional unused keyword arguments (e.g. the pipeline ``context``).

    Returns
    -------
    dict[str, torch.Tensor]
        ``class_mask`` int32 ``[B, H, W]`` (argmax component),
        ``abundances`` float32 ``[B, H, W, K]`` (responsibilities, sum to 1
        over K), and ``scores`` float32 ``[B, H, W, 1]`` (per-pixel mixture
        log-likelihood).
    """
    self._require_initialized()
    B, H, W, C = cube.shape
    K = self.weights.shape[0]
    flat = cube.reshape(-1, C).to(torch.float32)

    log_weighted = self._estimate_weighted_log_prob(flat)  # [P, K]
    log_norm = torch.logsumexp(log_weighted, dim=1)  # [P]
    log_resp = log_weighted - log_norm.unsqueeze(1)  # [P, K]

    class_mask = log_weighted.argmax(dim=1).reshape(B, H, W).to(torch.int32)
    abundances = torch.exp(log_resp).reshape(B, H, W, K).to(torch.float32)
    scores = log_norm.reshape(B, H, W, 1).to(torch.float32)
    return {"class_mask": class_mask, "abundances": abundances, "scores": scores}
```

`KMeansClusterer`modelcuvis_ai.node.clustering.kmeansPartition pixel spectra into `n_clusters` groups by nearest centroid.classhsistatefultorch

#### KMeansClusterer

```python
KMeansClusterer(
    n_clusters=8,
    init="k-means++",
    n_init=10,
    max_iter=300,
    random_state=0,
    **kwargs,
)
```

Bases: `_StatisticalFitNode`

Partition pixel spectra into `n_clusters` groups by nearest centroid.

The node is fitted once via `statistical_initialization` (scikit-learn's `KMeans`); the resulting centroids are stored as a torch buffer. At inference each pixel is assigned to its nearest centroid in Euclidean space, emitting the 0-based cluster id and the distance to that centroid.

Cluster ids are emitted directly in the range `0 .. n_clusters - 1` (no background / `-1` sentinel is used). The fitted centroids are also emitted on the `spectral_signature` port, in the `[K, 1, 1, C]` layout `SpectralAngleMapper.spectral_signature` reads, so a pipeline can wire them in directly as spectral angle references.

Parameters:

| Name           | Type  | Description                                                                     | Default       |
| -------------- | ----- | ------------------------------------------------------------------------------- | ------------- |
| `n_clusters`   | `int` | Number of clusters to fit (default: 8).                                         | `8`           |
| `init`         | `str` | scikit-learn KMeans initialization method (default: "k-means++").               | `'k-means++'` |
| `n_init`       | `int` | Number of seeded re-initializations sklearn runs at fit (default: 10).          | `10`          |
| `max_iter`     | `int` | Maximum Lloyd iterations per run (default: 300).                                | `300`         |
| `random_state` | `int` | Seed for the sklearn fit, for reproducible centroids (default: 0).              | `0`           |
| `**kwargs`     | `Any` | Forwarded to \_StatisticalFitNode (max_fit_pixels, fit_seed) and the Node base. | `{}`          |

Attributes:

| Name        | Type     | Description                                                                                 |
| ----------- | -------- | ------------------------------------------------------------------------------------------- |
| `centroids` | `Tensor` | Fitted cluster centers, shape [n_clusters, C] after fit; a length-0 placeholder before fit. |

Store K-means hyperparameters and register the centroid buffer.

Source code in `cuvis_ai/node/clustering/kmeans.py`

```python
def __init__(
    self,
    n_clusters: int = 8,
    init: str = "k-means++",
    n_init: int = 10,
    max_iter: int = 300,
    random_state: int = 0,
    **kwargs: Any,
) -> None:
    """Store K-means hyperparameters and register the centroid buffer."""
    self.n_clusters = int(n_clusters)
    self.init = str(init)
    self.n_init = int(n_init)
    self.max_iter = int(max_iter)
    self.random_state = int(random_state)
    for name in ("n_clusters", "n_init", "max_iter"):
        if getattr(self, name) < 1:
            raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
    if self.init not in _INITS:
        raise ValueError(f"init must be one of {_INITS}, got {self.init!r}")
    _require_sklearn_seed(self.random_state)
    super().__init__(
        n_clusters=self.n_clusters,
        init=self.init,
        n_init=self.n_init,
        max_iter=self.max_iter,
        random_state=self.random_state,
        **kwargs,
    )
    self.register_buffer("centroids", torch.zeros(0, dtype=torch.float32))
```

##### forward

```python
forward(cube, **_)
```

Assign each pixel to its nearest centroid.

Parameters:

| Name   | Type     | Description                                                      | Default    |
| ------ | -------- | ---------------------------------------------------------------- | ---------- |
| `cube` | `Tensor` | Input hyperspectral cube [B, H, W, C].                           | *required* |
| `**_`  | `Any`    | Additional unused keyword arguments (e.g. the pipeline context). | `{}`       |

Returns:

| Type                | Description                                                                                                                                                                                                 |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `dict[str, Tensor]` | class_mask int32 [B, H, W] (0-based cluster id), scores float32 [B, H, W, 1] (distance to the assigned centroid), and spectral_signature float32 [K, 1, 1, C] (the fitted centroids, on the cube's device). |

Source code in `cuvis_ai/node/clustering/kmeans.py`

```python
@torch.no_grad()
def forward(self, cube: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    """Assign each pixel to its nearest centroid.

    Parameters
    ----------
    cube : torch.Tensor
        Input hyperspectral cube ``[B, H, W, C]``.
    **_ : Any
        Additional unused keyword arguments (e.g. the pipeline ``context``).

    Returns
    -------
    dict[str, torch.Tensor]
        ``class_mask`` int32 ``[B, H, W]`` (0-based cluster id),
        ``scores`` float32 ``[B, H, W, 1]`` (distance to the assigned
        centroid), and ``spectral_signature`` float32 ``[K, 1, 1, C]`` (the fitted
        centroids, on the cube's device).
    """
    self._require_initialized()
    B, H, W, C = cube.shape
    centroids = self.centroids.to(device=cube.device, dtype=torch.float32)
    flat = cube.reshape(-1, C).to(torch.float32)
    d = torch.cdist(flat, centroids)
    class_mask = d.argmin(dim=1).reshape(B, H, W).to(torch.int32)
    scores = d.min(dim=1).values.reshape(B, H, W, 1).to(torch.float32)
    k = centroids.shape[0]
    return {
        "class_mask": class_mask,
        "scores": scores,
        # A copy: on the buffer's own device and dtype .to() returns the buffer itself, and a
        # downstream in-place edit of the references must not reach the fitted centroids.
        "spectral_signature": centroids.reshape(k, 1, 1, C).clone(),
    }
```

`LADGlobal`modelcuvis_ai.node.anomaly.lad_detectorLaplacian Anomaly Detector (global), variant 'C' (Cauchy), port-based.anomhsilearnnumpy

#### LADGlobal

```python
LADGlobal(
    num_channels,
    eps=1e-08,
    normalize_laplacian=True,
    use_numpy_laplacian=True,
    **kwargs,
)
```

Bases: `Node`

Laplacian Anomaly Detector (global), variant 'C' (Cauchy), port-based.

It follows the mathematical definition of the classic LAD detector and exposes a port-based interface compatible with `CuvisPipeline`, `StatisticalTrainer`, and `GradientTrainer`.

Ports

INPUT_SPECS `data` : float32, shape (-1, -1, -1, -1) Input hyperspectral cube in BHWC format. OUTPUT_SPECS `scores` : float32, shape (-1, -1, -1, 1) Per pixel anomaly scores in BHW1 format.

Parameters:

| Name                  | Type    | Description                                                                                                                                       | Default |
| --------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `eps`                 | `float` | Small epsilon value for numerical stability in Laplacian construction.                                                                            | `1e-8`  |
| `normalize_laplacian` | `bool`  | If True, applies symmetric normalization: L = D^{-½} (D - A) D^{-½}. If False, uses unnormalized Laplacian: L = D - A.                            | `True`  |
| `use_numpy_laplacian` | `bool`  | If True, constructs the Laplacian matrix using NumPy (float64, 1e-12 eps) for parity with reference implementations. If False, uses pure PyTorch. | `True`  |

Training

After statistical initialization via `statistical_initialization()`, the node can be made trainable by calling `unfreeze()`. This converts the mean `M` and Laplacian `L` buffers to trainable `nn.Parameter` objects, enabling gradient-based fine-tuning.

Example

> > > lad = LADGlobal(num_channels=61) stat_trainer = StatisticalTrainer(pipeline=pipeline, datamodule=datamodule) stat_trainer.fit() # Statistical initialization lad.unfreeze() # Enable gradient training grad_trainer = GradientTrainer(pipeline=pipeline, datamodule=datamodule, ...) grad_trainer.fit() # Gradient-based fine-tuning

Source code in `cuvis_ai/node/anomaly/lad_detector.py`

```python
def __init__(
    self,
    num_channels: int,
    eps: float = 1e-8,
    normalize_laplacian: bool = True,
    use_numpy_laplacian: bool = True,
    **kwargs: Any,
) -> None:
    eps = require_eps(eps)
    self.num_channels = int(num_channels)
    self.eps = float(eps)
    self.normalize_laplacian = bool(normalize_laplacian)
    self.use_numpy_laplacian = bool(use_numpy_laplacian)

    super().__init__(
        num_channels=self.num_channels,
        eps=self.eps,
        normalize_laplacian=self.normalize_laplacian,
        use_numpy_laplacian=self.use_numpy_laplacian,
        **kwargs,
    )

    self._welford = WelfordAccumulator(self.num_channels)
    # Model buffers
    self.register_buffer("M", torch.zeros(self.num_channels, dtype=torch.float64))  # (C,)
    self.register_buffer(
        "L", torch.zeros(self.num_channels, self.num_channels, dtype=torch.float64)
    )  # (C, C)
```

##### statistical_initialization

```python
statistical_initialization(input_stream)
```

Compute global mean M and Laplacian L from a port-based input stream.

Parameters:

| Name           | Type          | Description                                                                                           | Default    |
| -------------- | ------------- | ----------------------------------------------------------------------------------------------------- | ---------- |
| `input_stream` | `InputStream` | Iterator yielding dicts matching INPUT_SPECS. Expected format: {"data": tensor} where tensor is BHWC. | *required* |

Source code in `cuvis_ai/node/anomaly/lad_detector.py`

```python
def statistical_initialization(self, input_stream: InputStream) -> None:
    """Compute global mean M and Laplacian L from a port-based input stream.

    Parameters
    ----------
    input_stream : InputStream
        Iterator yielding dicts matching INPUT_SPECS.
        Expected format: ``{"data": tensor}`` where tensor is BHWC.
    """
    self.reset()

    for batch_data in input_stream:
        x = batch_data.get("data")
        if x is not None:
            self.update(x)

    if self._welford.count <= 0:
        raise RuntimeError("No samples provided to LADGlobal.statistical_initialization()")

    self.finalize()
    self._statistically_initialized = True
```

##### update

```python
update(batch_bhwc)
```

Update running mean statistics from a BHWC batch.

Source code in `cuvis_ai/node/anomaly/lad_detector.py`

```python
@torch.no_grad()
def update(self, batch_bhwc: torch.Tensor) -> None:
    """Update running mean statistics from a BHWC batch."""
    B, H, W, C = batch_bhwc.shape
    X = batch_bhwc.reshape(B * H * W, C)
    if X.shape[0] <= 0:
        return
    self._welford.update(X)
    self._statistically_initialized = False
```

##### finalize

```python
finalize()
```

Finalize mean and Laplacian from accumulated statistics.

Source code in `cuvis_ai/node/anomaly/lad_detector.py`

```python
@torch.no_grad()
def finalize(self) -> None:
    """Finalize mean and Laplacian from accumulated statistics."""
    if self._welford.count <= 0:
        raise RuntimeError("No samples accumulated for LADGlobal.finalize()")

    M = self._welford.mean.to(dtype=torch.float64)
    C = M.shape[0]
    a = M.mean()

    if self.use_numpy_laplacian:
        # NumPy implementation for exact parity with legacy version
        M_np = M.detach().cpu().numpy()
        A_abs = np.abs(M_np[:, None] - M_np[None, :])
        a_np = float(M_np.mean())
        A_np = 1.0 / (1.0 + (A_abs / (a_np + 1e-12)) ** 2)
        np.fill_diagonal(A_np, 0.0)
        D_np = np.diag(A_np.sum(axis=1))
        L_np = D_np - A_np

        if self.normalize_laplacian:
            d_np = np.diag(D_np)
            d_inv_sqrt_np = np.where(d_np > 0, 1.0 / (np.sqrt(d_np) + 1e-12), 0.0)
            D_inv_sqrt_np = np.diag(d_inv_sqrt_np)
            L_np = D_inv_sqrt_np @ L_np @ D_inv_sqrt_np

        L = torch.from_numpy(L_np).to(dtype=torch.float64, device=M.device)
    else:
        Mi = M.view(C, 1)
        Mj = M.view(1, C)
        denom = a + torch.tensor(1e-12, dtype=torch.float64, device=M.device)
        diff = torch.abs(Mi - Mj) / denom
        A = 1.0 / (1.0 + diff.pow(2))
        A.fill_diagonal_(0.0)

        D = torch.diag(A.sum(dim=1))
        L = D - A

        if self.normalize_laplacian:
            d = torch.diag(D)
            d_inv_sqrt = torch.where(
                d > 0,
                1.0 / torch.sqrt(d + torch.tensor(1e-12, dtype=torch.float64, device=M.device)),
                torch.zeros_like(d),
            )
            D_inv_sqrt = torch.diag(d_inv_sqrt)
            L = D_inv_sqrt @ L @ D_inv_sqrt

    self.M = M
    self.L = L
    self._statistically_initialized = True
```

##### reset

```python
reset()
```

Reset all statistics and model parameters to initial state.

Clears the Welford accumulator, the global mean (M) and the Laplacian matrix (L). After reset, the detector must be re-initialized via statistical_initialization() before inference.

Notes

Use this method to re-initialize the detector with different training data or when switching between different spectral distributions.

Source code in `cuvis_ai/node/anomaly/lad_detector.py`

```python
@torch.no_grad()
def reset(self) -> None:
    """Reset all statistics and model parameters to initial state.

    Clears the Welford accumulator, the global mean (M) and the Laplacian
    matrix (L). After reset, the detector must
    be re-initialized via statistical_initialization() before inference.

    Notes
    -----
    Use this method to re-initialize the detector with different training data
    or when switching between different spectral distributions.
    """
    self._welford.reset()
    self.M.zero_()
    self.L.zero_()
    self._statistically_initialized = False
```

##### forward

```python
forward(data, **_)
```

Compute LAD anomaly scores for a BHWC cube.

Parameters:

| Name   | Type     | Description                  | Default    |
| ------ | -------- | ---------------------------- | ---------- |
| `data` | `Tensor` | Input tensor in BHWC format. | *required* |

Returns:

| Type                | Description                                                  |
| ------------------- | ------------------------------------------------------------ |
| `dict[str, Tensor]` | Dictionary with key "scores" containing BHW1 anomaly scores. |

Source code in `cuvis_ai/node/anomaly/lad_detector.py`

```python
def forward(self, data: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    """Compute LAD anomaly scores for a BHWC cube.

    Parameters
    ----------
    data : torch.Tensor
        Input tensor in BHWC format.

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary with key ``"scores"`` containing BHW1 anomaly scores.
    """
    if self.M.numel() == 0 or self.L.numel() == 0 or not self._statistically_initialized:
        raise RuntimeError(
            "LADGlobal not finalized. Call statistical_initialization() before forward()."
        )

    B, H, W, C = data.shape
    N = H * W

    X = data.view(B, N, C)

    Xc = X - self.M.to(dtype=X.dtype)
    L = self.L.to(dtype=X.dtype)

    scores = torch.einsum("bnc,cd,bnd->bn", Xc, L, Xc).view(B, H, W).unsqueeze(-1)
    return {"scores": scores}
```

`LearnableChannelMixer`modelcuvis_ai.node.channel_mixerLearnable channel mixer for hyperspectral data reduction (DRCNN-style).dim-redhsilearnpretorch

#### LearnableChannelMixer

```python
LearnableChannelMixer(
    input_channels,
    output_channels,
    leaky_relu_negative_slope=0.01,
    use_bias=True,
    use_activation=True,
    normalize_output=True,
    inference_normalization="batchnorm_sigmoid",
    init_method="xavier",
    eps=1e-06,
    reduction_scheme=None,
    **kwargs,
)
```

Bases: `Node`

Learnable channel mixer for hyperspectral data reduction (DRCNN-style).

This node implements a learnable linear combination layer that reduces the number of spectral channels through spectral pixel-wise 1x1 convolutions. Based on the DRCNN approach, it uses:

- 1x1 convolution (linear combination across spectral dimension)
- Leaky ReLU activation (a=0.01)
- Bias parameters
- Optional PCA-based initialization

The mixer is designed to be trained end-to-end with a downstream model (e.g., AdaClip) while keeping the downstream model frozen. This allows the mixer to learn optimal spectral combinations for the specific task.

Parameters:

| Name                        | Type                                                                | Description                                                                                                                                                                                                                                                                            | Default                                                                                                                                                                                                                                                                                                                                                                                                                   |
| --------------------------- | ------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `input_channels`            | `int`                                                               | Number of input spectral channels (e.g., 61 for hyperspectral cube)                                                                                                                                                                                                                    | *required*                                                                                                                                                                                                                                                                                                                                                                                                                |
| `output_channels`           | `int`                                                               | Number of output channels (e.g., 3 for RGB compatibility)                                                                                                                                                                                                                              | *required*                                                                                                                                                                                                                                                                                                                                                                                                                |
| `leaky_relu_negative_slope` | `float`                                                             | Negative slope for Leaky ReLU activation (default: 0.01, as per DRCNN paper)                                                                                                                                                                                                           | `0.01`                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `use_bias`                  | `bool`                                                              | Whether to use bias parameters (default: True, as per DRCNN paper)                                                                                                                                                                                                                     | `True`                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `use_activation`            | `bool`                                                              | Whether to apply Leaky ReLU activation (default: True, as per DRCNN paper)                                                                                                                                                                                                             | `True`                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `normalize_output`          | `bool`                                                              | Whether to apply output normalization to [0, 1] range (default: True). During training this uses BatchNorm2d + sigmoid.                                                                                                                                                                | `True`                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `inference_normalization`   | `('batchnorm_sigmoid', 'per_frame_minmax', 'sigmoid_only', 'none')` | Inference-time normalization mode used when normalize_output=True. Training always uses batchnorm_sigmoid for consistency.                                                                                                                                                             | `"batchnorm_sigmoid"`                                                                                                                                                                                                                                                                                                                                                                                                     |
| `init_method`               | `('xavier', 'kaiming', 'pca', 'zeros')`                             | Weight initialization method (default: "xavier") "xavier": Xavier/Glorot uniform initialization "kaiming": Kaiming/He uniform initialization "pca": Initialize from PCA components (requires statistical_initialization) "zeros": Zero initialization (weights and bias start at zero) | `"xavier"`                                                                                                                                                                                                                                                                                                                                                                                                                |
| `eps`                       | `float`                                                             | Small constant for numerical stability (default: 1e-6)                                                                                                                                                                                                                                 | `1e-06`                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `reduction_scheme`          | \`list[int]                                                         | None\`                                                                                                                                                                                                                                                                                 | Multi-layer reduction scheme for gradual channel reduction (default: None). If None, uses single-layer reduction (input_channels → output_channels). If provided, must start with input_channels and end with output_channels. Example: [61, 16, 8, 3] means: Layer 1: 61 → 16 channels Layer 2: 16 → 8 channels Layer 3: 8 → 3 channels This matches the DRCNN paper's multi-layer architecture for better optimization. |

Attributes:

| Name         | Type                | Description                                             |
| ------------ | ------------------- | ------------------------------------------------------- |
| `conv`       | `Conv2d`            | 1x1 convolutional layer performing spectral mixing      |
| `activation` | `LeakyReLU or None` | Leaky ReLU activation function (if use_activation=True) |

Examples:

```pycon
>>> # Create mixer: 61 channels → 3 channels (single-layer)
>>> mixer = LearnableChannelMixer(
...     input_channels=61,
...     output_channels=3,
...     leaky_relu_negative_slope=0.01,
...     init_method="xavier"
... )
>>>
>>> # Create mixer with multi-layer reduction (matches DRCNN paper)
>>> mixer = LearnableChannelMixer(
...     input_channels=61,
...     output_channels=3,
...     reduction_scheme=[61, 16, 8, 3],  # Gradual reduction
...     leaky_relu_negative_slope=0.01,
...     init_method="xavier"
... )
>>>
>>> # Optional: Initialize from PCA
>>> # mixer.statistical_initialization(input_stream)
>>>
>>> # Enable gradient training
>>> mixer.unfreeze()
>>>
>>> # Forward pass: [B, H, W, 61] → [B, H, W, 3]
>>> output = mixer.forward(data=hsi_cube)
>>> rgb_like = output["rgb"]  # [B, H, W, 3]
```

Source code in `cuvis_ai/node/channel_mixer.py`

```python
def __init__(
    self,
    input_channels: int,
    output_channels: int,
    leaky_relu_negative_slope: float = 0.01,
    use_bias: bool = True,
    use_activation: bool = True,
    normalize_output: bool = True,
    inference_normalization: Literal[
        "batchnorm_sigmoid", "per_frame_minmax", "sigmoid_only", "none"
    ] = "batchnorm_sigmoid",
    init_method: Literal["xavier", "kaiming", "pca", "zeros"] = "xavier",
    eps: float = 1e-6,
    reduction_scheme: list[int] | None = None,
    **kwargs,
) -> None:
    if int(input_channels) < 1:
        raise ValueError(f"input_channels must be >= 1, got {input_channels}")
    if int(output_channels) < 1:
        raise ValueError(f"output_channels must be >= 1, got {output_channels}")
    eps = require_eps(eps)
    self.input_channels = input_channels
    self.output_channels = output_channels
    self.leaky_relu_negative_slope = leaky_relu_negative_slope
    self.use_bias = use_bias
    self.use_activation = use_activation
    self.normalize_output = normalize_output
    self.inference_normalization = str(inference_normalization)
    self.init_method = init_method
    self.eps = eps
    valid_norm_modes = {"batchnorm_sigmoid", "per_frame_minmax", "sigmoid_only", "none"}
    if self.inference_normalization not in valid_norm_modes:
        raise ValueError(
            f"inference_normalization must be one of {sorted(valid_norm_modes)}, "
            f"got '{self.inference_normalization}'"
        )

    # Determine reduction scheme: if None, use single-layer (backward compatible)
    # If provided, use multi-layer gradual reduction (e.g., [61, 16, 8, 3])
    if reduction_scheme is None:
        reduction_scheme = [input_channels, output_channels]
    else:
        # Validate reduction scheme
        if reduction_scheme[0] != input_channels:
            raise ValueError(
                f"First element of reduction_scheme must match input_channels: "
                f"got {reduction_scheme[0]}, expected {input_channels}"
            )
        if reduction_scheme[-1] != output_channels:
            raise ValueError(
                f"Last element of reduction_scheme must match output_channels: "
                f"got {reduction_scheme[-1]}, expected {output_channels}"
            )
        if len(reduction_scheme) < 2:
            raise ValueError(
                f"reduction_scheme must have at least 2 elements, got {len(reduction_scheme)}"
            )
        if any(int(size) < 1 for size in reduction_scheme):
            raise ValueError(f"reduction_scheme sizes must be >= 1, got {reduction_scheme}")

    self.reduction_scheme = reduction_scheme
    self.num_layers = len(reduction_scheme) - 1  # Number of reduction layers

    super().__init__(
        input_channels=input_channels,
        output_channels=output_channels,
        leaky_relu_negative_slope=leaky_relu_negative_slope,
        use_bias=use_bias,
        use_activation=use_activation,
        normalize_output=normalize_output,
        inference_normalization=self.inference_normalization,
        init_method=init_method,
        eps=eps,
        reduction_scheme=reduction_scheme,
        **kwargs,
    )

    # Create multi-layer reduction architecture (as per DRCNN paper)
    # Each layer performs: C_in → C_out reduction via 1x1 convolution
    self.convs = nn.ModuleList()
    for i in range(self.num_layers):
        in_ch = reduction_scheme[i]
        out_ch = reduction_scheme[i + 1]
        conv = nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=use_bias,
        )
        self.convs.append(conv)

    # Output normalization: BatchNorm + sigmoid replaces per-image min-max
    # BatchNorm tracks running mean/var during training → consistent normalization at eval
    if self.normalize_output:
        self.output_bn = nn.BatchNorm2d(output_channels, affine=True)

    # Leaky ReLU activation (as per DRCNN paper)
    # Note: Leaky ReLU with a=0.01 can be very aggressive, killing most negative values
    # Consider using a higher value (e.g., 0.1) or removing activation if issues occur
    if use_activation:
        self.activation = nn.LeakyReLU(negative_slope=leaky_relu_negative_slope)
    else:
        self.activation = None

    # Initialize weights based on method
    self._initialize_weights()
```

##### requires_initial_fit

```python
requires_initial_fit
```

Whether this node requires statistical initialization.

##### statistical_initialization

```python
statistical_initialization(input_stream)
```

Initialize mixer weights from PCA components.

This method computes PCA on the input data and initializes the mixer weights to the top principal components. This provides a good starting point for gradient-based optimization.

Parameters:

| Name           | Type          | Description                                                                                                                        | Default    |
| -------------- | ------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `input_stream` | `InputStream` | Iterator yielding dicts matching INPUT_SPECS (port-based format) Expected format: {"data": tensor} where tensor is [B, H, W, C_in] | *required* |

Notes

This method is only used when init_method="pca". For other initialization methods, weights are set in **init**.

Source code in `cuvis_ai/node/channel_mixer.py`

```python
def statistical_initialization(self, input_stream: InputStream) -> None:
    """Initialize mixer weights from PCA components.

    This method computes PCA on the input data and initializes the mixer weights
    to the top principal components. This provides a good starting point for
    gradient-based optimization.

    Parameters
    ----------
    input_stream : InputStream
        Iterator yielding dicts matching INPUT_SPECS (port-based format)
        Expected format: {"data": tensor} where tensor is [B, H, W, C_in]

    Notes
    -----
    This method is only used when init_method="pca". For other initialization
    methods, weights are set in __init__.
    """
    if self.init_method != "pca":
        return  # No statistical initialization needed

    acc = WelfordAccumulator(self.input_channels, track_covariance=True)
    for batch_data in input_stream:
        x = batch_data["data"]
        if x is not None:
            flat = x.reshape(-1, x.shape[-1])  # [B*H*W, C]
            acc.update(flat)

    if acc.count == 0:
        raise ValueError("No data provided for PCA initialization")

    cov = acc.cov.to(torch.float64)  # [C_in, C_in]

    # Eigen decomposition (equivalent to SVD on centered data)
    eigenvalues, eigenvectors = torch.linalg.eigh(cov)
    eigenvalues = eigenvalues.flip(0)
    eigenvectors = eigenvectors.flip(1)

    # For multi-layer, initialize only the first layer with PCA
    # Subsequent layers use xavier initialization (already done in _initialize_weights)
    first_layer_out_channels = self.reduction_scheme[1]

    n_components = min(first_layer_out_channels, eigenvectors.shape[1])
    components = eigenvectors[:, :n_components].T.float()  # [n_components, C_in]

    # If we need more output channels than components, pad with zeros
    if n_components < first_layer_out_channels:
        padding = torch.zeros(
            first_layer_out_channels - n_components,
            self.input_channels,
            device=components.device,
            dtype=components.dtype,
        )
        components = torch.cat([components, padding], dim=0)

    # Set weights for first layer: conv weight shape is [C_out, C_in, 1, 1]
    # We need to transpose components: [C_out, C_in]
    with torch.no_grad():
        self.convs[0].weight.data = components.view(
            first_layer_out_channels, self.input_channels, 1, 1
        )

    self._statistically_initialized = True
```

##### freeze

```python
freeze()
```

Disable gradient-based training of mixer weights.

Source code in `cuvis_ai/node/channel_mixer.py`

```python
def freeze(self) -> None:
    """Disable gradient-based training of mixer weights."""
    for conv in self.convs:
        for param in conv.parameters():
            param.requires_grad = False
    super().freeze()
```

##### unfreeze

```python
unfreeze()
```

Enable gradient-based training of mixer weights.

Source code in `cuvis_ai/node/channel_mixer.py`

```python
def unfreeze(self) -> None:
    """Enable gradient-based training of mixer weights."""
    for conv in self.convs:
        for param in conv.parameters():
            param.requires_grad = True
    super().unfreeze()
```

##### forward

```python
forward(data, context=None, **_)
```

Apply learnable channel mixing to input.

Parameters:

| Name      | Type      | Description                                         | Default    |
| --------- | --------- | --------------------------------------------------- | ---------- |
| `data`    | `Tensor`  | Input tensor [B, H, W, C_in] in BHWC format         | *required* |
| `context` | `Context` | Execution context with epoch, batch_idx, stage info | `None`     |

Returns:

| Type                | Description                                                            |
| ------------------- | ---------------------------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "rgb" key containing reduced channels [B, H, W, C_out] |

Source code in `cuvis_ai/node/channel_mixer.py`

```python
def forward(self, data: Tensor, context: Context | None = None, **_: Any) -> dict[str, Tensor]:
    """Apply learnable channel mixing to input.

    Parameters
    ----------
    data : Tensor
        Input tensor [B, H, W, C_in] in BHWC format
    context : Context, optional
        Execution context with epoch, batch_idx, stage info

    Returns
    -------
    dict[str, Tensor]
        Dictionary with "rgb" key containing reduced channels [B, H, W, C_out]
    """
    B, H, W, C_in = data.shape

    # Validate input channels
    if C_in != self.input_channels:
        raise ValueError(
            f"Expected {self.input_channels} input channels, got {C_in}. "
            f"Input shape: {data.shape}"
        )

    # Convert from BHWC to BCHW for Conv2d
    data_bchw = data.permute(0, 3, 1, 2)  # [B, C_in, H, W]

    # Apply multi-layer reduction (as per DRCNN paper)
    # Each layer: 1x1 conv → Leaky ReLU (if enabled)
    mixed = data_bchw
    for i, conv in enumerate(self.convs):
        # Apply 1x1 convolution (spectral mixing)
        mixed = conv(mixed)  # [B, C_out_i, H, W]

        # Apply Leaky ReLU activation if enabled (except after last layer if we normalize)
        # For multi-layer, we apply activation after each layer except the last
        # The last layer's output will be normalized, so we skip activation there if normalize_output=True
        if self.activation is not None:
            if i < len(self.convs) - 1 or not self.normalize_output:
                mixed = self.activation(mixed)

    # Apply output normalization while still in BCHW format.
    if self.normalize_output:
        norm_mode = "batchnorm_sigmoid"
        if context is not None and context.stage == ExecutionStage.INFERENCE:
            norm_mode = self.inference_normalization

        if norm_mode == "batchnorm_sigmoid":
            mixed = self.output_bn(mixed)  # BatchNorm2d: BCHW -> BCHW
            mixed = torch.sigmoid(mixed)  # Map to (0, 1)
        elif norm_mode == "per_frame_minmax":
            mixed = self._per_frame_minmax_bchw(mixed)
        elif norm_mode == "sigmoid_only":
            mixed = torch.sigmoid(mixed)
        elif norm_mode == "none":
            pass
        else:
            raise RuntimeError(f"Unsupported inference_normalization mode: {norm_mode}")

    # Convert back from BCHW to BHWC
    mixed_bhwc = mixed.permute(0, 2, 3, 1)  # [B, H, W, C_out]

    last_layer_weights = self.convs[-1].weight.squeeze(-1).squeeze(-1)
    return {"rgb": mixed_bhwc, "weights": last_layer_weights}
```

`NMFUnmixing`modelcuvis_ai.node.unmixing.nmfBlind unmixing: learn endmembers by NMF, then solve per-pixel abundances.hsistatefultorch

#### NMFUnmixing

```python
NMFUnmixing(
    n_components=3,
    init="nndsvda",
    beta_loss="frobenius",
    max_iter=300,
    random_state=0,
    **kwargs,
)
```

Bases: `_StatisticalFitNode`

Blind unmixing: learn endmembers by NMF, then solve per-pixel abundances.

During `statistical_initialization` the node fits :class:`sklearn.decomposition.NMF` on the collected training pixels and stores the learned components `[K, C]` as a frozen buffer. At inference it solves `min_{x >= 0} ||A x - b||` per pixel against those frozen endmembers (`A = endmembers.T`) with batched projected-gradient descent, emitting abundances, the learned endmembers, the per-pixel reconstruction residual, and a 1-based argmax class mask.

Parameters:

| Name           | Type  | Description                                                                                                      | Default       |
| -------------- | ----- | ---------------------------------------------------------------------------------------------------------------- | ------------- |
| `n_components` | `int` | Number of endmembers K to learn (default: 3).                                                                    | `3`           |
| `init`         | `str` | sklearn NMF initialization scheme (default: "nndsvda").                                                          | `'nndsvda'`   |
| `beta_loss`    | `str` | sklearn NMF beta-divergence loss (default: "frobenius").                                                         | `'frobenius'` |
| `max_iter`     | `int` | Maximum sklearn NMF solver iterations at fit time (default: 300).                                                | `300`         |
| `random_state` | `int` | Seed for the sklearn NMF solver (default: 0).                                                                    | `0`           |
| `**kwargs`     | `Any` | Forwarded to :class:cuvis_ai.node.\_statistical_fit.\_StatisticalFitNode, including max_fit_pixels and fit_seed. | `{}`          |

Source code in `cuvis_ai/node/unmixing/nmf.py`

```python
def __init__(
    self,
    n_components: int = 3,
    init: str = "nndsvda",
    beta_loss: str = "frobenius",
    max_iter: int = 300,
    random_state: int = 0,
    **kwargs: Any,
) -> None:
    self.n_components = int(n_components)
    self.init = str(init)
    self.beta_loss = str(beta_loss)
    self.max_iter = int(max_iter)
    self.random_state = int(random_state)
    for name in ("n_components", "max_iter"):
        if getattr(self, name) < 1:
            raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
    if self.init not in _INITS:
        raise ValueError(f"init must be one of {_INITS}, got {self.init!r}")
    if self.beta_loss not in _BETA_LOSSES:
        raise ValueError(f"beta_loss must be one of {_BETA_LOSSES}, got {self.beta_loss!r}")
    _require_sklearn_seed(self.random_state)
    super().__init__(
        n_components=self.n_components,
        init=self.init,
        beta_loss=self.beta_loss,
        max_iter=self.max_iter,
        random_state=self.random_state,
        **kwargs,
    )
    # Placeholder; resized to [K, C] at fit time and on checkpoint reload.
    self.register_buffer("endmembers_buf", torch.zeros(0, dtype=torch.float32))
```

##### forward

```python
forward(cube, **_)
```

Solve per-pixel abundances against the frozen learned endmembers.

Parameters:

| Name   | Type     | Description                      | Default    |
| ------ | -------- | -------------------------------- | ---------- |
| `cube` | `Tensor` | Hyperspectral cube [B, H, W, C]. | *required* |

Returns:

| Type                | Description                                                                                                          |
| ------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `dict[str, Tensor]` | abundances [B, H, W, K], endmembers [K, C], scores (reconstruction residual) [B, H, W, 1], and class_mask [B, H, W]. |

Source code in `cuvis_ai/node/unmixing/nmf.py`

```python
def forward(self, cube: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    """Solve per-pixel abundances against the frozen learned endmembers.

    Parameters
    ----------
    cube : torch.Tensor
        Hyperspectral cube ``[B, H, W, C]``.

    Returns
    -------
    dict[str, torch.Tensor]
        ``abundances`` ``[B, H, W, K]``, ``endmembers`` ``[K, C]``,
        ``scores`` (reconstruction residual) ``[B, H, W, 1]``, and
        ``class_mask`` ``[B, H, W]``.
    """
    self._require_initialized()
    if cube.ndim != 4:
        raise ValueError(f"Expected cube with shape [B, H, W, C], got {tuple(cube.shape)}")

    _batch, height, width, channels = cube.shape
    endmembers = self.endmembers_buf.to(dtype=cube.dtype, device=cube.device)  # [K, C]
    components = endmembers.shape[0]
    if endmembers.shape[1] != channels:
        raise ValueError(
            f"Learned endmember channels {endmembers.shape[1]} do not match "
            f"cube channels {channels}."
        )

    a = endmembers.transpose(0, 1)  # [C, K]
    outputs: list[torch.Tensor] = []
    residuals: list[torch.Tensor] = []
    for frame in cube:
        b = frame.reshape(-1, channels)  # [P, C]
        x = nnls_batch(a, b, max_iter=_FORWARD_NNLS_ITERS, tol=1e-6)  # [P, K]
        outputs.append(x.reshape(height, width, components))
        residuals.append(reconstruction_residual(a, x, b).reshape(height, width, 1))

    abundances = torch.stack(outputs, dim=0)  # [B, H, W, K]
    scores = torch.stack(residuals, dim=0)  # [B, H, W, 1]
    class_mask = (abundances.argmax(dim=-1) + 1).to(torch.int32)  # [B, H, W]

    return {
        "abundances": abundances,
        "endmembers": endmembers,
        "scores": scores,
        "class_mask": class_mask,
    }
```

`NNLSUnmixing`modelcuvis_ai.node.unmixing.nnlsUnmix each pixel into non-negative abundances of known endmembers.hsitorch

#### NNLSUnmixing

```python
NNLSUnmixing(
    max_iter=500, tol=1e-06, min_total=0.0, **kwargs
)
```

Bases: `Node`

Unmix each pixel into non-negative abundances of known endmembers.

Given a hyperspectral cube `[B, H, W, C]` and a set of `K` endmember spectra `[K, C]`, solve `min_{x >= 0} ||A x - b||` for every pixel, where `A = endmembers.T` has shape `[C, K]` and `b` is the pixel spectrum. The solve runs as batched projected-gradient descent, so the node is stateless and runs entirely in torch on the inputs' device.

Only non-negativity (ANC) is enforced, not sum-to-one (ASC): abundances are not constrained to sum to 1 (this is not FCLS).

Parameters:

| Name        | Type    | Description                                                                                                                     | Default |
| ----------- | ------- | ------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `max_iter`  | `int`   | Maximum projected-gradient iterations per forward call (default: 500). Close or collinear endmembers may need more to converge. | `500`   |
| `tol`       | `float` | Early-stop threshold on the per-iteration update norm (default: 1e-6).                                                          | `1e-06` |
| `min_total` | `float` | Pixels whose summed abundance falls below this value are labelled background (class 0) in class_mask (default: 0.0).            | `0.0`   |
| `**kwargs`  | `Any`   | Forwarded to :class:cuvis_ai_core.node.Node.                                                                                    | `{}`    |

Source code in `cuvis_ai/node/unmixing/nnls.py`

```python
def __init__(
    self,
    max_iter: int = 500,
    tol: float = 1e-6,
    min_total: float = 0.0,
    **kwargs: Any,
) -> None:
    self.max_iter = int(max_iter)
    self.tol = float(tol)
    self.min_total = float(min_total)
    super().__init__(
        max_iter=self.max_iter,
        tol=self.tol,
        min_total=self.min_total,
        **kwargs,
    )
```

##### forward

```python
forward(cube, endmembers, **_)
```

Solve per-pixel non-negative least squares against the endmembers.

Parameters:

| Name         | Type     | Description                      | Default    |
| ------------ | -------- | -------------------------------- | ---------- |
| `cube`       | `Tensor` | Hyperspectral cube [B, H, W, C]. | *required* |
| `endmembers` | `Tensor` | Endmember spectra [K, C].        | *required* |

Returns:

| Type                | Description                                                                        |
| ------------------- | ---------------------------------------------------------------------------------- |
| `dict[str, Tensor]` | abundances [B, H, W, K], scores (residual) [B, H, W, 1], and class_mask [B, H, W]. |

Source code in `cuvis_ai/node/unmixing/nnls.py`

```python
def forward(
    self, cube: torch.Tensor, endmembers: torch.Tensor, **_: Any
) -> dict[str, torch.Tensor]:
    """Solve per-pixel non-negative least squares against the endmembers.

    Parameters
    ----------
    cube : torch.Tensor
        Hyperspectral cube ``[B, H, W, C]``.
    endmembers : torch.Tensor
        Endmember spectra ``[K, C]``.

    Returns
    -------
    dict[str, torch.Tensor]
        ``abundances`` ``[B, H, W, K]``, ``scores`` (residual) ``[B, H, W, 1]``,
        and ``class_mask`` ``[B, H, W]``.
    """
    if cube.ndim != 4:
        raise ValueError(f"Expected cube with shape [B, H, W, C], got {tuple(cube.shape)}")
    if endmembers.ndim != 2:
        raise ValueError(
            f"Expected endmembers with shape [K, C], got {tuple(endmembers.shape)}"
        )

    batch, height, width, channels = cube.shape
    components = endmembers.shape[0]
    if endmembers.shape[1] != channels:
        raise ValueError(
            f"Endmember channels {endmembers.shape[1]} do not match cube channels {channels}."
        )

    endmembers = endmembers.to(dtype=cube.dtype, device=cube.device)
    a = endmembers.transpose(0, 1)  # [C, K]
    b = cube.reshape(-1, channels)  # [P, C]

    x = nnls_batch(a, b, max_iter=self.max_iter, tol=self.tol)  # [P, K]
    residual = reconstruction_residual(a, x, b)  # [P]

    abundances = x.reshape(batch, height, width, components)
    scores = residual.reshape(batch, height, width, 1)

    totals = x.sum(dim=1)  # [P]
    class_idx = x.argmax(dim=1) + 1  # [P], 1-based
    class_idx = class_idx.masked_fill(totals < self.min_total, 0)
    class_mask = class_idx.reshape(batch, height, width).to(torch.int32)

    return {
        "abundances": abundances,
        "scores": scores,
        "class_mask": class_mask,
    }
```

`OSNetExtractor`deepeiou[↗](https://github.com/cubert-hyperspectral/cuvis-ai-deepeiou "Open plugin repo")modelcuvis_ai_deepeiou.nodeOSNet x1.0 feature extractor (512-dim embeddings).batchedembimginferlearnrgbtorch

OSNet x1.0 feature extractor (512-dim embeddings).

Inputs

| Port    | Dtype     | Shape             | Description                                      |
| ------- | --------- | ----------------- | ------------------------------------------------ |
| `crops` | `float32` | `[-1, 3, -1, -1]` | Normalized crops [N, 3, crop_h, crop_w] in NCHW. |

Outputs

| Port         | Dtype     | Shape          | Description                         |
| ------------ | --------- | -------------- | ----------------------------------- |
| `embeddings` | `float32` | `[-1, -1, -1]` | L2-normalised embeddings [B, N, D]. |

[View plugin repo (v0.2.2)](https://github.com/cubert-hyperspectral/cuvis-ai-deepeiou/tree/v0.2.2)

`OneClassSVMDetector`modelcuvis_ai.node.svmOne-class SVM novelty detector (sklearn fit, pure-torch RBF forward).anomhsistatefultorch

#### OneClassSVMDetector

```python
OneClassSVMDetector(
    kernel="rbf",
    nu=0.5,
    gamma="scale",
    chunk_size=65536,
    **kwargs,
)
```

Bases: `_StatisticalFitNode`

One-class SVM novelty detector (sklearn fit, pure-torch RBF forward).

During `statistical_initialization` the node collects background pixels and fits a :class:`sklearn.svm.OneClassSVM`. The fitted estimator is reduced to torch buffers (support vectors, dual coefficients, resolved `gamma` and the offset) so that `forward` can evaluate the RBF decision function in pure torch, chunked over the pixel axis to bound peak memory.

Parameters:

| Name         | Type           | Description                                                                                                                                                                                                 | Default   |
| ------------ | -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| `kernel`     | `str`          | Kernel passed to scikit-learn at fit time. Only "rbf" is supported by the torch forward pass; any other value is refused when the node is built (default: "rbf").                                           | `'rbf'`   |
| `nu`         | `float`        | Upper bound on the fraction of training outliers and lower bound on the fraction of support vectors, above 0 and below 1 (default: 0.5).                                                                    | `0.5`     |
| `gamma`      | `str or float` | RBF kernel coefficient. Either a positive float or one of scikit-learn's string presets ("scale" / "auto"); the numeric value sklearn actually resolves is stored and used at inference (default: "scale"). | `'scale'` |
| `chunk_size` | `int`          | Number of pixels scored per chunk in forward. Caps the transient [chunk_size, n_support_vectors] kernel matrix (default: 65536).                                                                            | `65536`   |

Attributes:

| Name              | Type     | Description                                |
| ----------------- | -------- | ------------------------------------------ |
| `support_vectors` | `Tensor` | Fitted support vectors [n_sv, C].          |
| `dual_coef`       | `Tensor` | Signed dual coefficients [n_sv].           |
| `gamma_buf`       | `Tensor` | Resolved scalar RBF gamma as a [1] tensor. |
| `offset_buf`      | `Tensor` | Decision-function offset as a [1] tensor.  |

Examples:

```pycon
>>> from cuvis_ai.node.svm import OneClassSVMDetector
>>> detector = OneClassSVMDetector(nu=0.1, gamma="scale")
>>> # detector.statistical_initialization(background_stream)
>>> # out = detector.forward(cube=cube)
>>> # scores, decisions = out["scores"], out["decisions"]
```

Store hyperparameters and register placeholder fit buffers.

Parameters:

| Name         | Type           | Description                                                                         | Default   |
| ------------ | -------------- | ----------------------------------------------------------------------------------- | --------- |
| `kernel`     | `str`          | scikit-learn kernel; only "rbf" is supported at inference (default: "rbf").         | `'rbf'`   |
| `nu`         | `float`        | One-class SVM nu, above 0 and below 1 (default: 0.5).                               | `0.5`     |
| `gamma`      | `str or float` | RBF kernel coefficient or a string preset (default: "scale").                       | `'scale'` |
| `chunk_size` | `int`          | Pixels scored per chunk in forward (default: 65536).                                | `65536`   |
| `**kwargs`   | `Any`          | Forwarded to the statistical-fit base (max_fit_pixels, fit_seed) and the node base. | `{}`      |

Source code in `cuvis_ai/node/svm.py`

```python
def __init__(
    self,
    kernel: str = "rbf",
    nu: float = 0.5,
    gamma: str | float = "scale",
    chunk_size: int = 65536,
    **kwargs: Any,
) -> None:
    """Store hyperparameters and register placeholder fit buffers.

    Parameters
    ----------
    kernel : str, optional
        scikit-learn kernel; only ``"rbf"`` is supported at inference
        (default: ``"rbf"``).
    nu : float, optional
        One-class SVM ``nu``, above 0 and below 1 (default: ``0.5``).
    gamma : str or float, optional
        RBF kernel coefficient or a string preset (default: ``"scale"``).
    chunk_size : int, optional
        Pixels scored per chunk in ``forward`` (default: ``65536``).
    **kwargs : Any
        Forwarded to the statistical-fit base (``max_fit_pixels``,
        ``fit_seed``) and the node base.
    """
    self.kernel = str(kernel)
    self.nu = float(nu)
    # An RBF kernel of gamma 0 is 1 for every pair: every pixel would score the same. A
    # number written as text (`gamma: 1e-3`, which PyYAML reads as text) is converted.
    if isinstance(gamma, str) and gamma in _GAMMA_PRESETS:
        self.gamma = gamma
    else:
        try:
            self.gamma = require_finite("gamma", gamma, positive=True)
        except ValueError:
            raise ValueError(
                f"gamma must be 'scale', 'auto' or a finite number > 0, got {gamma!r}"
            ) from None
        # The fitted gamma is kept as float32: there 1e40 is infinity (every new pixel
        # gets the same score, a pixel equal to a support vector NaN) and 1e-50 is 0.
        as_float32 = torch.tensor(self.gamma, dtype=torch.float32)
        if not torch.isfinite(as_float32) or as_float32 == 0:
            raise ValueError(
                f"gamma is infinite or 0 in float32, the precision of the fitted model; "
                f"got {gamma!r}"
            )
    self.chunk_size = int(chunk_size)
    if self.kernel != "rbf":
        raise ValueError(
            f"{type(self).__name__} only supports kernel='rbf'; got kernel={self.kernel!r}."
        )
    if not 0.0 < self.nu < 1.0:
        raise ValueError(f"nu must be above 0 and below 1, got {self.nu}")
    super().__init__(
        kernel=self.kernel,
        nu=self.nu,
        gamma=self.gamma,
        chunk_size=self.chunk_size,
        **kwargs,
    )
    # Placeholders resized by the base's _load_from_state_dict on reload, and
    # by _fit on a fresh statistical_initialization.
    self.register_buffer("support_vectors", torch.zeros(0))
    self.register_buffer("dual_coef", torch.zeros(0))
    self.register_buffer("gamma_buf", torch.zeros(0))
    self.register_buffer("offset_buf", torch.zeros(0))
```

##### forward

```python
forward(cube, **_)
```

Score a cube with the signed RBF decision function, chunked over pixels.

Parameters:

| Name   | Type     | Description                            | Default    |
| ------ | -------- | -------------------------------------- | ---------- |
| `cube` | `Tensor` | Input hyperspectral cube [B, H, W, C]. | *required* |
| `**_`  | `Any`    | Additional unused keyword arguments.   | `{}`       |

Returns:

| Type                | Description                                                                                                                                                                    |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `dict[str, Tensor]` | Dictionary with: "scores" : signed decision function [B, H, W, 1] (>0 inlier, \<0 outlier). "decisions" : outlier mask [B, H, W, 1] (True where the decision function is < 0). |

Raises:

| Type           | Description                                                                                        |
| -------------- | -------------------------------------------------------------------------------------------------- |
| `RuntimeError` | If the node has not been initialized via statistical_initialization (or a fitted checkpoint load). |

Source code in `cuvis_ai/node/svm.py`

```python
@torch.no_grad()
def forward(self, cube: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    """Score a cube with the signed RBF decision function, chunked over pixels.

    Parameters
    ----------
    cube : torch.Tensor
        Input hyperspectral cube ``[B, H, W, C]``.
    **_ : Any
        Additional unused keyword arguments.

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary with:

        - ``"scores"`` : signed decision function ``[B, H, W, 1]`` (``>0`` inlier, ``<0`` outlier).
        - ``"decisions"`` : outlier mask ``[B, H, W, 1]`` (``True`` where the decision function is ``< 0``).

    Raises
    ------
    RuntimeError
        If the node has not been initialized via
        ``statistical_initialization`` (or a fitted checkpoint load).
    """
    self._require_initialized()

    B, H, W, C = cube.shape
    support = self.support_vectors.to(device=cube.device, dtype=cube.dtype)
    dual = self.dual_coef.to(device=cube.device, dtype=cube.dtype)
    gamma = self.gamma_buf.to(device=cube.device, dtype=cube.dtype)
    offset = self.offset_buf.to(device=cube.device, dtype=cube.dtype)

    flat = cube.reshape(-1, C)
    P = flat.shape[0]
    chunk_size = max(1, self.chunk_size)

    df_chunks: list[torch.Tensor] = []
    for start in range(0, P, chunk_size):
        chunk = flat[start : start + chunk_size]  # [chunk, C]
        sq_dist = torch.cdist(chunk, support) ** 2  # [chunk, n_sv]
        kernel = torch.exp(-gamma * sq_dist)  # [chunk, n_sv]
        df_chunks.append(kernel @ dual - offset)  # [chunk]
    df = torch.cat(df_chunks, dim=0) if df_chunks else flat.new_zeros(0)

    scores = df.reshape(B, H, W, 1)
    decisions = scores < 0
    return {"scores": scores, "decisions": decisions}
```

`PatchCoreDetector`patchcore[↗](https://github.com/cubert-hyperspectral/cuvis-ai-patchcore "Open plugin repo")modelcuvis_ai_patchcore.node.patchcoreNearest-coreset distance anomaly detector on spectra or dense feature grids (PatchCore).anomhsionnxstatefultorch

Nearest-coreset distance anomaly detector on spectra or dense feature grids (PatchCore).

Inputs

| Port                 | Dtype     | Shape              | Description                                                                                                                                                                                 |
| -------------------- | --------- | ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cube`               | `float32` | `[-1, -1, -1, -1]` | Dense feature grid [B, H, W, C] float32: a hyperspectral cube (spectra as features) or any per-location features such as ViT patch tokens on their patch grid; C must equal input_channels. |
| `reference` optional | `float32` | `[-1, -1, -1, -1]` | Optional [B, H_ref, W_ref, \*] tensor whose spatial size sets the resolution of `scores` (e.g. the cube when the input is a coarse feature grid). Defaults to the input's own H, W.         |

Outputs

| Port            | Dtype     | Shape             | Description                                                                                                                                                  |
| --------------- | --------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `scores`        | `float32` | `[-1, -1, -1, 1]` | Pixel-wise anomaly scores \[B, H, W, 1\]: distance to the nearest coreset entry, bilinearly upsampled from the stride grid to the input (or reference) size. |
| `anomaly_score` | `float32` | `[-1]`            | Image-level anomaly score [B] (mean of the top topk_frac pixel scores).                                                                                      |

[View plugin repo (v0.5.1)](https://github.com/cubert-hyperspectral/cuvis-ai-patchcore/tree/v0.5.1)

`RFDETRDetector`rfdetr[↗](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr "Open plugin repo")modelcuvis_ai_rfdetr.node.rfdetr_detectorSingle-frame object detection using the official Roboflow RF-DETR.anombboxdetimginferrgbtorch

Single-frame object detection using the official Roboflow RF-DETR.

Inputs

| Port        | Dtype     | Shape             | Description                                                                                |
| ----------- | --------- | ----------------- | ------------------------------------------------------------------------------------------ |
| `rgb_image` | `float32` | `[-1, -1, -1, 3]` | RGB / false-color image [B, H, W, 3] in float32 (value range 0–1 or 0–255; auto-detected). |

Outputs

| Port            | Dtype     | Shape             | Description                                                                                                                                                                |
| --------------- | --------- | ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scores`        | `float32` | `[-1, -1, -1, 1]` | Rasterized detection map \[B, H, W, 1\]: box regions filled with max(existing, confidence), background 0.                                                                  |
| `detections`    | `any`     | `any`             | Per-image list of detection dicts {'xyxy': [x1, y1, x2, y2], 'confidence': float, 'class_id': int}.                                                                        |
| `anomaly_score` | `float32` | `[-1]`            | Image-level score \[B\]: max box confidence (default), or the mean of the top-fraction pixels of the rasterized map when score_reduction='top_frac_mean' (0.0 when empty). |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr/tree/v0.7.0)

`RFDETRSegmenter`rfdetr[↗](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr "Open plugin repo")modelcuvis_ai_rfdetr.node.rfdetr_segmenterSingle-frame instance segmentation using the official Roboflow RF-DETR-Seg.anomdetimginferrgbsegtorch

Single-frame instance segmentation using the official Roboflow RF-DETR-Seg.

Inputs

| Port        | Dtype     | Shape             | Description                                                                                |
| ----------- | --------- | ----------------- | ------------------------------------------------------------------------------------------ |
| `rgb_image` | `float32` | `[-1, -1, -1, 3]` | RGB / false-color image [B, H, W, 3] in float32 (value range 0-1 or 0-255; auto-detected). |

Outputs

| Port            | Dtype     | Shape             | Description                                                                                                                                                                |
| --------------- | --------- | ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scores`        | `float32` | `[-1, -1, -1, 1]` | Per-pixel instance-mask score map \[B, H, W, 1\]: max(mask_i * confidence_i) over instances, background 0.                                                                 |
| `detections`    | `any`     | `any`             | Per-image list of detection dicts {'xyxy': [x1, y1, x2, y2], 'confidence': float, 'class_id': int}.                                                                        |
| `anomaly_score` | `float32` | `[-1]`            | Image-level score \[B\]: max instance confidence (default), or the mean of the top-fraction pixels of the score map when score_reduction='top_frac_mean' (0.0 when empty). |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr/tree/v0.7.0)

`RFDETRSegmenter`rfdetr_tensorrt[↗](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr "Open plugin repo")modelcuvis_ai_rfdetr.node.rfdetr_segmenterSingle-frame instance segmentation using the official Roboflow RF-DETR-Seg.anomdetimginferrgbsegtorch

Single-frame instance segmentation using the official Roboflow RF-DETR-Seg.

Inputs

| Port        | Dtype     | Shape             | Description                                                                                |
| ----------- | --------- | ----------------- | ------------------------------------------------------------------------------------------ |
| `rgb_image` | `float32` | `[-1, -1, -1, 3]` | RGB / false-color image [B, H, W, 3] in float32 (value range 0-1 or 0-255; auto-detected). |

Outputs

| Port            | Dtype     | Shape             | Description                                                                                                                                                                |
| --------------- | --------- | ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scores`        | `float32` | `[-1, -1, -1, 1]` | Per-pixel instance-mask score map \[B, H, W, 1\]: max(mask_i * confidence_i) over instances, background 0.                                                                 |
| `detections`    | `any`     | `any`             | Per-image list of detection dicts {'xyxy': [x1, y1, x2, y2], 'confidence': float, 'class_id': int}.                                                                        |
| `anomaly_score` | `float32` | `[-1]`            | Image-level score \[B\]: max instance confidence (default), or the mean of the top-fraction pixels of the score map when score_reduction='top_frac_mean' (0.0 when empty). |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr/tree/v0.7.0)

`RFDETRTrainable`rfdetr_train[↗](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr "Open plugin repo")modelcuvis_ai_rfdetr.node.rfdetr_trainableRF-DETR (LW-DETR) as a \*trainable\* cuvis-ai node.bboxdetdiffimgrgbsegtorchtrain

RF-DETR (LW-DETR) as a *trainable* cuvis-ai node.

Inputs

| Port                    | Dtype     | Shape              | Description                                                                                                                                                                                                                               |
| ----------------------- | --------- | ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rgb_image`             | `float32` | `[-1, -1, -1, -1]` | False-colour image [B, H, W, num_channels] float32 in [0, 1] (3 by default; set num_channels for >3-band composites).                                                                                                                     |
| `targets_mask` optional | `int32`   | `[-1, -1, -1]`     | Integer class/instance mask [B, H, W], 0 = background. Connected components become DETR targets — one FO class by default, or per-class labels (id - 1) when multiclass_targets=True. Required in TRAIN (denoising queries need targets). |
| `context` optional      | `any`     | `any`              |                                                                                                                                                                                                                                           |

Outputs

| Port                   | Dtype | Shape | Description                                                                                                                                   |
| ---------------------- | ----- | ----- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `outputs`              | `any` | `any` | Raw RF-DETR outputs dict (pred_logits, pred_boxes, aux_outputs, ... ; pred_masks for segmentation variants).                                  |
| `targets`              | `any` | `any` | DETR targets built from targets_mask (per-image dicts with normalized cxcywh boxes + labels [+ masks]); empty list when no mask was provided. |
| `ema_outputs` optional | `any` | `any` | Raw outputs of the EMA weights at val/test (only with ema_decay set and after the first EMA update).                                          |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr/tree/v0.7.0)

`RTSAM2BboxPropagation`rtsam2[↗](https://github.com/cubert-hyperspectral/cuvis-ai-rtsam2 "Open plugin repo")modelcuvis_ai_rtsam2.node.rtsam2_streaming_propagationRTSAM2 propagation with runtime bbox prompts.batchedbboxinferlearnmaskrgbsegstatefultorchtrackvid

RTSAM2 propagation with runtime bbox prompts.

Inputs

| Port                | Dtype     | Shape            | Description                                                                                               |
| ------------------- | --------- | ---------------- | --------------------------------------------------------------------------------------------------------- |
| `rgb_image`         | `float32` | `[1, -1, -1, 3]` | RGB frame [1,H,W,3] in float32 with values in [0, 1].                                                     |
| `frame_id` optional | `int64`   | `[1]`            | Source frame index [1]. Preserved by upstream sinks.                                                      |
| `bboxes` optional   | `any`     | `any`            | Optional per-frame list of bbox prompt dicts with keys element_id, object_id, x_min, y_min, x_max, y_max. |

Outputs

| Port               | Dtype     | Shape         | Description |
| ------------------ | --------- | ------------- | ----------- |
| `mask`             | `int32`   | `[1, -1, -1]` |             |
| `object_ids`       | `int64`   | `[1, -1]`     |             |
| `detection_scores` | `float32` | `[1, -1]`     |             |

[View plugin repo (v0.5.0)](https://github.com/cubert-hyperspectral/cuvis-ai-rtsam2/tree/v0.5.0)

`RTSAM2MaskPropagation`rtsam2[↗](https://github.com/cubert-hyperspectral/cuvis-ai-rtsam2 "Open plugin repo")modelcuvis_ai_rtsam2.node.rtsam2_streaming_propagationRTSAM2 propagation with runtime label-map prompts.batchedinferlearnmaskrgbsegstatefultorchtrackvid

RTSAM2 propagation with runtime label-map prompts.

Inputs

| Port                | Dtype     | Shape            | Description                                                                                                          |
| ------------------- | --------- | ---------------- | -------------------------------------------------------------------------------------------------------------------- |
| `rgb_image`         | `float32` | `[1, -1, -1, 3]` | RGB frame [1,H,W,3] in float32 with values in [0, 1].                                                                |
| `frame_id` optional | `int64`   | `[1]`            | Source frame index [1]. Preserved by upstream sinks.                                                                 |
| `mask` optional     | `int32`   | `[1, -1, -1]`    | Optional int32 label map [1,H,W]. 0=background, each positive label is treated as an object ID prompt on that frame. |

Outputs

| Port               | Dtype     | Shape         | Description |
| ------------------ | --------- | ------------- | ----------- |
| `mask`             | `int32`   | `[1, -1, -1]` |             |
| `object_ids`       | `int64`   | `[1, -1]`     |             |
| `detection_scores` | `float32` | `[1, -1]`     |             |

[View plugin repo (v0.5.0)](https://github.com/cubert-hyperspectral/cuvis-ai-rtsam2/tree/v0.5.0)

`RTSAM2PointExpansion`rtsam2[↗](https://github.com/cubert-hyperspectral/cuvis-ai-rtsam2 "Open plugin repo")modelcuvis_ai_rtsam2.node.rtsam2_point_expansionExpand positive/negative click points into one object mask on a single frame.batchedimginferkplearnmaskrgbsegtorch

Expand positive/negative click points into one object mask on a single frame.

Inputs

| Port                | Dtype     | Shape            | Description                                                                                                                                                   |
| ------------------- | --------- | ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rgb_image`         | `float32` | `[1, -1, -1, 3]` | RGB frame [1,H,W,3] in float32 with values in [0, 1].                                                                                                         |
| `points` optional   | `any`     | `any`            | Optional per-frame list of point prompt dicts with keys element_id, x, y, type (type in {positive, negative, neutral}). Positive=object, negative=background. |
| `frame_id` optional | `int64`   | `[1]`            | Optional source frame index [1]; accepted for contract parity, unused.                                                                                        |

Outputs

| Port               | Dtype     | Shape         | Description |
| ------------------ | --------- | ------------- | ----------- |
| `mask`             | `int32`   | `[1, -1, -1]` |             |
| `object_ids`       | `int64`   | `[1, -1]`     |             |
| `detection_scores` | `float32` | `[1, -1]`     |             |

[View plugin repo (v0.5.0)](https://github.com/cubert-hyperspectral/cuvis-ai-rtsam2/tree/v0.5.0)

`RXGlobal`modelcuvis_ai.node.anomaly.rx_detectorRX anomaly detector with global background statistics.anomhsilearnnumpy

#### RXGlobal

```python
RXGlobal(
    num_channels, eps=1e-06, cache_inverse=True, **kwargs
)
```

Bases: `RXBase`

RX anomaly detector with global background statistics.

Uses global mean (μ) and covariance (Σ) estimated from training data to compute Mahalanobis distance scores. Supports two-phase training: statistical initialization followed by optional gradient-based fine-tuning.

The detector computes anomaly scores as:

```text
RX(x) = (x - μ)ᵀ Σ⁻¹ (x - μ)
```

where x is a pixel spectrum, μ is the background mean, and Σ is the covariance matrix.

Parameters:

| Name            | Type    | Description                                                                         | Default    |
| --------------- | ------- | ----------------------------------------------------------------------------------- | ---------- |
| `num_channels`  | `int`   | Number of spectral channels in input data                                           | *required* |
| `eps`           | `float` | Small constant added to covariance diagonal for numerical stability (default: 1e-6) | `1e-06`    |
| `cache_inverse` | `bool`  | If True, precompute and cache Σ⁻¹ for faster inference (default: True)              | `True`     |
| `**kwargs`      | `dict`  | Additional arguments passed to Node base class                                      | `{}`       |

Attributes:

| Name                         | Type                  | Description                                                                                  |
| ---------------------------- | --------------------- | -------------------------------------------------------------------------------------------- |
| `mu`                         | `Tensor or Parameter` | Background mean spectrum, shape (C,). Initially a buffer, becomes Parameter after unfreeze() |
| `cov`                        | `Tensor or Parameter` | Background covariance matrix, shape (C, C)                                                   |
| `cov_inv`                    | `Tensor or Parameter` | Cached pseudo-inverse of covariance (if cache_inverse=True)                                  |
| `_statistically_initialized` | `bool`                | Flag indicating whether statistical_initialization() has been called                         |

Examples:

```pycon
>>> from cuvis_ai.node.anomaly.rx_detector import RXGlobal
>>> from cuvis_ai_core.training import StatisticalTrainer
>>>
>>> # Create RX detector
>>> rx = RXGlobal(num_channels=61, eps=1.0e-6)
>>>
>>> # Phase 1: Statistical initialization
>>> stat_trainer = StatisticalTrainer(pipeline=pipeline, datamodule=datamodule)
>>> stat_trainer.fit()  # Computes μ and Σ from training data
>>>
>>> # Inference with frozen statistics
>>> output = rx.forward(data=hyperspectral_cube)
>>> scores = output["scores"]  # [B, H, W, 1]
>>>
>>> # Phase 2: Optional gradient-based fine-tuning
>>> rx.unfreeze()  # Convert buffers to nn.Parameters
>>> # Now μ and Σ can be updated with gradient descent
```

See Also

RXPerBatch : Per-batch RX variant without training MinMaxNormalizer : Recommended preprocessing before RX ScoreToLogit : Convert scores to logits for classification

Notes

After statistical_initialization(), mu and cov are stored as buffers (frozen by default). Call unfreeze() to convert them to trainable nn.Parameters for gradient-based optimization.

Source code in `cuvis_ai/node/anomaly/rx_detector.py`

```python
def __init__(
    self, num_channels: int, eps: float = 1e-6, cache_inverse: bool = True, **kwargs
) -> None:
    self.num_channels = int(num_channels)
    self.cache_inverse = cache_inverse
    super().__init__(
        num_channels=self.num_channels, eps=eps, cache_inverse=self.cache_inverse, **kwargs
    )

    # global stats - all stored as buffers initially
    self.register_buffer("mu", torch.zeros(self.num_channels, dtype=torch.float32))  # (C,)
    self.register_buffer(
        "cov", torch.zeros(self.num_channels, self.num_channels, dtype=torch.float32)
    )  # (C,C)
    self.register_buffer(
        "cov_inv", torch.zeros(self.num_channels, self.num_channels, dtype=torch.float32)
    )  # (C,C)
    self._welford = WelfordAccumulator(self.num_channels, track_covariance=True)
```

##### statistical_initialization

```python
statistical_initialization(input_stream)
```

Initialize mu and Sigma from data iterator.

Parameters:

| Name           | Type          | Description                                                                                                             | Default    |
| -------------- | ------------- | ----------------------------------------------------------------------------------------------------------------------- | ---------- |
| `input_stream` | `InputStream` | Iterator yielding dicts matching INPUT_SPECS (port-based format) Expected format: {"data": tensor} where tensor is BHWC | *required* |

Source code in `cuvis_ai/node/anomaly/rx_detector.py`

```python
def statistical_initialization(self, input_stream: InputStream) -> None:
    """Initialize mu and Sigma from data iterator.

    Parameters
    ----------
    input_stream : InputStream
        Iterator yielding dicts matching INPUT_SPECS (port-based format)
        Expected format: {"data": tensor} where tensor is BHWC
    """
    self.reset()
    for batch_data in input_stream:
        # Extract data from port-based dict
        x = batch_data["data"]
        if x is not None:
            self.update(x)

    if self._welford.count <= 1:
        self._statistically_initialized = False
        raise RuntimeError(
            "RXGlobal.statistical_initialization() received insufficient samples. "
            "Expected at least 2 valid pixels."
        )
    self.finalize()
```

##### update

```python
update(batch_bhwc)
```

Update streaming statistics with a new batch.

Parameters:

| Name         | Type     | Description                                    | Default    |
| ------------ | -------- | ---------------------------------------------- | ---------- |
| `batch_bhwc` | `Tensor` | Input batch in BHWC format, shape (B, H, W, C) | *required* |

Source code in `cuvis_ai/node/anomaly/rx_detector.py`

```python
@torch.no_grad()
def update(self, batch_bhwc: torch.Tensor) -> None:
    """Update streaming statistics with a new batch.

    Parameters
    ----------
    batch_bhwc : torch.Tensor
        Input batch in BHWC format, shape (B, H, W, C)
    """
    if batch_bhwc.ndim != 4:
        raise ValueError(
            "RXGlobal.update expects a BHWC batch (B, H, W, C), "
            f"got shape {tuple(batch_bhwc.shape)}"
        )
    X = batch_bhwc.reshape(-1, batch_bhwc.shape[-1])  # (M,C)
    if X.shape[0] <= 1:
        return
    # Adapt accumulator if actual data channels differ from constructor's num_channels
    # (e.g., upstream SoftChannelSelector preserves all channels instead of reducing)
    if X.shape[1] != self._welford.n_features:
        self._welford = WelfordAccumulator(X.shape[1], track_covariance=True).to(
            device=X.device
        )
    self._welford.update(X)
    self._statistically_initialized = False
```

##### finalize

```python
finalize()
```

Compute final mean and covariance from accumulated streaming statistics.

This method converts the Welford accumulator's running mean and M2 into the final mean (mu) and covariance (cov) matrices. The covariance is regularized with eps * I for numerical stability, and optionally caches the pseudo-inverse.

Raises:

| Type         | Description                                                                       |
| ------------ | --------------------------------------------------------------------------------- |
| `ValueError` | If fewer than 2 samples were accumulated (insufficient for covariance estimation) |

Notes

After finalization, mu and cov are stored as buffers (frozen by default). Call unfreeze() to convert them to nn.Parameters for gradient-based training.

Source code in `cuvis_ai/node/anomaly/rx_detector.py`

```python
@torch.no_grad()
def finalize(self) -> None:
    """Compute final mean and covariance from accumulated streaming statistics.

    This method converts the Welford accumulator's running mean and M2 into the final
    mean (mu) and covariance (cov) matrices. The covariance is regularized with
    eps * I for numerical stability, and optionally caches the pseudo-inverse.

    Raises
    ------
    ValueError
        If fewer than 2 samples were accumulated (insufficient for covariance estimation)

    Notes
    -----
    After finalization, mu and cov are stored as buffers (frozen by default).
    Call unfreeze() to convert them to nn.Parameters for gradient-based training.
    """
    if self._welford.count <= 1:
        raise ValueError("Not enough samples to finalize.")
    self.mu = self._welford.mean
    cov = self._welford.cov
    if self.eps > 0:
        cov = cov + self.eps * torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
    self.cov = cov
    if self.cache_inverse:
        self.cov_inv = torch.linalg.pinv(cov)
    else:
        self.cov_inv = torch.empty(0, 0)
    self._statistically_initialized = True
```

##### reset

```python
reset()
```

Reset all statistics and accumulators to empty state.

Clears mu, cov, cov_inv and the Welford accumulator. After reset, the detector must be re-initialized via statistical_initialization() before it can be used for inference.

Notes

Use this method when you need to re-initialize the detector with different training data or when switching between different dataset distributions.

Source code in `cuvis_ai/node/anomaly/rx_detector.py`

```python
def reset(self) -> None:
    """Reset all statistics and accumulators to empty state.

    Clears mu, cov, cov_inv and the Welford accumulator.
    After reset, the detector must be re-initialized via statistical_initialization()
    before it can be used for inference.

    Notes
    -----
    Use this method when you need to re-initialize the detector with different
    training data or when switching between different dataset distributions.
    """
    self.mu.zero_()
    self.cov.zero_()
    self.cov_inv.zero_()
    self._welford.reset()
    self._statistically_initialized = False
```

##### forward

```python
forward(data, **_)
```

Forward pass computing anomaly scores.

Parameters:

| Name   | Type     | Description                 | Default    |
| ------ | -------- | --------------------------- | ---------- |
| `data` | `Tensor` | Input tensor in BHWC format | *required* |

Returns:

| Type                | Description                                                 |
| ------------------- | ----------------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "scores" key containing BHW1 anomaly scores |

Source code in `cuvis_ai/node/anomaly/rx_detector.py`

```python
def forward(self, data: torch.Tensor, **_) -> dict[str, torch.Tensor]:
    """Forward pass computing anomaly scores.

    Parameters
    ----------
    data : torch.Tensor
        Input tensor in BHWC format

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary with "scores" key containing BHW1 anomaly scores
    """
    if not self._statistically_initialized or self.mu.numel() == 0:
        raise RuntimeError(
            "RXGlobal not initialized. Call statistical_initialization() before inference."
        )
    B, H, W, C = data.shape
    N = H * W
    X = data.view(B, N, C)
    # Convert dtype if needed, but don't change device (assumes everything on same device)
    Xc = X - self.mu.to(X.dtype)
    if self.cov_inv.numel() > 0:
        cov_inv = self.cov_inv.to(X.dtype)
        md2 = torch.einsum("bnc,cd,bnd->bn", Xc, cov_inv, Xc)  # (B,N)
    else:
        md2 = self._quad_form_solve(Xc, self.cov.to(X.dtype))
    scores = md2.view(B, H, W).unsqueeze(-1)  # Add channel dimension (B,H,W,1)
    return {"scores": scores}
```

`RXPerBatch`modelcuvis_ai.node.anomaly.rx_detectorComputes μ, Σ per image in the batch on the fly; no fit/finalize.anomhsilearnnumpy

#### RXPerBatch

```python
RXPerBatch(eps=1e-06, **kwargs)
```

Bases: `RXBase`

Computes μ, Σ per image in the batch on the fly; no fit/finalize.

Source code in `cuvis_ai/node/anomaly/rx_detector.py`

```python
def __init__(self, eps: float = 1e-6, **kwargs) -> None:
    eps = require_eps(eps)
    self.eps = eps
    super().__init__(eps=eps, **kwargs)
```

##### forward

```python
forward(data, **_)
```

Forward pass computing per-batch anomaly scores.

Parameters:

| Name   | Type     | Description                 | Default    |
| ------ | -------- | --------------------------- | ---------- |
| `data` | `Tensor` | Input tensor in BHWC format | *required* |

Returns:

| Type                | Description                                                 |
| ------------------- | ----------------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "scores" key containing BHW1 anomaly scores |

Source code in `cuvis_ai/node/anomaly/rx_detector.py`

```python
def forward(self, data: torch.Tensor, **_) -> dict[str, torch.Tensor]:
    """Forward pass computing per-batch anomaly scores.

    Parameters
    ----------
    data : torch.Tensor
        Input tensor in BHWC format

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary with "scores" key containing BHW1 anomaly scores
    """
    B, H, W, C = data.shape
    N = H * W
    X_flat = data.view(B, N, C)  # (B,N,C)
    mu = X_flat.mean(1, keepdim=True)  # (B,1,C)
    Xc = X_flat - mu
    cov = torch.matmul(Xc.transpose(1, 2), Xc) / max(N - 1, 1)  # (B,C,C)
    eye = torch.eye(C, device=data.device, dtype=data.dtype).expand(B, C, C)
    cov = cov + self.eps * eye
    md2 = self._quad_form_solve(Xc, cov)  # (B,N)
    scores = md2.view(B, H, W)
    return {"scores": scores.unsqueeze(-1)}
```

`ResNetExtractor`deepeiou[↗](https://github.com/cubert-hyperspectral/cuvis-ai-deepeiou "Open plugin repo")modelcuvis_ai_deepeiou.nodeResNet-50 feature extractor (2048-dim embeddings).batchedembimginferlearnrgbtorch

ResNet-50 feature extractor (2048-dim embeddings).

Inputs

| Port    | Dtype     | Shape             | Description                                      |
| ------- | --------- | ----------------- | ------------------------------------------------ |
| `crops` | `float32` | `[-1, 3, -1, -1]` | Normalized crops [N, 3, crop_h, crop_w] in NCHW. |

Outputs

| Port         | Dtype     | Shape          | Description                         |
| ------------ | --------- | -------------- | ----------------------------------- |
| `embeddings` | `float32` | `[-1, -1, -1]` | L2-normalised embeddings [B, N, D]. |

[View plugin repo (v0.2.2)](https://github.com/cubert-hyperspectral/cuvis-ai-deepeiou/tree/v0.2.2)

`SAM31TextPropagation`sam3[↗](https://github.com/cubert-hyperspectral/cuvis-ai-sam3 "Open plugin repo")modelcuvis_ai_sam3.nodeTrack the objects a text prompt names across RGB frames with SAM 3.1 Object Multiplex.batchedinferlearnmaskrgbsegstatefultexttorchtrackvid

Track the objects a text prompt names across RGB frames with SAM 3.1 Object Multiplex.

Inputs

| Port                      | Dtype     | Shape            | Description                                                                                                                     |
| ------------------------- | --------- | ---------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `rgb_image`               | `float32` | `[1, -1, -1, 3]` |                                                                                                                                 |
| `frame_id` optional       | `int64`   | `[1]`            | Source frame index [1]. If omitted, local stream index is used.                                                                 |
| `text_prompt` optional    | `any`     | `any`            | Optional text prompt; one that differs from the running prompt starts over on the current frame.                                |
| `new_det_thresh` optional | `float32` | `[1]`            | Lowest detection score that opens a new track and shows a running one, for this call [1]; replaces the `new_det_thresh` hparam. |

Outputs

| Port                   | Dtype     | Shape         | Description                                                                                           |
| ---------------------- | --------- | ------------- | ----------------------------------------------------------------------------------------------------- |
| `mask`                 | `int32`   | `[1, -1, -1]` |                                                                                                       |
| `object_ids`           | `int64`   | `[1, -1]`     |                                                                                                       |
| `detection_scores`     | `float32` | `[1, -1]`     |                                                                                                       |
| `category_ids`         | `int64`   | `[1, -1]`     | Category IDs [1,N], aligned with object_ids.                                                          |
| `category_semantics`   | `uint8`   | `[-1]`        | UTF-8 JSON bytes of the cumulative category-id-to-text mapping, for example {"1":"person","2":"car"}. |
| `new_det_thresh_range` | `float32` | `[1, 2]`      | Span in which `new_det_thresh` has an effect \[1, 2\]: from `score_threshold_detection` to 1.         |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-sam3/tree/v0.7.0)

`SAM3BboxPropagation`sam3[↗](https://github.com/cubert-hyperspectral/cuvis-ai-sam3 "Open plugin repo")modelcuvis_ai_sam3.nodeSAM3 streaming propagation with runtime bbox prompts.batchedbboxinferlearnmaskrgbsegstatefultorchtrackvid

SAM3 streaming propagation with runtime bbox prompts.

Inputs

| Port                | Dtype     | Shape            | Description                                                                                               |
| ------------------- | --------- | ---------------- | --------------------------------------------------------------------------------------------------------- |
| `rgb_image`         | `float32` | `[1, -1, -1, 3]` |                                                                                                           |
| `frame_id` optional | `int64`   | `[1]`            | Source frame index [1]. If omitted, local stream index is used.                                           |
| `bboxes` optional   | `any`     | `any`            | Optional per-frame list of bbox prompt dicts with keys element_id, object_id, x_min, y_min, x_max, y_max. |

Outputs

| Port               | Dtype     | Shape         | Description |
| ------------------ | --------- | ------------- | ----------- |
| `mask`             | `int32`   | `[1, -1, -1]` |             |
| `object_ids`       | `int64`   | `[1, -1]`     |             |
| `detection_scores` | `float32` | `[1, -1]`     |             |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-sam3/tree/v0.7.0)

`SAM3MaskPropagation`sam3[↗](https://github.com/cubert-hyperspectral/cuvis-ai-sam3 "Open plugin repo")modelcuvis_ai_sam3.nodeSAM3 streaming propagation with runtime label-map prompts.batchedinferlearnmaskrgbsegstatefultorchtrackvid

SAM3 streaming propagation with runtime label-map prompts.

Inputs

| Port                   | Dtype     | Shape            | Description                                                                                                          |
| ---------------------- | --------- | ---------------- | -------------------------------------------------------------------------------------------------------------------- |
| `rgb_image`            | `float32` | `[1, -1, -1, 3]` |                                                                                                                      |
| `frame_id` optional    | `int64`   | `[1]`            | Source frame index [1]. If omitted, local stream index is used.                                                      |
| `mask` optional        | `int32`   | `[1, -1, -1]`    | Optional int32 label map [1,H,W]. 0=background, each positive label is treated as an object ID prompt on that frame. |
| `text_prompt` optional | `any`     | `any`            | Optional text description applied only while injecting the runtime mask prompt on the current frame.                 |

Outputs

| Port               | Dtype     | Shape         | Description |
| ------------------ | --------- | ------------- | ----------- |
| `mask`             | `int32`   | `[1, -1, -1]` |             |
| `object_ids`       | `int64`   | `[1, -1]`     |             |
| `detection_scores` | `float32` | `[1, -1]`     |             |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-sam3/tree/v0.7.0)

`SAM3PointExpansion`sam3[↗](https://github.com/cubert-hyperspectral/cuvis-ai-sam3 "Open plugin repo")modelcuvis_ai_sam3.nodeExpand positive/negative click points into one object mask on a single frame.batchedimginferkplearnmaskrgbsegtorch

Expand positive/negative click points into one object mask on a single frame.

Inputs

| Port                | Dtype     | Shape            | Description                                                                                                                                                   |
| ------------------- | --------- | ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rgb_image`         | `float32` | `[1, -1, -1, 3]` | RGB frame [1,H,W,3] in float32 with values in [0,1].                                                                                                          |
| `points` optional   | `any`     | `any`            | Optional per-frame list of point prompt dicts with keys element_id, x, y, type (type in {positive, negative, neutral}). Positive=object, negative=background. |
| `frame_id` optional | `int64`   | `[1]`            | Optional source frame index [1]; keys the image-embedding cache.                                                                                              |

Outputs

| Port               | Dtype     | Shape         | Description |
| ------------------ | --------- | ------------- | ----------- |
| `mask`             | `int32`   | `[1, -1, -1]` |             |
| `object_ids`       | `int64`   | `[1, -1]`     |             |
| `detection_scores` | `float32` | `[1, -1]`     |             |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-sam3/tree/v0.7.0)

`SAM3PointPropagation`sam3[↗](https://github.com/cubert-hyperspectral/cuvis-ai-sam3 "Open plugin repo")modelcuvis_ai_sam3.nodeSAM3 streaming propagation with a point prompt.batchedinferkplearnmaskrgbsegstatefultorchtrackvid

SAM3 streaming propagation with a point prompt.

Inputs

| Port                | Dtype     | Shape            | Description                                                     |
| ------------------- | --------- | ---------------- | --------------------------------------------------------------- |
| `rgb_image`         | `float32` | `[1, -1, -1, 3]` |                                                                 |
| `frame_id` optional | `int64`   | `[1]`            | Source frame index [1]. If omitted, local stream index is used. |

Outputs

| Port               | Dtype     | Shape         | Description |
| ------------------ | --------- | ------------- | ----------- |
| `mask`             | `int32`   | `[1, -1, -1]` |             |
| `object_ids`       | `int64`   | `[1, -1]`     |             |
| `detection_scores` | `float32` | `[1, -1]`     |             |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-sam3/tree/v0.7.0)

`SAM3SegmentEverything`sam3[↗](https://github.com/cubert-hyperspectral/cuvis-ai-sam3 "Open plugin repo")modelcuvis_ai_sam3.nodeSegment everything on one RGB frame using SAM3 point-grid prompting.batchedimginferlearnmaskrgbsegtorch

Segment everything on one RGB frame using SAM3 point-grid prompting.

Inputs

| Port                | Dtype     | Shape            | Description                                                      |
| ------------------- | --------- | ---------------- | ---------------------------------------------------------------- |
| `rgb_image`         | `float32` | `[1, -1, -1, 3]` | RGB frame [1,H,W,3] in float32 with values in [0,1].             |
| `frame_id` optional | `int64`   | `[1]`            | Optional source frame index [1]. Ignored by this stateless node. |

Outputs

| Port               | Dtype     | Shape         | Description |
| ------------------ | --------- | ------------- | ----------- |
| `mask`             | `int32`   | `[1, -1, -1]` |             |
| `object_ids`       | `int64`   | `[1, -1]`     |             |
| `detection_scores` | `float32` | `[1, -1]`     |             |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-sam3/tree/v0.7.0)

`SAM3TextPropagation`sam3[↗](https://github.com/cubert-hyperspectral/cuvis-ai-sam3 "Open plugin repo")modelcuvis_ai_sam3.nodeSAM3 streaming propagation with a text/concept prompt.batchedinferlearnmaskrgbsegstatefultexttorchtrackvid

SAM3 streaming propagation with a text/concept prompt.

Inputs

| Port                   | Dtype     | Shape            | Description                                                                                      |
| ---------------------- | --------- | ---------------- | ------------------------------------------------------------------------------------------------ |
| `rgb_image`            | `float32` | `[1, -1, -1, 3]` |                                                                                                  |
| `frame_id` optional    | `int64`   | `[1]`            | Source frame index [1]. If omitted, local stream index is used.                                  |
| `text_prompt` optional | `any`     | `any`            | Optional text prompt; one that differs from the running prompt starts over on the current frame. |

Outputs

| Port                 | Dtype     | Shape         | Description                                                                                           |
| -------------------- | --------- | ------------- | ----------------------------------------------------------------------------------------------------- |
| `mask`               | `int32`   | `[1, -1, -1]` |                                                                                                       |
| `object_ids`         | `int64`   | `[1, -1]`     |                                                                                                       |
| `detection_scores`   | `float32` | `[1, -1]`     |                                                                                                       |
| `category_ids`       | `int64`   | `[1, -1]`     | Category IDs [1,N], aligned with object_ids.                                                          |
| `category_semantics` | `uint8`   | `[-1]`        | UTF-8 JSON bytes of the cumulative category-id-to-text mapping, for example {"1":"person","2":"car"}. |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-sam3/tree/v0.7.0)

`SoftChannelSelector`modelcuvis_ai.node.channel_selectorSoft channel selector with temperature-based Gumbel-Softmax selection.dim-redhsilearnonnxpretorch

#### SoftChannelSelector

```python
SoftChannelSelector(
    n_select,
    input_channels,
    init_method="uniform",
    temperature_init=5.0,
    temperature_min=0.1,
    temperature_decay=0.9,
    hard=False,
    eps=1e-06,
    **kwargs,
)
```

Bases: `Node`

Soft channel selector with temperature-based Gumbel-Softmax selection.

This is a **selector** node — it gates/reweights individual channels independently: `output[c] = weight[c] * input[c]` (diagonal operation, preserves channel count).

For cross-channel linear projection that reduces channel count, see :class:`cuvis_ai.node.channel_mixer.ConcreteChannelMixer` or :class:`cuvis_ai.node.channel_mixer.LearnableChannelMixer`.

This node learns to select a subset of input channels using differentiable channel selection with temperature annealing. Supports:

- Statistical initialization (uniform or importance-based)
- Gradient-based optimization with temperature scheduling
- Entropy and diversity regularization
- Hard selection at inference time

Parameters:

| Name                | Type                      | Description                                                    | Default     |
| ------------------- | ------------------------- | -------------------------------------------------------------- | ----------- |
| `n_select`          | `int`                     | Number of channels to select                                   | *required*  |
| `input_channels`    | `int`                     | Number of input channels                                       | *required*  |
| `init_method`       | `('uniform', 'variance')` | Initialization method for channel weights (default: "uniform") | `"uniform"` |
| `temperature_init`  | `float`                   | Initial temperature for Gumbel-Softmax (default: 5.0)          | `5.0`       |
| `temperature_min`   | `float`                   | Minimum temperature (default: 0.1)                             | `0.1`       |
| `temperature_decay` | `float`                   | Temperature decay factor per epoch (default: 0.9)              | `0.9`       |
| `hard`              | `bool`                    | If True, use hard selection at inference (default: False)      | `False`     |
| `eps`               | `float`                   | Small constant for numerical stability (default: 1e-6)         | `1e-06`     |

Attributes:

| Name             | Type                  | Description                                         |
| ---------------- | --------------------- | --------------------------------------------------- |
| `channel_logits` | `Parameter or Tensor` | Unnormalized channel importance scores [n_channels] |
| `temperature`    | `float`               | Current temperature for Gumbel-Softmax              |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    n_select: int,
    input_channels: int,
    init_method: Literal["uniform", "variance"] = "uniform",
    temperature_init: float = 5.0,
    temperature_min: float = 0.1,
    temperature_decay: float = 0.9,
    hard: bool = False,
    eps: float = 1e-6,
    **kwargs,
) -> None:
    # The weights divide the logits by the temperature and take the logarithm of
    # eps: at zero or below every weight is NaN. The schedule never goes below
    # temperature_min, whatever the decay, so a floor above zero keeps it there.
    temperature_init = require_finite("temperature_init", temperature_init, positive=True)
    temperature_min = require_finite("temperature_min", temperature_min, positive=True)
    # The logits are float32: a temperature that rounds to 0 there divides by zero too.
    for name, value in (
        ("temperature_init", temperature_init),
        ("temperature_min", temperature_min),
    ):
        if np.float32(value) == 0:
            raise ValueError(
                f"{name} is 0 in float32, the precision of the logits; got {value!r}"
            )
    eps = require_eps(eps)
    self.n_select = n_select
    self.input_channels = input_channels
    self.init_method = init_method
    self.temperature_init = temperature_init
    self.temperature_min = temperature_min
    self.temperature_decay = temperature_decay
    self.hard = hard
    self.eps = eps

    super().__init__(
        n_select=n_select,
        input_channels=input_channels,
        init_method=init_method,
        temperature_init=temperature_init,
        temperature_min=temperature_min,
        temperature_decay=temperature_decay,
        hard=hard,
        eps=eps,
        **kwargs,
    )

    # Temperature tracking (not a parameter, managed externally)
    self.temperature = temperature_init
    self._n_channels = input_channels

    # Validate selection size
    if self.n_select > self._n_channels:
        raise ValueError(
            f"Cannot select {self.n_select} channels from {self._n_channels} available channels"  # nosec B608
        )

    # Initialize channel logits based on method - always as buffer
    if self.init_method == "uniform":
        # Uniform initialization
        logits = torch.zeros(self._n_channels)
    elif self.init_method == "variance":
        # Random initialization - will be refined with fit if called
        logits = torch.randn(self._n_channels) * 0.01
    else:
        raise ValueError(f"Unknown init_method: {self.init_method}")

    # Store as buffer initially
    self.register_buffer("channel_logits", logits)
```

##### statistical_initialization

```python
statistical_initialization(input_stream)
```

Initialize channel selection weights from data.

Parameters:

| Name           | Type          | Description                                                                                                             | Default    |
| -------------- | ------------- | ----------------------------------------------------------------------------------------------------------------------- | ---------- |
| `input_stream` | `InputStream` | Iterator yielding dicts matching INPUT_SPECS (port-based format) Expected format: {"data": tensor} where tensor is BHWC | *required* |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def statistical_initialization(self, input_stream: InputStream) -> None:
    """Initialize channel selection weights from data.

    Parameters
    ----------
    input_stream : InputStream
        Iterator yielding dicts matching INPUT_SPECS (port-based format)
        Expected format: {"data": tensor} where tensor is BHWC
    """
    # Collect statistics from first batch to determine n_channels
    first_batch = next(iter(input_stream))
    x = first_batch["data"]

    if x is None:
        raise ValueError("No data provided for selector initialization")

    self._n_channels = x.shape[-1]
    # Keep everything computed here on the data's device so the
    # accumulator and logits match channel_logits' device when the
    # pipeline has been moved to GPU for training.
    device = x.device

    if self.n_select > self._n_channels:
        raise ValueError(
            f"Cannot select {self.n_select} channels from {self._n_channels} available channels"  # nosec B608
        )

    # Initialize channel logits based on method
    if self.init_method == "uniform":
        # Uniform initialization
        logits = torch.zeros(self._n_channels, device=device)
    elif self.init_method == "variance":
        # Importance-based initialization using channel variance
        acc = WelfordAccumulator(self._n_channels).to(device)
        acc.update(x.reshape(-1, x.shape[-1]))
        for batch_data in input_stream:
            x_batch = batch_data["data"]
            if x_batch is not None:
                acc.update(x_batch.reshape(-1, x_batch.shape[-1]))

        variance = acc.var  # [C]

        # Use log variance as initial logits (high variance = high importance)
        logits = torch.log(variance + self.eps)
    else:
        raise ValueError(f"Unknown init_method: {self.init_method}")

    # copy_ writes into the buffer and handles any residual device
    # difference between the computed logits and channel_logits.
    self.channel_logits.data.copy_(logits)
    self._statistically_initialized = True
```

##### update_temperature

```python
update_temperature(epoch=None)
```

Update temperature with decay schedule.

Parameters:

| Name    | Type  | Description                                     | Default |
| ------- | ----- | ----------------------------------------------- | ------- |
| `epoch` | `int` | Current epoch number (used for per-epoch decay) | `None`  |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def update_temperature(self, epoch: int | None = None) -> None:
    """Update temperature with decay schedule.

    Parameters
    ----------
    epoch : int, optional
        Current epoch number (used for per-epoch decay)
    """
    if epoch is not None:
        # Exponential decay per epoch
        self.temperature = max(
            self.temperature_min, self.temperature_init * (self.temperature_decay**epoch)
        )
```

##### get_selection_weights

```python
get_selection_weights(hard=None)
```

Get current channel selection weights.

Parameters:

| Name   | Type   | Description                                                   | Default |
| ------ | ------ | ------------------------------------------------------------- | ------- |
| `hard` | `bool` | If True, use hard selection (top-k). If None, uses self.hard. | `None`  |

Returns:

| Type     | Description                                        |
| -------- | -------------------------------------------------- |
| `Tensor` | Selection weights [n_channels] summing to n_select |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def get_selection_weights(self, hard: bool | None = None) -> Tensor:
    """Get current channel selection weights.

    Parameters
    ----------
    hard : bool, optional
        If True, use hard selection (top-k). If None, uses self.hard.

    Returns
    -------
    Tensor
        Selection weights [n_channels] summing to n_select
    """
    if hard is None:
        hard = self.hard and not self.training

    if hard:
        # Hard selection: top-k channels
        _, top_indices = torch.topk(self.channel_logits, self.n_select)
        weights = torch.zeros_like(self.channel_logits)
        weights[top_indices] = 1.0
    else:
        # Soft selection with Gumbel-Softmax
        # First, compute selection probabilities
        probs = F.softmax(self.channel_logits / self.temperature, dim=-1)

        # Scale to sum to n_select instead of 1
        weights = probs * self.n_select

    return weights
```

##### forward

```python
forward(data, **_)
```

Apply soft channel selection to input.

Parameters:

| Name   | Type     | Description               | Default    |
| ------ | -------- | ------------------------- | ---------- |
| `data` | `Tensor` | Input tensor [B, H, W, C] | *required* |

Returns:

| Type                | Description                                                                                                           |
| ------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "selected" key containing reweighted channels and optional "weights" key containing selection weights |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def forward(self, data: Tensor, **_: Any) -> dict[str, Tensor]:
    """Apply soft channel selection to input.

    Parameters
    ----------
    data : Tensor
        Input tensor [B, H, W, C]

    Returns
    -------
    dict[str, Tensor]
        Dictionary with "selected" key containing reweighted channels
        and optional "weights" key containing selection weights
    """
    # Get selection weights
    weights = self.get_selection_weights()

    # Apply channel-wise weighting: [B, H, W, C] * [C]
    selected = data * weights.view(1, 1, 1, -1)

    # Prepare output dictionary - weights always exposed for loss/metric nodes
    outputs = {"selected": selected, "weights": weights}

    return outputs
```

`SpatialSpectralCNN2D`cuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")modelcuvis_ai_inspecscrap.node.classification.cnn2dSpatial-spectral 2D-CNN over a patch (bands as input channels).classhsilearntorch

Spatial-spectral 2D-CNN over a patch (bands as input channels).

Inputs

| Port      | Dtype     | Shape              | Description                                                  |
| --------- | --------- | ------------------ | ------------------------------------------------------------ |
| `patches` | `float32` | `[-1, -1, -1, -1]` | Center-pixel patches [N, P, P, C] (P=1 for the spectral MLP) |

Outputs

| Port     | Dtype     | Shape      | Description                             |
| -------- | --------- | ---------- | --------------------------------------- |
| `logits` | `float32` | `[-1, -1]` | Per-patch class logits [N, num_classes] |

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`SpectralAngleMapper`modelcuvis_ai.node.spectral_angle_mapperCompute per-pixel spectral angle against one or more reference spectra.classhsinumpystateful

#### SpectralAngleMapper

```python
SpectralAngleMapper(num_channels=None, eps=1e-12, **kwargs)
```

Bases: `Node`

Compute per-pixel spectral angle against one or more reference spectra.

Pixels and references are divided by their own mean before the angle, which leaves the angle of positive spectra unchanged; a pixel whose mean is negative (dark, noisy raw data) gets `pi` minus its angle. A zero reference (an object absent from the frame) scores `pi / 2` everywhere. The extra memory of a forward pass is about four `[B, H, W, N]` tensors and one copy of the cube.

Parameters:

| Name           | Type    | Description                                                           | Default |
| -------------- | ------- | --------------------------------------------------------------------- | ------- |
| `num_channels` | `int`   | Channel count C the cube must have; None (default) accepts any count. | `None`  |
| `eps`          | `float` | Guard against division by a zero mean or norm (default 1e-12).        | `1e-12` |

Source code in `cuvis_ai/node/spectral_angle_mapper.py`

```python
def __init__(self, num_channels: int | None = None, eps: float = 1e-12, **kwargs: Any) -> None:
    eps = require_eps(eps)
    if num_channels is not None and int(num_channels) <= 0:
        raise ValueError(f"num_channels must be > 0, got {num_channels}")
    self.num_channels = int(num_channels) if num_channels is not None else None
    self.eps = float(eps)
    super().__init__(num_channels=self.num_channels, eps=self.eps, **kwargs)
```

##### forward

```python
forward(cube, spectral_signature, **_)
```

Run spectral-angle scoring for all references.

Source code in `cuvis_ai/node/spectral_angle_mapper.py`

```python
@torch.no_grad()
def forward(
    self,
    cube: torch.Tensor,
    spectral_signature: torch.Tensor,
    **_: Any,
) -> dict[str, torch.Tensor]:
    """Run spectral-angle scoring for all references."""
    ref = spectral_signature.squeeze(1).squeeze(1)  # [N, C]
    channels = int(cube.shape[-1])
    if ref.shape[0] == 0:
        raise ValueError("SpectralAngleMapper: spectral_signature holds no reference spectrum.")
    if int(ref.shape[-1]) != channels:
        raise ValueError(
            f"SpectralAngleMapper: the cube has {channels} channels but the references have "
            f"{int(ref.shape[-1])}."
        )
    if self.num_channels is not None and channels != self.num_channels:
        raise ValueError(
            f"SpectralAngleMapper: num_channels is {self.num_channels} but the cube has "
            f"{channels} channels."
        )
    ref_mean = ref.mean(dim=-1, keepdim=True)
    ref_norm = ref / (ref_mean + self.eps)

    pixel_mean = cube.mean(dim=-1, keepdim=True)
    cube_norm = cube / (pixel_mean + self.eps)

    # one matrix product, without a [B, H, W, N, C] temporary
    dot = torch.einsum("bhwc,nc->bhwn", cube_norm, ref_norm)
    norms = cube_norm.norm(dim=-1, keepdim=True) * ref_norm.norm(dim=-1).view(1, 1, 1, -1)
    cos_sim = dot / (norms + self.eps)
    scores = torch.acos(cos_sim.clamp(-1.0, 1.0))

    best_scores = scores.amin(dim=-1, keepdim=True)
    identity_mask = scores.argmin(dim=-1).to(torch.int32) + 1

    return {
        "scores": scores,
        "best_scores": best_scores,
        "identity_mask": identity_mask,
    }
```

`SpectralMLPClassifier`cuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")modelcuvis_ai_inspecscrap.node.classification.mlpThree-layer per-pixel spectral MLP over the patch center pixel.classhsilearntorch

Three-layer per-pixel spectral MLP over the patch center pixel.

Inputs

| Port      | Dtype     | Shape              | Description                                                  |
| --------- | --------- | ------------------ | ------------------------------------------------------------ |
| `patches` | `float32` | `[-1, -1, -1, -1]` | Center-pixel patches [N, P, P, C] (P=1 for the spectral MLP) |

Outputs

| Port     | Dtype     | Shape      | Description                             |
| -------- | --------- | ---------- | --------------------------------------- |
| `logits` | `float32` | `[-1, -1]` | Per-patch class logits [N, num_classes] |

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`SpectralSpatialCNN3D`cuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")modelcuvis_ai_inspecscrap.node.classification.cnn3dSpectral-spatial 3D-CNN over a patch, classifying the center pixel.classhsilearntorch

Spectral-spatial 3D-CNN over a patch, classifying the center pixel.

Inputs

| Port      | Dtype     | Shape              | Description                                                  |
| --------- | --------- | ------------------ | ------------------------------------------------------------ |
| `patches` | `float32` | `[-1, -1, -1, -1]` | Center-pixel patches [N, P, P, C] (P=1 for the spectral MLP) |

Outputs

| Port     | Dtype     | Shape      | Description                             |
| -------- | --------- | ---------- | --------------------------------------- |
| `logits` | `float32` | `[-1, -1]` | Per-patch class logits [N, num_classes] |

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`SteerViTExtractor`steervit[↗](https://github.com/cubert-hyperspectral/cuvis-ai-steervit "Open plugin repo")modelcuvis_ai_steervit.node.steervitPrompt-steered SteerViT patch features and the zero-shot anomaly map of an RGB frame.anomtorch

Prompt-steered SteerViT patch features and the zero-shot anomaly map of an RGB frame.

Inputs

| Port        | Dtype     | Shape             | Description                                                                                                                         |
| ----------- | --------- | ----------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `rgb_image` | `float32` | `[-1, -1, -1, 3]` | RGB frame [B, H, W, 3] in [0, 1], e.g. a stretched false-RGB projection; resized to the model resolution and normalised internally. |

Outputs

| Port            | Dtype     | Shape              | Description                                                                                                                                                              |
| --------------- | --------- | ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `features`      | `float32` | `[-1, -1, -1, -1]` | Prompt-steered patch tokens on the patch grid [B, G, G, D] ([B, 24, 24, 768] for ViT-B/14 at 336 px), steered by `feature_prompt`; the input of a PatchCore memory bank. |
| `scores`        | `float32` | `[-1, -1, -1, 1]`  | Zero-shot prompted anomaly map \[B, H, W, 1\]: activation of the segmentation logits averaged over `prompts`, bilinearly upsampled to the input size.                    |
| `anomaly_score` | `float32` | `[-1]`             | Image-level score \[B\]: mean of the top topk_frac pixels of `scores`.                                                                                                   |

[View plugin repo (v0.5.1)](https://github.com/cubert-hyperspectral/cuvis-ai-steervit/tree/v0.5.1)

`SubspaceDistances`modelcuvis_ai.node.anomaly.subspace_distancesScore distance and orthogonal distance of every pixel to a fitted subspace model.anomhsionnxstatefultorch

#### SubspaceDistances

```python
SubspaceDistances(n_components, **kwargs)
```

Bases: `Node`

Score distance and orthogonal distance of every pixel to a fitted subspace model.

A reduction node such as `TrainablePCA` describes normal data by a few component scores per pixel (its coordinates in the kept components) and a reconstruction of the pixel from them. This node measures how far a pixel lies from that description in the two ways SIMCA uses:

- `score_distance`: the squared Mahalanobis distance of the component scores to those of the fit data, `(t - m)^T S^-1 (t - m)`. For PCA this is Hotelling's T2.
- `orthogonal_distance`: the squared residual between the pixel and its reconstruction, `sum((x - x_hat)^2)` over the channels, known as Q.

The node reads component scores and reconstruction from its inputs and knows nothing about the reduction that made them, so any node with a `projected` and a `reconstructed` output can feed it. The statistical fit learns the mean and the covariance of the component scores and must see normal data only.

The fit keeps its statistics in float64 and turns the covariance into a whitening matrix `W` with `W^T W = S^-1`, through the eigen-decomposition of the correlation matrix; the score distance is the squared length of `W (t - m)`. Working on the correlation matrix makes the result independent of the scale of each component (a whitened PCA gives the same value), however far apart the component variances lie, and the whitening form keeps the distance non-negative in float32. A component without any variance on the fit data, and components that are exactly collinear there, are an error: they leave a direction of the score space that the fit data does not span, and a pixel that departs along it would have no score distance.

Parameters:

| Name           | Type  | Description                                                                                                                                                        | Default    |
| -------------- | ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------- |
| `n_components` | `int` | Number of score components K, the last dimension of projected. It must equal the component count of the reduction node; port validation and the fit both check it. | *required* |

Source code in `cuvis_ai/node/anomaly/subspace_distances.py`

```python
def __init__(self, n_components: int, **kwargs: Any) -> None:
    self.n_components = require_int("n_components", n_components, 1)

    super().__init__(n_components=self.n_components, **kwargs)

    self.register_buffer("score_mean", torch.zeros(self.n_components, dtype=torch.float32))
    self.register_buffer("score_whitening", torch.eye(self.n_components, dtype=torch.float32))
```

##### statistical_initialization

```python
statistical_initialization(input_stream)
```

Learn the mean and the whitening matrix of the component scores from normal data.

Parameters:

| Name           | Type          | Description                                                      | Default    |
| -------------- | ------------- | ---------------------------------------------------------------- | ---------- |
| `input_stream` | `InputStream` | Batches keyed by input port name; only projected enters the fit. | *required* |

Raises:

| Type         | Description                                                                                                                                                                    |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ValueError` | The stream holds no pixels, projected does not have n_components components, the component scores are not finite, one of them has no variance, or they are linearly dependent. |

Source code in `cuvis_ai/node/anomaly/subspace_distances.py`

```python
def statistical_initialization(self, input_stream: InputStream) -> None:
    """Learn the mean and the whitening matrix of the component scores from normal data.

    Parameters
    ----------
    input_stream : InputStream
        Batches keyed by input port name; only ``projected`` enters the fit.

    Raises
    ------
    ValueError
        The stream holds no pixels, ``projected`` does not have ``n_components``
        components, the component scores are not finite, one of them has no variance, or
        they are linearly dependent.
    """
    # A refit that raises must not leave the earlier whitening in use.
    self._statistically_initialized = False
    accumulator: WelfordAccumulator | None = None
    for batch in input_stream:
        scores = batch.get("projected")
        if scores is None:
            continue
        if scores.shape[-1] != self.n_components:
            raise ValueError(
                f"SubspaceDistances was built with n_components={self.n_components}, but "
                f"`projected` carries {scores.shape[-1]} components. Give both nodes the "
                "same number."
            )
        flat = scores.reshape(-1, self.n_components)
        if accumulator is None:
            # On the stream's device: the accumulator merges each batch into its own
            # buffers. float64 getters: a covariance rounded to float32 can stop being
            # positive definite when score components are strongly correlated.
            accumulator = WelfordAccumulator(
                self.n_components, track_covariance=True, dtype=torch.float64
            ).to(flat.device)
        accumulator.update(flat)

    if accumulator is None or accumulator.count < 2:
        raise ValueError(
            "SubspaceDistances received no pixels to fit on (it needs at least two)."
        )

    mean = accumulator.mean
    covariance = accumulator.cov
    if not (torch.isfinite(mean).all() and torch.isfinite(covariance).all()):
        raise ValueError(
            "SubspaceDistances found non-finite component scores in the fit data; check the cube and "
            "the reduction node for NaN or inf."
        )

    variance = covariance.diagonal()
    flat_components = torch.nonzero(variance <= 0).flatten().tolist()
    if flat_components:
        raise ValueError(
            f"Score component(s) {flat_components} have no variance on the fit data, so "
            "their distance is undefined. Lower n_components of the reduction node and of "
            "SubspaceDistances."
        )

    # Decompose the correlation matrix, which does not depend on the scale of a component,
    # so a whitened and an unwhitened reduction give the same T2.
    inverse_std = variance.rsqrt()
    correlation = covariance * torch.outer(inverse_std, inverse_std)
    eigenvalues, eigenvectors = torch.linalg.eigh(correlation)
    # A direction the fit data does not span (exactly collinear components) has an
    # eigenvalue at round-off level, possibly below zero. Leaving it out would score a
    # departure along it at zero, so it is refused like a component without variance.
    tolerance = eigenvalues.max() * self.n_components * torch.finfo(eigenvalues.dtype).eps
    if (eigenvalues <= tolerance).any():
        raise ValueError(
            "SubspaceDistances: the component scores are linearly dependent on the fit "
            "data (some components are exact combinations of others), so a pixel that "
            "departs along the direction they leave out has no score distance. Lower "
            "n_components of the reduction node and of SubspaceDistances."
        )
    # Row i of the whitening matrix is eigenvector i, scaled to unit variance. Checked in
    # the float32 it is stored in: scores near 1e-39 have a variance above zero in the
    # float64 statistics and a whitening that overflows.
    whitening = ((eigenvectors * eigenvalues.rsqrt()).T * inverse_std).to(
        self.score_whitening.dtype
    )
    if not torch.isfinite(whitening).all():
        raise ValueError(
            "SubspaceDistances: the component scores are too small for float32 (variance "
            f"down to {variance.min().item():.3g}), so their whitening overflows. Rescale "
            "the cube or the output of the reduction node."
        )

    self.score_mean.copy_(mean.to(self.score_mean.dtype))
    self.score_whitening.copy_(whitening)
    self._statistically_initialized = True
```

##### forward

```python
forward(data, projected, reconstructed, **_)
```

Return the score distance and the orthogonal distance of every pixel.

Parameters:

| Name            | Type     | Description                                          | Default    |
| --------------- | -------- | ---------------------------------------------------- | ---------- |
| `data`          | `Tensor` | Cube the reduction node was given [B, H, W, C].      | *required* |
| `projected`     | `Tensor` | Component scores [B, H, W, K].                       | *required* |
| `reconstructed` | `Tensor` | Cube rebuilt from the component scores [B, H, W, C]. | *required* |

Returns:

| Type                | Description                                                |
| ------------------- | ---------------------------------------------------------- |
| `dict[str, Tensor]` | score_distance and orthogonal_distance, each [B, H, W, 1]. |

Source code in `cuvis_ai/node/anomaly/subspace_distances.py`

```python
def forward(
    self, data: Tensor, projected: Tensor, reconstructed: Tensor, **_: Any
) -> dict[str, Tensor]:
    """Return the score distance and the orthogonal distance of every pixel.

    Parameters
    ----------
    data : Tensor
        Cube the reduction node was given [B, H, W, C].
    projected : Tensor
        Component scores [B, H, W, K].
    reconstructed : Tensor
        Cube rebuilt from the component scores [B, H, W, C].

    Returns
    -------
    dict[str, Tensor]
        ``score_distance`` and ``orthogonal_distance``, each [B, H, W, 1].
    """
    if not self._statistically_initialized:
        raise RuntimeError(
            "SubspaceDistances is not fitted. Run statistical_initialization() on normal "
            "data first."
        )

    # The component count too: one score per pixel would broadcast against the fitted mean.
    if (
        data.shape != reconstructed.shape
        or projected.shape[:-1] != data.shape[:-1]
        or projected.shape[-1] != self.n_components
    ):
        raise ValueError(
            f"SubspaceDistances: `data` {tuple(data.shape)}, `reconstructed` "
            f"{tuple(reconstructed.shape)} and `projected` {tuple(projected.shape)} must "
            "have the same pixel grid, `data` and `reconstructed` the same shape, and "
            f"`projected` {self.n_components} components (n_components)."
        )

    # In float32 on the input's device and with autocast off: a 16-bit matrix product
    # overflows the score distance when component variances are small.
    with torch.autocast(device_type=projected.device.type, enabled=False):
        mean = self.score_mean.to(device=projected.device)
        whitening = self.score_whitening.to(device=projected.device)
        whitened = torch.einsum("bhwk,lk->bhwl", projected.float() - mean, whitening)
        residual = data.float() - reconstructed.float()
        return {
            "score_distance": (whitened * whitened).sum(dim=-1, keepdim=True),
            "orthogonal_distance": (residual * residual).sum(dim=-1, keepdim=True),
        }
```

`SupervisedCIRSelector`modelcuvis_ai.node.channel_selectorSupervised CIR/NIR band selection with window constraints.dim-redhsilearnpretorch

#### SupervisedCIRSelector

```python
SupervisedCIRSelector(
    windows=(
        (840.0, 910.0),
        (650.0, 720.0),
        (500.0, 570.0),
    ),
    score_weights=(1.0, 1.0, 1.0),
    lambda_penalty=0.5,
    **kwargs,
)
```

Bases: `_SupervisedWindowSelectorBase`

Supervised CIR/NIR band selection with window constraints.

Windows are typically set to:

```text
- NIR: 840-910 nm
- Red: 650-720 nm
- Green: 500-570 nm
```

The selector chooses one band per window using a supervised score (Fisher + AUC + MI) with an mRMR-style redundancy penalty. `normalize_output=False` returns the three learned bands raw, see `ChannelSelectorBase`. In `statistical` mode the fit also fixes the display bounds of the chosen bands, see `SupervisedSelectorBase`.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    windows: Sequence[tuple[float, float]] = ((840.0, 910.0), (650.0, 720.0), (500.0, 570.0)),
    score_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    lambda_penalty: float = 0.5,
    **kwargs: Any,
) -> None:
    super().__init__(
        windows=windows,
        score_weights=score_weights,
        lambda_penalty=lambda_penalty,
        **kwargs,
    )
```

`SupervisedFullSpectrumSelector`modelcuvis_ai.node.channel_selectorSupervised selection without window constraints.dim-redhsilearnpretorch

#### SupervisedFullSpectrumSelector

```python
SupervisedFullSpectrumSelector(
    score_weights=(1.0, 1.0, 1.0),
    lambda_penalty=0.5,
    **kwargs,
)
```

Bases: `SupervisedSelectorBase`

Supervised selection without window constraints.

Picks the top-3 discriminative bands globally with an mRMR-style redundancy penalty applied over the full spectrum. `normalize_output=False` returns the three learned bands raw, see `ChannelSelectorBase`. In `statistical` mode the fit also fixes the display bounds of the chosen bands, see `SupervisedSelectorBase`.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    score_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    lambda_penalty: float = 0.5,
    **kwargs: Any,
) -> None:
    super().__init__(score_weights=score_weights, lambda_penalty=lambda_penalty, **kwargs)
```

`SupervisedSelectorBase`modelcuvis_ai.node.channel_selectorBase class for supervised band selection strategies.dim-redhsilearnpretorch

#### SupervisedSelectorBase

```python
SupervisedSelectorBase(
    num_spectral_bands,
    score_weights=(1.0, 1.0, 1.0),
    lambda_penalty=0.5,
    **kwargs,
)
```

Bases: `ChannelSelectorBase`

Base class for supervised band selection strategies.

This class adds an optional `mask` input port and implements common logic for statistical initialization via :meth:`fit`.

The mask is assumed to be binary (0/1), where 1 denotes the positive class (e.g. stone) and 0 denotes the negative class (e.g. lentil/background).

In `statistical` mode the fit also fixes the display bounds of the three chosen bands (the percentiles over the training cubes, reset on every fit); a checkpoint written by cuvis-ai up to 0.18.3 carries no bounds and renders per frame, with one warning at load, until the node is fitted again.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    num_spectral_bands: int,
    score_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    lambda_penalty: float = 0.5,
    **kwargs: Any,
) -> None:
    # the fit takes one weight each for the Fisher score, the AUC and the mutual
    # information
    weights = require_numbers("score_weights", score_weights, 3)
    # Call super().__init__ FIRST so Serializable captures hparams correctly
    super().__init__(
        num_spectral_bands=num_spectral_bands,
        score_weights=weights,
        lambda_penalty=lambda_penalty,
        **kwargs,
    )
    # Then set instance attributes
    self.num_spectral_bands = num_spectral_bands
    self.score_weights = tuple(weights)
    self.lambda_penalty = lambda_penalty
    # Initialize buffers with correct shapes (not empty)
    # selected_indices: always 3 for RGB
    # score buffers: num_spectral_bands
    self.register_buffer("selected_indices", torch.zeros(3, dtype=torch.long), persistent=True)
    self.register_buffer(
        "band_scores", torch.zeros(num_spectral_bands, dtype=torch.float32), persistent=True
    )
    self.register_buffer(
        "fisher_scores", torch.zeros(num_spectral_bands, dtype=torch.float32), persistent=True
    )
    self.register_buffer(
        "auc_scores", torch.zeros(num_spectral_bands, dtype=torch.float32), persistent=True
    )
    self.register_buffer(
        "mi_scores", torch.zeros(num_spectral_bands, dtype=torch.float32), persistent=True
    )
```

##### statistical_initialization

```python
statistical_initialization(input_stream)
```

Initialize band selection using supervised scoring.

Computes Fisher, AUC, and MI scores for each band, delegates to :meth:`_select_bands` for strategy-specific selection, and stores the 3 selected bands.

Parameters:

| Name           | Type          | Description                                            | Default    |
| -------------- | ------------- | ------------------------------------------------------ | ---------- |
| `input_stream` | `InputStream` | Training data stream with cube, mask, and wavelengths. | *required* |

Raises:

| Type         | Description                                       |
| ------------ | ------------------------------------------------- |
| `ValueError` | If band selection doesn't return exactly 3 bands. |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def statistical_initialization(self, input_stream: InputStream) -> None:
    """Initialize band selection using supervised scoring.

    Computes Fisher, AUC, and MI scores for each band, delegates to
    :meth:`_select_bands` for strategy-specific selection, and stores
    the 3 selected bands.

    Parameters
    ----------
    input_stream : InputStream
        Training data stream with cube, mask, and wavelengths.

    Raises
    ------
    ValueError
        If band selection doesn't return exactly 3 bands.
    """
    cubes, masks, wavelengths = self._collect_training_data(input_stream)
    band_scores, fisher_scores, auc_scores, mi_scores = _compute_band_scores_supervised(
        cubes,
        masks,
        wavelengths,
        self.score_weights,
    )
    corr_matrix = _compute_band_correlation_matrix(cubes, len(wavelengths))
    selected_indices = self._select_bands(band_scores, wavelengths, corr_matrix)
    if len(selected_indices) != 3:
        raise ValueError(f"{type(self).__name__} expected 3 bands, got {len(selected_indices)}")
    self._store_scores_and_indices(
        band_scores, fisher_scores, auc_scores, mi_scores, selected_indices
    )
    if self.norm_mode == NormMode.STATISTICAL and self.normalize_output:
        # The band choice may differ from the last fit, so the bounds start over. The
        # training cubes are already in memory: one more pass over them, not over the
        # stream.
        self.running_min.fill_(float("nan"))
        self.running_max.fill_(float("nan"))
        for cube in cubes:
            self._accumulate_statistical_bounds(
                self._compute_raw_rgb(torch.from_numpy(cube)[None], wavelengths)
            )
```

##### load_state_dict

```python
load_state_dict(state_dict, strict=True, assign=False)
```

Load the state dict; a statistical checkpoint without usable bounds says so once.

The band choice stays fitted (the base guard skips this class on purpose) and the node renders per frame until it is fitted again, which fills the bounds.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False) -> Any:
    """Load the state dict; a statistical checkpoint without usable bounds says so once.

    The band choice stays fitted (the base guard skips this class on purpose) and the
    node renders per frame until it is fitted again, which fills the bounds.
    """
    result = super().load_state_dict(state_dict, strict=strict, assign=assign)
    if (
        self.norm_mode == NormMode.STATISTICAL
        and self.normalize_output
        and self._statistically_initialized
        and not self._has_statistical_bounds()
    ):
        logger.warning(
            f"{type(self).__name__}: the checkpoint carries no usable normalisation bounds "
            "(the band choice was fitted without them: cuvis-ai up to 0.18.3, or "
            "normalize_output=False at fit time); rendering per frame until the node is "
            "fitted again."
        )
    return result
```

##### forward

```python
forward(cube, wavelengths, mask=None, context=None, **_)
```

Generate false-color RGB from selected bands.

Parameters:

| Name          | Type      | Description                                                         | Default    |
| ------------- | --------- | ------------------------------------------------------------------- | ---------- |
| `cube`        | `Tensor`  | Hyperspectral cube [B, H, W, C].                                    | *required* |
| `wavelengths` | `ndarray` | Wavelengths for each channel [C].                                   | *required* |
| `mask`        | `Tensor`  | Ground truth mask (unused in forward, required for initialization). | `None`     |
| `context`     | `Context` | Pipeline execution context (unused).                                | `None`     |
| `**_`         | `Any`     | Additional unused keyword arguments.                                | `{}`       |

Returns:

| Type             | Description                                                        |
| ---------------- | ------------------------------------------------------------------ |
| `dict[str, Any]` | Dictionary with "rgb_image" [B, H, W, 3] and "band_info" metadata. |

Raises:

| Type           | Description                                         |
| -------------- | --------------------------------------------------- |
| `RuntimeError` | If the node has not been statistically initialized. |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def forward(
    self,
    cube: torch.Tensor,
    wavelengths: np.ndarray,
    mask: torch.Tensor | None = None,  # noqa: ARG002
    context: Context | None = None,  # noqa: ARG002
    **_: Any,
) -> dict[str, Any]:
    """Generate false-color RGB from selected bands.

    Parameters
    ----------
    cube : torch.Tensor
        Hyperspectral cube [B, H, W, C].
    wavelengths : np.ndarray
        Wavelengths for each channel [C].
    mask : torch.Tensor, optional
        Ground truth mask (unused in forward, required for initialization).
    context : Context, optional
        Pipeline execution context (unused).
    **_ : Any
        Additional unused keyword arguments.

    Returns
    -------
    dict[str, Any]
        Dictionary with "rgb_image" [B, H, W, 3] and "band_info" metadata.

    Raises
    ------
    RuntimeError
        If the node has not been statistically initialized.
    """
    wavelengths_np = np.asarray(wavelengths, dtype=np.float32)
    rgb = self._normalize_rgb(self._compute_raw_rgb(cube, wavelengths_np))
    indices = self.selected_indices.tolist()

    band_info = {
        "strategy": self._strategy_name,
        "band_indices": indices,
        "band_wavelengths_nm": [float(wavelengths_np[i]) for i in indices],
        "score_weights": list(self.score_weights),
        "lambda_penalty": float(self.lambda_penalty),
        "normalized_output": self.normalize_output,
        **self._extra_band_info(wavelengths_np),
    }
    return {"rgb_image": rgb, "band_info": band_info}
```

`SupervisedWindowedSelector`modelcuvis_ai.node.channel_selectorSupervised band selection constrained to visible RGB windows.dim-redhsilearnpretorch

#### SupervisedWindowedSelector

```python
SupervisedWindowedSelector(
    windows=(
        (440.0, 500.0),
        (500.0, 580.0),
        (610.0, 700.0),
    ),
    score_weights=(1.0, 1.0, 1.0),
    lambda_penalty=0.5,
    **kwargs,
)
```

Bases: `_SupervisedWindowSelectorBase`

Supervised band selection constrained to visible RGB windows.

Similar to :class:`HighContrastSelector`, but uses label-driven scores. Default windows:

```text
- Blue: 440-500 nm
- Green: 500-580 nm
- Red: 610-700 nm
```

`normalize_output=False` returns the three learned bands raw, see `ChannelSelectorBase`. In `statistical` mode the fit also fixes the display bounds of the chosen bands, see `SupervisedSelectorBase`.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    windows: Sequence[tuple[float, float]] = ((440.0, 500.0), (500.0, 580.0), (610.0, 700.0)),
    score_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    lambda_penalty: float = 0.5,
    **kwargs: Any,
) -> None:
    super().__init__(
        windows=windows,
        score_weights=score_weights,
        lambda_penalty=lambda_penalty,
        **kwargs,
    )
```

`TrainablePCA`modelcuvis_ai.node.dimensionality_reductionTrainable PCA node with orthogonality regularization.dim-redhsilearnonnxprestatefultorch

#### TrainablePCA

```python
TrainablePCA(
    num_channels,
    n_components,
    whiten=False,
    init_method="svd",
    eps=1e-06,
    **kwargs,
)
```

Bases: `PCA`

Trainable PCA node with orthogonality regularization.

Source code in `cuvis_ai/node/dimensionality_reduction.py`

```python
def __init__(
    self,
    num_channels: int,
    n_components: int,
    whiten: bool = False,
    init_method: Literal["svd", "random"] = "svd",
    eps: float = 1e-6,
    **kwargs,
) -> None:
    self.whiten = whiten

    super().__init__(
        num_channels=num_channels,
        n_components=n_components,
        whiten=whiten,
        init_method=init_method,
        eps=eps,
        **kwargs,
    )

    # Buffers for statistical initialization (private to avoid conflicts with output ports)
    self.register_buffer("_mean", torch.empty(num_channels))
    self.register_buffer("_explained_variance", torch.empty(n_components))
    self.register_buffer("_components", torch.empty(n_components, num_channels))
```

##### statistical_initialization

```python
statistical_initialization(input_stream)
```

Initialize PCA components from data using covariance eigen decomposition.

Source code in `cuvis_ai/node/dimensionality_reduction.py`

```python
def statistical_initialization(self, input_stream: InputStream) -> None:
    """Initialize PCA components from data using covariance eigen decomposition."""
    # A refit that raises must not leave the earlier components in use.
    self._statistically_initialized = False
    acc = None
    for batch_data in input_stream:
        x = batch_data["data"]
        if x is not None:
            flat = x.reshape(-1, x.shape[-1])  # [B*H*W, C]
            if acc is None:
                # On the stream's device: the accumulator merges each batch into its own
                # buffers, so a CPU accumulator fails on the second CUDA batch.
                acc = WelfordAccumulator(flat.shape[1], track_covariance=True).to(flat.device)
            acc.update(flat)

    if acc is None or acc.count == 0:
        raise ValueError("No data provided for PCA initialization")

    self._mean = acc.mean.to(dtype=torch.float32)  # [C]
    cov = acc.cov.to(torch.float64)  # [C, C]

    # Eigen decomposition on covariance (equivalent to SVD on centered data)
    eigenvalues, eigenvectors = torch.linalg.eigh(cov)
    eigenvalues = eigenvalues.flip(0)
    eigenvectors = eigenvectors.flip(1)

    # Extract top n_components (rows = principal components)
    self._components = eigenvectors[:, : self.n_components].T.float()  # [n_components, C]
    self._explained_variance = eigenvalues[: self.n_components].float()  # [n_components]

    self._statistically_initialized = True
```

##### forward

```python
forward(data, **_)
```

Project data onto the fitted global components.

`reconstructed` is the cube rebuilt from the retained components, the mean plus the unwhitened scores times the components; the squared difference to `data` is the residual a subspace detector scores.

Source code in `cuvis_ai/node/dimensionality_reduction.py`

```python
def forward(self, data: Tensor, **_: Any) -> dict[str, Tensor]:
    """Project data onto the fitted global components.

    ``reconstructed`` is the cube rebuilt from the retained components, the mean plus the
    unwhitened scores times the components; the squared difference to ``data`` is the
    residual a subspace detector scores.
    """
    outputs = self._project_cube(data, reconstruct=True)

    if self._explained_variance.numel() > 0:
        outputs["explained_variance_ratio"] = self._variance_ratio(self._explained_variance).to(
            data.device
        )

    if self._components.numel() > 0:
        outputs["components"] = self._components

    return outputs
```

`YOLO26Detection`ultralytics[↗](https://github.com/cubert-hyperspectral/cuvis-ai-ultralytics "Open plugin repo")modelcuvis_ai_ultralytics.nodeRun YOLO26 raw tensor inference on a stride-aligned CHW RGB batch.batchedbboxdetimginferlearnrgbtorch

Run YOLO26 raw tensor inference on a stride-aligned CHW RGB batch.

Inputs

| Port           | Dtype     | Shape             | Description                                          |
| -------------- | --------- | ----------------- | ---------------------------------------------------- |
| `preprocessed` | `float32` | `[-1, 3, -1, -1]` | Channel-first RGB [B, 3, H', W'] from YOLOPreprocess |

Outputs

| Port        | Dtype     | Shape          | Description                |
| ----------- | --------- | -------------- | -------------------------- |
| `raw_preds` | `float32` | `[-1, -1, -1]` | Raw YOLO prediction tensor |

[View plugin repo (v0.1.5)](https://github.com/cubert-hyperspectral/cuvis-ai-ultralytics/tree/v0.1.5)

`OrthogonalityLoss`regularizercuvis_ai.node.lossesOrthogonality regularization loss for TrainablePCA.diffonnxtorchtrain

#### OrthogonalityLoss

```python
OrthogonalityLoss(weight=1.0, **kwargs)
```

Bases: `LossNode`

Orthogonality regularization loss for TrainablePCA.

Encourages PCA components to remain orthonormal during training. Loss = weight * ||W @ W.T - I||^2_F

Parameters:

| Name     | Type    | Description                                  | Default |
| -------- | ------- | -------------------------------------------- | ------- |
| `weight` | `float` | Weight for orthogonality loss (default: 1.0) | `1.0`   |

Source code in `cuvis_ai/node/losses.py`

```python
def __init__(self, weight: float = 1.0, **kwargs) -> None:
    self.weight = weight

    super().__init__(
        weight=weight,
        **kwargs,
    )
```

##### forward

```python
forward(components, **_)
```

Compute weighted orthogonality loss from PCA components.

Parameters:

| Name         | Type     | Description                                      | Default    |
| ------------ | -------- | ------------------------------------------------ | ---------- |
| `components` | `Tensor` | PCA components matrix [n_components, n_features] | *required* |

Returns:

| Type                | Description                                         |
| ------------------- | --------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "loss" key containing weighted loss |

Source code in `cuvis_ai/node/losses.py`

```python
def forward(self, components: Tensor, **_: Any) -> dict[str, Tensor]:
    """Compute weighted orthogonality loss from PCA components.

    Parameters
    ----------
    components : Tensor
        PCA components matrix [n_components, n_features]

    Returns
    -------
    dict[str, Tensor]
        Dictionary with "loss" key containing weighted loss
    """
    # Frobenius norm of W @ W.T - I
    gram = components @ components.T
    eye = torch.eye(components.shape[0], device=components.device, dtype=components.dtype)
    orth_loss = torch.sum((gram - eye) ** 2)
    return {"loss": self.weight * orth_loss}
```

`SelectorDiversityRegularizer`regularizercuvis_ai.node.lossesDiversity regularization for SoftChannelSelector.diffonnxtorchtrain

#### SelectorDiversityRegularizer

```python
SelectorDiversityRegularizer(weight=0.01, **kwargs)
```

Bases: `LossNode`

Diversity regularization for SoftChannelSelector.

Encourages diverse channel selection by penalizing concentration on few channels. Uses negative variance to encourage spread (higher variance = more diverse).

Parameters:

| Name     | Type    | Description                                         | Default |
| -------- | ------- | --------------------------------------------------- | ------- |
| `weight` | `float` | Weight for diversity regularization (default: 0.01) | `0.01`  |

Source code in `cuvis_ai/node/losses.py`

```python
def __init__(self, weight: float = 0.01, **kwargs) -> None:
    self.weight = weight
    super().__init__(
        weight=weight,
        **kwargs,
    )
```

##### forward

```python
forward(weights, **_)
```

Compute weighted diversity loss from selection weights.

Parameters:

| Name      | Type     | Description                            | Default    |
| --------- | -------- | -------------------------------------- | ---------- |
| `weights` | `Tensor` | Channel selection weights [n_channels] | *required* |

Returns:

| Type                | Description                                         |
| ------------------- | --------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "loss" key containing weighted loss |

Source code in `cuvis_ai/node/losses.py`

```python
def forward(self, weights: Tensor, **_: Any) -> dict[str, Tensor]:
    """Compute weighted diversity loss from selection weights.

    Parameters
    ----------
    weights : Tensor
        Channel selection weights [n_channels]

    Returns
    -------
    dict[str, Tensor]
        Dictionary with "loss" key containing weighted loss
    """
    # Negative population variance: minimizing the loss spreads the selection weights.
    return {"loss": -self.weight * weights.var(correction=0)}
```

`SelectorEntropyRegularizer`regularizercuvis_ai.node.lossesEntropy regularization for SoftChannelSelector.diffonnxtorchtrain

#### SelectorEntropyRegularizer

```python
SelectorEntropyRegularizer(
    weight=0.01, target_entropy=None, eps=1e-06, **kwargs
)
```

Bases: `LossNode`

Entropy regularization for SoftChannelSelector.

Encourages exploration by penalizing low-entropy (over-confident) selections. Computes entropy from selection weights and applies regularization.

Higher entropy = more uniform selection (encouraged early in training) Lower entropy = more peaked selection (emerges naturally as training progresses)

Parameters:

| Name             | Type    | Description                                                                                                                                                              | Default |
| ---------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------- |
| `weight`         | `float` | Weight for entropy regularization (default: 0.01) Positive weight encourages exploration (maximizes entropy) Negative weight encourages exploitation (minimizes entropy) | `0.01`  |
| `target_entropy` | `float` | Target entropy for regularization (default: None, no target) If set, uses squared error: (entropy - target)^2                                                            | `None`  |
| `eps`            | `float` | Small constant for numerical stability (default: 1e-6)                                                                                                                   | `1e-06` |

Source code in `cuvis_ai/node/losses.py`

```python
def __init__(
    self,
    weight: float = 0.01,
    target_entropy: float | None = None,
    eps: float = 1e-6,
    **kwargs,
) -> None:
    eps = require_eps(eps)
    self.weight = weight
    self.target_entropy = target_entropy
    self.eps = eps

    super().__init__(
        weight=weight,
        target_entropy=target_entropy,
        eps=eps,
        **kwargs,
    )
```

##### forward

```python
forward(weights, **_)
```

Compute entropy regularization loss from selection weights.

Parameters:

| Name      | Type     | Description                            | Default    |
| --------- | -------- | -------------------------------------- | ---------- |
| `weights` | `Tensor` | Channel selection weights [n_channels] | *required* |

Returns:

| Type                | Description                                               |
| ------------------- | --------------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "loss" key containing regularization loss |

Source code in `cuvis_ai/node/losses.py`

```python
def forward(self, weights: Tensor, **_: Any) -> dict[str, Tensor]:
    """Compute entropy regularization loss from selection weights.

    Parameters
    ----------
    weights : Tensor
        Channel selection weights [n_channels]

    Returns
    -------
    dict[str, Tensor]
        Dictionary with "loss" key containing regularization loss
    """
    # Normalize weights to probabilities
    probs = weights / (weights.sum() + self.eps)

    # Compute entropy: -sum(p * log(p))
    entropy = -(probs * torch.log(probs + self.eps)).sum()

    # Compute loss
    if self.target_entropy is not None:
        # Target-based regularization: minimize distance to target
        loss = (entropy - self.target_entropy) ** 2
    else:
        # Simple regularization:
        # maximize (positive weight) or minimize (negative weight) entropy
        loss = -entropy

    # Apply weight
    return {"loss": self.weight * loss}
```

`ClassMapAccumulator`sinkcuvis_ai.node.patch_inferenceScatter chunked patch predictions back into per-frame `[H, W]` class maps (sink).classmaskpost

#### ClassMapAccumulator

```python
ClassMapAccumulator(background_value=-1, **kwargs)
```

Bases: `Node`

Scatter chunked patch predictions back into per-frame `[H, W]` class maps (sink).

Consumes the provenance contract emitted by a patch-tiler data module (not by :class:`PatchSampler`): a tiler streams a frame's pixels through a classifier in batches, each patch tagged with its provenance `(frame_id, y, x)` plus the source frame `height`/`width`. This sink argmaxes the per-batch `logits` and writes each prediction into the right pixel of a per-frame map. After the run the finished maps are read from :attr:`class_maps`.

The run lifecycle is `reset()` (clear maps at the start) -> `forward()` per batch -> `close()` (no external resource; maps stay available via :attr:`class_maps`). One `[H, W]` map is retained per distinct `frame_id` until the next :meth:`reset`, so memory grows with the number of frames in a run; call `reset()` between runs. Per-frame eviction on long streams is out of scope.

Parameters:

| Name               | Type  | Description                                           | Default |
| ------------------ | ----- | ----------------------------------------------------- | ------- |
| `background_value` | `int` | Fill value for pixels no patch wrote to (default -1). | `-1`    |

Store the background fill and start with an empty map set.

Source code in `cuvis_ai/node/patch_inference.py`

```python
def __init__(self, background_value: int = -1, **kwargs: Any) -> None:
    """Store the background fill and start with an empty map set."""
    self.background_value = int(background_value)
    self._maps: dict[int, torch.Tensor] = {}
    super().__init__(background_value=self.background_value, **kwargs)
```

##### class_maps

```python
class_maps
```

Finished per-frame class maps `{frame_id: [H, W] int64}` (background = `background_value`).

##### reset

```python
reset()
```

Clear accumulated maps before a new prediction run (called by the Predictor).

Source code in `cuvis_ai/node/patch_inference.py`

```python
def reset(self) -> None:
    """Clear accumulated maps before a new prediction run (called by the Predictor)."""
    self._maps = {}
```

##### forward

```python
forward(logits, frame_id, y, x, height, width, **_)
```

Argmax the batch's logits and scatter each prediction into its frame's class map.

Parameters:

| Name       | Type     | Description                                                                                                                                            | Default    |
| ---------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------- |
| `logits`   | `Tensor` | Per-patch class logits [N, num_classes].                                                                                                               | *required* |
| `frame_id` | `Tensor` | Per-patch provenance \[N\]: source frame id, pixel row/column, and the source frame height/width used to size a frame's map the first time it is seen. | *required* |
| `y`        | `Tensor` | Per-patch provenance \[N\]: source frame id, pixel row/column, and the source frame height/width used to size a frame's map the first time it is seen. | *required* |
| `x`        | `Tensor` | Per-patch provenance \[N\]: source frame id, pixel row/column, and the source frame height/width used to size a frame's map the first time it is seen. | *required* |
| `height`   | `Tensor` | Per-patch provenance \[N\]: source frame id, pixel row/column, and the source frame height/width used to size a frame's map the first time it is seen. | *required* |
| `width`    | `Tensor` | Per-patch provenance \[N\]: source frame id, pixel row/column, and the source frame height/width used to size a frame's map the first time it is seen. | *required* |
| `**_`      | `Any`    | Additional unused keyword arguments (e.g. the pipeline context).                                                                                       | `{}`       |

Returns:

| Type             | Description                                                     |
| ---------------- | --------------------------------------------------------------- |
| `dict[str, Any]` | Empty dict (sink node); results accumulate in :attr:class_maps. |

Raises:

| Type         | Description                                                    |
| ------------ | -------------------------------------------------------------- |
| `IndexError` | If a patch's (y, x) falls outside its frame's (height, width). |

Source code in `cuvis_ai/node/patch_inference.py`

```python
@torch.no_grad()
def forward(
    self,
    logits: torch.Tensor,
    frame_id: torch.Tensor,
    y: torch.Tensor,
    x: torch.Tensor,
    height: torch.Tensor,
    width: torch.Tensor,
    **_: Any,
) -> dict[str, Any]:
    """Argmax the batch's logits and scatter each prediction into its frame's class map.

    Parameters
    ----------
    logits : torch.Tensor
        Per-patch class logits ``[N, num_classes]``.
    frame_id, y, x, height, width : torch.Tensor
        Per-patch provenance ``[N]``: source frame id, pixel row/column, and the source frame
        height/width used to size a frame's map the first time it is seen.
    **_ : Any
        Additional unused keyword arguments (e.g. the pipeline ``context``).

    Returns
    -------
    dict[str, Any]
        Empty dict (sink node); results accumulate in :attr:`class_maps`.

    Raises
    ------
    IndexError
        If a patch's ``(y, x)`` falls outside its frame's ``(height, width)``.
    """
    preds = logits.argmax(dim=-1).to(torch.long).cpu()
    fid_t, y_t, x_t = frame_id.cpu(), y.cpu(), x.cpu()
    h_t, w_t = height.cpu(), width.cpu()
    for fid in torch.unique(fid_t).tolist():
        sel = fid_t == fid
        fid = int(fid)
        if fid not in self._maps:
            h, w = int(h_t[sel][0]), int(w_t[sel][0])
            self._maps[fid] = torch.full((h, w), self.background_value, dtype=torch.long)
        cmap = self._maps[fid]
        h, w = cmap.shape
        ys, xs = y_t[sel], x_t[sel]
        if (ys < 0).any() or (ys >= h).any() or (xs < 0).any() or (xs >= w).any():
            raise IndexError(
                f"patch coordinates out of bounds for frame {fid} of size ({h}, {w})."
            )
        cmap[ys, xs] = preds[sel]
    return {}
```

##### close

```python
close()
```

No external resource to release; maps stay available via :attr:`class_maps`.

Source code in `cuvis_ai/node/patch_inference.py`

```python
def close(self) -> None:
    """No external resource to release; maps stay available via :attr:`class_maps`."""
```

`ClassMapAccumulator`cuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")sinkcuvis_ai_inspecscrap.node.class_map_accumulatorScatter chunked patch predictions back into per-frame `[H, W]` class maps (sink).classmaskpost

Scatter chunked patch predictions back into per-frame `[H, W]` class maps (sink).

Inputs

| Port       | Dtype     | Shape      | Description                             |
| ---------- | --------- | ---------- | --------------------------------------- |
| `logits`   | `float32` | `[-1, -1]` | Per-patch class logits [N, num_classes] |
| `frame_id` | `int64`   | `[-1]`     | Source frame id per patch [N]           |
| `y`        | `int64`   | `[-1]`     | Pixel row per patch [N]                 |
| `x`        | `int64`   | `[-1]`     | Pixel column per patch [N]              |
| `height`   | `int64`   | `[-1]`     | Source frame height per patch [N]       |
| `width`    | `int64`   | `[-1]`     | Source frame width per patch [N]        |

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`CocoTrackBBoxWriter`sinkcuvis_ai.node.json_fileWrite tracked bbox outputs into COCO tracking JSON.bboxmetatrack

#### CocoTrackBBoxWriter

```python
CocoTrackBBoxWriter(
    output_json_path,
    category_id_to_name=None,
    write_empty_frames=True,
    atomic_write=True,
    flush_interval=0,
    **kwargs,
)
```

Bases: `_BaseCocoTrackWriter`

Write tracked bbox outputs into COCO tracking JSON.

Source code in `cuvis_ai/node/json_file.py`

```python
def __init__(
    self,
    output_json_path: str,
    category_id_to_name: dict[int, str] | None = None,
    write_empty_frames: bool = True,
    atomic_write: bool = True,
    flush_interval: int = 0,
    **kwargs: Any,
) -> None:
    self.category_id_to_name: dict[int, str] = (
        dict(category_id_to_name) if category_id_to_name is not None else {0: "object"}
    )
    self.write_empty_frames = bool(write_empty_frames)
    self._frames_by_id: dict[int, dict[str, Any]] = {}

    super().__init__(
        output_json_path=output_json_path,
        atomic_write=atomic_write,
        flush_interval=flush_interval,
        category_id_to_name=self.category_id_to_name,
        write_empty_frames=write_empty_frames,
        **kwargs,
    )
```

##### forward

```python
forward(
    frame_id,
    bboxes,
    category_ids,
    confidences,
    track_ids,
    orig_hw,
    context=None,
    **_,
)
```

Store one frame of tracked bounding boxes for later export.

Source code in `cuvis_ai/node/json_file.py`

```python
def forward(
    self,
    frame_id: torch.Tensor,
    bboxes: torch.Tensor,
    category_ids: torch.Tensor,
    confidences: torch.Tensor,
    track_ids: torch.Tensor,
    orig_hw: torch.Tensor,
    context: Context | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Store one frame of tracked bounding boxes for later export."""
    frame_idx = self._parse_frame_id(frame_id)
    ids_1d = self._parse_vector(category_ids, port_name="category_ids")
    scores_1d = self._parse_vector(confidences, port_name="confidences")
    track_ids_1d = self._parse_vector(track_ids, port_name="track_ids")
    self._validate_alignment(ids_1d, scores_1d, "category_ids", "confidences")
    self._validate_alignment(ids_1d, track_ids_1d, "category_ids", "track_ids")

    h, w = int(orig_hw[0, 0]), int(orig_hw[0, 1])
    boxes_2d = bboxes[0] if bboxes.ndim == 3 else bboxes

    detections = _coco_box_detections(boxes_2d, ids_1d, scores_1d, track_ids_1d)

    if not detections and not self.write_empty_frames:
        return {}

    self._frames_by_id[frame_idx] = {
        "frame_idx": frame_idx,
        "height": h,
        "width": w,
        "detections": detections,
    }
    self._mark_dirty_and_maybe_flush()
    return {}
```

`CocoTrackMaskWriter`sinkcuvis_ai.node.json_fileWrite mask tracking outputs as COCO JSON in one of two dialects.maskmetatrack

#### CocoTrackMaskWriter

```python
CocoTrackMaskWriter(
    output_json_path,
    dialect="image",
    default_category_name="object",
    write_empty_frames=True,
    atomic_write=True,
    flush_interval=0,
    **kwargs,
)
```

Bases: `_BaseCocoTrackWriter`

Write mask tracking outputs as COCO JSON in one of two dialects.

The default `dialect="image"` emits standard image-keyed COCO: per-frame `images` records plus one annotation per (track, frame) carrying an RLE `segmentation`, `bbox`/`area`, and additive `track_id`/`score` keys — readable by pycocotools and every image-keyed COCO consumer. `dialect="video"` emits the legacy YouTube-VIS-shaped track dialect (top-level `videos`, one annotation per track with per-frame parallel arrays) for external video-COCO tooling.

Source code in `cuvis_ai/node/json_file.py`

```python
def __init__(
    self,
    output_json_path: str,
    dialect: str = "image",
    default_category_name: str = "object",
    write_empty_frames: bool = True,
    atomic_write: bool = True,
    flush_interval: int = 0,
    **kwargs: Any,
) -> None:
    if dialect not in {"image", "video"}:
        raise ValueError("dialect must be one of {'image', 'video'}.")
    if not default_category_name:
        raise ValueError("default_category_name must be a non-empty string.")

    self.dialect = dialect
    self.default_category_name = default_category_name
    self.write_empty_frames = bool(write_empty_frames)
    self._frame_hw_by_id: dict[int, tuple[int, int]] = {}
    self._track_segmentations: dict[int, dict[int, dict[str, Any]]] = {}
    self._track_scores: dict[int, dict[int, float]] = {}
    self._track_bboxes: dict[int, dict[int, list[float]]] = {}
    self._track_areas: dict[int, dict[int, float]] = {}
    self._track_category_ids: dict[int, int] = {}
    self._category_id_to_name: dict[int, str] = {}

    super().__init__(
        output_json_path=output_json_path,
        atomic_write=atomic_write,
        flush_interval=flush_interval,
        dialect=dialect,
        default_category_name=default_category_name,
        write_empty_frames=write_empty_frames,
        **kwargs,
    )
```

##### forward

```python
forward(
    frame_id,
    mask,
    object_ids,
    detection_scores,
    category_ids=None,
    category_semantics=None,
    context=None,
    **_,
)
```

Store one frame of tracked masks and metadata for later JSON export.

Source code in `cuvis_ai/node/json_file.py`

```python
def forward(
    self,
    frame_id: torch.Tensor,
    mask: torch.Tensor,
    object_ids: torch.Tensor,
    detection_scores: torch.Tensor,
    category_ids: torch.Tensor | None = None,
    category_semantics: torch.Tensor | None = None,
    context: Context | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Store one frame of tracked masks and metadata for later JSON export."""
    frame_idx = self._parse_frame_id(frame_id)
    mask_2d = self._parse_mask(mask)
    ids_1d = self._parse_vector(object_ids, port_name="object_ids")
    scores_1d = self._parse_vector(detection_scores, port_name="detection_scores")
    self._validate_alignment(ids_1d, scores_1d, "object_ids", "detection_scores")
    category_ids_1d: torch.Tensor | None = None
    if category_ids is not None:
        category_ids_1d = self._parse_vector(category_ids, port_name="category_ids")
        self._validate_alignment(ids_1d, category_ids_1d, "object_ids", "category_ids")
    self._update_category_semantics(category_semantics)

    frame_height = int(mask_2d.shape[0])
    frame_width = int(mask_2d.shape[1])

    # Replacing an existing frame should be idempotent.
    self._drop_frame(frame_idx)

    object_ids_list = ids_1d.to(dtype=torch.int64).cpu().tolist()
    detection_scores_list = scores_1d.to(dtype=torch.float32).cpu().tolist()
    category_ids_list = (
        category_ids_1d.to(dtype=torch.int64).cpu().tolist()
        if category_ids_1d is not None
        else [1] * len(object_ids_list)
    )
    score_by_obj_id: dict[int, float] = {
        int(obj_id): float(score)
        for obj_id, score in zip(object_ids_list, detection_scores_list, strict=False)
        if int(obj_id) > 0
    }
    for obj_id, category_id in zip(object_ids_list, category_ids_list, strict=False):
        oid = int(obj_id)
        cid = int(category_id)
        if oid <= 0:
            continue
        if cid <= 0:
            raise ValueError("category_ids must be positive for tracked objects.")
        existing_category_id = self._track_category_ids.get(oid)
        if existing_category_id is not None and existing_category_id != cid:
            raise ValueError(
                f"Track {oid} received conflicting category IDs: "
                f"{existing_category_id} vs {cid}."
            )
        self._track_category_ids.setdefault(oid, cid)
        fallback_name = self.default_category_name if cid == 1 else f"category_{cid}"
        self._category_id_to_name.setdefault(cid, fallback_name)
    present_obj_ids = {
        int(obj_id)
        for obj_id in mask_2d.to(dtype=torch.int64).unique().cpu().tolist()
        if int(obj_id) > 0
    }

    export_obj_ids: list[int] = []
    seen_obj_ids: set[int] = set()
    for obj_id in object_ids_list:
        oid = int(obj_id)
        if oid <= 0 or oid not in present_obj_ids or oid in seen_obj_ids:
            continue
        seen_obj_ids.add(oid)
        export_obj_ids.append(oid)

    if not export_obj_ids and not self.write_empty_frames:
        return {}

    self._frame_hw_by_id[frame_idx] = (frame_height, frame_width)

    for oid in export_obj_ids:
        obj_mask = mask_2d.eq(oid)
        if not bool(torch.any(obj_mask)):
            continue

        mask_np = obj_mask.to(dtype=torch.uint8).detach().cpu().numpy()
        rle_json = coco_rle_encode(mask_np)
        bbox = coco_rle_to_bbox(rle_json)
        area = coco_rle_area(rle_json)

        self._track_segmentations.setdefault(oid, {})[frame_idx] = rle_json
        self._track_scores.setdefault(oid, {})[frame_idx] = float(score_by_obj_id.get(oid, 0.0))
        self._track_bboxes.setdefault(oid, {})[frame_idx] = bbox
        self._track_areas.setdefault(oid, {})[frame_idx] = area

    self._mark_dirty_and_maybe_flush()
    return {}
```

`DetectionCocoJsonNode`sinkcuvis_ai.node.json_fileWrite frame-wise detections into COCO detection JSON.bboxdetmeta

#### DetectionCocoJsonNode

```python
DetectionCocoJsonNode(
    output_json_path,
    category_id_to_name=None,
    write_empty_frames=True,
    atomic_write=True,
    flush_interval=0,
    **kwargs,
)
```

Bases: `_BaseJsonWriterNode`

Write frame-wise detections into COCO detection JSON.

Source code in `cuvis_ai/node/json_file.py`

```python
def __init__(
    self,
    output_json_path: str,
    category_id_to_name: dict[int, str] | None = None,
    write_empty_frames: bool = True,
    atomic_write: bool = True,
    flush_interval: int = 0,
    **kwargs: Any,
) -> None:
    self.category_id_to_name: dict[int, str] = (
        dict(category_id_to_name) if category_id_to_name is not None else {0: "person"}
    )
    self.write_empty_frames = bool(write_empty_frames)
    self._frames_by_id: dict[int, dict[str, Any]] = {}

    super().__init__(
        output_json_path=output_json_path,
        atomic_write=atomic_write,
        flush_interval=flush_interval,
        category_id_to_name=self.category_id_to_name,
        write_empty_frames=write_empty_frames,
        **kwargs,
    )
```

##### forward

```python
forward(
    frame_id,
    bboxes,
    category_ids,
    confidences,
    orig_hw,
    context=None,
    **_,
)
```

Store one frame of detections for COCO JSON serialization.

Source code in `cuvis_ai/node/json_file.py`

```python
def forward(
    self,
    frame_id: torch.Tensor,
    bboxes: torch.Tensor,
    category_ids: torch.Tensor,
    confidences: torch.Tensor,
    orig_hw: torch.Tensor,
    context: Context | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Store one frame of detections for COCO JSON serialization."""
    frame_idx = self._parse_frame_id(frame_id)
    ids_1d = self._parse_vector(category_ids, port_name="category_ids")
    scores_1d = self._parse_vector(confidences, port_name="confidences")
    self._validate_alignment(ids_1d, scores_1d, "category_ids", "confidences")

    h, w = int(orig_hw[0, 0]), int(orig_hw[0, 1])
    boxes_2d = bboxes[0] if bboxes.ndim == 3 else bboxes

    detections = _coco_box_detections(boxes_2d, ids_1d, scores_1d)

    if not detections and not self.write_empty_frames:
        return {}

    self._frames_by_id[frame_idx] = {
        "frame_idx": frame_idx,
        "height": h,
        "width": w,
        "detections": detections,
    }
    self._mark_dirty_and_maybe_flush()
    return {}
```

`MontageColumnSink`cuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")sinkcuvis_ai_inspecscrap.node.montage_sinkStitch captioned montage columns into one side-by-side image with a legend (sink).imgpostrgb

Stitch captioned montage columns into one side-by-side image with a legend (sink).

Inputs

| Port                 | Dtype     | Shape             | Description                                                                |
| -------------------- | --------- | ----------------- | -------------------------------------------------------------------------- |
| `frame`              | `float32` | `[-1, -1, -1, 3]` | Captioned column panels [B, H, W, 3] in [0, 1]                             |
| `column_index`       | `int64`   | `[-1]`            | Column position per panel [B]                                              |
| `label_rgb` optional | `any`     | `[-1, -1, -1, 3]` | Optional colourised label map per panel [B, H, W, 3]; drives legend counts |

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`NumpyFeatureWriterNode`sinkcuvis_ai.node.numpy_fileSave per-frame feature tensors to `.npy` files.embmeta

#### NumpyFeatureWriterNode

```python
NumpyFeatureWriterNode(
    output_dir, prefix="features", **kwargs
)
```

Bases: `Node`

Save per-frame feature tensors to `.npy` files.

Writes one `.npy` file per frame, named `{prefix}_{frame_id:06d}.npy`. Useful for offline analysis, clustering, or evaluation of ReID embeddings.

Parameters:

| Name         | Type  | Description                           | Default      |
| ------------ | ----- | ------------------------------------- | ------------ |
| `output_dir` | `str` | Directory to write .npy files into.   | *required*   |
| `prefix`     | `str` | Filename prefix (default "features"). | `'features'` |

Source code in `cuvis_ai/node/numpy_file.py`

```python
def __init__(
    self,
    output_dir: str,
    prefix: str = "features",
    **kwargs: Any,
) -> None:
    self.output_dir = str(output_dir)
    self.prefix = str(prefix)
    self._dir_created = False
    super().__init__(output_dir=self.output_dir, prefix=self.prefix, **kwargs)
```

##### forward

```python
forward(features, frame_id, **_)
```

Write features to a `.npy` file.

Parameters:

| Name       | Type     | Description                                                   | Default    |
| ---------- | -------- | ------------------------------------------------------------- | ---------- |
| `features` | `Tensor` | [B, N, D] float32. Batch dimension is squeezed before saving. | *required* |
| `frame_id` | `Tensor` | (1,) int64 scalar frame index.                                | *required* |

Returns:

| Type   | Description             |
| ------ | ----------------------- |
| `dict` | Empty dict (sink node). |

Source code in `cuvis_ai/node/numpy_file.py`

```python
@torch.no_grad()
def forward(self, features: Tensor, frame_id: Tensor, **_: Any) -> dict[str, Tensor]:
    """Write features to a ``.npy`` file.

    Parameters
    ----------
    features : Tensor
        ``[B, N, D]`` float32. Batch dimension is squeezed before saving.
    frame_id : Tensor
        ``(1,)`` int64 scalar frame index.

    Returns
    -------
    dict
        Empty dict (sink node).
    """
    out_dir = Path(self.output_dir)
    if not self._dir_created:
        out_dir.mkdir(parents=True, exist_ok=True)
        self._dir_created = True

    fid = int(frame_id.item())
    # Squeeze batch dim: [B, N, D] → [N, D]
    array = features.squeeze(0).cpu().numpy()
    np.save(out_dir / f"{self.prefix}_{fid:06d}.npy", array)

    return {}
```

`PngWriter`sinkcuvis_ai.node.image_fileWrite RGB frames to PNG files on disk.imgrgb

#### PngWriter

```python
PngWriter(output_path, compression_level=6, **kwargs)
```

Bases: `Node`

Write RGB frames to PNG files on disk.

A sink node (no output ports): it consumes an `rgb_image` and writes one PNG per frame via :func:`torchvision.io.write_png`, so the final composite image drops straight out of the pipeline. Input is the canonical `[B, H, W, 3]` float32 in `[0, 1]`; it is scaled to `uint8` and written channels-first.

Naming. A single frame with no `frame_id` is written to `output_path` verbatim. With a `frame_id` (per-frame streaming) the index is appended as `{stem}_{frame_id:06d}{suffix}`; a multi-frame batch is written as `{stem}_{i:06d}{suffix}` per frame.

Parameters:

| Name                | Type  | Description                                                            | Default    |
| ------------------- | ----- | ---------------------------------------------------------------------- | ---------- |
| `output_path`       | `str` | Destination PNG path. Its parent directory is created on construction. | *required* |
| `compression_level` | `int` | zlib compression level 0-9 forwarded to write_png (default 6).         | `6`        |

Source code in `cuvis_ai/node/image_file.py`

```python
def __init__(self, output_path: str, compression_level: int = 6, **kwargs: Any) -> None:
    if not 0 <= compression_level <= 9:
        raise ValueError("compression_level must be in [0, 9]")
    self.output_path = Path(output_path)
    self.compression_level = int(compression_level)
    self.output_path.parent.mkdir(parents=True, exist_ok=True)
    super().__init__(
        output_path=str(self.output_path),
        compression_level=self.compression_level,
        **kwargs,
    )
```

##### forward

```python
forward(rgb_image, frame_id=None, **_)
```

Write each RGB frame to a PNG file.

Parameters:

| Name        | Type             | Description                                       | Default    |
| ----------- | ---------------- | ------------------------------------------------- | ---------- |
| `rgb_image` | `Tensor`         | [B, H, W, 3] float32 in [0, 1].                   | *required* |
| `frame_id`  | `Tensor or None` | (B,) int64 frame index used for per-frame naming. | `None`     |

Returns:

| Type   | Description             |
| ------ | ----------------------- |
| `dict` | Empty dict (sink node). |

Source code in `cuvis_ai/node/image_file.py`

```python
@torch.no_grad()
def forward(
    self,
    rgb_image: Tensor,
    frame_id: Tensor | None = None,
    **_: Any,
) -> dict[str, Tensor]:
    """Write each RGB frame to a PNG file.

    Parameters
    ----------
    rgb_image : Tensor
        ``[B, H, W, 3]`` float32 in ``[0, 1]``.
    frame_id : Tensor or None
        ``(B,)`` int64 frame index used for per-frame naming.

    Returns
    -------
    dict
        Empty dict (sink node).
    """
    n_frames = rgb_image.shape[0]
    fid = int(frame_id.reshape(-1)[0].item()) if frame_id is not None else None
    for i in range(n_frames):
        u8 = (rgb_image[i].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)  # [H, W, 3]
        chw = u8.permute(2, 0, 1).contiguous().cpu()
        write_png(chw, str(self._path_for(i, n_frames, fid)), self.compression_level)
    return {}
```

`TensorBoardMonitorNode`sinkcuvis_ai.node.monitorTensorBoard monitoring node for logging artifacts and metrics.evalmetatrain

#### TensorBoardMonitorNode

```python
TensorBoardMonitorNode(
    output_dir="./runs",
    run_name=None,
    comment="",
    flush_secs=120,
    **kwargs,
)
```

Bases: `Node`

TensorBoard monitoring node for logging artifacts and metrics.

This is a SINK node that logs visualizations (artifacts) and metrics to TensorBoard. Accepts optional inputs for artifacts and metrics, allowing predecessors to be filtered by execution_stage without causing errors.

Runs during train, val and test (the class-level `EXECUTION_STAGES`); inference pipelines skip it, so loading a trained pipeline for prediction writes no TensorBoard directory. To log a trained pipeline's artifacts over a dataset, run it at the test stage (`Predictor.predict(stage=ExecutionStage.TEST)`). The log directory and the `SummaryWriter` are created on the first `forward` or `log` call, never at construction, so building the node touches no disk.

Parameters:

| Name         | Type  | Description                                              | Default    |
| ------------ | ----- | -------------------------------------------------------- | ---------- |
| `output_dir` | `str` | Directory for TensorBoard logs (default: "./runs")       | `'./runs'` |
| `comment`    | `str` | Comment to append to log directory name (default: "")    | `''`       |
| `flush_secs` | `int` | How often to flush pending events to disk (default: 120) | `120`      |

Examples:

```pycon
>>> heatmap_viz = AnomalyHeatmap(cmap='hot', up_to=10)
>>> tensorboard_node = TensorBoardMonitorNode(output_dir="./runs")
>>> graph.connect(
...     (heatmap_viz.artifacts, tensorboard_node.artifacts),
... )
```

Source code in `cuvis_ai/node/monitor.py`

```python
def __init__(
    self,
    output_dir: str = "./runs",
    run_name: str | None = None,
    comment: str = "",
    flush_secs: int = 120,
    **kwargs,
) -> None:
    self.output_dir = Path(output_dir)
    self.run_name = run_name
    self.comment = comment
    self.flush_secs = flush_secs
    # Both stay unset until the first forward()/log(): resolving the run directory
    # creates it, and a pipeline that merely loads this node (or never runs it because
    # the stage prunes it) must leave no TensorBoard directory behind.
    self._writer: SummaryWriter | None = None
    self.log_dir: Path | None = None

    super().__init__(
        output_dir=str(output_dir),
        run_name=run_name,
        comment=comment,
        flush_secs=flush_secs,
        **kwargs,
    )
```

##### forward

```python
forward(artifacts=None, metrics=None, context=None)
```

Log artifacts and metrics to TensorBoard.

Parameters:

| Name        | Type             | Description                                                 | Default |
| ----------- | ---------------- | ----------------------------------------------------------- | ------- |
| `context`   | `Context`        | Execution context with stage, epoch, batch_idx, global_step | `None`  |
| `artifacts` | `list[Artifact]` | List of artifacts to log (default: None)                    | `None`  |
| `metrics`   | `list[Metric]`   | List of metrics to log (default: None)                      | `None`  |

Returns:

| Type   | Description                           |
| ------ | ------------------------------------- |
| `dict` | Empty dict (sink node has no outputs) |

Source code in `cuvis_ai/node/monitor.py`

```python
def forward(
    self,
    artifacts: list[Artifact] | None = None,
    metrics: list[Metric] | None = None,
    context: Context | None = None,
) -> dict:
    """Log artifacts and metrics to TensorBoard.

    Parameters
    ----------
    context : Context
        Execution context with stage, epoch, batch_idx, global_step
    artifacts : list[Artifact], optional
        List of artifacts to log (default: None)
    metrics : list[Metric], optional
        List of metrics to log (default: None)

    Returns
    -------
    dict
        Empty dict (sink node has no outputs)
    """
    if context is None:
        context = Context()

    stage = context.stage.value
    step = context.global_step
    self._ensure_writer()

    artifacts = _flatten_variadic(artifacts)
    if artifacts is not None:
        for artifact in artifacts:
            self._log_artifact(artifact, stage, step)
        logger.debug(f"Logged {len(artifacts)} artifacts to TensorBoard at step {step}")

    metrics = _flatten_variadic(metrics)
    if metrics is not None:
        for metric in metrics:
            self._log_metric(metric, stage, step)
        logger.debug(f"Logged {len(metrics)} metrics to TensorBoard at step {step}")

    return {}
```

##### log

```python
log(name, value, step)
```

Log a scalar value to TensorBoard.

This method provides a simple interface for external callers to log metrics directly, complementing the port-based logging, so their scalars land in the same TensorBoard directory as the graph metrics and artifacts.

Parameters:

| Name    | Type    | Description                                                  | Default    |
| ------- | ------- | ------------------------------------------------------------ | ---------- |
| `name`  | `str`   | Name/tag for the scalar (e.g., "train/loss", "val/accuracy") | *required* |
| `value` | `float` | Scalar value to log                                          | *required* |
| `step`  | `int`   | Global step number                                           | *required* |

Examples:

```pycon
>>> tensorboard_node = TensorBoardMonitorNode(output_dir="./runs")
>>> # From external trainer
>>> tensorboard_node.log("train/loss", 0.5, step=100)
```

Source code in `cuvis_ai/node/monitor.py`

```python
def log(self, name: str, value: float, step: int) -> None:
    """Log a scalar value to TensorBoard.

    This method provides a simple interface for external callers
    to log metrics directly, complementing the port-based logging,
    so their scalars land in the same TensorBoard directory as the
    graph metrics and artifacts.

    Parameters
    ----------
    name : str
        Name/tag for the scalar (e.g., "train/loss", "val/accuracy")
    value : float
        Scalar value to log
    step : int
        Global step number

    Examples
    --------
    >>> tensorboard_node = TensorBoardMonitorNode(output_dir="./runs")
    >>> # From external trainer
    >>> tensorboard_node.log("train/loss", 0.5, step=100)
    """
    self._ensure_writer().add_scalar(name, value, step)
```

##### cleanup

```python
cleanup()
```

Flush and close the TensorBoard writer if one was created; safe to call twice.

Source code in `cuvis_ai/node/monitor.py`

```python
def cleanup(self) -> None:
    """Flush and close the TensorBoard writer if one was created; safe to call twice."""
    writer = self._writer
    if writer is None:
        return
    self._writer = None
    try:
        writer.flush()
        writer.close()
        logger.debug("TensorBoard writer closed successfully")
    except Exception as e:
        logger.error(f"Failed to close TensorBoard writer: {e}")
```

`ToImage`sinkcuvis_ai.node.videoWrite incoming RGB frames to individual image files, one file per frame.img

#### ToImage

```python
ToImage(
    output_dir,
    filename_pattern="frame_{frame_id:06d}.png",
    frame_rotation=None,
    overlay_title=None,
    **kwargs,
)
```

Bases: `_FrameRenderMixin`, `Node`

Write incoming RGB frames to individual image files, one file per frame.

Mirrors :class:`ToVideoNode` but emits a standalone image per frame instead of an encoded video stream. Each file is written immediately and is complete on disk the moment `forward` returns, so there is no lazy encoder process and no explicit `close()` / finalization step (and none of the fragmented `movflags` playability caveats a streaming video has).

The output name comes from `filename_pattern` with the frame index substituted (the `{frame_id}` field); the image format is inferred from the pattern's file extension (for example `.png` or `.jpg`). When the batch carries a `frame_id` port, that value drives both the filename and the text overlay; otherwise a running per-node counter is used. A pattern without a `{frame_id}` field writes every frame to the same file (last wins).

Parameters:

| Name               | Type  | Description                                                                                                                                                     | Default                                                                                                                      |
| ------------------ | ----- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `output_dir`       | `str` | Directory the image files are written to. Created if missing.                                                                                                   | *required*                                                                                                                   |
| `filename_pattern` | `str` | str.format pattern for each file's name, receiving frame_id as a keyword field. The extension selects the image format. Default is "frame\_{frame_id:06d}.png". | `'frame_{frame_id:06d}.png'`                                                                                                 |
| `frame_rotation`   | \`int | None\`                                                                                                                                                          | Optional frame rotation in degrees; same semantics and accepted values as :class:ToVideoNode. Default is None (no rotation). |
| `overlay_title`    | \`str | None\`                                                                                                                                                          | Optional static title rendered at the top center with its own darkened background block. Default is None.                    |

Source code in `cuvis_ai/node/video.py`

```python
def __init__(
    self,
    output_dir: str,
    filename_pattern: str = "frame_{frame_id:06d}.png",
    frame_rotation: int | None = None,
    overlay_title: str | None = None,
    **kwargs: Any,
) -> None:
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ValueError("output_dir must be a non-empty string")
    if not isinstance(filename_pattern, str) or not filename_pattern.strip():
        raise ValueError("filename_pattern must be a non-empty string")
    if not Path(filename_pattern).suffix:
        raise ValueError(
            "filename_pattern must include an image extension (e.g. '.png', '.jpg')"
        )

    self.output_dir = Path(output_dir)
    self.filename_pattern = filename_pattern
    self.frame_rotation = normalize_rotation(frame_rotation, name="frame_rotation")
    self.overlay_title = (
        None
        if overlay_title is None or not str(overlay_title).strip()
        else str(overlay_title).strip()
    )
    self._frame_counter = 0

    self.output_dir.mkdir(parents=True, exist_ok=True)

    super().__init__(
        output_dir=output_dir,
        filename_pattern=filename_pattern,
        frame_rotation=frame_rotation,
        overlay_title=self.overlay_title,
        **kwargs,
    )
```

##### forward

```python
forward(rgb_image, frame_id=None, context=None, **_)
```

Write each incoming RGB frame to its own image file.

Returns:

| Type   | Description             |
| ------ | ----------------------- |
| `dict` | Empty dict (sink node). |

Source code in `cuvis_ai/node/video.py`

```python
def forward(
    self,
    rgb_image: torch.Tensor,
    frame_id: torch.Tensor | None = None,
    context: Context | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Write each incoming RGB frame to its own image file.

    Returns
    -------
    dict
        Empty dict (sink node).
    """
    rgb_u8 = self._to_uint8_batch(rgb_image)

    for b, frame in enumerate(rgb_u8):
        self._draw_title_overlay(frame)
        if frame_id is not None and b < len(frame_id):
            fid = int(frame_id[b].item())
            draw_text(frame, 8, 8, f"frame {fid}", (255, 255, 255), scale=2, bg=True)
        else:
            fid = self._frame_counter
        frame = self._rotate_frame(frame)
        self._write_frame(frame, fid)
        self._frame_counter += 1

    return {}
```

`ToVideoNode`sinkcuvis_ai.node.videoWrite incoming RGB frames directly to a video file via ffmpeg.vid

#### ToVideoNode

```python
ToVideoNode(
    output_video_path,
    frame_rate=10.0,
    frame_rotation=None,
    video_codec="libx264",
    bitrate="12M",
    overlay_title=None,
    write_mode="full",
    **kwargs,
)
```

Bases: `_FrameRenderMixin`, `Node`

Write incoming RGB frames directly to a video file via ffmpeg.

This node lazily starts a single `ffmpeg` subprocess on the first frame and pipes raw `rgb24` bytes to its stdin; ffmpeg handles encoding, bitrate control, and muxing. `close()` sends EOF and waits for ffmpeg to flush the trailer — callers must invoke it explicitly (e.g. in a `finally` block of the enclosing pipeline driver) to surface encoder errors.

The ffmpeg binary is resolved via `imageio_ffmpeg` by default (bundled with the wheel — no system install needed). Override with the `CUVIS_AI_FFMPEG_BIN` environment variable to point at a custom build (e.g. one with `h264_nvenc` / `vaapi` / `amf` hardware encoders).

Parameters:

| Name                | Type    | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                             | Default                                                                                                                                                                                                                        |
| ------------------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `output_video_path` | `str`   | Output path for the generated video file (for example .mp4).                                                                                                                                                                                                                                                                                                                                                                                                            | *required*                                                                                                                                                                                                                     |
| `frame_rate`        | `float` | Video frame rate in frames per second. Must be positive. Default is 10.0.                                                                                                                                                                                                                                                                                                                                                                                               | `10.0`                                                                                                                                                                                                                         |
| `frame_rotation`    | \`int   | None\`                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Optional frame rotation in degrees. Supported values are -90, 90, 180 (and aliases 270, -270, -180). Positive values rotate anticlockwise (counterclockwise), negative values rotate clockwise. Default is None (no rotation). |
| `video_codec`       | `str`   | ffmpeg -c:v codec name (e.g. "libx264", "libx265"). Default is "libx264".                                                                                                                                                                                                                                                                                                                                                                                               | `'libx264'`                                                                                                                                                                                                                    |
| `bitrate`           | `str`   | ffmpeg -b:v target bitrate (e.g. "12M", "8000k"). Default is "12M".                                                                                                                                                                                                                                                                                                                                                                                                     | `'12M'`                                                                                                                                                                                                                        |
| `overlay_title`     | \`str   | None\`                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Optional static title rendered at the top center with its own slim darkened background block. Default is None.                                                                                                                 |
| `write_mode`        | `str`   | How the mp4 is finalized. "full" (default) writes a standard file with -movflags +faststart (the moov atom is moved to the front on a clean close()); best for a finished run whose driver calls close(), but unreadable until then. "partial" writes a fragmented mp4 (-movflags +frag_keyframe+empty_moov+default_base_moof) that stays playable during recording and after an unclean stop; use it for a streaming / gRPC session with no guaranteed driver close(). | `'full'`                                                                                                                                                                                                                       |

Source code in `cuvis_ai/node/video.py`

```python
def __init__(
    self,
    output_video_path: str,
    frame_rate: float = 10.0,
    frame_rotation: int | None = None,
    video_codec: str = "libx264",
    bitrate: str = "12M",
    overlay_title: str | None = None,
    write_mode: str = "full",
    **kwargs: Any,
) -> None:
    if frame_rate <= 0:
        raise ValueError("frame_rate must be > 0")
    if not isinstance(video_codec, str) or not video_codec.strip():
        raise ValueError("video_codec must be a non-empty string")
    if not isinstance(bitrate, str) or not bitrate.strip():
        raise ValueError("bitrate must be a non-empty string (e.g. '12M', '8000k')")
    if write_mode not in self._WRITE_MODE_MOVFLAGS:
        raise ValueError(
            f"write_mode must be one of {sorted(self._WRITE_MODE_MOVFLAGS)}, got {write_mode!r}"
        )

    self.output_video_path = Path(output_video_path)
    self.frame_rate = float(frame_rate)
    self.frame_rotation = normalize_rotation(frame_rotation, name="frame_rotation")
    self.video_codec = video_codec.strip()
    self.bitrate = bitrate.strip()
    self.write_mode = write_mode
    self.movflags = self._WRITE_MODE_MOVFLAGS[write_mode]
    self.overlay_title = (
        None
        if overlay_title is None or not str(overlay_title).strip()
        else str(overlay_title).strip()
    )
    if self.overlay_title:
        warnings.warn(
            "ToVideoNode renders overlay_title with cv2; it will move to the shared torch "
            "text renderer (cuvis_ai.utils.torch_draw.draw_text) in v1.0.",
            DeprecationWarning,
            stacklevel=2,
        )
    self._proc: subprocess.Popen[bytes] | None = None
    self._frame_size: tuple[int, int] | None = None
    # Records a teardown-time finalize failure (see cleanup()); None until one happens.
    self._finalize_error: str | None = None

    self.output_video_path.parent.mkdir(parents=True, exist_ok=True)

    super().__init__(
        output_video_path=output_video_path,
        frame_rate=frame_rate,
        frame_rotation=frame_rotation,
        video_codec=self.video_codec,
        bitrate=self.bitrate,
        overlay_title=self.overlay_title,
        write_mode=write_mode,
        **kwargs,
    )
```

##### forward

```python
forward(rgb_image, frame_id=None, context=None, **_)
```

Append incoming RGB frames to the configured video file.

Returns:

| Type   | Description             |
| ------ | ----------------------- |
| `dict` | Empty dict (sink node). |

Source code in `cuvis_ai/node/video.py`

```python
def forward(
    self,
    rgb_image: torch.Tensor,
    frame_id: torch.Tensor | None = None,
    context: Context | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Append incoming RGB frames to the configured video file.

    Returns
    -------
    dict
        Empty dict (sink node).
    """
    rgb_u8 = self._to_uint8_batch(rgb_image)

    for b, frame in enumerate(rgb_u8):
        self._draw_title_overlay(frame)
        if frame_id is not None and b < len(frame_id):
            fid = int(frame_id[b].item())
            draw_text(frame, 8, 8, f"frame {fid}", (255, 255, 255), scale=2, bg=True)
        frame = self._rotate_frame(frame)
        height, width = int(frame.shape[0]), int(frame.shape[1])
        if self._proc is None:
            self._init_ffmpeg(height=height, width=width)
        elif self._frame_size != (height, width):
            raise ValueError(
                f"All frames must share one size. Expected {self._frame_size}, got {(height, width)}"
            )

        assert self._proc is not None and self._proc.stdin is not None
        frame_bytes = np.ascontiguousarray(frame.numpy()).tobytes()
        try:
            self._proc.stdin.write(frame_bytes)
        except (BrokenPipeError, OSError) as exc:
            stderr_text = self._collect_stderr_after_exit()
            returncode = self._proc.poll()
            raise RuntimeError(
                f"ffmpeg exited during frame write (returncode={returncode}): {stderr_text}"
            ) from exc

    return {}
```

##### close

```python
close()
```

Flush EOF to ffmpeg, wait for mux, and surface any encoder errors.

Idempotent — repeated calls are no-ops. Must be called explicitly by the pipeline driver; do not rely on `__del__` for normal teardown.

Source code in `cuvis_ai/node/video.py`

```python
def close(self) -> None:
    """Flush EOF to ffmpeg, wait for mux, and surface any encoder errors.

    Idempotent — repeated calls are no-ops. Must be called explicitly by the
    pipeline driver; do not rely on ``__del__`` for normal teardown.
    """
    proc = self._proc
    if proc is None:
        return
    self._proc = None

    if proc.stdin is not None:
        try:
            proc.stdin.close()
        except (BrokenPipeError, OSError) as exc:
            logger.debug("ffmpeg stdin close raised during teardown: {}", exc)

    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"ffmpeg did not terminate for {self.output_video_path} (kill after 30s wait)"
            ) from None
        stderr_text = b""
        if proc.stderr is not None:
            try:
                stderr_text = proc.stderr.read() or b""
            except (ValueError, OSError):
                stderr_text = b""
        raise RuntimeError(
            "ffmpeg timed out during mux of "
            f"{self.output_video_path}: {stderr_text.decode('utf-8', errors='replace')}"
        ) from None

    stderr_text = b""
    if proc.stderr is not None:
        try:
            stderr_text = proc.stderr.read() or b""
        except (ValueError, OSError):
            stderr_text = b""

    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg exited with non-zero return code {proc.returncode} "
            f"for {self.output_video_path}: "
            f"{stderr_text.decode('utf-8', errors='replace')}"
        )
```

##### cleanup

```python
cleanup()
```

Finalize the video file when the hosting pipeline is torn down.

A gRPC/session pipeline has no explicit driver `close()` call, so the session-teardown `cleanup()` (invoked by `CuvisPipeline.cleanup` on session close, pipeline replacement, or run stop) is where the ffmpeg trailer gets flushed. `close()` is idempotent, so calling it here in addition to an explicit driver `close()` is safe.

`CuvisPipeline.cleanup` wraps each node's `cleanup()` in a bare try/except that only `logger.warning`s, so a finalize failure here (ffmpeg unable to write the `moov` trailer, leaving an unplayable file) would otherwise be indistinguishable from a benign teardown warning while the run still reports success. Surface it explicitly at ERROR level and record it on `_finalize_error` so callers/tests can detect the truncated output, then re-raise so nothing is silently hidden.

Source code in `cuvis_ai/node/video.py`

```python
def cleanup(self) -> None:
    """Finalize the video file when the hosting pipeline is torn down.

    A gRPC/session pipeline has no explicit driver ``close()`` call, so the
    session-teardown ``cleanup()`` (invoked by ``CuvisPipeline.cleanup`` on
    session close, pipeline replacement, or run stop) is where the ffmpeg
    trailer gets flushed. ``close()`` is idempotent, so calling it here in
    addition to an explicit driver ``close()`` is safe.

    ``CuvisPipeline.cleanup`` wraps each node's ``cleanup()`` in a bare
    try/except that only ``logger.warning``s, so a finalize failure here
    (ffmpeg unable to write the ``moov`` trailer, leaving an unplayable file)
    would otherwise be indistinguishable from a benign teardown warning while
    the run still reports success. Surface it explicitly at ERROR level and
    record it on ``_finalize_error`` so callers/tests can detect the truncated
    output, then re-raise so nothing is silently hidden.
    """
    try:
        self.close()
    except RuntimeError as exc:
        self._finalize_error = str(exc)
        logger.error(
            "ToVideoNode failed to finalize {} at pipeline teardown: {}",
            self.output_video_path,
            exc,
        )
        raise
    finally:
        super().cleanup()
```

`AnomalyDataNode`sourcecuvis_ai.node.dataCU3S data node with binary anomaly label mapping.hsimetaonnx

#### AnomalyDataNode

```python
AnomalyDataNode(
    normal_class_ids, anomaly_class_ids=None, **kwargs
)
```

Bases: `CU3SDataNode`

CU3S data node with binary anomaly label mapping.

Inherits shared CU3S normalization (cube + wavelengths) and additionally maps multi-class masks to binary anomaly masks: classes in `normal_class_ids` become 0, everything else (or `anomaly_class_ids` when given) becomes 1.

Source code in `cuvis_ai/node/data.py`

```python
def __init__(
    self, normal_class_ids: list[int], anomaly_class_ids: list[int] | None = None, **kwargs
) -> None:
    # Keep node params on the base Node for config/serialization compatibility.
    super().__init__(
        normal_class_ids=normal_class_ids, anomaly_class_ids=anomaly_class_ids, **kwargs
    )
    self._binary_mapper = BinaryAnomalyLabelMapper(
        normal_class_ids=normal_class_ids,
        anomaly_class_ids=anomaly_class_ids,
    )
```

##### forward

```python
forward(
    cube, mask=None, class_mask=None, wavelengths=None, **_
)
```

Apply CU3S normalization and optional binary anomaly mask mapping.

Source code in `cuvis_ai/node/data.py`

```python
def forward(
    self,
    cube: torch.Tensor,
    mask: torch.Tensor | None = None,
    class_mask: torch.Tensor | None = None,
    wavelengths: torch.Tensor | None = None,
    **_: Any,
) -> dict[str, torch.Tensor | np.ndarray]:
    """Apply CU3S normalization and optional binary anomaly mask mapping."""
    result = super().forward(cube=cube, mask=None, wavelengths=wavelengths, **_)

    if mask is not None:
        # Mapper expects channel-last mask: BHW -> BHWC.
        mask_4d = mask.unsqueeze(-1)
        mapped = self._binary_mapper.forward(cube=cube, mask=mask_4d, **_)
        result["mask"] = mapped["mask"]

    if class_mask is not None:
        # Expose the multi-class category-id labels as a port so downstream per-class metrics
        # can read them directly. This is a separate input from the binary `mask`: the data
        # module carries the multi-class ids in their own `class_mask` batch key.
        result["class_mask"] = class_mask.unsqueeze(-1).to(torch.int32)

    return result
```

`BBoxPrompt`sourcecuvis_ai.node.promptsEmit scheduled runtime bbox prompts plus overlay-friendly debug tensors.bboxinfermeta

#### BBoxPrompt

```python
BBoxPrompt(json_path, prompt_specs=None, **kwargs)
```

Bases: `Node`

Emit scheduled runtime bbox prompts plus overlay-friendly debug tensors.

Source code in `cuvis_ai/node/prompts.py`

```python
def __init__(
    self,
    json_path: str,
    prompt_specs: Sequence[str] | None = None,
    **kwargs: Any,
) -> None:
    self.json_path = Path(json_path)
    # Parsed as given, so that an item that is no string is refused as one.
    specs = list(prompt_specs or [])
    self._prompts_by_frame, self._frame_hw_by_id, self._default_hw = load_bbox_prompt_schedule(
        self.json_path,
        specs,
    )
    self._prompt_specs = [str(spec) for spec in specs]
    super().__init__(json_path=str(self.json_path), prompt_specs=self._prompt_specs, **kwargs)
```

##### forward

```python
forward(frame_id, context=None, **_)
```

Emit the scheduled bbox prompt list for `frame_id` or an empty list.

Source code in `cuvis_ai/node/prompts.py`

```python
def forward(
    self,
    frame_id: torch.Tensor,
    context: Context | None = None,  # noqa: ARG002
    **_: Any,
) -> dict[str, torch.Tensor | list[dict[str, float | int]]]:
    """Emit the scheduled bbox prompt list for ``frame_id`` or an empty list."""
    if frame_id is None or frame_id.numel() == 0:
        raise ValueError("BBoxPrompt requires a non-empty frame_id input.")

    current_frame_id = int(frame_id.reshape(-1)[0].item())
    # Raises for a frame the schedule has no size for; the loaders reject non-positive sizes.
    _resolve_frame_hw(current_frame_id, self._frame_hw_by_id, self._default_hw, self.json_path)
    prompts = self._prompts_by_frame.get(current_frame_id, [])
    prompts_out = [dict(prompt) for prompt in prompts]

    if prompts_out:
        boxes_xyxy = torch.tensor(
            [
                [prompt["x_min"], prompt["y_min"], prompt["x_max"], prompt["y_max"]]
                for prompt in prompts_out
            ],
            dtype=torch.float32,
        ).unsqueeze(0)
        object_ids = torch.tensor(
            [int(prompt["object_id"]) for prompt in prompts_out],
            dtype=torch.int64,
        ).unsqueeze(0)
    else:
        boxes_xyxy = torch.zeros((1, 0, 4), dtype=torch.float32)
        object_ids = torch.zeros((1, 0), dtype=torch.int64)

    return {
        "bboxes": prompts_out,
        "prompt_boxes_xyxy": boxes_xyxy,
        "prompt_object_ids": object_ids,
    }
```

`CU3SDataNode`sourcecuvis_ai.node.dataGeneral-purpose data node for CU3S hyperspectral sequences.hsimetaonnx

#### CU3SDataNode

Bases: `Node`

General-purpose data node for CU3S hyperspectral sequences.

This node normalizes common CU3S batch inputs for pipelines:

- converts `cube` from uint16 to float32
- passes optional `mask` through unchanged
- extracts 1D `wavelengths` from batched input

##### forward

```python
forward(
    cube, mask=None, wavelengths=None, mesu_index=None, **_
)
```

Normalize CU3S batch data for pipeline consumption.

Source code in `cuvis_ai/node/data.py`

```python
def forward(
    self,
    cube: torch.Tensor,
    mask: torch.Tensor | None = None,
    wavelengths: torch.Tensor | None = None,
    mesu_index: torch.Tensor | None = None,
    **_: Any,
) -> dict[str, torch.Tensor | np.ndarray]:
    """Normalize CU3S batch data for pipeline consumption."""
    result: dict[str, torch.Tensor | np.ndarray] = {"cube": cube.to(torch.float32)}

    # Keep the same behavior as existing data nodes: use first batch entry.
    if wavelengths is not None:
        result["wavelengths"] = wavelengths[0].cpu().numpy()

    if mask is not None:
        result["mask"] = mask

    if mesu_index is not None:
        result["mesu_index"] = mesu_index

    return result
```

`Cu3sDataModule`data modulecuvis_ai_dataloader[↗](https://github.com/cubert-hyperspectral/cuvis-ai-dataloader "Open plugin repo")sourcecuvis_ai_dataloader.data.datamodule_cu3sSingle cu3s recording with optional COCO annotations.

Single cu3s recording with optional COCO annotations.

Data module `cu3s` — pip extras: `cu3s`, `coco`.

[View plugin repo (v0.9.1)](https://github.com/cubert-hyperspectral/cuvis-ai-dataloader/tree/v0.9.1)

`DensePatchDataModule`data modulecuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")sourcecuvis_ai_inspecscrap.data.dense_patch_datamoduleEvery labelled pixel of the selected frames, served lazily as batch_size-wide patch batches.

Every labelled pixel of the selected frames, served lazily as batch_size-wide patch batches.

Data module `metal_scrap_dense_patch` — pip extras: `tiff`.

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`DetectionJsonReader`sourcecuvis_ai.node.json_fileRead COCO detection JSON and emit tensors per frame.bboxdetmeta

#### DetectionJsonReader

```python
DetectionJsonReader(json_path, **kwargs)
```

Bases: `Node`

Read COCO detection JSON and emit tensors per frame.

Outputs per call:

- frame_id: int64 [1]
- bboxes: float32 [1, N, 4] (xyxy)
- category_ids: int64 [1, N]
- confidences: float32 [1, N]
- orig_hw: int64 [1, 2]

Source code in `cuvis_ai/node/json_file.py`

```python
def __init__(self, json_path: str, **kwargs: Any) -> None:
    self.json_path = Path(json_path)
    if not self.json_path.exists():
        raise FileNotFoundError(f"JSON not found: {self.json_path}")

    with self.json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    self._images = {int(img["id"]): img for img in data.get("images", [])}
    self._annotations_by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in data.get("annotations", []):
        self._annotations_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    self._frame_ids = sorted(self._images.keys())
    self._cursor = 0

    super().__init__(json_path=str(self.json_path), **kwargs)
```

##### reset

```python
reset()
```

Rewind to the first frame.

Source code in `cuvis_ai/node/json_file.py`

```python
def reset(self) -> None:
    """Rewind to the first frame."""
    self._cursor = 0
```

##### forward

```python
forward(context=None, **_)
```

Emit detections for the next frame in the detection JSON stream.

Source code in `cuvis_ai/node/json_file.py`

```python
def forward(self, context: Context | None = None, **_: Any) -> dict[str, Any]:
    """Emit detections for the next frame in the detection JSON stream."""
    if self._cursor >= len(self._frame_ids):
        raise StopIteration("No more frames in detection JSON")

    frame_id = self._frame_ids[self._cursor]
    self._cursor += 1

    img = self._images[frame_id]
    anns = self._annotations_by_img.get(frame_id, [])

    bboxes = []
    cats = []
    scores = []
    for ann in anns:
        xyxy, category_id, score = _xyxy_category_score(ann, ann["bbox"])
        bboxes.append(xyxy)
        cats.append(category_id)
        scores.append(score)

    bboxes_t = (
        torch.tensor([bboxes], dtype=torch.float32)
        if bboxes
        else torch.empty((1, 0, 4), dtype=torch.float32)
    )
    cats_t = torch.tensor([cats], dtype=torch.int64)
    scores_t = torch.tensor([scores], dtype=torch.float32)

    h = int(img.get("height", 0))
    w = int(img.get("width", 0))
    orig_hw = torch.tensor([[h, w]], dtype=torch.int64)

    return {
        "frame_id": torch.tensor([frame_id], dtype=torch.int64),
        "bboxes": bboxes_t,
        "category_ids": cats_t,
        "confidences": scores_t,
        "orig_hw": orig_hw,
    }
```

`LentilsAnomalyDataNode`sourcecuvis_ai.node.dataDeprecated alias of :class:`AnomalyDataNode` (nothing lentils-specific inside).hsimetaonnx

#### LentilsAnomalyDataNode

```python
LentilsAnomalyDataNode(
    normal_class_ids, anomaly_class_ids=None, **kwargs
)
```

Bases: `AnomalyDataNode`

Deprecated alias of :class:`AnomalyDataNode` (nothing lentils-specific inside).

Kept so saved pipelines referencing the old class name keep loading.

Source code in `cuvis_ai/node/data.py`

```python
def __init__(
    self, normal_class_ids: list[int], anomaly_class_ids: list[int] | None = None, **kwargs
) -> None:
    # Keep node params on the base Node for config/serialization compatibility.
    super().__init__(
        normal_class_ids=normal_class_ids, anomaly_class_ids=anomaly_class_ids, **kwargs
    )
    self._binary_mapper = BinaryAnomalyLabelMapper(
        normal_class_ids=normal_class_ids,
        anomaly_class_ids=anomaly_class_ids,
    )
```

`MaskPrompt`sourcecuvis_ai.node.promptsEmit a scheduled label-map prompt mask for the requested frame.infermaskmeta

#### MaskPrompt

```python
MaskPrompt(json_path, prompt_specs=None, **kwargs)
```

Bases: `Node`

Emit a scheduled label-map prompt mask for the requested frame.

Source code in `cuvis_ai/node/prompts.py`

```python
def __init__(
    self,
    json_path: str,
    prompt_specs: Sequence[str] | None = None,
    **kwargs: Any,
) -> None:
    self.json_path = Path(json_path)
    # Parsed as given, so that an item that is no string is refused as one.
    specs = list(prompt_specs or [])
    self._masks_by_frame, self._frame_hw_by_id, self._default_hw = load_mask_prompt_schedule(
        self.json_path,
        specs,
    )
    self._prompt_specs = [str(spec) for spec in specs]
    super().__init__(json_path=str(self.json_path), prompt_specs=self._prompt_specs, **kwargs)
```

##### forward

```python
forward(frame_id, context=None, **_)
```

Emit the scheduled prompt label map for `frame_id` or an empty mask.

Source code in `cuvis_ai/node/prompts.py`

```python
def forward(
    self,
    frame_id: torch.Tensor,
    context: Context | None = None,  # noqa: ARG002
    **_: Any,
) -> dict[str, torch.Tensor]:
    """Emit the scheduled prompt label map for ``frame_id`` or an empty mask."""
    if frame_id is None or frame_id.numel() == 0:
        raise ValueError("MaskPrompt requires a non-empty frame_id input.")

    current_frame_id = int(frame_id.reshape(-1)[0].item())
    frame_hw = _resolve_frame_hw(
        current_frame_id,
        self._frame_hw_by_id,
        self._default_hw,
        self.json_path,
        fallback_on_placeholder=True,
    )
    label_map = self._masks_by_frame.get(current_frame_id)

    if label_map is None:
        mask_t = torch.zeros((1, frame_hw[0], frame_hw[1]), dtype=torch.int32)
    else:
        mask_t = (
            torch.from_numpy(np.array(label_map, copy=True)).unsqueeze(0).to(dtype=torch.int32)
        )
    return {"mask": mask_t}
```

`MetalScrapDataModule`data modulecuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")sourcecuvis_ai_inspecscrap.data.metal_scrap_datamoduleFour TIFF datasets with paired PNG labels and a dataset-level train/val/test split.

Four TIFF datasets with paired PNG labels and a dataset-level train/val/test split.

Data module `metal_scrap` — pip extras: `tiff`.

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`MetalScrapPatchDataModule`data modulecuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")sourcecuvis_ai_inspecscrap.data.metal_scrap_patch_datamoduleCached center-pixel patches served as batch_size-wide cube and targets batches.

Cached center-pixel patches served as batch_size-wide cube and targets batches.

Data module `metal_scrap_patch` — pip extras: `tiff`.

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`MontageColumnDataModule`data modulecuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")sourcecuvis_ai_inspecscrap.data.montage_column_datamodulePre-computed montage columns, one per item (a batch holds all columns, in order).

Pre-computed montage columns, one per item (a batch holds all columns, in order).

Data module `metal_scrap_montage_columns` — pip extras: none.

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`MultiCu3sDataModule`data modulecuvis_ai_dataloader[↗](https://github.com/cubert-hyperspectral/cuvis-ai-dataloader "Open plugin repo")sourcecuvis_ai_dataloader.data.datamodule_cu3s_multiMultiple cu3s recordings over a universe.csv (source, index; optional split).

Multiple cu3s recordings over a universe.csv (source, index; optional split).

Data module `cu3s_multi` — pip extras: `cu3s`, `coco`.

[View plugin repo (v0.9.1)](https://github.com/cubert-hyperspectral/cuvis-ai-dataloader/tree/v0.9.1)

`MultiNpzDataModule`data modulecuvis_ai_dataloader[↗](https://github.com/cubert-hyperspectral/cuvis-ai-dataloader "Open plugin repo")sourcecuvis_ai_dataloader.data.datamodule_npz_multiPer-frame .npz over a universe.csv (source, index, materialized_path), split by a splits.json.

Per-frame .npz over a universe.csv (source, index, materialized_path), split by a splits.json.

Data module `npz_multi` — pip extras: none.

[View plugin repo (v0.9.1)](https://github.com/cubert-hyperspectral/cuvis-ai-dataloader/tree/v0.9.1)

`NpyReader`sourcecuvis_ai.node.numpy_fileLoad a `.npy` file once and return the same tensor every forward call.meta

#### NpyReader

```python
NpyReader(file_path, **kwargs)
```

Bases: `Node`

Load a `.npy` file once and return the same tensor every forward call.

Source code in `cuvis_ai/node/numpy_file.py`

```python
def __init__(self, file_path: str, **kwargs: Any) -> None:
    self.file_path = str(Path(file_path))
    path = Path(self.file_path)
    if not path.exists():
        raise FileNotFoundError(f"NpyReader input file not found: {path}")

    raw = np.load(path, allow_pickle=False)
    padded = _pad_to_bhwc4(np.asarray(raw, dtype=np.float32))
    tensor = torch.from_numpy(np.ascontiguousarray(padded))

    super().__init__(file_path=self.file_path, **kwargs)
    self.register_buffer("_data_buf", tensor, persistent=True)
```

##### forward

```python
forward(frame_id=None, **_)
```

Return cached tensor.

Source code in `cuvis_ai/node/numpy_file.py`

```python
@torch.no_grad()
def forward(
    self,
    frame_id: torch.Tensor | None = None,  # noqa: ARG002
    **_: Any,
) -> dict[str, torch.Tensor]:
    """Return cached tensor."""
    return {"data": self._data_buf}
```

`PointPrompt`sourcecuvis_ai.node.promptsEmit a scheduled list of point prompts for the requested frame.inferkpmeta

#### PointPrompt

```python
PointPrompt(points, prompt_frame_id, **kwargs)
```

Bases: `Node`

Emit a scheduled list of point prompts for the requested frame.

Unlike :class:`MaskPrompt` / :class:`BBoxPrompt` (which read prompts from a COCO detection JSON), point prompts are supplied directly as `(x, y, type)` because object selection is interactive, not stored in a detection file. Each point is a pixel coordinate with a `type` of `positive` (object), `negative` (background), or `neutral` (ignored). All points fire on `prompt_frame_id` and address a single object; every other frame emits an empty list.

Configure the point prompts and the frame they fire on.

Args: points: Each entry is a point in pixel coordinates, either a `{x, y, type, element_id}` dict or an `(x, y[, type])` tuple/list. `type` is one of `positive` (object), `negative` (background), or `neutral` (ignored); it defaults to `positive` and, in dict form, is matched case-insensitively. `element_id` defaults to 0 and is settable only through the dict form; the tuple form always uses 0. prompt_frame_id: Source frame index on which to emit the points.

Source code in `cuvis_ai/node/prompts.py`

```python
def __init__(
    self,
    points: Sequence[Any],
    prompt_frame_id: int,
    **kwargs: Any,
) -> None:
    """Configure the point prompts and the frame they fire on.

    Args:
        points: Each entry is a point in pixel coordinates, either a
            ``{x, y, type, element_id}`` dict or an ``(x, y[, type])`` tuple/list.
            ``type`` is one of ``positive`` (object), ``negative`` (background), or
            ``neutral`` (ignored); it defaults to ``positive`` and, in dict form, is
            matched case-insensitively. ``element_id`` defaults to 0 and is settable
            only through the dict form; the tuple form always uses 0.
        prompt_frame_id: Source frame index on which to emit the points.
    """
    self._prompt_frame_id = int(prompt_frame_id)
    self._points = self._normalize_points(points)
    super().__init__(
        points=self._points,
        prompt_frame_id=self._prompt_frame_id,
        **kwargs,
    )
```

##### forward

```python
forward(frame_id, context=None, **_)
```

Emit the configured point prompts on `prompt_frame_id`, else an empty list.

Source code in `cuvis_ai/node/prompts.py`

```python
def forward(
    self,
    frame_id: torch.Tensor,
    context: Context | None = None,  # noqa: ARG002
    **_: Any,
) -> dict[str, list[dict[str, Any]]]:
    """Emit the configured point prompts on ``prompt_frame_id``, else an empty list."""
    if frame_id is None or frame_id.numel() == 0:
        raise ValueError("PointPrompt requires a non-empty frame_id input.")
    current_frame_id = int(frame_id.reshape(-1)[0].item())
    if current_frame_id != self._prompt_frame_id:
        return {"points": []}
    return {"points": [dict(point) for point in self._points]}
```

`TextPrompt`sourcecuvis_ai.node.promptsEmit a runtime text prompt for the requested frame.infermetatext

#### TextPrompt

```python
TextPrompt(
    prompt_specs=None, prompt_mode="scheduled", **kwargs
)
```

Bases: `Node`

Emit a runtime text prompt for the requested frame.

Source code in `cuvis_ai/node/prompts.py`

```python
def __init__(
    self,
    prompt_specs: Sequence[str] | None = None,
    prompt_mode: Literal["repeat", "scheduled"] = "scheduled",
    **kwargs: Any,
) -> None:
    # Parsed as given: `parse_text_prompt_spec` refuses an item that is no string. Turned
    # into text first, a stray `null` in a pipeline YAML became the prompt "None".
    specs = list(prompt_specs or [])
    self._prompts_by_frame = load_text_prompt_schedule(specs)
    self._prompt_specs = [str(spec) for spec in specs]
    self._prompt_mode = normalize_text_prompt_mode(prompt_mode)
    super().__init__(
        prompt_specs=self._prompt_specs,
        prompt_mode=self._prompt_mode,
        **kwargs,
    )
```

##### forward

```python
forward(frame_id, context=None, **_)
```

Emit the resolved prompt text for `frame_id` or an empty string.

Source code in `cuvis_ai/node/prompts.py`

```python
def forward(
    self,
    frame_id: torch.Tensor,
    context: Context | None = None,  # noqa: ARG002
    **_: Any,
) -> dict[str, str]:
    """Emit the resolved prompt text for ``frame_id`` or an empty string."""
    if frame_id is None or frame_id.numel() == 0:
        raise ValueError("TextPrompt requires a non-empty frame_id input.")

    current_frame_id = int(frame_id.reshape(-1)[0].item())
    return {
        "text_prompt": resolve_text_prompt_for_frame(
            self._prompts_by_frame,
            current_frame_id,
            prompt_mode=self._prompt_mode,
        )
    }
```

`TiffDataNode`cuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")sourcecuvis_ai_inspecscrap.node.dataAdapt `tiff_paired` batch keys to the dtypes the channel selectors expect.hsi

Adapt `tiff_paired` batch keys to the dtypes the channel selectors expect.

Inputs

| Port          | Dtype | Shape              | Description                                                    |
| ------------- | ----- | ------------------ | -------------------------------------------------------------- |
| `cube`        | `any` | `[-1, -1, -1, -1]` | Hyperspectral cube [B, H, W, C] from the DataModule batch      |
| `wavelengths` | `any` | `[-1, -1]`         | Per-channel wavelengths [B, C] in nm from the DataModule batch |

Outputs

| Port          | Dtype     | Shape              | Description                                                    |
| ------------- | --------- | ------------------ | -------------------------------------------------------------- |
| `cube`        | `float32` | `[-1, -1, -1, -1]` | Hyperspectral cube [B, H, W, C] as float32                     |
| `wavelengths` | `int32`   | `[-1]`             | Wavelengths [C] in nm as numpy int32 (channel-selector parity) |

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`TiffPairedDataModule`data modulecuvis_ai_dataloader[↗](https://github.com/cubert-hyperspectral/cuvis-ai-dataloader "Open plugin repo")sourcecuvis_ai_dataloader.data.datamodule_tiff_pairedTIFF cubes with paired PNG label images.

TIFF cubes with paired PNG label images.

Data module `tiff_paired` — pip extras: `tiff`.

[View plugin repo (v0.9.1)](https://github.com/cubert-hyperspectral/cuvis-ai-dataloader/tree/v0.9.1)

`TrackingResultsReader`sourcecuvis_ai.node.json_fileRead tracking results JSON (bbox or mask format) and emit per-frame tensors.bboxmetatrack

#### TrackingResultsReader

```python
TrackingResultsReader(
    json_path, required_format=None, **kwargs
)
```

Bases: `Node`

Read tracking results JSON (bbox or mask format) and emit per-frame tensors.

Supports two JSON formats:

1. **COCO image dialect** (`coco_bbox`) — `images` + `annotations` with `bbox` and/or RLE-dict `segmentation` fields plus additive `track_id`. Emits `bboxes`, `category_ids`, `confidences`, `track_ids`; when any annotation carries a `segmentation`, also emits the `mask` label map (pixel value = `track_id`, annotation id when track_id is missing/negative; overlaps painted in ascending annotation-id order) and `object_ids`.
1. **Video COCO** (`video_coco`) — `videos` + `annotations` with `segmentations` list of RLE dicts. Emits `mask` label map and `object_ids`.

Optional outputs are `None` when the format doesn't provide them.

**Frame synchronization**: When the optional `frame_id` input is connected (e.g. from `CU3SDataNode.mesu_index`), the reader looks up detections for that specific frame instead of cursor-advancing. This guarantees that the emitted bboxes/masks correspond to the same frame as the cube data. When `frame_id` is not connected, the reader uses the internal cursor (legacy behavior).

Source code in `cuvis_ai/node/json_file.py`

```python
def __init__(
    self,
    json_path: str,
    required_format: str | None = None,
    **kwargs: Any,
) -> None:
    self.json_path = Path(json_path)
    if not self.json_path.exists():
        raise FileNotFoundError(f"JSON not found: {self.json_path}")
    if required_format is not None and required_format not in {"coco_bbox", "video_coco"}:
        raise ValueError(
            "required_format must be one of {'coco_bbox', 'video_coco'} when provided."
        )

    with self.json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Detect format and build per-frame lookup
    if "videos" in data and "annotations" in data:
        self._format = "video_coco"
        self._init_video_coco(data)
    elif "images" in data and "annotations" in data:
        self._format = "coco_bbox"
        self._init_coco_bbox(data)
    else:
        raise ValueError(
            f"Unsupported tracking JSON format in {self.json_path}. "
            "Expected COCO bbox (images+annotations) "
            "or video COCO (videos+annotations)."
        )

    self._required_format = required_format
    self._format_mismatch_msg: str | None = None
    if self._required_format is not None and self._format != self._required_format:
        self._format_mismatch_msg = (
            f"Tracking JSON format is '{self._format}', "
            f"but required_format is '{self._required_format}'."
        )

    self._cursor = 0
    logger.info(
        "[TrackingResultsReader] format={}, required_format={}, frames={}, path={}",
        self._format,
        self._required_format,
        len(self._frame_ids),
        self.json_path,
    )

    super().__init__(json_path=str(self.json_path), required_format=required_format, **kwargs)
```

##### num_frames

```python
num_frames
```

Return the number of frames addressable by this reader.

##### format

```python
format
```

Return the detected tracking JSON format identifier.

##### reset

```python
reset()
```

Rewind sequential reads to the first available frame.

Source code in `cuvis_ai/node/json_file.py`

```python
def reset(self) -> None:
    """Rewind sequential reads to the first available frame."""
    self._cursor = 0
```

##### forward

```python
forward(frame_id=None, context=None, **_)
```

Emit tracking tensors for an explicit frame or the next cursor frame.

Source code in `cuvis_ai/node/json_file.py`

```python
def forward(
    self,
    frame_id: torch.Tensor | None = None,
    context: Context | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Emit tracking tensors for an explicit frame or the next cursor frame."""
    if self._format_mismatch_msg is not None:
        raise ValueError(self._format_mismatch_msg)

    if frame_id is not None:
        # Lookup mode: emit detections for the requested frame
        fid = int(frame_id.item())
    else:
        # Cursor mode (legacy): advance cursor sequentially
        if self._cursor >= len(self._frame_ids):
            raise StopIteration("No more frames in tracking JSON")
        fid = self._frame_ids[self._cursor]
        self._cursor += 1

    if self._format == "coco_bbox":
        return self._emit_coco_bbox(fid)
    else:
        return self._emit_video_coco(fid)
```

`VideoFrameNode`sourcecuvis_ai.node.videoPassthrough source node that receives RGB frames from the batch.onnxstreamvid

#### VideoFrameNode

Bases: `Node`

Passthrough source node that receives RGB frames from the batch.

##### forward

```python
forward(rgb_image, frame_id=None, **_)
```

Pass through RGB frames and optional frame IDs from the batch.

Source code in `cuvis_ai/node/video.py`

```python
def forward(
    self,
    rgb_image: torch.Tensor,
    frame_id: torch.Tensor | None = None,
    **_: Any,
) -> dict[str, torch.Tensor]:
    """Pass through RGB frames and optional frame IDs from the batch."""
    result: dict[str, torch.Tensor] = {"rgb_image": rgb_image}
    if frame_id is not None:
        result["frame_id"] = frame_id
    return result
```

`AugmentationCompose`augment[↗](https://github.com/cubert-hyperspectral/cuvis-ai-augment "Open plugin repo")transformcuvis_ai_augment.node.composeApply stochastic augmentation transforms to a cube and its paired mask, during training only.augmasktorchtrain

Apply stochastic augmentation transforms to a cube and its paired mask, during training only.

Inputs

| Port            | Dtype     | Shape              | Description                                |
| --------------- | --------- | ------------------ | ------------------------------------------ |
| `cube`          | `float32` | `[-1, -1, -1, -1]` | Hyperspectral cube [B, H, W, C] in float32 |
| `mask` optional | `int32`   | `[-1, -1, -1]`     | Per-pixel mask [B, H, W] (int32 or bool)   |

Outputs

| Port            | Dtype     | Shape              | Description                 |
| --------------- | --------- | ------------------ | --------------------------- |
| `cube`          | `float32` | `[-1, -1, -1, -1]` | Augmented cube [B, H, W, C] |
| `mask` optional | `int32`   | `[-1, -1, -1]`     | Augmented mask [B, H, W]    |

[View plugin repo (v0.6.0)](https://github.com/cubert-hyperspectral/cuvis-ai-augment/tree/v0.6.0)

`BBoxRoiCropNode`transformcuvis_ai.node.preprocessorsDifferentiable bbox cropping via torchvision roi_align.bboxnumpypre

#### BBoxRoiCropNode

```python
BBoxRoiCropNode(
    output_size=(256, 128), aligned=True, **kwargs
)
```

Bases: `Node`

Differentiable bbox cropping via torchvision roi_align.

Accepts BHWC images and xyxy bboxes, outputs NCHW crops resized to a fixed `output_size`. Padding rows (all coords \<= 0) are filtered out, so the output N equals the number of valid detections.

Parameters:

| Name          | Type              | Description                                    | Default      |
| ------------- | ----------------- | ---------------------------------------------- | ------------ |
| `output_size` | `tuple[int, int]` | Target crop size (H, W) for roi_align.         | `(256, 128)` |
| `aligned`     | `bool`            | Use sub-pixel aligned roi_align (recommended). | `True`       |

Source code in `cuvis_ai/node/preprocessors.py`

```python
def __init__(
    self,
    output_size: tuple[int, int] = (256, 128),
    aligned: bool = True,
    **kwargs: Any,
) -> None:
    # forward unpacks the size into height and width. A negative side fails in torch
    # when the first crop is laid out, and a side of 0 gives an empty crop.
    require_length("output_size", output_size, 2)
    sides = [require_int(f"output_size[{i}]", side, 1) for i, side in enumerate(output_size)]
    self.output_size = tuple(sides)
    self.aligned = bool(aligned)
    super().__init__(output_size=sides, aligned=aligned, **kwargs)
```

##### forward

```python
forward(images, bboxes, **_)
```

Crop and resize bounding-box regions from images.

Parameters:

| Name     | Type     | Description                                      | Default    |
| -------- | -------- | ------------------------------------------------ | ---------- |
| `images` | `Tensor` | [B, H, W, C] float32, values in [0, 1].          | *required* |
| `bboxes` | `Tensor` | [B, N_padded, 4] float32 xyxy pixel coordinates. | *required* |

Returns:

| Type   | Description                              |
| ------ | ---------------------------------------- |
| `dict` | {"crops": Tensor [N, C, crop_h, crop_w]} |

Source code in `cuvis_ai/node/preprocessors.py`

```python
def forward(self, images: Tensor, bboxes: Tensor, **_: Any) -> dict[str, Tensor]:
    """Crop and resize bounding-box regions from images.

    Parameters
    ----------
    images : Tensor
        ``[B, H, W, C]`` float32, values in [0, 1].
    bboxes : Tensor
        ``[B, N_padded, 4]`` float32 xyxy pixel coordinates.

    Returns
    -------
    dict
        ``{"crops": Tensor [N, C, crop_h, crop_w]}``
    """
    from torchvision.ops import roi_align

    B, _H, _W, C = images.shape
    crop_h, crop_w = self.output_size

    # BHWC → BCHW
    images_bchw = images.permute(0, 3, 1, 2).contiguous()

    # Build batch indices and flatten bboxes
    N_padded = bboxes.shape[1]
    batch_idx = (
        torch.arange(B, device=bboxes.device).unsqueeze(1).expand(B, N_padded).reshape(-1)
    )
    flat_bboxes = bboxes.reshape(-1, 4)  # [B*N_padded, 4]

    # Filter padding rows (all coords <= 0)
    valid_mask = (flat_bboxes > 0).any(dim=1)
    valid_bboxes = flat_bboxes[valid_mask]
    valid_batch_idx = batch_idx[valid_mask]

    N = valid_bboxes.shape[0]
    if N == 0:
        return {
            "crops": torch.empty(0, C, crop_h, crop_w, device=images.device, dtype=images.dtype)
        }

    # Build [N, 5] roi tensor: [batch_index, x1, y1, x2, y2]
    rois = torch.cat([valid_batch_idx.unsqueeze(1).to(valid_bboxes.dtype), valid_bboxes], dim=1)

    crops = roi_align(
        images_bchw,
        rois,
        output_size=self.output_size,
        spatial_scale=1.0,
        aligned=self.aligned,
    )

    return {"crops": crops}
```

`BBoxSpectralExtractor`transformcuvis_ai.node.spectral_extractorExtract per-bbox spectral signatures with trimmed median/mean and std.embhsinumpy

#### BBoxSpectralExtractor

```python
BBoxSpectralExtractor(
    center_crop_scale=0.65,
    min_crop_pixels=4,
    trim_fraction=0.1,
    l2_normalize=True,
    aggregation="median",
    **kwargs,
)
```

Bases: `Node`

Extract per-bbox spectral signatures with trimmed median/mean and std.

Given an HSI cube `[B, H, W, C]` and detection bboxes `[B, N, 4]` (xyxy format), extracts a center-cropped spectral signature for each bbox. Outputs the per-band aggregated signature, per-band std, and a binary validity mask.

Notes

Only the first batch element (`cube[0]`, `bboxes[0]`) is processed. Outputs are always shaped `[1, N, …]`. Feed one frame at a time (`B == 1`).

Source code in `cuvis_ai/node/spectral_extractor.py`

```python
def __init__(
    self,
    center_crop_scale: float = 0.65,
    min_crop_pixels: int = 4,
    trim_fraction: float = 0.10,
    l2_normalize: bool = True,
    aggregation: str = "median",
    **kwargs: Any,
) -> None:
    if not (0.0 < center_crop_scale <= 1.0):
        raise ValueError("center_crop_scale must be in (0.0, 1.0].")
    if min_crop_pixels < 1:
        raise ValueError("min_crop_pixels must be >= 1.")
    if not (0.0 <= trim_fraction < 0.5):
        raise ValueError("trim_fraction must be in [0.0, 0.5).")
    if aggregation not in ("median", "mean"):
        raise ValueError("aggregation must be 'median' or 'mean'.")

    self.center_crop_scale = float(center_crop_scale)
    self.min_crop_pixels = int(min_crop_pixels)
    self.trim_fraction = float(trim_fraction)
    self.l2_normalize = bool(l2_normalize)
    self.aggregation = str(aggregation)

    super().__init__(
        center_crop_scale=center_crop_scale,
        min_crop_pixels=min_crop_pixels,
        trim_fraction=trim_fraction,
        l2_normalize=l2_normalize,
        aggregation=aggregation,
        **kwargs,
    )
```

##### forward

```python
forward(cube, bboxes, context=None, **_)
```

Extract per-bbox spectral signatures. See class docstring for batch semantics.

Source code in `cuvis_ai/node/spectral_extractor.py`

```python
@torch.no_grad()
def forward(
    self,
    cube: torch.Tensor,
    bboxes: torch.Tensor,
    context: Context | None = None,  # noqa: ARG002
    **_: Any,
) -> dict[str, torch.Tensor]:
    """Extract per-bbox spectral signatures. See class docstring for batch semantics."""
    cube_0 = cube[0]  # [H, W, C]
    img_h, img_w, num_channels = cube_0.shape

    num_boxes = int(bboxes.shape[1])

    # Empty detections
    if num_boxes == 0:
        empty_sig = torch.empty((1, 0, num_channels), dtype=torch.float32, device=cube.device)
        empty_valid = torch.empty((1, 0), dtype=torch.int32, device=cube.device)
        return {
            "spectral_signatures": empty_sig,
            "spectral_std": empty_sig.clone(),
            "spectral_valid": empty_valid,
        }

    signatures: list[torch.Tensor] = []
    stds: list[torch.Tensor] = []
    valids: list[int] = []

    for i in range(num_boxes):
        bx1, by1, bx2, by2 = [int(v) for v in bboxes[0, i].round().tolist()]

        cx1, cy1, cx2, cy2 = self._center_crop_bbox(bx1, by1, bx2, by2, img_h, img_w)

        cw = cx2 - cx1
        ch = cy2 - cy1
        if cw <= 0 or ch <= 0:
            # Bbox fully outside image
            zeros = torch.zeros(num_channels, dtype=cube_0.dtype, device=cube_0.device)
            signatures.append(zeros)
            stds.append(zeros.clone())
            valids.append(0)
            continue

        # Gather pixels from crop region: [P, C]
        pixels = cube_0[cy1:cy2, cx1:cx2, :].reshape(-1, num_channels)

        sig, std = _trimmed_stats(
            pixels,
            num_channels,
            min_pixels=self.min_crop_pixels,
            zero_norm_threshold=1e-8,
            trim_fraction=self.trim_fraction,
            aggregation=self.aggregation,
        )

        sig_norm = sig.norm()
        is_valid = sig_norm >= 1e-8
        if is_valid and self.l2_normalize:
            sig = sig / sig_norm

        signatures.append(sig)
        stds.append(std)
        valids.append(1 if is_valid else 0)

    signatures_t = torch.stack(signatures, dim=0).unsqueeze(0)  # [1, N, C]
    stds_t = torch.stack(stds, dim=0).unsqueeze(0)  # [1, N, C]
    valids_t = torch.tensor(valids, dtype=torch.int32, device=cube.device).unsqueeze(
        0
    )  # [1, N]

    return {
        "spectral_signatures": signatures_t.to(torch.float32),
        "spectral_std": stds_t.to(torch.float32),
        "spectral_valid": valids_t,
    }
```

`BandCrosstalkCorrector`transformcuvis_ai.node.pretreatments.crosstalkApply a learned square band-mixing matrix to every pixel spectrum.calibhsilearnonnxpretorch

#### BandCrosstalkCorrector

```python
BandCrosstalkCorrector(
    input_channels,
    clip_negative=True,
    normalize_trace=False,
    eps=1e-08,
    **kwargs,
)
```

Bases: `Node`

Apply a learned square band-mixing matrix to every pixel spectrum.

Removes crosstalk between spectral bands by replacing each pixel's spectrum with a linear combination of all bands: `out[..., d] = sum_c weights[d, c] * cube[..., c]`. `weights` starts as the identity (no correction) and is listed in `TRAINABLE_BUFFERS`, so a trainrun can `unfreeze` the node and fit the matrix by gradient against a target with an existing loss node.

With `normalize_trace=True` the matrix applied in `forward` is rescaled to a fixed trace on the fly: `w = weights * (C / trace(weights))`. The saved `weights` stay exactly as trained; only the applied matrix changes. This fixes the mean of the diagonal at one but does not preserve the total intensity or the norm of a pixel in general: output values stay near their input level only when the matrix is close to diagonal. The rule holds for any nonzero trace, a negative one included. The scale of a trained matrix is then free (any nonzero multiple of it gives the same output), and turning the option on after training multiplies every output by the constant `C / trace(weights)`.

A trace whose absolute value falls below `eps` raises `ValueError` in eager `forward` instead of dividing by a near-zero number into NaN or infinity. That check reads a tensor value and cannot be traced by `torch.export`, so :meth:`export_module` returns an adapter that runs the same matrix mixing without the check.

A cube whose channel count differs from `input_channels` raises `ValueError`; both ports carry `input_channels` as their channel dimension.

:class:`cuvis_ai.node.channel_mixer.LearnableChannelMixer` also mixes bands with learned weights and can be set up square. It is a model block built on 1x1 convolutions with optional bias, activation and output normalization, and its output port is `rgb`. This node is the calibration step of the pretreatment family: `cube` in and `cube` out, one `[C, C]` matrix that starts as the identity, no bias, and no output normalization beyond the optional ReLU clip.

Parameters:

| Name              | Type    | Description                                                                                                                     | Default    |
| ----------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `input_channels`  | `int`   | Number of spectral bands C; weights is [C, C].                                                                                  | *required* |
| `clip_negative`   | `bool`  | Apply ReLU to the output (default True).                                                                                        | `True`     |
| `normalize_trace` | `bool`  | Rescale the applied matrix to trace C on the fly (default False).                                                               | `False`    |
| `eps`             | `float` | Floor on the absolute trace magnitude before :meth:forward raises when normalize_trace is set (default 1e-8). Must be positive. | `1e-08`    |

Source code in `cuvis_ai/node/pretreatments/crosstalk.py`

```python
def __init__(
    self,
    input_channels: int,
    clip_negative: bool = True,
    normalize_trace: bool = False,
    eps: float = 1e-8,
    **kwargs: Any,
) -> None:
    if int(input_channels) < 1:
        raise ValueError(f"input_channels must be a positive integer, got {input_channels!r}")
    # The trace is compared with eps: infinity refuses every trace, NaN none.
    eps = require_finite("eps", eps, positive=True)
    self.input_channels = int(input_channels)
    self.clip_negative = bool(clip_negative)
    self.normalize_trace = bool(normalize_trace)
    self.eps = eps
    super().__init__(
        input_channels=self.input_channels,
        clip_negative=self.clip_negative,
        normalize_trace=self.normalize_trace,
        eps=self.eps,
        **kwargs,
    )
    self.register_buffer("weights", torch.eye(self.input_channels, dtype=torch.float32))
```

##### forward

```python
forward(cube, **_)
```

Apply the band-mixing matrix to `cube`.

Parameters:

| Name   | Type     | Description                      | Default    |
| ------ | -------- | -------------------------------- | ---------- |
| `cube` | `Tensor` | Hyperspectral cube [B, H, W, C]. | *required* |

Returns:

| Type                | Description                                 |
| ------------------- | ------------------------------------------- |
| `dict[str, Tensor]` | {"cube": corrected} with the input's shape. |

Source code in `cuvis_ai/node/pretreatments/crosstalk.py`

```python
def forward(self, cube: Tensor, **_: Any) -> dict[str, Tensor]:
    """Apply the band-mixing matrix to ``cube``.

    Parameters
    ----------
    cube : Tensor
        Hyperspectral cube ``[B, H, W, C]``.

    Returns
    -------
    dict[str, Tensor]
        ``{"cube": corrected}`` with the input's shape.
    """
    matrix = self._resolve_matrix(self.weights)
    return {"cube": self._mix(cube, matrix, self.clip_negative)}
```

##### export_module

```python
export_module()
```

Adapter without the trace-magnitude guard; see `_ConstantMatrixAdapter`.

The guard in :meth:`forward` reads the trace of `weights` as a Python float to decide whether to raise, which `torch.export` cannot trace even though the matrix mixing itself is tensor ops throughout. This resolves the matrix once, outside tracing (as :meth:`export_module`'s contract requires), and returns an adapter that applies that fixed matrix with no further trace check.

Source code in `cuvis_ai/node/pretreatments/crosstalk.py`

```python
def export_module(self) -> torch.nn.Module:
    """Adapter without the trace-magnitude guard; see ``_ConstantMatrixAdapter``.

    The guard in :meth:`forward` reads the trace of ``weights`` as a Python float
    to decide whether to raise, which ``torch.export`` cannot trace even though the
    matrix mixing itself is tensor ops throughout. This resolves the matrix once,
    outside tracing (as :meth:`export_module`'s contract requires), and returns an
    adapter that applies that fixed matrix with no further trace check.
    """
    matrix = self._resolve_matrix(self.weights)
    return _ConstantMatrixAdapter(matrix, self.clip_negative)
```

`BandpassByWavelength`transformcuvis_ai.node.preprocessorsSelect channels by wavelength interval from BHWC tensors.hsipre

#### BandpassByWavelength

```python
BandpassByWavelength(
    min_wavelength_nm, max_wavelength_nm=None, **kwargs
)
```

Bases: `Node`

Select channels by wavelength interval from BHWC tensors.

This node filters hyperspectral data by keeping only channels within a specified wavelength range. Wavelengths must be provided via the input port.

Parameters:

| Name                | Type    | Description                                           | Default                                                                                                     |
| ------------------- | ------- | ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `min_wavelength_nm` | `float` | Minimum wavelength (inclusive) to keep, in nanometers | *required*                                                                                                  |
| `max_wavelength_nm` | \`float | None\`                                                | Maximum wavelength (inclusive) to keep. If None, selects all wavelengths = min_wavelength_nm. Default: None |

Examples:

```pycon
>>> # Create bandpass node
>>> bandpass = BandpassByWavelength(
...     min_wavelength_nm=500.0,
...     max_wavelength_nm=700.0,
... )
>>> # Filter cube in BHWC format with wavelengths from input port
>>> wavelengths_tensor = torch.from_numpy(wavelengths).float()
>>> filtered = bandpass.forward(data=cube_bhwc, wavelengths=wavelengths_tensor)["filtered"]
>>>
>>> # For single HWC images, add a batch dimension first:
>>> # filtered = bandpass.forward(data=cube_hwc.unsqueeze(0), wavelengths=wavelengths_tensor)["filtered"]
>>>
>>> # Use with wavelengths from upstream node
>>> pipeline.connect(
...     (data_node.outputs.cube, bandpass.data),
...     (data_node.outputs.wavelengths, bandpass.wavelengths),
... )
```

Source code in `cuvis_ai/node/preprocessors.py`

```python
def __init__(
    self,
    min_wavelength_nm: float,
    max_wavelength_nm: float | None = None,
    **kwargs,
) -> None:
    self.min_wavelength_nm = float(min_wavelength_nm)
    self.max_wavelength_nm = float(max_wavelength_nm) if max_wavelength_nm is not None else None

    super().__init__(
        min_wavelength_nm=self.min_wavelength_nm,
        max_wavelength_nm=self.max_wavelength_nm,
        **kwargs,
    )
```

##### forward

```python
forward(data, wavelengths, **kwargs)
```

Filter cube by wavelength range.

Parameters:

| Name          | Type     | Description                            | Default    |
| ------------- | -------- | -------------------------------------- | ---------- |
| `data`        | `Tensor` | Input hyperspectral cube [B, H, W, C]. | *required* |
| `wavelengths` | `Tensor` | Wavelengths tensor [C] in nanometers.  | *required* |
| `**kwargs`    | `Any`    | Additional keyword arguments (unused). | `{}`       |

Returns:

| Type                | Description                                                                   |
| ------------------- | ----------------------------------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "filtered" key containing filtered cube [B, H, W, C_filtered] |

Raises:

| Type         | Description                                                  |
| ------------ | ------------------------------------------------------------ |
| `ValueError` | If no channels are selected by the provided wavelength range |

Source code in `cuvis_ai/node/preprocessors.py`

```python
def forward(self, data: Tensor, wavelengths: Tensor, **kwargs: Any) -> dict[str, Tensor]:
    """Filter cube by wavelength range.

    Parameters
    ----------
    data : Tensor
        Input hyperspectral cube [B, H, W, C].
    wavelengths : Tensor
        Wavelengths tensor [C] in nanometers.
    **kwargs : Any
        Additional keyword arguments (unused).

    Returns
    -------
    dict[str, Tensor]
        Dictionary with "filtered" key containing filtered cube [B, H, W, C_filtered]

    Raises
    ------
    ValueError
        If no channels are selected by the provided wavelength range
    """

    # Create mask for wavelength range
    if self.max_wavelength_nm is None:
        keep_mask = wavelengths >= self.min_wavelength_nm
    else:
        keep_mask = (wavelengths >= self.min_wavelength_nm) & (
            wavelengths <= self.max_wavelength_nm
        )

    if keep_mask.sum().item() == 0:
        raise ValueError("No channels selected by the provided wavelength range")

    # Filter cube
    filtered = data[..., keep_mask]

    return {"filtered": filtered}
```

`BinaryAnomalyLabelMapper`transformcuvis_ai.node.labelsConvert multi-class segmentation masks to binary anomaly targets.anommasknumpyonnxpost

#### BinaryAnomalyLabelMapper

```python
BinaryAnomalyLabelMapper(
    normal_class_ids, anomaly_class_ids=None, **kwargs
)
```

Bases: `Node`

Convert multi-class segmentation masks to binary anomaly targets.

The output is a boolean mask: False for normal pixels, True for anomalies.

Parameters:

| Name                | Type            | Description                                                     | Default                                                                                                                                                                                                                          |
| ------------------- | --------------- | --------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `normal_class_ids`  | `Iterable[int]` | Class IDs that should be considered normal, for example (0, 2). | *required*                                                                                                                                                                                                                       |
| `anomaly_class_ids` | \`Iterable[int] | None\`                                                          | Explicit anomaly IDs. When None all IDs not in normal_class_ids are treated as anomalies. When provided, only these IDs are treated as anomalies and all others (including those not in normal_class_ids) are treated as normal. |

Source code in `cuvis_ai/node/labels.py`

```python
def __init__(
    self,
    normal_class_ids: Iterable[int],
    anomaly_class_ids: Iterable[int] | None = None,
    **kwargs,
) -> None:
    self.normal_class_ids = tuple(int(c) for c in normal_class_ids)
    self.anomaly_class_ids = (
        tuple(int(c) for c in anomaly_class_ids) if anomaly_class_ids is not None else None
    )

    # Validate that there are no overlaps between normal and anomaly class IDs
    if self.anomaly_class_ids is not None:
        overlap = set(self.normal_class_ids) & set(self.anomaly_class_ids)
        if overlap:
            raise ValueError(
                f"Overlap detected between normal_class_ids and anomaly_class_ids: {overlap}. "
                "Class IDs cannot be both normal and anomaly."
            )

        # Check for gaps in coverage and issue warning
        all_specified_ids = set(self.normal_class_ids) | set(self.anomaly_class_ids)
        max_id = max(all_specified_ids) if all_specified_ids else 0

        # Find gaps (missing class IDs)
        expected_ids = set(range(max_id + 1))
        gaps = expected_ids - all_specified_ids

        if gaps:
            warnings.warn(
                f"Gap detected in class ID coverage. The following class IDs are not specified "
                f"in either normal_class_ids or anomaly_class_ids: {gaps}. "
                f"These will be treated as normal classes. To specify all classes explicitly, "
                f"include them in normal_class_ids or anomaly_class_ids.",
                UserWarning,
                stacklevel=2,
            )
            # Add gaps to normal_class_ids as requested
            self.normal_class_ids = tuple(sorted(set(self.normal_class_ids) | gaps))

    super().__init__(
        normal_class_ids=self.normal_class_ids,
        anomaly_class_ids=self.anomaly_class_ids,
        **kwargs,
    )
```

##### forward

```python
forward(cube, mask, **_)
```

Map multi-class labels to binary anomaly labels.

Parameters:

| Name   | Type     | Description                                  | Default    |
| ------ | -------- | -------------------------------------------- | ---------- |
| `cube` | `Tensor` | Features/scores to pass through [B, H, W, C] | *required* |
| `mask` | `Tensor` | Multi-class segmentation masks [B, H, W, 1]  | *required* |

Returns:

| Type                | Description                                                         |
| ------------------- | ------------------------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "cube" (pass-through) and "mask" (binary bool) keys |

Source code in `cuvis_ai/node/labels.py`

```python
def forward(self, cube: Tensor, mask: Tensor, **_: Any) -> dict[str, Tensor]:
    """Map multi-class labels to binary anomaly labels.

    Parameters
    ----------
    cube : Tensor
        Features/scores to pass through [B, H, W, C]
    mask : Tensor
        Multi-class segmentation masks [B, H, W, 1]

    Returns
    -------
    dict[str, Tensor]
        Dictionary with "cube" (pass-through) and "mask" (binary bool) keys
    """
    if self.anomaly_class_ids is not None:
        # Explicit anomaly class IDs: only these are anomalies, rest are normal
        mask_anomaly = self._membership_mask(mask, self.anomaly_class_ids)
    else:
        # Original behavior: normal_class_ids are normal, everything else is anomaly
        mask_normal = self._membership_mask(mask, self.normal_class_ids)
        mask_anomaly = ~mask_normal

    return {"cube": cube, "mask": mask_anomaly}
```

`BinaryDecider`transformcuvis_ai.node.deciders.binary_deciderSimple decider node using a static threshold to classify data.calibclassnumpypost

#### BinaryDecider

```python
BinaryDecider(threshold=0.5, **kwargs)
```

Bases: `BinaryDecider`

Simple decider node using a static threshold to classify data.

Accepts logits as input, applies sigmoid transformation to convert to probabilities [0, 1], then applies threshold to produce binary decisions.

Parameters:

| Name        | Type    | Description                                                                                                                 | Default |
| ----------- | ------- | --------------------------------------------------------------------------------------------------------------------------- | ------- |
| `threshold` | `float` | The threshold to use for classification after sigmoid. Values >= threshold are classified as anomalies (True). Default: 0.5 | `0.5`   |

Notes

The threshold is also an optional input of shape `[1]`: a value on the port replaces the hparam for that call only, so a GUI slider needs no pipeline reload and the yaml keeps the hparam.

:meth:`calibrate` fits the F1 optimum unless the trainrun's calibration block, handed in as `objective`, names a target: `"precision"` or `"recall"` with a `target` in [0, 1], measured at the `"pixels"` or `"frames"` level. The block stays in the trainrun; the pipeline yaml carries only the threshold it produced.

Examples:

```pycon
>>> from cuvis_ai.node.deciders.binary_decider import BinaryDecider
>>> import torch
>>>
>>> # Create decider with default threshold
>>> decider = BinaryDecider(threshold=0.5)
>>>
>>> # Apply to RX anomaly logits
>>> logits = torch.randn(4, 256, 256, 1)  # [B, H, W, C]
>>> output = decider.forward(logits=logits)
>>> decisions = output["decisions"]  # [4, 256, 256, 1] boolean mask
>>>
>>> # Use in pipeline
>>> pipeline.connect(
...     (logit_head.logits, decider.logits),
...     (decider.decisions, visualizer.mask),
... )
```

See Also

QuantileBinaryDecider : Adaptive per-batch thresholding ScoreToLogit : Convert scores to logits before decisioning

Source code in `cuvis_ai/node/deciders/binary_decider.py`

```python
def __init__(self, threshold: float = 0.5, **kwargs) -> None:
    self.threshold = threshold
    # Forward threshold to BaseDecider so Serializable captures it in hparams
    super().__init__(threshold=threshold, **kwargs)
```

##### calibration_scores

```python
calibration_scores(scores)
```

`sigmoid(scores)` in float32, what `forward` compares `threshold` against.

Source code in `cuvis_ai/node/deciders/binary_decider.py`

```python
def calibration_scores(self, scores: Tensor) -> Tensor:
    """``sigmoid(scores)`` in float32, what ``forward`` compares ``threshold`` against."""
    return torch.sigmoid(scores.detach().to("cpu", torch.float32))
```

##### forward

```python
forward(logits, *, threshold=None, **_)
```

Apply sigmoid and threshold-based decisioning on channels-last data.

Args: logits: Tensor shaped (B, H, W, C) containing logits. threshold: Threshold for this call, shape [1]; `None` uses the hparam.

Returns: Dictionary with "decisions" key containing (B, H, W, 1) decision mask.

Raises: ValueError: A `threshold` input of another shape than [1] or a non-finite value.

Source code in `cuvis_ai/node/deciders/binary_decider.py`

```python
def forward(
    self,
    logits: Tensor,
    *,
    threshold: Tensor | None = None,
    **_: Any,
) -> dict[str, Tensor]:
    """Apply sigmoid and threshold-based decisioning on channels-last data.

    Args:
        logits: Tensor shaped (B, H, W, C) containing logits.
        threshold: Threshold for this call, shape [1]; ``None`` uses the hparam.

    Returns:
        Dictionary with "decisions" key containing (B, H, W, 1) decision mask.

    Raises:
        ValueError: A ``threshold`` input of another shape than [1] or a non-finite value.
    """
    cut = call_threshold("threshold", threshold, self.threshold)
    return {"decisions": torch.sigmoid(logits) >= cut}
```

`BlobDetector`transformcuvis_ai.node.blob_detectorLocalize bright blobs (e.g. pills, granules, tray compartments) in a cube.hsimaskseg

#### BlobDetector

```python
BlobDetector(
    brightness="band_mean",
    threshold_method="otsu",
    threshold=0.5,
    index_wavelengths=None,
    opening_kernel=3,
    closing_kernel=3,
    min_area=5,
    max_area=None,
    keep_largest=None,
    connectivity=8,
    **kwargs,
)
```

Bases: `Node`

Localize bright blobs (e.g. pills, granules, tray compartments) in a cube.

The cube's first frame is reduced to a 2-D brightness image, thresholded into a foreground mask, morphologically cleaned, and labeled into connected components. Components are filtered by area and, optionally, capped to the `keep_largest` biggest so a fixed-layout scene yields a stable blob count.

Parameters:

| Name                | Type                          | Description                                                                                                                                                                                                                                                                                                          | Default       |
| ------------------- | ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| `brightness`        | `str`                         | How to reduce the cube [H, W, C] to a 2-D image: "band_mean" (mean over channels, default), "max" (per-pixel channel max), or "index" (normalized difference (a - b) / (a + b) of the two bands nearest index_wavelengths; falls back to the band mean when wavelengths are unavailable).                            | `'band_mean'` |
| `threshold_method`  | `str`                         | "otsu" (between-class variance, default), "quantile" (keep pixels above the threshold quantile), or "fixed" (keep pixels with min-max-scaled brightness >= threshold).                                                                                                                                               | `'otsu'`      |
| `threshold`         | `float`                       | Quantile in [0, 1] for "quantile" or scaled-brightness cutoff in [0, 1] for "fixed"; ignored for "otsu". Default 0.5.                                                                                                                                                                                                | `0.5`         |
| `index_wavelengths` | `tuple[float, float] or None` | Two wavelengths (nm) for brightness="index".                                                                                                                                                                                                                                                                         | `None`        |
| `opening_kernel`    | `int`                         | Square structuring-element side for morphological opening (speckle removal); 0 or 1 disables. Default 3.                                                                                                                                                                                                             | `3`           |
| `closing_kernel`    | `int`                         | Square side for morphological closing (hole fill); 0 or 1 disables. Default 3.                                                                                                                                                                                                                                       | `3`           |
| `min_area`          | `int`                         | Drop connected components with fewer than this many pixels. Default 5.                                                                                                                                                                                                                                               | `5`           |
| `max_area`          | `int or None`                 | Drop components larger than this many pixels (None disables).                                                                                                                                                                                                                                                        | `None`        |
| `keep_largest`      | `int or None`                 | After area filtering, keep only the keep_largest biggest components (None disables). Stabilizes the blob count across re-scans: a fixed tray of N compartments yields exactly N groups even when a scan sprouts a spurious bright fragment. No effect if fewer than keep_largest components survive the area filter. | `None`        |
| `connectivity`      | `int`                         | 8 (default) or 4 neighborhood for connected components.                                                                                                                                                                                                                                                              | `8`           |

Validate and store the detection hyperparameters.

Source code in `cuvis_ai/node/blob_detector.py`

```python
def __init__(
    self,
    brightness: str = "band_mean",
    threshold_method: str = "otsu",
    threshold: float = 0.5,
    index_wavelengths: tuple[float, float] | None = None,
    opening_kernel: int = 3,
    closing_kernel: int = 3,
    min_area: int = 5,
    max_area: int | None = None,
    keep_largest: int | None = None,
    connectivity: int = 8,
    **kwargs: Any,
) -> None:
    """Validate and store the detection hyperparameters."""
    if brightness not in ("band_mean", "max", "index"):
        raise ValueError("brightness must be 'band_mean', 'max', or 'index'.")
    if threshold_method not in ("otsu", "quantile", "fixed"):
        raise ValueError("threshold_method must be 'otsu', 'quantile', or 'fixed'.")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError("threshold must be in [0, 1].")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")
    if min_area < 1:
        raise ValueError("min_area must be >= 1.")
    if max_area is not None and max_area < min_area:
        raise ValueError("max_area must be >= min_area.")
    if keep_largest is not None and int(keep_largest) < 1:
        raise ValueError("keep_largest must be >= 1 or None.")

    self.brightness = str(brightness)
    self.threshold_method = str(threshold_method)
    self.threshold = float(threshold)
    self.index_wavelengths = (
        None if index_wavelengths is None else tuple(float(w) for w in index_wavelengths)
    )
    self.opening_kernel = int(opening_kernel)
    self.closing_kernel = int(closing_kernel)
    self.min_area = int(min_area)
    self.max_area = None if max_area is None else int(max_area)
    self.keep_largest = None if keep_largest is None else int(keep_largest)
    self.connectivity = int(connectivity)

    super().__init__(
        brightness=self.brightness,
        threshold_method=self.threshold_method,
        threshold=self.threshold,
        index_wavelengths=self.index_wavelengths,
        opening_kernel=self.opening_kernel,
        closing_kernel=self.closing_kernel,
        min_area=self.min_area,
        max_area=self.max_area,
        keep_largest=self.keep_largest,
        connectivity=self.connectivity,
        **kwargs,
    )
```

##### forward

```python
forward(cube, wavelengths=None, **_)
```

Detect blobs in the first frame of `cube`.

Parameters:

| Name          | Type                        | Description                                                      | Default    |
| ------------- | --------------------------- | ---------------------------------------------------------------- | ---------- |
| `cube`        | `Tensor`                    | Hyperspectral cube [B, H, W, C]; only cube[0] is processed.      | *required* |
| `wavelengths` | `ndarray or Tensor or None` | Wavelengths [C] in nanometers, used only by brightness="index".  | `None`     |
| `**_`         | `Any`                       | Additional unused keyword arguments (e.g. the pipeline context). | `{}`       |

Returns:

| Type                | Description                                                                                                                                   |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `dict[str, Tensor]` | mask int32 [1, H, W] (blob ids 1..N, 0 background), bboxes float32 [1, N, 4] (xyxy), centroids float32 [1, N, 2] (x, y), and count int32 [1]. |

Source code in `cuvis_ai/node/blob_detector.py`

```python
@torch.no_grad()
def forward(
    self,
    cube: torch.Tensor,
    wavelengths: np.ndarray | torch.Tensor | None = None,
    **_: Any,
) -> dict[str, torch.Tensor]:
    """Detect blobs in the first frame of ``cube``.

    Parameters
    ----------
    cube : torch.Tensor
        Hyperspectral cube ``[B, H, W, C]``; only ``cube[0]`` is processed.
    wavelengths : numpy.ndarray or torch.Tensor or None, optional
        Wavelengths ``[C]`` in nanometers, used only by ``brightness="index"``.
    **_ : Any
        Additional unused keyword arguments (e.g. the pipeline ``context``).

    Returns
    -------
    dict[str, torch.Tensor]
        ``mask`` int32 ``[1, H, W]`` (blob ids 1..N, 0 background),
        ``bboxes`` float32 ``[1, N, 4]`` (xyxy), ``centroids`` float32
        ``[1, N, 2]`` (x, y), and ``count`` int32 ``[1]``.
    """
    cube0 = cube[0]
    fg = self._foreground(cube0, wavelengths)
    if not bool(fg.any()):
        height, width = cube0.shape[0], cube0.shape[1]
        return {
            "mask": torch.zeros((1, height, width), dtype=torch.int32, device=cube.device),
            "bboxes": torch.zeros((1, 0, 4), dtype=torch.float32, device=cube.device),
            "centroids": torch.zeros((1, 0, 2), dtype=torch.float32, device=cube.device),
            "count": torch.zeros((1,), dtype=torch.int32, device=cube.device),
        }

    labels = label_connected_components(fg, connectivity=self.connectivity).to(torch.int64)
    mask, bboxes, centroids, count = self._finalize(labels)
    return {
        "mask": mask.to(device=cube.device, dtype=torch.int32),
        "bboxes": bboxes.to(cube.device),
        "centroids": centroids.to(cube.device),
        "count": torch.tensor([count], dtype=torch.int32, device=cube.device),
    }
```

`BlobMajorityVote`cuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")transformcuvis_ai_inspecscrap.node.decidersRelabel each object (instance / connected component) to its majority predicted class.classmaskpost

Relabel each object (instance / connected component) to its majority predicted class.

Inputs

| Port                  | Dtype   | Shape          | Description                                                               |
| --------------------- | ------- | -------------- | ------------------------------------------------------------------------- |
| `predictions`         | `int64` | `[-1, -1, -1]` | Per-pixel class predictions [B,H,W]                                       |
| `instances` optional  | `int64` | `[-1, -1, -1]` | Object id per pixel [B,H,W]; ignore_instance is left unchanged (optional) |
| `foreground` optional | `int64` | `[-1, -1, -1]` | Foreground mask [B,H,W] (>0) to derive instances if none given (optional) |

Outputs

| Port          | Dtype   | Shape          | Description                      |
| ------------- | ------- | -------------- | -------------------------------- |
| `predictions` | `int64` | `[-1, -1, -1]` | Object-voted predictions [B,H,W] |

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`CIETristimulusRGBSelector`transformcuvis_ai.node.channel_selectorCIE 1931 tristimulus-based RGB rendering.dim-redhsinumpyonnxpre

#### CIETristimulusRGBSelector

```python
CIETristimulusRGBSelector(illuminant='D65', **kwargs)
```

Bases: `ChannelSelectorBase`

CIE 1931 tristimulus-based RGB rendering.

Treats the cube as reflectance, renders it under an illuminant by integrating each pixel's spectrum with the CIE 1931 2-degree standard observer color matching functions (x_bar, y_bar, z_bar), and converts from CIE XYZ to linear sRGB (Rec. 709 primaries, D65 white).

With `illuminant="D65"` (default) the integrand is weighted with the CIE standard illuminant D65 spectrum and the result is white normalised: a perfect white reflector (reflectance 1.0 in every band) has Y = 1 and maps to linear sRGB (1, 1, 1), and reflectance scales linearly from there.

The sensor grid rarely covers the full CMF range of 380 to 780 nm (an XMR camera starts at 430 nm and so misses part of z_bar). The white normalisation is computed on the sensor grid itself: the white the covered bands can see is adapted to the D65 white with the Bradford transform, so white and greys stay neutral. Colours whose energy sits in the uncovered part of the range (violets below the first band) are still rendered without that energy. `band_info` reports the share of the full range D65 white that the sensor bands capture, per tristimulus component, as `white_xyz_coverage` (about 0.98, 1.00, 0.91 on an XMR grid), and a warning is logged once when any component is below 99 %. When any component is below 50 % (a grid starting at 500 nm sees about 5 % of z_bar) the white is not adapted, because that would amplify a near zero cone response: only Y of the white is normalised to 1, white and greys are not neutral, and `band_info["white_adapted"]` is False.

`illuminant="E"` keeps the behaviour of cuvis-ai 0.18.1 and earlier: reflectance integrated with the bare CMFs (equal energy illuminant E), no white normalisation and no chromatic adaptation. A perfect white then renders warm in linear sRGB (about (1.00, 0.81, 0.67) relative on an XMR grid). Use it only to reproduce outputs of older pipelines. The running bounds of `ChannelSelectorBase` are fitted on the raw scale of one illuminant, so a checkpoint whose bounds were fitted under another illuminant than the configured one (every checkpoint written before the illuminant option existed was fitted under E) drops them on load with a warning: in `running` mode the node warms up again, in `statistical` mode it renders per frame until it is re-fitted. With `normalize_output=False` the bounds play no part and the reset is silent.

The rendered linear sRGB is clamped at 0, then normalised to [0, 1] per channel and optionally gamma encoded by `ChannelSelectorBase` (see `norm_mode` and `apply_gamma`); with `normalize_output=False` the clamped linear sRGB is returned as is. Because that normalisation is per channel, the absolute white scale only shows in `_compute_raw_rgb`, and the per channel bounds act as a scene dependent white balance: a white or grey pixel in `rgb_image` is neutral only when the channel bounds happen to be. The illuminant choice still changes the colour balance of the output, because D65 reweights the wavelengths within each channel.

For wavelengths outside the visible range (approx. >780 nm), the CMFs are zero, so NIR bands do not contribute to the output.

Parameters:

| Name         | Type           | Description                                                                                                                                            | Default |
| ------------ | -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ------- |
| `illuminant` | `('D65', 'E')` | Illuminant the reflectance is rendered under. Default: "D65".                                                                                          | `"D65"` |
| `**kwargs`   | `Any`          | Passed to ChannelSelectorBase (norm_mode, apply_gamma, ...); normalize_output=False returns the clamped linear sRGB as is, without rescaling or gamma. | `{}`    |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(self, illuminant: Literal["D65", "E"] = "D65", **kwargs: Any) -> None:
    if illuminant not in self._ILLUMINANTS:
        raise ValueError(f"illuminant must be one of {self._ILLUMINANTS}, got {illuminant!r}")
    super().__init__(illuminant=illuminant, **kwargs)
    self.illuminant = illuminant

    # Static XYZ -> linear sRGB matrix; buffer so .to(device) moves it.
    self.register_buffer(
        "_xyz_to_srgb_matrix",
        torch.from_numpy(self._XYZ_TO_SRGB.astype(np.float32)),
    )
    # Wavelength-dependent CMF integration weights; lazily computed on first forward.
    self.register_buffer("_cmf_weights", None, persistent=False)
    self._cached_wl_key: tuple[float, ...] | None = None
    self._cached_n_visible: int = 0
    self._cached_white_xyz_coverage: list[float] | None = None
    self._cached_white_adapted: bool | None = None
    self._coverage_warned = False
    # The rendering the running bounds were fitted under (index into _ILLUMINANTS). The raw
    # linear sRGB scale differs about 100x between the two, so bounds fitted under
    # another rendering than the configured one are discarded on load.
    self.register_buffer(
        "_bounds_illuminant", torch.tensor(self._ILLUMINANTS.index(illuminant))
    )
    self._discarded_fitted_bounds = False
```

##### load_state_dict

```python
load_state_dict(state_dict, strict=True, assign=False)
```

Load the state dict; a node whose fitted bounds were discarded is not fitted.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False) -> Any:
    """Load the state dict; a node whose fitted bounds were discarded is not fitted."""
    result = super().load_state_dict(state_dict, strict=strict, assign=assign)
    # Node.load_state_dict marks the node as fitted after the hooks ran.
    if self._discarded_fitted_bounds:
        self._statistically_initialized = False
        self._discarded_fitted_bounds = False
    return result
```

##### forward

```python
forward(cube, wavelengths, context=None, **_)
```

Convert HSI cube to sRGB via CIE 1931 tristimulus integration.

Parameters:

| Name          | Type     | Description                      | Default                             |
| ------------- | -------- | -------------------------------- | ----------------------------------- |
| `cube`        | `Tensor` | Hyperspectral cube [B, H, W, C]. | *required*                          |
| `wavelengths` | \`Tensor | ndarray\`                        | Wavelength array [C] in nanometers. |

Returns:

| Type             | Description                                               |
| ---------------- | --------------------------------------------------------- |
| `dict[str, Any]` | Dictionary with "rgb_image" [B, H, W, 3] and "band_info". |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def forward(
    self,
    cube: torch.Tensor,
    wavelengths: Any,
    context: Context | None = None,  # noqa: ARG002
    **_: Any,
) -> dict[str, Any]:
    """Convert HSI cube to sRGB via CIE 1931 tristimulus integration.

    Parameters
    ----------
    cube : torch.Tensor
        Hyperspectral cube [B, H, W, C].
    wavelengths : torch.Tensor | np.ndarray
        Wavelength array [C] in nanometers.

    Returns
    -------
    dict[str, Any]
        Dictionary with "rgb_image" [B, H, W, 3] and "band_info".
    """
    # Compute unnormalized linear sRGB, then normalize + gamma via base class.
    rgb = self._normalize_rgb(self._compute_raw_rgb(cube, wavelengths))

    # Eager-only: band_info reads Python scalars out of wavelengths, which
    # torch.export cannot trace; it is not a tensor output, so skipping it
    # under compilation changes nothing the traced graph produces.
    if not torch.compiler.is_compiling():
        wavelengths_np = np.asarray(wavelengths, dtype=np.float64).ravel()
        band_info = {
            "strategy": "cie_tristimulus",
            "illuminant": self.illuminant,
            "white_normalised": self.illuminant == "D65",
            "white_adapted": self._cached_white_adapted,
            "white_xyz_coverage": self._cached_white_xyz_coverage,
            # The gamma that was applied: none when the normalisation is switched off.
            "apply_gamma": self.apply_gamma and self.normalize_output,
            "normalized_output": self.normalize_output,
            "sensor_bands_total": len(wavelengths_np),
            "sensor_bands_visible": self._cached_n_visible,
            "wavelength_range_nm": [float(wavelengths_np[0]), float(wavelengths_np[-1])],
        }
    else:
        band_info = {}

    return {"rgb_image": rgb, "band_info": band_info}
```

`CIRSelector`transformcuvis_ai.node.channel_selectorColor Infrared (CIR) false color composition.dim-redhsinumpyonnxpre

#### CIRSelector

```python
CIRSelector(
    nir_nm=860.0, red_nm=670.0, green_nm=560.0, **kwargs
)
```

Bases: `ChannelSelectorBase`

Color Infrared (CIR) false color composition.

Maps NIR to Red, Red to Green, Green to Blue for false-color composites. This is useful for highlighting vegetation and certain anomalies.

Parameters:

| Name       | Type    | Description                                                                                                                                                                                                               | Default |
| ---------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `nir_nm`   | `float` | Near-infrared wavelength in nm. Default: 860.0                                                                                                                                                                            | `860.0` |
| `red_nm`   | `float` | Red wavelength in nm. Default: 670.0                                                                                                                                                                                      | `670.0` |
| `green_nm` | `float` | Green wavelength in nm. Default: 560.0                                                                                                                                                                                    | `560.0` |
| `**kwargs` | `Any`   | ChannelSelectorBase settings (norm_mode, apply_gamma, ...); normalize_output=False returns the three raw bands without rescaling or gamma, for a cube an upstream node (for example MinMaxNormalizer) has already scaled. | `{}`    |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    nir_nm: float = 860.0,
    red_nm: float = 670.0,
    green_nm: float = 560.0,
    **kwargs,
) -> None:
    super().__init__(nir_nm=nir_nm, red_nm=red_nm, green_nm=green_nm, **kwargs)
    self.nir_nm = nir_nm
    self.red_nm = red_nm
    self.green_nm = green_nm
```

##### forward

```python
forward(cube, wavelengths, context=None, **_)
```

Select CIR bands and compose false-color image.

Parameters:

| Name          | Type     | Description                      | Default    |
| ------------- | -------- | -------------------------------- | ---------- |
| `cube`        | `Tensor` | Hyperspectral cube [B, H, W, C]. | *required* |
| `wavelengths` | `Tensor` | Wavelength array [C].            | *required* |

Returns:

| Type             | Description                                       |
| ---------------- | ------------------------------------------------- |
| `dict[str, Any]` | Dictionary with "rgb_image" and "band_info" keys. |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def forward(
    self,
    cube: torch.Tensor,
    wavelengths: Any,
    context: Context | None = None,  # noqa: ARG002
    **_: Any,
) -> dict[str, Any]:
    """Select CIR bands and compose false-color image.

    Parameters
    ----------
    cube : torch.Tensor
        Hyperspectral cube [B, H, W, C].
    wavelengths : torch.Tensor
        Wavelength array [C].

    Returns
    -------
    dict[str, Any]
        Dictionary with "rgb_image" and "band_info" keys.
    """
    wavelengths_t, indices = self._resolve_band_indices_tensor(wavelengths, cube)
    rgb = self._normalize_rgb(self._compute_raw_rgb(cube, wavelengths_t))

    # Eager-only: band_info reads Python scalars out of tensors, which
    # torch.export cannot trace; it is not a tensor output, so skipping it
    # under compilation changes nothing the traced graph produces.
    if not torch.compiler.is_compiling():
        wavelengths_np = wavelengths_t.detach().cpu().numpy()
        index_list = [int(i) for i in indices.tolist()]
        band_info = {
            "strategy": "cir_false_color",
            "band_indices": index_list,
            "band_wavelengths_nm": [float(wavelengths_np[i]) for i in index_list],
            "target_wavelengths_nm": [self.nir_nm, self.red_nm, self.green_nm],
            "channel_mapping": {"R": "NIR", "G": "Red", "B": "Green"},
            "normalized_output": self.normalize_output,
        }
    else:
        band_info = {}

    return {"rgb_image": rgb, "band_info": band_info}
```

##### export_module

```python
export_module()
```

Adapter taking `wavelengths` as a tensor; see `_BandLookupExportAdapter`.

The span exporter feeds a node's own `forward` a numpy array on the `wavelengths` port (its declared dtype), which the base class's nearest-band lookup cannot trace even though it is tensor ops otherwise; the adapter runs the same lookup with a tensor instead.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def export_module(self) -> torch.nn.Module:
    """Adapter taking ``wavelengths`` as a tensor; see ``_BandLookupExportAdapter``.

    The span exporter feeds a node's own ``forward`` a numpy array on the
    ``wavelengths`` port (its declared dtype), which the base class's nearest-band
    lookup cannot trace even though it is tensor ops otherwise; the adapter runs
    the same lookup with a tensor instead.
    """
    return _BandLookupExportAdapter(self)
```

`CIRedEdgeSelector`transformcuvis_ai.node.channel_selectorChlorophyll Index Red Edge renderer.dim-redhsinumpyonnxpre

#### CIRedEdgeSelector

```python
CIRedEdgeSelector(
    red_edge_nm=720.0,
    nir_nm=800.0,
    colormap_min=-1.0,
    colormap_max=1.0,
    eps=1e-06,
    **kwargs,
)
```

Bases: `_VegetationIndexBase`

Chlorophyll Index Red Edge renderer.

Computes `NIR / RedEdge - 1` over bands resolved by nearest sensor wavelength. The raw index map is returned via `index_image` and `rgb_image` carries an HSV colour-mapped render.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    red_edge_nm: float = 720.0,
    nir_nm: float = 800.0,
    colormap_min: float = -1.0,
    colormap_max: float = 1.0,
    eps: float = 1.0e-6,
    **kwargs: Any,
) -> None:
    super().__init__(
        band_nm={"red_edge": red_edge_nm, "nir": nir_nm},
        colormap_min=colormap_min,
        colormap_max=colormap_max,
        eps=eps,
        red_edge_nm=float(red_edge_nm),
        nir_nm=float(nir_nm),
        **kwargs,
    )
    self.red_edge_nm = float(red_edge_nm)
    self.nir_nm = float(nir_nm)
```

##### index_name

```python
index_name
```

Canonical CIRedEdge strategy name.

`CameraEmulationFalseRGBSelector`transformcuvis_ai.node.channel_selectorCamera-emulation false RGB using smooth Gaussian sensitivity curves.dim-redhsinumpyonnxpre

#### CameraEmulationFalseRGBSelector

```python
CameraEmulationFalseRGBSelector(
    r_peak=610.0,
    g_peak=540.0,
    b_peak=460.0,
    r_sigma=40.0,
    g_sigma=35.0,
    b_sigma=30.0,
    **kwargs,
)
```

Bases: `ChannelSelectorBase`

Camera-emulation false RGB using smooth Gaussian sensitivity curves.

Defines three broad, smooth Gaussian weighting curves over the spectral bands that mimic R/G/B camera sensitivity (peaks at configurable wavelengths). The weight matrix W is [3, num_bands], applied as `rgb = W @ spectrum`. Non-negativity is enforced by construction.

This is simple, stable, and requires no training. Good middle ground between single-band selection and learned mapping.

Parameters:

| Name       | Type    | Description                                                                                                                                    | Default |
| ---------- | ------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `r_peak`   | `float` | Red channel peak wavelength in nm. Default: 610.0                                                                                              | `610.0` |
| `g_peak`   | `float` | Green channel peak wavelength in nm. Default: 540.0                                                                                            | `540.0` |
| `b_peak`   | `float` | Blue channel peak wavelength in nm. Default: 460.0                                                                                             | `460.0` |
| `r_sigma`  | `float` | Red channel Gaussian sigma in nm. Default: 40.0                                                                                                | `40.0`  |
| `g_sigma`  | `float` | Green channel Gaussian sigma in nm. Default: 35.0                                                                                              | `35.0`  |
| `b_sigma`  | `float` | Blue channel Gaussian sigma in nm. Default: 30.0                                                                                               | `30.0`  |
| `**kwargs` | `Any`   | ChannelSelectorBase settings (norm_mode, apply_gamma, ...); normalize_output=False returns the three weighted sums without rescaling or gamma. | `{}`    |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    r_peak: float = 610.0,
    g_peak: float = 540.0,
    b_peak: float = 460.0,
    r_sigma: float = 40.0,
    g_sigma: float = 35.0,
    b_sigma: float = 30.0,
    **kwargs: Any,
) -> None:
    super().__init__(
        r_peak=r_peak,
        g_peak=g_peak,
        b_peak=b_peak,
        r_sigma=r_sigma,
        g_sigma=g_sigma,
        b_sigma=b_sigma,
        **kwargs,
    )
    self.peaks = (r_peak, g_peak, b_peak)
    self.sigmas = (r_sigma, g_sigma, b_sigma)

    # Wavelength-dependent Gaussian weights; lazily computed on first forward.
    self.register_buffer("_channel_weights", None, persistent=False)
    self._cached_wl_key: tuple[float, ...] | None = None
```

##### forward

```python
forward(cube, wavelengths, context=None, **_)
```

Convert HSI cube to false RGB using Gaussian camera sensitivity.

Parameters:

| Name          | Type     | Description                      | Default                             |
| ------------- | -------- | -------------------------------- | ----------------------------------- |
| `cube`        | `Tensor` | Hyperspectral cube [B, H, W, C]. | *required*                          |
| `wavelengths` | \`Tensor | ndarray\`                        | Wavelength array [C] in nanometers. |

Returns:

| Type             | Description                                               |
| ---------------- | --------------------------------------------------------- |
| `dict[str, Any]` | Dictionary with "rgb_image" [B, H, W, 3] and "band_info". |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def forward(
    self,
    cube: torch.Tensor,
    wavelengths: Any,
    context: Context | None = None,  # noqa: ARG002
    **_: Any,
) -> dict[str, Any]:
    """Convert HSI cube to false RGB using Gaussian camera sensitivity.

    Parameters
    ----------
    cube : torch.Tensor
        Hyperspectral cube [B, H, W, C].
    wavelengths : torch.Tensor | np.ndarray
        Wavelength array [C] in nanometers.

    Returns
    -------
    dict[str, Any]
        Dictionary with "rgb_image" [B, H, W, 3] and "band_info".
    """
    rgb = self._compute_raw_rgb(cube, wavelengths)
    rgb = self._normalize_rgb(rgb)

    # Eager-only: band_info reads a Python scalar out of wavelengths, which
    # torch.export cannot trace; it is not a tensor output, so skipping it
    # under compilation changes nothing the traced graph produces.
    if torch.compiler.is_compiling():
        return {"rgb_image": rgb, "band_info": {}}
    wavelengths_np = np.asarray(wavelengths, dtype=np.float64).ravel()

    band_info = {
        "strategy": "camera_emulation",
        "peaks_nm": {"R": self.peaks[0], "G": self.peaks[1], "B": self.peaks[2]},
        "sigmas_nm": {"R": self.sigmas[0], "G": self.sigmas[1], "B": self.sigmas[2]},
        "sensor_bands_total": len(wavelengths_np),
        "normalized_output": self.normalize_output,
    }

    return {"rgb_image": rgb, "band_info": band_info}
```

`ClassMapRobustifier`transformcuvis_ai.node.mask_opsPer-class morphological cleanup of an integer label map.classmasknumpypostseg

#### ClassMapRobustifier

```python
ClassMapRobustifier(
    opening_kernel=0,
    closing_kernel=3,
    min_area=10,
    keep_largest=True,
    background_value=-1,
    **kwargs,
)
```

Bases: `Node`

Per-class morphological cleanup of an integer label map.

Runs :class:`MaskRobustifier` independently on the binary mask of each class present in `class_map` (despeckle + close + min-area / largest-component filter), then repaints the survivors into one label map. Classes are painted in ascending surviving-area order, so a larger class wins any pixel an overlapping smaller class also kept. Pixels removed as speckle become `background_value` (holes); :class:`NearestLabelFill` is the companion node that fills them. The input map is echoed verbatim on the `source` port so the fill node has both the foreground extent and the fallback labels.

Parameters:

| Name               | Type   | Description                                                                                     | Default |
| ------------------ | ------ | ----------------------------------------------------------------------------------------------- | ------- |
| `opening_kernel`   | `int`  | Morphological opening kernel for the internal MaskRobustifier. 0/1 disables opening. Default 0. | `0`     |
| `closing_kernel`   | `int`  | Morphological closing kernel. 0/1 disables. Default 3.                                          | `3`     |
| `min_area`         | `int`  | Drop per-class connected components smaller than this. 0 disables. Default 10.                  | `10`    |
| `keep_largest`     | `bool` | Keep only the largest surviving component of each class. Default True.                          | `True`  |
| `background_value` | `int`  | Label value for unassigned pixels in the output. Default -1.                                    | `-1`    |

Source code in `cuvis_ai/node/mask_ops.py`

```python
def __init__(
    self,
    opening_kernel: int = 0,
    closing_kernel: int = 3,
    min_area: int = 10,
    keep_largest: bool = True,
    background_value: int = -1,
    **kwargs: Any,
) -> None:
    self.opening_kernel = int(opening_kernel)
    self.closing_kernel = int(closing_kernel)
    self.min_area = int(min_area)
    self.keep_largest = bool(keep_largest)
    self.background_value = int(background_value)

    super().__init__(
        opening_kernel=self.opening_kernel,
        closing_kernel=self.closing_kernel,
        min_area=self.min_area,
        keep_largest=self.keep_largest,
        background_value=self.background_value,
        **kwargs,
    )

    # Assigned after super().__init__ so nn.Module is initialised before this
    # submodule is registered. MaskRobustifier validates its own kwargs (so a
    # negative kernel/area raises here at construction).
    self._robust = MaskRobustifier(
        opening_kernel=self.opening_kernel,
        closing_kernel=self.closing_kernel,
        min_area=self.min_area,
        keep_largest=self.keep_largest,
    )
```

##### forward

```python
forward(class_map, **_)
```

Clean each present class with morphology, then repaint area-sorted into one map.

Source code in `cuvis_ai/node/mask_ops.py`

```python
@torch.no_grad()
def forward(self, class_map: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    """Clean each present class with morphology, then repaint area-sorted into one map."""
    bg = self.background_value
    out = torch.full_like(class_map, bg)
    for b in range(class_map.shape[0]):
        pred = class_map[b]
        present = [int(c) for c in torch.unique(pred).tolist() if int(c) != bg]
        surv: dict[int, torch.Tensor] = {}
        for c in present:
            binary = (pred == c).to(torch.int32).unsqueeze(0)
            surv[c] = self._robust.forward(mask=binary)["mask"][0] > 0
        # Larger classes painted last -> they win pixels a smaller class also kept.
        for c in sorted(present, key=lambda cc: int(surv[cc].sum())):
            out[b][surv[c]] = c
    return {"class_map": out, "source": class_map.clone()}
```

`ContinuumRemoval`transformcuvis_ai.node.pretreatments.continuum_removalPer-pixel continuum (upper convex hull) removal across the spectral axis.hsipretorch

#### ContinuumRemoval

```python
ContinuumRemoval(eps=1e-08, **kwargs)
```

Bases: `Node`

Per-pixel continuum (upper convex hull) removal across the spectral axis.

For every spectrum the upper convex hull over `(wavelength, reflectance)` is computed, linearly interpolated to all bands, and the spectrum is divided by it. Continuum-free regions map to `~1.0` while absorption bands dip below `1.0`, making feature depths comparable across spectra.

The hull is built with a batched Andrew monotone-chain scan that runs entirely in `torch` (vectorized over pixels), so the node stays device-agnostic.

Parameters:

| Name  | Type    | Description                                                                                 | Default |
| ----- | ------- | ------------------------------------------------------------------------------------------- | ------- |
| `eps` | `float` | Lower clamp on the hull before division, guarding against division by zero (default: 1e-8). | `1e-08` |

Source code in `cuvis_ai/node/pretreatments/continuum_removal.py`

```python
def __init__(self, eps: float = 1e-8, **kwargs) -> None:
    eps = require_eps(eps)
    self.eps = float(eps)
    super().__init__(eps=self.eps, **kwargs)
```

##### forward

```python
forward(cube, wavelengths, **_)
```

Divide each spectrum by its upper convex hull.

Parameters:

| Name          | Type           | Description                 | Default    |
| ------------- | -------------- | --------------------------- | ---------- |
| `cube`        | `Tensor`       | Input cube in BHWC format.  | *required* |
| `wavelengths` | `array - like` | Band wavelengths, length C. | *required* |

Returns:

| Type                | Description                                                   |
| ------------------- | ------------------------------------------------------------- |
| `dict[str, Tensor]` | {"cube": continuum_removed} with the same shape as the input. |

Source code in `cuvis_ai/node/pretreatments/continuum_removal.py`

```python
def forward(self, cube: torch.Tensor, wavelengths, **_) -> dict[str, torch.Tensor]:
    """Divide each spectrum by its upper convex hull.

    Parameters
    ----------
    cube : torch.Tensor
        Input cube in BHWC format.
    wavelengths : array-like
        Band wavelengths, length ``C``.

    Returns
    -------
    dict[str, torch.Tensor]
        ``{"cube": continuum_removed}`` with the same shape as the input.
    """
    B, H, W, C = cube.shape
    x = torch.as_tensor(np.asarray(wavelengths), device=cube.device).reshape(-1)
    x = x.to(cube.dtype)
    spectra = cube.reshape(-1, C)
    hull = self._upper_hull(x, spectra)
    removed = spectra / hull.clamp_min(self.eps)
    return {"cube": removed.reshape(B, H, W, C)}
```

`Crop`augment[↗](https://github.com/cubert-hyperspectral/cuvis-ai-augment "Open plugin repo")transformcuvis_ai_augment.node.cropDeterministic fixed-rectangle crop of a `[B, H, W, C]` cube (and paired mask).hsipretorch

Deterministic fixed-rectangle crop of a `[B, H, W, C]` cube (and paired mask).

Inputs

| Port            | Dtype     | Shape              | Description                                             |
| --------------- | --------- | ------------------ | ------------------------------------------------------- |
| `data`          | `float32` | `[-1, -1, -1, -1]` | Cube [B, H, W, C] in float32                            |
| `mask` optional | `int32`   | `[-1, -1, -1]`     | Optional per-pixel mask [B, H, W] (cropped identically) |

Outputs

| Port                    | Dtype     | Shape              | Description                                              |
| ----------------------- | --------- | ------------------ | -------------------------------------------------------- |
| `cropped`               | `float32` | `[-1, -1, -1, -1]` | Cropped cube [B, H', W', C]                              |
| `mask_cropped` optional | `int32`   | `[-1, -1, -1]`     | Cropped mask [B, H', W'] (only when a mask is connected) |

[View plugin repo (v0.6.0)](https://github.com/cubert-hyperspectral/cuvis-ai-augment/tree/v0.6.0)

`DecisionFusion`transformcuvis_ai.node.fusionFuse N boolean masks of one shape into one mask by `mode` (any, all or first).maskonnxposttorch

#### DecisionFusion

```python
DecisionFusion(mode='any', **kwargs)
```

Bases: `Node`

Fuse N boolean masks of one shape into one mask by `mode` (any, all or first).

Create a mask fusion node.

Parameters:

| Name   | Type  | Description                                                                                                                                                          | Default |
| ------ | ----- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `mode` | `str` | "any" (pixel-wise OR), "all" (pixel-wise AND) or "first" (per frame, the first inbound mask in connection order with a set pixel; the first mask when none has one). | `'any'` |

Source code in `cuvis_ai/node/fusion.py`

```python
def __init__(self, mode: str = "any", **kwargs: Any) -> None:
    """Create a mask fusion node.

    Parameters
    ----------
    mode : str
        ``"any"`` (pixel-wise OR), ``"all"`` (pixel-wise AND) or ``"first"`` (per frame, the
        first inbound mask in connection order with a set pixel; the first mask when none has
        one).
    """
    if mode not in _DECISION_MODES:
        raise ValueError(
            f"DecisionFusion: mode must be one of {_DECISION_MODES}, got {mode!r}."
        )
    self.mode = mode
    super().__init__(mode=self.mode, **kwargs)
```

##### forward

```python
forward(decisions, **_)
```

Return the fused mask.

Parameters:

| Name        | Type           | Description | Default                                       |
| ----------- | -------------- | ----------- | --------------------------------------------- |
| `decisions` | \`list[Tensor] | Tensor\`    | The inbound boolean masks, one shape for all. |

Returns:

| Type                | Description                                               |
| ------------------- | --------------------------------------------------------- |
| `dict[str, Tensor]` | decisions: the fused mask, the shape of one inbound mask. |

Source code in `cuvis_ai/node/fusion.py`

```python
def forward(self, decisions: list[Tensor] | Tensor, **_: Any) -> dict[str, Tensor]:
    """Return the fused mask.

    Parameters
    ----------
    decisions : list[Tensor] | Tensor
        The inbound boolean masks, one shape for all.

    Returns
    -------
    dict[str, Tensor]
        ``decisions``: the fused mask, the shape of one inbound mask.
    """
    stack = _stack(decisions, "DecisionFusion", "mask")  # [N, B, H, W, C]
    if self.mode == "any":
        out = stack.any(dim=0)
    elif self.mode == "all":
        out = stack.all(dim=0)
    else:
        out = _first_live(stack, stack.flatten(start_dim=2).any(dim=2))
    return {"decisions": out}
```

`DecisionToMask`transformcuvis_ai.node.conversionCombine binary decisions and identity labels into a single int32 mask.maskonnxposttorch

#### DecisionToMask

Bases: `Node`

Combine binary decisions and identity labels into a single int32 mask.

The output mask keeps per-pixel identity IDs where the decision is True and sets all non-matching pixels to 0.

##### forward

```python
forward(decisions, identity_mask, **_)
```

Apply decisions to identities and return the final segmentation mask.

Source code in `cuvis_ai/node/conversion.py`

```python
@torch.no_grad()
def forward(
    self,
    decisions: torch.Tensor,
    identity_mask: torch.Tensor,
    **_,
) -> dict[str, torch.Tensor]:
    """Apply decisions to identities and return the final segmentation mask."""
    mask = identity_mask.to(torch.int32) * decisions.squeeze(-1).to(torch.int32)
    return {"mask": mask}
```

`DeepEIoUTrack`deepeiou[↗](https://github.com/cubert-hyperspectral/cuvis-ai-deepeiou "Open plugin repo")transformcuvis_ai_deepeiou.nodeDeepEIoU multi-object tracker node.bboxinferstatefultorchtrack

DeepEIoU multi-object tracker node.

Inputs

| Port                  | Dtype     | Shape         | Description                                                                                |
| --------------------- | --------- | ------------- | ------------------------------------------------------------------------------------------ |
| `bboxes`              | `float32` | `[1, -1, 4]`  | Detection bounding boxes [1, N, 4] xyxy pixel coordinates.                                 |
| `category_ids`        | `int64`   | `[1, -1]`     | Detection category IDs [1, N].                                                             |
| `confidences`         | `float32` | `[1, -1]`     | Detection confidence scores [1, N].                                                        |
| `embeddings` optional | `float32` | `[1, -1, -1]` | Per-detection ReID embeddings [1, N, D]. Optional; if absent, tracker uses EIoU-only mode. |

Outputs

| Port           | Dtype     | Shape        | Description                                                                                  |
| -------------- | --------- | ------------ | -------------------------------------------------------------------------------------------- |
| `bboxes`       | `float32` | `[1, -1, 4]` | Input bboxes pass-through [1, N, 4] xyxy pixel coordinates.                                  |
| `track_ids`    | `int64`   | `[1, -1]`    | Track IDs aligned with input detections [1, N]. -1 for detections not assigned to any track. |
| `confidences`  | `float32` | `[1, -1]`    | Input confidences pass-through [1, N].                                                       |
| `category_ids` | `int64`   | `[1, -1]`    | Input category_ids pass-through [1, N].                                                      |

[View plugin repo (v0.2.2)](https://github.com/cubert-hyperspectral/cuvis-ai-deepeiou/tree/v0.2.2)

`DeepSVDDCenterTracker`transformcuvis_ai.node.anomaly.deep_svddTrack and expose Deep SVDD center statistics with optional logging.anominferstatefultorchtrain

#### DeepSVDDCenterTracker

```python
DeepSVDDCenterTracker(
    *, rep_dim, alpha=0.1, update_in_eval=False, **kwargs
)
```

Bases: `Node`

Track and expose Deep SVDD center statistics with optional logging.

Source code in `cuvis_ai/node/anomaly/deep_svdd.py`

```python
def __init__(
    self, *, rep_dim: int, alpha: float = 0.1, update_in_eval: bool = False, **kwargs
) -> None:
    if rep_dim <= 0:
        raise ValueError(f"rep_dim must be positive, got {rep_dim}")
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    self.rep_dim = int(rep_dim)
    self.alpha = float(alpha)
    self.update_in_eval = bool(update_in_eval)

    super().__init__(
        rep_dim=self.rep_dim, alpha=self.alpha, update_in_eval=self.update_in_eval, **kwargs
    )

    # Pre-allocate buffer with known dimensions
    self.register_buffer(
        "_tracked_center", torch.zeros(rep_dim, dtype=torch.get_default_dtype())
    )
```

##### statistical_initialization

```python
statistical_initialization(input_stream)
```

Initialize the Deep SVDD center from training embeddings.

Computes the mean embedding across all training samples to initialize the hypersphere center.

Parameters:

| Name           | Type          | Description                                        | Default    |
| -------------- | ------------- | -------------------------------------------------- | ---------- |
| `input_stream` | `InputStream` | Training data stream with embeddings [B, H, W, D]. | *required* |

Raises:

| Type           | Description                                              |
| -------------- | -------------------------------------------------------- |
| `RuntimeError` | If no embeddings are received from the input stream.     |
| `ValueError`   | If embedding dimensions don't match initialized rep_dim. |

Source code in `cuvis_ai/node/anomaly/deep_svdd.py`

```python
def statistical_initialization(self, input_stream: InputStream) -> None:
    """Initialize the Deep SVDD center from training embeddings.

    Computes the mean embedding across all training samples to initialize
    the hypersphere center.

    Parameters
    ----------
    input_stream : InputStream
        Training data stream with embeddings [B, H, W, D].

    Raises
    ------
    RuntimeError
        If no embeddings are received from the input stream.
    ValueError
        If embedding dimensions don't match initialized rep_dim.
    """
    total = None
    count = 0
    for batch in input_stream:
        embeddings = batch.get("embeddings")
        if embeddings is None:
            embeddings = batch.get("data")
        if embeddings is None:
            continue

        # Validate dimensions
        if embeddings.shape[-1] != self.rep_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.rep_dim}, got {embeddings.shape[-1]}"
            )

        flat = embeddings.reshape(-1, embeddings.shape[-1])
        batch_sum = flat.sum(dim=0)
        total = batch_sum if total is None else total + batch_sum
        count += flat.shape[0]

    if total is None or count == 0:
        raise RuntimeError(
            "DeepSVDDCenterTracker.statistical_initialization() received no embeddings"
        )

    self._tracked_center.copy_((total / count).detach())
    self._statistically_initialized = True
```

##### forward

```python
forward(embeddings, context=None, **_)
```

Track and output the Deep SVDD center with exponential moving average.

Updates the center using EMA during training (and optionally during eval), then outputs the current center and center norm metric.

Parameters:

| Name         | Type      | Description                                             | Default    |
| ------------ | --------- | ------------------------------------------------------- | ---------- |
| `embeddings` | `Tensor`  | Deep SVDD embeddings [B, H, W, D].                      | *required* |
| `context`    | `Context` | Execution context determining whether to update center. | `None`     |
| `**_`        | `Any`     | Additional unused keyword arguments.                    | `{}`       |

Returns:

| Type             | Description                                                                                                         |
| ---------------- | ------------------------------------------------------------------------------------------------------------------- |
| `dict[str, Any]` | Dictionary with: "center" : torch.Tensor [D] - Current tracked center "metrics" : list[Metric] - Center norm metric |

Raises:

| Type           | Description                                              |
| -------------- | -------------------------------------------------------- |
| `RuntimeError` | If statistical_initialization() has not been called.     |
| `ValueError`   | If embedding dimensions don't match initialized rep_dim. |

Source code in `cuvis_ai/node/anomaly/deep_svdd.py`

```python
def forward(
    self, embeddings: torch.Tensor, context: Context | None = None, **_: Any
) -> dict[str, Any]:
    """Track and output the Deep SVDD center with exponential moving average.

    Updates the center using EMA during training (and optionally during eval),
    then outputs the current center and center norm metric.

    Parameters
    ----------
    embeddings : torch.Tensor
        Deep SVDD embeddings [B, H, W, D].
    context : Context, optional
        Execution context determining whether to update center.
    **_ : Any
        Additional unused keyword arguments.

    Returns
    -------
    dict[str, Any]
        Dictionary with:

        - "center" : torch.Tensor [D] - Current tracked center
        - "metrics" : list[Metric] - Center norm metric

    Raises
    ------
    RuntimeError
        If statistical_initialization() has not been called.
    ValueError
        If embedding dimensions don't match initialized rep_dim.
    """
    if not self._statistically_initialized:
        raise RuntimeError(
            "DeepSVDDCenterTracker requires statistical_initialization() before forward()"
        )

    # Validate dimensions
    if embeddings.shape[-1] != self.rep_dim:
        raise ValueError(
            f"Embedding dimension mismatch: expected {self.rep_dim}, got {embeddings.shape[-1]}"
        )

    batch_mean = embeddings.mean(dim=(0, 1, 2)).detach()
    should_update = context is None or context.stage is ExecutionStage.TRAIN
    if not should_update and self.update_in_eval and context is not None:
        should_update = context.stage in {ExecutionStage.VAL, ExecutionStage.TEST}

    if should_update:
        self._tracked_center.copy_(
            (1.0 - self.alpha) * self._tracked_center + self.alpha * batch_mean
        )

    metrics = []
    center_cpu = self._tracked_center.detach().cpu()
    metrics.append(
        Metric(
            name="deepsvdd_center/norm",
            value=float(center_cpu.norm().item()),
            stage=context.stage if context else ExecutionStage.INFERENCE,
            epoch=context.epoch if context else 0,
            batch_idx=context.batch_idx if context else 0,
        )
    )

    center_value = self._tracked_center.detach().clone()
    return {"center": center_value, "metrics": metrics}
```

`DisplayNormalizer`transformcuvis_ai.node.normalizationApply sRGB gamma companding (IEC 61966-2-1) to a `[0, 1]` BHWC tensor.normnumpyonnxpre

#### DisplayNormalizer

```python
DisplayNormalizer(*args, **kwargs)
```

Bases: `_NormalizerBase`

Apply sRGB gamma companding (IEC 61966-2-1) to a `[0, 1]` BHWC tensor.

The stateless display-encoding companion to :class:`PercentileNormalizer`: chain it after the normalizer on the false-RGB display path (`selector -> PercentileNormalizer -> DisplayNormalizer`) to lift midtones so images look natural on standard displays. ML / n-channel paths skip it.

Ports

INPUT_SPECS `data` : float32, shape (-1, -1, -1, -1), BHWC tensor, values in `[0, 1]`. OUTPUT_SPECS `normalized` : float32, shape (-1, -1, -1, -1), sRGB gamma-encoded, `[0, 1]`.

Source code in `cuvis_ai/node/normalization.py`

```python
def __init__(self, *args, **kwargs) -> None:
    super().__init__(*args, **kwargs)
```

`EVI2Selector`transformcuvis_ai.node.channel_selectorTwo-band Enhanced Vegetation Index renderer.dim-redhsinumpyonnxpre

#### EVI2Selector

```python
EVI2Selector(
    red_nm=660.0,
    nir_nm=800.0,
    colormap_min=-1.0,
    colormap_max=1.0,
    eps=1e-06,
    **kwargs,
)
```

Bases: `_VegetationIndexBase`

Two-band Enhanced Vegetation Index renderer.

Computes `2.5 * (NIR - Red) / (NIR + 2.4 * Red + 1)` over bands resolved by nearest sensor wavelength. The raw index map is returned via `index_image` and `rgb_image` carries an HSV colour-mapped render.

The additive `+1` constant is only meaningful for reflectance in [0, 1]; feed reflectance-calibrated cubes, not raw radiance/DN.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    red_nm: float = 660.0,
    nir_nm: float = 800.0,
    colormap_min: float = -1.0,
    colormap_max: float = 1.0,
    eps: float = 1.0e-6,
    **kwargs: Any,
) -> None:
    super().__init__(
        band_nm={"red": red_nm, "nir": nir_nm},
        colormap_min=colormap_min,
        colormap_max=colormap_max,
        eps=eps,
        red_nm=float(red_nm),
        nir_nm=float(nir_nm),
        **kwargs,
    )
    self.red_nm = float(red_nm)
    self.nir_nm = float(nir_nm)
```

##### index_name

```python
index_name
```

Canonical EVI2 strategy name.

`EVISelector`transformcuvis_ai.node.channel_selectorEnhanced Vegetation Index renderer.dim-redhsinumpyonnxpre

#### EVISelector

```python
EVISelector(
    blue_nm=460.0,
    red_nm=660.0,
    nir_nm=800.0,
    colormap_min=-1.0,
    colormap_max=1.0,
    eps=1e-06,
    **kwargs,
)
```

Bases: `_VegetationIndexBase`

Enhanced Vegetation Index renderer.

Computes `2.5 * (NIR - Red) / (NIR + 6 * Red - 7.5 * Blue + 1)` over bands resolved by nearest sensor wavelength. The raw index map is returned via `index_image` and `rgb_image` carries an HSV colour-mapped render.

The additive `+1` constant is only meaningful for reflectance in [0, 1]; feed reflectance-calibrated cubes, not raw radiance/DN.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    blue_nm: float = 460.0,
    red_nm: float = 660.0,
    nir_nm: float = 800.0,
    colormap_min: float = -1.0,
    colormap_max: float = 1.0,
    eps: float = 1.0e-6,
    **kwargs: Any,
) -> None:
    super().__init__(
        band_nm={"blue": blue_nm, "red": red_nm, "nir": nir_nm},
        colormap_min=colormap_min,
        colormap_max=colormap_max,
        eps=eps,
        blue_nm=float(blue_nm),
        red_nm=float(red_nm),
        nir_nm=float(nir_nm),
        **kwargs,
    )
    self.blue_nm = float(blue_nm)
    self.red_nm = float(red_nm)
    self.nir_nm = float(nir_nm)
```

##### index_name

```python
index_name
```

Canonical EVI strategy name.

`FastRGBSelector`transformcuvis_ai.node.channel_selectorcuvis-next parity FastRGB renderer.dim-redhsinumpypre

#### FastRGBSelector

```python
FastRGBSelector(
    red_range=(580.0, 650.0),
    green_range=(500.0, 580.0),
    blue_range=(420.0, 500.0),
    normalization_strength=0.75,
    **kwargs,
)
```

Bases: `ChannelSelectorBase`

cuvis-next parity FastRGB renderer.

This selector mirrors the cuvis `fast_rgb` user-plugin behavior:

- Per-channel contiguous spectral range averaging.
- Dynamic per-frame normalization by global RGB mean when enabled.
- Static reflectance-style scaling when normalization is disabled.
- 8-bit quantization before returning float RGB in [0, 1].

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    red_range: tuple[float, float] = (580.0, 650.0),
    green_range: tuple[float, float] = (500.0, 580.0),
    blue_range: tuple[float, float] = (420.0, 500.0),
    normalization_strength: float = 0.75,
    **kwargs: Any,
) -> None:
    for name, rng in {
        "red_range": red_range,
        "green_range": green_range,
        "blue_range": blue_range,
    }.items():
        if len(rng) != 2 or rng[0] > rng[1]:
            raise ValueError(f"{name} must be (min_nm, max_nm) with min_nm <= max_nm")

    self._pop_ignored_normalization_settings(kwargs)
    super().__init__(
        red_range=red_range,
        green_range=green_range,
        blue_range=blue_range,
        normalization_strength=float(normalization_strength),
        **kwargs,
    )
    self.red_range = red_range
    self.green_range = green_range
    self.blue_range = blue_range
    self.normalization_strength = float(normalization_strength)

    self.register_buffer(
        "_ranges",
        torch.tensor(
            [
                [red_range[0], red_range[1]],
                [green_range[0], green_range[1]],
                [blue_range[0], blue_range[1]],
            ],
            dtype=torch.float32,
        ),
    )
    self.register_buffer("_channel_bounds", None, persistent=False)
    self.register_buffer("_channel_valid", None, persistent=False)
    self._cached_wl_key: tuple[float, ...] | None = None
```

##### forward

```python
forward(cube, wavelengths, context=None, **_)
```

Render fast_rgb output with cuvis-next parity scaling.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def forward(
    self,
    cube: torch.Tensor,
    wavelengths: Any,
    context: Context | None = None,  # noqa: ARG002
    **_: Any,
) -> dict[str, Any]:
    """Render fast_rgb output with cuvis-next parity scaling."""
    wavelengths_t = _wavelengths_tensor(wavelengths, cube.device)
    raw_rgb = self._compute_raw_rgb(cube, wavelengths_t)
    rgb, factor = self._fast_rgb_scale(raw_rgb)

    channel_indices: list[list[int]] = []
    missing_channels: list[str] = []
    channel_names = ["red", "green", "blue"]
    for c in range(3):
        if bool(self._channel_valid[c].item()):
            low = int(self._channel_bounds[c, 0].item())
            high = int(self._channel_bounds[c, 1].item())
            channel_indices.append(list(range(low, high + 1)))
        else:
            channel_indices.append([])
            missing_channels.append(channel_names[c])

    band_info = {
        "strategy": "fast_rgb",
        "band_indices": channel_indices,
        "band_wavelengths_nm": [wavelengths_t[idxs].tolist() for idxs in channel_indices],
        "ranges_nm": {
            "red": [float(self.red_range[0]), float(self.red_range[1])],
            "green": [float(self.green_range[0]), float(self.green_range[1])],
            "blue": [float(self.blue_range[0]), float(self.blue_range[1])],
        },
        "aggregation": "mean",
        "normalization_strength": float(self.normalization_strength),
        "applied_scale_factor": float(factor),
        "missing_channels": missing_channels,
    }
    return {"rgb_image": rgb, "band_info": band_info}
```

`FixedPCAProjection`transformcuvis_ai.node.dimensionality_reductionProject cubes with a fixed PCA loaded from an `.npz` file; the projection is never refit.dim-redhsiprestatefultorch

#### FixedPCAProjection

```python
FixedPCAProjection(
    projection_path,
    scale_to_unit=True,
    clamp01=True,
    input_global_minmax=True,
    **kwargs,
)
```

Bases: `TrainablePCA`

Project cubes with a fixed PCA loaded from an `.npz` file; the projection is never refit.

The projection math is :class:`TrainablePCA`'s, but mean, components and the percentile range come from the file instead of `statistical_initialization`: a projection that a downstream model was trained on must not be refit at inference, and the stateless :class:`PCA` refits per frame with arbitrary eigenvector signs. For the same reason the node opts out of the statistical fit of a trainrun.

`input_global_minmax` (on by default) first min-maxes each cube to [0, 1] with one min and one max over all its H x W x C values, the normalisation the projection was fitted on. This makes the projection invariant to the caller's absolute reflectance scale (a raw-scale cube would otherwise push every pixel to the clamp and give the downstream model a flat image) and is idempotent on a [0, 1] cube; per-channel scaling would change the relative band magnitudes the projection depends on. After the parent's `(x - mean) @ components.T` the node applies the fixed scaling `(p - lo) / (hi - lo)` and clamps to [0, 1], which keeps specular outliers out of a downstream 8-bit conversion.

npz keys: `mean` [C], `comps` [K, C], `lo` [K], `hi` [K], optional `explained` [K].

Load the projection.

Parameters:

| Name                  | Type                                                                           | Description     | Default    |
| --------------------- | ------------------------------------------------------------------------------ | --------------- | ---------- |
| `projection_path`     | ``` path of the ``.npz`` file with the keys listed in the class docstring. ``` |                 | *required* |
| `scale_to_unit`       | ``` apply the fixed scaling ``(p - lo) / (hi - lo)`` (default True). ```       |                 | `True`     |
| `clamp01`             | `clamp the projection to [0, 1] (default True).`                               |                 | `True`     |
| `input_global_minmax` | `min-max each cube to [0, 1] over all its values before projecting`            | (default True). | `True`     |

Source code in `cuvis_ai/node/dimensionality_reduction.py`

```python
def __init__(
    self,
    projection_path: str,
    scale_to_unit: bool = True,
    clamp01: bool = True,
    input_global_minmax: bool = True,
    **kwargs: Any,
) -> None:
    """Load the projection.

    Parameters
    ----------
    projection_path : path of the ``.npz`` file with the keys listed in the class docstring.
    scale_to_unit : apply the fixed scaling ``(p - lo) / (hi - lo)`` (default True).
    clamp01 : clamp the projection to [0, 1] (default True).
    input_global_minmax : min-max each cube to [0, 1] over all its values before projecting
        (default True).
    """
    # A restored pipeline passes back the parent's recorded num_channels and n_components
    # hparams; both come from the npz, so they are dropped before forwarding kwargs.
    kwargs.pop("num_channels", None)
    kwargs.pop("n_components", None)
    proj = np.load(projection_path)
    mean = torch.from_numpy(np.asarray(proj["mean"], dtype=np.float32))
    comps = torch.from_numpy(np.asarray(proj["comps"], dtype=np.float32))
    lo = torch.from_numpy(np.asarray(proj["lo"], dtype=np.float32))
    hi = torch.from_numpy(np.asarray(proj["hi"], dtype=np.float32))
    if comps.ndim != 2 or mean.ndim != 1 or comps.shape[1] != mean.shape[0]:
        raise ValueError(
            "FixedPCAProjection: expected comps [K, C] and mean [C], got "
            f"{tuple(comps.shape)} / {tuple(mean.shape)}."
        )
    self.projection_path = str(projection_path)
    self.scale_to_unit = bool(scale_to_unit)
    self.clamp01 = bool(clamp01)
    self.input_global_minmax = bool(input_global_minmax)
    super().__init__(
        num_channels=int(comps.shape[1]),
        n_components=int(comps.shape[0]),
        projection_path=self.projection_path,
        scale_to_unit=self.scale_to_unit,
        clamp01=self.clamp01,
        input_global_minmax=self.input_global_minmax,
        **kwargs,
    )
    self._mean.copy_(mean)
    self._components.copy_(comps)
    # The parent's buffer holds eigenvalues, the file holds explained-variance ratios; the
    # projection reads the buffer only with ``whiten=True``, which a fixed projection does
    # not use.
    if "explained" in proj.files and np.asarray(proj["explained"]).shape[0] == comps.shape[0]:
        self._explained_variance.copy_(
            torch.from_numpy(np.asarray(proj["explained"], dtype=np.float32))
        )
    else:
        self._explained_variance.zero_()
    self.register_buffer("_lo", lo)
    self.register_buffer("_hi", hi)
    self._statistically_initialized = True
    # The file is the fit: a trainrun's statistical pass must not refit the projection.
    self._requires_initial_fit_override = False
```

##### forward

```python
forward(data, **_)
```

Min-max the cube (optional), project it, apply the fixed scaling and the clamp.

Source code in `cuvis_ai/node/dimensionality_reduction.py`

```python
def forward(self, data: Tensor, **_: Any) -> dict[str, Tensor]:
    """Min-max the cube (optional), project it, apply the fixed scaling and the clamp."""
    if self.input_global_minmax:
        data = self._global_minmax(data)
    # The parent's projection without its reconstruction: this node returns ``projected``
    # only, and the reconstruction is a product of the cube's size.
    p = self._project_cube(data, reconstruct=False)["projected"]
    if self.scale_to_unit:
        # A component whose range is empty (hi == lo) is shifted but not scaled.
        span = self._hi - self._lo
        p = (p - self._lo) / torch.where(span == 0, torch.ones_like(span), span)
    if self.clamp01:
        p = p.clamp(0.0, 1.0)
    return {"projected": p}
```

`FixedWavelengthSelector`transformcuvis_ai.node.channel_selectorFixed wavelength band selection — picks the nearest band for each target wavelength.dim-redhsinumpyonnxpre

#### FixedWavelengthSelector

```python
FixedWavelengthSelector(
    target_wavelengths=(650.0, 550.0, 450.0),
    normalize_output=True,
    **kwargs,
)
```

Bases: `ChannelSelectorBase`

Fixed wavelength band selection — picks the nearest band for each target wavelength.

For the standard 3-channel case (default) this produces a "true color-ish" RGB image. For `n > 3` target wavelengths the node stacks `n` bands into a `[B, H, W, n]` output — useful for multi-channel hyperspectral models (e.g. a 6-channel VIS+SWIR input to a Dinomaly detector).

Parameters:

| Name                 | Type                | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Default                 |
| -------------------- | ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| `target_wavelengths` | `tuple[float, ...]` | Target wavelengths in nanometers, in the order they should be stacked. Must contain at least one wavelength. Default: (650.0, 550.0, 450.0) — standard false-RGB.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | `(650.0, 550.0, 450.0)` |
| `normalize_output`   | `bool`              | The ChannelSelectorBase switch (default True): apply the selector normalisation to produce a 0-1 output. Normalization (running bounds + optional sRGB gamma) is only available for the 3-channel case (len(target_wavelengths) == 3). For n != 3 the bands are stacked raw regardless of this flag; a single warning is emitted at construction so callers know to pass normalize_output=False to silence it. norm_mode settings of running / statistical rely on 3-element running buffers and a hard reshape(-1, 3) and are therefore rejected at construction for n != 3; pass norm_mode="per_frame" (the only mode the n-channel path supports today). | `True`                  |

Ports

OUTPUT_SPECS `rgb_image` : float32, shape `(-1, -1, -1, -1)` Stacked selected bands `[B, H, W, len(target_wavelengths)]`. Port name kept as `rgb_image` for graph compatibility with downstream consumers. For the 3-channel default the output is the normalised RGB image; for `n != 3` or `normalize_output=False` it is the raw stacked bands. `band_info` : dict See `forward` for keys.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    target_wavelengths: tuple[float, ...] = (650.0, 550.0, 450.0),
    normalize_output: bool = True,
    **kwargs: Any,
) -> None:
    target_wavelengths = tuple(float(w) for w in target_wavelengths)
    if len(target_wavelengths) < 1:
        raise ValueError(
            "FixedWavelengthSelector: target_wavelengths must contain at least one wavelength"
        )
    n = len(target_wavelengths)

    # The base class's running/statistical normalisation machinery assumes a
    # 3-channel output: running_min/running_max are 3-element buffers, and
    # statistical_initialization does `reshape(-1, 3)`.
    # For n != 3 those modes either silently mix unrelated channels (e.g.
    # n=6 reshapes into (-1, 3) and pairs c0+c3, c1+c4, c2+c5 per row), or
    # raise RuntimeError on non-divisible totals (n=4). Reject them at
    # construction so the failure mode is obvious. ``per_frame`` (which
    # operates only on the forward path's branch below) is the only mode
    # supported for the n != 3 case today.
    norm_mode_arg = kwargs.get("norm_mode", NormMode.RUNNING)
    norm_mode_resolved = NormMode(
        str(norm_mode_arg) if isinstance(norm_mode_arg, NormMode) else norm_mode_arg
    )
    if n != 3 and norm_mode_resolved in (NormMode.STATISTICAL, NormMode.RUNNING):
        raise ValueError(
            f"FixedWavelengthSelector: norm_mode={norm_mode_resolved.value!r} requires "
            f"exactly 3 target wavelengths (got n={n}). The running/statistical paths "
            f"rely on 3-element buffers and reshape(-1, 3). Pass "
            f"norm_mode='per_frame' (the only mode supported for n != 3) or use "
            f"len(target_wavelengths) == 3."
        )

    super().__init__(
        target_wavelengths=target_wavelengths,
        normalize_output=normalize_output,
        **kwargs,
    )
    self.target_wavelengths = target_wavelengths

    # Whether the forward path will actually normalise. The band_info flag
    # downstream MUST mirror this — `normalize_output=True` with n != 3
    # silently returns raw bands, so any consumer that trusts the flag
    # would skip a normalisation it still needs.
    self._effective_normalize_output = self.normalize_output and n == 3

    # Warn ONCE at construction (not per forward call — n and
    # normalize_output are both known here and don't change later).
    if self.normalize_output and n != 3:
        logger.warning(
            "FixedWavelengthSelector: normalize_output=True is only supported for "
            "3-channel selection; got {} target wavelengths. The forward path will "
            "return raw stacked bands; pass normalize_output=False to suppress this "
            "warning.",
            n,
        )
```

##### forward

```python
forward(cube, wavelengths, context=None, **_)
```

Select bands and compose RGB image.

Parameters:

| Name          | Type     | Description                      | Default    |
| ------------- | -------- | -------------------------------- | ---------- |
| `cube`        | `Tensor` | Hyperspectral cube [B, H, W, C]. | *required* |
| `wavelengths` | `Tensor` | Wavelength array [C].            | *required* |

Returns:

| Type             | Description                                       |
| ---------------- | ------------------------------------------------- |
| `dict[str, Any]` | Dictionary with "rgb_image" and "band_info" keys. |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def forward(
    self,
    cube: torch.Tensor,
    wavelengths: Any,
    context: Context | None = None,  # noqa: ARG002
    **_: Any,
) -> dict[str, Any]:
    """Select bands and compose RGB image.

    Parameters
    ----------
    cube : torch.Tensor
        Hyperspectral cube [B, H, W, C].
    wavelengths : torch.Tensor
        Wavelength array [C].

    Returns
    -------
    dict[str, Any]
        Dictionary with "rgb_image" and "band_info" keys.
    """
    wavelengths_t, indices = self._resolve_band_indices_tensor(wavelengths, cube)

    # 3-channel path goes through the (running / statistical / per-frame)
    # normalisation machinery in ChannelSelectorBase. For n != 3 we always
    # stack raw bands — the construction-time guard guarantees we only see
    # `per_frame` mode here, and the n != 3 + normalize_output=True warning
    # was emitted once in __init__.
    if self._effective_normalize_output:
        rgb = self._compose_rgb(cube, indices)
    else:
        rgb = torch.index_select(cube, -1, indices)

    # Eager-only: band_info reads Python scalars out of tensors, which
    # torch.export cannot trace; it is not a tensor output, so skipping it
    # under compilation changes nothing the traced graph produces.
    if not torch.compiler.is_compiling():
        wavelengths_np = wavelengths_t.detach().cpu().numpy()
        index_list = [int(i) for i in indices.tolist()]
        n = len(self.target_wavelengths)
        band_info = {
            "strategy": "baseline_false_rgb" if n == 3 else "stacked_bands",
            "band_indices": index_list,
            "band_wavelengths_nm": [float(wavelengths_np[i]) for i in index_list],
            "target_wavelengths_nm": list(self.target_wavelengths),
            # Mirror what actually happened — `normalize_output=True` with
            # n != 3 returns raw bands, so this MUST be False there.
            "normalized_output": self._effective_normalize_output,
        }
    else:
        band_info = {}

    return {"rgb_image": rgb, "band_info": band_info}
```

##### export_module

```python
export_module()
```

Adapter taking `wavelengths` as a tensor; see `_BandLookupExportAdapter`.

The span exporter feeds a node's own `forward` a numpy array on the `wavelengths` port (its declared dtype), which the base class's nearest-band lookup cannot trace even though it is tensor ops otherwise; the adapter runs the same lookup with a tensor instead.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def export_module(self) -> torch.nn.Module:
    """Adapter taking ``wavelengths`` as a tensor; see ``_BandLookupExportAdapter``.

    The span exporter feeds a node's own ``forward`` a numpy array on the
    ``wavelengths`` port (its declared dtype), which the base class's nearest-band
    lookup cannot trace even though it is tensor ops otherwise; the adapter runs
    the same lookup with a tensor instead.
    """
    return _BandLookupExportAdapter(self)
```

`FrameScoreGate`transformcuvis_ai.node.deciders.frame_score_gateZero a display map unless its per-frame top-k score exceeds a threshold (heatmap or mask).anomposttorch

#### FrameScoreGate

```python
FrameScoreGate(
    threshold,
    topk_frac=0.001,
    mode="heatmap",
    mask_threshold=None,
    log_scores=False,
    smooth_k=1,
    core_ratio=1.0,
    **kwargs,
)
```

Bases: `Node`

Zero a display map unless its per-frame top-k score exceeds a threshold (heatmap or mask).

Create the gate.

Parameters:

| Name             | Type                                                                                      | Description                                                                                                                                                                                                | Default     |
| ---------------- | ----------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------- |
| `threshold`      | `alarm-score cutoff; a frame passes when the (smoothed) mean of its top`                  | topk_frac alarm-map pixels exceeds it. Set it on the running session's own clean frames (the operating point drifts).                                                                                      | *required*  |
| `topk_frac`      | ``` fraction of map pixels averaged into the per-frame score, ``0.001`` = top ```         | 0.1 %; k = max(1, ceil(topk_frac * n)), the rule of cuvis_ai_core.node.metric_utils.topk_count that TwoStageBinaryDecider uses too.                                                                        | `0.001`     |
| `mode`           | ``` ``"heatmap"`` passes the display map through on a passing frame; ``"mask"`` emits ``` | the binary scores > mask_threshold map instead. Both blank a non-passing frame.                                                                                                                            | `'heatmap'` |
| `mask_threshold` | ``` per-pixel cutoff of ``decisions`` and, in ``mode="mask"``, of the binary ```          | scores; defaults to threshold. Set it on the display map's own scale, e.g. to the highest pixel of the session's clean frames.                                                                             | `None`      |
| `log_scores`     | `log each frame's raw score, threshold, gate decision and the display map's`              | highest pixel (pmax) at INFO (read the server log during a session to find the clean band of both thresholds). Off in production.                                                                          | `False`     |
| `smooth_k`       | ``` gate on a rolling median of the last ``smooth_k`` frame scores (default 1 = no ```    | smoothing). Runtime-only state (not serialized); needs one frame per forward (a batch of several frames raises); reset() forgets the history (e.g. a new recording).                                       | `1`         |
| `core_ratio`     | ``` the ``core`` output marks the pixels above ``core_ratio`` x ``mask_threshold`` ```    | on passing frames (default 1.0: the pixels of decisions; must be >= 1, and above 1 the cutoff must not be negative). E.g. 1.3 keeps the confident part of a mark through a cut of the mask to the objects. | `1.0`       |

Source code in `cuvis_ai/node/deciders/frame_score_gate.py`

```python
def __init__(
    self,
    threshold: float,
    topk_frac: float = 0.001,
    mode: str = "heatmap",
    mask_threshold: float | None = None,
    log_scores: bool = False,
    smooth_k: int = 1,
    core_ratio: float = 1.0,
    **kwargs: Any,
) -> None:
    """Create the gate.

    Parameters
    ----------
    threshold : alarm-score cutoff; a frame passes when the (smoothed) mean of its top
        ``topk_frac`` alarm-map pixels exceeds it. Set it on the running session's own clean
        frames (the operating point drifts).
    topk_frac : fraction of map pixels averaged into the per-frame score, ``0.001`` = top
        0.1 %; ``k = max(1, ceil(topk_frac * n))``, the rule of
        ``cuvis_ai_core.node.metric_utils.topk_count`` that ``TwoStageBinaryDecider`` uses too.
    mode : ``"heatmap"`` passes the display map through on a passing frame; ``"mask"`` emits
        the binary ``scores > mask_threshold`` map instead. Both blank a non-passing frame.
    mask_threshold : per-pixel cutoff of ``decisions`` and, in ``mode="mask"``, of the binary
        ``scores``; defaults to ``threshold``. Set it on the display map's own scale, e.g. to
        the highest pixel of the session's clean frames.
    log_scores : log each frame's raw score, threshold, gate decision and the display map's
        highest pixel (``pmax``) at INFO (read the server log during a session to find the clean
        band of both thresholds). Off in production.
    smooth_k : gate on a rolling median of the last ``smooth_k`` frame scores (default 1 = no
        smoothing). Runtime-only state (not serialized); needs one frame per forward (a batch
        of several frames raises); ``reset()`` forgets the history (e.g. a new recording).
    core_ratio : the ``core`` output marks the pixels above ``core_ratio`` x ``mask_threshold``
        on passing frames (default 1.0: the pixels of ``decisions``; must be >= 1, and above
        1 the cutoff must not be negative). E.g. 1.3 keeps the confident part of a mark
        through a cut of the mask to the objects.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError(f"threshold must be a number, got {threshold!r}")
    topk_frac = check_topk_frac(topk_frac)
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
    if mask_threshold is not None and (
        isinstance(mask_threshold, bool) or not isinstance(mask_threshold, (int, float))
    ):
        raise ValueError(f"mask_threshold must be a number or None, got {mask_threshold!r}")
    if isinstance(smooth_k, bool) or not isinstance(smooth_k, int) or smooth_k < 1:
        raise ValueError(f"smooth_k must be an integer >= 1, got {smooth_k!r}")
    if (
        isinstance(core_ratio, bool)
        or not isinstance(core_ratio, (int, float))
        or not core_ratio >= 1.0
    ):
        raise ValueError(f"core_ratio must be a number >= 1, got {core_ratio!r}")
    cutoff = threshold if mask_threshold is None else mask_threshold
    if core_ratio != 1.0 and cutoff < 0:
        raise ValueError(
            f"core_ratio {core_ratio!r} needs a cutoff >= 0, got {cutoff!r}: on a negative "
            "mask_threshold the ratio would loosen it"
        )
    self.threshold = float(threshold)
    self.topk_frac = float(topk_frac)
    self.mode = str(mode)
    self.mask_threshold = None if mask_threshold is None else float(mask_threshold)
    self.log_scores = bool(log_scores)
    self.smooth_k = int(smooth_k)
    self.core_ratio = float(core_ratio)
    self._recent: list[float] = []  # rolling frame scores for smoothing (runtime only)
    super().__init__(
        threshold=self.threshold,
        topk_frac=self.topk_frac,
        mode=self.mode,
        mask_threshold=self.mask_threshold,
        log_scores=self.log_scores,
        smooth_k=self.smooth_k,
        core_ratio=self.core_ratio,
        **kwargs,
    )
```

##### reset

```python
reset()
```

Forget the rolling frame scores of `smooth_k` (e.g. a new recording).

Source code in `cuvis_ai/node/deciders/frame_score_gate.py`

```python
def reset(self) -> None:
    """Forget the rolling frame scores of ``smooth_k`` (e.g. a new recording)."""
    self._recent.clear()
```

##### forward

```python
forward(scores, alarm_scores=None, **_)
```

Gate the display map by the per-frame top-k score of the alarm map.

Source code in `cuvis_ai/node/deciders/frame_score_gate.py`

```python
def forward(
    self, scores: Tensor, alarm_scores: Tensor | None = None, **_: Any
) -> dict[str, Tensor]:
    """Gate the display map by the per-frame top-k score of the alarm map."""
    if alarm_scores is not None and alarm_scores.shape[0] != scores.shape[0]:
        raise RuntimeError(
            f"alarm_scores batch {alarm_scores.shape[0]} != scores batch {scores.shape[0]}"
        )
    src = scores if alarm_scores is None else alarm_scores
    frame = topk_mean(src, self.topk_frac)  # [B] raw per-frame score

    if self.smooth_k > 1:
        if scores.shape[0] != 1:
            raise RuntimeError(
                f"smooth_k={self.smooth_k} needs one frame per forward, got a batch of "
                f"{scores.shape[0]}"
            )
        smoothed = []
        for f in frame.tolist():
            self._recent.append(float(f))
            del self._recent[: -self.smooth_k]  # keep only the last smooth_k
            ordered = sorted(self._recent)
            smoothed.append(ordered[len(ordered) // 2])  # median
        gate_score = torch.tensor(smoothed, dtype=frame.dtype, device=frame.device)
    else:
        gate_score = frame

    passed = gate_score > self.threshold  # [B] bool
    gate = passed.reshape(scores.shape[0], *([1] * (scores.ndim - 1)))
    thr = self.threshold if self.mask_threshold is None else self.mask_threshold
    hot = scores > thr  # [B, H, W, C] bool
    base = hot.to(scores.dtype) if self.mode == "mask" else scores

    if self.log_scores:
        name = getattr(self, "name", None) or type(self).__name__
        # the display map's highest pixel: what mask_threshold cuts
        peak = scores.detach().reshape(scores.shape[0], -1).amax(dim=1)
        for i in range(frame.shape[0]):
            extra = f" smoothed={float(gate_score[i]):.4f}" if self.smooth_k > 1 else ""
            logger.info(
                f"[{name}] frame_score={float(frame[i]):.4f}{extra} "
                f"threshold={self.threshold:.4f} passed={int(passed[i])} "
                f"pmax={float(peak[i]):.4f}"
            )

    decisions = hot & gate
    core = decisions if self.core_ratio == 1.0 else (scores > self.core_ratio * thr) & gate
    return {
        "scores": base * gate.to(scores.dtype),
        "frame_score": frame.to(torch.float32),
        "passed": passed.to(torch.int32),
        "decisions": decisions,
        "core": core,
    }
```

`GNDVISelector`transformcuvis_ai.node.channel_selectorGreen Normalized Difference Vegetation Index renderer.dim-redhsinumpyonnxpre

#### GNDVISelector

```python
GNDVISelector(
    nir_nm=800.0,
    green_nm=550.0,
    colormap_min=-1.0,
    colormap_max=1.0,
    eps=1e-06,
    **kwargs,
)
```

Bases: `_ColormappedNormalizedDifferenceSelector`

Green Normalized Difference Vegetation Index renderer.

Computes `(CUBE(nir_nm) - CUBE(green_nm)) / (CUBE(nir_nm) + CUBE(green_nm))`. Bands are resolved by nearest available sensor wavelength. The raw index map is returned via `index_image` and `rgb_image` carries an HSV colour-mapped render.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    nir_nm: float = 800.0,
    green_nm: float = 550.0,
    colormap_min: float = -1.0,
    colormap_max: float = 1.0,
    eps: float = 1.0e-6,
    **kwargs: Any,
) -> None:
    self._pop_legacy_operand_names(
        kwargs, primary=("nir_nm", nir_nm), secondary=("green_nm", green_nm)
    )
    super().__init__(
        primary_nm=nir_nm,
        secondary_nm=green_nm,
        colormap_min=colormap_min,
        colormap_max=colormap_max,
        eps=eps,
        nir_nm=float(nir_nm),
        green_nm=float(green_nm),
        **kwargs,
    )
    self.nir_nm = float(nir_nm)
    self.green_nm = float(green_nm)
```

##### index_name

```python
index_name
```

Canonical GNDVI strategy name.

##### primary_label

```python
primary_label
```

GNDVI primary operand label.

##### secondary_label

```python
secondary_label
```

GNDVI secondary operand label.

`GridStitcher`transformcuvis_ai.node.tilingReassemble per-tile grids produced in ImageTiler order into one grid per image.batcheddiffembposttorch

#### GridStitcher

```python
GridStitcher(tiles=2, **kwargs)
```

Bases: `Node`

Reassemble per-tile grids produced in ImageTiler order into one grid per image.

Create a stitcher; `tiles` = T, as on the ImageTiler that produced the tiles.

Source code in `cuvis_ai/node/tiling.py`

```python
def __init__(self, tiles: int = 2, **kwargs: Any) -> None:
    """Create a stitcher; ``tiles`` = T, as on the ImageTiler that produced the tiles."""
    tiles = _check_tiles(type(self).__name__, tiles)
    super().__init__(tiles=tiles, **kwargs)
    self.tiles = tiles
```

##### forward

```python
forward(tiles, **_)
```

Stitch [B * T * T, g_h, g_w, D] tile grids into [B, T * g_h, T * g_w, D].

Source code in `cuvis_ai/node/tiling.py`

```python
def forward(self, tiles: Tensor, **_: Any) -> dict[str, Tensor]:
    """Stitch [B * T * T, g_h, g_w, D] tile grids into [B, T * g_h, T * g_w, D]."""
    n, gh, gw, d = tiles.shape
    t = self.tiles
    if n % (t * t):
        raise ValueError(f"GridStitcher: {n} tiles is not a whole number of {t} x {t} images.")
    b = n // (t * t)
    x = tiles.reshape(b, t, t, gh, gw, d).permute(0, 1, 3, 2, 4, 5)
    return {"grid": x.reshape(b, t * gh, t * gw, d)}
```

`GridSubsample`transformcuvis_ai.node.spatialKeep every `stride`-th pixel of a cube in both spatial axes: `cube[:, ::s, ::s, :]`.hsionnxpretorch

#### GridSubsample

```python
GridSubsample(stride=4, **kwargs)
```

Bases: `Node`

Keep every `stride`-th pixel of a cube in both spatial axes: `cube[:, ::s, ::s, :]`.

Create a subsampler.

Parameters:

| Name     | Type                                                                               | Description | Default |
| -------- | ---------------------------------------------------------------------------------- | ----------- | ------- |
| `stride` | ``` keep every ``stride``-th row and column (>= 1; 1 passes the cube through). ``` |             | `4`     |

Source code in `cuvis_ai/node/spatial.py`

```python
def __init__(self, stride: int = 4, **kwargs: Any) -> None:
    """Create a subsampler.

    Parameters
    ----------
    stride : keep every ``stride``-th row and column (>= 1; 1 passes the cube through).
    """
    if isinstance(stride, bool) or int(stride) != stride or int(stride) < 1:
        raise ValueError(f"GridSubsample: stride must be an integer >= 1, got {stride!r}.")
    self.stride = int(stride)
    super().__init__(stride=self.stride, **kwargs)
```

##### forward

```python
forward(cube, **_)
```

Return the stride grid of the cube.

Source code in `cuvis_ai/node/spatial.py`

```python
def forward(self, cube: Tensor, **_: Any) -> dict[str, Tensor]:
    """Return the stride grid of the cube."""
    return {"cube": subsample_hw(cube, self.stride)}
```

`HighContrastSelector`transformcuvis_ai.node.channel_selectorData-driven band selection using spatial variance + Laplacian energy.dim-redhsinumpypre

#### HighContrastSelector

```python
HighContrastSelector(
    windows=((440, 500), (500, 580), (610, 700)),
    alpha=0.1,
    **kwargs,
)
```

Bases: `ChannelSelectorBase`

Data-driven band selection using spatial variance + Laplacian energy.

For each wavelength window, selects the band with the highest score based on: score = variance + alpha * Laplacian_energy

This produces "high contrast" images that may work better for visual anomaly detection.

Parameters:

| Name       | Type                            | Description                                                                                                                                     | Default                                |
| ---------- | ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| `windows`  | `Sequence[tuple[float, float]]` | Wavelength windows for Blue, Green, Red channels. Default: ((440, 500), (500, 580), (610, 700)) for visible spectrum.                           | `((440, 500), (500, 580), (610, 700))` |
| `alpha`    | `float`                         | Weight for Laplacian energy term. Default: 0.1                                                                                                  | `0.1`                                  |
| `**kwargs` | `Any`                           | ChannelSelectorBase settings (norm_mode, apply_gamma, ...); normalize_output=False returns the three selected bands without rescaling or gamma. | `{}`                                   |

Notes

Does not export with the dynamo exporter: `_select_indices` picks the band per window from the batch's own pixel values (variance, Laplacian energy) with numpy and scipy, round-tripping through `cube[0].cpu().numpy()`. Unlike the other selectors' band lookup, the choice is content-dependent, not a function of `wavelengths` alone, so caching a traced lookup from one eager call (as :class:`CIETristimulusRGBSelector` does for its wavelength-dependent weights) would freeze the band choice to whatever the priming frame happened to select. No `NodeTag.ONNX`.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    windows: Sequence[tuple[float, float]] = ((440, 500), (500, 580), (610, 700)),
    alpha: float = 0.1,
    **kwargs,
) -> None:
    super().__init__(windows=windows, alpha=alpha, **kwargs)
    self.windows = list(windows)
    self.alpha = alpha
```

##### forward

```python
forward(cube, wavelengths, context=None, **_)
```

Select high-contrast bands and compose RGB image.

Parameters:

| Name          | Type     | Description                      | Default    |
| ------------- | -------- | -------------------------------- | ---------- |
| `cube`        | `Tensor` | Hyperspectral cube [B, H, W, C]. | *required* |
| `wavelengths` | `Tensor` | Wavelength array [C].            | *required* |

Returns:

| Type             | Description                                       |
| ---------------- | ------------------------------------------------- |
| `dict[str, Any]` | Dictionary with "rgb_image" and "band_info" keys. |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def forward(
    self,
    cube: torch.Tensor,
    wavelengths: Any,
    context: Context | None = None,  # noqa: ARG002
    **_: Any,
) -> dict[str, Any]:
    """Select high-contrast bands and compose RGB image.

    Parameters
    ----------
    cube : torch.Tensor
        Hyperspectral cube [B, H, W, C].
    wavelengths : torch.Tensor
        Wavelength array [C].

    Returns
    -------
    dict[str, Any]
        Dictionary with "rgb_image" and "band_info" keys.
    """
    wavelengths_np = np.asarray(wavelengths, dtype=np.float32)
    selected_indices = self._select_indices(cube, wavelengths_np)
    rgb = self._compose_rgb(cube, selected_indices)

    band_info = {
        "strategy": "high_contrast",
        "band_indices": selected_indices,
        "band_wavelengths_nm": [float(wavelengths_np[i]) for i in selected_indices],
        "windows_nm": [[float(s), float(e)] for s, e in self.windows],
        "alpha": self.alpha,
        "normalized_output": self.normalize_output,
    }

    return {"rgb_image": rgb, "band_info": band_info}
```

`IdentityNormalizer`transformcuvis_ai.node.normalizationNo-op normalizer; preserves incoming scores.normnumpyonnxpre

#### IdentityNormalizer

```python
IdentityNormalizer(**kwargs)
```

Bases: `_NormalizerBase`

No-op normalizer; preserves incoming scores.

Source code in `cuvis_ai/node/normalization.py`

```python
def __init__(self, **kwargs) -> None:
    super().__init__(**kwargs)
```

`ImageConcatenator`transformcuvis_ai.node.compositingConcatenate several RGB frames into one side-by-side or stacked strip.imgonnxrgb

#### ImageConcatenator

```python
ImageConcatenator(
    axis="horizontal",
    gap=0,
    bg_color=(1.0, 1.0, 1.0),
    align="center",
    **kwargs,
)
```

Bases: `Node`

Concatenate several RGB frames into one side-by-side or stacked strip.

A fan-in node: connect any number of `rgb_image` sources to the single `images` port and they are concatenated in **connection order** (the order the edges were added with `pipeline.connect`). Frames may differ on the cross axis (height for a horizontal strip, width for a vertical one); each is padded to the common size with `bg_color` and aligned per `align`. An optional `gap` inserts a `bg_color` separator between frames. The whole batch is concatenated together, so every source must share the same batch size.

Parameters:

| Name       | Type                         | Description                                                                                                                           | Default           |
| ---------- | ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- | ----------------- |
| `axis`     | `str`                        | "horizontal" places frames left-to-right (pads heights); "vertical" stacks them top-to-bottom (pads widths). Default "horizontal".    | `'horizontal'`    |
| `gap`      | `int`                        | Width (horizontal) or height (vertical) in pixels of a bg_color separator inserted between adjacent frames. 0 disables it. Default 0. | `0`               |
| `bg_color` | `tuple[float, float, float]` | RGB in [0, 1] used for padding and gaps. Default white (1, 1, 1).                                                                     | `(1.0, 1.0, 1.0)` |
| `align`    | `str`                        | Cross-axis placement of a smaller frame: "start" (top / left), "center", or "end" (bottom / right). Default "center".                 | `'center'`        |

Source code in `cuvis_ai/node/compositing.py`

```python
def __init__(
    self,
    axis: str = "horizontal",
    gap: int = 0,
    bg_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    align: str = "center",
    **kwargs: Any,
) -> None:
    if axis not in _AXES:
        raise ValueError(f"axis must be one of {_AXES}, got {axis!r}")
    if gap < 0:
        raise ValueError("gap must be >= 0")
    if len(bg_color) != 3:
        raise ValueError("bg_color must have 3 channels")
    if align not in _ALIGNS:
        raise ValueError(f"align must be one of {_ALIGNS}, got {align!r}")

    self.axis = axis
    self.gap = int(gap)
    self.bg_color = tuple(float(c) for c in bg_color)
    self.align = align

    super().__init__(
        axis=self.axis,
        gap=self.gap,
        bg_color=self.bg_color,
        align=self.align,
        **kwargs,
    )
```

`ImageTiler`transformcuvis_ai.node.tilingSplit every image of a batch into a T x T grid of equal tiles stacked along the batch.batcheddiffimgonnxpretorch

#### ImageTiler

```python
ImageTiler(tiles=2, **kwargs)
```

Bases: `Node`

Split every image of a batch into a T x T grid of equal tiles stacked along the batch.

Create a tiler; `tiles` = T, the number of tiles per image side (T x T tiles).

Source code in `cuvis_ai/node/tiling.py`

```python
def __init__(self, tiles: int = 2, **kwargs: Any) -> None:
    """Create a tiler; ``tiles`` = T, the number of tiles per image side (T x T tiles)."""
    tiles = _check_tiles(type(self).__name__, tiles)
    super().__init__(tiles=tiles, **kwargs)
    self.tiles = tiles
```

##### forward

```python
forward(image, **_)
```

Cut `image` [B, H, W, C] into [B * T * T, H / T, W / T, C] tiles.

Source code in `cuvis_ai/node/tiling.py`

```python
def forward(self, image: Tensor, **_: Any) -> dict[str, Tensor]:
    """Cut ``image`` [B, H, W, C] into [B * T * T, H / T, W / T, C] tiles."""
    b, h, w, c = image.shape
    t = self.tiles
    if h % t or w % t:
        raise ValueError(
            f"ImageTiler: a {h} x {w} frame does not split into {t} x {t} equal tiles; "
            "crop or pad it first."
        )
    x = image.reshape(b, t, h // t, t, w // t, c).permute(0, 1, 3, 2, 4, 5)
    return {"tiles": x.reshape(b * t * t, h // t, w // t, c)}
```

`InsetComposer`transformcuvis_ai.node.compositingPaste a fixed-size inset frame into a corner of a larger base frame.imgnumpypre

#### InsetComposer

```python
InsetComposer(
    corner="top-right",
    margin_px=16,
    border_px=2,
    border_color=(1.0, 1.0, 1.0),
    **kwargs,
)
```

Bases: `Node`

Paste a fixed-size inset frame into a corner of a larger base frame.

Picture-in-picture compositor. The inset is expected to already be at its final pixel size (e.g. produced by :class:`ROIZoomNode`); this node only places it onto the base, optionally with a coloured border. When `valid == 0` for a frame the base passes through untouched, so the inset never lies about a stale ROI.

Parameters:

| Name           | Type                         | Description                                                                         | Default           |
| -------------- | ---------------------------- | ----------------------------------------------------------------------------------- | ----------------- |
| `corner`       | `str`                        | One of "top-left", "top-right", "bottom-left", "bottom-right". Default "top-right". | `'top-right'`     |
| `margin_px`    | `int`                        | Distance in pixels between the inset and the closest base edges. Default 16.        | `16`              |
| `border_px`    | `int`                        | Border thickness in pixels. 0 disables the border. Default 2.                       | `2`               |
| `border_color` | `tuple[float, float, float]` | Border RGB in [0, 1]. Default white (1, 1, 1).                                      | `(1.0, 1.0, 1.0)` |

Source code in `cuvis_ai/node/compositing.py`

```python
def __init__(
    self,
    corner: str = "top-right",
    margin_px: int = 16,
    border_px: int = 2,
    border_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    **kwargs: Any,
) -> None:
    if corner not in _CORNERS:
        raise ValueError(f"corner must be one of {_CORNERS}, got {corner!r}")
    if margin_px < 0:
        raise ValueError("margin_px must be >= 0")
    if border_px < 0:
        raise ValueError("border_px must be >= 0")
    if len(border_color) != 3:
        raise ValueError("border_color must have 3 channels")

    self.corner = corner
    self.margin_px = int(margin_px)
    self.border_px = int(border_px)
    self.border_color = tuple(float(c) for c in border_color)

    super().__init__(
        corner=self.corner,
        margin_px=self.margin_px,
        border_px=self.border_px,
        border_color=self.border_color,
        **kwargs,
    )
```

`IntensityThresholdSegmenter`transformcuvis_ai.node.segmentation.intensitySegment foreground by thresholding a per-pixel reduced intensity.hsimaskposttorch

#### IntensityThresholdSegmenter

```python
IntensityThresholdSegmenter(
    low=0.0,
    high=1.0,
    reduction="mean",
    band_index=0,
    **kwargs,
)
```

Bases: `Node`

Segment foreground by thresholding a per-pixel reduced intensity.

The cube is collapsed over its channel axis to a single per-pixel intensity using the chosen `reduction`, then pixels whose intensity lies inside the closed interval `[low, high]` are marked as foreground (`1`); all other pixels are background (`0`).

Parameters:

| Name         | Type    | Description                                                                                                                                                        | Default  |
| ------------ | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------- |
| `low`        | `float` | Inclusive lower bound of the foreground intensity interval. Default: 0.0.                                                                                          | `0.0`    |
| `high`       | `float` | Inclusive upper bound of the foreground intensity interval. Default: 1.0.                                                                                          | `1.0`    |
| `reduction`  | `str`   | How to collapse the channel axis to a scalar intensity. One of "mean" (channel mean), "max" (channel max), or "band" (single band at band_index). Default: "mean". | `'mean'` |
| `band_index` | `int`   | Channel index used when reduction == "band". Default: 0.                                                                                                           | `0`      |

Examples:

```pycon
>>> seg = IntensityThresholdSegmenter(low=0.2, high=0.8, reduction="mean")
>>> cube = torch.rand(2, 8, 8, 16)
>>> seg.forward(cube=cube)["mask"].shape
torch.Size([2, 8, 8])
```

Source code in `cuvis_ai/node/segmentation/intensity.py`

```python
def __init__(
    self,
    low: float = 0.0,
    high: float = 1.0,
    reduction: str = "mean",
    band_index: int = 0,
    **kwargs: Any,
) -> None:
    if reduction not in self._VALID_REDUCTIONS:
        raise ValueError(
            f"reduction must be one of {self._VALID_REDUCTIONS}, got {reduction!r}"
        )
    if float(low) > float(high):
        raise ValueError(f"low must be <= high, got low={low}, high={high}")
    self.low = float(low)
    self.high = float(high)
    self.reduction = reduction
    self.band_index = int(band_index)
    super().__init__(
        low=self.low,
        high=self.high,
        reduction=self.reduction,
        band_index=self.band_index,
        **kwargs,
    )
```

##### forward

```python
forward(cube, **_)
```

Reduce the cube over channels and threshold it into a foreground mask.

Parameters:

| Name   | Type     | Description                            | Default    |
| ------ | -------- | -------------------------------------- | ---------- |
| `cube` | `Tensor` | Input hyperspectral cube [B, H, W, C]. | *required* |

Returns:

| Type                | Description                                            |
| ------------------- | ------------------------------------------------------ |
| `dict[str, Tensor]` | {"mask": Tensor [B, H, W]} of int32 foreground labels. |

Source code in `cuvis_ai/node/segmentation/intensity.py`

```python
@torch.no_grad()
def forward(self, cube: Tensor, **_: Any) -> dict[str, Tensor]:
    """Reduce the cube over channels and threshold it into a foreground mask.

    Parameters
    ----------
    cube : Tensor
        Input hyperspectral cube ``[B, H, W, C]``.

    Returns
    -------
    dict[str, Tensor]
        ``{"mask": Tensor [B, H, W]}`` of int32 foreground labels.
    """
    if self.reduction == "mean":
        intensity = cube.mean(dim=-1)
    elif self.reduction == "max":
        intensity = cube.amax(dim=-1)
    else:  # "band"
        intensity = cube[..., self.band_index]

    mask = ((intensity >= self.low) & (intensity <= self.high)).to(torch.int32)
    return {"mask": mask}
```

`InverseFrequencyClassWeights`cuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")transformcuvis_ai_inspecscrap.node.lossesEntry node that fits inverse-frequency class weights from the training-label distribution.classtorchtrain

Entry node that fits inverse-frequency class weights from the training-label distribution.

Inputs

| Port               | Dtype   | Shape  | Description                                                     |
| ------------------ | ------- | ------ | --------------------------------------------------------------- |
| `targets` optional | `int64` | `[-1]` | Integer class targets [N] from the batch (ignore_index dropped) |

Outputs

| Port            | Dtype     | Shape  | Description                                                      |
| --------------- | --------- | ------ | ---------------------------------------------------------------- |
| `class_weights` | `float32` | `[-1]` | Inverse-frequency class weights [num_classes], fitted in Phase 1 |

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`LabelOffset`transformcuvis_ai.node.mask_opsAdd a constant offset to every label in an integer label map.classmaskonnxseg

#### LabelOffset

```python
LabelOffset(offset=1, **kwargs)
```

Bases: `Node`

Add a constant offset to every label in an integer label map.

Mainly used to lift a 0-based dense label map (e.g. a `KMeansClusterer` / `GaussianMixtureClusterer` `class_mask`, where cluster ids run `0..k-1`) to 1-based ids before :class:`MajorityVoteByBlob`, which treats `0` as background in both its vote and its output. Without the shift a cluster-`0` region would be dropped as background and collide with the unassigned label.

Parameters:

| Name     | Type  | Description                            | Default |
| -------- | ----- | -------------------------------------- | ------- |
| `offset` | `int` | Value added to every label. Default 1. | `1`     |

Source code in `cuvis_ai/node/mask_ops.py`

```python
def __init__(self, offset: int = 1, **kwargs: Any) -> None:
    self.offset = int(offset)
    super().__init__(offset=self.offset, **kwargs)
```

##### forward

```python
forward(class_map, **_)
```

Return the label map with `offset` added to every element.

Source code in `cuvis_ai/node/mask_ops.py`

```python
@torch.no_grad()
def forward(self, class_map: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    """Return the label map with `offset` added to every element."""
    return {"class_map": class_map.to(torch.int32) + self.offset}
```

`LabelOverlay`transformcuvis_ai.node.compositingAlpha-blend a colourised label map onto an RGB image on its foreground pixels.imgonnxrgb

#### LabelOverlay

```python
LabelOverlay(
    alpha=0.55, background_color=(0.0, 0.0, 0.0), **kwargs
)
```

Bases: `Node`

Alpha-blend a colourised label map onto an RGB image on its foreground pixels.

A pixel is "foreground" when its `label_rgb` differs from `background_color`; background pixels keep the original RGB. Returns a single blended frame, so several overlays can be montaged column-by-column.

Parameters:

| Name               | Type                         | Description                                                                   | Default           |
| ------------------ | ---------------------------- | ----------------------------------------------------------------------------- | ----------------- |
| `alpha`            | `float`                      | Blend factor for the label colour over the base image (default 0.55).         | `0.55`            |
| `background_color` | `tuple[float, float, float]` | Label-map background colour in [0, 1]; pixels equal to it are left unblended. | `(0.0, 0.0, 0.0)` |

Source code in `cuvis_ai/node/compositing.py`

```python
def __init__(
    self,
    alpha: float = 0.55,
    background_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
    **kwargs: Any,
) -> None:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1]; got {alpha}")
    if len(background_color) != 3:
        raise ValueError("background_color must have 3 channels")
    self.alpha = float(alpha)
    self.background_color = tuple(float(c) for c in background_color)
    super().__init__(alpha=self.alpha, background_color=self.background_color, **kwargs)
```

##### forward

```python
forward(rgb_image, label_rgb, **_)
```

Blend `label_rgb` onto `rgb_image` where the label is non-background.

Source code in `cuvis_ai/node/compositing.py`

```python
@torch.no_grad()
def forward(
    self, rgb_image: torch.Tensor, label_rgb: torch.Tensor, **_: Any
) -> dict[str, torch.Tensor]:
    """Blend ``label_rgb`` onto ``rgb_image`` where the label is non-background."""
    if not torch.is_floating_point(label_rgb):
        label_rgb = label_rgb.to(torch.float32) / 255.0
    label_rgb = label_rgb.to(device=rgb_image.device, dtype=rgb_image.dtype)
    if rgb_image.shape != label_rgb.shape:
        raise ValueError(
            f"rgb_image {tuple(rgb_image.shape)} != label_rgb {tuple(label_rgb.shape)}"
        )
    bg = torch.tensor(self.background_color, device=rgb_image.device, dtype=rgb_image.dtype)
    fg_mask = (label_rgb - bg).abs().sum(dim=-1, keepdim=True) > 1e-6
    blend_weight = self.alpha * fg_mask.to(rgb_image.dtype)
    frame = (1.0 - blend_weight) * rgb_image + blend_weight * label_rgb
    return {"frame": frame.clamp(0.0, 1.0)}
```

`LegendStrip`transformcuvis_ai.node.compositingAppend a horizontal class-colour legend strip below the input frame.imgonnxrgb

#### LegendStrip

```python
LegendStrip(
    entries,
    n_columns=6,
    tile_height_px=22,
    swatch_width_px=28,
    text_padding_px=6,
    background_color=(0.08, 0.08, 0.08),
    text_color=(240, 240, 240),
    dim_text_color=(110, 110, 110),
    font_size=12,
    **kwargs,
)
```

Bases: `Node`

Append a horizontal class-colour legend strip below the input frame.

Each `(label, rgb)` entry renders as a swatch plus its text label, wrapped over `n_columns`. When the optional `label_rgb` mask is connected, the legend appends a connected-component instance count `(N)` per class for the current frame and dims rows whose count is zero. The legend is built from an explicit `entries` list of `(label, rgb)` rows.

Parameters:

| Name               | Type                                     | Description                                                                                                     | Default              |
| ------------------ | ---------------------------------------- | --------------------------------------------------------------------------------------------------------------- | -------------------- |
| `entries`          | `list[tuple[str, tuple[int, int, int]]]` | Ordered (label, (r, g, b)) legend rows; colours in 0-255.                                                       | *required*           |
| `n_columns`        | `int`                                    | Number of legend columns before wrapping to a new row (default 6).                                              | `6`                  |
| `tile_height_px`   | `int`                                    | Legend layout dimensions in pixels.                                                                             | `22`                 |
| `swatch_width_px`  | `int`                                    | Legend layout dimensions in pixels.                                                                             | `22`                 |
| `text_padding_px`  | `int`                                    | Legend layout dimensions in pixels.                                                                             | `22`                 |
| `font_size`        | `int`                                    | Legend layout dimensions in pixels.                                                                             | `22`                 |
| `background_color` | `tuple[float, ...]`                      | Strip background colour in [0, 1], RGB; an alpha channel is taken and ignored, since the strip is drawn opaque. | `(0.08, 0.08, 0.08)` |
| `text_color`       | `tuple[int, ...]`                        | Text colour for present / zero-count rows, in 0-255, RGB; an alpha channel is taken and ignored.                | `(240, 240, 240)`    |
| `dim_text_color`   | `tuple[int, ...]`                        | Text colour for present / zero-count rows, in 0-255, RGB; an alpha channel is taken and ignored.                | `(240, 240, 240)`    |

Source code in `cuvis_ai/node/compositing.py`

```python
def __init__(
    self,
    entries: list[tuple[str, tuple[int, int, int]]],
    n_columns: int = 6,
    tile_height_px: int = 22,
    swatch_width_px: int = 28,
    text_padding_px: int = 6,
    background_color: tuple[float, ...] = (0.08, 0.08, 0.08),
    text_color: tuple[int, ...] = (240, 240, 240),
    dim_text_color: tuple[int, ...] = (110, 110, 110),
    font_size: int = 12,
    **kwargs: Any,
) -> None:
    # Read once: the check below and the stored rows would otherwise each use up an
    # iterator. Text, a mapping and a set have items but no rows, None and a number
    # have none; each is refused below by name.
    if isinstance(entries, (str, bytes, Mapping, AbstractSet)):
        entries = []
    try:
        entries = list(entries)
    except TypeError:
        entries = []
    if not entries:
        raise ValueError("entries must be a non-empty list of (label, (r, g, b))")
    for i, row in enumerate(entries):
        require_length(f"entries[{i}]", row, 2)
    if int(n_columns) < 1:
        raise ValueError(f"n_columns must be >= 1; got {n_columns}")
    # The named font refuses a size below 1; the fallback font takes any size.
    if int(font_size) < 1:
        raise ValueError(f"font_size must be >= 1; got {font_size}")
    # The swatch is 4 pixels shorter than its tile, and PIL draws no box whose far
    # edge lies before its near one.
    if int(tile_height_px) < 4:
        raise ValueError(f"tile_height_px must be >= 4; got {tile_height_px}")
    if int(swatch_width_px) < 0:
        raise ValueError(f"swatch_width_px must be >= 0; got {swatch_width_px}")
    # PIL draws an RGB or an RGBA colour on the strip. The background is given in [0, 1]
    # and scaled to 0-255 when drawn; the text colours are given in 0-255.
    require_channels((3, 4), (0.0, 1.0), background_color=background_color)
    require_channels((3, 4), (0, 255), text_color=text_color, dim_text_color=dim_text_color)
    # A class colour is matched against the RGB label image, so it has three channels.
    require_channels(
        (3,), (0, 255), **{f"entries[{i}]": rgb for i, (_, rgb) in enumerate(entries)}
    )
    # float first: a channel may be a number written as text (`1e2`).
    self._entries = [(str(name), tuple(int(float(c)) for c in rgb)) for name, rgb in entries]
    self.n_columns = int(n_columns)
    self.tile_height_px = int(tile_height_px)
    self.swatch_width_px = int(swatch_width_px)
    self.text_padding_px = int(text_padding_px)
    self.background_color = tuple(float(c) for c in background_color)
    self.text_color = tuple(int(float(c)) for c in text_color)
    self.dim_text_color = tuple(int(float(c)) for c in dim_text_color)
    self.font_size = int(font_size)
    super().__init__(
        entries=[[name, list(rgb)] for name, rgb in self._entries],
        n_columns=self.n_columns,
        tile_height_px=self.tile_height_px,
        swatch_width_px=self.swatch_width_px,
        text_padding_px=self.text_padding_px,
        background_color=list(self.background_color),
        text_color=list(self.text_color),
        dim_text_color=list(self.dim_text_color),
        font_size=self.font_size,
        **kwargs,
    )
    try:
        self._font = ImageFont.truetype("arial.ttf", self.font_size)
    except OSError:
        self._font = ImageFont.load_default()
    n_rows = (len(self._entries) + self.n_columns - 1) // self.n_columns
    self._legend_h = n_rows * self.tile_height_px + 2 * self.text_padding_px
```

##### forward

```python
forward(frame, label_rgb=None, **_)
```

Append the legend strip below `frame`; optionally count instances per class.

Source code in `cuvis_ai/node/compositing.py`

```python
@torch.no_grad()
def forward(
    self, frame: torch.Tensor, label_rgb: torch.Tensor | None = None, **_: Any
) -> dict[str, torch.Tensor]:
    """Append the legend strip below ``frame``; optionally count instances per class."""
    b, _, w, _ = frame.shape
    counts: list[int] | None = None
    if label_rgb is not None:
        lab = label_rgb[0].detach().cpu()
        if torch.is_floating_point(lab):
            arr_u8 = (lab.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).numpy()
        else:
            arr_u8 = lab.to(torch.uint8).numpy()
        counts = [self._count_instances(arr_u8, color) for _, color in self._entries]
    strip = self._render_strip(w, counts).to(device=frame.device, dtype=frame.dtype)
    strip = strip.unsqueeze(0).expand(b, -1, -1, -1)
    return {"frame": torch.cat([frame, strip], dim=1).clamp(0.0, 1.0)}
```

`LegendStripNode`cuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")transformcuvis_ai_inspecscrap.node.legendAppend a horizontal class-colour legend strip below the input frame.vid

Append a horizontal class-colour legend strip below the input frame.

Inputs

| Port                 | Dtype     | Shape             | Description                                                                                                                      |
| -------------------- | --------- | ----------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `frame`              | `float32` | `[-1, -1, -1, 3]` | Input frame [B, H, W, 3] in [0, 1]                                                                                               |
| `label_rgb` optional | `any`     | `[-1, -1, -1, 3]` | Optional per-frame colorized label map [B, H, W, 3]; uint8 [0, 255] or float32 [0, 1], used to compute per-class instance counts |

Outputs

| Port    | Dtype     | Shape             | Description                                                      |
| ------- | --------- | ----------------- | ---------------------------------------------------------------- |
| `frame` | `float32` | `[-1, -1, -1, 3]` | Frame with legend strip appended [B, H+legend_h, W, 3] in [0, 1] |

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`Logarithm`transformcuvis_ai.node.pretreatments.logarithmElement-wise logarithm of the cube.hsipretorch

#### Logarithm

```python
Logarithm(mode='log10', negate=False, eps=1e-08, **kwargs)
```

Bases: `Node`

Element-wise logarithm of the cube.

Computes `log10(x)` (default) or `ln(x)` after clamping the input to a small positive floor so non-positive values do not produce `-inf` or `nan`. With `negate=True` the sign is flipped, yielding true absorbance `-log10(R)` from reflectance.

Parameters:

| Name     | Type    | Description                                                           | Default   |
| -------- | ------- | --------------------------------------------------------------------- | --------- |
| `mode`   | `str`   | "log10" (default) for base-10, or "ln" for the natural log.           | `'log10'` |
| `negate` | `bool`  | Negate the result so reflectance maps to absorbance (default: False). | `False`   |
| `eps`    | `float` | Lower clamp applied before the logarithm (default: 1e-8).             | `1e-08`   |

Source code in `cuvis_ai/node/pretreatments/logarithm.py`

```python
def __init__(
    self, mode: str = "log10", negate: bool = False, eps: float = 1e-8, **kwargs
) -> None:
    eps = require_eps(eps)
    self.mode = str(mode)
    if self.mode not in self._MODES:
        raise ValueError(f"mode must be one of {list(self._MODES)}, got {self.mode!r}")
    self.negate = bool(negate)
    self.eps = float(eps)
    super().__init__(mode=self.mode, negate=self.negate, eps=self.eps, **kwargs)
```

##### forward

```python
forward(cube, **_)
```

Apply the configured logarithm to the cube.

Parameters:

| Name   | Type     | Description                | Default    |
| ------ | -------- | -------------------------- | ---------- |
| `cube` | `Tensor` | Input cube in BHWC format. | *required* |

Returns:

| Type                | Description                                                 |
| ------------------- | ----------------------------------------------------------- |
| `dict[str, Tensor]` | {"cube": log_transformed} with the same shape as the input. |

Source code in `cuvis_ai/node/pretreatments/logarithm.py`

```python
def forward(self, cube: torch.Tensor, **_) -> dict[str, torch.Tensor]:
    """Apply the configured logarithm to the cube.

    Parameters
    ----------
    cube : torch.Tensor
        Input cube in BHWC format.

    Returns
    -------
    dict[str, torch.Tensor]
        ``{"cube": log_transformed}`` with the same shape as the input.
    """
    clamped = cube.clamp_min(self.eps)
    result = torch.log(clamped) if self.mode == "ln" else torch.log10(clamped)
    if self.negate:
        result = -result
    return {"cube": result}
```

`MCARISelector`transformcuvis_ai.node.channel_selectorModified Chlorophyll Absorption in Reflectance Index renderer.dim-redhsinumpyonnxpre

#### MCARISelector

```python
MCARISelector(
    green_nm=550.0,
    red_nm=670.0,
    red_edge_nm=700.0,
    colormap_min=-1.0,
    colormap_max=1.0,
    eps=1e-06,
    **kwargs,
)
```

Bases: `_VegetationIndexBase`

Modified Chlorophyll Absorption in Reflectance Index renderer.

Computes `((RE - Red) - 0.2 * (RE - Green)) * (RE / Red)` over bands resolved by nearest sensor wavelength, where `RE` is the red-edge band. The raw index map is returned via `index_image` and `rgb_image` carries an HSV colour-mapped render.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    green_nm: float = 550.0,
    red_nm: float = 670.0,
    red_edge_nm: float = 700.0,
    colormap_min: float = -1.0,
    colormap_max: float = 1.0,
    eps: float = 1.0e-6,
    **kwargs: Any,
) -> None:
    super().__init__(
        band_nm={"green": green_nm, "red": red_nm, "red_edge": red_edge_nm},
        colormap_min=colormap_min,
        colormap_max=colormap_max,
        eps=eps,
        green_nm=float(green_nm),
        red_nm=float(red_nm),
        red_edge_nm=float(red_edge_nm),
        **kwargs,
    )
    self.green_nm = float(green_nm)
    self.red_nm = float(red_nm)
    self.red_edge_nm = float(red_edge_nm)
```

##### index_name

```python
index_name
```

Canonical MCARI strategy name.

`MSAVISelector`transformcuvis_ai.node.channel_selectorModified Soil Adjusted Vegetation Index renderer.dim-redhsinumpyonnxpre

#### MSAVISelector

```python
MSAVISelector(
    red_nm=660.0,
    nir_nm=800.0,
    colormap_min=-1.0,
    colormap_max=1.0,
    eps=1e-06,
    **kwargs,
)
```

Bases: `_VegetationIndexBase`

Modified Soil Adjusted Vegetation Index renderer.

Computes `0.5 * (2*NIR + 1 - sqrt((2*NIR + 1)^2 - 8*(NIR - Red)))` over bands resolved by nearest sensor wavelength. The raw index map is returned via `index_image` and `rgb_image` carries an HSV colour-mapped render.

The additive `+1` constants are only meaningful for reflectance in [0, 1]; feed reflectance-calibrated cubes, not raw radiance/DN.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    red_nm: float = 660.0,
    nir_nm: float = 800.0,
    colormap_min: float = -1.0,
    colormap_max: float = 1.0,
    eps: float = 1.0e-6,
    **kwargs: Any,
) -> None:
    super().__init__(
        band_nm={"red": red_nm, "nir": nir_nm},
        colormap_min=colormap_min,
        colormap_max=colormap_max,
        eps=eps,
        red_nm=float(red_nm),
        nir_nm=float(nir_nm),
        **kwargs,
    )
    self.red_nm = float(red_nm)
    self.nir_nm = float(nir_nm)
```

##### index_name

```python
index_name
```

Canonical MSAVI strategy name.

`MajorityVoteByBlob`transformcuvis_ai.node.mask_opsAssign each blob the majority per-pixel label found inside it.classmaskseg

#### MajorityVoteByBlob

Bases: `Node`

Assign each blob the majority per-pixel label found inside it.

Per-pixel classifiers (e.g. a Spectral Angle Mapper) produce noisy labels when reference spectra are close together. Voting within each detected blob denoises that into a single robust label per object: for every blob id in `blob_mask` (1..N), the most frequent nonzero `identity_mask` value over that blob's pixels becomes the blob's label; blobs with no labelled pixels stay `0`, as does the background.

##### forward

```python
forward(identity_mask, blob_mask, **_)
```

Paint each blob with the majority label of its pixels.

Parameters:

| Name            | Type     | Description                                                      | Default    |
| --------------- | -------- | ---------------------------------------------------------------- | ---------- |
| `identity_mask` | `Tensor` | Per-pixel labels [1, H, W] (int32); 0 is unassigned.             | *required* |
| `blob_mask`     | `Tensor` | Blob label map [1, H, W] (int32); ids 1..N, 0 background.        | *required* |
| `**_`           | `Any`    | Additional unused keyword arguments (e.g. the pipeline context). | `{}`       |

Returns:

| Type                | Description                                                                              |
| ------------------- | ---------------------------------------------------------------------------------------- |
| `dict[str, Tensor]` | mask int32 [1, H, W] with each blob painted its majority label and background left at 0. |

Source code in `cuvis_ai/node/mask_ops.py`

```python
@torch.no_grad()
def forward(
    self, identity_mask: torch.Tensor, blob_mask: torch.Tensor, **_: Any
) -> dict[str, torch.Tensor]:
    """Paint each blob with the majority label of its pixels.

    Parameters
    ----------
    identity_mask : torch.Tensor
        Per-pixel labels ``[1, H, W]`` (int32); ``0`` is unassigned.
    blob_mask : torch.Tensor
        Blob label map ``[1, H, W]`` (int32); ids ``1..N``, ``0`` background.
    **_ : Any
        Additional unused keyword arguments (e.g. the pipeline ``context``).

    Returns
    -------
    dict[str, torch.Tensor]
        ``mask`` int32 ``[1, H, W]`` with each blob painted its majority
        label and background left at ``0``.
    """
    ident = identity_mask[0].to(torch.int64)
    blobs = blob_mask[0].to(torch.int64)
    out = torch.zeros_like(blobs, dtype=torch.int32)

    for blob_id in torch.unique(blobs).tolist():
        if blob_id == 0:
            continue
        region = blobs == blob_id
        votes = ident[region]
        votes = votes[votes > 0]
        if votes.numel() == 0:
            continue
        majority = int(torch.bincount(votes).argmax())
        out[region] = majority
    return {"mask": out.unsqueeze(0)}
```

`MaskBlobFilter`transformcuvis_ai.node.mask_opsKeep the blobs of a boolean mask that are large enough and lie on non-background material.hsimasknumpypost

#### MaskBlobFilter

```python
MaskBlobFilter(
    min_area=250,
    min_object_px=16,
    min_angle_deg=6.0,
    cell=4,
    median_stride=8,
    **kwargs,
)
```

Bases: `Node`

Keep the blobs of a boolean mask that are large enough and lie on non-background material.

Create a blob filter: MaskMinArea, SpectralObjectMask and MaskBlobGate in one pass.

Parameters:

| Name            | Type                                                                                    | Description                                                                 | Default |
| --------------- | --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- | ------- |
| `min_area`      | `smallest blob that is kept, in pixels (default 250; 0 or 1 keep every size).`          |                                                                             | `250`   |
| `min_object_px` | `pixels of the blob that must be objects (default 16; 0 skips the test).`               |                                                                             | `16`    |
| `min_angle_deg` | `spectral angle to the frame's median spectrum above which a pixel is an`               | object (default 6.0).                                                       | `6.0`   |
| `cell`          | `the blobs are labelled on cells of cell x cell pixels (default 4) and the object test` | reads each cell's first pixel (the stride-cell grid of SpectralObjectMask). | `4`     |
| `median_stride` | `grid step of the pixels whose per-band median is the background spectrum`              | (default 8).                                                                | `8`     |

Source code in `cuvis_ai/node/mask_ops.py`

```python
def __init__(
    self,
    min_area: int = 250,
    min_object_px: int = 16,
    min_angle_deg: float = 6.0,
    cell: int = 4,
    median_stride: int = 8,
    **kwargs: Any,
) -> None:
    """Create a blob filter: MaskMinArea, SpectralObjectMask and MaskBlobGate in one pass.

    Parameters
    ----------
    min_area : smallest blob that is kept, in pixels (default 250; 0 or 1 keep every size).
    min_object_px : pixels of the blob that must be objects (default 16; 0 skips the test).
    min_angle_deg : spectral angle to the frame's median spectrum above which a pixel is an
        object (default 6.0).
    cell : the blobs are labelled on cells of cell x cell pixels (default 4) and the object test
        reads each cell's first pixel (the stride-``cell`` grid of SpectralObjectMask).
    median_stride : grid step of the pixels whose per-band median is the background spectrum
        (default 8).
    """
    for name, val, lo in (
        ("min_area", min_area, 0),
        ("min_object_px", min_object_px, 0),
        ("cell", cell, 1),
        ("median_stride", median_stride, 1),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < lo:
            raise ValueError(f"MaskBlobFilter: {name} must be an integer >= {lo}, got {val!r}.")
    if (
        isinstance(min_angle_deg, bool)
        or not isinstance(min_angle_deg, (int, float))
        or not 0.0 <= float(min_angle_deg) <= 180.0
    ):
        raise ValueError(
            f"MaskBlobFilter: min_angle_deg must be in [0, 180], got {min_angle_deg!r}."
        )
    self.min_area = int(min_area)
    self.min_object_px = int(min_object_px)
    self.min_angle_deg = float(min_angle_deg)
    self.cell = int(cell)
    self.median_stride = int(median_stride)
    super().__init__(
        min_area=self.min_area,
        min_object_px=self.min_object_px,
        min_angle_deg=self.min_angle_deg,
        cell=self.cell,
        median_stride=self.median_stride,
        **kwargs,
    )
```

##### forward

```python
forward(decisions, cube=None, **_)
```

Return the blobs that pass the size test and, with a cube, the object test.

Source code in `cuvis_ai/node/mask_ops.py`

```python
def forward(self, decisions: Tensor, cube: Tensor | None = None, **_: Any) -> dict[str, Tensor]:
    """Return the blobs that pass the size test and, with a cube, the object test."""
    if decisions.numel() == 0 or not bool(decisions.any()):
        return {"decisions": decisions.clone()}
    counts = cell_sums(decisions.permute(0, 3, 1, 2).to(torch.float32), self.cell)
    small = torch.uint8 if self.cell * self.cell < 256 else torch.int32
    planes = [counts.to(small)]  # marked pixels per cell, [B, C, h, w]
    if cube is not None and self.min_object_px > 0:
        obj = self._object_cells(cube)
        planes.append((counts * obj[:, None]).to(small))  # marked object pixels per cell
    host = torch.stack(planes).cpu().numpy()  # the one copy to the host
    keep = np.zeros(host.shape[1:], bool)
    for i in range(keep.shape[0]):
        for c in range(keep.shape[1]):
            occ = host[0, i, c] > 0
            if not occ.any():
                continue
            tests = [(host[0, i, c], max(self.min_area, 1))]
            if len(planes) > 1:
                tests.append((host[1, i, c], self.min_object_px))
            keep[i, c] = keep_blobs(occ, tests)
    kk = torch.from_numpy(keep).to(device=decisions.device).permute(0, 2, 3, 1)
    return {"decisions": expand_cells(kk, decisions, self.cell)}
```

`MaskBlobGate`transformcuvis_ai.node.mask_opsKeep the blobs of a boolean mask that hold enough pixels of a second (gating) mask.masknumpypost

#### MaskBlobGate

```python
MaskBlobGate(min_px=16, cell=4, invert=False, **kwargs)
```

Bases: `Node`

Keep the blobs of a boolean mask that hold enough pixels of a second (gating) mask.

Create a blob gate.

Parameters:

| Name     | Type                                                                                       | Description                                                                                                                                                                                                                                          | Default |
| -------- | ------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `min_px` | ``` pixels of the gating mask a blob needs to stay (default 16; ``0`` keeps every ```      | blob). With a SpectralObjectMask as the gate, a blob on the empty background goes and a blob around an object (its halo included) stays.                                                                                                             | `16`    |
| `cell`   | ``` side of the cells the blobs are labelled on (default 4; ``1`` labels every pixel). ``` |                                                                                                                                                                                                                                                      | `4`     |
| `invert` | ``` keep the other blobs instead, those with fewer than ``min_px`` pixels of the ```       | gating mask (default False). With min_px=1, a mask before a cut as decisions and the mask after it as mask, these are the marks the cut removed entirely; fused with the cut mask (DecisionFusion("any")) the cut trims marks but never deletes one. | `False` |

Source code in `cuvis_ai/node/mask_ops.py`

```python
def __init__(
    self, min_px: int = 16, cell: int = 4, invert: bool = False, **kwargs: Any
) -> None:
    """Create a blob gate.

    Parameters
    ----------
    min_px : pixels of the gating mask a blob needs to stay (default 16; ``0`` keeps every
        blob). With a SpectralObjectMask as the gate, a blob on the empty background goes and a
        blob around an object (its halo included) stays.
    cell : side of the cells the blobs are labelled on (default 4; ``1`` labels every pixel).
    invert : keep the other blobs instead, those with fewer than ``min_px`` pixels of the
        gating mask (default False). With ``min_px=1``, a mask before a cut as ``decisions`` and
        the mask after it as ``mask``, these are the marks the cut removed entirely; fused with
        the cut mask (``DecisionFusion("any")``) the cut trims marks but never deletes one.
    """
    if isinstance(min_px, bool) or not isinstance(min_px, int) or min_px < 0:
        raise ValueError(f"MaskBlobGate: min_px must be an integer >= 0, got {min_px!r}.")
    if isinstance(cell, bool) or not isinstance(cell, int) or cell < 1:
        raise ValueError(f"MaskBlobGate: cell must be an integer >= 1, got {cell!r}.")
    if not isinstance(invert, bool):
        raise ValueError(f"MaskBlobGate: invert must be a bool, got {invert!r}.")
    self.min_px = int(min_px)
    self.cell = int(cell)
    self.invert = invert
    super().__init__(min_px=self.min_px, cell=self.cell, invert=self.invert, **kwargs)
```

##### forward

```python
forward(decisions, mask, **_)
```

Return the blobs of `decisions` that overlap `mask` by at least `min_px` pixels (with `invert`: by fewer).

Source code in `cuvis_ai/node/mask_ops.py`

```python
def forward(self, decisions: Tensor, mask: Tensor, **_: Any) -> dict[str, Tensor]:
    """Return the blobs of ``decisions`` that overlap ``mask`` by at least ``min_px`` pixels
    (with ``invert``: by fewer)."""
    gate = mask.any(dim=-1)
    if gate.shape != decisions.shape[:3]:
        raise ValueError(
            f"MaskBlobGate: mask is [B, H, W] = {tuple(gate.shape)}, decisions "
            f"{tuple(decisions.shape[:3])}."
        )
    if decisions.numel() == 0 or not bool(decisions.any()):
        return {"decisions": decisions.clone()}
    if self.min_px == 0:  # every blob passes
        return {"decisions": torch.zeros_like(decisions) if self.invert else decisions.clone()}
    x = decisions.permute(0, 3, 1, 2)
    w = (x & gate[:, None]).to(torch.float32)
    out = filter_blobs(x, w, float(self.min_px), self.cell)
    if self.invert:  # each set pixel's cell lies in one blob, kept or not
        out = x & ~out
    return {"decisions": out.permute(0, 2, 3, 1)}
```

`MaskComposite`transformcuvis_ai.node.mask_opsMerge N boolean masks [B, H, W, C] into one label map and one level map for display.maskonnxtorch

#### MaskComposite

```python
MaskComposite(labels=None, levels=None, **kwargs)
```

Bases: `Node`

Merge N boolean masks [B, H, W, C] into one label map and one level map for display.

Create a mask composite.

Parameters:

| Name     | Type          | Description                                                                                                                                                                                                                   | Default |
| -------- | ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `labels` | `list[int]`   | One positive integer label per inbound mask, in connection order (default [1, 2]). Where masks overlap the largest label wins, so give the mask that should stay visible on top (e.g. a defect on an object) the largest one. | `None`  |
| `levels` | `list[float]` | One non-negative level per inbound mask, in connection order (default [0.5, 1.0]); where masks overlap the largest level wins.                                                                                                | `None`  |

Source code in `cuvis_ai/node/mask_ops.py`

```python
def __init__(
    self, labels: list[int] | None = None, levels: list[float] | None = None, **kwargs: Any
) -> None:
    """Create a mask composite.

    Parameters
    ----------
    labels : list[int], optional
        One positive integer label per inbound mask, in connection order (default
        ``[1, 2]``). Where masks overlap the largest label wins, so give the mask that
        should stay visible on top (e.g. a defect on an object) the largest one.
    levels : list[float], optional
        One non-negative level per inbound mask, in connection order (default
        ``[0.5, 1.0]``); where masks overlap the largest level wins.
    """
    labels = [1, 2] if labels is None else list(labels)
    levels = [0.5, 1.0] if levels is None else list(levels)
    if not labels or len(labels) != len(levels):
        raise ValueError(
            "MaskComposite: labels and levels need one entry per mask, "
            f"got {labels!r} / {levels!r}."
        )
    if any(
        isinstance(x, bool) or not isinstance(x, int) or not 1 <= x <= _INT32_MAX
        for x in labels
    ):
        raise ValueError(
            f"MaskComposite: labels must be integers from 1 to {_INT32_MAX}, got {labels!r}."
        )
    if any(
        isinstance(x, bool)
        or not isinstance(x, (int, float))
        or not 0.0 <= float(x) < float("inf")
        for x in levels
    ):
        raise ValueError(f"MaskComposite: levels must be finite numbers >= 0, got {levels!r}.")
    self.labels = [int(x) for x in labels]
    self.levels = [float(x) for x in levels]
    super().__init__(labels=self.labels, levels=self.levels, **kwargs)
```

##### forward

```python
forward(decisions, **_)
```

Return the label map and the level map of the inbound masks.

Source code in `cuvis_ai/node/mask_ops.py`

```python
def forward(self, decisions: list[Tensor] | Tensor, **_: Any) -> dict[str, Tensor]:
    """Return the label map and the level map of the inbound masks."""
    masks = list(decisions) if isinstance(decisions, (list, tuple)) else [decisions]
    if len(masks) != len(self.labels):
        raise ValueError(
            f"MaskComposite: {len(masks)} masks connected, "
            f"{len(self.labels)} labels configured."
        )
    bhw = masks[0].shape[:3]
    for i, m in enumerate(masks[1:], start=1):
        if m.shape[:3] != bhw:
            raise ValueError(
                f"MaskComposite: mask {i} is [B, H, W] = {tuple(m.shape[:3])}, "
                f"expected {tuple(bhw)}."
            )
    stack = torch.stack([m.any(dim=-1) for m in masks], dim=0)  # [N, B, H, W]
    dev = stack.device
    labels = torch.tensor(self.labels, dtype=torch.int32, device=dev).view(-1, 1, 1, 1)
    levels = torch.tensor(self.levels, dtype=torch.float32, device=dev).view(-1, 1, 1, 1)
    label_map = (stack.to(torch.int32) * labels).amax(dim=0)
    level_map = (stack.to(torch.float32) * levels).amax(dim=0).unsqueeze(-1)
    return {"mask": label_map, "scores": level_map}
```

`MaskMinArea`transformcuvis_ai.node.mask_opsDrop the 8-connected blobs of a boolean mask [B, H, W, C] below `min_area` pixels.masknumpypost

#### MaskMinArea

```python
MaskMinArea(min_area=250, cell=4, **kwargs)
```

Bases: `Node`

Drop the 8-connected blobs of a boolean mask [B, H, W, C] below `min_area` pixels.

Create a minimum-area mask filter.

Parameters:

| Name       | Type                                                                                       | Description                                                                                                                                     | Default                      |
| ---------- | ------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| `min_area` | `smallest blob that is kept, in pixels (8-connected`                                       | keep every blob. Choose it below the smallest real object's blob (the object plus the score map's halo) and above the specks of the background. | ``` 250); ``0`` or ``1`` ``` |
| `cell`     | ``` side of the cells the blobs are labelled on (default 4; ``1`` labels every pixel). ``` |                                                                                                                                                 | `4`                          |

Source code in `cuvis_ai/node/mask_ops.py`

```python
def __init__(self, min_area: int = 250, cell: int = 4, **kwargs: Any) -> None:
    """Create a minimum-area mask filter.

    Parameters
    ----------
    min_area : smallest blob that is kept, in pixels (8-connected, default 250); ``0`` or ``1``
        keep every blob. Choose it below the smallest real object's blob (the object plus the
        score map's halo) and above the specks of the background.
    cell : side of the cells the blobs are labelled on (default 4; ``1`` labels every pixel).
    """
    if isinstance(min_area, bool) or not isinstance(min_area, int) or min_area < 0:
        raise ValueError(f"MaskMinArea: min_area must be an integer >= 0, got {min_area!r}.")
    if isinstance(cell, bool) or not isinstance(cell, int) or cell < 1:
        raise ValueError(f"MaskMinArea: cell must be an integer >= 1, got {cell!r}.")
    self.min_area = int(min_area)
    self.cell = int(cell)
    super().__init__(min_area=self.min_area, cell=self.cell, **kwargs)
```

##### forward

```python
forward(decisions, **_)
```

Return the mask without its blobs smaller than `min_area` pixels.

Source code in `cuvis_ai/node/mask_ops.py`

```python
def forward(self, decisions: Tensor, **_: Any) -> dict[str, Tensor]:
    """Return the mask without its blobs smaller than ``min_area`` pixels."""
    if self.min_area <= 1 or decisions.numel() == 0 or not bool(decisions.any()):
        return {"decisions": decisions.clone()}
    x = decisions.permute(0, 3, 1, 2)
    out = filter_blobs(x, None, float(self.min_area), self.cell)
    return {"decisions": out.permute(0, 2, 3, 1)}
```

`MaskPeakGate`transformcuvis_ai.node.mask_opsKeep the blobs of a mask whose peak score reaches a share of their reference blob's peak.masknumpypost

#### MaskPeakGate

```python
MaskPeakGate(ratio=0.8, cell=4, **kwargs)
```

Bases: `Node`

Keep the blobs of a mask whose peak score reaches a share of their reference blob's peak.

Create a peak gate.

Parameters:

| Name    | Type                                                                                       | Description                                                                                                                                                          | Default |
| ------- | ------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `ratio` | ``` share of the reference blob's peak a blob must reach to stay (default 0.8; ``0`` ```   | keeps every blob). After a cut of an anomaly mask to the objects, the piece holding the mark's peak stays and halo pieces on neighbouring objects, far below it, go. | `0.8`   |
| `cell`  | ``` side of the cells the blobs are labelled on (default 4; ``1`` labels every pixel). ``` |                                                                                                                                                                      | `4`     |

Source code in `cuvis_ai/node/mask_ops.py`

```python
def __init__(self, ratio: float = 0.8, cell: int = 4, **kwargs: Any) -> None:
    """Create a peak gate.

    Parameters
    ----------
    ratio : share of the reference blob's peak a blob must reach to stay (default 0.8; ``0``
        keeps every blob). After a cut of an anomaly mask to the objects, the piece holding the
        mark's peak stays and halo pieces on neighbouring objects, far below it, go.
    cell : side of the cells the blobs are labelled on (default 4; ``1`` labels every pixel).
    """
    if (
        isinstance(ratio, bool)
        or not isinstance(ratio, (int, float))
        or not 0.0 <= ratio <= 1.0
    ):
        raise ValueError(f"MaskPeakGate: ratio must be in [0, 1], got {ratio!r}.")
    if isinstance(cell, bool) or not isinstance(cell, int) or cell < 1:
        raise ValueError(f"MaskPeakGate: cell must be an integer >= 1, got {cell!r}.")
    self.ratio = float(ratio)
    self.cell = int(cell)
    super().__init__(ratio=self.ratio, cell=self.cell, **kwargs)
```

##### forward

```python
forward(decisions, reference, scores, **_)
```

Return the blobs of `decisions` whose peak reaches `ratio` x their reference peak.

Source code in `cuvis_ai/node/mask_ops.py`

```python
def forward(
    self, decisions: Tensor, reference: Tensor, scores: Tensor, **_: Any
) -> dict[str, Tensor]:
    """Return the blobs of ``decisions`` whose peak reaches ``ratio`` x their reference peak."""
    ref = reference.any(dim=-1)
    if ref.shape != decisions.shape[:3] or tuple(scores.shape[:3]) != tuple(
        decisions.shape[:3]
    ):
        raise ValueError(
            f"MaskPeakGate: reference {tuple(ref.shape)} / scores {tuple(scores.shape[:3])} do "
            f"not match decisions [B, H, W] = {tuple(decisions.shape[:3])}."
        )
    if self.ratio == 0.0 or decisions.numel() == 0 or not bool(decisions.any()):
        return {"decisions": decisions.clone()}
    x = decisions.permute(0, 3, 1, 2)
    s = scores[..., :1].permute(0, 3, 1, 2).to(torch.float32)
    r = ref[:, None]
    low = torch.full_like(s, float("-inf"))
    peak = cell_max(torch.where(x, s, low), self.cell)
    ref_peak = cell_max(torch.where(r, s, low), self.cell)
    host = torch.cat([peak, ref_peak], dim=1).cpu().numpy()  # one copy to the host
    keep = np.zeros(peak.shape, bool)
    for i in range(keep.shape[0]):
        rp = host[i, -1]
        for c in range(keep.shape[1]):
            occ = host[i, c] > -np.inf  # a cell holds a mark iff its maximum is finite
            if occ.any():
                keep[i, c] = peak_keep(occ, rp > -np.inf, host[i, c], rp, self.ratio)
    kk = torch.from_numpy(keep).to(device=decisions.device).permute(0, 2, 3, 1)
    return {"decisions": expand_cells(kk, decisions, self.cell)}
```

`MaskRobustifier`transformcuvis_ai.node.mask_opsClean a binary/labelled mask with morphology + largest-component filter.masknumpypostseg

#### MaskRobustifier

```python
MaskRobustifier(
    opening_kernel=0,
    closing_kernel=3,
    min_area=10,
    keep_largest=True,
    **kwargs,
)
```

Bases: `Node`

Clean a binary/labelled mask with morphology + largest-component filter.

Applies morphological opening (remove speckle), then closing (fill small holes), optionally drops connected components below `min_area` pixels, and optionally keeps only the single largest component.

Output is an int32 mask with the same spatial shape as the input; non-zero values are preserved where the original mask was non-zero and survives the cleanup.

Parameters:

| Name             | Type   | Description                                                                                                                                                                                                                                             | Default |
| ---------------- | ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `opening_kernel` | `int`  | Side length of the square structuring element used for cv2.MORPH_OPEN. 0 or 1 disables opening. Default 0 (disabled); opening is aggressive enough to erase narrow real detections, so the default is off and callers enable it explicitly when needed. | `0`     |
| `closing_kernel` | `int`  | Side length for cv2.MORPH_CLOSE. 0/1 disables closing. Default 3.                                                                                                                                                                                       | `3`     |
| `min_area`       | `int`  | Drop connected components with fewer than this many pixels. 0 disables the filter. Default 10 (kills singleton/doubleton speckle while preserving small compact detections).                                                                            | `10`    |
| `keep_largest`   | `bool` | If True, keep only the single largest surviving component. Default True.                                                                                                                                                                                | `True`  |

Source code in `cuvis_ai/node/mask_ops.py`

```python
def __init__(
    self,
    opening_kernel: int = 0,
    closing_kernel: int = 3,
    min_area: int = 10,
    keep_largest: bool = True,
    **kwargs: Any,
) -> None:
    if opening_kernel < 0:
        raise ValueError("opening_kernel must be >= 0")
    if closing_kernel < 0:
        raise ValueError("closing_kernel must be >= 0")
    if min_area < 0:
        raise ValueError("min_area must be >= 0")

    self.opening_kernel = int(opening_kernel)
    self.closing_kernel = int(closing_kernel)
    self.min_area = int(min_area)
    self.keep_largest = bool(keep_largest)

    super().__init__(
        opening_kernel=self.opening_kernel,
        closing_kernel=self.closing_kernel,
        min_area=self.min_area,
        keep_largest=self.keep_largest,
        **kwargs,
    )
```

##### forward

```python
forward(mask, **_)
```

Open, close and filter the mask; returns `{"mask": ...}` with the surviving pixels.

Source code in `cuvis_ai/node/mask_ops.py`

```python
@torch.no_grad()
def forward(self, mask: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    """Open, close and filter the mask; returns ``{"mask": ...}`` with the surviving pixels."""
    # Pure-torch morphology on the device the mask arrives on (GPU-friendly).
    binary = mask > 0  # [B, H, W] bool
    if self.opening_kernel >= 2:
        k = self.opening_kernel | 1  # force odd kernel for symmetric padding
        binary = _dilate(_erode(binary, k), k)
    if self.closing_kernel >= 2:
        k = self.closing_kernel | 1
        binary = _erode(_dilate(binary, k), k)

    if self.min_area <= 0 and not self.keep_largest:
        return {"mask": (mask * binary.to(mask.dtype))}

    # Connected-components requires a CPU round-trip; no native torch CCL.
    surviving = np.zeros(binary.shape, dtype=bool)
    for i in range(binary.shape[0]):
        frame = binary[i]
        if not bool(frame.any()):
            continue
        labels = label_connected_components(frame, connectivity=8).cpu().numpy()
        num_labels = int(labels.max())
        if num_labels < 1:
            continue
        areas = np.bincount(labels.reshape(-1), minlength=num_labels + 1)[1:]
        keep_ids = np.arange(1, num_labels + 1, dtype=np.int32)
        if self.min_area > 0:
            m = areas >= self.min_area
            keep_ids = keep_ids[m]
            areas = areas[m]
        if keep_ids.size == 0:
            continue
        if self.keep_largest:
            keep_ids = keep_ids[int(np.argmax(areas)) : int(np.argmax(areas)) + 1]
        surviving[i] = np.isin(labels, keep_ids)

    surviving_t = torch.from_numpy(surviving).to(device=mask.device)
    return {"mask": (mask * surviving_t.to(mask.dtype))}
```

`MaskToBBoxKalman`transformcuvis_ai.node.mask_opsMask -> bounding box with constant-velocity Kalman smoothing.bboxmasknumpypoststatefultrack

#### MaskToBBoxKalman

```python
MaskToBBoxKalman(
    padding_fraction=0.2,
    min_size_px=96,
    min_hits=3,
    max_predict_frames=20,
    process_noise=0.01,
    measurement_noise=1.0,
    **kwargs,
)
```

Bases: `Node`

Mask -> bounding box with constant-velocity Kalman smoothing.

Each frame the bbox tight to the non-zero extent of the mask (with padding) is used as a measurement to update an 8-state Kalman filter (cx, cy, w, h, vx, vy, vw, vh). When the mask is empty the filter is stepped in prediction-only mode, so the downstream ROI stays pinned to a plausible location for a few frames rather than vanishing.

A warm-up of `min_hits` consecutive measurement frames is required before the track is confirmed; hits during the warm-up never leak to downstream consumers (`valid=0`), and a single missed frame during warm-up resets the hit counter. This suppresses isolated false-positive detections that would otherwise briefly pop the inset into view.

Output `valid` encodes track state per frame:

- `1` - measurement used this frame on a confirmed track.
- `2` - predicted only (mask empty on a confirmed track, within budget).
- `0` - unconfirmed warm-up, no track, or post-drop.

Parameters:

| Name                 | Type    | Description                                                                                                                                                                                                                | Default |
| -------------------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `padding_fraction`   | `float` | Fractional padding applied to the measurement bbox before it is fed to the filter. 0.2 adds 10% on each side. Default 0.2.                                                                                                 | `0.2`   |
| `min_size_px`        | `int`   | Lower bound on the output bbox edge length (post-Kalman). Small measurements are expanded around the centre. Default 96.                                                                                                   | `96`    |
| `min_hits`           | `int`   | Number of consecutive measurement frames required to confirm a new track. Missed frames during warm-up reset the hit counter back to zero, so transient false positives never graduate. Default 3; 1 disables the warm-up. | `3`     |
| `max_predict_frames` | `int`   | After this many consecutive empty frames (on a confirmed track) the track is dropped and subsequent empty frames emit valid=0 until a new measurement. Default 20.                                                         | `20`    |
| `process_noise`      | `float` | Scalar multiplier for the Kalman process-noise covariance.                                                                                                                                                                 | `0.01`  |
| `measurement_noise`  | `float` | Scalar multiplier for the Kalman measurement-noise covariance.                                                                                                                                                             | `1.0`   |

Source code in `cuvis_ai/node/mask_ops.py`

```python
def __init__(
    self,
    padding_fraction: float = 0.2,
    min_size_px: int = 96,
    min_hits: int = 3,
    max_predict_frames: int = 20,
    process_noise: float = 1e-2,
    measurement_noise: float = 1.0,
    **kwargs: Any,
) -> None:
    if padding_fraction < 0:
        raise ValueError("padding_fraction must be >= 0")
    if min_size_px < 1:
        raise ValueError("min_size_px must be >= 1")
    if min_hits < 1:
        raise ValueError("min_hits must be >= 1")
    if max_predict_frames < 0:
        raise ValueError("max_predict_frames must be >= 0")

    self.padding_fraction = float(padding_fraction)
    self.min_size_px = int(min_size_px)
    self.min_hits = int(min_hits)
    self.max_predict_frames = int(max_predict_frames)
    self.process_noise = float(process_noise)
    self.measurement_noise = float(measurement_noise)

    super().__init__(
        padding_fraction=self.padding_fraction,
        min_size_px=self.min_size_px,
        min_hits=self.min_hits,
        max_predict_frames=self.max_predict_frames,
        process_noise=self.process_noise,
        measurement_noise=self.measurement_noise,
        **kwargs,
    )

    self._kf: cv2.KalmanFilter | None = None
    self._missed = 0
    self._hits = 0
    self._has_track = False
    self._confirmed = False
```

##### forward

```python
forward(mask, **_)
```

Track one box per frame through the Kalman filter.

Returns `bbox` `[B, 4]` (xyxy) and `valid` `[B]` (0=none, 1=measured, 2=predicted).

Source code in `cuvis_ai/node/mask_ops.py`

```python
@torch.no_grad()
def forward(self, mask: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    """Track one box per frame through the Kalman filter.

    Returns ``bbox`` ``[B, 4]`` (xyxy) and ``valid`` ``[B]`` (0=none, 1=measured, 2=predicted).
    """
    device = mask.device
    b, h, w = mask.shape
    bboxes = np.zeros((b, 4), dtype=np.float32)
    valids = np.zeros((b,), dtype=np.int32)

    for i in range(b):
        raw = self._bbox_from_mask_torch(mask[i])

        if raw is not None:
            x0, y0, x1, y1 = self._apply_padding(raw, h=h, w=w)
            cx = (x0 + x1) * 0.5
            cy = (y0 + y1) * 0.5
            bw = float(x1 - x0)
            bh = float(y1 - y0)
            meas = np.array([[cx], [cy], [bw], [bh]], dtype=np.float32)

            if not self._has_track:
                # First hit of a new (still-unconfirmed) track.
                self._kf = self._new_filter()
                self._kf.statePost = np.array(
                    [cx, cy, bw, bh, 0, 0, 0, 0], dtype=np.float32
                ).reshape(8, 1)
                self._has_track = True
                self._missed = 0
                self._hits = 1
                self._confirmed = self._hits >= self.min_hits
                state = self._kf.statePost
            else:
                assert self._kf is not None
                self._kf.predict()
                state = self._kf.correct(meas)
                self._missed = 0
                self._hits += 1
                if not self._confirmed and self._hits >= self.min_hits:
                    self._confirmed = True

            if self._confirmed:
                cx_k, cy_k, bw_k, bh_k = (float(state[j, 0]) for j in range(4))
                x0, y0, x1, y1 = self._clamp_xyxy(cx_k, cy_k, bw_k, bh_k, h=h, w=w)
                bboxes[i] = (x0, y0, x1, y1)
                valids[i] = 1
            # else: warm-up hit, suppress downstream (valid=0, zero bbox).
            continue

        # No measurement this frame.
        if self._confirmed and self._missed < self.max_predict_frames:
            assert self._kf is not None
            state = self._kf.predict()
            self._missed += 1
            cx_k, cy_k, bw_k, bh_k = (float(state[j, 0]) for j in range(4))
            x0, y0, x1, y1 = self._clamp_xyxy(cx_k, cy_k, bw_k, bh_k, h=h, w=w)
            bboxes[i] = (x0, y0, x1, y1)
            valids[i] = 2
        else:
            # Warm-up broken by a missed frame, or a confirmed track missed
            # too long: drop everything and restart.
            self._has_track = False
            self._kf = None
            self._missed = 0
            self._hits = 0
            self._confirmed = False

    return {
        "bbox": torch.from_numpy(bboxes).to(device=device, dtype=torch.float32),
        "valid": torch.from_numpy(valids).to(device=device, dtype=torch.int32),
    }
```

`MaskedMeanSpectrum`transformcuvis_ai.node.spectral_extractorPer-frame mean spectrum of a hyperspectral cube over a binary mask.embhsinumpyonnx

#### MaskedMeanSpectrum

Bases: `Node`

Per-frame mean spectrum of a hyperspectral cube over a binary mask.

For each frame, averages cube values at pixels where `mask > 0` and emits the resulting `[C]` spectrum. When the mask is empty for a given frame the output is a zero vector and `valid` is `0`.

##### forward

```python
forward(cube, mask, **_)
```

Mean spectrum of the mask's foreground per batch entry; `valid` is 0 where it is empty.

Source code in `cuvis_ai/node/spectral_extractor.py`

```python
@torch.no_grad()
def forward(
    self,
    cube: torch.Tensor,
    mask: torch.Tensor,
    **_: Any,
) -> dict[str, torch.Tensor]:
    """Mean spectrum of the mask's foreground per batch entry; ``valid`` is 0 where it is empty."""
    fg = (mask > 0).to(cube.dtype)  # [B, H, W]
    counts = fg.sum(dim=(1, 2))  # [B]
    weights = fg.unsqueeze(-1)  # [B, H, W, 1]
    sums = (cube * weights).sum(dim=(1, 2))  # [B, C]
    safe_counts = counts.clamp_min(1.0).unsqueeze(-1)
    mean = sums / safe_counts
    mean = torch.where(counts.unsqueeze(-1) > 0, mean, torch.zeros_like(mean))
    valid = (counts > 0).to(torch.int32)
    return {"mean_spectrum": mean.to(torch.float32), "valid": valid}
```

`MinMaxNormalizer`transformcuvis_ai.node.normalizationMin-max normalization per sample and channel (keeps gradients).normnumpyonnxpre

#### MinMaxNormalizer

```python
MinMaxNormalizer(
    eps=1e-06,
    use_running_stats=True,
    max_initialization_frames=None,
    **kwargs,
)
```

Bases: `_NormalizerBase`

Min-max normalization per sample and channel (keeps gradients).

Scales data to [0, 1] range using (x - min) / (max - min) transformation. Can operate in two modes:

1. **Per-sample normalization** (use_running_stats=False): min/max computed per batch
1. **Global normalization** (use_running_stats=True): uses running statistics from statistical initialization

Parameters:

| Name                        | Type          | Description                                                                                                                                                                                                                    | Default |
| --------------------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------- |
| `eps`                       | `float`       | Small constant for numerical stability, prevents division by zero (default: 1e-6)                                                                                                                                              | `1e-06` |
| `use_running_stats`         | `bool`        | If True, use global min/max from statistical_initialization(). If False, compute min/max per batch during forward pass (default: True)                                                                                         | `True`  |
| `max_initialization_frames` | `int or None` | Cap on the number of frames (batch elements) consumed by statistical_initialization(): the final batch is sliced to the cap and the input stream is not iterated further. None uses the entire training stream (default: None) | `None`  |
| `**kwargs`                  | `dict`        | Additional arguments passed to Node base class                                                                                                                                                                                 | `{}`    |

Attributes:

| Name          | Type     | Description                                                     |
| ------------- | -------- | --------------------------------------------------------------- |
| `running_min` | `Tensor` | Global minimum value computed during statistical initialization |
| `running_max` | `Tensor` | Global maximum value computed during statistical initialization |

Examples:

```pycon
>>> from cuvis_ai.node.normalization import MinMaxNormalizer
>>> from cuvis_ai_core.training import StatisticalTrainer
>>> import torch
>>>
>>> # Mode 1: Global normalization with statistical initialization
>>> normalizer = MinMaxNormalizer(eps=1.0e-6, use_running_stats=True)
>>> stat_trainer = StatisticalTrainer(pipeline=pipeline, datamodule=datamodule)
>>> stat_trainer.fit()  # Computes global min/max from training data
>>>
>>> # Inference uses global statistics
>>> output = normalizer.forward(data=hyperspectral_cube)
>>> normalized = output["normalized"]  # [B, H, W, C], values in [0, 1]
>>>
>>> # Mode 2: Per-sample normalization (no initialization required)
>>> normalizer_local = MinMaxNormalizer(use_running_stats=False)
>>> output = normalizer_local.forward(data=hyperspectral_cube)
>>> # Each sample normalized independently using its own min/max
```

See Also

cuvis_ai.node.pretreatments.standardize.Standardize : Z-score standardization SigmoidNormalizer : Sigmoid-based normalization docs/usecases/rx-statistical.md : RX pipeline with MinMaxNormalizer

Notes

Global normalization (use_running_stats=True) is recommended for RX detectors to ensure consistent scaling between training and inference. Per-sample normalization can be useful for real-time processing when training data is unavailable.

Source code in `cuvis_ai/node/normalization.py`

```python
def __init__(
    self,
    eps: float = 1e-6,
    use_running_stats: bool = True,
    max_initialization_frames: int | None = None,
    **kwargs,
) -> None:
    eps = require_eps(eps)
    if max_initialization_frames is not None and max_initialization_frames <= 0:
        raise ValueError("max_initialization_frames must be None or a positive integer.")
    self.eps = float(eps)
    self.use_running_stats = use_running_stats
    self.max_initialization_frames = max_initialization_frames
    super().__init__(
        eps=eps,
        use_running_stats=use_running_stats,
        max_initialization_frames=max_initialization_frames,
        **kwargs,
    )

    # Running statistics for global normalization
    self.register_buffer("running_min", torch.tensor(float("nan")))
    self.register_buffer("running_max", torch.tensor(float("nan")))

    # Only require initialization when running stats are requested
    self._requires_initial_fit_override = self.use_running_stats
```

##### statistical_initialization

```python
statistical_initialization(input_stream)
```

Compute global min/max from data iterator.

Consumes at most `max_initialization_frames` frames when the cap is set: the final batch is sliced to the cap and the stream is not iterated further.

Parameters:

| Name           | Type          | Description                                                                                                                        | Default    |
| -------------- | ------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `input_stream` | `InputStream` | Iterator yielding dicts matching INPUT_SPECS (port-based format) Expected format: {"data": tensor} where tensor is the scores/data | *required* |

Source code in `cuvis_ai/node/normalization.py`

```python
def statistical_initialization(self, input_stream) -> None:
    """Compute global min/max from data iterator.

    Consumes at most ``max_initialization_frames`` frames when the cap is set: the
    final batch is sliced to the cap and the stream is not iterated further.

    Parameters
    ----------
    input_stream : InputStream
        Iterator yielding dicts matching INPUT_SPECS (port-based format)
        Expected format: {"data": tensor} where tensor is the scores/data
    """
    # Reset previous running statistics before recomputing.
    self.running_min.fill_(float("nan"))
    self.running_max.fill_(float("nan"))
    self._statistically_initialized = False

    all_mins = []
    all_maxs = []
    cap = self.max_initialization_frames
    frames_seen = 0

    for batch_data in input_stream:
        # Extract data from port-based dict
        x = batch_data.get("data")
        if x is not None:
            if cap is not None:
                x = x[: cap - frames_seen]
            frames_seen += x.shape[0]
            # Flatten spatial dimensions
            flat = x.reshape(x.shape[0], -1)
            batch_min = flat.min()
            batch_max = flat.max()
            all_mins.append(batch_min)
            all_maxs.append(batch_max)
            if cap is not None and frames_seen >= cap:
                break

    if not all_mins:
        raise RuntimeError(
            "MinMaxNormalizer.statistical_initialization() did not receive any data."
        )

    self.running_min.copy_(torch.stack(all_mins).min())
    self.running_max.copy_(torch.stack(all_maxs).max())
    self._statistically_initialized = True
```

`MultiRangeSlicer`transformcuvis_ai.node.deciders.multi_range_deciderBucket a per-pixel score map into ordered class indices by edges.classposttorch

#### MultiRangeSlicer

```python
MultiRangeSlicer(edges=None, right=False, **kwargs)
```

Bases: `Node`

Bucket a per-pixel score map into ordered class indices by edges.

Each pixel score is assigned the index of the half-open range it falls into, delegating to :func:`torch.bucketize`. With `edges = [e0, e1, ..., e_{k-1}]` the output index is `0` for scores below the first edge and `k` for scores at/above the last edge.

Convention

`torch.bucketize(x, edges, right=False)` is equivalent to `numpy.digitize(x, edges, right=True)` (and `right=True` corresponds to `numpy.digitize(..., right=False)`). The `right` flag selects whether a value exactly equal to an edge falls into the lower or upper bucket: with `right=False` (the default here) an edge value goes to the upper bucket, matching `numpy.digitize(..., right=True)`.

Parameters:

| Name    | Type          | Description                                                                                                  | Default |
| ------- | ------------- | ------------------------------------------------------------------------------------------------------------ | ------- |
| `edges` | `list[float]` | Monotonically increasing bucket boundaries. Default: [0.25, 0.5, 0.75].                                      | `None`  |
| `right` | `bool`        | Passed through to :func:torch.bucketize. Controls edge-equality behavior as described above. Default: False. | `False` |

Examples:

```pycon
>>> slicer = MultiRangeSlicer(edges=[0.25, 0.5, 0.75])
>>> scores = torch.tensor([[[[0.1], [0.3], [0.6], [0.9]]]])
>>> slicer.forward(scores=scores)["class_mask"]
tensor([[[0, 1, 2, 3]]], dtype=torch.int32)
```

Source code in `cuvis_ai/node/deciders/multi_range_decider.py`

```python
def __init__(
    self,
    edges: list[float] | None = None,
    right: bool = False,
    **kwargs: Any,
) -> None:
    self.edges = [float(e) for e in (edges if edges is not None else [0.25, 0.5, 0.75])]
    if any(b <= a for a, b in zip(self.edges, self.edges[1:], strict=False)):
        raise ValueError(f"edges must be strictly increasing, got {self.edges}")
    self.right = bool(right)
    super().__init__(edges=self.edges, right=self.right, **kwargs)
```

##### forward

```python
forward(scores, **_)
```

Slice the score map into ordered bucket indices.

Parameters:

| Name     | Type     | Description                       | Default    |
| -------- | -------- | --------------------------------- | ---------- |
| `scores` | `Tensor` | Per-pixel score map [B, H, W, 1]. | *required* |

Returns:

| Type                | Description                                               |
| ------------------- | --------------------------------------------------------- |
| `dict[str, Tensor]` | {"class_mask": Tensor [B, H, W]} of int32 bucket indices. |

Source code in `cuvis_ai/node/deciders/multi_range_decider.py`

```python
@torch.no_grad()
def forward(self, scores: Tensor, **_: Any) -> dict[str, Tensor]:
    """Slice the score map into ordered bucket indices.

    Parameters
    ----------
    scores : Tensor
        Per-pixel score map ``[B, H, W, 1]``.

    Returns
    -------
    dict[str, Tensor]
        ``{"class_mask": Tensor [B, H, W]}`` of int32 bucket indices.
    """
    boundaries = torch.tensor(self.edges, dtype=scores.dtype, device=scores.device)
    idx = torch.bucketize(scores.squeeze(-1), boundaries, right=self.right)
    return {"class_mask": idx.to(torch.int32)}
```

`NBRSelector`transformcuvis_ai.node.channel_selectorNormalized Burn Ratio renderer.dim-redhsinumpyonnxpre

#### NBRSelector

```python
NBRSelector(
    nir_nm=850.0,
    swir_nm=2200.0,
    colormap_min=-1.0,
    colormap_max=1.0,
    eps=1e-06,
    **kwargs,
)
```

Bases: `_ColormappedNormalizedDifferenceSelector`

Normalized Burn Ratio renderer.

Computes `(CUBE(nir_nm) - CUBE(swir_nm)) / (CUBE(nir_nm) + CUBE(swir_nm))`. Bands are resolved by nearest available sensor wavelength. The raw index map is returned via `index_image` and `rgb_image` carries an HSV colour-mapped render.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    nir_nm: float = 850.0,
    swir_nm: float = 2200.0,
    colormap_min: float = -1.0,
    colormap_max: float = 1.0,
    eps: float = 1.0e-6,
    **kwargs: Any,
) -> None:
    self._pop_legacy_operand_names(
        kwargs, primary=("nir_nm", nir_nm), secondary=("swir_nm", swir_nm)
    )
    super().__init__(
        primary_nm=nir_nm,
        secondary_nm=swir_nm,
        colormap_min=colormap_min,
        colormap_max=colormap_max,
        eps=eps,
        nir_nm=float(nir_nm),
        swir_nm=float(swir_nm),
        **kwargs,
    )
    self.nir_nm = float(nir_nm)
    self.swir_nm = float(swir_nm)
```

##### index_name

```python
index_name
```

Canonical NBR strategy name.

##### primary_label

```python
primary_label
```

NBR primary operand label.

##### secondary_label

```python
secondary_label
```

NBR secondary operand label.

`NDRESelector`transformcuvis_ai.node.channel_selectorNormalized Difference Red Edge index renderer.dim-redhsinumpyonnxpre

#### NDRESelector

```python
NDRESelector(
    nir_nm=800.0,
    red_edge_nm=720.0,
    colormap_min=-1.0,
    colormap_max=1.0,
    eps=1e-06,
    **kwargs,
)
```

Bases: `_ColormappedNormalizedDifferenceSelector`

Normalized Difference Red Edge index renderer.

Computes `(CUBE(nir_nm) - CUBE(red_edge_nm)) / (CUBE(nir_nm) + CUBE(red_edge_nm))`. Bands are resolved by nearest available sensor wavelength. The raw index map is returned via `index_image` and `rgb_image` carries an HSV colour-mapped render.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    nir_nm: float = 800.0,
    red_edge_nm: float = 720.0,
    colormap_min: float = -1.0,
    colormap_max: float = 1.0,
    eps: float = 1.0e-6,
    **kwargs: Any,
) -> None:
    self._pop_legacy_operand_names(
        kwargs, primary=("nir_nm", nir_nm), secondary=("red_edge_nm", red_edge_nm)
    )
    super().__init__(
        primary_nm=nir_nm,
        secondary_nm=red_edge_nm,
        colormap_min=colormap_min,
        colormap_max=colormap_max,
        eps=eps,
        nir_nm=float(nir_nm),
        red_edge_nm=float(red_edge_nm),
        **kwargs,
    )
    self.nir_nm = float(nir_nm)
    self.red_edge_nm = float(red_edge_nm)
```

##### index_name

```python
index_name
```

Canonical NDRE strategy name.

##### primary_label

```python
primary_label
```

NDRE primary operand label.

##### secondary_label

```python
secondary_label
```

NDRE secondary operand label.

`NDVISelector`transformcuvis_ai.node.channel_selectorNormalized Difference Vegetation Index renderer.dim-redhsinumpyonnxpre

#### NDVISelector

```python
NDVISelector(
    nir_nm=827.0,
    red_nm=668.0,
    colormap_min=-0.7,
    colormap_max=0.5,
    eps=1e-06,
    **kwargs,
)
```

Bases: `_NormalizedDifferenceIndexBase`

Normalized Difference Vegetation Index renderer.

Computes:

`(CUBE(nir_nm) - CUBE(red_nm)) / (CUBE(nir_nm) + CUBE(red_nm))`

Bands are resolved by nearest available sensor wavelength. The raw NDVI map is returned via `index_image` and `rgb_image` contains a colour-mapped render. The scalar NDVI image is mapped with the HSV-style colormap used by the `Blood_OXY` plugin XML.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    nir_nm: float = 827.0,
    red_nm: float = 668.0,
    colormap_min: float = -0.7,
    colormap_max: float = 0.5,
    eps: float = 1.0e-6,
    **kwargs: Any,
) -> None:
    if colormap_max <= colormap_min:
        raise ValueError("colormap_max must be greater than colormap_min")
    self._pop_legacy_operand_names(
        kwargs, primary=("nir_nm", nir_nm), secondary=("red_nm", red_nm)
    )
    super().__init__(
        primary_nm=nir_nm,
        secondary_nm=red_nm,
        eps=eps,
        nir_nm=float(nir_nm),
        red_nm=float(red_nm),
        colormap_min=float(colormap_min),
        colormap_max=float(colormap_max),
        **kwargs,
    )
    self.nir_nm = float(nir_nm)
    self.red_nm = float(red_nm)
    self.colormap = "hsv"
    self.colormap_min = float(colormap_min)
    self.colormap_max = float(colormap_max)
    self._colormap_range = self.colormap_max - self.colormap_min
```

##### index_name

```python
index_name
```

Canonical NDVI strategy name.

##### primary_label

```python
primary_label
```

NDVI primary operand label.

##### secondary_label

```python
secondary_label
```

NDVI secondary operand label.

##### forward

```python
forward(cube, wavelengths, context=None, **_)
```

Compute NDVI plus colour-mapped RGB output.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def forward(
    self,
    cube: torch.Tensor,
    wavelengths: Any,
    context: Context | None = None,  # noqa: ARG002
    **_: Any,
) -> dict[str, Any]:
    """Compute NDVI plus colour-mapped RGB output."""
    result = super().forward(cube=cube, wavelengths=wavelengths, context=context, **_)
    result["band_info"].update(
        {
            "rendering": f"{self.colormap}_colormap",
            "colormap": self.colormap,
            "colormap_min": self.colormap_min,
            "colormap_max": self.colormap_max,
        }
    )
    return result
```

`NDWISelector`transformcuvis_ai.node.channel_selectorNormalized Difference Water Index renderer.dim-redhsinumpyonnxpre

#### NDWISelector

```python
NDWISelector(
    green_nm=560.0,
    nir_nm=860.0,
    colormap_min=-1.0,
    colormap_max=1.0,
    eps=1e-06,
    **kwargs,
)
```

Bases: `_ColormappedNormalizedDifferenceSelector`

Normalized Difference Water Index renderer.

Computes `(CUBE(green_nm) - CUBE(nir_nm)) / (CUBE(green_nm) + CUBE(nir_nm))`. Bands are resolved by nearest available sensor wavelength. The raw index map is returned via `index_image` and `rgb_image` carries an HSV colour-mapped render.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    green_nm: float = 560.0,
    nir_nm: float = 860.0,
    colormap_min: float = -1.0,
    colormap_max: float = 1.0,
    eps: float = 1.0e-6,
    **kwargs: Any,
) -> None:
    self._pop_legacy_operand_names(
        kwargs, primary=("green_nm", green_nm), secondary=("nir_nm", nir_nm)
    )
    super().__init__(
        primary_nm=green_nm,
        secondary_nm=nir_nm,
        colormap_min=colormap_min,
        colormap_max=colormap_max,
        eps=eps,
        green_nm=float(green_nm),
        nir_nm=float(nir_nm),
        **kwargs,
    )
    self.green_nm = float(green_nm)
    self.nir_nm = float(nir_nm)
```

##### index_name

```python
index_name
```

Canonical NDWI strategy name.

##### primary_label

```python
primary_label
```

NDWI primary operand label.

##### secondary_label

```python
secondary_label
```

NDWI secondary operand label.

`NearestLabelFill`transformcuvis_ai.node.mask_opsFill morphology-removed gaps in a label map with the nearest surviving label.classmaskpostseg

#### NearestLabelFill

```python
NearestLabelFill(background_value=-1, **kwargs)
```

Bases: `Node`

Fill morphology-removed gaps in a label map with the nearest surviving label.

After per-class morphology (:class:`ClassMapRobustifier`) some pixels that were labelled in the original map are dropped to `background_value`. This node repaints every such gap with the label of its nearest surviving pixel, found by iterative single-pixel dilation (8-connected / Chebyshev nearest; ties resolved toward the larger class id). Gaps no label can reach -- e.g. a class wiped out entirely by an area filter -- fall back to the original label on the `source` port. The foreground to fill is `source != background_value`.

Parameters:

| Name               | Type  | Description                                                                    | Default |
| ------------------ | ----- | ------------------------------------------------------------------------------ | ------- |
| `background_value` | `int` | Label value treated as "unassigned" in both inputs and the output. Default -1. | `-1`    |

Source code in `cuvis_ai/node/mask_ops.py`

```python
def __init__(self, background_value: int = -1, **kwargs: Any) -> None:
    self.background_value = int(background_value)
    super().__init__(background_value=self.background_value, **kwargs)
```

##### forward

```python
forward(class_map, source, **_)
```

Grow surviving labels into the gaps; fall back to `source` where unreachable.

Source code in `cuvis_ai/node/mask_ops.py`

```python
@torch.no_grad()
def forward(
    self, class_map: torch.Tensor, source: torch.Tensor, **_: Any
) -> dict[str, torch.Tensor]:
    """Grow surviving labels into the gaps; fall back to ``source`` where unreachable."""
    bg = self.background_value
    neg = -1.0e9  # any class id (>= 0) beats this in the max-pool, so unknown never wins
    out = class_map.clone()
    target = source != bg
    known = out != bg
    remaining = target & ~known
    while bool(remaining.any()):
        filled = out.to(torch.float32).masked_fill(~known, neg)
        cand = F.max_pool2d(filled.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
        known_f = known.to(torch.float32).unsqueeze(1)
        reach = F.max_pool2d(known_f, kernel_size=3, stride=1, padding=1).squeeze(1) > 0
        newly = remaining & reach
        if not bool(newly.any()):
            break
        out[newly] = cand[newly].round().to(out.dtype)
        known = out != bg
        remaining = target & ~known
    still = target & (out == bg)
    out[still] = source[still]
    return {"class_map": out}
```

`PCA`transformcuvis_ai.node.dimensionality_reductionProject each frame independently onto its principal components.dim-redhsipretorch

#### PCA

```python
PCA(n_components, eps=1e-06, **kwargs)
```

Bases: `Node`

Project each frame independently onto its principal components.

Source code in `cuvis_ai/node/dimensionality_reduction.py`

```python
def __init__(
    self,
    n_components: int,
    eps: float = 1e-6,
    **kwargs,
) -> None:
    eps = require_eps(eps)
    self.n_components = int(n_components)
    self.eps = float(eps)

    super().__init__(n_components=self.n_components, eps=self.eps, **kwargs)
```

##### forward

```python
forward(data, **_)
```

Fit PCA independently on each frame and return the per-frame projection.

Source code in `cuvis_ai/node/dimensionality_reduction.py`

```python
def forward(self, data: Tensor, **_: Any) -> dict[str, Tensor]:
    """Fit PCA independently on each frame and return the per-frame projection."""
    if data.ndim != 4:
        raise ValueError(f"Expected data with shape [B, H, W, C], got {tuple(data.shape)}")
    if data.shape[0] == 0:
        raise ValueError("PCA requires a non-empty batch.")

    projected_frames: list[Tensor] = []
    explained_variance_ratio: Tensor | None = None
    components: Tensor | None = None

    for frame in data:
        frame_components, mean, eigenvalues = self._fit_frame(frame)
        flat = frame.reshape(-1, frame.shape[-1]).to(dtype=torch.float32)
        projected = self._project(flat, mean, frame_components).reshape(
            frame.shape[0],
            frame.shape[1],
            self.n_components,
        )

        projected_frames.append(projected.to(dtype=torch.float32))
        explained_variance_ratio = self._variance_ratio(eigenvalues).to(device=data.device)
        components = frame_components.to(device=data.device)

    assert explained_variance_ratio is not None
    assert components is not None

    return {
        "projected": torch.stack(projected_frames, dim=0),
        "explained_variance_ratio": explained_variance_ratio,
        "components": components,
    }
```

`PRISelector`transformcuvis_ai.node.channel_selectorPhotochemical Reflectance Index renderer.dim-redhsinumpyonnxpre

#### PRISelector

```python
PRISelector(
    band1_nm=531.0,
    band2_nm=570.0,
    colormap_min=-1.0,
    colormap_max=1.0,
    eps=1e-06,
    **kwargs,
)
```

Bases: `_VegetationIndexBase`

Photochemical Reflectance Index renderer.

Computes `(R531 - R570) / (R531 + R570)` over bands resolved by nearest sensor wavelength. The raw index map is returned via `index_image` and `rgb_image` carries an HSV colour-mapped render.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    band1_nm: float = 531.0,
    band2_nm: float = 570.0,
    colormap_min: float = -1.0,
    colormap_max: float = 1.0,
    eps: float = 1.0e-6,
    **kwargs: Any,
) -> None:
    super().__init__(
        band_nm={"band1": band1_nm, "band2": band2_nm},
        colormap_min=colormap_min,
        colormap_max=colormap_max,
        eps=eps,
        band1_nm=float(band1_nm),
        band2_nm=float(band2_nm),
        **kwargs,
    )
    self.band1_nm = float(band1_nm)
    self.band2_nm = float(band2_nm)
```

##### index_name

```python
index_name
```

Canonical PRI strategy name.

`PatchSampler`transformcuvis_ai.node.patch_inferenceExtract labeled center-pixel patches from a cube and an integer target map.hsiprestoch

#### PatchSampler

```python
PatchSampler(
    patch_size=7,
    samples_per_frame=256,
    class_balanced=True,
    ignore_index=-100,
    mode="train",
    max_per_frame=None,
    **kwargs,
)
```

Bases: `Node`

Extract labeled center-pixel patches from a cube and an integer target map.

For each frame, gather the pixels whose target is not `ignore_index` and, around each, cut a `patch_size` x `patch_size` window (reflect-padded at borders), emitting `patches` `[N, P, P, C]` and integer `labels` `[N]`. `patch_size=1` yields single-pixel spectra; larger odd sizes yield spatial-spectral patches.

`mode="train"` draws `samples_per_frame` center pixels per frame (class-balanced by default, with replacement); `mode="eval"` takes every labeled pixel, optionally strided down to `max_per_frame` for dense scoring. Sampling uses torch's global RNG, so seeding torch makes a run reproducible while still drawing fresh patches each call.

Parameters:

| Name                | Type          | Description                                                                                                                   | Default   |
| ------------------- | ------------- | ----------------------------------------------------------------------------------------------------------------------------- | --------- |
| `patch_size`        | `int`         | Side of the square window; must be a positive odd integer. Default 7.                                                         | `7`       |
| `samples_per_frame` | `int`         | Center pixels drawn per frame in mode="train". Default 256.                                                                   | `256`     |
| `class_balanced`    | `bool`        | In mode="train", draw an equal share per present class. Default True.                                                         | `True`    |
| `ignore_index`      | `int`         | Target value marking pixels to skip (never sampled). Default -100. A boolean or a fraction is refused when the node is built. | `-100`    |
| `mode`              | `str`         | "train" (random per-frame sample) or "eval" (every labeled pixel). Default "train".                                           | `'train'` |
| `max_per_frame`     | `int or None` | In mode="eval", strided cap on labeled pixels per frame (None keeps all).                                                     | `None`    |

Validate and store the sampling hyperparameters.

Source code in `cuvis_ai/node/patch_inference.py`

```python
def __init__(
    self,
    patch_size: int = 7,
    samples_per_frame: int = 256,
    class_balanced: bool = True,
    ignore_index: int = -100,
    mode: str = "train",
    max_per_frame: int | None = None,
    **kwargs: Any,
) -> None:
    """Validate and store the sampling hyperparameters."""
    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError(f"patch_size must be a positive odd int; got {patch_size}")
    if mode not in ("train", "eval"):
        raise ValueError(f"mode must be 'train' or 'eval'; got {mode!r}")
    self.patch_size = int(patch_size)
    self.samples_per_frame = int(samples_per_frame)
    self.class_balanced = bool(class_balanced)
    self.ignore_index = require_ignore_index(ignore_index)
    self.mode = mode
    self.max_per_frame = None if max_per_frame is None else int(max_per_frame)
    super().__init__(
        patch_size=self.patch_size,
        samples_per_frame=self.samples_per_frame,
        class_balanced=self.class_balanced,
        ignore_index=self.ignore_index,
        mode=self.mode,
        max_per_frame=self.max_per_frame,
        **kwargs,
    )
```

##### forward

```python
forward(cube, targets, **_)
```

Sample patches and labels across the batch's frames.

Parameters:

| Name      | Type     | Description                                                                 | Default    |
| --------- | -------- | --------------------------------------------------------------------------- | ---------- |
| `cube`    | `Tensor` | Hyperspectral cube [B, H, W, C].                                            | *required* |
| `targets` | `Tensor` | Per-pixel integer class targets [B, H, W]; ignore_index pixels are skipped. | *required* |
| `**_`     | `Any`    | Additional unused keyword arguments (e.g. the pipeline context).            | `{}`       |

Returns:

| Type                | Description                                                                                                  |
| ------------------- | ------------------------------------------------------------------------------------------------------------ |
| `dict[str, Tensor]` | patches float32 [N, P, P, C] and labels int64 [N]; both empty when no labeled pixel is present in the batch. |

Source code in `cuvis_ai/node/patch_inference.py`

```python
@torch.no_grad()
def forward(
    self, cube: torch.Tensor, targets: torch.Tensor, **_: Any
) -> dict[str, torch.Tensor]:
    """Sample patches and labels across the batch's frames.

    Parameters
    ----------
    cube : torch.Tensor
        Hyperspectral cube ``[B, H, W, C]``.
    targets : torch.Tensor
        Per-pixel integer class targets ``[B, H, W]``; ``ignore_index`` pixels are skipped.
    **_ : Any
        Additional unused keyword arguments (e.g. the pipeline ``context``).

    Returns
    -------
    dict[str, torch.Tensor]
        ``patches`` float32 ``[N, P, P, C]`` and ``labels`` int64 ``[N]``; both empty when no
        labeled pixel is present in the batch.
    """
    b, _, _, c = cube.shape
    p = self.patch_size
    r = p // 2
    out_patches: list[torch.Tensor] = []
    out_labels: list[torch.Tensor] = []
    for i in range(b):
        cube_i = cube[i]  # [H,W,C]
        tgt_i = targets[i]  # [H,W]
        coords = (tgt_i != self.ignore_index).nonzero(as_tuple=False)  # [M,2]
        if coords.shape[0] == 0:
            continue
        labels_i = tgt_i[coords[:, 0], coords[:, 1]]  # [M]
        if self.mode == "train":
            sel = self._sample_indices(labels_i)
        else:
            sel = torch.arange(coords.shape[0])
            if self.max_per_frame and sel.numel() > self.max_per_frame:
                step = math.ceil(sel.numel() / self.max_per_frame)
                sel = sel[::step]
        ci = coords[sel]  # [N,2]
        lab = labels_i[sel]  # [N]
        if r > 0:
            padded = F.pad(cube_i.permute(2, 0, 1).unsqueeze(0), (r, r, r, r), mode="reflect")[
                0
            ].permute(1, 2, 0)  # [H+2r, W+2r, C]
        else:
            padded = cube_i
        rows = ci[:, 0].unsqueeze(1) + torch.arange(p, device=ci.device)  # [N,P]
        cols = ci[:, 1].unsqueeze(1) + torch.arange(p, device=ci.device)  # [N,P]
        patches = padded[rows[:, :, None], cols[:, None, :], :]  # [N,P,P,C]
        out_patches.append(patches)
        out_labels.append(lab)

    if not out_patches:
        return {
            "patches": cube.new_zeros((0, p, p, c)),
            "labels": targets.new_zeros((0,), dtype=torch.int64),
        }
    return {"patches": torch.cat(out_patches), "labels": torch.cat(out_labels).to(torch.int64)}
```

`PatchSampler`cuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")transformcuvis_ai_inspecscrap.node.patch_samplerExtract labeled center-pixel patches from a cube + integer target map.hsiprestoch

Extract labeled center-pixel patches from a cube + integer target map.

Inputs

| Port      | Dtype     | Shape              | Description                     |
| --------- | --------- | ------------------ | ------------------------------- |
| `cube`    | `float32` | `[-1, -1, -1, -1]` | Hyperspectral cube [B,H,W,C]    |
| `targets` | `int64`   | `[-1, -1, -1]`     | Per-pixel class targets [B,H,W] |

Outputs

| Port      | Dtype     | Shape              | Description                    |
| --------- | --------- | ------------------ | ------------------------------ |
| `patches` | `float32` | `[-1, -1, -1, -1]` | Center-pixel patches [N,P,P,C] |
| `labels`  | `int64`   | `[-1]`             | Center-pixel class labels [N]  |

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`PerPixelUnitNorm`transformcuvis_ai.node.normalizationPer-pixel L2 normalization across channels, with or without mean-centering.normnumpyonnxpre

#### PerPixelUnitNorm

```python
PerPixelUnitNorm(eps=1e-08, center=True, **kwargs)
```

Bases: `_NormalizerBase`

Per-pixel L2 normalization across channels, with or without mean-centering.

With `center=True` (the default) each pixel's spectrum is mean-centered across channels before the division: `z = x - mean(x)`, output `z / max(||z||_2, eps)`. The output then does not change under a positive gain or a constant offset on the spectrum. With `center=False` the mean subtraction is skipped and the spectrum is divided by its own norm: `x / max(||x||_2, eps)`. The output then does not change under a positive gain, and a constant offset stays in. Both statements hold for spectra whose norm stays above `eps`. With `center=True` that norm is taken after the mean subtraction in float32, so a small spectral signal on a large constant level can cancel to zero there.

Parameters:

| Name       | Type    | Description                                                                                                                                                                                             | Default |
| ---------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `eps`      | `float` | Floor for the L2 norm in the denominator. It keeps the division finite for a spectrum whose norm is zero: a constant spectrum with center=True, an all-zero spectrum with center=False (default: 1e-8). | `1e-08` |
| `center`   | `bool`  | Subtract each pixel's mean over the channels before the division (default: True).                                                                                                                       | `True`  |
| `**kwargs` | `dict`  | Additional arguments passed to Node base class.                                                                                                                                                         | `{}`    |

Source code in `cuvis_ai/node/normalization.py`

```python
def __init__(self, eps: float = 1e-8, center: bool = True, **kwargs) -> None:
    eps = require_eps(eps)
    self.eps = float(eps)
    self.center = bool(center)
    super().__init__(eps=self.eps, center=self.center, **kwargs)
```

`PercentileComposite`rfdetr[↗](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr "Open plugin repo")transformcuvis_ai_rfdetr.node.percentile_compositeThree-band false-color composite with per-band percentile stretch.hsiimgrgb

Three-band false-color composite with per-band percentile stretch.

Inputs

| Port          | Dtype     | Shape              | Description                                                                                                       |
| ------------- | --------- | ------------------ | ----------------------------------------------------------------------------------------------------------------- |
| `cube`        | `float32` | `[-1, -1, -1, -1]` | Hyperspectral cube [B, H, W, C] (float32; raw counts or reflectance — the percentile stretch is scale-invariant). |
| `wavelengths` | `int32`   | `[-1, -1]`         | Per-frame channel wavelengths in nm [B, C].                                                                       |

Outputs

| Port        | Dtype     | Shape             | Description                                                                             |
| ----------- | --------- | ----------------- | --------------------------------------------------------------------------------------- |
| `rgb_image` | `float32` | `[-1, -1, -1, 3]` | Integer-valued float32 composite [B, H, W, 3] in [0, 255], band order = bands_nm order. |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr/tree/v0.7.0)

`PercentileNormalizer`transformcuvis_ai.node.normalizationPer-channel normalization to `[0, 1]` for BHWC data of any channel count.normnumpyonnxpre

#### PercentileNormalizer

```python
PercentileNormalizer(
    n_channels,
    norm_mode=RUNNING,
    freeze_running_bounds_after_frames=20,
    running_warmup_frames=10,
    quantile_low=0.005,
    quantile_high=0.995,
    eps=1e-08,
    per_frame_quantiles=False,
    joint_channels=False,
    quantize_levels=None,
    statistical_fit="batch_bounds",
    fit_subsample=4,
    max_fit_values=4000000,
    seed=0,
    clamp="both",
    invert=False,
    **kwargs,
)
```

Bases: `_NormalizerBase`

Per-channel normalization to `[0, 1]` for BHWC data of any channel count.

Extracted from `ChannelSelectorBase` so band selection and display normalization are separate, composable steps. Operates on any channel count `C` (fixed at construction via `n_channels`). Does **not** apply sRGB gamma; chain :class:`DisplayNormalizer` after it for the false-RGB display path. ML / n-channel callers use this node alone.

Modes (`norm_mode`):

- `per_frame`: per frame and channel between the absolute min and max; no inter-frame state.
- `statistical`: global percentile bounds precomputed via `StatisticalTrainer`.
- `running` (default): the first `running_warmup_frames` frames use per-frame percentile normalization while accumulating global percentile bounds (min-of-lows, max-of-highs); afterwards those bounds are used, frozen after `freeze_running_bounds_after_frames` frames. Bounds update on every frame including inference, which live false-RGB video relies on; the freeze guards late drift.

In `per_frame` mode, `per_frame_quantiles` takes the frame's `quantile_low` / `quantile_high` quantiles instead of its min and max (clipping outliers such as specular highlights), and `joint_channels` takes one pair of bounds over all channels together, which keeps the ratios between the channels (a false-RGB image keeps its colours).

Parameters:

| Name                                 | Type    | Description                                                                                                                                                                                                                                                                                                                                                          | Default                                                                                                                                                                      |
| ------------------------------------ | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `n_channels`                         | `int`   | Channel count C of the input. Sizes the per-channel bound buffers.                                                                                                                                                                                                                                                                                                   | *required*                                                                                                                                                                   |
| `norm_mode`                          | \`str   | NormMode\`                                                                                                                                                                                                                                                                                                                                                           | Normalization mode. Default running.                                                                                                                                         |
| `freeze_running_bounds_after_frames` | \`int   | None\`                                                                                                                                                                                                                                                                                                                                                               | Stop updating running bounds after this many frames. Default 20; None keeps unbounded accumulation.                                                                          |
| `running_warmup_frames`              | `int`   | Frames to normalize per-frame while accumulating bounds. Default 10.                                                                                                                                                                                                                                                                                                 | `10`                                                                                                                                                                         |
| `quantile_low`                       | `float` | Percentile bounds (fractions) for running / statistical modes. Default 0.005 / 0.995.                                                                                                                                                                                                                                                                                | `0.005`                                                                                                                                                                      |
| `quantile_high`                      | `float` | Percentile bounds (fractions) for running / statistical modes. Default 0.005 / 0.995.                                                                                                                                                                                                                                                                                | `0.005`                                                                                                                                                                      |
| `eps`                                | `float` | Floor for the (max - min) denominator. Default 1e-8.                                                                                                                                                                                                                                                                                                                 | `1e-08`                                                                                                                                                                      |
| `per_frame_quantiles`                | `bool`  | per_frame only: bounds from the frame's quantile_low / quantile_high quantiles (linear interpolation, numpy's default method) instead of its min and max. Default False.                                                                                                                                                                                             | `False`                                                                                                                                                                      |
| `joint_channels`                     | `bool`  | per_frame only: one pair of bounds per frame over all channels together instead of one pair per channel. Default False.                                                                                                                                                                                                                                              | `False`                                                                                                                                                                      |
| `quantize_levels`                    | \`int   | None\`                                                                                                                                                                                                                                                                                                                                                               | Truncate the output to this many levels, floor(x * levels) / levels, exactly as casting a [0, 1] image to uint8 does for 255; any mode. Default None keeps the float values. |
| `statistical_fit`                    | `str`   | statistical only: "batch_bounds" (default) takes the quantiles of every fit batch and keeps the lowest low and the highest high. "pooled" pools the values of all fit batches (every fit_subsample-th pixel in both axes, at most max_fit_values rows by a seeded random cap) and takes the quantiles of the pool once, so one extreme batch does not set the range. | `'batch_bounds'`                                                                                                                                                             |
| `fit_subsample`                      | `int`   | The pooled fit's spatial stride, row cap and cap seed. Defaults 4, 4_000_000 and 0; another value raises unless statistical_fit="pooled".                                                                                                                                                                                                                            | `4`                                                                                                                                                                          |
| `max_fit_values`                     | `int`   | The pooled fit's spatial stride, row cap and cap seed. Defaults 4, 4_000_000 and 0; another value raises unless statistical_fit="pooled".                                                                                                                                                                                                                            | `4`                                                                                                                                                                          |
| `seed`                               | `int`   | The pooled fit's spatial stride, row cap and cap seed. Defaults 4, 4_000_000 and 0; another value raises unless statistical_fit="pooled".                                                                                                                                                                                                                            | `4`                                                                                                                                                                          |
| `clamp`                              | `str`   | statistical only: "both" (default) clamps the output to [0, 1], "floor" only at 0 and "none" not at all. Without the upper clamp a value far above the fitted range keeps its rank, so maps fitted on their normal range stay comparable across detectors.                                                                                                           | `'both'`                                                                                                                                                                     |
| `invert`                             | `bool`  | statistical only: fit and normalise -x instead of x, for maps where higher means more normal (a log-likelihood), so the output rises with the anomaly. Default False.                                                                                                                                                                                                | `False`                                                                                                                                                                      |

Ports

INPUT_SPECS `data` : float32, shape (-1, -1, -1, -1), BHWC tensor with `C == n_channels`. OUTPUT_SPECS `normalized` : float32, shape (-1, -1, -1, -1), same shape, values in `[0, 1]`.

Source code in `cuvis_ai/node/normalization.py`

```python
def __init__(
    self,
    n_channels: int,
    norm_mode: str | NormMode = NormMode.RUNNING,
    freeze_running_bounds_after_frames: int | None = 20,
    running_warmup_frames: int = 10,
    quantile_low: float = 0.005,
    quantile_high: float = 0.995,
    eps: float = 1e-8,
    per_frame_quantiles: bool = False,
    joint_channels: bool = False,
    quantize_levels: int | None = None,
    statistical_fit: str = "batch_bounds",
    fit_subsample: int = 4,
    max_fit_values: int = 4_000_000,
    seed: int = 0,
    clamp: str = "both",
    invert: bool = False,
    **kwargs: Any,
) -> None:
    eps = require_eps(eps)
    if isinstance(n_channels, bool) or not isinstance(n_channels, int) or n_channels < 1:
        raise ValueError("PercentileNormalizer: n_channels must be an integer >= 1")
    norm_mode = NormMode(norm_mode)
    if statistical_fit not in _STATISTICAL_FITS:
        raise ValueError(
            f"PercentileNormalizer: statistical_fit must be one of {_STATISTICAL_FITS}, "
            f"got {statistical_fit!r}"
        )
    if clamp not in _CLAMPS:
        raise ValueError(f"PercentileNormalizer: clamp must be one of {_CLAMPS}, got {clamp!r}")
    if not isinstance(invert, bool):
        raise ValueError("PercentileNormalizer: invert must be a bool")
    for name, value, low in (
        ("fit_subsample", fit_subsample, 1),
        ("max_fit_values", max_fit_values, 2),
        ("seed", seed, 0),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            raise ValueError(f"PercentileNormalizer: {name} must be an integer >= {low}")
    if norm_mode != NormMode.STATISTICAL:
        for name, value, default in (
            ("statistical_fit", statistical_fit, "batch_bounds"),
            ("clamp", clamp, "both"),
            ("invert", invert, False),
        ):
            if value != default:
                raise ValueError(
                    f"PercentileNormalizer: {name} applies to norm_mode='statistical' only"
                )
    if statistical_fit != "pooled":
        for name, value, default in (
            ("fit_subsample", fit_subsample, 4),
            ("max_fit_values", max_fit_values, 4_000_000),
            ("seed", seed, 0),
        ):
            if value != default:
                raise ValueError(
                    f"PercentileNormalizer: {name} applies to statistical_fit='pooled' only"
                )
    for flag_name, flag in (
        ("per_frame_quantiles", per_frame_quantiles),
        ("joint_channels", joint_channels),
    ):
        if not isinstance(flag, bool):
            raise ValueError(f"PercentileNormalizer: {flag_name} must be a bool")
        if flag and norm_mode != NormMode.PER_FRAME:
            raise ValueError(
                f"PercentileNormalizer: {flag_name} applies to norm_mode='per_frame' only"
            )
    if quantize_levels is not None and (
        isinstance(quantize_levels, bool)
        or not isinstance(quantize_levels, int)
        or quantize_levels < 1
    ):
        raise ValueError(
            "PercentileNormalizer: quantize_levels must be an integer >= 1 or None"
        )
    if freeze_running_bounds_after_frames is not None and (
        isinstance(freeze_running_bounds_after_frames, bool)
        or not isinstance(freeze_running_bounds_after_frames, int)
        or freeze_running_bounds_after_frames < 1
    ):
        raise ValueError("freeze_running_bounds_after_frames must be an integer >= 1 or None")
    if (
        isinstance(running_warmup_frames, bool)
        or not isinstance(running_warmup_frames, int)
        or running_warmup_frames < 0
    ):
        raise ValueError("running_warmup_frames must be an integer >= 0")
    if not 0.0 <= float(quantile_low) < float(quantile_high) <= 1.0:
        raise ValueError("PercentileNormalizer: require 0 <= quantile_low < quantile_high <= 1")

    self.n_channels = int(n_channels)
    self.norm_mode = norm_mode
    self.freeze_running_bounds_after_frames = freeze_running_bounds_after_frames
    self.running_warmup_frames = int(running_warmup_frames)
    self.quantile_low = float(quantile_low)
    self.quantile_high = float(quantile_high)
    self.eps = float(eps)
    self.per_frame_quantiles = per_frame_quantiles
    self.joint_channels = joint_channels
    self.quantize_levels = quantize_levels
    self.statistical_fit = statistical_fit
    self.fit_subsample = fit_subsample
    self.max_fit_values = max_fit_values
    self.seed = seed
    self.clamp = clamp
    self.invert = invert

    super().__init__(
        n_channels=self.n_channels,
        norm_mode=str(norm_mode),
        freeze_running_bounds_after_frames=freeze_running_bounds_after_frames,
        running_warmup_frames=self.running_warmup_frames,
        quantile_low=self.quantile_low,
        quantile_high=self.quantile_high,
        eps=self.eps,
        per_frame_quantiles=self.per_frame_quantiles,
        joint_channels=self.joint_channels,
        quantize_levels=self.quantize_levels,
        statistical_fit=self.statistical_fit,
        fit_subsample=self.fit_subsample,
        max_fit_values=self.max_fit_values,
        seed=self.seed,
        clamp=self.clamp,
        invert=self.invert,
        **kwargs,
    )

    # Per-channel bounds + frame counter persist in state_dict (so warmup /
    # freeze survive a reload) but are deliberately NOT in TRAINABLE_BUFFERS:
    # they are fitted display statistics, and a gradient-learned bound could
    # violate lo < hi and turn normalization into an unconstrained transform.
    self.register_buffer("running_min", torch.full((self.n_channels,), float("nan")))
    self.register_buffer("running_max", torch.full((self.n_channels,), float("nan")))
    self.register_buffer("_norm_frame_count", torch.zeros((), dtype=torch.long))

    # Only the statistical path needs a fit pass; running / per_frame do not.
    self._requires_initial_fit_override = self.norm_mode == NormMode.STATISTICAL
```

##### statistical_initialization

```python
statistical_initialization(input_stream)
```

Fit global per-channel percentile bounds across the dataset.

`statistical_fit="batch_bounds"` keeps the established min-of-batch-lows / max-of-batch-highs accumulation (batch-order sensitive); `"pooled"` takes the quantiles of the pooled, subsampled and capped values once.

Source code in `cuvis_ai/node/normalization.py`

```python
def statistical_initialization(self, input_stream: InputStream) -> None:
    """Fit global per-channel percentile bounds across the dataset.

    ``statistical_fit="batch_bounds"`` keeps the established min-of-batch-lows /
    max-of-batch-highs accumulation (batch-order sensitive); ``"pooled"`` takes the
    quantiles of the pooled, subsampled and capped values once.
    """
    if self.statistical_fit == "pooled":
        self._pooled_fit(input_stream)
        return
    for batch_data in input_stream:
        data = batch_data["data"]
        flat = data.reshape(-1, self.n_channels).float()
        if self.invert:
            flat = -flat
        frame_lo = torch.quantile(flat, self.quantile_low, dim=0)
        frame_hi = torch.quantile(flat, self.quantile_high, dim=0)
        if torch.isnan(self.running_min).any():
            self.running_min.copy_(frame_lo)
            self.running_max.copy_(frame_hi)
        else:
            torch.minimum(self.running_min, frame_lo, out=self.running_min)
            torch.maximum(self.running_max, frame_hi, out=self.running_max)
    if torch.isnan(self.running_min).any():
        raise RuntimeError("PercentileNormalizer.statistical_initialization received no data")
```

`PoissonCubeOcclusionNode`transformcuvis_ai.node.occlusionDeprecated alias of PoissonOcclusionNode with cube-only ports.augnumpystochtrain

#### PoissonCubeOcclusionNode

```python
PoissonCubeOcclusionNode(
    tracking_json_path,
    track_ids,
    occlusion_start_frame,
    occlusion_end_frame,
    fill_color="poisson",
    *,
    input_key=None,
    max_iter=1000,
    tol=1e-06,
    occlusion_shape="bbox",
    bbox_mode="static",
    static_bbox_scale=1.2,
    static_bbox_padding_px=0,
    static_full_width_x=False,
    **kwargs,
)
```

Bases: `PoissonOcclusionNode`

Deprecated alias of PoissonOcclusionNode with cube-only ports.

Source code in `cuvis_ai/node/occlusion.py`

```python
def __init__(
    self,
    tracking_json_path: str,
    track_ids: list[int],
    occlusion_start_frame: int,
    occlusion_end_frame: int,
    fill_color: tuple[float, float, float] | str = "poisson",
    *,
    input_key: str | None = None,
    max_iter: int = 1000,
    tol: float = 1e-6,
    occlusion_shape: str = "bbox",
    bbox_mode: str = "static",
    static_bbox_scale: float = 1.2,
    static_bbox_padding_px: int = 0,
    static_full_width_x: bool = False,
    **kwargs,
) -> None:
    if occlusion_shape not in self._VALID_SHAPES:
        raise ValueError(
            f"occlusion_shape must be one of {self._VALID_SHAPES}, got '{occlusion_shape}'"
        )
    if bbox_mode not in self._VALID_BBOX_MODES:
        raise ValueError(
            f"bbox_mode must be one of {self._VALID_BBOX_MODES}, got '{bbox_mode}'"
        )
    if static_bbox_scale <= 0:
        raise ValueError("static_bbox_scale must be > 0")
    if static_bbox_padding_px < 0:
        raise ValueError("static_bbox_padding_px must be >= 0")
    if int(max_iter) <= 0:
        raise ValueError("max_iter must be > 0")
    if float(tol) <= 0:
        raise ValueError("tol must be > 0")
    if input_key is not None and input_key not in self._INPUT_KEYS:
        raise ValueError(f"input_key must be one of {self._INPUT_KEYS} or None")

    self._use_poisson_fill = False
    if isinstance(fill_color, str):
        if fill_color != "poisson":
            raise ValueError("fill_color string must be exactly 'poisson'")
        self.fill_color: tuple[float, float, float] | str = fill_color
        self._use_poisson_fill = True
    else:
        parsed_fill = tuple(float(c) for c in fill_color)
        if len(parsed_fill) != 3:
            raise ValueError("fill_color tuple must have exactly 3 values")
        if any(c < 0.0 or c > 1.0 for c in parsed_fill):
            raise ValueError("fill_color tuple values must be in [0, 1]")
        self.fill_color = parsed_fill

    self.max_iter = int(max_iter)
    self.tol = float(tol)
    self.input_key = input_key
    self.occlusion_shape = occlusion_shape
    self.bbox_mode = bbox_mode
    self.static_bbox_scale = float(static_bbox_scale)
    self.static_bbox_padding_px = int(static_bbox_padding_px)
    self.static_full_width_x = bool(static_full_width_x)

    super().__init__(
        tracking_json_path=tracking_json_path,
        track_ids=track_ids,
        occlusion_start_frame=occlusion_start_frame,
        occlusion_end_frame=occlusion_end_frame,
        fill_color=self.fill_color,
        input_key=self.input_key,
        max_iter=self.max_iter,
        tol=self.tol,
        occlusion_shape=occlusion_shape,
        bbox_mode=bbox_mode,
        static_bbox_scale=static_bbox_scale,
        static_bbox_padding_px=static_bbox_padding_px,
        static_full_width_x=static_full_width_x,
        **kwargs,
    )

    self._static_bboxes_by_track: dict[int, list[float]] = {}
    if self.occlusion_shape == "bbox" and self.bbox_mode == "static":
        self._static_bboxes_by_track = self._build_static_bboxes_by_track()
        logger.info(
            "PoissonOcclusionNode static bboxes: {} tracks (scale={}, padding_px={})",
            len(self._static_bboxes_by_track),
            self.static_bbox_scale,
            self.static_bbox_padding_px,
        )
```

##### forward

```python
forward(cube, frame_id, **_)
```

Apply cube-only occlusion using the parent implementation.

Source code in `cuvis_ai/node/occlusion.py`

```python
@torch.no_grad()
def forward(
    self,
    cube: torch.Tensor,
    frame_id: torch.Tensor,
    **_,
) -> dict[str, torch.Tensor]:
    """Apply cube-only occlusion using the parent implementation."""
    return super().forward(frame_id=frame_id, cube=cube)
```

`PoissonOcclusionNode`transformcuvis_ai.node.occlusionPure-PyTorch occlusion node for either RGB frames or hyperspectral cubes.augnumpystochtrain

#### PoissonOcclusionNode

```python
PoissonOcclusionNode(
    tracking_json_path,
    track_ids,
    occlusion_start_frame,
    occlusion_end_frame,
    fill_color="poisson",
    *,
    input_key=None,
    max_iter=1000,
    tol=1e-06,
    occlusion_shape="bbox",
    bbox_mode="static",
    static_bbox_scale=1.2,
    static_bbox_padding_px=0,
    static_full_width_x=False,
    **kwargs,
)
```

Bases: `OcclusionNodeBase`

Pure-PyTorch occlusion node for either RGB frames or hyperspectral cubes.

Source code in `cuvis_ai/node/occlusion.py`

```python
def __init__(
    self,
    tracking_json_path: str,
    track_ids: list[int],
    occlusion_start_frame: int,
    occlusion_end_frame: int,
    fill_color: tuple[float, float, float] | str = "poisson",
    *,
    input_key: str | None = None,
    max_iter: int = 1000,
    tol: float = 1e-6,
    occlusion_shape: str = "bbox",
    bbox_mode: str = "static",
    static_bbox_scale: float = 1.2,
    static_bbox_padding_px: int = 0,
    static_full_width_x: bool = False,
    **kwargs,
) -> None:
    if occlusion_shape not in self._VALID_SHAPES:
        raise ValueError(
            f"occlusion_shape must be one of {self._VALID_SHAPES}, got '{occlusion_shape}'"
        )
    if bbox_mode not in self._VALID_BBOX_MODES:
        raise ValueError(
            f"bbox_mode must be one of {self._VALID_BBOX_MODES}, got '{bbox_mode}'"
        )
    if static_bbox_scale <= 0:
        raise ValueError("static_bbox_scale must be > 0")
    if static_bbox_padding_px < 0:
        raise ValueError("static_bbox_padding_px must be >= 0")
    if int(max_iter) <= 0:
        raise ValueError("max_iter must be > 0")
    if float(tol) <= 0:
        raise ValueError("tol must be > 0")
    if input_key is not None and input_key not in self._INPUT_KEYS:
        raise ValueError(f"input_key must be one of {self._INPUT_KEYS} or None")

    self._use_poisson_fill = False
    if isinstance(fill_color, str):
        if fill_color != "poisson":
            raise ValueError("fill_color string must be exactly 'poisson'")
        self.fill_color: tuple[float, float, float] | str = fill_color
        self._use_poisson_fill = True
    else:
        parsed_fill = tuple(float(c) for c in fill_color)
        if len(parsed_fill) != 3:
            raise ValueError("fill_color tuple must have exactly 3 values")
        if any(c < 0.0 or c > 1.0 for c in parsed_fill):
            raise ValueError("fill_color tuple values must be in [0, 1]")
        self.fill_color = parsed_fill

    self.max_iter = int(max_iter)
    self.tol = float(tol)
    self.input_key = input_key
    self.occlusion_shape = occlusion_shape
    self.bbox_mode = bbox_mode
    self.static_bbox_scale = float(static_bbox_scale)
    self.static_bbox_padding_px = int(static_bbox_padding_px)
    self.static_full_width_x = bool(static_full_width_x)

    super().__init__(
        tracking_json_path=tracking_json_path,
        track_ids=track_ids,
        occlusion_start_frame=occlusion_start_frame,
        occlusion_end_frame=occlusion_end_frame,
        fill_color=self.fill_color,
        input_key=self.input_key,
        max_iter=self.max_iter,
        tol=self.tol,
        occlusion_shape=occlusion_shape,
        bbox_mode=bbox_mode,
        static_bbox_scale=static_bbox_scale,
        static_bbox_padding_px=static_bbox_padding_px,
        static_full_width_x=static_full_width_x,
        **kwargs,
    )

    self._static_bboxes_by_track: dict[int, list[float]] = {}
    if self.occlusion_shape == "bbox" and self.bbox_mode == "static":
        self._static_bboxes_by_track = self._build_static_bboxes_by_track()
        logger.info(
            "PoissonOcclusionNode static bboxes: {} tracks (scale={}, padding_px={})",
            len(self._static_bboxes_by_track),
            self.static_bbox_scale,
            self.static_bbox_padding_px,
        )
```

##### forward

```python
forward(frame_id, rgb_image=None, cube=None, **_)
```

Occlude either the provided RGB batch or cube batch for the current frame.

Source code in `cuvis_ai/node/occlusion.py`

```python
@torch.no_grad()
def forward(
    self,
    frame_id: torch.Tensor,
    rgb_image: torch.Tensor | None = None,
    cube: torch.Tensor | None = None,
    **_,
) -> dict[str, torch.Tensor]:
    """Occlude either the provided RGB batch or cube batch for the current frame."""
    if self.input_key == "rgb_image":
        if rgb_image is None:
            raise ValueError(
                "PoissonOcclusionNode configured for rgb_image but none was provided"
            )
        return self._forward_tensor(data=rgb_image, output_key="rgb_image", frame_id=frame_id)

    if self.input_key == "cube":
        if cube is None:
            raise ValueError("PoissonOcclusionNode configured for cube but none was provided")
        return self._forward_tensor(data=cube, output_key="cube", frame_id=frame_id)

    if (rgb_image is None) and (cube is None):
        raise ValueError("PoissonOcclusionNode requires exactly one input: rgb_image or cube")
    if (rgb_image is not None) and (cube is not None):
        raise ValueError("PoissonOcclusionNode accepts either rgb_image or cube, not both")

    if rgb_image is not None:
        return self._forward_tensor(data=rgb_image, output_key="rgb_image", frame_id=frame_id)

    assert cube is not None
    return self._forward_tensor(data=cube, output_key="cube", frame_id=frame_id)
```

`QuantileBinaryDecider`transformcuvis_ai.node.deciders.binary_deciderQuantile-based thresholding node operating on BHWC logits or scores.calibclassnumpypost

#### QuantileBinaryDecider

```python
QuantileBinaryDecider(
    quantile=0.995, reduce_dims=None, **kwargs
)
```

Bases: `BinaryDecider`

Quantile-based thresholding node operating on BHWC logits or scores.

This decider computes a tensor-valued threshold per batch item using the requested quantile over one or more non-batch dimensions, then produces a binary mask where values greater than or equal to that threshold are marked as anomalies. Useful for adaptive thresholding when score distributions vary across batches.

Parameters:

| Name          | Type            | Description                                                                                                                                                                             | Default                                                                                                                                                                                                             |
| ------------- | --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `quantile`    | `float`         | Quantile in the closed interval [0, 1] used for the threshold computation (default: 0.995). Higher values (e.g., 0.99, 0.995) are typical for anomaly detection to capture rare events. | `0.995`                                                                                                                                                                                                             |
| `reduce_dims` | \`Sequence[int] | None\`                                                                                                                                                                                  | Axes (relative to the input tensor) over which to compute the quantile. When None (default), all non-batch dimensions (H, W, C) are reduced. For per-channel thresholds, use reduce_dims=[1, 2] (reduce H, W only). |

Notes

The quantile is also an optional input of shape `[1]`: a value on the port replaces the hparam for that call only, so a GUI slider needs no pipeline reload and the yaml keeps the hparam.

:meth:`calibrate` fits the F1 optimum unless the trainrun's calibration block, handed in as `objective`, names a target: `"precision"` or `"recall"` with a `target` in [0, 1]. The node flags pixels in every frame, so it serves the `"pixels"` level only.

Examples:

```pycon
>>> from cuvis_ai.node.deciders.binary_decider import QuantileBinaryDecider
>>> import torch
>>>
>>> # Create quantile-based decider (99.5th percentile)
>>> decider = QuantileBinaryDecider(quantile=0.995)
>>>
>>> # Apply to anomaly scores
>>> scores = torch.randn(4, 256, 256, 1)  # [B, H, W, C]
>>> output = decider.forward(logits=scores)
>>> decisions = output["decisions"]  # [4, 256, 256, 1] boolean mask
>>>
>>> # Per-channel thresholding (reduce H, W only)
>>> decider_perchannel = QuantileBinaryDecider(
...     quantile=0.99,
...     reduce_dims=[1, 2],  # Compute threshold per channel
... )
```

See Also

BinaryDecider : Fixed threshold decisioning

Source code in `cuvis_ai/node/deciders/binary_decider.py`

```python
def __init__(
    self,
    quantile: float = 0.995,
    reduce_dims: Sequence[int] | None = None,
    **kwargs,
) -> None:
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"Quantile must be within [0.0, 1.0]; received quantile={quantile}")
    self.quantile = float(quantile)
    self.reduce_dims = (
        tuple(int(dim) for dim in reduce_dims) if reduce_dims is not None else None
    )
    # Forward init params so Serializable records them for config serialization
    super().__init__(quantile=self.quantile, reduce_dims=self.reduce_dims, **kwargs)
```

##### calibration_scores

```python
calibration_scores(scores)
```

The raw scores, once `reduce_dims` is a rule the per-frame sweep reproduces.

Raises: CalibrationError: `reduce_dims` keeps a real (size > 1) non-batch axis out of the quantile; the sweep probes one quantile per frame over all non-batch dims and cannot reproduce that rule.

Source code in `cuvis_ai/node/deciders/binary_decider.py`

```python
def calibration_scores(self, scores: Tensor) -> Tensor:
    """The raw scores, once ``reduce_dims`` is a rule the per-frame sweep reproduces.

    Raises:
        CalibrationError: ``reduce_dims`` keeps a real (size > 1) non-batch axis out of
            the quantile; the sweep probes one quantile per frame over all non-batch
            dims and cannot reproduce that rule.
    """
    kept = [
        dim
        for dim in range(1, scores.dim())
        if dim not in resolve_reduce_dims(self.reduce_dims, scores.dim())
        and scores.shape[dim] > 1
    ]
    if kept:
        raise threshold_search.CalibrationError(
            f"{type(self).__name__} reduce_dims={self.reduce_dims!r} keeps axes {kept} of "
            f"shape {tuple(scores.shape)} out of the quantile; calibration sweeps one "
            "quantile per frame over all non-batch dims and cannot reproduce that rule"
        )
    return scores
```

##### forward

```python
forward(logits, *, quantile=None, **_)
```

Apply quantile-based thresholding to produce binary decisions.

Computes per-batch thresholds using the specified quantile over reduce_dims, then classifies values >= threshold as anomalies.

Parameters:

| Name       | Type     | Description                                        | Default                                                                 |
| ---------- | -------- | -------------------------------------------------- | ----------------------------------------------------------------------- |
| `logits`   | `Tensor` | Input logits or anomaly scores, shape (B, H, W, C) | *required*                                                              |
| `quantile` | \`Tensor | None\`                                             | Quantile for this call, shape [1], within [0, 1]; None uses the hparam. |

Returns:

| Type                | Description                                                                          |
| ------------------- | ------------------------------------------------------------------------------------ |
| `dict[str, Tensor]` | Dictionary containing: "decisions" : Tensor Binary decision mask, shape (B, H, W, 1) |

Raises:

| Type         | Description                                                                                       |
| ------------ | ------------------------------------------------------------------------------------------------- |
| `ValueError` | A quantile input of another shape than [1], or a value that is not finite or lies outside [0, 1]. |

Source code in `cuvis_ai/node/deciders/binary_decider.py`

```python
def forward(
    self, logits: Tensor, *, quantile: Tensor | None = None, **_: Any
) -> dict[str, Tensor]:
    """Apply quantile-based thresholding to produce binary decisions.

    Computes per-batch thresholds using the specified quantile over reduce_dims,
    then classifies values >= threshold as anomalies.

    Parameters
    ----------
    logits : Tensor
        Input logits or anomaly scores, shape (B, H, W, C)
    quantile : Tensor | None
        Quantile for this call, shape [1], within [0, 1]; ``None`` uses the hparam.

    Returns
    -------
    dict[str, Tensor]
        Dictionary containing:

        - "decisions" : Tensor
            Binary decision mask, shape (B, H, W, 1)

    Raises
    ------
    ValueError
        A ``quantile`` input of another shape than [1], or a value that is not finite or
        lies outside [0, 1].
    """
    q = call_threshold("quantile", quantile, self.quantile)
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"quantile input must be within [0, 1], got {q!r}")
    tensor = logits
    dims = resolve_reduce_dims(self.reduce_dims, tensor.dim())

    if len(dims) == 1:
        threshold = torch.quantile(
            tensor,
            q,
            dim=dims[0],
            keepdim=True,
        )
    else:
        dims_to_keep = tuple(i for i in range(tensor.dim()) if i not in dims)
        sizes_keep = [tensor.size(i) for i in dims_to_keep]
        flattened = tensor.permute(*dims_to_keep, *dims).reshape(*sizes_keep, -1)
        broadcast_shape = [1 if i in dims else tensor.size(i) for i in range(tensor.dim())]
        threshold = torch.quantile(flattened, q, dim=-1).reshape(broadcast_shape)

    decisions = (tensor >= threshold).to(torch.bool)
    return {"decisions": decisions}
```

`RFDETRScoreMap`rfdetr[↗](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr "Open plugin repo")transformcuvis_ai_rfdetr.node.rfdetr_score_mapScore map `[B, H, W, 1]` from the raw outputs of :class:`RFDETRTrainable`.anompostsegtorch

Score map `[B, H, W, 1]` from the raw outputs of :class:`RFDETRTrainable`.

Inputs

| Port                   | Dtype     | Shape              | Description                                                                                   |
| ---------------------- | --------- | ------------------ | --------------------------------------------------------------------------------------------- |
| `outputs`              | `any`     | `any`              | Raw RF-DETR outputs of the live weights (RFDETRTrainable.outputs), with pred_masks.           |
| `ema_outputs` optional | `any`     | `any`              | Raw RF-DETR outputs of the EMA weights (RFDETRTrainable.ema_outputs).                         |
| `reference`            | `float32` | `[-1, -1, -1, -1]` | The training node's input image [B, H, W, C]; only its batch size, height and width are read. |

Outputs

| Port     | Dtype     | Shape             | Description                                                                                                     |
| -------- | --------- | ----------------- | --------------------------------------------------------------------------------------------------------------- |
| `scores` | `float32` | `[-1, -1, -1, 1]` | Per-pixel instance-mask score map \[B, H, W, 1\]: max(mask_i * confidence_i) over kept instances, background 0. |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr/tree/v0.7.0)

`ROIZoomNode`transformcuvis_ai.node.compositingCrop a region defined by a bbox and resize it to a fixed output frame.imgnumpypre

#### ROIZoomNode

```python
ROIZoomNode(
    zoom_height=320,
    zoom_width=320,
    bg_color=(0.0, 0.0, 0.0),
    **kwargs,
)
```

Bases: `Node`

Crop a region defined by a bbox and resize it to a fixed output frame.

Emits one RGB frame per input frame at `(zoom_height, zoom_width)`. When `valid` is provided and equals `0` for a frame, the output is a solid `bg_color` frame.

Parameters:

| Name          | Type                         | Description                                            | Default           |
| ------------- | ---------------------------- | ------------------------------------------------------ | ----------------- |
| `zoom_height` | `int`                        | Output frame dimensions in pixels. Defaults 320 x 320. | `320`             |
| `zoom_width`  | `int`                        | Output frame dimensions in pixels. Defaults 320 x 320. | `320`             |
| `bg_color`    | `tuple[float, float, float]` | Background RGB (in [0, 1]) used when valid == 0.       | `(0.0, 0.0, 0.0)` |

Source code in `cuvis_ai/node/compositing.py`

```python
def __init__(
    self,
    zoom_height: int = 320,
    zoom_width: int = 320,
    bg_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
    **kwargs: Any,
) -> None:
    if zoom_height < 8 or zoom_width < 8:
        raise ValueError("zoom dimensions must be >= 8 px")
    if len(bg_color) != 3:
        raise ValueError("bg_color must have 3 channels")

    self.zoom_height = int(zoom_height)
    self.zoom_width = int(zoom_width)
    self.bg_color = tuple(float(c) for c in bg_color)

    super().__init__(
        zoom_height=self.zoom_height,
        zoom_width=self.zoom_width,
        bg_color=self.bg_color,
        **kwargs,
    )
```

`RangeAverageFalseRGBSelector`transformcuvis_ai.node.channel_selectorRange-based false RGB selection by averaging bands per channel.dim-redhsinumpypre

#### RangeAverageFalseRGBSelector

```python
RangeAverageFalseRGBSelector(
    red_range=(580.0, 650.0),
    green_range=(500.0, 580.0),
    blue_range=(420.0, 500.0),
    **kwargs,
)
```

Bases: `ChannelSelectorBase`

Range-based false RGB selection by averaging bands per channel.

For each output channel (R/G/B), all spectral bands within the configured wavelength range are averaged per pixel. Channels with no matching bands are filled with zeros.

Parameters:

| Name          | Type                  | Description                                                                                                                                     | Default          |
| ------------- | --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- |
| `red_range`   | `tuple[float, float]` | Inclusive wavelength range for red channel in nanometers.                                                                                       | `(580.0, 650.0)` |
| `green_range` | `tuple[float, float]` | Inclusive wavelength range for green channel in nanometers.                                                                                     | `(500.0, 580.0)` |
| `blue_range`  | `tuple[float, float]` | Inclusive wavelength range for blue channel in nanometers.                                                                                      | `(420.0, 500.0)` |
| `**kwargs`    | `Any`                 | ChannelSelectorBase settings (norm_mode, apply_gamma, ...); normalize_output=False returns the three averaged bands without rescaling or gamma. | `{}`             |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    red_range: tuple[float, float] = (580.0, 650.0),
    green_range: tuple[float, float] = (500.0, 580.0),
    blue_range: tuple[float, float] = (420.0, 500.0),
    **kwargs: Any,
) -> None:
    for name, rng in {
        "red_range": red_range,
        "green_range": green_range,
        "blue_range": blue_range,
    }.items():
        if len(rng) != 2 or rng[0] > rng[1]:
            raise ValueError(f"{name} must be (min_nm, max_nm) with min_nm <= max_nm")

    super().__init__(
        red_range=red_range, green_range=green_range, blue_range=blue_range, **kwargs
    )
    self.red_range = red_range
    self.green_range = green_range
    self.blue_range = blue_range

    # Static channel range boundaries [3, 2]; buffer so .to(device) moves it.
    self.register_buffer(
        "_ranges",
        torch.tensor(
            [
                [red_range[0], red_range[1]],
                [green_range[0], green_range[1]],
                [blue_range[0], blue_range[1]],
            ],
            dtype=torch.float32,
        ),
    )
    # Wavelength-dependent channel weights; lazily computed on first forward.
    self.register_buffer("_avg_weights", None, persistent=False)
    self.register_buffer("_avg_mask", None, persistent=False)
    self._cached_wl_key: tuple[float, ...] | None = None
```

##### forward

```python
forward(cube, wavelengths, context=None, **_)
```

Average spectral bands inside RGB ranges and compose normalized RGB.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def forward(
    self,
    cube: torch.Tensor,
    wavelengths: Any,
    context: Context | None = None,  # noqa: ARG002
    **_: Any,
) -> dict[str, Any]:
    """Average spectral bands inside RGB ranges and compose normalized RGB."""
    wavelengths_t = _wavelengths_tensor(wavelengths, cube.device)

    # Vectorized channel averaging:
    # cube [B,H,W,C] and weights [3,C] -> rgb [B,H,W,3]
    rgb = self._compute_raw_rgb(cube, wavelengths)
    rgb = self._normalize_rgb(rgb)

    channel_indices = [
        torch.where(self._avg_mask[i])[0].tolist() for i in range(self._avg_mask.shape[0])
    ]
    channel_names = ["red", "green", "blue"]
    missing_channels = [
        channel_names[i] for i, indices in enumerate(channel_indices) if len(indices) == 0
    ]

    band_info = {
        "strategy": "range_average_false_rgb",
        "band_indices": channel_indices,  # [R, G, B]
        "band_wavelengths_nm": [wavelengths_t[idxs].tolist() for idxs in channel_indices],
        "ranges_nm": {
            "red": [float(self.red_range[0]), float(self.red_range[1])],
            "green": [float(self.green_range[0]), float(self.green_range[1])],
            "blue": [float(self.blue_range[0]), float(self.blue_range[1])],
        },
        "aggregation": "mean",
        "missing_channels": missing_channels,
        "normalized_output": self.normalize_output,
    }
    return {"rgb_image": rgb, "band_info": band_info}
```

`RgbLabelToClassIndex`cuvis_ai_inspecscrap[↗](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap "Open plugin repo")transformcuvis_ai_inspecscrap.node.labelsMap a colorized RGB label map to integer paper-class targets (fail-closed).classmaskpre

Map a colorized RGB label map to integer paper-class targets (fail-closed).

Inputs

| Port        | Dtype | Shape             | Description                                                      |
| ----------- | ----- | ----------------- | ---------------------------------------------------------------- |
| `label_rgb` | `any` | `[-1, -1, -1, 3]` | Colorized label map [B, H, W, 3], uint8 [0,255] or float32 [0,1] |

Outputs

| Port      | Dtype   | Shape          | Description                                                        |
| --------- | ------- | -------------- | ------------------------------------------------------------------ |
| `targets` | `int64` | `[-1, -1, -1]` | Per-pixel class index [B, H, W]; background/unknown = ignore_index |

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-inspecscrap/tree/v0.4.0)

`SAVISelector`transformcuvis_ai.node.channel_selectorSoil Adjusted Vegetation Index renderer.dim-redhsinumpyonnxpre

#### SAVISelector

```python
SAVISelector(
    red_nm=660.0,
    nir_nm=800.0,
    soil_factor=0.5,
    colormap_min=-1.0,
    colormap_max=1.0,
    eps=1e-06,
    **kwargs,
)
```

Bases: `_VegetationIndexBase`

Soil Adjusted Vegetation Index renderer.

Computes `(1 + L) * (NIR - Red) / (NIR + Red + L)` over bands resolved by nearest sensor wavelength, where `L` is the soil-brightness correction. The raw index map is returned via `index_image` and `rgb_image` carries an HSV colour-mapped render.

The additive `L` constant is only meaningful for reflectance in [0, 1]; feed reflectance-calibrated cubes, not raw radiance/DN.

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(
    self,
    red_nm: float = 660.0,
    nir_nm: float = 800.0,
    soil_factor: float = 0.5,
    colormap_min: float = -1.0,
    colormap_max: float = 1.0,
    eps: float = 1.0e-6,
    **kwargs: Any,
) -> None:
    super().__init__(
        band_nm={"red": red_nm, "nir": nir_nm},
        colormap_min=colormap_min,
        colormap_max=colormap_max,
        eps=eps,
        red_nm=float(red_nm),
        nir_nm=float(nir_nm),
        soil_factor=float(soil_factor),
        **kwargs,
    )
    self.red_nm = float(red_nm)
    self.nir_nm = float(nir_nm)
    self.soil_factor = float(soil_factor)
```

##### index_name

```python
index_name
```

Canonical SAVI strategy name.

`SIMCADecision`transformcuvis_ai.node.deciders.simca_decisionCombine a score distance and an orthogonal distance into one decision (DD-SIMCA).anomclassonnxpoststatefultorch

#### SIMCADecision

```python
SIMCADecision(alpha=0.01, **kwargs)
```

Bases: `Node`

Combine a score distance and an orthogonal distance into one decision (DD-SIMCA).

Each distance `u` of normal data is modeled as a scaled chi-square variable, `N u / u0 ~ chi2(N)`. The statistical fit estimates both parameters per distance by the method of moments: `u0` is the mean and `N = 2 (u0 / sd)^2`, rounded and kept within 1 to 250. The combined distance

```text
``f = N_h h / h0 + N_q q / q0``
```

then follows `chi2(N_h + N_q)` for normal pixels, as far as the two distances are independent, and a pixel is flagged when `f` exceeds the `1 - alpha` quantile of that distribution. `alpha` is the share of normal pixels the limit gives up: at 0.01 one normal pixel in a hundred is flagged.

`combined_distance` is the anomaly score (larger is more anomalous) and works without the limit, for a ranking metric or for an empirical limit read from normal frames the fit has not seen (`ScoreThreshold` on `combined_distance` in place of `decisions`).

The node takes any two non-negative distances, so a different model of normal can supply either. The fit must see normal data only. The limit is recomputed from `alpha` whenever weights are loaded, so changing `alpha` in a saved pipeline changes the decisions without a new fit.

Parameters:

| Name    | Type    | Description                                                  | Default |
| ------- | ------- | ------------------------------------------------------------ | ------- |
| `alpha` | `float` | Significance level, strictly between 0 and 1 (default 0.01). | `0.01`  |

References

Pomerantsev, A. L., and Rodionova, O. Ye. (2014). Concept and role of extreme objects in PCA/SIMCA. Journal of Chemometrics, 28, 429-438.

Source code in `cuvis_ai/node/deciders/simca_decision.py`

```python
def __init__(self, alpha: float = 0.01, **kwargs: Any) -> None:
    self.alpha = _valid_alpha(alpha)

    super().__init__(alpha=self.alpha, **kwargs)

    for name in ("h0", "n_h", "q0", "n_q", "threshold"):
        self.register_buffer(name, torch.ones((), dtype=torch.float32))
```

##### statistical_initialization

```python
statistical_initialization(input_stream)
```

Fit the scaled chi-square parameters of both distances on normal data.

Parameters:

| Name           | Type          | Description                                                     | Default    |
| -------------- | ------------- | --------------------------------------------------------------- | ---------- |
| `input_stream` | `InputStream` | Batches keyed by input port name, each carrying both distances. | *required* |

Raises:

| Type         | Description                                                                                     |
| ------------ | ----------------------------------------------------------------------------------------------- |
| `ValueError` | The stream holds no pixels, a distance is not finite, or a distance is not positive on average. |

Source code in `cuvis_ai/node/deciders/simca_decision.py`

```python
def statistical_initialization(self, input_stream: InputStream) -> None:
    """Fit the scaled chi-square parameters of both distances on normal data.

    Parameters
    ----------
    input_stream : InputStream
        Batches keyed by input port name, each carrying both distances.

    Raises
    ------
    ValueError
        The stream holds no pixels, a distance is not finite, or a distance is not
        positive on average.
    """
    # A refit that raises must not leave the earlier limits in use.
    self._statistically_initialized = False
    accumulator: WelfordAccumulator | None = None
    for batch in input_stream:
        score = batch.get("score_distance")
        orthogonal = batch.get("orthogonal_distance")
        if score is None or orthogonal is None:
            continue
        _require_same_shape(score, orthogonal)
        pair = torch.stack((score.reshape(-1), orthogonal.reshape(-1)), dim=1)
        if accumulator is None:
            # On the stream's device: the accumulator merges each batch into its own buffers.
            accumulator = WelfordAccumulator(2, dtype=torch.float64).to(pair.device)
        accumulator.update(pair)

    if accumulator is None or accumulator.count < 2:
        raise ValueError("SIMCADecision received no pixels to fit on (it needs at least two).")

    mean = accumulator.mean
    variance = accumulator.var
    if not (torch.isfinite(mean).all() and torch.isfinite(variance).all()):
        raise ValueError(
            "SIMCADecision found non-finite distances in the fit data; check the upstream "
            "nodes for NaN or inf."
        )
    # The node stores the means in float32 and divides by them: a mean above zero in the
    # float64 statistics can be zero there.
    scale = mean.to(self.h0.dtype)
    for index, port in enumerate(_DISTANCE_PORTS):
        if scale[index] <= 0:
            raise ValueError(
                f"SIMCADecision: `{port}` is not positive in float32 on the fit data (mean "
                f"{mean[index].item():.3g}), so it cannot be scaled. A residual that is "
                "zero everywhere usually means the subspace spans the whole data space; "
                "lower the number of components."
            )

    # No spread gives an infinite estimate, which the reference convention sets to 1.
    dof = 2.0 * mean.square() / variance
    dof = torch.where(torch.isfinite(dof), dof, torch.ones_like(dof))
    dof = dof.round().clamp(_MIN_DOF, _MAX_DOF)

    self.h0.copy_(scale[0])
    self.q0.copy_(scale[1])
    self.n_h.copy_(dof[0].to(self.n_h.dtype))
    self.n_q.copy_(dof[1].to(self.n_q.dtype))
    self._refresh_threshold()
    self._statistically_initialized = True
```

##### forward

```python
forward(score_distance, orthogonal_distance, **_)
```

Return the combined distance and the decision at `alpha`.

Parameters:

| Name                  | Type     | Description                                       | Default    |
| --------------------- | -------- | ------------------------------------------------- | ---------- |
| `score_distance`      | `Tensor` | Distance inside the model of normal [B, H, W, 1]. | *required* |
| `orthogonal_distance` | `Tensor` | Distance off the model of normal [B, H, W, 1].    | *required* |

Returns:

| Type                | Description                                                          |
| ------------------- | -------------------------------------------------------------------- |
| `dict[str, Tensor]` | combined_distance (float32) and decisions (bool), each [B, H, W, 1]. |

Source code in `cuvis_ai/node/deciders/simca_decision.py`

```python
def forward(
    self, score_distance: Tensor, orthogonal_distance: Tensor, **_: Any
) -> dict[str, Tensor]:
    """Return the combined distance and the decision at ``alpha``.

    Parameters
    ----------
    score_distance : Tensor
        Distance inside the model of normal [B, H, W, 1].
    orthogonal_distance : Tensor
        Distance off the model of normal [B, H, W, 1].

    Returns
    -------
    dict[str, Tensor]
        ``combined_distance`` (float32) and ``decisions`` (bool), each [B, H, W, 1].
    """
    if not self._statistically_initialized:
        raise RuntimeError(
            "SIMCADecision is not fitted. Run statistical_initialization() on normal data "
            "first."
        )

    _require_same_shape(score_distance, orthogonal_distance)
    # Divided by the fitted mean first, so a large distance cannot overflow float32 before
    # its scale cancels.
    score_term = score_distance.float() / self.h0 * self.n_h
    combined = score_term + orthogonal_distance.float() / self.q0 * self.n_q
    # Only a finite distance at or below the limit passes: NaN and infinity of either sign
    # say nothing about resemblance to the product.
    accepted = torch.isfinite(combined) & (combined <= self.threshold)
    return {"combined_distance": combined, "decisions": ~accepted}
```

`SamShellGate`rfdetr[↗](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr "Open plugin repo")transformcuvis_ai_rfdetr.node.sam_shell_gateKeep score-map pixels only where the spectral angle to the reference is \<= threshold_deg.hsisegtorch

Keep score-map pixels only where the spectral angle to the reference is \<= threshold_deg.

Inputs

| Port     | Dtype     | Shape              | Description                               |
| -------- | --------- | ------------------ | ----------------------------------------- |
| `cube`   | `float32` | `[-1, -1, -1, -1]` | Hyperspectral cube [B, H, W, C].          |
| `scores` | `float32` | `[-1, -1, -1, 1]`  | Shell score map [B, H, W, 1] to be gated. |

Outputs

| Port     | Dtype     | Shape             | Description                                                    |
| -------- | --------- | ----------------- | -------------------------------------------------------------- |
| `scores` | `float32` | `[-1, -1, -1, 1]` | Gated score map \[B, H, W, 1\]: input where angle\<=T, else 0. |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr/tree/v0.7.0)

`SaturatedPixelDetector`transformcuvis_ai.node.preprocessorsFlag pixels whose channels reach the sensor saturation value.hsionnxpretorch

#### SaturatedPixelDetector

```python
SaturatedPixelDetector(
    saturation_value=1.0, mask_threshold=0.0, **kwargs
)
```

Bases: `Node`

Flag pixels whose channels reach the sensor saturation value.

For every pixel the node computes the fraction of bands that sit at or above `saturation_value` and exposes it as a per-pixel `scores` map. A boolean `decisions` mask marks pixels whose saturated-band fraction exceeds `mask_threshold`.

Parameters:

| Name               | Type    | Description                                                                                                                                                | Default |
| ------------------ | ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `saturation_value` | `float` | Reflectance/intensity level at which a band counts as saturated. Bands with cube >= saturation_value are saturated. Default: 1.0                           | `1.0`   |
| `mask_threshold`   | `float` | Threshold on the saturated-band fraction. Pixels with scores > mask_threshold are flagged in decisions. Default: 0.0 (any saturated band flags the pixel). | `0.0`   |

Examples:

```pycon
>>> detector = SaturatedPixelDetector(saturation_value=1.0, mask_threshold=0.0)
>>> cube = torch.rand(2, 8, 8, 16)
>>> out = detector.forward(cube=cube)
>>> out["scores"].shape, out["decisions"].shape
(torch.Size([2, 8, 8, 1]), torch.Size([2, 8, 8, 1]))
```

Source code in `cuvis_ai/node/preprocessors.py`

```python
def __init__(
    self,
    saturation_value: float = 1.0,
    mask_threshold: float = 0.0,
    **kwargs: Any,
) -> None:
    self.saturation_value = float(saturation_value)
    self.mask_threshold = float(mask_threshold)
    super().__init__(
        saturation_value=self.saturation_value,
        mask_threshold=self.mask_threshold,
        **kwargs,
    )
```

##### forward

```python
forward(cube, **_)
```

Compute the per-pixel saturated-band fraction and saturation mask.

Parameters:

| Name   | Type     | Description                            | Default    |
| ------ | -------- | -------------------------------------- | ---------- |
| `cube` | `Tensor` | Input hyperspectral cube [B, H, W, C]. | *required* |

Returns:

| Type                | Description                                                        |
| ------------------- | ------------------------------------------------------------------ |
| `dict[str, Tensor]` | {"scores": Tensor [B, H, W, 1], "decisions": Tensor [B, H, W, 1]}. |

Source code in `cuvis_ai/node/preprocessors.py`

```python
@torch.no_grad()
def forward(self, cube: Tensor, **_: Any) -> dict[str, Tensor]:
    """Compute the per-pixel saturated-band fraction and saturation mask.

    Parameters
    ----------
    cube : Tensor
        Input hyperspectral cube ``[B, H, W, C]``.

    Returns
    -------
    dict[str, Tensor]
        ``{"scores": Tensor [B, H, W, 1], "decisions": Tensor [B, H, W, 1]}``.
    """
    scores = (cube >= self.saturation_value).float().mean(dim=-1, keepdim=True)
    decisions = scores > self.mask_threshold
    return {"scores": scores, "decisions": decisions}
```

`SavitzkyGolay`transformcuvis_ai.node.pretreatments.savitzky_golaySavitzky-Golay smoothing / derivative filter over the spectral axis.hsipretorch

#### SavitzkyGolay

```python
SavitzkyGolay(
    window_length=11,
    polyorder=2,
    deriv=0,
    delta=1.0,
    mode="nearest",
    **kwargs,
)
```

Bases: `Node`

Savitzky-Golay smoothing / derivative filter over the spectral axis.

A polynomial of degree `polyorder` is least-squares fitted within a sliding window of `window_length` bands; the fitted value (or its `deriv`-th derivative) replaces the centre band. Coefficients are built once via :func:`scipy.signal.savgol_coeffs` and applied with a single `conv1d` along the channel axis.

Notes

The SciPy coefficients are convolution-oriented, while `torch` `conv1d` is a cross-correlation; the kernel is therefore stored already flipped so the result matches `scipy.signal.savgol_filter(..., mode="nearest")` on the interior. This filter does not reproduce SciPy's `mode="interp"` boundary handling.

Sample spacing (`deriv > 0` only)

A Savitzky-Golay kernel is a fixed convolution, so it assumes uniform band spacing. When the optional `wavelengths` port is connected, the effective spacing is taken from it (the median of the band steps) and the derivative is rescaled accordingly, so the `delta` parameter is only used as a fallback when `wavelengths` is absent. If the bands are not uniformly spaced, a single kernel cannot be exact and a warning is emitted; use :class:`~cuvis_ai.node.pretreatments.spectral_derivative.SpectralDerivative` for a coordinate-aware derivative.

Parameters:

| Name            | Type    | Description                                                                                                  | Default     |
| --------------- | ------- | ------------------------------------------------------------------------------------------------------------ | ----------- |
| `window_length` | `int`   | Length of the filter window in bands; must be odd (default: 11).                                             | `11`        |
| `polyorder`     | `int`   | Order of the fitted polynomial, 0 or more; must be less than window_length (default: 2).                     | `2`         |
| `deriv`         | `int`   | Order of the derivative to compute; 0 smooths (default: 0).                                                  | `0`         |
| `delta`         | `float` | Fallback sample spacing in nm, used for deriv > 0 when the wavelengths port is not connected (default: 1.0). | `1.0`       |
| `mode`          | `str`   | Boundary handling: "nearest" (replicate), "mirror" (reflect), or "constant" (zero pad) (default: "nearest"). | `'nearest'` |

Source code in `cuvis_ai/node/pretreatments/savitzky_golay.py`

```python
def __init__(
    self,
    window_length: int = 11,
    polyorder: int = 2,
    deriv: int = 0,
    delta: float = 1.0,
    mode: str = "nearest",
    **kwargs,
) -> None:
    self.window_length = int(window_length)
    if self.window_length % 2 == 0:
        raise ValueError(f"window_length must be odd, got {self.window_length}")
    self.polyorder = int(polyorder)
    if self.polyorder < 0:
        # a polynomial without a term fits nothing: the filter returned zeros
        raise ValueError(f"polyorder must be >= 0, got {self.polyorder}")
    self.deriv = int(deriv)
    self.delta = float(delta)
    self.mode = str(mode)
    if self.mode not in _PAD_MODE:
        raise ValueError(f"mode must be one of {sorted(_PAD_MODE)}, got {self.mode!r}")
    super().__init__(
        window_length=self.window_length,
        polyorder=self.polyorder,
        deriv=self.deriv,
        delta=self.delta,
        mode=self.mode,
        **kwargs,
    )
    self._pad_mode = _PAD_MODE[self.mode]
    self._pad = self.window_length // 2
    # savgol_coeffs are convolution-oriented; flip for conv1d cross-correlation.
    coefs = savgol_coeffs(
        self.window_length, self.polyorder, deriv=self.deriv, delta=self.delta
    )
    kernel = torch.tensor(coefs, dtype=torch.float32).flip(0).view(1, 1, -1)
    self.register_buffer("coefs", kernel)
```

##### forward

```python
forward(cube, wavelengths=None, **_)
```

Apply the Savitzky-Golay filter along the spectral axis.

Parameters:

| Name          | Type           | Description                                                                                                                                                                             | Default    |
| ------------- | -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `cube`        | `Tensor`       | Input cube in BHWC format.                                                                                                                                                              | *required* |
| `wavelengths` | `array - like` | Band wavelengths in nm. For deriv > 0 the derivative is rescaled to the median band spacing taken from this array (overriding the delta parameter); ignored for smoothing (deriv == 0). | `None`     |

Returns:

| Type                | Description                                          |
| ------------------- | ---------------------------------------------------- |
| `dict[str, Tensor]` | {"cube": filtered} with the same shape as the input. |

Source code in `cuvis_ai/node/pretreatments/savitzky_golay.py`

```python
def forward(self, cube: torch.Tensor, wavelengths=None, **_) -> dict[str, torch.Tensor]:
    """Apply the Savitzky-Golay filter along the spectral axis.

    Parameters
    ----------
    cube : torch.Tensor
        Input cube in BHWC format.
    wavelengths : array-like, optional
        Band wavelengths in nm. For ``deriv > 0`` the derivative is rescaled
        to the median band spacing taken from this array (overriding the
        ``delta`` parameter); ignored for smoothing (``deriv == 0``).

    Returns
    -------
    dict[str, torch.Tensor]
        ``{"cube": filtered}`` with the same shape as the input.
    """
    B, H, W, C = cube.shape
    signal = cube.reshape(B * H * W, 1, C)
    padded = F.pad(signal, (self._pad, self._pad), mode=self._pad_mode)
    kernel = self.coefs.to(dtype=signal.dtype)
    filtered = F.conv1d(padded, kernel).reshape(B, H, W, C)
    if self.deriv > 0 and wavelengths is not None:
        filtered = filtered * self._spacing_rescale(wavelengths, cube)
    return {"cube": filtered}
```

`ScalarMinMaxBandSlice`rfdetr[↗](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr "Open plugin repo")transformcuvis_ai_rfdetr.node.scalar_minmax_bandsliceWhole-cube min-max normalise, then slice the 3 bands nearest `bands_nm` -> [B, H, W, 3].hsipre

Whole-cube min-max normalise, then slice the 3 bands nearest `bands_nm` -> [B, H, W, 3].

Inputs

| Port          | Dtype     | Shape              | Description                                                                                          |
| ------------- | --------- | ------------------ | ---------------------------------------------------------------------------------------------------- |
| `cube`        | `float32` | `[-1, -1, -1, -1]` | Hyperspectral cube [B,H,W,C].                                                                        |
| `wavelengths` | `int32`   | `[-1]`             | Channel wavelengths in nm, shape (C,) as emitted by CU3SDataNode (a [B, C] tensor is also accepted). |

Outputs

| Port        | Dtype     | Shape             | Description                                                                |
| ----------- | --------- | ----------------- | -------------------------------------------------------------------------- |
| `rgb_image` | `float32` | `[-1, -1, -1, 3]` | 3-band scalar-min-max composite [B,H,W,3] in [0,1], band order = bands_nm. |

[View plugin repo (v0.7.0)](https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr/tree/v0.7.0)

`ScoreMapFusion`transformcuvis_ai.node.fusionFuse N score maps of one shape into one map by a fixed elementwise rule (`mode`).anomdiffonnxposttorch

#### ScoreMapFusion

```python
ScoreMapFusion(
    mode="mean", weights=None, beta=None, **kwargs
)
```

Bases: `Node`

Fuse N score maps of one shape into one map by a fixed elementwise rule (`mode`).

Create a fusion node.

Parameters:

| Name      | Type          | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | Default                                                                                                                                                                                                    |
| --------- | ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mode`    | `str`         | "mean" (arithmetic mean), "min" (AND), "max" (OR), "wmean" (weighted mean with weights, normalised to sum to one), "gmean" (geometric mean of the maps floored at 0; its gradient is not finite where a map is exactly 0, so train through mean or softmin instead), "first" (per frame, the first inbound map in connection order that is not all zero; the first map when all are) or "softmin" (the soft minimum -(1/beta) log(sum_i w_i exp(-beta x_i)) with the weights normalised to sum to one, equal by default: at most log(N) / beta above the minimum for equal weights, and the weighted mean as beta goes to 0). | `'mean'`                                                                                                                                                                                                   |
| `weights` | \`list[float] | None\`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | One non-negative weight per inbound map with a positive sum: required for "wmean", optional for "softmin", rejected for the other modes. The count is checked against the inbound maps when the node runs. |
| `beta`    | \`float       | None\`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | Sharpness of the soft minimum (> 0), in the units of the maps; required for "softmin", rejected for the other modes.                                                                                       |

Source code in `cuvis_ai/node/fusion.py`

```python
def __init__(
    self,
    mode: str = "mean",
    weights: list[float] | None = None,
    beta: float | None = None,
    **kwargs: Any,
) -> None:
    """Create a fusion node.

    Parameters
    ----------
    mode : str
        ``"mean"`` (arithmetic mean), ``"min"`` (AND), ``"max"`` (OR), ``"wmean"`` (weighted
        mean with ``weights``, normalised to sum to one), ``"gmean"`` (geometric mean of the
        maps floored at 0; its gradient is not finite where a map is exactly 0, so train
        through ``mean`` or ``softmin`` instead), ``"first"`` (per frame, the first inbound map in connection order
        that is not all zero; the first map when all are) or ``"softmin"`` (the soft minimum
        ``-(1/beta) log(sum_i w_i exp(-beta x_i))`` with the weights normalised to sum to one,
        equal by default: at most ``log(N) / beta`` above the minimum for equal weights, and
        the weighted mean as ``beta`` goes to 0).
    weights : list[float] | None
        One non-negative weight per inbound map with a positive sum: required for
        ``"wmean"``, optional for ``"softmin"``, rejected for the other modes. The count is
        checked against the inbound maps when the node runs.
    beta : float | None
        Sharpness of the soft minimum (> 0), in the units of the maps; required for
        ``"softmin"``, rejected for the other modes.
    """
    if mode not in _SCORE_MODES:
        raise ValueError(f"ScoreMapFusion: mode must be one of {_SCORE_MODES}, got {mode!r}.")
    if mode == "wmean" and not weights:
        raise ValueError("ScoreMapFusion: mode 'wmean' requires weights.")
    if mode in ("wmean", "softmin") and weights is not None:
        if any(float(x) < 0.0 for x in weights) or float(sum(weights)) <= 0.0:
            raise ValueError(
                "ScoreMapFusion: weights must be non-negative with a positive sum."
            )
    elif weights is not None:
        raise ValueError(
            f"ScoreMapFusion: weights are only used with mode 'wmean' or 'softmin', "
            f"not {mode!r}."
        )
    if mode == "softmin":
        if beta is None or not 0.0 < float(beta) < float("inf"):
            raise ValueError(f"ScoreMapFusion: mode 'softmin' requires beta > 0, got {beta!r}.")
    elif beta is not None:
        raise ValueError(
            f"ScoreMapFusion: beta is only used with mode 'softmin', not {mode!r}."
        )
    self.mode = mode
    self.weights = [float(x) for x in weights] if weights is not None else None
    self.beta = float(beta) if beta is not None else None
    super().__init__(mode=self.mode, weights=self.weights, beta=self.beta, **kwargs)
```

##### forward

```python
forward(scores, **_)
```

Return the fused map.

Parameters:

| Name     | Type           | Description | Default                                    |
| -------- | -------------- | ----------- | ------------------------------------------ |
| `scores` | \`list[Tensor] | Tensor\`    | The inbound score maps, one shape for all. |

Returns:

| Type                | Description                                          |
| ------------------- | ---------------------------------------------------- |
| `dict[str, Tensor]` | scores: the fused map, the shape of one inbound map. |

Source code in `cuvis_ai/node/fusion.py`

```python
def forward(self, scores: list[Tensor] | Tensor, **_: Any) -> dict[str, Tensor]:
    """Return the fused map.

    Parameters
    ----------
    scores : list[Tensor] | Tensor
        The inbound score maps, one shape for all.

    Returns
    -------
    dict[str, Tensor]
        ``scores``: the fused map, the shape of one inbound map.
    """
    stack = _stack(scores, "ScoreMapFusion", "score map")  # [N, B, H, W, C]
    if self.mode == "mean":
        out = stack.mean(dim=0)
    elif self.mode == "min":
        out = stack.amin(dim=0)
    elif self.mode == "max":
        out = stack.amax(dim=0)
    elif self.mode == "first":
        out = _first_live(stack, stack.flatten(start_dim=2).ne(0).any(dim=2))
    elif self.mode == "gmean":
        product = stack.clamp_min(0.0).prod(dim=0)
        n = stack.shape[0]
        out = product.sqrt() if n == 2 else product.pow(1.0 / n)
    elif self.mode == "softmin":  # lo - log(sum_i w_i exp(-beta (x_i - lo))) / beta, stable
        w = self._weights(stack.shape[0], stack)
        lo = stack.amin(dim=0)
        out = lo - torch.log((w * torch.exp(-self.beta * (stack - lo))).sum(dim=0)) / self.beta
    else:  # wmean
        out = (stack * self._weights(stack.shape[0], stack)).sum(dim=0)
    return {"scores": out}
```

`ScoreMapSmoothing`transformcuvis_ai.node.spatialSmooth a score map [B, H, W, C] with a Gaussian of `sigma_px` pixels.anomonnxposttorch

#### ScoreMapSmoothing

```python
ScoreMapSmoothing(sigma_px=8.0, **kwargs)
```

Bases: `Node`

Smooth a score map [B, H, W, C] with a Gaussian of `sigma_px` pixels.

Create a Gaussian smoothing of score maps.

Parameters:

| Name       | Type                                                                                    | Description                                                                                                                                                                                        | Default |
| ---------- | --------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `sigma_px` | ``` the Gaussian's standard deviation in pixels (default 8.0); ``0`` passes the map ``` | through. The kernel spans round(4 sigma) pixels on each side and is applied separably; the border is mirrored (OpenCV's BORDER_REFLECT_101), or repeated when the map is narrower than the kernel. | `8.0`   |

Source code in `cuvis_ai/node/spatial.py`

```python
def __init__(self, sigma_px: float = 8.0, **kwargs: Any) -> None:
    """Create a Gaussian smoothing of score maps.

    Parameters
    ----------
    sigma_px : the Gaussian's standard deviation in pixels (default 8.0); ``0`` passes the map
        through. The kernel spans round(4 sigma) pixels on each side and is applied separably;
        the border is mirrored (OpenCV's BORDER_REFLECT_101), or repeated when the map is
        narrower than the kernel.
    """
    if (
        isinstance(sigma_px, bool)
        or not isinstance(sigma_px, (int, float))
        or not 0.0 <= float(sigma_px) < float("inf")
    ):
        raise ValueError(
            f"ScoreMapSmoothing: sigma_px must be a finite number >= 0, got {sigma_px!r}."
        )
    self.sigma_px = float(sigma_px)
    super().__init__(sigma_px=self.sigma_px, **kwargs)
    self.radius = int(round(4.0 * self.sigma_px))
    x = torch.arange(-self.radius, self.radius + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / max(self.sigma_px, 1e-12)) ** 2)
    self.register_buffer("_kernel", k / k.sum(), persistent=False)  # not saved in the .pt
```

##### forward

```python
forward(scores, **_)
```

Return the Gaussian-smoothed map.

Source code in `cuvis_ai/node/spatial.py`

```python
def forward(self, scores: Tensor, **_: Any) -> dict[str, Tensor]:
    """Return the Gaussian-smoothed map."""
    if self.radius == 0:
        return {"scores": scores.clone()}
    b, h, w, c = scores.shape
    x = scores.permute(0, 3, 1, 2).reshape(b * c, 1, h, w)
    k = self._kernel.to(dtype=x.dtype)
    r = self.radius
    mode_w = "reflect" if r < w else "replicate"
    mode_h = "reflect" if r < h else "replicate"
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode=mode_w), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode=mode_h), k.view(1, 1, -1, 1))
    return {"scores": x.reshape(b, c, h, w).permute(0, 2, 3, 1)}
```

`ScoreMapSuppression`transformcuvis_ai.node.mask_opsDown-weight a score map [B, H, W, 1] inside a boolean mask shrunk by `erode_px`.anommaskonnxtorch

#### ScoreMapSuppression

```python
ScoreMapSuppression(weight=1.0, erode_px=4, **kwargs)
```

Bases: `Node`

Down-weight a score map [B, H, W, 1] inside a boolean mask shrunk by `erode_px`.

Create a masked score suppression.

Parameters:

| Name       | Type                                                                                    | Description                                                                                                              | Default |
| ---------- | --------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ------- |
| `weight`   | ``` how much of the score is removed inside the eroded mask, in ``[0, 1]`` (default ``` | 1.0: set to zero; 0.0 leaves the map unchanged).                                                                         | `1.0`   |
| `erode_px` | `margin in pixels by which the mask is shrunk first (square erosion`                    | so that an object touching a masked one keeps its score near the shared edge. The image border does not shrink the mask. | `4),`   |

Source code in `cuvis_ai/node/mask_ops.py`

```python
def __init__(self, weight: float = 1.0, erode_px: int = 4, **kwargs: Any) -> None:
    """Create a masked score suppression.

    Parameters
    ----------
    weight : how much of the score is removed inside the eroded mask, in ``[0, 1]`` (default
        1.0: set to zero; 0.0 leaves the map unchanged).
    erode_px : margin in pixels by which the mask is shrunk first (square erosion, default 4),
        so that an object touching a masked one keeps its score near the shared edge. The image
        border does not shrink the mask.
    """
    if (
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not 0.0 <= weight <= 1.0
    ):
        raise ValueError(
            f"ScoreMapSuppression: weight must be a number in [0, 1], got {weight!r}."
        )
    if isinstance(erode_px, bool) or not isinstance(erode_px, int) or erode_px < 0:
        raise ValueError(
            f"ScoreMapSuppression: erode_px must be an integer >= 0, got {erode_px!r}."
        )
    self.weight = float(weight)
    self.erode_px = int(erode_px)
    super().__init__(weight=self.weight, erode_px=self.erode_px, **kwargs)
```

##### forward

```python
forward(scores, mask, **_)
```

Return the score map with the eroded mask's pixels scaled by `1 - weight`.

Source code in `cuvis_ai/node/mask_ops.py`

```python
def forward(self, scores: Tensor, mask: Tensor, **_: Any) -> dict[str, Tensor]:
    """Return the score map with the eroded mask's pixels scaled by ``1 - weight``."""
    inside = mask.any(dim=-1)  # [B, H, W]
    if inside.shape != scores.shape[:3]:
        raise ValueError(
            f"ScoreMapSuppression: mask is [B, H, W] = {tuple(inside.shape)}, scores "
            f"{tuple(scores.shape[:3])}."
        )
    if self.erode_px:
        # a pixel stays inside if no outside pixel lies within erode_px (square window);
        # max-pool pads with zeros, so beyond the image border counts as inside
        outside = (~inside).to(scores.dtype).unsqueeze(1)
        near_outside = torch.nn.functional.max_pool2d(
            outside, kernel_size=2 * self.erode_px + 1, stride=1, padding=self.erode_px
        )
        inside = near_outside.squeeze(1) == 0
    keep = 1.0 - self.weight * inside.to(scores.dtype)
    return {"scores": scores * keep.unsqueeze(-1)}
```

`ScoreThreshold`transformcuvis_ai.node.deciders.binary_deciderMark the pixels whose raw score lies below or above a threshold (no sigmoid).classposttorch

#### ScoreThreshold

```python
ScoreThreshold(threshold=0.5, keep='below', **kwargs)
```

Bases: `Node`

Mark the pixels whose raw score lies below or above a threshold (no sigmoid).

`keep: "below"` marks `scores <= threshold`, for a distance such as a spectral angle to a reference; `keep: "above"` marks `scores > threshold`. NaN scores are never marked. The optional `threshold` input replaces the hparam for one call, so a slider in a GUI needs no pipeline reload.

Parameters:

| Name        | Type    | Description                                                         | Default   |
| ----------- | ------- | ------------------------------------------------------------------- | --------- |
| `threshold` | `float` | Finite, non-negative threshold in the unit of scores (default 0.5). | `0.5`     |
| `keep`      | `str`   | "below" (default) or "above".                                       | `'below'` |

Source code in `cuvis_ai/node/deciders/binary_decider.py`

```python
def __init__(self, threshold: float = 0.5, keep: str = "below", **kwargs: Any) -> None:
    if keep not in _KEEP:
        raise ValueError(f"ScoreThreshold: keep must be one of {_KEEP}, got {keep!r}.")
    self.threshold = _valid_threshold(threshold)
    self.keep = keep
    super().__init__(threshold=self.threshold, keep=self.keep, **kwargs)
```

##### forward

```python
forward(scores, threshold=None, **_)
```

Return the pixels on the kept side of the threshold.

Source code in `cuvis_ai/node/deciders/binary_decider.py`

```python
@torch.no_grad()
def forward(
    self, scores: Tensor, threshold: Tensor | None = None, **_: Any
) -> dict[str, Tensor]:
    """Return the pixels on the kept side of the threshold."""
    value = self.threshold
    if threshold is not None:
        if tuple(threshold.shape) != (1,):
            raise ValueError(
                f"ScoreThreshold: the threshold input must have shape [1], got "
                f"{list(threshold.shape)}."
            )
        value = _valid_threshold(float(threshold.item()))
    if self.keep == "below":
        return {"decisions": scores <= value}
    return {"decisions": scores > value}
```

`ScoreToLogit`transformcuvis_ai.node.conversionTrainable head that converts RX scores to anomaly logits.maskonnxposttorch

#### ScoreToLogit

```python
ScoreToLogit(init_scale=1.0, init_bias=0.0, **kwargs)
```

Bases: `Node`

Trainable head that converts RX scores to anomaly logits.

This node takes RX anomaly scores (typically Mahalanobis distances) and applies a learned affine transformation to produce logits suitable for binary classification with BCEWithLogitsLoss.

The transformation is: logit = scale * (score - bias)

Parameters:

| Name         | Type    | Description                                      | Default |
| ------------ | ------- | ------------------------------------------------ | ------- |
| `init_scale` | `float` | Initial value for the scale parameter            | `1.0`   |
| `init_bias`  | `float` | Initial value for the bias parameter (threshold) | `0.0`   |

Attributes:

| Name    | Type                  | Description                                            |
| ------- | --------------------- | ------------------------------------------------------ |
| `scale` | `Parameter or Tensor` | Scale factor applied to scores                         |
| `bias`  | `Parameter or Tensor` | Bias (threshold) subtracted from scores before scaling |

Examples:

```pycon
>>> # After RX detector
>>> rx = RXGlobal(eps=1e-6)
>>> logit_head = ScoreToLogit(init_scale=1.0, init_bias=5.0)
>>> logit_head.unfreeze()  # Enable gradient training
>>> graph.connect(rx.scores, logit_head.scores)
```

Source code in `cuvis_ai/node/conversion.py`

```python
def __init__(
    self,
    init_scale: float = 1.0,
    init_bias: float = 0.0,
    **kwargs,
) -> None:
    super().__init__(
        init_scale=init_scale,
        init_bias=init_bias,
        **kwargs,
    )

    # Initialize as buffers (frozen by default)
    self.register_buffer("scale", torch.tensor(init_scale, dtype=torch.float32))
    self.register_buffer("bias", torch.tensor(init_bias, dtype=torch.float32))

    self._welford = WelfordAccumulator(1)
    # Allow using the head with the provided init_scale/init_bias without forcing a fit()
    self._statistically_initialized = True
```

##### statistical_initialization

```python
statistical_initialization(input_stream)
```

Initialize bias from statistics of RX scores using streaming approach.

Uses Welford's algorithm for numerically stable online computation of mean and standard deviation, similar to RXGlobal.

Parameters:

| Name           | Type          | Description                                                                                                                        | Default    |
| -------------- | ------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `input_stream` | `InputStream` | Iterator yielding dicts matching INPUT_SPECS (port-based format) Expected format: {"scores": tensor} where tensor is the RX scores | *required* |

Source code in `cuvis_ai/node/conversion.py`

```python
def statistical_initialization(self, input_stream) -> None:
    """Initialize bias from statistics of RX scores using streaming approach.

    Uses Welford's algorithm for numerically stable online computation of
    mean and standard deviation, similar to RXGlobal.

    Parameters
    ----------
    input_stream : InputStream
        Iterator yielding dicts matching INPUT_SPECS (port-based format)
        Expected format: {"scores": tensor} where tensor is the RX scores
    """
    self.reset()
    for batch_data in input_stream:
        # Extract scores from port-based dict
        scores = batch_data.get("scores")
        if scores is not None:
            self.update(scores)

    if self._welford.count <= 1:
        self._statistically_initialized = False
        raise RuntimeError(
            "ScoreToLogit.statistical_initialization() received insufficient samples. "
            "Expected at least 2 score values."
        )
    self.finalize()
```

##### update

```python
update(scores)
```

Update running statistics with a batch of scores.

Parameters:

| Name     | Type     | Description                       | Default    |
| -------- | -------- | --------------------------------- | ---------- |
| `scores` | `Tensor` | Batch of RX scores in BHWC format | *required* |

Source code in `cuvis_ai/node/conversion.py`

```python
@torch.no_grad()
def update(self, scores: torch.Tensor) -> None:
    """Update running statistics with a batch of scores.

    Parameters
    ----------
    scores : torch.Tensor
        Batch of RX scores in BHWC format
    """
    X = scores.flatten()
    if X.shape[0] <= 1:
        return
    self._welford.update(X)
    self._statistically_initialized = False
```

##### finalize

```python
finalize()
```

Finalize statistics and set bias to mean + 2\*std.

This threshold (mean + 2\*std) is a common heuristic for anomaly detection, capturing ~95% of normal data under Gaussian assumption.

Source code in `cuvis_ai/node/conversion.py`

```python
@torch.no_grad()
def finalize(self) -> None:
    """Finalize statistics and set bias to mean + 2*std.

    This threshold (mean + 2*std) is a common heuristic for anomaly detection,
    capturing ~95% of normal data under Gaussian assumption.
    """
    if self._welford.count <= 1:
        raise ValueError("Not enough samples to finalize ScoreToLogit statistics.")

    mean = self._welford.mean.squeeze()
    std = self._welford.std.squeeze()

    # Set bias to mean + 2*std (threshold for anomalies)
    self.bias = mean + 2.0 * std
    self._statistically_initialized = True
```

##### reset

```python
reset()
```

Reset all statistics and accumulators.

Source code in `cuvis_ai/node/conversion.py`

```python
def reset(self) -> None:
    """Reset all statistics and accumulators."""
    self._welford.reset()
    # Keep explicit init_scale/init_bias usable in inference-only runs.
    # Statistical flows still transition through update()/finalize().
    self._statistically_initialized = True
```

##### forward

```python
forward(scores, **_)
```

Transform RX scores to logits.

Parameters:

| Name     | Type     | Description                             | Default    |
| -------- | -------- | --------------------------------------- | ---------- |
| `scores` | `Tensor` | Input RX scores with shape (B, H, W, 1) | *required* |

Returns:

| Type                | Description                                                |
| ------------------- | ---------------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "logits" key containing transformed scores |

Source code in `cuvis_ai/node/conversion.py`

```python
def forward(self, scores: torch.Tensor, **_) -> dict[str, torch.Tensor]:
    """Transform RX scores to logits.

    Parameters
    ----------
    scores : torch.Tensor
        Input RX scores with shape (B, H, W, 1)

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary with "logits" key containing transformed scores
    """

    if not self._statistically_initialized:
        raise RuntimeError(
            "ScoreToLogit not initialized. Call statistical_initialization() before forward()."
        )
    # Apply affine transformation: logit = scale * (score - bias)
    logits = self.scale * (scores - self.bias)

    return {"logits": logits}
```

`ScoreUncrop`augment[↗](https://github.com/cubert-hyperspectral/cuvis-ai-augment "Open plugin repo")transformcuvis_ai_augment.node.cropPlace a score map computed on a cropped region back into the full frame.diffonnxposttorch

Place a score map computed on a cropped region back into the full frame.

Inputs

| Port        | Dtype     | Shape              | Description                                                                                                                              |
| ----------- | --------- | ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `scores`    | `float32` | `[-1, -1, -1, -1]` | Score map [B, h, w, C] of the cropped region (e.g. a segmentation model's scores on the output of Crop).                                 |
| `reference` | `float32` | `[-1, -1, -1, -1]` | Any tensor [B, H, W, C] of the full frame with the batch size of scores; only its shape is read (e.g. the cube the crop was taken from). |

Outputs

| Port     | Dtype     | Shape              | Description                                                                  |
| -------- | --------- | ------------------ | ---------------------------------------------------------------------------- |
| `scores` | `float32` | `[-1, -1, -1, -1]` | The map placed at (top, left) in a [B, H, W, C] frame, fill_value elsewhere. |

[View plugin repo (v0.6.0)](https://github.com/cubert-hyperspectral/cuvis-ai-augment/tree/v0.6.0)

`ScoreUpsample`transformcuvis_ai.node.spatialResize a score map [B, h, w, C] to the height and width of a reference tensor.anomonnxposttorch

#### ScoreUpsample

```python
ScoreUpsample(mode='bilinear', **kwargs)
```

Bases: `Node`

Resize a score map [B, h, w, C] to the height and width of a reference tensor.

Create a resizer.

Parameters:

| Name   | Type                                                                            | Description | Default      |
| ------ | ------------------------------------------------------------------------------- | ----------- | ------------ |
| `mode` | ``` ``"bilinear"`` (default), ``"bicubic"`` or ``"nearest"`` interpolation. ``` |             | `'bilinear'` |

Source code in `cuvis_ai/node/spatial.py`

```python
def __init__(self, mode: str = "bilinear", **kwargs: Any) -> None:
    """Create a resizer.

    Parameters
    ----------
    mode : ``"bilinear"`` (default), ``"bicubic"`` or ``"nearest"`` interpolation.
    """
    if mode not in _UPSAMPLE_MODES:
        raise ValueError(f"ScoreUpsample: mode must be one of {_UPSAMPLE_MODES}, got {mode!r}.")
    self.mode = mode
    super().__init__(mode=self.mode, **kwargs)
```

##### forward

```python
forward(scores, reference, **_)
```

Return the map interpolated to the reference's height and width.

Source code in `cuvis_ai/node/spatial.py`

```python
def forward(self, scores: Tensor, reference: Tensor, **_: Any) -> dict[str, Tensor]:
    """Return the map interpolated to the reference's height and width."""
    size = (int(reference.shape[1]), int(reference.shape[2]))
    align = None if self.mode == "nearest" else False
    out = F.interpolate(
        scores.permute(0, 3, 1, 2), size=size, mode=self.mode, align_corners=align
    )
    return {"scores": out.permute(0, 2, 3, 1)}
```

`SegmentationAnomalyScore`transformcuvis_ai.node.conversionTurn segmentation logits into an anomaly score map and a score per frame.anomevalinferonnxsegtorch

#### SegmentationAnomalyScore

```python
SegmentationAnomalyScore(top_frac=0.001, **kwargs)
```

Bases: `Node`

Turn segmentation logits into an anomaly score map and a score per frame.

A segmentation head then feeds the same metrics and deciders as an anomaly detector:

- `scores`: the foreground probability of each pixel. With `K >= 2` classes it is the softmax summed over the classes `>= 1`, clamped at 1 against float32 rounding; with one logit (`K == 1`, a sigmoid binary head) it is the sigmoid of that logit.
- `anomaly_score`: the mean of the top `top_frac` of a frame's `scores`. Averaging the highest pixels instead of taking the maximum keeps a lone hot pixel from deciding the frame, while a small foreground region still raises it. The pixel count is `max(1, ceil(top_frac * H * W))`, the rule of `cuvis_ai_core.node.metric_utils.topk_mean` that `FrameScoreGate` uses too (400 pixels of a 987 x 405 frame at 0.001).
- `targets_bool`: the boolean foreground mask `targets >= 1`, only when an integer `targets` mask is connected, so the node also runs at inference, where there is none. There is no void label: an id such as 255 counts as foreground.

The node computes no metric itself. It runs at validation, test and inference; training does not need it.

Parameters:

| Name       | Type    | Description                                                                                                                                        | Default |
| ---------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `top_frac` | `float` | Fraction of the highest-scoring pixels averaged into anomaly_score, in (0, 1\] (default: 0.001, the top 0.1 %). At least one pixel is always kept. | `0.001` |

Raises:

| Type         | Description                    |
| ------------ | ------------------------------ |
| `ValueError` | If top_frac is not in (0, 1\]. |

Examples:

```pycon
>>> score = SegmentationAnomalyScore(top_frac=0.001)
>>> out = score.forward(logits=logits_bhwk)
>>> out["scores"].shape, out["anomaly_score"].shape  # [B, H, W, 1], [B]
```

Source code in `cuvis_ai/node/conversion.py`

```python
def __init__(self, top_frac: float = 0.001, **kwargs: Any) -> None:
    message = f"SegmentationAnomalyScore: top_frac must be in (0, 1], got {top_frac!r}."
    if isinstance(top_frac, bool):  # float(True) is 1.0, which the range check accepts
        raise ValueError(message)
    self.top_frac = float(top_frac)
    if not 0.0 < self.top_frac <= 1.0:
        raise ValueError(message)
    super().__init__(top_frac=self.top_frac, **kwargs)
```

##### forward

```python
forward(logits, targets=None, **_)
```

Score each pixel and each frame of a batch of segmentation logits.

Parameters:

| Name      | Type             | Description                                                            | Default    |
| --------- | ---------------- | ---------------------------------------------------------------------- | ---------- |
| `logits`  | `Tensor`         | Per-pixel class logits [B, H, W, K]                                    | *required* |
| `targets` | `Tensor or None` | Integer class mask [B, H, W]; when given, targets_bool is returned too | `None`     |

Returns:

| Type                | Description                                                                         |
| ------------------- | ----------------------------------------------------------------------------------- |
| `dict[str, Tensor]` | scores [B, H, W, 1], anomaly_score [B] and, with targets, targets_bool [B, H, W, 1] |

Source code in `cuvis_ai/node/conversion.py`

```python
@torch.no_grad()
def forward(
    self,
    logits: torch.Tensor,
    targets: torch.Tensor | None = None,
    **_: Any,
) -> dict[str, torch.Tensor]:
    """Score each pixel and each frame of a batch of segmentation logits.

    Parameters
    ----------
    logits : torch.Tensor
        Per-pixel class logits [B, H, W, K]
    targets : torch.Tensor or None, optional
        Integer class mask [B, H, W]; when given, ``targets_bool`` is returned too

    Returns
    -------
    dict[str, torch.Tensor]
        ``scores`` [B, H, W, 1], ``anomaly_score`` [B] and, with ``targets``,
        ``targets_bool`` [B, H, W, 1]
    """
    if logits.shape[-1] == 1:
        # A sigmoid binary head: the softmax over one channel is always 1 and the
        # [..., 1:] slice below would be empty.
        scores = torch.sigmoid(logits.float())
    else:
        probs = torch.softmax(logits.float(), dim=-1)
        # A float32 sum can round to just above 1, and an AUROC reads a batch that holds
        # such a value as logits, so the sum is clamped.
        scores = probs[..., 1:].sum(dim=-1, keepdim=True).clamp(max=1.0)
    out = {
        "scores": scores.contiguous(),
        "anomaly_score": topk_mean(scores, self.top_frac),
    }
    if targets is not None:
        out["targets_bool"] = (targets >= 1).unsqueeze(-1).contiguous()
    return out
```

`ShapeMorphology`transformcuvis_ai.node.morphologyPer-object shape descriptors from a binary or labeled mask.masktorch

#### ShapeMorphology

```python
ShapeMorphology(
    properties=None,
    max_objects=256,
    connectivity=8,
    binarize=True,
    **kwargs,
)
```

Bases: `Node`

Per-object shape descriptors from a binary or labeled mask.

For each batch element the mask is reduced to integer instance labels (connected components when `binarize` is True, otherwise the input is taken to already carry labels) and a fixed set of geometric descriptors is computed per object. Descriptors follow the `skimage.measure.regionprops` conventions:

- `area` - pixel count of the region.
- `centroid_y` / `centroid_x` - mean pixel coordinates.
- `major_axis` / `minor_axis` - `4 * sqrt(lambda)` of the two covariance eigenvalues (descending).
- `eccentricity` - `sqrt(1 - lambda_2 / lambda_1)`.
- `orientation` - `0.5 * atan2(2 * cov_xy, cov_yy - cov_xx)`.
- `bbox_area` - area of the axis-aligned bounding box.

Rows are padded to `max_objects`; `valid` marks the first `N` rows True (real objects) and the remainder False (padding).

Parameters:

| Name           | Type          | Description                                                                                                                                                                                          | Default |
| -------------- | ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `properties`   | `list of str` | Descriptor names to emit, in order along the P axis. Defaults to all supported descriptors.                                                                                                          | `None`  |
| `max_objects`  | `int`         | Number of object rows in the output; objects beyond this are dropped and fewer objects are zero-padded. Default 256.                                                                                 | `256`   |
| `connectivity` | `int`         | Pixel connectivity (4 or 8) for connected-component labeling when binarize is True. Default 8.                                                                                                       | `8`     |
| `binarize`     | `bool`        | If True, treat any nonzero pixel as foreground and run connected- component labeling. If False, treat the input as an already-labeled mask and use its nonzero values as instance ids. Default True. | `True`  |

Notes

Does not export with the dynamo exporter: labelling round-trips each frame through OpenCV (`cv2.connectedComponents` via `cuvis_ai.utils.connected_components.label_connected_components`), which has no torch equivalent in this repo, and the per-frame object count is itself data-dependent (`labels.max().item()`), so neither the numpy call nor the Python-level loop it drives can be guarded the way a validation-only check can. An `export_module()` adapter would need a pure-torch connected-component labelling implementation, which is out of scope here. No `NodeTag.ONNX`.

Source code in `cuvis_ai/node/morphology.py`

```python
def __init__(
    self,
    properties: list[str] | None = None,
    max_objects: int = 256,
    connectivity: int = 8,
    binarize: bool = True,
    **kwargs: Any,
) -> None:
    if properties is None:
        properties = list(_SUPPORTED_PROPERTIES)
    unknown = [p for p in properties if p not in _SUPPORTED_PROPERTIES]
    if unknown:
        raise ValueError(f"unknown properties: {unknown}; supported: {_SUPPORTED_PROPERTIES}")
    if len(properties) == 0:
        raise ValueError("properties must list at least one descriptor")
    if max_objects < 1:
        raise ValueError("max_objects must be >= 1")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    self.properties = list(properties)
    self.max_objects = int(max_objects)
    self.connectivity = int(connectivity)
    self.binarize = bool(binarize)

    super().__init__(
        properties=self.properties,
        max_objects=self.max_objects,
        connectivity=self.connectivity,
        binarize=self.binarize,
        **kwargs,
    )
```

##### forward

```python
forward(mask, **_)
```

Label objects and emit per-object descriptors, padded to `max_objects`.

Source code in `cuvis_ai/node/morphology.py`

```python
@torch.no_grad()
def forward(self, mask: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    """Label objects and emit per-object descriptors, padded to ``max_objects``."""
    device = mask.device
    b, h, w = mask.shape
    p = len(self.properties)

    identity = torch.zeros((b, h, w), dtype=torch.int32, device=device)
    properties = torch.zeros((b, self.max_objects, p), dtype=torch.float32, device=device)
    valid = torch.zeros((b, self.max_objects), dtype=torch.bool, device=device)

    for i in range(b):
        labels = self._labels_for_frame(mask[i]).to(device)
        num_objects = int(labels.max().item())
        n_keep = min(num_objects, self.max_objects)

        # Drop labels beyond max_objects from the emitted identity map.
        if num_objects > self.max_objects:
            labels = torch.where(labels > self.max_objects, torch.zeros_like(labels), labels)
        identity[i] = labels.to(torch.int32)

        if num_objects == 0:
            continue

        desc = self._descriptors_for_frame(labels, num_objects, device)
        properties[i, :n_keep] = desc[:n_keep]
        valid[i, :n_keep] = True

    return {
        "identity_mask": identity,
        "properties": properties,
        "valid": valid,
    }
```

`SigmoidNormalizer`transformcuvis_ai.node.normalizationMedian-centered sigmoid squashing per sample and channel.normnumpypre

#### SigmoidNormalizer

```python
SigmoidNormalizer(std_floor=1e-06, **kwargs)
```

Bases: `_NormalizerBase`

Median-centered sigmoid squashing per sample and channel.

Applies sigmoid transformation centered at the median with standard deviation scaling:

```text
sigmoid((x - median) / std)
```

Produces values in [0, 1] range with median mapped to 0.5.

Parameters:

| Name        | Type    | Description                                                                      | Default |
| ----------- | ------- | -------------------------------------------------------------------------------- | ------- |
| `std_floor` | `float` | Minimum standard deviation threshold to prevent division by zero (default: 1e-6) | `1e-06` |
| `**kwargs`  | `dict`  | Additional arguments passed to Node base class                                   | `{}`    |

Examples:

```pycon
>>> from cuvis_ai.node.normalization import SigmoidNormalizer
>>> import torch
>>>
>>> # Create sigmoid normalizer
>>> normalizer = SigmoidNormalizer(std_floor=1.0e-6)
>>>
>>> # Apply to hyperspectral data
>>> data = torch.randn(4, 256, 256, 61)  # [B, H, W, C]
>>> output = normalizer.forward(data=data)
>>> normalized = output["normalized"]  # [4, 256, 256, 61], values in [0, 1]
```

See Also

MinMaxNormalizer : Min-max scaling to [0, 1] cuvis_ai.node.pretreatments.standardize.Standardize : Z-score standardization

Notes

Sigmoid normalization is robust to outliers because extreme values are squashed asymptotically to 0 or 1. This makes it suitable for data with heavy-tailed distributions or sporadic anomalies.

Source code in `cuvis_ai/node/normalization.py`

```python
def __init__(self, std_floor: float = 1e-6, **kwargs) -> None:
    self.std_floor = float(std_floor)
    super().__init__(std_floor=std_floor, **kwargs)
```

`SigmoidTransform`transformcuvis_ai.node.normalizationApplies sigmoid transformation to convert logits to probabilities [0,1].onnxposttorch

#### SigmoidTransform

```python
SigmoidTransform(**kwargs)
```

Bases: `Node`

Applies sigmoid transformation to convert logits to probabilities [0,1].

General-purpose sigmoid node for converting raw scores/logits to probability space. Useful for visualization or downstream nodes that expect bounded [0,1] values.

Examples:

```pycon
>>> sigmoid = SigmoidTransform()
>>> # Route logits to both loss (raw) and visualization (sigmoid)
>>> graph.connect(
...     (rx.scores, loss_node.predictions),  # Raw logits to loss
...     (rx.scores, sigmoid.data),           # Logits to sigmoid
...     (sigmoid.transformed, viz.scores),   # Probabilities to viz
... )
```

Source code in `cuvis_ai/node/normalization.py`

```python
def __init__(self, **kwargs) -> None:
    super().__init__(**kwargs)
```

##### forward

```python
forward(data, **_)
```

Apply sigmoid transformation.

Parameters:

| Name   | Type     | Description  | Default    |
| ------ | -------- | ------------ | ---------- |
| `data` | `Tensor` | Input tensor | *required* |

Returns:

| Type                | Description                                                 |
| ------------------- | ----------------------------------------------------------- |
| `dict[str, Tensor]` | Dictionary with "transformed" key containing sigmoid output |

Source code in `cuvis_ai/node/normalization.py`

```python
def forward(self, data: Tensor, **_: Any) -> dict[str, Tensor]:
    """Apply sigmoid transformation.

    Parameters
    ----------
    data : Tensor
        Input tensor

    Returns
    -------
    dict[str, Tensor]
        Dictionary with "transformed" key containing sigmoid output
    """
    return {"transformed": torch.sigmoid(data)}
```

`SignaturesToReferences`transformcuvis_ai.node.spectral_extractorTreat each object's signature as its own Spectral Angle Mapper reference.classhsionnx

#### SignaturesToReferences

```python
SignaturesToReferences(normalize=None, **kwargs)
```

Bases: `Node`

Treat each object's signature as its own Spectral Angle Mapper reference.

Reshapes per-object signatures `[1, N, C]` (as produced by :class:`SpectralSignatureExtractor`) into reference spectra `[N, 1, 1, C]` for :class:`~cuvis_ai.node.spectral_angle_mapper.SpectralAngleMapper` -- one reference per object, in object-id order, so reference `k` corresponds to object `k`. Use it when every detected object is known a priori to be a distinct material: each object's signature becomes a reference, the mapper scores every pixel against all references, and each object should recover its own pixels. The reference count follows the number of objects (no fixed reference count, no clustering).

Parameters:

| Name        | Type          | Description                                                                                                                          | Default |
| ----------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ------- |
| `normalize` | `str or None` | Optional reference normalization: "unit_mean", "l2", or None (default; the Spectral Angle Mapper mean-normalizes internally anyway). | `None`  |

Validate the optional normalization mode and store it.

Source code in `cuvis_ai/node/spectral_extractor.py`

```python
def __init__(self, normalize: str | None = None, **kwargs: Any) -> None:
    """Validate the optional normalization mode and store it."""
    if normalize not in (None, "unit_mean", "l2"):
        raise ValueError("normalize must be None, 'unit_mean', or 'l2'.")
    self.normalize = normalize
    super().__init__(normalize=self.normalize, **kwargs)
```

##### forward

```python
forward(signatures, **_)
```

Reshape per-object signatures into one reference spectrum per object.

Parameters:

| Name         | Type     | Description                                                      | Default    |
| ------------ | -------- | ---------------------------------------------------------------- | ---------- |
| `signatures` | `Tensor` | Per-object signatures [1, N, C] (float32).                       | *required* |
| `**_`        | `Any`    | Additional unused keyword arguments (e.g. the pipeline context). | `{}`       |

Returns:

| Type                | Description                                                |
| ------------------- | ---------------------------------------------------------- |
| `dict[str, Tensor]` | spectral_signature float32 [N, 1, 1, C] reference spectra. |

Source code in `cuvis_ai/node/spectral_extractor.py`

```python
@torch.no_grad()
def forward(self, signatures: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    """Reshape per-object signatures into one reference spectrum per object.

    Parameters
    ----------
    signatures : torch.Tensor
        Per-object signatures ``[1, N, C]`` (float32).
    **_ : Any
        Additional unused keyword arguments (e.g. the pipeline ``context``).

    Returns
    -------
    dict[str, torch.Tensor]
        ``spectral_signature`` float32 ``[N, 1, 1, C]`` reference spectra.
    """
    sig = signatures[0].to(torch.float32)  # [N, C]
    num_refs, channels = int(sig.shape[0]), int(sig.shape[1])
    if self.normalize == "unit_mean":
        sig = sig / sig.mean(dim=1, keepdim=True).clamp_min(1e-8)
    elif self.normalize == "l2":
        sig = sig / sig.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return {"spectral_signature": sig.view(num_refs, 1, 1, channels)}
```

`SolidOcclusionNode`transformcuvis_ai.node.occlusionDeprecated alias of PoissonOcclusionNode.augnumpystochtrain

#### SolidOcclusionNode

```python
SolidOcclusionNode(
    tracking_json_path,
    track_ids,
    occlusion_start_frame,
    occlusion_end_frame,
    fill_color="poisson",
    *,
    input_key=None,
    max_iter=1000,
    tol=1e-06,
    occlusion_shape="bbox",
    bbox_mode="static",
    static_bbox_scale=1.2,
    static_bbox_padding_px=0,
    static_full_width_x=False,
    **kwargs,
)
```

Bases: `PoissonOcclusionNode`

Deprecated alias of PoissonOcclusionNode.

Source code in `cuvis_ai/node/occlusion.py`

```python
def __init__(
    self,
    tracking_json_path: str,
    track_ids: list[int],
    occlusion_start_frame: int,
    occlusion_end_frame: int,
    fill_color: tuple[float, float, float] | str = "poisson",
    *,
    input_key: str | None = None,
    max_iter: int = 1000,
    tol: float = 1e-6,
    occlusion_shape: str = "bbox",
    bbox_mode: str = "static",
    static_bbox_scale: float = 1.2,
    static_bbox_padding_px: int = 0,
    static_full_width_x: bool = False,
    **kwargs,
) -> None:
    if occlusion_shape not in self._VALID_SHAPES:
        raise ValueError(
            f"occlusion_shape must be one of {self._VALID_SHAPES}, got '{occlusion_shape}'"
        )
    if bbox_mode not in self._VALID_BBOX_MODES:
        raise ValueError(
            f"bbox_mode must be one of {self._VALID_BBOX_MODES}, got '{bbox_mode}'"
        )
    if static_bbox_scale <= 0:
        raise ValueError("static_bbox_scale must be > 0")
    if static_bbox_padding_px < 0:
        raise ValueError("static_bbox_padding_px must be >= 0")
    if int(max_iter) <= 0:
        raise ValueError("max_iter must be > 0")
    if float(tol) <= 0:
        raise ValueError("tol must be > 0")
    if input_key is not None and input_key not in self._INPUT_KEYS:
        raise ValueError(f"input_key must be one of {self._INPUT_KEYS} or None")

    self._use_poisson_fill = False
    if isinstance(fill_color, str):
        if fill_color != "poisson":
            raise ValueError("fill_color string must be exactly 'poisson'")
        self.fill_color: tuple[float, float, float] | str = fill_color
        self._use_poisson_fill = True
    else:
        parsed_fill = tuple(float(c) for c in fill_color)
        if len(parsed_fill) != 3:
            raise ValueError("fill_color tuple must have exactly 3 values")
        if any(c < 0.0 or c > 1.0 for c in parsed_fill):
            raise ValueError("fill_color tuple values must be in [0, 1]")
        self.fill_color = parsed_fill

    self.max_iter = int(max_iter)
    self.tol = float(tol)
    self.input_key = input_key
    self.occlusion_shape = occlusion_shape
    self.bbox_mode = bbox_mode
    self.static_bbox_scale = float(static_bbox_scale)
    self.static_bbox_padding_px = int(static_bbox_padding_px)
    self.static_full_width_x = bool(static_full_width_x)

    super().__init__(
        tracking_json_path=tracking_json_path,
        track_ids=track_ids,
        occlusion_start_frame=occlusion_start_frame,
        occlusion_end_frame=occlusion_end_frame,
        fill_color=self.fill_color,
        input_key=self.input_key,
        max_iter=self.max_iter,
        tol=self.tol,
        occlusion_shape=occlusion_shape,
        bbox_mode=bbox_mode,
        static_bbox_scale=static_bbox_scale,
        static_bbox_padding_px=static_bbox_padding_px,
        static_full_width_x=static_full_width_x,
        **kwargs,
    )

    self._static_bboxes_by_track: dict[int, list[float]] = {}
    if self.occlusion_shape == "bbox" and self.bbox_mode == "static":
        self._static_bboxes_by_track = self._build_static_bboxes_by_track()
        logger.info(
            "PoissonOcclusionNode static bboxes: {} tracks (scale={}, padding_px={})",
            len(self._static_bboxes_by_track),
            self.static_bbox_scale,
            self.static_bbox_padding_px,
        )
```

`SpatialRotateNode`transformcuvis_ai.node.preprocessorsRotate spatial dimensions of cubes, masks, and RGB images.imgnumpyonnxpre

#### SpatialRotateNode

```python
SpatialRotateNode(rotation=None, **kwargs)
```

Bases: `Node`

Rotate spatial dimensions of cubes, masks, and RGB images.

Applies a fixed rotation (90, -90, or 180 degrees) to the H and W dimensions of all provided inputs. Wavelengths pass through unchanged.

Place immediately after a data node so all downstream consumers see correctly oriented data.

Parameters:

| Name       | Type  | Description | Default                                                                                                  |
| ---------- | ----- | ----------- | -------------------------------------------------------------------------------------------------------- |
| `rotation` | \`int | None\`      | Rotation in degrees. Supported: 90, -90, 180 (and aliases 270, -270, -180). None or 0 means passthrough. |

Source code in `cuvis_ai/node/preprocessors.py`

```python
def __init__(self, rotation: int | None = None, **kwargs: Any) -> None:
    self.rotation = normalize_rotation(rotation)
    super().__init__(rotation=rotation, **kwargs)
```

##### forward

```python
forward(cube, mask=None, rgb_image=None, **_)
```

Apply the configured rotation to the cube, mask, and rgb_image tensors.

Source code in `cuvis_ai/node/preprocessors.py`

```python
@torch.no_grad()
def forward(
    self,
    cube: Tensor,
    mask: Tensor | None = None,
    rgb_image: Tensor | None = None,
    **_: Any,
) -> dict[str, Tensor]:
    """Apply the configured rotation to the cube, mask, and rgb_image tensors."""
    k = quarter_turns(self.rotation)

    result: dict[str, Tensor] = {}
    result["cube"] = torch.rot90(cube, k=k, dims=(1, 2)).contiguous() if k else cube
    if mask is not None:
        result["mask"] = torch.rot90(mask, k=k, dims=(1, 2)).contiguous() if k else mask
    if rgb_image is not None:
        result["rgb_image"] = (
            torch.rot90(rgb_image, k=k, dims=(1, 2)).contiguous() if k else rgb_image
        )
    return result
```

`SpectralDerivative`transformcuvis_ai.node.pretreatments.spectral_derivativeFirst- or second-order spectral derivative along the band axis.hsipretorch

#### SpectralDerivative

```python
SpectralDerivative(order=1, **kwargs)
```

Bases: `Node`

First- or second-order spectral derivative along the band axis.

Derivatives suppress additive/multiplicative baseline effects and sharpen absorption features. The derivative is taken with respect to wavelength (nanometers), honouring non-uniform band spacing via the `wavelengths` port.

Parameters:

| Name    | Type  | Description                                                  | Default |
| ------- | ----- | ------------------------------------------------------------ | ------- |
| `order` | `int` | Derivative order; 1 (default) or 2 (gradient applied twice). | `1`     |

Source code in `cuvis_ai/node/pretreatments/spectral_derivative.py`

```python
def __init__(self, order: int = 1, **kwargs) -> None:
    self.order = int(order)
    super().__init__(order=self.order, **kwargs)
```

##### forward

```python
forward(cube, wavelengths, **_)
```

Differentiate each spectrum with respect to wavelength.

Parameters:

| Name          | Type           | Description                 | Default    |
| ------------- | -------------- | --------------------------- | ---------- |
| `cube`        | `Tensor`       | Input cube in BHWC format.  | *required* |
| `wavelengths` | `array - like` | Band wavelengths, length C. | *required* |

Returns:

| Type                | Description                                            |
| ------------------- | ------------------------------------------------------ |
| `dict[str, Tensor]` | {"cube": derivative} with the same shape as the input. |

Source code in `cuvis_ai/node/pretreatments/spectral_derivative.py`

```python
def forward(self, cube: torch.Tensor, wavelengths, **_) -> dict[str, torch.Tensor]:
    """Differentiate each spectrum with respect to wavelength.

    Parameters
    ----------
    cube : torch.Tensor
        Input cube in BHWC format.
    wavelengths : array-like
        Band wavelengths, length ``C``.

    Returns
    -------
    dict[str, torch.Tensor]
        ``{"cube": derivative}`` with the same shape as the input.
    """
    x = torch.as_tensor(np.asarray(wavelengths), device=cube.device).reshape(-1)
    x = x.to(cube.dtype)
    out = cube
    for _step in range(self.order):
        out = torch.gradient(out, spacing=(x,), dim=-1)[0]
    return {"cube": out}
```

`SpectralObjectMask`transformcuvis_ai.node.spectral_angle_mapperMark the pixels whose spectral angle to the frame's median spectrum exceeds a threshold.hsimasksegtorch

#### SpectralObjectMask

```python
SpectralObjectMask(
    min_angle_deg=6.0,
    stride=4,
    median_stride=8,
    threshold="fixed",
    otsu_floor_deg=3.0,
    otsu_ceiling_deg=12.0,
    fill=False,
    dilate_px=0,
    **kwargs,
)
```

Bases: `Node`

Mark the pixels whose spectral angle to the frame's median spectrum exceeds a threshold.

Create a spectral objectness mask.

Parameters:

| Name            | Type                                                                                            | Description                                                                        | Default   |
| --------------- | ----------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- | --------- |
| `min_angle_deg` | `smallest angle to the median spectrum that counts as an object, in degrees`                    | (default 6.0).                                                                     | `6.0`     |
| `stride`        | `grid step in pixels on which the angle is computed (default 4); 1 computes it on every pixel.` |                                                                                    | `4`       |
| `median_stride` | `grid step of the pixels whose per-band median is the background spectrum`                      | (default 8: 16 875 pixels of a 1000 x 1080 frame, plenty for a median).            | `8`       |
| `threshold`     | ``` ``"fixed"`` (``min_angle_deg``, default) or ``"otsu"``: each frame's Otsu level ```         | of the angle map, clipped to [otsu_floor_deg, otsu_ceiling_deg] (defaults 3 / 12). | `'fixed'` |
| `fill`          | `close 1-cell gaps (3 x 3) and fill the holes of the objects on the stride grid`                | (default False).                                                                   | `False`   |
| `dilate_px`     | `grow the full-size object mask by this many pixels (square window`                             |                                                                                    | `0).`     |

Source code in `cuvis_ai/node/spectral_angle_mapper.py`

```python
def __init__(
    self,
    min_angle_deg: float = 6.0,
    stride: int = 4,
    median_stride: int = 8,
    threshold: str = "fixed",
    otsu_floor_deg: float = 3.0,
    otsu_ceiling_deg: float = 12.0,
    fill: bool = False,
    dilate_px: int = 0,
    **kwargs: Any,
) -> None:
    """Create a spectral objectness mask.

    Parameters
    ----------
    min_angle_deg : smallest angle to the median spectrum that counts as an object, in degrees
        (default 6.0).
    stride : grid step in pixels on which the angle is computed (default 4); 1 computes it on every pixel.
    median_stride : grid step of the pixels whose per-band median is the background spectrum
        (default 8: 16 875 pixels of a 1000 x 1080 frame, plenty for a median).
    threshold : ``"fixed"`` (``min_angle_deg``, default) or ``"otsu"``: each frame's Otsu level
        of the angle map, clipped to ``[otsu_floor_deg, otsu_ceiling_deg]`` (defaults 3 / 12).
    fill : close 1-cell gaps (3 x 3) and fill the holes of the objects on the stride grid
        (default False).
    dilate_px : grow the full-size object mask by this many pixels (square window, default 0).
    """
    if (
        isinstance(min_angle_deg, bool)
        or not isinstance(min_angle_deg, (int, float))
        or not 0.0 <= float(min_angle_deg) <= 180.0
    ):
        raise ValueError(
            f"SpectralObjectMask: min_angle_deg must be in [0, 180], got {min_angle_deg!r}."
        )
    for name, val in (("stride", stride), ("median_stride", median_stride)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(
                f"SpectralObjectMask: {name} must be an integer >= 1, got {val!r}."
            )
    if threshold not in _THRESHOLDS:
        raise ValueError(
            f"SpectralObjectMask: threshold must be one of {_THRESHOLDS}, got {threshold!r}."
        )
    for name, val in (
        ("otsu_floor_deg", otsu_floor_deg),
        ("otsu_ceiling_deg", otsu_ceiling_deg),
    ):
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not 0.0 <= val <= 180.0
        ):
            raise ValueError(f"SpectralObjectMask: {name} must be in [0, 180], got {val!r}.")
    if otsu_floor_deg > otsu_ceiling_deg:
        raise ValueError("SpectralObjectMask: otsu_floor_deg must not exceed otsu_ceiling_deg.")
    if not isinstance(fill, bool):
        raise ValueError(f"SpectralObjectMask: fill must be a bool, got {fill!r}.")
    if isinstance(dilate_px, bool) or not isinstance(dilate_px, int) or dilate_px < 0:
        raise ValueError(
            f"SpectralObjectMask: dilate_px must be an integer >= 0, got {dilate_px!r}."
        )
    self.min_angle_deg = float(min_angle_deg)
    self.stride = int(stride)
    self.median_stride = int(median_stride)
    self.threshold = threshold
    self.otsu_floor_deg = float(otsu_floor_deg)
    self.otsu_ceiling_deg = float(otsu_ceiling_deg)
    self.fill = fill
    self.dilate_px = int(dilate_px)
    super().__init__(
        min_angle_deg=self.min_angle_deg,
        stride=self.stride,
        median_stride=self.median_stride,
        threshold=self.threshold,
        otsu_floor_deg=self.otsu_floor_deg,
        otsu_ceiling_deg=self.otsu_ceiling_deg,
        fill=self.fill,
        dilate_px=self.dilate_px,
        **kwargs,
    )
```

##### forward

```python
forward(cube, **_)
```

Return the object mask at full size and the angle map on the stride grid.

Source code in `cuvis_ai/node/spectral_angle_mapper.py`

```python
def forward(self, cube: Tensor, **_: Any) -> dict[str, Tensor]:
    """Return the object mask at full size and the angle map on the stride grid."""
    b, h, w, c = cube.shape
    grid = cube[:, :: self.stride, :: self.stride, :].to(torch.float32)  # a strided view
    sample = cube[:, :: self.median_stride, :: self.median_stride, :].to(torch.float32)
    # [B, C]: the background's spectrum (the median along a contiguous axis: 4x faster on a GPU)
    ref = sample.permute(0, 3, 1, 2).reshape(b, c, -1).median(dim=2).values
    # per frame a matrix-vector product reads the strided grid once, without copying it
    dot = torch.stack([grid[i] @ ref[i] for i in range(b)])
    norm = torch.linalg.vector_norm(grid, dim=-1) * ref.norm(dim=-1)[:, None, None]
    cos = (dot / (norm + 1e-6)).clamp(-1.0, 1.0)
    angle = torch.rad2deg(torch.arccos(cos))[:, None]  # [B, 1, h / s, w / s]
    objects = self._objects(angle)
    r = self.dilate_px
    if r and r % self.stride == 0 and h % self.stride == 0 and w % self.stride == 0:
        # cell-aligned objects grown by r = k x stride pixels are the grid grown by k cells
        k = r // self.stride
        objects = F.max_pool2d(objects, kernel_size=2 * k + 1, stride=1, padding=k)
        r = 0
    full = F.interpolate(objects, size=(h, w), mode="nearest")
    if r:
        full = F.max_pool2d(full, kernel_size=2 * r + 1, stride=1, padding=r)
    return {"decisions": full.permute(0, 2, 3, 1) > 0.5, "angle": angle.permute(0, 2, 3, 1)}
```

`SpectralSignatureExtractor`transformcuvis_ai.node.spectral_extractorExtract per-object spectral signatures from SAM-style label masks.embhsinumpy

#### SpectralSignatureExtractor

```python
SpectralSignatureExtractor(
    trim_fraction=0.1,
    min_mask_pixels=10,
    zero_norm_threshold=1e-08,
    **kwargs,
)
```

Bases: `Node`

Extract per-object spectral signatures from SAM-style label masks.

Notes

Only the first batch element of `cube` is processed; `mask` is required to be `[1, H, W]` by `INPUT_SPECS`. Outputs are always shaped `[1, N, C]`. Feed one frame at a time.

Source code in `cuvis_ai/node/spectral_extractor.py`

```python
def __init__(
    self,
    trim_fraction: float = 0.1,
    min_mask_pixels: int = 10,
    zero_norm_threshold: float = 1e-8,
    **kwargs: Any,
) -> None:
    if not (0.0 <= trim_fraction < 0.5):
        raise ValueError("trim_fraction must be in [0.0, 0.5).")
    if min_mask_pixels < 1:
        raise ValueError("min_mask_pixels must be >= 1.")
    if zero_norm_threshold < 0.0:
        raise ValueError("zero_norm_threshold must be non-negative.")

    self.trim_fraction = float(trim_fraction)
    self.min_mask_pixels = int(min_mask_pixels)
    self.zero_norm_threshold = float(zero_norm_threshold)

    super().__init__(
        trim_fraction=trim_fraction,
        min_mask_pixels=min_mask_pixels,
        zero_norm_threshold=zero_norm_threshold,
        **kwargs,
    )
```

##### forward

```python
forward(
    cube,
    mask,
    object_ids=None,
    wavelengths=None,
    context=None,
    **_,
)
```

Extract per-object signatures. See class docstring for batch semantics.

Source code in `cuvis_ai/node/spectral_extractor.py`

```python
def forward(
    self,
    cube: torch.Tensor,
    mask: torch.Tensor,
    object_ids: torch.Tensor | None = None,
    wavelengths: np.ndarray | torch.Tensor | None = None,  # noqa: ARG002
    context: Context | None = None,  # noqa: ARG002
    **_: Any,
) -> dict[str, torch.Tensor]:
    """Extract per-object signatures. See class docstring for batch semantics."""
    cube_0 = cube[0]
    height, width, num_channels = cube_0.shape

    mask_2d = mask[0].to(device=cube_0.device)
    mask_2d = self._resize_mask_if_needed(mask_2d, height=height, width=width)

    if object_ids is None:
        resolved_ids = torch.unique(mask_2d[mask_2d != 0], sorted=True).to(torch.int64)
    else:
        resolved_ids = object_ids[0].to(device=cube_0.device, dtype=torch.int64)

    if resolved_ids.numel() == 0:
        empty = torch.empty((1, 0, num_channels), dtype=cube_0.dtype, device=cube_0.device)
        return {"signatures": empty, "signatures_std": empty.clone()}

    signatures: list[torch.Tensor] = []
    signatures_std: list[torch.Tensor] = []
    for obj_id in resolved_ids.tolist():
        obj_mask = mask_2d == int(obj_id)
        if not bool(obj_mask.any()):
            zeros = torch.zeros(num_channels, dtype=cube_0.dtype, device=cube_0.device)
            signatures.append(zeros)
            signatures_std.append(zeros.clone())
            continue

        pixels = cube_0[obj_mask]
        mean, std = _trimmed_stats(
            pixels,
            num_channels,
            min_pixels=self.min_mask_pixels,
            zero_norm_threshold=self.zero_norm_threshold,
            trim_fraction=self.trim_fraction,
        )
        signatures.append(mean)
        signatures_std.append(std)

    signatures_t = torch.stack(signatures, dim=0).unsqueeze(0)
    signatures_std_t = torch.stack(signatures_std, dim=0).unsqueeze(0)
    return {
        "signatures": signatures_t.to(torch.float32),
        "signatures_std": signatures_std_t.to(torch.float32),
    }
```

`SpectralValidity`transformcuvis_ai.node.preprocessorsFlag non-finite, faint, saturated, and out-of-ROI pixels per frame.hsimaskonnxtorch

#### SpectralValidity

```python
SpectralValidity(
    n_features=None,
    expected_wavelengths=None,
    wavelength_tol_nm=1.0,
    norm_floor=1.0,
    saturation_value=None,
    roi_margin_px=0,
    roi_reference_hw=None,
    min_valid_fraction=0.5,
    **kwargs,
)
```

Bases: `Node`

Flag non-finite, faint, saturated, and out-of-ROI pixels per frame.

The saturation rule is :class:`SaturatedPixelDetector`'s with `mask_threshold=0` (any band at or above `saturation_value`); this node adds the other checks and a per-frame status, so a downstream mask can be gated with `valid_mask` and a GUI can say why a frame shows nothing.

Checks run in this order per pixel: non-finite values anywhere in the spectrum, then an L2-norm floor, then any band at or above a saturation value, then a border region-of-interest margin. A frame whose declared band count or wavelength grid does not match `expected_wavelengths` is flagged with `frame_status=2` (input mismatch) and an all-invalid mask, independent of the per-pixel checks; a frame whose valid fraction (after the per-pixel checks) falls below `min_valid_fraction` gets `frame_status=1`. No band is ever treated as foreground or background here.

Parameters:

| Name                   | Type          | Description                                                                                                                                                                                                                      | Default |
| ---------------------- | ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| `n_features`           | `int`         | Expected number of spectral channels; a cube with another count is flagged frame_status=2. None (default) accepts any count.                                                                                                     | `None`  |
| `expected_wavelengths` | `list[float]` | Expected wavelength grid in nm, same length as n_features. When given and an incoming wavelengths input does not match within wavelength_tol_nm, the frame is flagged frame_status=2. None (default) skips the wavelength check. | `None`  |
| `wavelength_tol_nm`    | `float`       | Per-band tolerance for the wavelength-grid check, in nm (default 1.0).                                                                                                                                                           | `1.0`   |
| `norm_floor`           | `float`       | Minimum L2 norm (in the cube's own units) a pixel's spectrum must reach to be considered valid (default 1.0).                                                                                                                    | `1.0`   |
| `saturation_value`     | `float`       | A pixel is flagged saturated when any band is at or above this value. None (default) disables the saturation check.                                                                                                              | `None`  |
| `roi_margin_px`        | `int`         | Border margin, in pixels at the reference resolution roi_reference_hw, excluded from the valid region (default 0).                                                                                                               | `0`     |
| `roi_reference_hw`     | `list[int]`   | [H, W] the margin is specified against; the margin scales with the ratio of the actual frame size to this reference (default [1000, 1080]).                                                                                      | `None`  |
| `min_valid_fraction`   | `float`       | Minimum fraction of per-pixel-valid pixels within the ROI for the frame to be considered frame_status=0 (default 0.5).                                                                                                           | `0.5`   |

Source code in `cuvis_ai/node/preprocessors.py`

```python
def __init__(
    self,
    n_features: int | None = None,
    expected_wavelengths: list[float] | None = None,
    wavelength_tol_nm: float = 1.0,
    norm_floor: float = 1.0,
    saturation_value: float | None = None,
    roi_margin_px: int = 0,
    roi_reference_hw: list[int] | None = None,
    min_valid_fraction: float = 0.5,
    **kwargs: Any,
) -> None:
    if n_features is not None and int(n_features) <= 0:
        raise ValueError(f"n_features must be > 0, got {n_features}")
    if roi_reference_hw is None:
        roi_reference_hw = [1000, 1080]
    if len(roi_reference_hw) != 2:
        raise ValueError("roi_reference_hw must be [H, W]")

    self.n_features = int(n_features) if n_features is not None else None
    self.expected_wavelengths = (
        list(expected_wavelengths) if expected_wavelengths is not None else None
    )
    self.wavelength_tol_nm = float(wavelength_tol_nm)
    self.norm_floor = float(norm_floor)
    self.saturation_value = float(saturation_value) if saturation_value is not None else None
    self.roi_margin_px = int(roi_margin_px)
    self.roi_reference_hw = [int(roi_reference_hw[0]), int(roi_reference_hw[1])]
    self.min_valid_fraction = float(min_valid_fraction)

    super().__init__(
        n_features=self.n_features,
        expected_wavelengths=self.expected_wavelengths,
        wavelength_tol_nm=self.wavelength_tol_nm,
        norm_floor=self.norm_floor,
        saturation_value=self.saturation_value,
        roi_margin_px=self.roi_margin_px,
        roi_reference_hw=self.roi_reference_hw,
        min_valid_fraction=self.min_valid_fraction,
        **kwargs,
    )
```

##### forward

```python
forward(cube, wavelengths=None, **_)
```

Classify every pixel and summarise per-frame status.

Source code in `cuvis_ai/node/preprocessors.py`

```python
def forward(
    self,
    cube: torch.Tensor,
    wavelengths: Any = None,
    **_: Any,
) -> dict[str, torch.Tensor]:
    """Classify every pixel and summarise per-frame status."""
    b, h, w, c = cube.shape
    device = cube.device

    if self._wavelength_mismatch(wavelengths, c):
        valid_mask = torch.zeros(b, h, w, 1, dtype=torch.bool, device=device)
        # Band-count/grid mismatch is not a per-pixel reason; use non-finite
        # as the generic "cannot be evaluated" marker for every pixel.
        invalid_reason = torch.full(
            (b, h, w, 1), _REASON_NON_FINITE, dtype=torch.int32, device=device
        )
        frame_status = torch.full(
            (b,), _STATUS_INPUT_MISMATCH, dtype=torch.int32, device=device
        )
        valid_fraction = torch.zeros(b, dtype=torch.float32, device=device)
        return {
            "valid_mask": valid_mask,
            "invalid_reason": invalid_reason,
            "frame_status": frame_status,
            "valid_fraction": valid_fraction,
        }

    finite = torch.isfinite(cube).all(dim=-1)  # [B, H, W]
    norm = torch.linalg.vector_norm(
        torch.nan_to_num(cube, nan=0.0, posinf=0.0, neginf=0.0), dim=-1
    )
    above_floor = norm >= self.norm_floor

    if self.saturation_value is not None:
        not_saturated = (cube < self.saturation_value).all(dim=-1)
    else:
        not_saturated = torch.ones(b, h, w, dtype=torch.bool, device=device)

    roi = self._roi_mask(h, w, device).unsqueeze(0).expand(b, h, w)

    reason = torch.zeros(b, h, w, dtype=torch.int32, device=device)
    # Priority order: non-finite, then norm floor, then saturation, then ROI.
    reason = torch.where(~roi, torch.full_like(reason, _REASON_OUTSIDE_ROI), reason)
    reason = torch.where(~not_saturated, torch.full_like(reason, _REASON_SATURATED), reason)
    reason = torch.where(~above_floor, torch.full_like(reason, _REASON_LOW_NORM), reason)
    reason = torch.where(~finite, torch.full_like(reason, _REASON_NON_FINITE), reason)

    valid = finite & above_floor & not_saturated & roi
    valid_mask = valid.unsqueeze(-1)
    invalid_reason = reason.unsqueeze(-1)

    roi_counts = roi.reshape(b, -1).sum(dim=1).clamp(min=1)
    valid_counts = valid.reshape(b, -1).sum(dim=1)
    valid_fraction = valid_counts.to(torch.float32) / roi_counts.to(torch.float32)

    frame_status = torch.where(
        valid_fraction < self.min_valid_fraction,
        torch.full((b,), _STATUS_INVALID, dtype=torch.int32, device=device),
        torch.full((b,), _STATUS_OK, dtype=torch.int32, device=device),
    )

    return {
        "valid_mask": valid_mask,
        "invalid_reason": invalid_reason,
        "frame_status": frame_status,
        "valid_fraction": valid_fraction,
    }
```

`Standardize`transformcuvis_ai.node.pretreatments.standardizeSubtract a mean and divide by a standard deviation along a chosen axis.hsinormonnxpretorch

#### Standardize

```python
Standardize(
    axis="channel",
    with_mean=True,
    with_std=True,
    stats=None,
    mean=None,
    std=None,
    ddof=1,
    eps=1e-08,
    eps_mode="floor",
    exclude_folds=None,
    max_initialization_frames=None,
    layout="bhwc",
    **kwargs,
)
```

Bases: `Node`

Subtract a mean and divide by a standard deviation along a chosen axis.

`axis` names what the statistics are taken over:

- `"channel"`: one mean and std per wavelength band over every pixel (autoscaling);
- `"spectrum"`: one mean and std per spectrum over its bands (SNV);
- `"global"`: one scalar mean and std over every value;
- `"spatial"`: one mean and std per band over the height and width of each sample;
- `"location"`: one mean and std per pixel position and band, fit over the training stream;
- a list of dims (`[1, 2, 3]`, `[3]`): reduce exactly those dims.

`stats` says where the numbers come from: `"fit"` estimates them once over the training stream during statistical initialization and keeps them as buffers that travel with the weights (the default for `channel`, `global` and `location`); `"sample"` computes them for every sample in `forward` (the default for `spectrum`, `spatial` and a list of dims); `"given"` takes `mean` and `std` as hparams (per channel, or one value each with `axis="global"`). `axis="location"` takes only `stats="fit"`; `"sample"` and `"given"` raise `ValueError` for it, because a per-sample or given statistic shaped like one frame has no meaning for a sample of a different size. `with_mean=False` only scales, `with_std=False` only centres. `layout="nchw"` reads the cube as `[N, C, H, W]` images instead of `[B, H, W, C]`.

`ddof` (delta degrees of freedom) is the number subtracted from the sample count in the divisor of the variance. `ddof=0` divides by N (the population standard deviation; the numpy and sklearn `StandardScaler` default). `ddof=1` divides by N - 1 (the Bessel-corrected sample standard deviation; the torch `std` default). The two differ by the factor sqrt((N - 1) / N), a uniform scalar on the data that PLS predictions and component selection are invariant to, but reproduced numbers depend on it. The default is 1.

`eps` keeps the division finite, so a flat spectrum or a constant band maps to zero instead of NaN. By default (`eps_mode="floor"`) it is a floor on the standard deviation and leaves every other value untouched; `eps_mode="add"` divides by `std + eps` instead, the formula of the removed z-score nodes, for pipelines that have to reproduce their numbers bit for bit.

A fit pools over the height and width of every frame, so `stats="fit"` takes `channel`, `spatial`, `global` or a list of dims that contains both spatial dims; per-spectrum statistics (`spectrum`) are computed per sample. `axis="location"` is the one named exception: it pools over nothing inside a frame, so the fitted statistic keeps the full `[1, H, W, C]` (or `[1, C, H, W]`) shape and is tied to one frame size, which every later `forward` call must match exactly (a mismatch, including a broadcastable singleton dim, raises `ValueError`). Its fit holds two float64 accumulators the size of one frame (the running mean and the running sum of squared deviations), 16 bytes per value of a frame: about 1 GB for a 1024 x 1024 x 61 frame, and a few times that at the peak while a batch is merged. The fitted node keeps a float32 mean and std of that size. With `stats="fit"`, `exclude_folds` leaves the frames whose `fold` id is listed out of the fit (the node then has a `fold [B]` input), and `max_initialization_frames` stops the fit after that many frames.

`mean` and `std` are listed in `TRAINABLE_BUFFERS`, so a trainrun that unfreezes the node fine-tunes them by gradient.

Replaces: `MeanCenter` is `Standardize(axis="channel", with_std=False)`, `UnitVarianceScaling` is `Standardize(axis="channel", with_mean=False)`, `SNVCorrection` is `Standardize(axis="spectrum")`, `ZScoreNormalizer` is `Standardize(axis="spatial", ddof=0, eps=1e-6, eps_mode="add")`, `ChannelNormalizeNode` is `Standardize(stats="given", layout="nchw", mean=IMAGENET_MEAN, std=IMAGENET_STD)` and `ZScoreNormalizerGlobal` is `Standardize(axis="channel", eps_mode="add")`.

Parameters:

| Name                        | Type                  | Description                                                                                           | Default     |
| --------------------------- | --------------------- | ----------------------------------------------------------------------------------------------------- | ----------- |
| `axis`                      | `str or list[int]`    | "channel", "spectrum", "global", "spatial", "location" or a list of dims in 1..3 (default "channel"). | `'channel'` |
| `with_mean`                 | `bool`                | Subtract the mean (default True).                                                                     | `True`      |
| `with_std`                  | `bool`                | Divide by the standard deviation (default True).                                                      | `True`      |
| `stats`                     | `str or None`         | "fit", "sample" or "given"; None picks the default for axis.                                          | `None`      |
| `mean`                      | `list[float] or None` | The statistics for stats="given", one value per channel or one value in total.                        | `None`      |
| `std`                       | `list[float] or None` | The statistics for stats="given", one value per channel or one value in total.                        | `None`      |
| `ddof`                      | `int`                 | Delta degrees of freedom, 0 or 1 (default 1).                                                         | `1`         |
| `eps`                       | `float`               | Keeps the division finite (default 1e-8); how it applies is set by eps_mode.                          | `1e-08`     |
| `eps_mode`                  | `str`                 | "floor" (default) divides by max(std, eps), "add" by std + eps.                                       | `'floor'`   |
| `exclude_folds`             | `list[int] or None`   | Fold ids left out of the fit (stats="fit" only).                                                      | `None`      |
| `max_initialization_frames` | `int or None`         | Cap on the frames the fit consumes (stats="fit" only); None uses the whole stream.                    | `None`      |
| `layout`                    | `str`                 | "bhwc" (default) or "nchw".                                                                           | `'bhwc'`    |

Source code in `cuvis_ai/node/pretreatments/standardize.py`

```python
def __init__(
    self,
    axis: str | list[int] = "channel",
    with_mean: bool = True,
    with_std: bool = True,
    stats: str | None = None,
    mean: list[float] | None = None,
    std: list[float] | None = None,
    ddof: int = 1,
    eps: float = 1e-8,
    eps_mode: str = "floor",
    exclude_folds: list[int] | None = None,
    max_initialization_frames: int | None = None,
    layout: str = "bhwc",
    **kwargs: Any,
) -> None:
    eps = require_eps(eps)
    if layout not in _LAYOUTS:
        raise ValueError(f"layout must be one of {_LAYOUTS}, got {layout!r}")
    axis = self._check_axis(axis)
    if stats is None:
        stats = "fit" if axis in ("channel", "global", "location") else "sample"
    if stats not in _STATS:
        raise ValueError(f"stats must be one of {_STATS}, got {stats!r}")
    if axis == "location" and stats != "fit":
        raise ValueError(
            f"axis='location' takes only stats='fit', got {stats!r}; a per-sample or "
            "given statistic shaped like one frame has no meaning for another frame size"
        )
    if not (with_mean or with_std):
        raise ValueError("with_mean and with_std are both False; the node would do nothing")
    if ddof not in (0, 1):
        raise ValueError(f"ddof must be 0 or 1, got {ddof!r}")
    if eps_mode not in _EPS_MODES:
        raise ValueError(f"eps_mode must be one of {_EPS_MODES}, got {eps_mode!r}")
    dims = tuple(axis) if isinstance(axis, list) else _AXIS_DIMS[layout][axis]
    if stats == "fit" and axis != "location" and not _SPATIAL_DIMS[layout] <= set(dims):
        raise ValueError(
            f"stats='fit' needs an axis that reduces height and width, got {axis!r}; "
            "the statistics would be tied to one frame size (use stats='sample', or "
            "axis='location' to opt into statistics tied to one frame size)"
        )
    if stats != "fit" and (exclude_folds is not None or max_initialization_frames is not None):
        raise ValueError("exclude_folds and max_initialization_frames need stats='fit'")
    if max_initialization_frames is not None and int(max_initialization_frames) <= 0:
        raise ValueError(
            "max_initialization_frames must be None or a positive integer, "
            f"got {max_initialization_frames}"
        )
    mean, std = self._check_given(stats, axis, with_mean, with_std, mean, std)

    self.axis = axis
    self.with_mean = bool(with_mean)
    self.with_std = bool(with_std)
    self.stats = stats
    self.ddof = int(ddof)
    self.eps = float(eps)
    self.eps_mode = eps_mode
    self.exclude_folds = None if exclude_folds is None else [int(f) for f in exclude_folds]
    self.max_initialization_frames = (
        None if max_initialization_frames is None else int(max_initialization_frames)
    )
    self.layout = layout
    self._dims = dims
    self._requires_initial_fit_override = stats == "fit"
    if self.exclude_folds is None:
        self.INPUT_SPECS = {"cube": type(self).INPUT_SPECS["cube"]}

    super().__init__(
        axis=axis,
        with_mean=self.with_mean,
        with_std=self.with_std,
        stats=stats,
        mean=mean,
        std=std,
        ddof=self.ddof,
        eps=self.eps,
        eps_mode=eps_mode,
        exclude_folds=self.exclude_folds,
        max_initialization_frames=self.max_initialization_frames,
        layout=layout,
        **kwargs,
    )

    if stats == "given":
        shape = [1, 1, 1, 1]
        shape[_CHANNEL_DIM[layout]] = -1
        given = mean if mean is not None else std
        assert given is not None  # _check_given guarantees one of them
        n = len(given)
        self.register_buffer("mean", torch.tensor(mean or [0.0] * n).view(shape))
        self.register_buffer("std", torch.tensor(std or [1.0] * n).view(shape))
    else:
        # Fitted statistics travel with the weights; per-sample ones are computed in forward,
        # so their placeholders are not saved.
        persistent = stats == "fit"
        self.register_buffer("mean", torch.zeros(0), persistent=persistent)
        self.register_buffer("std", torch.zeros(0), persistent=persistent)
```

##### unfreeze

```python
unfreeze()
```

Make fitted or given statistics trainable; a per-sample instance has none to train.

The base class turns every `TRAINABLE_BUFFERS` entry into a Parameter, which would put the per-sample placeholders back into `state_dict()`. They stay unsaved buffers here.

Source code in `cuvis_ai/node/pretreatments/standardize.py`

```python
def unfreeze(self) -> None:
    """Make fitted or given statistics trainable; a per-sample instance has none to train.

    The base class turns every ``TRAINABLE_BUFFERS`` entry into a Parameter, which would put
    the per-sample placeholders back into ``state_dict()``. They stay unsaved buffers here.
    """
    super().unfreeze()
    if self.stats == "sample":
        for name in self.TRAINABLE_BUFFERS:
            placeholder = getattr(self, name).detach()
            delattr(self, name)
            self.register_buffer(name, placeholder, persistent=False)
```

##### statistical_initialization

```python
statistical_initialization(input_stream)
```

Fit the mean and std over the training stream (`stats="fit"` only).

Parameters:

| Name           | Type          | Description                                                           | Default    |
| -------------- | ------------- | --------------------------------------------------------------------- | ---------- |
| `input_stream` | `InputStream` | Port-keyed batches carrying cube, and fold when exclude_folds is set. | *required* |

Source code in `cuvis_ai/node/pretreatments/standardize.py`

```python
@torch.no_grad()
def statistical_initialization(self, input_stream: InputStream) -> None:
    """Fit the mean and std over the training stream (``stats="fit"`` only).

    Parameters
    ----------
    input_stream : InputStream
        Port-keyed batches carrying ``cube``, and ``fold`` when ``exclude_folds`` is set.
    """
    if self.stats != "fit":
        return
    self._statistically_initialized = False
    reduce = (0, *self._dims)
    # Per-batch moments from one var_mean in the input precision, merged across batches with
    # Chan's parallel formula in float64: the same numbers as a float64 Welford pass without
    # upcasting the batch (3 GB less on a 2 x 1024 x 1024 x 61 cube).
    count = 0
    mean = m2 = torch.zeros(0, dtype=torch.float64)
    stat_shape: list[int] = []
    frame_shape: tuple[int, ...] | None = None
    frames = 0
    for batch in input_stream:
        x = batch.get("cube")
        if x is None:
            continue
        if self.exclude_folds is not None:
            fold = batch.get("fold")
            if fold is None:
                raise ValueError(
                    f"{type(self).__name__} needs a 'fold' input in every batch "
                    "when exclude_folds is set"
                )
            excluded = torch.as_tensor(self.exclude_folds, dtype=fold.dtype, device=fold.device)
            x = x[torch.isin(fold, excluded, invert=True).to(x.device)]
        if self.max_initialization_frames is not None:
            remaining = self.max_initialization_frames - frames
            if remaining <= 0:
                break
            x = x[:remaining]
        if x.shape[0] == 0:
            continue
        if self.axis == "location":
            # The fit result is tied to one frame size, so every batch must agree on the
            # full shape after dim 0, compared before flattening: two shapes with the same
            # product (a transposed H and W, say) must not merge silently.
            if frame_shape is None:
                frame_shape = tuple(x.shape[1:])
            elif tuple(x.shape[1:]) != frame_shape:
                raise ValueError(
                    f"{type(self).__name__} with axis='location' needs every frame to have "
                    f"the same shape, got {frame_shape} and {tuple(x.shape[1:])}"
                )
        frames += x.shape[0]
        keep = [d for d in range(x.ndim) if d not in reduce]
        rows = x.permute(*reduce, *keep).reshape(-1, math.prod(x.shape[d] for d in keep))
        rows = rows.to(torch.promote_types(rows.dtype, torch.float32))
        var_b, mean_b = torch.var_mean(rows, dim=0, correction=0)
        m = rows.shape[0]
        mean_b, m2_b = mean_b.double(), var_b.double() * m
        if count == 0:
            mean, m2 = mean_b, m2_b
            stat_shape = [1 if d in reduce else x.shape[d] for d in range(x.ndim)]
        else:
            # In place on the running mean and m2, so a merge does not reallocate the two
            # accumulators (each the size of one frame for axis="location").
            total = count + m
            delta = mean_b - mean
            mean += delta * (m / total)
            m2 += m2_b
            m2 += delta * delta * (count * m / total)
        count += m
    if count < 2:
        raise RuntimeError(
            f"{type(self).__name__}.statistical_initialization needs at least two values "
            "per statistic; the stream gave fewer"
        )
    self._set_stat("mean", mean.reshape(stat_shape))
    self._set_stat("std", (m2 / (count - self.ddof)).clamp_min(0.0).sqrt().reshape(stat_shape))
    self._statistically_initialized = True
```

##### forward

```python
forward(cube, fold=None, **_)
```

Standardize the cube.

Parameters:

| Name   | Type             | Description                                             | Default    |
| ------ | ---------------- | ------------------------------------------------------- | ---------- |
| `cube` | `Tensor`         | Input cube in the node's layout.                        | *required* |
| `fold` | `Tensor or None` | Accepted for wiring symmetry with the fit; unused here. | `None`     |

Returns:

| Type                | Description                                    |
| ------------------- | ---------------------------------------------- |
| `dict[str, Tensor]` | {"cube": standardized} with the input's shape. |

Source code in `cuvis_ai/node/pretreatments/standardize.py`

```python
def forward(self, cube: Tensor, fold: Tensor | None = None, **_: Any) -> dict[str, Tensor]:
    """Standardize the cube.

    Parameters
    ----------
    cube : Tensor
        Input cube in the node's layout.
    fold : Tensor or None, optional
        Accepted for wiring symmetry with the fit; unused here.

    Returns
    -------
    dict[str, Tensor]
        ``{"cube": standardized}`` with the input's shape.
    """
    if self.stats == "sample":
        mean = cube.mean(dim=self._dims, keepdim=True) if self.with_mean else None
        std = (
            cube.std(dim=self._dims, correction=self.ddof, keepdim=True)
            if self.with_std
            else None
        )
    else:
        if self.stats == "fit":
            require_fitted(self)
        if self.axis == "location" and tuple(cube.shape[1:]) != tuple(self.mean.shape[1:]):
            raise ValueError(
                f"{type(self).__name__} with axis='location' was fitted on frames of shape "
                f"{tuple(self.mean.shape[1:])}, got {tuple(cube.shape[1:])}"
            )
        mean, std = self.mean, self.std
    out = cube
    if self.with_mean:
        out = out - mean
    if self.with_std:
        out = out / (std.clamp_min(self.eps) if self.eps_mode == "floor" else std + self.eps)
    return {"cube": out}
```

`TitleOverlay`transformcuvis_ai.node.compositingBurn a text caption into the top-left of each RGB frame, over a translucent box.imgonnxrgb

#### TitleOverlay

```python
TitleOverlay(
    text="",
    font_size=20,
    pad_px=8,
    text_color=(255, 255, 255),
    box_color=(0, 0, 0),
    box_alpha=0.5,
    **kwargs,
)
```

Bases: `Node`

Burn a text caption into the top-left of each RGB frame, over a translucent box.

The caption comes from one of three places, in priority order: the per-frame `caption` input port (a `list[str]`, one entry per frame, so a DataModule can title each montage column), the `text` argument to :meth:`forward`, or the constructor `text` default. Drawn with PIL over a semi-transparent box so it stays legible on any background.

Parameters:

| Name         | Type                   | Description                                                                | Default           |
| ------------ | ---------------------- | -------------------------------------------------------------------------- | ----------------- |
| `text`       | `str`                  | Default caption drawn into every frame when no per-frame caption is wired. | `''`              |
| `font_size`  | `int`                  | Caption font size in points (default 20).                                  | `20`              |
| `pad_px`     | `int`                  | Inset of the caption box from the top-left corner (default 8).             | `8`               |
| `text_color` | `tuple[int, int, int]` | Text and box RGB colours in 0-255.                                         | `(255, 255, 255)` |
| `box_color`  | `tuple[int, int, int]` | Text and box RGB colours in 0-255.                                         | `(255, 255, 255)` |
| `box_alpha`  | `float`                | Opacity of the box behind the text (default 0.5).                          | `0.5`             |

Source code in `cuvis_ai/node/compositing.py`

```python
def __init__(
    self,
    text: str = "",
    font_size: int = 20,
    pad_px: int = 8,
    text_color: tuple[int, int, int] = (255, 255, 255),
    box_color: tuple[int, int, int] = (0, 0, 0),
    box_alpha: float = 0.5,
    **kwargs: Any,
) -> None:
    if not 0.0 <= box_alpha <= 1.0:
        raise ValueError(f"box_alpha must be in [0, 1]; got {box_alpha}")
    # The named font refuses a size below 1; the fallback font takes any size.
    if int(font_size) < 1:
        raise ValueError(f"font_size must be >= 1; got {font_size}")
    # The drawing adds its own alpha to both colours, and PIL takes no fifth channel.
    require_channels((3,), (0, 255), text_color=text_color, box_color=box_color)
    self.text = str(text)
    self.pad_px = int(pad_px)
    # float first: a channel may be a number written as text (`1e2`).
    self.text_color = tuple(int(float(c)) for c in text_color)
    self.box_color = tuple(int(float(c)) for c in box_color)
    self.box_alpha = float(box_alpha)
    super().__init__(
        text=self.text,
        font_size=int(font_size),
        pad_px=self.pad_px,
        text_color=list(self.text_color),
        box_color=list(self.box_color),
        box_alpha=self.box_alpha,
        **kwargs,
    )
    try:
        self._font = ImageFont.truetype("arial.ttf", int(font_size))
    except OSError:
        self._font = ImageFont.load_default()
```

##### forward

```python
forward(frame, caption=None, text=None, **_)
```

Caption each frame from the per-frame `caption` port, `text`, or the default.

Parameters:

| Name      | Type                | Description                                                                                                          | Default    |
| --------- | ------------------- | -------------------------------------------------------------------------------------------------------------------- | ---------- |
| `frame`   | `Tensor`            | RGB frames [B, H, W, 3] in [0, 1].                                                                                   | *required* |
| `caption` | `list[str] or None` | Per-frame captions, one per batch element; takes priority over text and the constructor default. Must have length B. | `None`     |
| `text`    | `str or None`       | Single caption applied to every frame, overriding the constructor default.                                           | `None`     |
| `**_`     | `Any`               | Additional unused keyword arguments (e.g. the pipeline context).                                                     | `{}`       |

Returns:

| Type                | Description                                                                                         |
| ------------------- | --------------------------------------------------------------------------------------------------- |
| `dict[str, Tensor]` | frame float32 [B, H, W, 3] with each caption drawn in; an empty caption leaves its frame unchanged. |

Source code in `cuvis_ai/node/compositing.py`

```python
@torch.no_grad()
def forward(
    self,
    frame: torch.Tensor,
    caption: list[str] | None = None,
    text: str | None = None,
    **_: Any,
) -> dict[str, torch.Tensor]:
    """Caption each frame from the per-frame ``caption`` port, ``text``, or the default.

    Parameters
    ----------
    frame : torch.Tensor
        RGB frames ``[B, H, W, 3]`` in ``[0, 1]``.
    caption : list[str] or None, optional
        Per-frame captions, one per batch element; takes priority over ``text`` and the
        constructor default. Must have length ``B``.
    text : str or None, optional
        Single caption applied to every frame, overriding the constructor default.
    **_ : Any
        Additional unused keyword arguments (e.g. the pipeline ``context``).

    Returns
    -------
    dict[str, torch.Tensor]
        ``frame`` float32 ``[B, H, W, 3]`` with each caption drawn in; an empty caption
        leaves its frame unchanged.
    """
    batch = frame.shape[0]
    if caption is not None:
        if len(caption) != batch:
            raise ValueError(
                f"caption has {len(caption)} entries but the batch has {batch} frames."
            )
        labels = [str(c) for c in caption]
    else:
        single = self.text if text is None else str(text)
        labels = [single] * batch
    out = torch.empty_like(frame)
    for i in range(batch):
        clamped = frame[i].clamp(0.0, 1.0)
        if not labels[i].strip():
            # An empty caption is a no-op: draw no box and pass the frame through.
            out[i] = clamped
            continue
        arr = (clamped * 255).round().to(torch.uint8).cpu().numpy()
        out[i] = torch.from_numpy(self._draw(arr, labels[i])).to(frame.device, frame.dtype)
    return {"frame": out}
```

`TopKIndices`transformcuvis_ai.node.channel_selectorUtility node that surfaces the top-k channel indices from selector weights.dim-redhsinumpyonnxpre

#### TopKIndices

```python
TopKIndices(k, **kwargs)
```

Bases: `Node`

Utility node that surfaces the top-k channel indices from selector weights.

This node extracts the indices of the top-k weighted channels from a selector's weight vector. Useful for introspection and reporting which channels were selected.

Parameters:

| Name | Type  | Description                     | Default    |
| ---- | ----- | ------------------------------- | ---------- |
| `k`  | `int` | Number of top indices to return | *required* |

Attributes:

| Name | Type  | Description                     |
| ---- | ----- | ------------------------------- |
| `k`  | `int` | Number of top indices to return |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def __init__(self, k: int, **kwargs: Any) -> None:
    # torch.topk refuses a negative count on the first weights it gets.
    if int(k) < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    self.k = int(k)
    super().__init__(k=self.k, **kwargs)
```

##### forward

```python
forward(weights, **_)
```

Return the indices of the top-k weighted channels.

Parameters:

| Name      | Type     | Description                            | Default    |
| --------- | -------- | -------------------------------------- | ---------- |
| `weights` | `Tensor` | Channel selection weights [n_channels] | *required* |

Returns:

| Type                | Description                                            |
| ------------------- | ------------------------------------------------------ |
| `dict[str, Tensor]` | Dictionary with "indices" key containing top-k indices |

Source code in `cuvis_ai/node/channel_selector.py`

```python
def forward(self, weights: torch.Tensor, **_: Any) -> dict[str, torch.Tensor]:
    """Return the indices of the top-k weighted channels.

    Parameters
    ----------
    weights : torch.Tensor
        Channel selection weights [n_channels]

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary with "indices" key containing top-k indices
    """
    top_k = min(self.k, weights.shape[-1]) if weights.numel() else 0
    if top_k == 0:
        return {"indices": torch.zeros(0, dtype=torch.int64, device=weights.device)}

    _, indices = torch.topk(weights, top_k)
    return {"indices": indices}
```

`TwoStageBinaryDecider`transformcuvis_ai.node.deciders.two_stage_deciderTwo-stage binary decider: optional image-level gate + pixel mask.calibclassnumpypost

#### TwoStageBinaryDecider

```python
TwoStageBinaryDecider(
    image_threshold=None,
    top_k_fraction=0.001,
    quantile=0.995,
    pixel_threshold=None,
    reduce_dims=None,
    **kwargs,
)
```

Bases: `BinaryDecider`

Two-stage binary decider: optional image-level gate + pixel mask.

Stage 1 is the image gate: the mean of the top `top_k_fraction` per-pixel scores must reach `image_threshold` or the frame gets a blank mask. `image_threshold=None` (the default) turns the gate off, so every frame reaches stage 2; a training preset ships it as `null` and :meth:`calibrate` (the in-training calibration phase, or the `calibrate-thresholds` CLI) fills in the value fitted on the labelled validation split.

Stage 2 uses the calibrated absolute `pixel_threshold` (raw score space) when one is set and otherwise falls back to the per-frame `quantile` cutoff, which flags a fixed fraction of every gated frame.

At the TRAIN, VAL and TEST stages the quantile fallback only runs once the decider is calibrated (:attr:`is_calibrated`: both `image_threshold` and `pixel_threshold` set); an uncalibrated decider emits no `decisions` there at all, so stale fallback numbers never reach the thresholded metrics before a calibration has run. At INFERENCE, or with no execution context, the quantile fallback always applies: with both thresholds unset this node is `QuantileBinaryDecider` for `[B, H, W, 1]` input, decision for decision.

Both thresholds are also optional inputs of shape `[1]`: a value on the port replaces the hparam for that call only (a value on a `None` `image_threshold` turns the gate on for the call), so a GUI slider needs no pipeline reload and the yaml keeps the default. The withholding above looks at the hparams alone.

Beside `decisions` the node reports per-frame statistics named after the port they describe, the convention a GUI can rely on for any tunable port `<p>`: `<p>_range` `[B, 2]` (the slider span), `<p>_value` `[B]` (the value in effect, NaN while the stage is off) and `<p>_score` `[B]` (the frame statistic compared against it). Here: `pixel_threshold_range` (the finite per-pixel score span after the channel max), `pixel_threshold_value` (the stage-2 cutoff: input, hparam or the frame's quantile, reported for gated-out frames too), `image_threshold_range` (0 and the frame's maximum score, ordered), `image_threshold_value` (the gate, NaN while off) and `image_threshold_score` (the top-k mean, computed for every frame). They are absent exactly when `decisions` is.

:meth:`calibrate` fits the F1 optimum unless the trainrun's calibration block, handed in as `objective`, names a target: `"precision"` or `"recall"` with a `target` in [0, 1], measured at the `"pixels"` level (pooled over the split) or the `"frames"` level (a frame counts as flagged when any of its pixels is, the evaluation's definition). The block stays in the trainrun; the pipeline yaml carries only the thresholds it produced.

Source code in `cuvis_ai/node/deciders/two_stage_decider.py`

```python
def __init__(
    self,
    image_threshold: float | None = None,
    top_k_fraction: float = 0.001,
    quantile: float = 0.995,
    pixel_threshold: float | None = None,
    reduce_dims: Sequence[int] | None = None,
    **kwargs,
) -> None:
    # Both thresholds are compared in raw score space (see forward), and raw anomaly
    # scores are unbounded - a [0, 1] cap would make calibrated values unrepresentable.
    # None switches the respective stage off; non-numbers are refused by name.
    self.image_threshold = optional_finite("image_threshold", image_threshold)
    if not 0.0 < top_k_fraction <= 1.0:
        raise ValueError("top_k_fraction must be in (0, 1]")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be within [0, 1]")
    self.pixel_threshold = optional_finite("pixel_threshold", pixel_threshold)

    self.top_k_fraction = float(top_k_fraction)
    self.quantile = float(quantile)
    self.reduce_dims = (
        tuple(int(dim) for dim in reduce_dims) if reduce_dims is not None else None
    )
    super().__init__(
        image_threshold=self.image_threshold,
        top_k_fraction=self.top_k_fraction,
        quantile=self.quantile,
        pixel_threshold=self.pixel_threshold,
        reduce_dims=self.reduce_dims,
        **kwargs,
    )
    self._withheld_stages_logged: set[ExecutionStage] = set()
```

##### is_calibrated

```python
is_calibrated
```

Whether both `image_threshold` and `pixel_threshold` are set.

A decider still missing either value has never been calibrated (or the pipeline ships it uncalibrated on purpose); :meth:`forward` then withholds `decisions` at the TRAIN, VAL and TEST stages instead of falling back to the per-frame quantile.

##### calibration_image_scores

```python
calibration_image_scores(pixel_scores)
```

The stage-1 statistic per frame: the top-k mean `forward` computes.

Source code in `cuvis_ai/node/deciders/two_stage_decider.py`

```python
def calibration_image_scores(self, pixel_scores: np.ndarray) -> np.ndarray:
    """The stage-1 statistic per frame: the top-k mean ``forward`` computes."""
    return threshold_search.topk_mean_scores(pixel_scores, self.top_k_fraction)
```

##### forward

```python
forward(
    logits,
    context=None,
    *,
    image_threshold=None,
    pixel_threshold=None,
    **_,
)
```

Apply the optional image-level gate, then the pixel-level cutoff.

Stage 1 (only while the gate is set): the image score is the mean of the top-k per-pixel scores (`k = ceil(top_k_fraction * pixels)`, at least 1). A frame below the gate gets a blank mask. With the gate off every frame goes straight to stage 2; the image score is still reported.

Stage 2: the absolute pixel cutoff when set, otherwise the per-frame `quantile` cutoff over the frame's own scores.

Each threshold is the `[1]` input when one is given for this call, else the hparam.

Before either stage, an uncalibrated decider (:attr:`is_calibrated` false) at the TRAIN, VAL or TEST stage returns no outputs at all and logs once per stage, at info level, that thresholds are unset; the quantile fallback survives only at INFERENCE, or when no context is given.

Parameters:

| Name              | Type      | Description                                  | Default                                                                      |
| ----------------- | --------- | -------------------------------------------- | ---------------------------------------------------------------------------- |
| `logits`          | `Tensor`  | Anomaly scores [B, H, W, C] or [B, H, W, 1]. | *required*                                                                   |
| `image_threshold` | \`Tensor  | None\`                                       | Image gate for this call, shape [1]; None uses the hparam.                   |
| `pixel_threshold` | \`Tensor  | None\`                                       | Pixel cutoff for this call, shape [1]; None uses the hparam or the quantile. |
| `context`         | \`Context | None\`                                       | Execution context carrying the stage; None behaves like INFERENCE.           |
| `**_`             | `Any`     | Additional unused keyword arguments.         | `{}`                                                                         |

Returns:

| Type                | Description                                                                                                                                   |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `dict[str, Tensor]` | decisions [B, H, W, 1] and the five per-frame statistics of the class docstring, or an empty dictionary while uncalibrated outside INFERENCE. |

Raises:

| Type         | Description                                                                  |
| ------------ | ---------------------------------------------------------------------------- |
| `ValueError` | An input of another shape than [1] or a non-finite value, named by its port. |

Notes

Multi-channel inputs reduce to the per-pixel max across channels before either comparison. The ranges are taken over finite scores only (`[0, 0]` without one). Debug logging is lazy: nothing is formatted, and no tensor is synchronized for logging, unless the debug level is enabled.

Source code in `cuvis_ai/node/deciders/two_stage_decider.py`

```python
def forward(
    self,
    logits: Tensor,
    context: Context | None = None,
    *,
    image_threshold: Tensor | None = None,
    pixel_threshold: Tensor | None = None,
    **_: Any,
) -> dict[str, Tensor]:
    """Apply the optional image-level gate, then the pixel-level cutoff.

    Stage 1 (only while the gate is set): the image score is the mean of the top-k
    per-pixel scores (``k = ceil(top_k_fraction * pixels)``, at least 1). A frame below
    the gate gets a blank mask. With the gate off every frame goes straight to stage 2;
    the image score is still reported.

    Stage 2: the absolute pixel cutoff when set, otherwise the per-frame ``quantile``
    cutoff over the frame's own scores.

    Each threshold is the ``[1]`` input when one is given for this call, else the hparam.

    Before either stage, an uncalibrated decider (:attr:`is_calibrated` false) at the
    TRAIN, VAL or TEST stage returns no outputs at all and logs once per stage, at info
    level, that thresholds are unset; the quantile fallback survives only at INFERENCE,
    or when no context is given.

    Parameters
    ----------
    logits : Tensor
        Anomaly scores [B, H, W, C] or [B, H, W, 1].
    image_threshold : Tensor | None
        Image gate for this call, shape [1]; ``None`` uses the hparam.
    pixel_threshold : Tensor | None
        Pixel cutoff for this call, shape [1]; ``None`` uses the hparam or the quantile.
    context : Context | None
        Execution context carrying the stage; ``None`` behaves like INFERENCE.
    **_ : Any
        Additional unused keyword arguments.

    Returns
    -------
    dict[str, Tensor]
        ``decisions`` [B, H, W, 1] and the five per-frame statistics of the class
        docstring, or an empty dictionary while uncalibrated outside INFERENCE.

    Raises
    ------
    ValueError
        An input of another shape than [1] or a non-finite value, named by its port.

    Notes
    -----
    Multi-channel inputs reduce to the per-pixel max across channels before either
    comparison. The ranges are taken over finite scores only (``[0, 0]`` without one).
    Debug logging is lazy: nothing is formatted, and no tensor is synchronized for
    logging, unless the debug level is enabled.
    """
    if not self.is_calibrated and context is not None and context.stage in _WITHHOLDING_STAGES:
        if context.stage not in self._withheld_stages_logged:
            self._withheld_stages_logged.add(context.stage)
            logger.info("thresholds unset, no decisions until the calibration")
        return {}

    gate = call_threshold("image_threshold", image_threshold, self.image_threshold)
    pixel_cut = call_threshold("pixel_threshold", pixel_threshold, self.pixel_threshold)

    tensor = logits
    decisions = []
    pixel_ranges, cutoffs, image_ranges, image_scores = [], [], [], []
    for b in range(tensor.shape[0]):
        scores = tensor[b]  # [H, W, C] or [H, W]
        pixel_scores = scores.max(dim=-1)[0] if scores.dim() == 3 else scores

        # Per-frame statistics for a GUI control: finite scores only, no device sync.
        finite = torch.isfinite(pixel_scores)
        zero = torch.zeros((), dtype=pixel_scores.dtype, device=pixel_scores.device)
        low = pixel_scores.masked_fill(~finite, math.inf).amin()
        high = pixel_scores.masked_fill(~finite, -math.inf).amax()
        low = torch.where(torch.isinf(low), zero, low)
        high = torch.where(torch.isinf(high), zero, high)
        pixel_ranges.append(torch.stack((low, high)))
        image_ranges.append(torch.stack((torch.minimum(zero, high), torch.maximum(zero, high))))

        # Stage 1 statistic, computed for every frame: the gate compares it when on, a
        # GUI marks it on the slider when off. Shared with calibrate(), so a calibrated
        # gate is exact here.
        image_score = threshold_search.frame_image_score(pixel_scores, self.top_k_fraction)
        image_scores.append(image_score)

        # Stage 2 cutoff, resolved before the gate decision so a gated-out frame reports
        # the cutoff it would use. An absolute threshold takes precedence: it is compared
        # in raw score space (the same space this node receives - no sigmoid), so the
        # flagged region follows the anomaly's size. The per-frame quantile fallback
        # flags a fixed fraction of every frame regardless of how much of it is
        # anomalous; over the full [H, W, C] slice it matches QuantileBinaryDecider's
        # reduction over (H, W, C).
        if pixel_cut is not None:
            threshold = torch.tensor(pixel_cut, dtype=scores.dtype, device=scores.device)
        else:
            threshold = torch.quantile(scores, self.quantile)
        cutoffs.append(threshold.reshape(()))

        # Stage 1: image-level gate, skipped when no threshold is set.
        if gate is not None:
            k = threshold_search.topk_count(pixel_scores.numel(), self.top_k_fraction)
            # Lazy args (bound as defaults so each frame logs its own values): nothing
            # is formatted unless the debug level is enabled.
            if image_score < gate:
                logger.opt(lazy=True).debug(
                    "TwoStageDecider[batch={}]: image_score={} < image_threshold={}, "
                    "returning blank mask",
                    lambda b=b: b,
                    lambda s=image_score: f"{s:.6f}",
                    lambda g=gate: f"{g:.6f}",
                )
                decisions.append(
                    torch.zeros(
                        (*pixel_scores.shape, 1), dtype=torch.bool, device=tensor.device
                    )
                )
                continue
            logger.opt(lazy=True).debug(
                "TwoStageDecider[batch={}]: k={}, image_score={} >= image_threshold={}",
                lambda b=b: b,
                lambda k=k: k,
                lambda s=image_score: f"{s:.6f}",
                lambda g=gate: f"{g:.6f}",
            )

        decisions.append((pixel_scores >= threshold).unsqueeze(-1).to(torch.bool))

    return {
        "decisions": torch.stack(decisions, dim=0),
        "pixel_threshold_range": torch.stack(pixel_ranges).to(torch.float32),
        "pixel_threshold_value": torch.stack(cutoffs).to(torch.float32),
        "image_threshold_range": torch.stack(image_ranges).to(torch.float32),
        "image_threshold_value": torch.full(
            (tensor.shape[0],),
            math.nan if gate is None else gate,
            dtype=torch.float32,
            device=tensor.device,
        ),
        "image_threshold_score": torch.tensor(
            image_scores, dtype=torch.float32, device=tensor.device
        ),
    }
```

`WaferRoiMask`wafer_thickness[↗](https://github.com/cubert-hyperspectral/cuvis-ai-wafer-thickness "Open plugin repo")transformcuvis_ai_wafer_thickness.node.wafer_roi_maskWafer mask from a fixed region of interest (circle or rectangle).maskpretorch

Wafer mask from a fixed region of interest (circle or rectangle).

Inputs

| Port   | Dtype     | Shape              | Description                                                          |
| ------ | --------- | ------------------ | -------------------------------------------------------------------- |
| `cube` | `float32` | `[-1, -1, -1, -1]` | Hyperspectral cube [B, H, W, C]; only its shape and device are used. |

Outputs

| Port   | Dtype   | Shape          | Description                                                |
| ------ | ------- | -------------- | ---------------------------------------------------------- |
| `mask` | `int32` | `[-1, -1, -1]` | Fixed region mask [B, H, W]; non-zero = inside the region. |

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-wafer-thickness/tree/v0.4.0)

`WaferSegmentation`wafer_thickness[↗](https://github.com/cubert-hyperspectral/cuvis-ai-wafer-thickness "Open plugin repo")transformcuvis_ai_wafer_thickness.node.wafer_segmentationSegment a wafer from a flat background by spectral contrast.hsimasknumpysegtorch

Segment a wafer from a flat background by spectral contrast.

Inputs

| Port          | Dtype     | Shape              | Description                                  |
| ------------- | --------- | ------------------ | -------------------------------------------- |
| `cube`        | `float32` | `[-1, -1, -1, -1]` | Hyperspectral reflectance cube [B, H, W, C]. |
| `wavelengths` | `int32`   | `[-1]`             | Wavelengths [C] in nm.                       |

Outputs

| Port   | Dtype   | Shape          | Description                             |
| ------ | ------- | -------------- | --------------------------------------- |
| `mask` | `int32` | `[-1, -1, -1]` | Wafer mask [B, H, W]; non-zero = wafer. |

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-wafer-thickness/tree/v0.4.0)

`WaferThickness`wafer_thickness[↗](https://github.com/cubert-hyperspectral/cuvis-ai-wafer-thickness "Open plugin repo")transformcuvis_ai_wafer_thickness.node.wafer_thicknessPer-pixel film thickness [nm] from interference-order peak positions.hsinumpyregtorch

Per-pixel film thickness [nm] from interference-order peak positions.

Inputs

| Port            | Dtype     | Shape              | Description                                                               |
| --------------- | --------- | ------------------ | ------------------------------------------------------------------------- |
| `cube`          | `float32` | `[-1, -1, -1, -1]` | Hyperspectral reflectance cube [B, H, W, C].                              |
| `wavelengths`   | `int32`   | `[-1]`             | Wavelengths [C] in nm.                                                    |
| `mask` optional | `int32`   | `[-1, -1, -1]`     | Wafer mask [B, H, W]; non-zero = analyse. Optional: omitted = all pixels. |

Outputs

| Port          | Dtype     | Shape          | Description                                                                                                     |
| ------------- | --------- | -------------- | --------------------------------------------------------------------------------------------------------------- |
| `thickness`   | `float32` | `[-1, -1, -1]` | Per-pixel film thickness [B, H, W] in nm; NaN outside mask.                                                     |
| `uncertainty` | `float32` | `[-1, -1, -1]` | Std of per-order thickness estimates [B, H, W] in nm (lower is better; 0 for a single order); NaN outside mask. |

[View plugin repo (v0.4.0)](https://github.com/cubert-hyperspectral/cuvis-ai-wafer-thickness/tree/v0.4.0)

`YOLOPostprocess`ultralytics[↗](https://github.com/cubert-hyperspectral/cuvis-ai-ultralytics "Open plugin repo")transformcuvis_ai_ultralytics.nodeUltralytics NMS + box scaling postprocess for YOLO raw tensors.bboxdetposttorch

Ultralytics NMS + box scaling postprocess for YOLO raw tensors.

Inputs

| Port             | Dtype     | Shape          | Description     |
| ---------------- | --------- | -------------- | --------------- |
| `raw_preds`      | `float32` | `[-1, -1, -1]` | Raw YOLO tensor |
| `model_input_hw` | `int64`   | `[-1, 2]`      | Model H,W       |
| `orig_hw`        | `int64`   | `[-1, 2]`      | Original H,W    |

Outputs

| Port           | Dtype     | Shape         | Description           |
| -------------- | --------- | ------------- | --------------------- |
| `bboxes`       | `float32` | `[-1, -1, 4]` | Final boxes [B, N, 4] |
| `category_ids` | `int64`   | `[-1, -1]`    | Class ids [B, N]      |
| `confidences`  | `float32` | `[-1, -1]`    | Scores [B, N]         |

[View plugin repo (v0.1.5)](https://github.com/cubert-hyperspectral/cuvis-ai-ultralytics/tree/v0.1.5)

`YOLOPreprocess`ultralytics[↗](https://github.com/cubert-hyperspectral/cuvis-ai-ultralytics "Open plugin repo")transformcuvis_ai_ultralytics.nodeConvert RGB images to stride-aligned channel-first tensors for YOLO.imgprergbtorch

Convert RGB images to stride-aligned channel-first tensors for YOLO.

Inputs

| Port        | Dtype     | Shape             | Description                      |
| ----------- | --------- | ----------------- | -------------------------------- |
| `rgb_image` | `float32` | `[-1, -1, -1, 3]` | RGB image [B, H, W, 3] in [0, 1] |

Outputs

| Port             | Dtype     | Shape             | Description                                                |
| ---------------- | --------- | ----------------- | ---------------------------------------------------------- |
| `preprocessed`   | `float32` | `[-1, 3, -1, -1]` | Channel-first RGB [B, 3, H', W'] stride-aligned, in [0, 1] |
| `model_input_hw` | `int64`   | `[-1, 2]`         | Padded model input [H', W'] per sample                     |
| `orig_hw`        | `int64`   | `[-1, 2]`         | Original image [H, W] per sample before preprocessing      |

[View plugin repo (v0.1.5)](https://github.com/cubert-hyperspectral/cuvis-ai-ultralytics/tree/v0.1.5)

`AnomalyMask`visualizercuvis_ai.node.anomaly_visualizationVisualize anomaly detection with GT and predicted masks.anomevalmask

#### AnomalyMask

```python
AnomalyMask(channel, up_to=None, **kwargs)
```

Bases: `Node`

Visualize anomaly detection with GT and predicted masks.

Creates side-by-side visualizations showing ground truth masks, predicted masks, and overlay comparisons on hyperspectral cube images. The overlay shows:

- Green: True Positives (correct anomaly detection)
- Red: False Positives (false alarms)
- Yellow: False Negatives (missed anomalies)

Also displays IoU and other metrics. Returns a list of Artifact objects for logging to monitoring systems.

Runs during validation and test, where the TensorBoard sink consumes the artifacts; inference pipelines skip it (`Predictor.predict(stage=ExecutionStage.TEST)` runs it over a labeled split).

Parameters:

| Name      | Type  | Description                                                                    | Default    |
| --------- | ----- | ------------------------------------------------------------------------------ | ---------- |
| `channel` | `int` | Channel index to use for cube visualization (required)                         | *required* |
| `up_to`   | `int` | Maximum number of images to visualize. If None, visualizes all (default: None) | `None`     |

Examples:

```pycon
>>> decider = BinaryDecider(threshold=0.2)
>>> viz_mask = AnomalyMask(channel=30, up_to=5)
>>> tensorboard_node = TensorBoardMonitorNode(output_dir="./runs")
>>> graph.connect(
...     (logit_head.logits, decider.data),
...     (decider.decisions, viz_mask.decisions),
...     (data_node.mask, viz_mask.mask),
...     (data_node.cube, viz_mask.cube),
...     (viz_mask.artifacts, tensorboard_node.artifacts),
... )
```

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
def __init__(self, channel: int, up_to: int | None = None, **kwargs) -> None:
    self.channel = channel
    self.up_to = up_to
    super().__init__(channel=channel, up_to=up_to, **kwargs)
```

##### forward

```python
forward(
    cube, context, decisions=None, mask=None, scores=None
)
```

Create anomaly mask visualizations with GT/pred comparison.

Parameters:

| Name        | Type      | Description                                    | Default                                                                                                                                                                                                                                                                               |
| ----------- | --------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cube`      | `Tensor`  | Original cube [B, H, W, C] for visualization   | *required*                                                                                                                                                                                                                                                                            |
| `context`   | `Context` | Execution context with stage, epoch, batch_idx | *required*                                                                                                                                                                                                                                                                            |
| `decisions` | \`Tensor  | None\`                                         | Binary anomaly decisions [B, H, W, 1]. None while an uncalibrated decider upstream withholds them outside inference; the panel then draws the score heatmap (when scores is given, else the raw cube channel) and the ground truth, and omits the mask overlay and prediction panels. |
| `mask`      | \`Tensor  | None\`                                         | Ground truth anomaly mask [B, H, W, 1] (optional)                                                                                                                                                                                                                                     |
| `scores`    | \`Tensor  | None\`                                         | Anomaly logits [B, H, W, 1]; with a ground-truth mask, the per-image average precision joins the overlay title                                                                                                                                                                        |

Returns:

| Type   | Description                                                         |
| ------ | ------------------------------------------------------------------- |
| `dict` | Dictionary with "artifacts" key containing list of Artifact objects |

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
def forward(
    self,
    cube: torch.Tensor,
    context: Context,
    decisions: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    scores: torch.Tensor | None = None,
) -> dict:
    """Create anomaly mask visualizations with GT/pred comparison.

    Parameters
    ----------
    cube : torch.Tensor
        Original cube [B, H, W, C] for visualization
    context : Context
        Execution context with stage, epoch, batch_idx
    decisions : torch.Tensor | None
        Binary anomaly decisions [B, H, W, 1]. ``None`` while an uncalibrated
        decider upstream withholds them outside inference; the panel then draws
        the score heatmap (when ``scores`` is given, else the raw cube channel)
        and the ground truth, and omits the mask overlay and prediction panels.
    mask : torch.Tensor | None
        Ground truth anomaly mask [B, H, W, 1] (optional)
    scores : torch.Tensor | None
        Anomaly logits [B, H, W, 1]; with a ground-truth mask, the
        per-image average precision joins the overlay title

    Returns
    -------
    dict
        Dictionary with "artifacts" key containing list of Artifact objects
    """
    # Extract context information
    stage = context.stage.value
    epoch = context.epoch
    batch_idx = context.batch_idx

    cube_np = cube.detach().cpu().numpy()  # [B, H, W, C]

    if decisions is None:
        return {
            "artifacts": self._forward_without_decisions(
                cube_np,
                context,
                mask=mask,
                scores=scores,
                stage=stage,
                epoch=epoch,
                batch_idx=batch_idx,
            )
        }

    # Use decisions directly (already binary)
    pred_mask = decisions.float()

    # Convert to numpy and squeeze channel dimension
    pred_mask_np = pred_mask.detach().cpu().numpy().squeeze(-1)  # [B, H, W]

    # Determine if we should use ground truth
    # Skip GT comparison if: mask not provided, inference stage, or mask is all zeros
    use_gt = (
        mask is not None and context.stage != ExecutionStage.INFERENCE and mask.any().item()
    )

    # Process ground truth mask if available
    gt_mask_np = None
    batch_iou = None
    if use_gt:
        gt_mask_np = mask.detach().cpu().numpy().squeeze(-1)  # [B, H, W]

        # Add binary mask assertion
        unique_values = np.unique(gt_mask_np)
        if not np.all(np.isin(unique_values, [0, 1, True, False])):
            raise ValueError(
                f"AnomalyMask expects binary masks with only values {{0, 1}}. "
                f"Found unique values: {unique_values}. "
                f"Ensure LentilsAnomolyDataNode is configured with anomaly_class_ids "
                f"to convert multi-class masks to binary."
            )

        # Compute batch-level IoU (matches AnomalyDetectionMetrics computation)
        batch_gt = gt_mask_np > 0.5  # [B, H, W] bool
        batch_pred = pred_mask_np > 0.5  # [B, H, W] bool
        batch_tp = np.logical_and(batch_pred, batch_gt).sum()
        batch_fp = np.logical_and(batch_pred, ~batch_gt).sum()
        batch_fn = np.logical_and(~batch_pred, batch_gt).sum()
        batch_iou = batch_tp / (batch_tp + batch_fp + batch_fn + 1e-8)

    # Determine how many images to visualize from this batch
    batch_size = pred_mask_np.shape[0]
    up_to_batch = batch_size if self.up_to is None else min(batch_size, self.up_to)

    # List to collect artifacts
    artifacts = []

    # Loop through each image in the batch up to the limit
    for i in range(up_to_batch):
        # Get predicted mask for this image
        pred = pred_mask_np[i] > 0.5  # [H, W] bool

        # Get cube channel for visualization
        cube_img = cube_np[i]  # [H, W, C]
        cube_channel = cube_img[:, :, self.channel]

        # Normalize cube channel to [0, 1] for display
        cube_norm = (cube_channel - cube_channel.min()) / (
            cube_channel.max() - cube_channel.min() + 1e-8
        )

        if use_gt:
            # Mode A: Full comparison with ground truth
            assert gt_mask_np is not None, "gt_mask_np should not be None when use_gt is True"
            gt = gt_mask_np[i] > 0.5  # [H, W] bool

            tp_count = np.logical_and(pred, gt).sum()
            fp_count = np.logical_and(pred, ~gt).sum()
            fn_count = np.logical_and(~pred, gt).sum()

            precision = tp_count / (tp_count + fp_count + 1e-8)
            recall = tp_count / (tp_count + fn_count + 1e-8)
            iou = tp_count / (tp_count + fp_count + fn_count + 1e-8)

            # Create figure with 3 subplots
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))

            # Subplot 1: Ground truth mask
            axes[0].imshow(gt, cmap="gray", aspect="auto")
            axes[0].set_title("Ground Truth Mask")
            _label_axes(axes[0])

            # Subplot 2: Cube with TP/FP/FN overlay
            per_image_ap = (
                _per_image_average_precision(scores, mask, i) if scores is not None else None
            )

            axes[1].imshow(cube_norm, cmap="gray", aspect="auto")

            overlay = _confusion_overlay(pred, gt)

            overlay_title = f"Overlay (Channel {self.channel}) - IoU: {iou:.3f}"
            if per_image_ap is not None:
                overlay_title += f" | AP: {per_image_ap:.3f}"
            overlay_title += "\nGreen=TP, Red=FP, Yellow=FN"

            axes[1].imshow(overlay, aspect="auto")
            axes[1].set_title(overlay_title)
            _label_axes(axes[1])

            # Subplot 3: Predicted mask with metrics in title
            axes[2].imshow(pred, cmap="gray", aspect="auto")

            # Add metrics as title (smaller font)
            metrics_title = (
                f"Predicted Mask\nIoU: {iou:.4f} | Prec: {precision:.4f} | Rec: {recall:.4f}"
            )
            if per_image_ap is not None:
                metrics_title += f" | AP: {per_image_ap:.4f}"
            metrics_title += f"\nBatch IoU: {batch_iou:.4f} (all {batch_size} imgs) | Ch: {self.channel}/{cube_img.shape[2]}"
            axes[2].set_title(metrics_title, fontsize=9)
            _label_axes(axes[2])

            log_msg = f"Created anomaly mask artifact ({i + 1}/{up_to_batch}): IoU: {iou:.3f}"
        else:
            # Mode B: Prediction-only visualization (no ground truth)
            # Create figure with 2 subplots
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))

            # Subplot 1: Cube with predicted overlay
            axes[0].imshow(cube_norm, cmap="gray", aspect="auto")

            overlay = _confusion_overlay(pred, None)

            axes[0].imshow(overlay, aspect="auto")
            axes[0].set_title(
                f"Prediction Overlay (Channel {self.channel})\nCyan=Predicted Anomalies"
            )
            _label_axes(axes[0])

            # Subplot 2: Predicted mask
            axes[1].imshow(pred, cmap="gray", aspect="auto")
            axes[1].set_title("Predicted Mask")
            _label_axes(axes[1])

            # Add statistics as text
            pred_pixels = pred.sum()
            total_pixels = pred.size
            pred_ratio = pred_pixels / total_pixels

            stats_text = (
                f"Prediction Stats:\n"
                f"Anomaly pixels: {pred_pixels}\n"
                f"Total pixels: {total_pixels}\n"
                f"Anomaly ratio: {pred_ratio:.4f}\n"
                f"\n"
                f"Channel: {self.channel}/{cube_img.shape[2]}\n"
                f"\n"
                f"Mode: Inference/No GT"
            )

            fig.text(
                0.98,
                0.5,
                stats_text,
                ha="left",
                va="center",
                bbox={
                    "boxstyle": "round",
                    "facecolor": "lightblue",
                    "alpha": 0.5,
                },
                fontfamily="monospace",
            )

            log_msg = (
                f"Created anomaly mask artifact ({i + 1}/{up_to_batch}): prediction-only mode"
            )

        # Add main title with epoch/batch info
        fig.suptitle(
            f"Anomaly Mask Visualization - {stage} E{epoch} B{batch_idx} Img{i}",
            fontsize=14,
            fontweight="bold",
        )

        plt.tight_layout()

        # Convert figure to numpy array (RGB format)
        img_array = fig_to_array(fig, dpi=150)

        # Create Artifact object
        artifact = Artifact(
            name=f"anomaly_mask_img{i:02d}",
            stage=context.stage,
            epoch=context.epoch,
            batch_idx=context.batch_idx,
            value=img_array,
            el_id=i,
            desc=f"Anomaly mask for {stage} epoch {epoch}, batch {batch_idx}, image {i}",
            type=ArtifactType.IMAGE,
        )
        artifacts.append(artifact)

        logger.info(log_msg)

        plt.close(fig)

    # Return artifacts
    return {"artifacts": artifacts}
```

`BBoxesOverlayNode`visualizercuvis_ai.node.anomaly_visualizationTorch-only bounding-box overlay renderer for YOLO-style detections.bboxrgb

#### BBoxesOverlayNode

```python
BBoxesOverlayNode(
    line_thickness=2,
    draw_labels=False,
    draw_sparklines=False,
    sparkline_height=24,
    hide_untracked=False,
    **kwargs,
)
```

Bases: `Node`

Torch-only bounding-box overlay renderer for YOLO-style detections.

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
def __init__(
    self,
    line_thickness: int = 2,
    draw_labels: bool = False,
    draw_sparklines: bool = False,
    sparkline_height: int = 24,
    hide_untracked: bool = False,
    **kwargs,
) -> None:
    self.line_thickness = int(line_thickness)
    self.draw_labels = bool(draw_labels)
    self.draw_sparklines = bool(draw_sparklines)
    self.sparkline_height = int(sparkline_height)
    self.hide_untracked = bool(hide_untracked)
    super().__init__(
        line_thickness=line_thickness,
        draw_labels=draw_labels,
        draw_sparklines=draw_sparklines,
        sparkline_height=sparkline_height,
        hide_untracked=hide_untracked,
        **kwargs,
    )
```

##### forward

```python
forward(
    rgb_image,
    bboxes,
    category_ids,
    frame_id=None,
    confidences=None,
    spectral_signatures=None,
    **_,
)
```

Overlay bbox edges with deterministic per-class colors.

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
@torch.no_grad()
def forward(
    self,
    rgb_image: torch.Tensor,
    bboxes: torch.Tensor,
    category_ids: torch.Tensor,
    frame_id: torch.Tensor | None = None,
    confidences: torch.Tensor | None = None,  # noqa: ARG002
    spectral_signatures: torch.Tensor | None = None,
    **_,
) -> dict[str, torch.Tensor]:
    """Overlay bbox edges with deterministic per-class colors."""
    # Optionally filter out untracked detections (category_id / track_id < 0).
    if self.hide_untracked and category_ids.numel() > 0:
        mask = category_ids[0] >= 0  # [N]
        bboxes = bboxes[:, mask]
        category_ids = category_ids[:, mask]
        if spectral_signatures is not None:
            spectral_signatures = spectral_signatures[:, mask]

    sigs = spectral_signatures if self.draw_sparklines else None
    return {
        "rgb_with_overlay": render_bboxes_overlay_torch(
            rgb_image=rgb_image,
            bboxes=bboxes,
            category_ids=category_ids,
            frame_id=frame_id,
            line_thickness=self.line_thickness,
            draw_labels=self.draw_labels,
            spectral_signatures=sigs,
            sparkline_height=self.sparkline_height,
        )
    }
```

`ChannelSelectorFalseRGBViz`visualizercuvis_ai.node.anomaly_visualizationVisualize false RGB output from channel selectors with optional mask overlay.evalhsirgbtrain

#### ChannelSelectorFalseRGBViz

```python
ChannelSelectorFalseRGBViz(
    mask_overlay_alpha=0.4,
    max_samples=4,
    log_every_n_batches=1,
    **kwargs,
)
```

Bases: `ImageArtifactVizBase`

Visualize false RGB output from channel selectors with optional mask overlay.

Produces per-sample image artifacts:

- `false_rgb_sample_{b}`: Normalized false RGB image [H, W, 3]
- `mask_overlay_sample_{b}`: False RGB with red alpha-blend on foreground pixels (if mask provided)

Parameters:

| Name                  | Type    | Description                                                           | Default |
| --------------------- | ------- | --------------------------------------------------------------------- | ------- |
| `mask_overlay_alpha`  | `float` | Alpha value for red mask overlay on foreground pixels (default: 0.4). | `0.4`   |
| `max_samples`         | `int`   | Maximum number of batch elements to visualize (default: 4).           | `4`     |
| `log_every_n_batches` | `int`   | Log every N-th batch (default: 1).                                    | `1`     |

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
def __init__(
    self,
    mask_overlay_alpha: float = 0.4,
    max_samples: int = 4,
    log_every_n_batches: int = 1,
    **kwargs,
) -> None:
    self.mask_overlay_alpha = mask_overlay_alpha
    super().__init__(
        max_samples=max_samples,
        log_every_n_batches=log_every_n_batches,
        mask_overlay_alpha=mask_overlay_alpha,
        **kwargs,
    )
```

##### forward

```python
forward(rgb_output, context, mask=None, mesu_index=None)
```

Generate false RGB and mask overlay artifacts.

Parameters:

| Name         | Type      | Description                                     | Default                                                                |
| ------------ | --------- | ----------------------------------------------- | ---------------------------------------------------------------------- |
| `rgb_output` | `Tensor`  | False RGB tensor [B, H, W, 3].                  | *required*                                                             |
| `context`    | `Context` | Execution context with stage, epoch, batch_idx. | *required*                                                             |
| `mask`       | \`Tensor  | None\`                                          | Optional segmentation mask [B, H, W].                                  |
| `mesu_index` | \`Tensor  | None\`                                          | Optional measurement indices [B] for frame-identified artifact naming. |

Returns:

| Type                        | Description                                                 |
| --------------------------- | ----------------------------------------------------------- |
| `dict[str, list[Artifact]]` | Dictionary with "artifacts" key containing image artifacts. |

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
def forward(
    self,
    rgb_output: torch.Tensor,
    context: Context,
    mask: torch.Tensor | None = None,
    mesu_index: torch.Tensor | None = None,
) -> dict[str, list[Artifact]]:
    """Generate false RGB and mask overlay artifacts.

    Parameters
    ----------
    rgb_output : torch.Tensor
        False RGB tensor [B, H, W, 3].
    context : Context
        Execution context with stage, epoch, batch_idx.
    mask : torch.Tensor | None
        Optional segmentation mask [B, H, W].
    mesu_index : torch.Tensor | None
        Optional measurement indices [B] for frame-identified artifact naming.

    Returns
    -------
    dict[str, list[Artifact]]
        Dictionary with "artifacts" key containing image artifacts.
    """
    if not self._should_log():
        return {"artifacts": []}

    batch_size = min(rgb_output.shape[0], self.max_samples)
    artifacts = []

    for b in range(batch_size):
        # Use mesu_index for naming if available, otherwise fall back to batch index
        frame_id = f"mesu_{mesu_index[b].item()}" if mesu_index is not None else f"sample_{b}"

        # Normalized false RGB
        rgb_np = self._normalize_image(rgb_output[b].detach().cpu().numpy())

        artifact_rgb = Artifact(
            name=f"false_rgb_{frame_id}",
            value=rgb_np,
            el_id=b,
            desc=f"False RGB for {frame_id}",
            type=ArtifactType.IMAGE,
            stage=context.stage,
            epoch=context.epoch,
            batch_idx=context.batch_idx,
        )
        artifacts.append(artifact_rgb)

        # Mask overlay (if mask provided and has foreground)
        if mask is not None and mask[b].any():
            overlay = create_mask_overlay(
                torch.from_numpy(rgb_np), mask[b].cpu(), alpha=self.mask_overlay_alpha
            ).numpy()
            artifact_overlay = Artifact(
                name=f"mask_overlay_{frame_id}",
                value=overlay,
                el_id=b,
                desc=f"False RGB with mask overlay for {frame_id}",
                type=ArtifactType.IMAGE,
                stage=context.stage,
                epoch=context.epoch,
                batch_idx=context.batch_idx,
            )
            artifacts.append(artifact_overlay)

    return {"artifacts": artifacts}
```

`ChannelWeightsViz`visualizercuvis_ai.node.anomaly_visualizationVisualize channel mixer weights as a heatmap.evalhsirgbtrain

#### ChannelWeightsViz

```python
ChannelWeightsViz(
    max_samples=1,
    log_every_n_batches=1,
    cell_height=60,
    cell_width=12,
    **kwargs,
)
```

Bases: `ImageArtifactVizBase`

Visualize channel mixer weights as a heatmap.

Produces a `[K, C]` mixing matrix heatmap with output channels on the y-axis and input channels on the x-axis. Uses a diverging blue-white-red colormap centred at zero so positive/negative contributions are immediately visible.

Implemented in pure PyTorch (no matplotlib) so it adds negligible overhead to the training loop.

Parameters:

| Name                  | Type  | Description                                                                                     | Default |
| --------------------- | ----- | ----------------------------------------------------------------------------------------------- | ------- |
| `max_samples`         | `int` | Ignored (weights are per-model, not per-sample). Kept for base class compatibility. Default: 1. | `1`     |
| `log_every_n_batches` | `int` | Log every N-th batch (default: 1).                                                              | `1`     |
| `cell_height`         | `int` | Pixel height per matrix row (default: 60).                                                      | `60`    |
| `cell_width`          | `int` | Pixel width per matrix column (default: 12).                                                    | `12`    |

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
def __init__(
    self,
    max_samples: int = 1,
    log_every_n_batches: int = 1,
    cell_height: int = 60,
    cell_width: int = 12,
    **kwargs,
) -> None:
    super().__init__(
        max_samples=max_samples,
        log_every_n_batches=log_every_n_batches,
        # passed on so the saved hyperparameters hold them
        cell_height=cell_height,
        cell_width=cell_width,
        **kwargs,
    )
    self.cell_height = cell_height
    self.cell_width = cell_width
```

##### forward

```python
forward(weights, context, wavelengths=None)
```

Generate mixing matrix heatmap artifact.

Pure-torch rendering with R/G/B indicator bars, grid lines, and a diverging colorbar — no matplotlib for training-loop speed.

Parameters:

| Name          | Type      | Description                                                                | Default    |
| ------------- | --------- | -------------------------------------------------------------------------- | ---------- |
| `weights`     | `Tensor`  | Mixing matrix [K, C].                                                      | *required* |
| `context`     | `Context` | Execution context with stage, epoch, batch_idx.                            | *required* |
| `wavelengths` | `ndarray` | Wavelengths [C] in nm; when one is given per column they label the x-axis. | `None`     |

Returns:

| Type                        | Description                      |
| --------------------------- | -------------------------------- |
| `dict[str, list[Artifact]]` | Dictionary with "artifacts" key. |

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
def forward(
    self,
    weights: torch.Tensor,
    context: Context,
    wavelengths: np.ndarray | None = None,
) -> dict[str, list[Artifact]]:
    """Generate mixing matrix heatmap artifact.

    Pure-torch rendering with R/G/B indicator bars, grid lines, and a
    diverging colorbar — no matplotlib for training-loop speed.

    Parameters
    ----------
    weights : Tensor
        Mixing matrix ``[K, C]``.
    context : Context
        Execution context with stage, epoch, batch_idx.
    wavelengths : ndarray, optional
        Wavelengths ``[C]`` in nm; when one is given per column they label
        the x-axis.

    Returns
    -------
    dict[str, list[Artifact]]
        Dictionary with ``"artifacts"`` key.
    """
    if not self._should_log():
        return {"artifacts": []}

    w = weights.detach().float()
    if w.ndim == 1:
        w = w.unsqueeze(0)  # [1, C]

    K, C = w.shape
    vmax = w.abs().max().clamp_min(1e-8)
    t = (w / vmax + 1.0) * 0.5  # [K, C] in [0, 1], 0.5 = zero

    # Colormap the heatmap → [K, C, 3]
    heatmap = _diverging_colormap(t)

    # Build upscaled heatmap canvas with 1px black grid lines
    ch, cw = self.cell_height, self.cell_width
    grid_h = K * ch + (K + 1)
    grid_w = C * cw + (C + 1)
    canvas = torch.zeros(grid_h, grid_w, 3)  # black grid lines
    for r in range(K):
        y0 = 1 + r * (ch + 1)
        for c in range(C):
            x0 = 1 + c * (cw + 1)
            canvas[y0 : y0 + ch, x0 : x0 + cw] = heatmap[r, c]

    # Left margin: colored R/G/B indicator bars
    indicator_w = max(ch // 3, 8)
    _channel_colors = torch.tensor(
        [
            [1.0, 0.0, 0.0],  # R
            [0.0, 0.7, 0.0],  # G
            [0.0, 0.0, 1.0],  # B
        ]
    )
    indicator = torch.ones(grid_h, indicator_w, 3)  # white background
    for r in range(min(K, len(_channel_colors))):
        y0 = 1 + r * (ch + 1)
        indicator[y0 : y0 + ch, :] = _channel_colors[r]

    # Right margin: colorbar gradient (top=positive/red, bottom=negative/blue)
    cbar_w = max(ch // 3, 8)
    cbar_t = torch.linspace(1.0, 0.0, grid_h).unsqueeze(1)  # [grid_h, 1]
    cbar = _diverging_colormap(cbar_t).expand(grid_h, cbar_w, 3).contiguous()

    # Assemble: [indicator | gap | heatmap | gap | colorbar]
    gap = torch.ones(grid_h, 2, 3)  # 2px white gap
    full = torch.cat([indicator, gap, canvas, gap, cbar], dim=1)

    # Convert to uint8 numpy [H, W, 3]
    heatmap_np = (full * 255).clamp(0, 255).byte().cpu().numpy()

    # --- Text annotations via PIL (fast, no matplotlib) ---
    vmax_val = vmax.item()
    heat_h, heat_w = heatmap_np.shape[:2]
    left_margin, top_margin = 30, 5
    bottom_margin, right_margin = 45, 50

    canvas_img = Image.new(
        "RGB",
        (left_margin + heat_w + right_margin, top_margin + heat_h + bottom_margin),
        (255, 255, 255),
    )
    canvas_img.paste(Image.fromarray(heatmap_np), (left_margin, top_margin))
    draw = ImageDraw.Draw(canvas_img)
    font = ImageFont.load_default()

    # Y-axis: R / G / B labels (centered on each row)
    row_labels = ["R", "G", "B"] if K == 3 else [str(i) for i in range(K)]
    for r in range(K):
        y_center = top_margin + 1 + r * (ch + 1) + ch // 2
        draw.text((6, y_center - 5), row_labels[r], fill=(0, 0, 0), font=font)

    # X-axis: wavelength tick labels (every Nth to avoid overlap)
    # heatmap grid starts after: indicator_w + 2px gap + 1px border
    heatmap_x0 = left_margin + indicator_w + 2 + 1
    if wavelengths is not None and len(wavelengths) == C:
        step = max(1, C // 15)
        for i in range(0, C, step):
            x = heatmap_x0 + i * (cw + 1) + cw // 2
            y = top_margin + heat_h + 2
            label = str(int(wavelengths[i]))
            draw.text((x - len(label) * 3, y), label, fill=(0, 0, 0), font=font)

    # Colorbar scale: +vmax at top, 0 at middle, -vmax at bottom
    cbar_x = left_margin + heat_w + 4
    draw.text((cbar_x, top_margin), f"+{vmax_val:.2f}", fill=(0, 0, 0), font=font)
    draw.text((cbar_x, top_margin + heat_h // 2 - 5), "0", fill=(0, 0, 0), font=font)
    draw.text((cbar_x, top_margin + heat_h - 10), f"-{vmax_val:.2f}", fill=(0, 0, 0), font=font)

    img_np = np.array(canvas_img)

    stage = context.stage.name.lower() if context.stage else "unknown"
    return {
        "artifacts": [
            Artifact(
                name="mixing_matrix",
                value=img_np,
                el_id=0,
                desc=f"Mixing matrix — {stage} epoch {context.epoch}",
                type=ArtifactType.IMAGE,
                stage=context.stage,
                epoch=context.epoch,
                batch_idx=context.batch_idx,
            )
        ],
    }
```

`ClassMapToRGB`visualizercuvis_ai.node.colormapColourise an integer class-index map `[B, H, W]` into an RGB image `[B, H, W, 3]`.maskonnxrgb

#### ClassMapToRGB

```python
ClassMapToRGB(palette=None, background_value=-1, **kwargs)
```

Bases: `Node`

Colourise an integer class-index map `[B, H, W]` into an RGB image `[B, H, W, 3]`.

Each class id indexes a palette colour; pixels equal to `background_value` (and, when a `mask` is connected, pixels where `mask == 0`) render black. The explicit `palette` lets it colourise arbitrary integer id-maps (compartment ids, cluster ids, class indices).

Parameters:

| Name               | Type                           | Description                                                                       | Default                                                                                                                                                                  |
| ------------------ | ------------------------------ | --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `palette`          | \`list\[tuple[int, int, int]\] | None\`                                                                            | Per-id RGB colours in 0-255, indexed by class id. When None, a Tableau-20 palette is cycled. The lookup wraps modulo the palette length, so ids beyond it reuse colours. |
| `background_value` | `int`                          | Class id rendered black (default -1, so id 0 stays a valid class for clustering). | `-1`                                                                                                                                                                     |

Source code in `cuvis_ai/node/colormap.py`

```python
def __init__(
    self,
    palette: list[tuple[int, int, int]] | None = None,
    background_value: int = -1,
    **kwargs: Any,
) -> None:
    colors = list(palette) if palette is not None else list(_TAB20)
    if not colors:
        raise ValueError("palette must be a non-empty list of (r, g, b)")
    # The colours fill the RGB image of the label_rgb port, so each has three channels,
    # and the port is in [0, 1], so each channel lies in 0-255.
    require_channels((3,), (0, 255), **{f"palette[{i}]": rgb for i, rgb in enumerate(colors)})
    self.background_value = int(background_value)
    # float first: a channel may be a number written as text (`1e2`). The lookup table
    # takes the integers that are saved, which a LegendStrip entry matches too.
    rgb_ints = [[int(float(c)) for c in rgb] for rgb in colors]
    super().__init__(
        palette=rgb_ints,
        background_value=self.background_value,
        **kwargs,
    )
    self._lut = torch.tensor(rgb_ints, dtype=torch.float32) / 255.0  # [P, 3] in [0, 1]
```

##### forward

```python
forward(class_map, mask=None, **_)
```

Look the palette up per pixel; background and masked-out pixels stay black.

Source code in `cuvis_ai/node/colormap.py`

```python
@torch.no_grad()
def forward(self, class_map: Tensor, mask: Tensor | None = None, **_: Any) -> dict[str, Tensor]:
    """Look the palette up per pixel; background and masked-out pixels stay black."""
    lut = self._lut.to(class_map.device)
    idx = class_map.clamp(min=0) % lut.shape[0]
    rgb = lut[idx]  # [B, H, W, 3]
    valid = class_map != self.background_value
    if mask is not None:
        valid = valid & (mask.to(class_map.device) != 0)
    return {"label_rgb": torch.where(valid.unsqueeze(-1), rgb, torch.zeros_like(rgb))}
```

`CubeRGBVisualizer`visualizercuvis_ai.node.pipeline_visualizationCreates false-color RGB images from hyperspectral cube using channel weights.evalhsirgb

#### CubeRGBVisualizer

```python
CubeRGBVisualizer(up_to=5, **kwargs)
```

Bases: `Node`

Creates false-color RGB images from hyperspectral cube using channel weights.

Selects 3 channels with highest weights for R, G, B channels and creates a false-color visualization with wavelength annotations.

Runs during validation and test (its artifacts go to the TensorBoard sink); inference pipelines skip it.

Source code in `cuvis_ai/node/pipeline_visualization.py`

```python
def __init__(self, up_to: int = 5, **kwargs) -> None:
    self.up_to = up_to
    super().__init__(up_to=up_to, **kwargs)
```

##### forward

```python
forward(cube, weights, wavelengths, context)
```

Generate false-color RGB visualizations from hyperspectral cube.

Selects the 3 channels with highest weights and creates RGB images with wavelength annotations. Also generates a bar chart showing channel weights with the selected channels highlighted.

Parameters:

| Name          | Type      | Description                                                          | Default    |
| ------------- | --------- | -------------------------------------------------------------------- | ---------- |
| `cube`        | `Tensor`  | Hyperspectral cube [B, H, W, C].                                     | *required* |
| `weights`     | `Tensor`  | Channel selection weights [C] indicating importance of each channel. | *required* |
| `wavelengths` | `ndarray` | Wavelengths for each channel [C] in nanometers.                      | *required* |
| `context`     | `Context` | Execution context with stage, epoch, batch_idx information.          | *required* |

Returns:

| Type                        | Description                                                                 |
| --------------------------- | --------------------------------------------------------------------------- |
| `dict[str, list[Artifact]]` | Dictionary with "artifacts" key containing list of visualization artifacts. |

Source code in `cuvis_ai/node/pipeline_visualization.py`

```python
def forward(
    self, cube: Tensor, weights: Tensor, wavelengths: np.ndarray, context: Context
) -> dict[str, list[Artifact]]:
    """Generate false-color RGB visualizations from hyperspectral cube.

    Selects the 3 channels with highest weights and creates RGB images
    with wavelength annotations. Also generates a bar chart showing
    channel weights with the selected channels highlighted.

    Parameters
    ----------
    cube : Tensor
        Hyperspectral cube [B, H, W, C].
    weights : Tensor
        Channel selection weights [C] indicating importance of each channel.
    wavelengths : ndarray
        Wavelengths for each channel [C] in nanometers.
    context : Context
        Execution context with stage, epoch, batch_idx information.

    Returns
    -------
    dict[str, list[Artifact]]
        Dictionary with "artifacts" key containing list of visualization artifacts.
    """
    top3_indices = torch.topk(weights, k=3).indices.cpu().numpy()
    top3_wavelengths = wavelengths[top3_indices]

    batch_size = min(cube.shape[0], self.up_to)
    artifacts = []

    for b in range(batch_size):
        rgb_channels = cube[b, :, :, top3_indices].cpu().numpy()

        rgb_img = (rgb_channels - rgb_channels.min()) / (
            rgb_channels.max() - rgb_channels.min() + 1e-8
        )

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        ax1.imshow(rgb_img)
        ax1.set_title(
            f"False RGB: R={top3_wavelengths[0]:.1f}nm, "
            f"G={top3_wavelengths[1]:.1f}nm, B={top3_wavelengths[2]:.1f}nm"
        )
        ax1.axis("off")

        ax2.bar(range(len(wavelengths)), weights.detach().cpu().numpy())
        ax2.scatter(
            top3_indices,
            weights[top3_indices].detach().cpu().numpy(),
            c="red",
            s=100,
            zorder=3,
        )
        ax2.set_xlabel("Channel Index")
        ax2.set_ylabel("Weight")
        ax2.set_title("Channel Selection Weights")
        ax2.grid(True, alpha=0.3)

        for idx in top3_indices:
            ax2.annotate(
                f"{wavelengths[idx]:.0f}nm",
                xy=(idx, weights[idx].item()),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )

        plt.tight_layout()

        img_array = fig_to_array(fig, dpi=150)

        artifact = Artifact(
            name=f"viz_rgb_sample_{b}",
            value=img_array,
            el_id=b,
            desc=f"False RGB visualization for sample {b}",
            type=ArtifactType.IMAGE,
        )
        artifacts.append(artifact)
        plt.close(fig)

    return {"artifacts": artifacts}
```

`DecisionOutcomeOverlay`visualizercuvis_ai.node.anomaly_visualizationPaint each pixel's detection outcome (hit, false alarm, miss) onto RGB frames.anommaskonnxrgb

#### DecisionOutcomeOverlay

```python
DecisionOutcomeOverlay(
    alpha=1.0,
    hit_color=(0.0, 1.0, 0.0),
    false_alarm_color=(1.0, 0.0, 0.0),
    miss_color=(1.0, 1.0, 0.0),
    **kwargs,
)
```

Bases: `Node`

Paint each pixel's detection outcome (hit, false alarm, miss) onto RGB frames.

A pixel that is decided and annotated is a hit, decided and not annotated a false alarm, annotated and not decided a miss; the colour of its outcome is blended over the image with `alpha`, and every other pixel keeps the image. Without `targets` every decided pixel counts as not annotated and gets the false-alarm colour. The output is an image tensor, so the frames can go on to `ImageConcatenator` or `ToVideoNode`.

Parameters:

| Name                | Type                         | Description                                                                                                                   | Default           |
| ------------------- | ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------- | ----------------- |
| `alpha`             | `float`                      | Blend factor of the outcome colours in [0, 1]; 1.0 paints them solid (default).                                               | `1.0`             |
| `hit_color`         | `tuple[float, float, float]` | RGB colours in [0, 1] (defaults: green, red, yellow, the colours of the confusion overlay the anomaly mask visualizers draw). | `(0.0, 1.0, 0.0)` |
| `false_alarm_color` | `tuple[float, float, float]` | RGB colours in [0, 1] (defaults: green, red, yellow, the colours of the confusion overlay the anomaly mask visualizers draw). | `(0.0, 1.0, 0.0)` |
| `miss_color`        | `tuple[float, float, float]` | RGB colours in [0, 1] (defaults: green, red, yellow, the colours of the confusion overlay the anomaly mask visualizers draw). | `(0.0, 1.0, 0.0)` |

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
def __init__(
    self,
    alpha: float = 1.0,
    hit_color: Sequence[float] = (0.0, 1.0, 0.0),
    false_alarm_color: Sequence[float] = (1.0, 0.0, 0.0),
    miss_color: Sequence[float] = (1.0, 1.0, 0.0),
    **kwargs: Any,
) -> None:
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError(f"alpha must be within [0, 1], got {alpha}")
    self.alpha = float(alpha)
    self.hit_color = _unit_rgb("hit_color", hit_color)
    self.false_alarm_color = _unit_rgb("false_alarm_color", false_alarm_color)
    self.miss_color = _unit_rgb("miss_color", miss_color)
    super().__init__(
        alpha=self.alpha,
        hit_color=self.hit_color,
        false_alarm_color=self.false_alarm_color,
        miss_color=self.miss_color,
        **kwargs,
    )
    # Rows: hit, false alarm, miss. Not persistent: the hparams carry the colours.
    self.register_buffer(
        "_colours",
        torch.tensor(
            [self.hit_color, self.false_alarm_color, self.miss_color], dtype=torch.float32
        ),
        persistent=False,
    )
```

##### forward

```python
forward(rgb_image, decisions, targets=None, **_)
```

Blend the outcome colour of every hit, false alarm and miss into `rgb_image`.

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
@torch.no_grad()
def forward(
    self,
    rgb_image: torch.Tensor,
    decisions: torch.Tensor,
    targets: torch.Tensor | None = None,
    **_: Any,
) -> dict[str, torch.Tensor]:
    """Blend the outcome colour of every hit, false alarm and miss into ``rgb_image``."""
    decided = decisions
    annotated = targets if targets is not None else torch.zeros_like(decisions)
    outcomes = (decided & annotated, decided & ~annotated, annotated & ~decided)
    out = rgb_image
    for row, outcome in enumerate(outcomes):
        weight = outcome.to(rgb_image.dtype) * self.alpha
        out = out * (1.0 - weight) + self._colours[row] * weight
    return {"rgb_image": out}
```

`MaskOverlayNode`visualizercuvis_ai.node.anomaly_visualizationAlpha-blend a coloured mask overlay onto RGB frames.maskonnxrgb

#### MaskOverlayNode

```python
MaskOverlayNode(
    alpha=0.4, overlay_color=(1.0, 0.0, 0.0), **kwargs
)
```

Bases: `Node`

Alpha-blend a coloured mask overlay onto RGB frames.

Pure PyTorch processing node (no matplotlib, no gradients). When *mask* is `None` or entirely zero the input RGB is passed through unchanged.

Parameters:

| Name            | Type                         | Description                                            | Default           |
| --------------- | ---------------------------- | ------------------------------------------------------ | ----------------- |
| `alpha`         | `float`                      | Blend factor for the overlay colour (default: 0.4).    | `0.4`             |
| `overlay_color` | `tuple[float, float, float]` | RGB overlay colour in [0, 1] (default: red (1, 0, 0)). | `(1.0, 0.0, 0.0)` |

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
def __init__(
    self,
    alpha: float = 0.4,
    overlay_color: Sequence[float] = (1.0, 0.0, 0.0),
    **kwargs,
) -> None:
    self.overlay_color = _unit_rgb("overlay_color", overlay_color)
    self.alpha = alpha
    super().__init__(alpha=alpha, overlay_color=self.overlay_color, **kwargs)
```

##### forward

```python
forward(rgb_image, mask=None, **_)
```

Apply mask overlay to RGB frames.

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
@torch.no_grad()
def forward(
    self,
    rgb_image: torch.Tensor,
    mask: torch.Tensor | None = None,
    **_,
) -> dict[str, torch.Tensor]:
    """Apply mask overlay to RGB frames."""
    if mask is None or not mask.any():
        return {"rgb_with_overlay": rgb_image}
    return {
        "rgb_with_overlay": create_mask_overlay(
            rgb_image, mask, alpha=self.alpha, color=self.overlay_color
        )
    }
```

`PCAVisualization`visualizercuvis_ai.node.pipeline_visualizationVisualize PCA-projected data with scatter and image plots.evalhsirgb

#### PCAVisualization

```python
PCAVisualization(up_to=None, **kwargs)
```

Bases: `Node`

Visualize PCA-projected data with scatter and image plots.

Creates visualizations for each batch element showing:

1. Scatter plot of H\*W points in 2D PC space (using first 2 PCs)
1. Image representation of the 2D projection reshaped to [H, W, 2]

Points in scatter plot are colored by spatial position. Returns artifacts for monitoring systems.

Executes only during validation stage.

Parameters:

| Name    | Type  | Description                                                                            | Default |
| ------- | ----- | -------------------------------------------------------------------------------------- | ------- |
| `up_to` | `int` | Maximum number of batch elements to visualize. If None, visualizes all (default: None) | `None`  |

Examples:

```pycon
>>> pca_viz = PCAVisualization(up_to=10)
>>> tensorboard_node = TensorBoardMonitorNode(output_dir="./runs")
>>> graph.connect(
...     (pca.projected, pca_viz.data),
...     (pca_viz.artifacts, tensorboard_node.artifacts),
... )
```

Source code in `cuvis_ai/node/pipeline_visualization.py`

```python
def __init__(self, up_to: int | None = None, **kwargs) -> None:
    self.up_to = up_to

    super().__init__(up_to=up_to, **kwargs)
```

##### forward

```python
forward(data, context)
```

Create PCA projection visualizations as Artifact objects.

Parameters:

| Name      | Type      | Description                                                      | Default    |
| --------- | --------- | ---------------------------------------------------------------- | ---------- |
| `data`    | `Tensor`  | PCA-projected data tensor [B, H, W, C] (uses first 2 components) | *required* |
| `context` | `Context` | Execution context with stage, epoch, batch_idx                   | *required* |

Returns:

| Type   | Description                                                         |
| ------ | ------------------------------------------------------------------- |
| `dict` | Dictionary with "artifacts" key containing list of Artifact objects |

Source code in `cuvis_ai/node/pipeline_visualization.py`

```python
def forward(self, data: torch.Tensor, context: Context) -> dict:
    """Create PCA projection visualizations as Artifact objects.

    Parameters
    ----------
    data : torch.Tensor
        PCA-projected data tensor [B, H, W, C] (uses first 2 components)
    context : Context
        Execution context with stage, epoch, batch_idx

    Returns
    -------
    dict
        Dictionary with "artifacts" key containing list of Artifact objects
    """
    # Convert to numpy
    data_np = data.detach().cpu().numpy()

    # Handle input shape: [B, H, W, C]
    if data_np.ndim != 4:
        raise ValueError(f"Expected 4D input [B, H, W, C], got shape: {data_np.shape}")

    B, H, W, C = data_np.shape

    if C < 2:
        raise ValueError(f"Expected at least 2 components, got {C}")

    # Extract context information
    stage = context.stage.value
    epoch = context.epoch
    batch_idx = context.batch_idx

    # Determine how many images to visualize from this batch
    up_to_batch = B if self.up_to is None else min(B, self.up_to)

    # List to collect artifacts
    artifacts = []

    # Loop through each batch element
    for i in range(up_to_batch):
        # Get projection for this batch element: [H, W, C]
        projection = data_np[i]

        # Use only first 2 components
        projection_2d = projection[:, :, :2]  # [H, W, 2]

        # Flatten spatial dimensions for scatter plot
        projection_flat = projection_2d.reshape(-1, 2)  # [H*W, 2]

        # Create spatial position colors using 2D HSV encoding
        # x-coordinate maps to Hue (0-1)
        # y-coordinate maps to Saturation (0-1)
        # Value is constant at 1.0 for brightness
        y_coords, x_coords = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")

        # Normalize coordinates to [0, 1]
        x_norm = x_coords / (W - 1) if W > 1 else np.zeros_like(x_coords)
        y_norm = y_coords / (H - 1) if H > 1 else np.zeros_like(y_coords)

        # Create HSV colors: H from x, S from y, V constant
        hsv_colors = np.stack(
            [
                x_norm.flatten(),  # Hue from x-coordinate
                y_norm.flatten(),  # Saturation from y-coordinate
                np.ones(H * W),  # Value constant at 1.0
            ],
            axis=-1,
        )

        rgb_colors = hsv_to_rgb(hsv_colors)

        # Create figure with 3 subplots
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))

        # Subplot 1: Scatter plot colored by 2D spatial position
        axes[0].scatter(
            projection_flat[:, 0],
            projection_flat[:, 1],
            c=rgb_colors,
            alpha=0.6,
            s=20,
        )
        axes[0].set_xlabel("PC1 (1st component)")
        axes[0].set_ylabel("PC2 (2nd component)")
        axes[0].set_title(f"PCA Scatter - {stage} E{epoch} B{batch_idx} Img{i}")
        axes[0].grid(True, alpha=0.3)

        # Subplot 2: Spatial reference image
        # Create reference image showing the spatial color coding
        spatial_reference = hsv_to_rgb(
            np.stack([x_norm, y_norm, np.ones_like(x_norm)], axis=-1)
        )
        axes[1].imshow(spatial_reference, aspect="auto")
        axes[1].set_xlabel("Width (→ Hue)")
        axes[1].set_ylabel("Height (→ Saturation)")
        axes[1].set_title("Spatial Color Reference")

        # Subplot 3: Image representation
        # Normalize each channel to [0, 1] for visualization
        pc1_min, pc1_max = projection_2d[:, :, 0].min(), projection_2d[:, :, 0].max()
        pc2_min, pc2_max = projection_2d[:, :, 1].min(), projection_2d[:, :, 1].max()
        pc1_norm = (projection_2d[:, :, 0] - pc1_min) / (pc1_max - pc1_min + 1e-8)
        pc2_norm = (projection_2d[:, :, 1] - pc2_min) / (pc2_max - pc2_min + 1e-8)

        # Create RGB image: PC1 in red channel, PC2 in green channel, zeros in blue
        img_rgb = np.stack([pc1_norm, pc2_norm, np.zeros_like(pc1_norm)], axis=-1)

        axes[2].imshow(img_rgb, aspect="auto")
        axes[2].set_xlabel("Width")
        axes[2].set_ylabel("Height")
        axes[2].set_title("PCA Image (R=PC1, G=PC2)")

        # Add statistics text
        stats_text = (
            f"Shape: [{H}, {W}]\n"
            f"Points: {H * W}\n"
            f"PC1 range: [{pc1_min:.3f}, {pc1_max:.3f}]\n"
            f"PC2 range: [{pc2_min:.3f}, {pc2_max:.3f}]"
        )
        fig.text(
            0.98,
            0.5,
            stats_text,
            ha="left",
            va="center",
            bbox={
                "boxstyle": "round",
                "facecolor": "wheat",
                "alpha": 0.5,
            },
        )

        plt.tight_layout()

        # Convert figure to numpy array (RGB format)
        img_array = fig_to_array(fig, dpi=150)

        # Create Artifact object
        artifact = Artifact(
            name=f"pca_projection_img{i:02d}",
            stage=context.stage,
            epoch=context.epoch,
            batch_idx=context.batch_idx,
            value=img_array,
            el_id=i,
            desc=f"PCA projection for {stage} epoch {epoch}, batch {batch_idx}, image {i}",
            type=ArtifactType.IMAGE,
        )
        artifacts.append(artifact)

        progress_total = self.up_to if self.up_to else B
        logger.info(
            f"Created PCA projection artifact ({i + 1}/{progress_total}): {artifact.name}"
        )

        plt.close(fig)

    # Return artifacts
    return {"artifacts": artifacts}
```

`PipelineComparisonVisualizer`visualizercuvis_ai.node.pipeline_visualizationTensorBoard visualization node for comparing pipeline stages.evalhsirgbtrain

#### PipelineComparisonVisualizer

```python
PipelineComparisonVisualizer(
    hsi_channels=None,
    max_samples=4,
    log_every_n_batches=1,
    **kwargs,
)
```

Bases: `Node`

TensorBoard visualization node for comparing pipeline stages.

Creates image artifacts for logging to TensorBoard:

- Input HSI cube visualization (false-color RGB from selected channels)
- Mixer output (3-channel RGB-like image that downstream model sees)
- Ground truth anomaly mask
- Anomaly scores (as heatmap)

Parameters:

| Name                  | Type        | Description                                                                                                                          | Default |
| --------------------- | ----------- | ------------------------------------------------------------------------------------------------------------------------------------ | ------- |
| `hsi_channels`        | `list[int]` | Channel indices to use for false-color RGB visualization of HSI input (default: [0, 20, 40] for a simple false-color representation) | `None`  |
| `max_samples`         | `int`       | Maximum number of samples to log per batch (default: 4)                                                                              | `4`     |
| `log_every_n_batches` | `int`       | Log images every N batches to reduce TensorBoard size (default: 1, log every batch)                                                  | `1`     |

Source code in `cuvis_ai/node/pipeline_visualization.py`

```python
def __init__(
    self,
    hsi_channels: list[int] | None = None,
    max_samples: int = 4,
    log_every_n_batches: int = 1,
    **kwargs,
) -> None:
    log_every_n_batches = require_int("log_every_n_batches", log_every_n_batches, 1)
    if hsi_channels is None:
        hsi_channels = [0, 20, 40]  # Default: use channels 0, 20, 40 for false-color RGB
    self.hsi_channels = hsi_channels
    self.max_samples = max_samples
    self.log_every_n_batches = log_every_n_batches
    self._batch_counter = 0

    super().__init__(
        hsi_channels=hsi_channels,
        max_samples=max_samples,
        log_every_n_batches=log_every_n_batches,
        **kwargs,
    )
```

##### forward

```python
forward(
    hsi_cube,
    mixer_output,
    ground_truth_mask,
    anomaly_scores,
    context=None,
    **_,
)
```

Create image artifacts for TensorBoard logging.

Parameters:

| Name                | Type      | Description                                         | Default    |
| ------------------- | --------- | --------------------------------------------------- | ---------- |
| `hsi_cube`          | `Tensor`  | Input HSI cube [B, H, W, C]                         | *required* |
| `mixer_output`      | `Tensor`  | Mixer output (RGB-like) [B, H, W, 3]                | *required* |
| `ground_truth_mask` | `Tensor`  | Ground truth anomaly mask [B, H, W, 1]              | *required* |
| `anomaly_scores`    | `Tensor`  | Anomaly scores [B, H, W, 1]                         | *required* |
| `context`           | `Context` | Execution context with stage, epoch, batch_idx info | `None`     |

Returns:

| Type                        | Description                                                         |
| --------------------------- | ------------------------------------------------------------------- |
| `dict[str, list[Artifact]]` | Dictionary with "artifacts" key containing list of Artifact objects |

Source code in `cuvis_ai/node/pipeline_visualization.py`

```python
def forward(
    self,
    hsi_cube: Tensor,
    mixer_output: Tensor,
    ground_truth_mask: Tensor,
    anomaly_scores: Tensor,
    context: Context | None = None,
    **_: Any,
) -> dict[str, list[Artifact]]:
    """Create image artifacts for TensorBoard logging.

    Parameters
    ----------
    hsi_cube : Tensor
        Input HSI cube [B, H, W, C]
    mixer_output : Tensor
        Mixer output (RGB-like) [B, H, W, 3]
    ground_truth_mask : Tensor
        Ground truth anomaly mask [B, H, W, 1]
    anomaly_scores : Tensor
        Anomaly scores [B, H, W, 1]
    context : Context, optional
        Execution context with stage, epoch, batch_idx info

    Returns
    -------
    dict[str, list[Artifact]]
        Dictionary with "artifacts" key containing list of Artifact objects
    """
    if context is None:
        context = Context()

    # Skip logging if not the right batch interval
    self._batch_counter += 1
    if (self._batch_counter - 1) % self.log_every_n_batches != 0:
        return {"artifacts": []}

    artifacts = []
    B = hsi_cube.shape[0]
    num_samples = min(B, self.max_samples)

    # Convert tensors to numpy for visualization
    hsi_np = hsi_cube.detach().cpu().numpy()
    mixer_np = mixer_output.detach().cpu().numpy()
    mask_np = ground_truth_mask.detach().cpu().numpy()
    scores_np = anomaly_scores.detach().cpu().numpy()

    for b in range(num_samples):
        # (name, image [H, W, 3], description) per view, in logging order:
        # HSI input as false-color RGB, mixer output (what the downstream model
        # sees), ground truth mask, anomaly scores as a heatmap.
        views = (
            (
                f"hsi_input_sample_{b}",
                self._create_hsi_visualization(hsi_np[b]),
                f"HSI input (false-color RGB) for sample {b}",
            ),
            (
                f"mixer_output_adaclip_input_sample_{b}",
                self._normalize_image(mixer_np[b]),
                f"Mixer output (model input) for sample {b}",
            ),
            (
                f"ground_truth_mask_sample_{b}",
                self._create_mask_visualization(mask_np[b]),
                f"Ground truth anomaly mask for sample {b}",
            ),
            (
                f"anomaly_scores_heatmap_sample_{b}",
                self._create_scores_heatmap(scores_np[b]),
                f"Anomaly scores (heatmap) for sample {b}",
            ),
        )
        for name, image, desc in views:
            artifacts.append(
                Artifact(
                    name=name,
                    value=image,
                    el_id=b,
                    desc=desc,
                    type=ArtifactType.IMAGE,
                    stage=context.stage,
                    epoch=context.epoch,
                    batch_idx=context.batch_idx,
                )
            )

    return {"artifacts": artifacts}
```

`RGBAnomalyMask`visualizercuvis_ai.node.anomaly_visualizationVisualize anomaly detection with GT and predicted masks on RGB images.anomevalmaskrgb

#### RGBAnomalyMask

```python
RGBAnomalyMask(up_to=None, **kwargs)
```

Bases: `Node`

Visualize anomaly detection with GT and predicted masks on RGB images.

Similar to AnomalyMask but designed for RGB images (e.g., from band selectors). Creates side-by-side visualizations showing ground truth masks, predicted masks, and overlay comparisons on RGB images. The overlay shows:

- Green: True Positives (correct anomaly detection)
- Red: False Positives (false alarms)
- Yellow: False Negatives (missed anomalies)

Also displays IoU and other metrics. Returns a list of Artifact objects for logging to monitoring systems.

Runs during validation and test, where the TensorBoard sink consumes the artifacts; inference pipelines skip it (`Predictor.predict(stage=ExecutionStage.TEST)` runs it over a labeled split).

Parameters:

| Name    | Type  | Description                                                                    | Default |
| ------- | ----- | ------------------------------------------------------------------------------ | ------- |
| `up_to` | `int` | Maximum number of images to visualize. If None, visualizes all (default: None) | `None`  |

Examples:

```pycon
>>> decider = BinaryDecider(threshold=0.2)
>>> viz_mask = RGBAnomalyMask(up_to=5)
>>> tensorboard_node = TensorBoardMonitorNode(output_dir="./runs")
>>> graph.connect(
...     (decider.decisions, viz_mask.decisions),
...     (data_node.mask, viz_mask.mask),
...     (band_selector.rgb_image, viz_mask.rgb_image),
...     (viz_mask.artifacts, tensorboard_node.artifacts),
... )
```

Initialize RGBAnomalyMask visualizer.

Parameters:

| Name    | Type  | Description | Default                                                                        |
| ------- | ----- | ----------- | ------------------------------------------------------------------------------ |
| `up_to` | \`int | None\`      | Maximum number of images to visualize. If None, visualizes all (default: None) |

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
def __init__(self, up_to: int | None = None, **kwargs) -> None:
    """Initialize RGBAnomalyMask visualizer.

    Parameters
    ----------
    up_to : int | None, optional
        Maximum number of images to visualize. If None, visualizes all (default: None)
    """
    self.up_to = up_to
    super().__init__(up_to=up_to, **kwargs)
```

##### forward

```python
forward(
    rgb_image,
    decisions=None,
    mask=None,
    context=None,
    scores=None,
)
```

Create anomaly mask visualizations with GT/pred comparison on RGB images.

Parameters:

| Name        | Type      | Description                              | Default                                                                                                                                                                                                   |
| ----------- | --------- | ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rgb_image` | `Tensor`  | RGB image [B, H, W, 3] for visualization | *required*                                                                                                                                                                                                |
| `decisions` | \`Tensor  | None\`                                   | Binary anomaly decisions [B, H, W, 1]. None while an uncalibrated decider upstream withholds them outside inference; the panel then draws the RGB input and the ground truth, and omits the mask overlay. |
| `mask`      | \`Tensor  | None\`                                   | Ground truth anomaly mask [B, H, W, 1] (optional)                                                                                                                                                         |
| `context`   | \`Context | None\`                                   | Execution context with stage, epoch, batch_idx                                                                                                                                                            |
| `scores`    | \`Tensor  | None\`                                   | Optional anomaly logits/scores [B, H, W, 1]                                                                                                                                                               |

Returns:

| Type   | Description                                                         |
| ------ | ------------------------------------------------------------------- |
| `dict` | Dictionary with "artifacts" key containing list of Artifact objects |

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
def forward(
    self,
    rgb_image: torch.Tensor,
    decisions: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    context: Context | None = None,
    scores: torch.Tensor | None = None,
) -> dict:
    """Create anomaly mask visualizations with GT/pred comparison on RGB images.

    Parameters
    ----------
    rgb_image : torch.Tensor
        RGB image [B, H, W, 3] for visualization
    decisions : torch.Tensor | None
        Binary anomaly decisions [B, H, W, 1]. ``None`` while an uncalibrated
        decider upstream withholds them outside inference; the panel then draws
        the RGB input and the ground truth, and omits the mask overlay.
    mask : torch.Tensor | None
        Ground truth anomaly mask [B, H, W, 1] (optional)
    context : Context | None
        Execution context with stage, epoch, batch_idx
    scores : torch.Tensor | None
        Optional anomaly logits/scores [B, H, W, 1]

    Returns
    -------
    dict
        Dictionary with "artifacts" key containing list of Artifact objects
    """
    if context is None:
        raise ValueError("RGBAnomalyMask.forward() requires a Context object")

    # Normalize RGB to [0, 1]
    rgb_np: np.ndarray = tensor_to_numpy(rgb_image)  # [B, H, W, 3]
    if rgb_np.max() > 1.0:
        rgb_np = rgb_np / 255.0
    rgb_np = np.clip(rgb_np, 0.0, 1.0)

    if decisions is None:
        return {"artifacts": self._forward_without_decisions(rgb_np, context, mask=mask)}

    # Convert to numpy only at this point (keep on device until last moment)
    pred_mask_np: np.ndarray = tensor_to_numpy(decisions.float().squeeze(-1))  # [B, H, W]

    # Check if GT available and valid
    use_gt = (
        mask is not None and context.stage != ExecutionStage.INFERENCE and mask.any().item()
    )

    # Validate and convert GT if available
    gt_mask_np: np.ndarray | None = None
    if use_gt:
        assert mask is not None
        gt_mask_np = tensor_to_numpy(mask.squeeze(-1))  # [B, H, W]
        unique_values = np.unique(gt_mask_np)
        if not np.all(np.isin(unique_values, [0, 1, True, False])):
            raise ValueError(f"RGBAnomalyMask expects binary masks, found: {unique_values}")

    batch_size = pred_mask_np.shape[0]
    up_to_batch = min(batch_size, self.up_to or batch_size)
    artifacts = []

    # Loop through images and visualize
    for i in range(up_to_batch):
        pred = pred_mask_np[i] > 0.5
        rgb_img = rgb_np[i]
        gt = gt_mask_np[i] > 0.5 if gt_mask_np is not None else None

        # Compute metrics and AP if GT available
        metrics: dict | None = None
        per_image_ap: float | None = None
        if gt is not None:
            metrics = self._compute_metrics(pred, gt)
            if scores is not None and mask is not None:
                per_image_ap = _per_image_average_precision(scores, mask, i)

        # Create figure and plot
        ncols = 3 if gt is not None else 2
        fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 6))

        if gt is not None and metrics is not None:
            self._plot_with_gt(axes, rgb_img, pred, gt, metrics, per_image_ap)
            log_msg = (
                f"Created RGB anomaly mask ({i + 1}/{up_to_batch}): IoU={metrics['iou']:.3f}"
            )
        else:
            self._plot_no_gt(axes, rgb_img, pred)
            log_msg = f"Created RGB anomaly mask ({i + 1}/{up_to_batch}) (no GT)"

        plt.tight_layout()
        img_array = fig_to_array(fig, dpi=150)
        plt.close(fig)

        artifact = Artifact(
            name=f"rgb_anomaly_mask_img{i:02d}",
            value=img_array,
            el_id=i,
            desc=log_msg,
            type=ArtifactType.IMAGE,
            stage=context.stage,
            epoch=context.epoch,
            batch_idx=context.batch_idx,
        )
        artifacts.append(artifact)

    return {"artifacts": artifacts}
```

`ScalarHSVColormapNode`visualizercuvis_ai.node.colormapMap a scalar BHWC image to RGB using an HSV colormap.onnxrgb

#### ScalarHSVColormapNode

```python
ScalarHSVColormapNode(
    value_min=0.0, value_max=1.0, **kwargs
)
```

Bases: `Node`

Map a scalar BHWC image to RGB using an HSV colormap.

Source code in `cuvis_ai/node/colormap.py`

```python
def __init__(self, value_min: float = 0.0, value_max: float = 1.0, **kwargs: Any) -> None:
    if value_max <= value_min:
        raise ValueError("value_max must be greater than value_min")
    super().__init__(value_min=float(value_min), value_max=float(value_max), **kwargs)
    self.value_min = float(value_min)
    self.value_max = float(value_max)
    self._value_range = self.value_max - self.value_min
```

##### forward

```python
forward(data, **_)
```

Colorize a scalar image in BHWC format.

Source code in `cuvis_ai/node/colormap.py`

```python
def forward(self, data: Tensor, **_: Any) -> dict[str, Tensor]:
    """Colorize a scalar image in BHWC format."""
    if data.ndim != 4 or data.shape[-1] != 1:
        raise ValueError(
            f"Expected scalar data with shape [B, H, W, 1], got {tuple(data.shape)}"
        )
    normalized = ((data - self.value_min) / self._value_range).clamp(0.0, 1.0)
    return {"rgb_image": render_scalar_hsv_colormap(normalized)}
```

`ScoreHeatmapVisualizer`visualizercuvis_ai.node.anomaly_visualizationLog LAD/RX score heatmaps as TensorBoard artifacts.anomevalrgb

#### ScoreHeatmapVisualizer

```python
ScoreHeatmapVisualizer(
    normalize_scores=True, cmap="inferno", up_to=5, **kwargs
)
```

Bases: `Node`

Log LAD/RX score heatmaps as TensorBoard artifacts.

Runs during validation and test (the TensorBoard sink is its consumer); inference pipelines skip it.

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
def __init__(
    self,
    normalize_scores: bool = True,
    cmap: str = "inferno",
    up_to: int | None = 5,
    **kwargs,
) -> None:
    # matplotlib refuses an unknown name only when the first heatmap is drawn. The
    # names differ between its versions, so the spec carries no choice list. None
    # (matplotlib's default colormap) and a colormap object pass through.
    if isinstance(cmap, str) and cmap not in matplotlib.colormaps:
        raise ValueError(f"cmap must name a matplotlib colormap, got {cmap!r}")
    self.normalize_scores = normalize_scores
    self.cmap = cmap
    self.up_to = up_to
    super().__init__(normalize_scores=normalize_scores, cmap=cmap, up_to=up_to, **kwargs)
```

##### forward

```python
forward(scores, context)
```

Generate heatmap visualizations of anomaly scores.

Creates color-mapped heatmaps of anomaly scores for visualization in TensorBoard. Optionally normalizes scores to [0, 1] range for consistent visualization across batches.

Parameters:

| Name      | Type      | Description                                                       | Default    |
| --------- | --------- | ----------------------------------------------------------------- | ---------- |
| `scores`  | `Tensor`  | Anomaly scores [B, H, W, 1] from detection nodes (e.g., RX, LAD). | *required* |
| `context` | `Context` | Execution context with stage, epoch, batch_idx information.       | *required* |

Returns:

| Type                        | Description                                                           |
| --------------------------- | --------------------------------------------------------------------- |
| `dict[str, list[Artifact]]` | Dictionary with "artifacts" key containing list of heatmap artifacts. |

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
def forward(self, scores: torch.Tensor, context: Context) -> dict[str, list[Artifact]]:
    """Generate heatmap visualizations of anomaly scores.

    Creates color-mapped heatmaps of anomaly scores for visualization
    in TensorBoard. Optionally normalizes scores to [0, 1] range for
    consistent visualization across batches.

    Parameters
    ----------
    scores : Tensor
        Anomaly scores [B, H, W, 1] from detection nodes (e.g., RX, LAD).
    context : Context
        Execution context with stage, epoch, batch_idx information.

    Returns
    -------
    dict[str, list[Artifact]]
        Dictionary with "artifacts" key containing list of heatmap artifacts.
    """
    artifacts: list[Artifact] = []
    batch_limit = scores.shape[0] if self.up_to is None else min(scores.shape[0], self.up_to)

    for idx in range(batch_limit):
        score_map = scores[idx, ..., 0].detach().cpu().numpy()

        if self.normalize_scores:
            min_v = float(score_map.min())
            max_v = float(score_map.max())
            if max_v - min_v > 1e-9:
                score_map = (score_map - min_v) / (max_v - min_v)
            else:
                score_map = np.zeros_like(score_map)

        fig, ax = plt.subplots(1, 1, figsize=(4, 4))
        im = ax.imshow(score_map, cmap=self.cmap)
        ax.set_title(f"Score Heatmap #{idx}")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        img_array = fig_to_array(fig, dpi=150)
        plt.close(fig)

        artifact = Artifact(
            name=f"score_heatmap_img{idx:02d}",
            value=img_array,
            el_id=idx,
            desc="Anomaly score heatmap",
            type=ArtifactType.IMAGE,
            stage=context.stage,
            epoch=context.epoch,
            batch_idx=context.batch_idx,
        )
        artifacts.append(artifact)

    return {"artifacts": artifacts}
```

`SpectraPlot`visualizercuvis_ai.node.spectrum_plotRender a multi-series line plot of per-class mean spectra into an RGB frame.hsirgb

#### SpectraPlot

```python
SpectraPlot(
    palette=None,
    title="",
    xlabel="wavelength in [nm]",
    ylabel="value",
    plot_width=720,
    plot_height=540,
    dpi=150,
    linewidth=1.0,
    bg_color="white",
    fg_color="black",
    **kwargs,
)
```

Bases: `Node`

Render a multi-series line plot of per-class mean spectra into an RGB frame.

A multi-series sibling of :class:`SpectrumPlotNode`: instead of a tracked-vs-reference pair, it draws one line per row of `signatures` (e.g. the per-object mean spectra from :class:`~cuvis_ai.node.spectral_extractor.SpectralSignatureExtractor`), coloured by `palette`. The plot is rendered to a fixed-size RGB frame so it drops into the graph like any other image output (stitch several with `ImageConcatenator`).

Parameters:

| Name          | Type                      | Description                                                 | Default                                                                                                                                                                                                                                                                              |
| ------------- | ------------------------- | ----------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `palette`     | \`list\[tuple[int, ...]\] | None\`                                                      | Per-row line colours in 0-255, RGB or RGBA (the alpha sets the line's opacity), indexed by row id and wrapped modulo its length. An RGB palette can be shared with a LegendStrip / ClassMapToRGB so colours agree; those two take RGB class colours. None uses a Tableau-20 palette. |
| `title`       | `str`                     | Axis title and labels.                                      | `''`                                                                                                                                                                                                                                                                                 |
| `xlabel`      | `str`                     | Axis title and labels.                                      | `''`                                                                                                                                                                                                                                                                                 |
| `ylabel`      | `str`                     | Axis title and labels.                                      | `''`                                                                                                                                                                                                                                                                                 |
| `plot_width`  | `int`                     | Pixel dimensions of the rendered frame (default 720 x 540). | `720`                                                                                                                                                                                                                                                                                |
| `plot_height` | `int`                     | Pixel dimensions of the rendered frame (default 720 x 540). | `720`                                                                                                                                                                                                                                                                                |
| `dpi`         | `int`                     | Figure dpi, 4 or more (default 150).                        | `150`                                                                                                                                                                                                                                                                                |
| `linewidth`   | `float`                   | Line width for each spectrum (default 1.0).                 | `1.0`                                                                                                                                                                                                                                                                                |
| `bg_color`    | `str`                     | Background / foreground (axis, text) colours.               | `'white'`                                                                                                                                                                                                                                                                            |
| `fg_color`    | `str`                     | Background / foreground (axis, text) colours.               | `'white'`                                                                                                                                                                                                                                                                            |

Source code in `cuvis_ai/node/spectrum_plot.py`

```python
def __init__(
    self,
    palette: list[tuple[int, ...]] | None = None,
    title: str = "",
    xlabel: str = "wavelength in [nm]",
    ylabel: str = "value",
    plot_width: int = 720,
    plot_height: int = 540,
    dpi: int = 150,
    linewidth: float = 1.0,
    bg_color: str = "white",
    fg_color: str = "black",
    **kwargs: Any,
) -> None:
    if plot_width < 32 or plot_height < 32:
        raise ValueError("plot dimensions must be >= 32 px")
    if dpi < _MIN_DPI:
        raise ValueError(f"dpi must be >= {_MIN_DPI}")
    from cuvis_ai.node.colormap import _TAB20

    colors = list(palette) if palette is not None else list(_TAB20)
    if not colors:
        raise ValueError("palette must be a non-empty list of (r, g, b)")
    # Each entry is divided by 255 into a matplotlib colour, which may carry an alpha.
    require_channels((3, 4), (0, 255), **{f"palette[{i}]": rgb for i, rgb in enumerate(colors)})
    # float first: a channel may be a number written as text (`1e2`).
    self._palette = [tuple(int(float(c)) for c in rgb) for rgb in colors]
    _require_colors(bg_color=str(bg_color), fg_color=str(fg_color))
    self.title = str(title)
    self.xlabel = str(xlabel)
    self.ylabel = str(ylabel)
    self.plot_width = int(plot_width)
    self.plot_height = int(plot_height)
    self.dpi = int(dpi)
    self.linewidth = float(linewidth)
    self.bg_color = str(bg_color)
    self.fg_color = str(fg_color)
    super().__init__(
        palette=[list(rgb) for rgb in self._palette],
        title=self.title,
        xlabel=self.xlabel,
        ylabel=self.ylabel,
        plot_width=self.plot_width,
        plot_height=self.plot_height,
        dpi=self.dpi,
        linewidth=self.linewidth,
        bg_color=self.bg_color,
        fg_color=self.fg_color,
        **kwargs,
    )
```

##### forward

```python
forward(signatures, wavelengths, valid=None, **_)
```

Render one multi-series plot frame per batch element.

Source code in `cuvis_ai/node/spectrum_plot.py`

```python
@torch.no_grad()
def forward(
    self,
    signatures: torch.Tensor,
    wavelengths: torch.Tensor,
    valid: torch.Tensor | None = None,
    **_: Any,
) -> dict[str, torch.Tensor]:
    """Render one multi-series plot frame per batch element."""
    sig = signatures.detach().cpu().numpy()  # [B, N, C]
    # wavelengths arrives as a numpy int32 array (the catalog's wavelength port dtype).
    wl = np.asarray(wavelengths, dtype=np.float32).ravel()
    b, n = sig.shape[0], sig.shape[1]
    valid_np = (
        valid.detach().cpu().numpy() if valid is not None else np.ones((b, n), dtype=bool)
    )
    frames = np.empty((b, self.plot_height, self.plot_width, 3), dtype=np.float32)
    for i in range(b):
        frames[i] = self._render(sig[i], wl, valid_np[i]).astype(np.float32) / 255.0
    return {
        "rgb_image": torch.from_numpy(frames).to(device=signatures.device, dtype=torch.float32)
    }
```

`SpectrumPlotNode`visualizercuvis_ai.node.spectrum_plotRender a per-frame line plot of tracked vs reference spectrum.hsi

#### SpectrumPlotNode

```python
SpectrumPlotNode(
    wavelengths,
    reference_wavelengths,
    plot_width=960,
    plot_height=720,
    dpi=150,
    xlabel="wavelength in [nm]",
    ylabel="spectral radiance in [W/m²/sr/µm]",
    tracked_label="",
    reference_label="",
    tracked_color="red",
    reference_color="lime",
    bg_color="black",
    fg_color="white",
    y_fixed_range=(0.0, 12.0),
    y_num_ticks=12,
    tracked_hold_frames=15,
    **kwargs,
)
```

Bases: `Node`

Render a per-frame line plot of tracked vs reference spectrum.

The tracked line is plotted against `wavelengths` (typically the full cube grid), while the reference line is plotted against `reference_wavelengths` (typically the narrower bandpass subset where the SAM reference is defined). Both are drawn on a single axes with a fixed x-range so the axis does not re-scale from frame to frame.

Output shape is fixed to `(plot_height, plot_width)` so downstream `ToVideoNode` gets consistent frame dimensions.

Parameters:

| Name                    | Type                  | Description                                                                                                                                                                                            | Default                                                                                                                          |
| ----------------------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| `wavelengths`           | `ndarray`             | Full wavelength grid in nm, shape [C_full]. Used as the x-axis for the tracked line.                                                                                                                   | *required*                                                                                                                       |
| `reference_wavelengths` | `ndarray`             | Wavelength grid for the reference line in nm, shape [C_ref].                                                                                                                                           | *required*                                                                                                                       |
| `plot_width`            | `int`                 | Pixel dimensions of the rendered frame. Default 960 x 720.                                                                                                                                             | `960`                                                                                                                            |
| `plot_height`           | `int`                 | Pixel dimensions of the rendered frame. Default 960 x 720.                                                                                                                                             | `960`                                                                                                                            |
| `dpi`                   | `int`                 | Figure dpi, 4 or more. Default 150.                                                                                                                                                                    | `150`                                                                                                                            |
| `xlabel`                | `str`                 | Axis labels.                                                                                                                                                                                           | `'wavelength in [nm]'`                                                                                                           |
| `ylabel`                | `str`                 | Axis labels.                                                                                                                                                                                           | `'wavelength in [nm]'`                                                                                                           |
| `tracked_label`         | `str`                 | Legend labels.                                                                                                                                                                                         | `''`                                                                                                                             |
| `reference_label`       | `str`                 | Legend labels.                                                                                                                                                                                         | `''`                                                                                                                             |
| `tracked_color`         | `str`                 | Matplotlib colour specs for the two lines.                                                                                                                                                             | `'red'`                                                                                                                          |
| `reference_color`       | `str`                 | Matplotlib colour specs for the two lines.                                                                                                                                                             | `'red'`                                                                                                                          |
| `bg_color`              | `str`                 | Background / foreground colours.                                                                                                                                                                       | `'black'`                                                                                                                        |
| `fg_color`              | `str`                 | Background / foreground colours.                                                                                                                                                                       | `'black'`                                                                                                                        |
| `y_fixed_range`         | \`tuple[float, float] | None\`                                                                                                                                                                                                 | If set, fixes the y-axis range. Otherwise auto-scales per-frame on the union of tracked+reference values, with a small headroom. |
| `y_num_ticks`           | `int`                 | When y_fixed_range is set, draw exactly this many evenly-spaced y-axis ticks spanning (y_min, y_max\]. Default 12.                                                                                     | `12`                                                                                                                             |
| `tracked_hold_frames`   | `int`                 | When valid=0 for a frame, keep drawing the most recent tracked spectrum for up to this many frames before falling back to reference-only. Smooths out brief dropouts. 0 disables the hold. Default 15. | `15`                                                                                                                             |

Source code in `cuvis_ai/node/spectrum_plot.py`

```python
def __init__(
    self,
    wavelengths: Sequence[float] | np.ndarray,
    reference_wavelengths: Sequence[float] | np.ndarray,
    plot_width: int = 960,
    plot_height: int = 720,
    dpi: int = 150,
    xlabel: str = "wavelength in [nm]",
    ylabel: str = "spectral radiance in [W/m²/sr/µm]",
    tracked_label: str = "",
    reference_label: str = "",
    tracked_color: str = "red",
    reference_color: str = "lime",
    bg_color: str = "black",
    fg_color: str = "white",
    y_fixed_range: tuple[float, float] | None = (0.0, 12.0),
    y_num_ticks: int = 12,
    tracked_hold_frames: int = 15,
    **kwargs: Any,
) -> None:
    if plot_width < 32 or plot_height < 32:
        raise ValueError("plot dimensions must be >= 32 px")
    if dpi < _MIN_DPI:
        raise ValueError(f"dpi must be >= {_MIN_DPI}")
    if y_num_ticks < 2:
        raise ValueError("y_num_ticks must be >= 2")
    if tracked_hold_frames < 0:
        raise ValueError("tracked_hold_frames must be >= 0")
    _require_colors(
        tracked_color=str(tracked_color),
        reference_color=str(reference_color),
        bg_color=str(bg_color),
        fg_color=str(fg_color),
    )

    self._wavelengths = np.asarray(wavelengths, dtype=np.float32).ravel()
    self._ref_wavelengths = np.asarray(reference_wavelengths, dtype=np.float32).ravel()
    if self._wavelengths.size == 0:
        raise ValueError("wavelengths must be non-empty")
    if self._ref_wavelengths.size == 0:
        raise ValueError("reference_wavelengths must be non-empty")

    self.plot_width = int(plot_width)
    self.plot_height = int(plot_height)
    self.dpi = int(dpi)
    self.xlabel = str(xlabel)
    self.ylabel = str(ylabel)
    self.tracked_label = str(tracked_label)
    self.reference_label = str(reference_label)
    self.tracked_color = str(tracked_color)
    self.reference_color = str(reference_color)
    self.bg_color = str(bg_color)
    self.fg_color = str(fg_color)
    self.y_fixed_range = (
        None if y_fixed_range is None else (float(y_fixed_range[0]), float(y_fixed_range[1]))
    )
    self.y_num_ticks = int(y_num_ticks)
    self.tracked_hold_frames = int(tracked_hold_frames)

    super().__init__(
        wavelengths=self._wavelengths.tolist(),
        reference_wavelengths=self._ref_wavelengths.tolist(),
        plot_width=self.plot_width,
        plot_height=self.plot_height,
        dpi=self.dpi,
        xlabel=self.xlabel,
        ylabel=self.ylabel,
        tracked_label=self.tracked_label,
        reference_label=self.reference_label,
        tracked_color=self.tracked_color,
        reference_color=self.reference_color,
        bg_color=self.bg_color,
        fg_color=self.fg_color,
        y_fixed_range=self.y_fixed_range,
        y_num_ticks=self.y_num_ticks,
        tracked_hold_frames=self.tracked_hold_frames,
        **kwargs,
    )

    # Stateful hold across frames.
    self._last_tracked: np.ndarray | None = None
    self._hold_counter: int = 0
```

##### forward

```python
forward(
    tracked_spectrum,
    reference_spectrum,
    valid=None,
    frame_id=None,
    **_,
)
```

Render the tracked spectrum against the reference into one `rgb_image` per batch entry.

Source code in `cuvis_ai/node/spectrum_plot.py`

```python
@torch.no_grad()
def forward(
    self,
    tracked_spectrum: torch.Tensor,
    reference_spectrum: torch.Tensor,
    valid: torch.Tensor | None = None,
    frame_id: torch.Tensor | None = None,
    **_: Any,
) -> dict[str, torch.Tensor]:
    """Render the tracked spectrum against the reference into one ``rgb_image`` per batch entry."""
    tracked_np = tracked_spectrum.detach().cpu().numpy()
    reference_np = reference_spectrum.detach().cpu().numpy().reshape(-1)

    b = tracked_np.shape[0]
    valid_np = valid.detach().cpu().numpy() if valid is not None else np.ones(b, dtype=np.int32)
    frame_ids_np = frame_id.detach().cpu().numpy() if frame_id is not None else None

    frames = np.empty((b, self.plot_height, self.plot_width, 3), dtype=np.float32)
    for i in range(b):
        fid = int(frame_ids_np[i]) if frame_ids_np is not None else None
        if int(valid_np[i]) == 1:
            self._last_tracked = tracked_np[i].copy()
            self._hold_counter = 0
            plot_tracked = tracked_np[i]
            show_tracked = True
        elif self._last_tracked is not None and self._hold_counter < self.tracked_hold_frames:
            self._hold_counter += 1
            plot_tracked = self._last_tracked
            show_tracked = True
        else:
            self._last_tracked = None
            self._hold_counter = 0
            plot_tracked = tracked_np[i]
            show_tracked = False

        arr = self._render_frame(
            tracked=plot_tracked,
            reference=reference_np,
            tracked_valid=show_tracked,
            frame_id=fid,
        )
        frames[i] = arr.astype(np.float32) / 255.0

    device = tracked_spectrum.device
    return {"rgb_image": torch.from_numpy(frames).to(device=device, dtype=torch.float32)}
```

`TrackingOverlayNode`visualizercuvis_ai.node.anomaly_visualizationAlpha-blend per-object coloured masks onto RGB frames.bboxrgbtrack

#### TrackingOverlayNode

```python
TrackingOverlayNode(
    alpha=0.4,
    draw_contours=True,
    draw_ids=True,
    text_scale=2,
    **kwargs,
)
```

Bases: `Node`

Alpha-blend per-object coloured masks onto RGB frames.

Converts a SAM3-style label map (`mask`) into per-object binary masks and renders a coloured overlay with optional contour lines and object-ID labels using :func:`cuvis_ai.utils.torch_draw.overlay_instances`.

Parameters:

| Name            | Type    | Description                                                                                                     | Default |
| --------------- | ------- | --------------------------------------------------------------------------------------------------------------- | ------- |
| `alpha`         | `float` | Blend factor for the overlay colour (default 0.4).                                                              | `0.4`   |
| `draw_contours` | `bool`  | Draw contour outlines on mask edges (default True).                                                             | `True`  |
| `draw_ids`      | `bool`  | Render numeric object-ID labels above each mask (default True).                                                 | `True`  |
| `text_scale`    | `int`   | Integer scale of the object-ID label font (default 2). Use 1 for smaller ids on small frames with many objects. | `2`     |

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
def __init__(
    self,
    alpha: float = 0.4,
    draw_contours: bool = True,
    draw_ids: bool = True,
    text_scale: int = 2,
    **kwargs,
) -> None:
    # The blend refuses a factor outside [0, 1] on the first frame that holds a mask. A
    # boolean is no factor (`alpha: true` was 1.0).
    alpha = require_finite("alpha", alpha)
    if alpha > 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    self.alpha = alpha
    self.draw_contours = bool(draw_contours)
    self.draw_ids = bool(draw_ids)
    self.text_scale = max(1, int(text_scale))
    super().__init__(
        alpha=alpha,
        draw_contours=draw_contours,
        draw_ids=draw_ids,
        text_scale=self.text_scale,
        **kwargs,
    )
```

##### forward

```python
forward(
    rgb_image, mask, object_ids=None, frame_id=None, **_
)
```

Render coloured per-object mask overlays onto *rgb_image*.

Parameters:

| Name         | Type             | Description                                                                                                                                                         | Default    |
| ------------ | ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| `rgb_image`  | `Tensor`         | Single RGB frame [1, H, W, 3] float32 in [0, 1].                                                                                                                    | *required* |
| `mask`       | `Tensor`         | SAM3 label map [1, H, W] int32.                                                                                                                                     | *required* |
| `object_ids` | `Tensor or None` | Active object IDs [1, N] int64. When provided, only these IDs are rendered and the ordering is preserved. When absent, all non-zero unique values in mask are used. | `None`     |
| `frame_id`   | `Tensor or None` | Frame / measurement index [1] int64. When provided, the frame number is rendered in the top-left corner.                                                            | `None`     |

Returns:

| Type   | Description                                                       |
| ------ | ----------------------------------------------------------------- |
| `dict` | {"rgb_with_overlay": torch.Tensor [1, H, W, 3] float32 in [0, 1]} |

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
@torch.no_grad()
def forward(
    self,
    rgb_image: torch.Tensor,
    mask: torch.Tensor,
    object_ids: torch.Tensor | None = None,
    frame_id: torch.Tensor | None = None,
    **_,
) -> dict[str, torch.Tensor]:
    """Render coloured per-object mask overlays onto *rgb_image*.

    Parameters
    ----------
    rgb_image : torch.Tensor
        Single RGB frame ``[1, H, W, 3]`` float32 in ``[0, 1]``.
    mask : torch.Tensor
        SAM3 label map ``[1, H, W]`` int32.
    object_ids : torch.Tensor or None
        Active object IDs ``[1, N]`` int64.  When provided, only these IDs
        are rendered and the ordering is preserved.  When absent, all
        non-zero unique values in *mask* are used.
    frame_id : torch.Tensor or None
        Frame / measurement index ``[1]`` int64.  When provided, the frame
        number is rendered in the top-left corner.

    Returns
    -------
    dict
        ``{"rgb_with_overlay": torch.Tensor [1, H, W, 3] float32 in [0, 1]}``
    """
    frame_u8 = (rgb_image[0].clamp(0.0, 1.0) * 255.0).to(torch.uint8)  # [H, W, 3]
    # Align mask/object-id tensors to the image device. Some upstream nodes can
    # emit CPU tensors even when the visualization path runs on CUDA.
    mask_t = mask[0].to(frame_u8.device)  # [H, W] int32
    ids = _overlay_object_ids(mask_t, object_ids)

    per_obj_masks: list[tuple[int, torch.Tensor]] = [(oid, mask_t == oid) for oid in ids]

    rendered = overlay_instances(
        frame_u8,
        per_obj_masks,
        alpha=self.alpha,
        draw_edges=self.draw_contours,
        draw_ids=self.draw_ids,
        text_scale=self.text_scale,
    )

    if frame_id is not None:
        fid = int(frame_id.reshape(-1)[0].item())
        draw_text(rendered, 8, 8, f"frame {fid}", (255, 255, 255), scale=2, bg=True)

    out = rendered.to(torch.float32) / 255.0  # [H, W, 3]
    return {"rgb_with_overlay": out.unsqueeze(0)}  # [1, H, W, 3]
```

`TrackingPointerOverlayNode`visualizercuvis_ai.node.anomaly_visualizationDraw downward triangle pointers for all tracked objects.bboxrgbtrack

#### TrackingPointerOverlayNode

Bases: `Node`

Draw downward triangle pointers for all tracked objects.

The node is composable by design: it renders only the pointer markers on top of an incoming RGB frame and does not perform any mask tinting itself. Colours are derived from object IDs using the same palette as :class:`TrackingOverlayNode`. The node has no rendering knobs.

##### forward

```python
forward(
    rgb_image, mask, object_ids=None, frame_id=None, **_
)
```

Render pointer overlays for all objects onto *rgb_image*.

Source code in `cuvis_ai/node/anomaly_visualization.py`

```python
@torch.no_grad()
def forward(
    self,
    rgb_image: torch.Tensor,
    mask: torch.Tensor,
    object_ids: torch.Tensor | None = None,
    frame_id: torch.Tensor | None = None,
    **_,
) -> dict[str, torch.Tensor]:
    """Render pointer overlays for all objects onto *rgb_image*."""
    frame_u8 = (rgb_image[0].clamp(0.0, 1.0) * 255.0).to(torch.uint8)
    mask_t = mask[0].to(frame_u8.device)
    if tuple(mask_t.shape) != tuple(frame_u8.shape[:2]):
        raise ValueError(
            f"Mask shape {tuple(mask_t.shape)} does not match image shape {tuple(frame_u8.shape[:2])}."
        )

    ids = _overlay_object_ids(mask_t, object_ids)

    rendered = frame_u8.clone()

    for oid in ids:
        fg = mask_t == oid
        if not torch.any(fg):
            continue

        ys, xs = torch.where(fg)
        x_min = int(xs.min().item())
        x_max = int(xs.max().item())
        y_min = int(ys.min().item())

        bbox_width = x_max - x_min + 1
        tri_width = max(12, min(48, int(round(bbox_width * 0.45))))
        tri_width = min(tri_width, max(1, int(rendered.shape[1]) - 1))
        tri_height = max(10, min(36, int(round(tri_width * 0.8))))
        tri_height = min(tri_height, max(1, int(rendered.shape[0]) - 1))
        gap = max(4, min(10, int(round(tri_height * 0.3))))

        centroid_x = int(torch.round(xs.to(torch.float32).mean()).item())
        half_width = max(1, (tri_width + 1) // 2)
        max_tip_x = max(half_width, int(rendered.shape[1]) - 1 - half_width)
        tip_x = max(half_width, min(centroid_x, max_tip_x))
        desired_tip_y = y_min - gap
        tip_y = max(tri_height, min(desired_tip_y, int(rendered.shape[0]) - 1))

        color_t = id_to_color(torch.tensor([oid], device=rendered.device, dtype=torch.int64))[0]
        color = tuple(int(channel) for channel in color_t.tolist())

        outline_thickness = 2 if tri_width >= 20 and tri_height >= 16 else 1
        draw_downward_triangle(
            rendered,
            tip_x=tip_x,
            tip_y=tip_y,
            width=tri_width,
            height=tri_height,
            color=color,
            outline_color=(0, 0, 0),
            outline_thickness=outline_thickness,
        )

    if frame_id is not None:
        fid = int(frame_id.reshape(-1)[0].item())
        draw_text(rendered, 8, 8, f"frame {fid}", (255, 255, 255), scale=2, bg=True)

    out = rendered.to(torch.float32) / 255.0
    return {"rgb_with_overlay": out.unsqueeze(0)}
```

No items match your search and filters.

Clear search and filters
