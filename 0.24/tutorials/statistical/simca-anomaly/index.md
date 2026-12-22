# SIMCA Anomaly Detection

Many inspection tasks are authentication tasks: they ask whether a material is what it claims to be, or, on a sorting belt, whether a pixel is lentils or anything else. A classifier trained on known classes cannot answer that. It divides the whole spectral space between the classes it has seen, so a material it has never seen still lands in one of them, and if that class is the product, the material passes [3].

A class model describes one class and leaves the rest of the space unassigned. A pixel is rejected because it does not resemble the product, without anyone having recorded what it is instead. SIMCA (soft independent modeling of class analogy [1]) is the best-known class model in chemometrics. In CUVIS.AI it is a chain of three nodes, fitted by [statistical initialization](https://docs.cuvis.ai/latest/concepts/training/index.md) on normal data only.

**Run the example:**

- [`cuvis_ai/configs/pipeline/anomaly/simca/simca_statistical.yaml`](https://github.com/cubert-hyperspectral/cuvis-ai/blob/main/cuvis_ai/configs/pipeline/anomaly/simca/simca_statistical.yaml), the packaged pipeline.
- [`cuvis_ai/configs/trainrun/simca_statistical.yaml`](https://github.com/cubert-hyperspectral/cuvis-ai/blob/main/cuvis_ai/configs/trainrun/simca_statistical.yaml), the trainrun that fits it.

```bash
uv run restore-trainrun \
  --trainrun-path cuvis_ai/configs/trainrun/simca_statistical.yaml \
  --mode train
```

The run fits the four statistical nodes in graph order, evaluates the val and test splits and saves the pipeline with its weights under `outputs/simca_statistical/trained_models/`. That pair runs on new recordings with `restore-pipeline`; see [Restore a Pipeline](https://docs.cuvis.ai/latest/workflows/restore-pipeline/index.md).

## What SIMCA measures

A PCA fitted on normal spectra keeps a few components, and every pixel gets its component scores: its coordinates in those components. Every pixel then has two distances to that model:

- The score distance (Hotelling T2) says how unusual the pixel is inside the model: its component scores lie far from those of normal pixels.
- The orthogonal distance (Q) says how much of the pixel the model cannot describe. It is the squared residual between the spectrum and its reconstruction from the components.

A foreign material usually shows in Q, because its spectrum has a shape the normal components do not contain. A normal material in an unusual state (much brighter, much darker) shows in T2. The decision combines both.

## The three nodes

| Node                | Inputs                                  | Outputs                                 | The fit learns                                |
| ------------------- | --------------------------------------- | --------------------------------------- | --------------------------------------------- |
| `TrainablePCA`      | `data`                                  | `projected`, `reconstructed`            | mean and components                           |
| `SubspaceDistances` | `data`, `projected`, `reconstructed`    | `score_distance`, `orthogonal_distance` | mean and covariance of the component scores   |
| `SIMCADecision`     | `score_distance`, `orthogonal_distance` | `combined_distance`, `decisions`        | scale and degrees of freedom of each distance |

The wiring has one fan-out to keep in mind: `SubspaceDistances.data` takes the same cube the PCA was given, here the normalized one.

```yaml
connections:
- source: MinMaxNormalizer.outputs.normalized
  target: TrainablePCA.inputs.data
- source: MinMaxNormalizer.outputs.normalized
  target: SubspaceDistances.inputs.data
- source: TrainablePCA.outputs.projected
  target: SubspaceDistances.inputs.projected
- source: TrainablePCA.outputs.reconstructed
  target: SubspaceDistances.inputs.reconstructed
- source: SubspaceDistances.outputs.score_distance
  target: SIMCADecision.inputs.score_distance
- source: SubspaceDistances.outputs.orthogonal_distance
  target: SIMCADecision.inputs.orthogonal_distance
```

`n_components` is set on both `TrainablePCA` and `SubspaceDistances` and must be the same number. The pipeline refuses to connect the two nodes when it differs.

## The decision

`SIMCADecision` follows the data-driven variant of SIMCA [2]. It models each distance of normal data as a scaled chi-square variable and estimates the scale and the degrees of freedom from the fit data. The combined distance

```text
f = N_h * h / h0 + N_q * q / q0
```

is the anomaly score: larger means less like the product. A pixel is flagged when `f` exceeds the limit, the `1 - alpha` quantile of the chi-square distribution with `N_h + N_q` degrees of freedom, and when `f` is not a finite number.

`alpha` is the share of normal pixels the limit gives up. At the pixel level that adds up quickly: with `alpha: 0.01`, a frame of 100,000 normal pixels has about 1,000 flagged ones. Do not lower `alpha` on the chi-square limit to get fewer: below 0.01 the limit gave far more false alarms than `alpha` on lentils (see below). For a smaller share, read an empirical limit from normal frames, as described under [Swapping the parts](#swapping-the-parts), or filter the decisions by a minimum area. `alpha` can be changed in a saved pipeline without a new fit; the limit is derived from it when the weights are loaded.

## Swapping the parts

The two new nodes do not depend on each other's internals, so each can be replaced.

`SubspaceDistances` only needs component scores and a reconstruction. Any reduction node with a `projected` and a `reconstructed` output can feed it in place of the PCA.

`combined_distance` is a plain score map. To use an empirical limit in place of the chi-square limit, take the `1 - alpha` quantile of `combined_distance` over normal frames the fit has not seen, connect `combined_distance` to `ScoreThreshold` (`keep: above`) with that value as its threshold, and use that node's `decisions`. `QuantileBinaryDecider` does not work for this: it flags the same share of every frame, with or without an anomaly in it.

`SIMCADecision` accepts any two non-negative distances, so a different model of normal can supply either one.

## Measured on the lentils dataset

The nodes were run on the lentils dataset: frames of 1000 x 1080 pixels with 61 bands, every scene recorded under four lamp configurations. Three results set the defaults of the packaged pipeline and the advice on this page.

- **Components.** A rule fixed before the first run chose the count: the smallest one that keeps 99 % of the variance of the fit frames, after a residual criterion that never fired up to 30 components. It gave 4 components on the train frames of the dataset's split (99.26 % of the variance) and 3 on the fit frames of a split by recording. The packaged pipeline uses 3.
- **The chi-square limit.** Fitted on the train frames with 4 components and checked on 64 normal frames the fit had not seen, it flagged 8.6 % of the normal pixels at `alpha` 0.1, 1.42 % at 0.01 and 0.42 % at 0.001, 4.2 times `alpha`. Fitted with 3 components on the split by recording, it flagged 0.78 % at 0.01 and 0.27 % at 0.001. The limit holds to 0.01 and not below, so the packaged pipeline uses `alpha: 0.01`.
- **Lighting.** The level of the combined distance on normal pixels follows the lamp configuration. With one threshold set for `alpha` 0.01 over all four configurations, 3.3 % of the normal test pixels of one configuration lay above it and 0.11 % of another. A threshold per configuration, each read from normal frames of that configuration, gave 1.1 % to 1.3 % in all four.

The settings control false alarms. Detection on lentils stayed weak: with 4 components and a limit for `alpha` 0.01 read from normal frames, the chain missed 66.9 % of the foreign pixels of the test split, and at a false-alarm rate of 1e-3 it flagged practically none of the 92 stones.

## What to keep in mind

- Fit on normal data only. Every node in the chain learns what normal looks like, so foreign material in the train split widens the limits, and nothing warns about it.
- Check the limit on normal frames the fit has not seen. The chi-square limit assumes that the two distances are independent and follow the fitted shape. Count the share of flagged pixels on those frames and compare it with `alpha`; if the two disagree, use an empirical limit from the same frames.
- Fit and check on every lighting the line will see. The share of false alarms can differ by a factor of 30 between lamp configurations at one limit; check it per configuration, and use a limit per configuration where it differs.
- Keep `n_components` small. Every component the PCA keeps is taken out of the residual, so with too many of them the orthogonal distance has little left to show. Choose the number on normal frames, for example with the variance rule above.
- Keep `n_components` below the rank of the data. The fit rejects a component without variance, because neither distance would see a deviation along it.
- Run the chain in float32. Mixed precision is safe: under autocast the three nodes still compute in float32. A pipeline converted to half precision is not: the cube and the fitted mean and components of the PCA are rounded to 16 bit, which adds a residual of about 1e-8 per channel at values around 0.5 and hides any residual below that.
- For ranking metrics, read `combined_distance` directly. The `logits` input of `AnomalyDetectionMetrics` passes its values through a sigmoid, which saturates on a distance, so do not connect the two.

## References

1. S. Wold, "Pattern recognition by means of disjoint principal components models", Pattern Recognition 8 (1976) 127-139.
1. A. L. Pomerantsev, O. Ye. Rodionova, "Concept and role of extreme objects in PCA/SIMCA", Journal of Chemometrics 28 (2014) 429-438.
1. O. Ye. Rodionova, A. V. Titova, A. L. Pomerantsev, "Discriminant analysis is an inappropriate method of authentication", TrAC Trends in Analytical Chemistry 78 (2016) 17-22.
