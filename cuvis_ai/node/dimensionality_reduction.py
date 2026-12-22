"""PCA nodes for dimensionality reduction."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import torch
from cuvis_ai_schemas.enums import NodeCategory, NodeTag
from cuvis_ai_schemas.execution import InputStream
from cuvis_ai_schemas.pipeline import PortSpec
from torch import Tensor

from cuvis_ai.node._checks import (
    require_eps,
    require_fold_ids,
    require_input_channels,
    require_int,
)
from cuvis_ai.node._dtypes import keep_dtype
from cuvis_ai.utils.welford import WelfordAccumulator
from cuvis_ai_core.node import Node
from cuvis_ai_core.node.fit_utils import require_fitted

## This node is not approved
# missing tutorial examples and approved documentation


class PCA(Node):
    """Project each frame independently onto its principal components."""

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {NodeTag.HYPERSPECTRAL, NodeTag.DIM_REDUCTION, NodeTag.PREPROCESSING, NodeTag.TORCH}
    )

    INPUT_SPECS = {
        "data": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Input hyperspectral cube (BHWC format)",
        )
    }

    OUTPUT_SPECS = {
        "projected": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, "n_components"),
            description="PCA-projected data with reduced dimensions",
        ),
        "explained_variance_ratio": PortSpec(
            dtype=torch.float32,
            shape=("n_components",),
            description="Proportion of variance explained by each component",
            optional=True,
        ),
        "components": PortSpec(
            dtype=torch.float32,
            shape=("n_components", -1),
            description="Principal components matrix",
            optional=True,
        ),
    }

    # eps: enforced by `require_eps` below.
    HPARAM_SPECS = {"eps": {"min": 0.0}}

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

    def _fit_frame(self, frame: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Fit PCA on one HWC frame and return components, mean, and eigenvalues."""
        if frame.ndim != 3:
            raise ValueError(f"Expected one frame with shape [H, W, C], got {tuple(frame.shape)}")

        _, _, channel_count = frame.shape
        if channel_count < self.n_components:
            raise ValueError(
                f"Expected at least {self.n_components} channels for PCA, got {channel_count}"
            )

        flat = frame.reshape(-1, channel_count).to(dtype=torch.float64)
        if flat.shape[0] < 2:
            raise ValueError("Per-frame PCA requires at least 2 pixels.")

        mean = flat.mean(dim=0)
        centered = flat - mean
        covariance = centered.T @ centered / max(flat.shape[0] - 1, 1)

        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        eigenvalues = eigenvalues.flip(0)
        eigenvectors = eigenvectors.flip(1)

        components = eigenvectors[:, : self.n_components].T.to(dtype=torch.float32)
        return (
            components,
            mean.to(dtype=torch.float32),
            eigenvalues[: self.n_components].to(dtype=torch.float32),
        )

    def _project(self, flat: Tensor, mean: Tensor, components: Tensor) -> Tensor:
        """Center and project flattened pixels onto PCA components."""
        mean = mean.to(device=flat.device, dtype=flat.dtype)
        components = components.to(device=flat.device, dtype=flat.dtype)
        return (flat - mean) @ components.T

    def _variance_ratio(self, eigenvalues: Tensor) -> Tensor:
        """Normalize retained eigenvalues to explained-variance ratios."""
        eigenvalues = eigenvalues.to(dtype=torch.float32)
        return eigenvalues / (eigenvalues.sum() + self.eps)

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


class TrainablePCA(PCA):
    """Trainable PCA node with orthogonality regularization."""

    _category = NodeCategory.MODEL
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.LEARNABLE,
            NodeTag.STATEFUL,
            NodeTag.TORCH,
        }
    )

    TRAINABLE_BUFFERS = ("_components",)

    # init_method is accepted and forwarded to super().__init__ so a pipeline config can
    # still name it, but statistical_initialization always runs the same eigendecomposition
    # regardless of its value: there is no second code path to switch to. A manifest hparam
    # for it would document a choice that has no effect on the fit, so it must not be offered.
    HPARAM_EXCLUDE = ("init_method",)
    # num_channels, n_components: a negative size fails in torch when the buffers are made;
    # nothing checks for zero.
    HPARAM_SPECS = {"num_channels": {"min": 0}, "n_components": {"min": 0}}

    OUTPUT_SPECS = {
        **PCA.OUTPUT_SPECS,
        "reconstructed": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Cube rebuilt from the retained components: the mean plus the "
            "unwhitened scores times the components [B, H, W, C]",
            optional=True,
        ),
    }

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

    def _project_cube(self, data: Tensor, reconstruct: bool) -> dict[str, Tensor]:
        """Project ``data`` onto the fitted components; rebuild the cube only when asked.

        Returns ``projected`` [B, H, W, K] and, with ``reconstruct``, ``reconstructed``
        [B, H, W, C]. The reconstruction is a product of the cube's size, so a caller that does
        not return it does not compute it.
        """
        if not self._statistically_initialized:
            raise RuntimeError("PCA not initialized. Call statistical_initialization() first.")

        if data.ndim != 4:
            raise ValueError(f"Expected data with shape [B, H, W, C], got {tuple(data.shape)}")

        batch_size, height, width, channels = data.shape
        flat = data.reshape(-1, channels)

        # With autocast off, so a float32 cube is projected in float32: a 16-bit matrix
        # product rounds the scores by more than a small residual, and the reconstruction
        # would carry that error into the orthogonal distance of a subspace detector. The
        # outputs still follow the dtype of the cube, also for a cube given in half precision.
        with torch.autocast(device_type=data.device.type, enabled=False):
            scores = self._project(flat, self._mean, self._components)

            projected = scores
            if self.whiten:
                explained_variance = self._explained_variance.to(
                    device=data.device, dtype=projected.dtype
                )
                scale = 1.0 / torch.sqrt(explained_variance + self.eps)
                projected = projected * scale

            outputs = {"projected": projected.reshape(batch_size, height, width, self.n_components)}
            if reconstruct:
                # Rebuilt from the unwhitened scores, so it is the same with and without
                # whiten, with the buffers on the input's device and dtype, as ``_project``
                # uses them.
                mean = self._mean.to(device=flat.device, dtype=flat.dtype)
                components = self._components.to(device=flat.device, dtype=flat.dtype)
                reconstructed = scores @ components + mean
                outputs["reconstructed"] = reconstructed.reshape(
                    batch_size, height, width, channels
                )
        return outputs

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


class FixedPCAProjection(TrainablePCA):
    """Project cubes with a fixed PCA loaded from an ``.npz`` file; the projection is never refit.

    The projection math is :class:`TrainablePCA`'s, but mean, components and the percentile range
    come from the file instead of ``statistical_initialization``: a projection that a downstream
    model was trained on must not be refit at inference, and the stateless :class:`PCA` refits per
    frame with arbitrary eigenvector signs. For the same reason the node opts out of the
    statistical fit of a trainrun.

    ``input_global_minmax`` (on by default) first min-maxes each cube to [0, 1] with one min and
    one max over all its H x W x C values, the normalisation the projection was fitted on. This
    makes the projection invariant to the caller's absolute reflectance scale (a raw-scale cube
    would otherwise push every pixel to the clamp and give the downstream model a flat image) and
    is idempotent on a [0, 1] cube; per-channel scaling would change the relative band magnitudes
    the projection depends on. After the parent's ``(x - mean) @ components.T`` the node applies
    the fixed scaling ``(p - lo) / (hi - lo)`` and clamps to [0, 1], which keeps specular outliers
    out of a downstream 8-bit conversion.

    npz keys: ``mean`` [C], ``comps`` [K, C], ``lo`` [K], ``hi`` [K], optional ``explained`` [K].
    """

    # A fixed transform like PCA, but with persistent state (the projection loaded from the file).
    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.STATEFUL,
            NodeTag.TORCH,
        }
    )

    # Only the projected image is exposed: the parent's ``components`` [K, C] and
    # ``explained_variance_ratio`` [K] are not images, a host that displays every output port
    # (CUVIS.NEXT) cannot show them, and nothing downstream consumes them.
    OUTPUT_SPECS = {
        "projected": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Fixed-PCA projection, scaled to [0, 1] [B, H, W, K].",
        ),
    }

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

    @staticmethod
    def _global_minmax(data: Tensor, eps: float = 1e-6) -> Tensor:
        """Min-max each frame to [0, 1] with one min and one max over all its H x W x C values.

        Global rather than per channel, the normalisation the projection was fitted on: the
        relative band magnitudes stay, so the fixed mean and components stay valid. Invariant to
        the caller's absolute reflectance scale and idempotent on a [0, 1] cube.
        """
        b = data.shape[0]
        flat = data.reshape(b, -1)
        mn = flat.min(dim=1, keepdim=True).values
        mx = flat.max(dim=1, keepdim=True).values
        return ((flat - mn) / (mx - mn).clamp(min=eps)).reshape(data.shape)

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


__all__ = ["PCA", "FixedPCAProjection", "TrainablePCA"]


class DatasetPCA(Node):
    """Project spectra onto principal components fitted once on the training split.

    One mean and one set of components for all frames, so the component scores of two frames can
    be compared; :class:`PCA` fits every frame anew. Each component has a fixed sign, its entry
    of largest size is positive, so two fits on the same data give the same component scores.

    The explained variance ratio is the share of the total variance of all channels, as in
    scikit-learn.

    Parameters
    ----------
    input_channels : int
        Number of channels C of the cube.
    n_components : int
        Number of components to keep, at most ``input_channels``.
    exclude_folds : list of int or None, optional
        Folds whose frames stay out of the fit; needs the ``fold`` port. Use it when a node
        behind this one chooses its hyperparameters on held-out folds, so that these folds
        stay unseen here too (default: None).
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset(
        {
            NodeTag.ONNX,
            NodeTag.HYPERSPECTRAL,
            NodeTag.DIM_REDUCTION,
            NodeTag.PREPROCESSING,
            NodeTag.STATEFUL,
            NodeTag.TORCH,
        }
    )

    INPUT_SPECS = {
        "cube": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, "input_channels"),
            description="Input hyperspectral cube [B, H, W, C]",
        ),
        "fold": PortSpec(
            dtype=torch.int32,
            shape=(-1,),
            description="Fold id per frame [B]; a fit with exclude_folds needs it",
            optional=True,
        ),
    }

    OUTPUT_SPECS = {
        "cube": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, "n_components"),
            description="Component scores [B, H, W, n_components]",
        ),
        "explained_variance_ratio": PortSpec(
            dtype=torch.float32,
            shape=("n_components",),
            description="Share of the total variance per component",
        ),
    }

    # Enforced by `require_int` below.
    HPARAM_SPECS = {"input_channels": {"min": 1}, "n_components": {"min": 1}}

    def __init__(
        self,
        input_channels: int,
        n_components: int,
        exclude_folds: list[int] | None = None,
        **kwargs: Any,
    ) -> None:
        self.input_channels = require_int("input_channels", input_channels, 1)
        self.n_components = require_int("n_components", n_components, 1)
        if self.n_components > self.input_channels:
            raise ValueError(
                f"n_components={self.n_components} is more than "
                f"input_channels={self.input_channels}"
            )
        self.exclude_folds = (
            None if exclude_folds is None else require_fold_ids("exclude_folds", exclude_folds)
        )
        super().__init__(
            input_channels=self.input_channels,
            n_components=self.n_components,
            exclude_folds=self.exclude_folds,
            **kwargs,
        )
        # Private names: Node resolves "explained_variance_ratio" to the output port.
        channels, kept = self.input_channels, self.n_components
        self.register_buffer("_mean", torch.zeros(channels, dtype=torch.float32))
        self.register_buffer("_components", torch.zeros(kept, channels, dtype=torch.float32))
        self.register_buffer("_explained_variance_ratio", torch.zeros(kept, dtype=torch.float32))

    @torch.no_grad()
    def statistical_initialization(self, input_stream: InputStream) -> None:
        """Fit mean and components on every pixel of the frames that are not excluded.

        Parameters
        ----------
        input_stream : InputStream
            Batches with ``cube``, and with ``fold`` when ``exclude_folds`` is set
        """
        self._statistically_initialized = False
        moments = WelfordAccumulator(
            self.input_channels, track_covariance=True, dtype=torch.float64
        ).to(self._mean.device)
        for batch in input_stream:
            cube = batch["cube"]
            require_input_channels(self.name, self.input_channels, cube.shape[-1])
            moments = moments.to(cube.device)
            moments.update(self._kept_frames(cube, batch.get("fold")).flatten(0, 2))
        if moments.count < 2:
            raise RuntimeError(f"{self.name}: the fit needs at least 2 pixels, got {moments.count}")
        covariance = moments.cov
        if not bool(torch.isfinite(covariance).all()):
            raise ValueError(f"{self.name}: port 'cube' holds a value that is not finite")

        # eigh sorts upwards and gives the vectors as columns with an arbitrary sign.
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        components = eigenvectors.flip(1)[:, : self.n_components].T
        largest = components.gather(1, components.abs().argmax(dim=1, keepdim=True))
        variances = eigenvalues.flip(0)[: self.n_components].clamp(min=0.0)
        total = covariance.trace()
        self._mean.copy_(moments.mean)
        self._components.copy_(components * largest.sign())
        self._explained_variance_ratio.copy_(variances / total if total > 0 else variances)
        self._statistically_initialized = True

    def _kept_frames(self, cube: Tensor, fold: Tensor | None) -> Tensor:
        """Return the frames whose fold is not excluded."""
        if self.exclude_folds is None:
            return cube
        if fold is None:
            raise RuntimeError(
                f"{self.name}: exclude_folds needs the port 'fold' in every batch of the fit"
            )
        excluded = torch.tensor(self.exclude_folds, dtype=fold.dtype, device=fold.device)
        return cube[~torch.isin(fold, excluded)]

    def forward(self, cube: Tensor, **_: Any) -> dict[str, Tensor]:
        """Center the spectra and project them onto the components.

        Parameters
        ----------
        cube : Tensor
            Input cube [B, H, W, C]

        Returns
        -------
        dict[str, Tensor]
            ``cube`` with the component scores [B, H, W, n_components], and
            ``explained_variance_ratio``
        """
        require_fitted(self)
        require_input_channels(self.name, self.input_channels, cube.shape[-1])
        # In float32 also under autocast: a 16-bit product rounds away the small components.
        with torch.autocast(device_type=cube.device.type, enabled=False):
            scores = (cube - self._mean) @ self._components.T
        return {"cube": scores, "explained_variance_ratio": self._explained_variance_ratio}

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> DatasetPCA:
        """Move the fitted mean and components with the module, but keep them in float32."""
        return super()._apply(keep_dtype(fn), recurse)
