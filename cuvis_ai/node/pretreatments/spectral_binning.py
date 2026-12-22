"""Spectral binning node: the mean of adjacent channels."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from cuvis_ai_schemas.enums import NodeCategory, NodeTag
from cuvis_ai_schemas.pipeline import PortSpec

from cuvis_ai.node._checks import require_int
from cuvis_ai_core.node import Node


class SpectralBinning(Node):
    """Replace every ``bin_size`` adjacent channels with their mean.

    Binning lowers the noise and the channel count in one step. When the channel count is no
    multiple of ``bin_size``, the last group is shorter and still becomes a channel, so no part
    of the spectrum is lost.

    Parameters
    ----------
    bin_size : int, optional
        Number of adjacent channels per output channel (default: 2).
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset({NodeTag.ONNX, NodeTag.HYPERSPECTRAL, NodeTag.PREPROCESSING, NodeTag.TORCH})

    INPUT_SPECS = {
        "cube": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Input hyperspectral cube [B, H, W, C]",
        ),
        "wavelengths": PortSpec(
            dtype=np.int32,
            shape=(-1,),
            description="Optional wavelength array [C] in nanometers",
            optional=True,
        ),
    }

    OUTPUT_SPECS = {
        "cube": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Binned hyperspectral cube [B, H, W, ceil(C / bin_size)]",
        ),
        "wavelengths": PortSpec(
            dtype=np.int32,
            shape=(-1,),
            description="Mean wavelength of every group, rounded to whole nanometers; "
            "only with the wavelengths input connected",
            optional=True,
        ),
    }

    # bin_size: enforced by `require_int` below.
    HPARAM_SPECS = {"bin_size": {"min": 1}}

    def __init__(self, bin_size: int = 2, **kwargs: Any) -> None:
        self.bin_size = require_int("bin_size", bin_size, 1)
        super().__init__(bin_size=self.bin_size, **kwargs)

    def forward(
        self, cube: torch.Tensor, wavelengths: np.ndarray | None = None, **_: Any
    ) -> dict[str, Any]:
        """Average the channels of every group.

        Parameters
        ----------
        cube : torch.Tensor
            Input cube [B, H, W, C]
        wavelengths : np.ndarray or None, optional
            Wavelengths [C] in nanometers

        Returns
        -------
        dict[str, Any]
            ``cube``, and ``wavelengths`` when the input has them
        """
        out: dict[str, Any] = {"cube": self._bin(cube)}
        if wavelengths is not None:
            grid = np.asarray(wavelengths)
            if grid.shape[-1] != cube.shape[-1]:
                raise ValueError(
                    f"{self.name}: got {grid.shape[-1]} wavelengths for a cube of "
                    f"{cube.shape[-1]} channels"
                )
            centers = self._bin(torch.as_tensor(grid, dtype=torch.float64))
            out["wavelengths"] = centers.round().to(torch.int32).numpy()
        return out

    def _bin(self, values: torch.Tensor) -> torch.Tensor:
        """Return the mean of every group along the last axis."""
        channels = values.shape[-1]
        full = channels - channels % self.bin_size
        means = values[..., :full].unflatten(-1, (-1, self.bin_size)).mean(dim=-1)
        if full == channels:
            return means
        return torch.cat([means, values[..., full:].mean(dim=-1, keepdim=True)], dim=-1)
