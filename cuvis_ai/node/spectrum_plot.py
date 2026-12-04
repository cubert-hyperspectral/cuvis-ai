"""Per-frame spectrum-plot renderer for video export.

Renders a two-line matplotlib plot (reference vs tracked) to an RGB frame
suitable for piping into ``ToVideoNode``.  Used by the SPAM invisible-ink
pipeline to produce a secondary signature video alongside the main overlay.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np
import torch
from cuvis_ai_schemas.enums import NodeCategory, NodeTag
from cuvis_ai_schemas.pipeline import PortSpec

from cuvis_ai.utils.vis_helpers import fig_to_array
from cuvis_ai_core.node import Node

# Below this a label of 10 points has less than half a pixel and matplotlib cannot set
# its font: the render fails on the first frame.
_MIN_DPI = 4


def _require_colors(**colors: str) -> None:
    """Raise for a colour matplotlib does not know; it would refuse it on the first frame."""
    from matplotlib.colors import is_color_like

    for name, color in colors.items():
        if not is_color_like(color):
            raise ValueError(f"{name} is no colour matplotlib knows: {color!r}")


def _new_figure(width_px: int, height_px: int, dpi: int, bg_color: str) -> tuple[Any, Any]:
    """A figure and axes of the given pixel size with the background colour applied."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)
    return fig, ax


def _style_axes(ax: Any, fg_color: str, tick_labelsize: int) -> None:
    """Colour the spines and ticks and draw the faint grid."""
    for spine in ax.spines.values():
        spine.set_color(fg_color)
    ax.tick_params(colors=fg_color, labelsize=tick_labelsize)
    ax.grid(True, color=fg_color, alpha=0.15, linewidth=0.6)


def _render_to_frame(fig: Any, dpi: int, width_px: int, height_px: int) -> np.ndarray:
    """Render the figure (closing it) at exactly ``height_px`` x ``width_px``.

    The resize keeps the frame size deterministic regardless of ``bbox_inches="tight"``
    cropping, so a video assembled from the frames has one dimension throughout.
    """
    fig.tight_layout()
    arr = fig_to_array(fig, dpi=dpi)  # closes the figure
    if arr.shape[:2] != (height_px, width_px):
        arr = cv2.resize(arr, (width_px, height_px), interpolation=cv2.INTER_AREA)
    return arr


class SpectrumPlotNode(Node):
    """Render a per-frame line plot of tracked vs reference spectrum.

    The tracked line is plotted against ``wavelengths`` (typically the full
    cube grid), while the reference line is plotted against
    ``reference_wavelengths`` (typically the narrower bandpass subset where
    the SAM reference is defined).  Both are drawn on a single axes with a
    fixed x-range so the axis does not re-scale from frame to frame.

    Output shape is fixed to ``(plot_height, plot_width)`` so downstream
    ``ToVideoNode`` gets consistent frame dimensions.

    Parameters
    ----------
    wavelengths : np.ndarray
        Full wavelength grid in nm, shape ``[C_full]``.  Used as the x-axis
        for the tracked line.
    reference_wavelengths : np.ndarray
        Wavelength grid for the reference line in nm, shape ``[C_ref]``.
    plot_width, plot_height : int
        Pixel dimensions of the rendered frame.  Default 960 x 720.
    dpi : int
        Figure dpi, 4 or more.  Default 150.
    xlabel, ylabel : str
        Axis labels.
    tracked_label, reference_label : str
        Legend labels.
    tracked_color, reference_color : str
        Matplotlib colour specs for the two lines.
    bg_color, fg_color : str
        Background / foreground colours.
    y_fixed_range : tuple[float, float] | None
        If set, fixes the y-axis range.  Otherwise auto-scales per-frame on the
        union of tracked+reference values, with a small headroom.
    y_num_ticks : int
        When ``y_fixed_range`` is set, draw exactly this many evenly-spaced
        y-axis ticks spanning ``(y_min, y_max]``.  Default ``12``.
    tracked_hold_frames : int
        When ``valid=0`` for a frame, keep drawing the most recent tracked
        spectrum for up to this many frames before falling back to
        reference-only.  Smooths out brief dropouts.  ``0`` disables the
        hold.  Default ``15``.
    """

    _category = NodeCategory.VISUALIZER
    _tags = frozenset({NodeTag.HYPERSPECTRAL})

    INPUT_SPECS = {
        "tracked_spectrum": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1),
            description="Per-frame masked mean spectrum [B, C_full].",
        ),
        "reference_spectrum": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Reference spectrum (any leading shape, last dim is C_ref).",
        ),
        "valid": PortSpec(
            dtype=torch.int32,
            shape=(-1,),
            description="Per-frame tracked validity [B]; 0 suppresses the tracked line.",
            optional=True,
        ),
        "frame_id": PortSpec(
            dtype=torch.int64,
            shape=(-1,),
            description="Per-frame index [B] rendered in plot title.",
            optional=True,
        ),
    }

    OUTPUT_SPECS = {
        "rgb_image": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 3),
            description="Rendered plot frames [B, plot_height, plot_width, 3] in [0, 1].",
        ),
    }

    # plot_width/plot_height: enforced by `if plot_width < 32 or plot_height < 32: raise
    # ValueError(...)` below.
    # dpi: enforced by `if dpi < _MIN_DPI: raise ValueError(...)` below.
    # y_num_ticks/tracked_hold_frames: enforced by `if y_num_ticks < 2: raise
    # ValueError(...)` and `if tracked_hold_frames < 0: raise ValueError(...)` below.
    HPARAM_SPECS = {
        "plot_width": {"min": 32},
        "plot_height": {"min": 32},
        "dpi": {"min": _MIN_DPI},
        "y_num_ticks": {"min": 2},
        "tracked_hold_frames": {"min": 0},
    }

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

    def _render_frame(
        self,
        tracked: np.ndarray,
        reference: np.ndarray,
        tracked_valid: bool,
        frame_id: int | None,
    ) -> np.ndarray:
        """Render one figure and return the resulting [H, W, 3] uint8 array."""
        fig, ax = _new_figure(self.plot_width, self.plot_height, self.dpi, self.bg_color)

        ax.plot(
            self._ref_wavelengths,
            reference,
            color=self.reference_color,
            linewidth=2.0,
            marker="o",
            markersize=3,
            label=self.reference_label,
        )
        if tracked_valid:
            ax.plot(
                self._wavelengths,
                tracked,
                color=self.tracked_color,
                linewidth=2.0,
                marker="o",
                markersize=3,
                label=self.tracked_label,
            )

        ax.set_xlabel(self.xlabel, color=self.fg_color, fontsize=12)
        ax.set_ylabel(self.ylabel, color=self.fg_color, fontsize=12)
        ax.set_xlim(float(self._wavelengths.min()), float(self._wavelengths.max()))

        if self.y_fixed_range is not None:
            ax.set_ylim(self.y_fixed_range)
            y0, y1 = self.y_fixed_range
            ax.set_yticks(np.linspace(y0, y1, self.y_num_ticks + 1)[1:])
        else:
            series = [reference]
            if tracked_valid:
                series.append(tracked)
            y_max = max(float(np.nanmax(s)) for s in series if s.size > 0)
            y_min = min(float(np.nanmin(s)) for s in series if s.size > 0)
            span = max(y_max - y_min, 1e-6)
            ax.set_ylim(y_min - 0.05 * span, y_max + 0.10 * span)

        _style_axes(ax, self.fg_color, 10)
        if self.tracked_label or self.reference_label:
            legend = ax.legend(
                loc="upper left",
                facecolor=self.bg_color,
                edgecolor=self.fg_color,
                labelcolor=self.fg_color,
                fontsize=11,
            )
            legend.get_frame().set_alpha(0.8)

        if frame_id is not None:
            ax.set_title(f"frame {int(frame_id)}", color=self.fg_color, fontsize=11, loc="right")

        return _render_to_frame(fig, self.dpi, self.plot_width, self.plot_height)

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


class SpectraPlot(Node):
    """Render a multi-series line plot of per-class mean spectra into an RGB frame.

    A multi-series sibling of :class:`SpectrumPlotNode`: instead of a tracked-vs-reference pair, it
    draws one line per row of ``signatures`` (e.g. the per-object mean spectra from
    :class:`~cuvis_ai.node.spectral_extractor.SpectralSignatureExtractor`), coloured by ``palette``.
    The plot is rendered to a fixed-size RGB frame so it drops into the graph like any other image
    output (stitch several with ``ImageConcatenator``).

    Parameters
    ----------
    palette : list[tuple[int, ...]] | None
        Per-row line colours in 0-255, RGB or RGBA (the alpha sets the line's opacity), indexed
        by row id and wrapped modulo its length. An RGB palette can be shared with a
        ``LegendStrip`` / ``ClassMapToRGB`` so colours agree; those two take RGB class colours.
        ``None`` uses a Tableau-20 palette.
    title, xlabel, ylabel : str
        Axis title and labels.
    plot_width, plot_height : int
        Pixel dimensions of the rendered frame (default 720 x 540).
    dpi : int
        Figure dpi, 4 or more (default 150).
    linewidth : float
        Line width for each spectrum (default 1.0).
    bg_color, fg_color : str
        Background / foreground (axis, text) colours.
    """

    _category = NodeCategory.VISUALIZER
    _tags = frozenset({NodeTag.HYPERSPECTRAL, NodeTag.RGB})

    INPUT_SPECS = {
        "signatures": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1),
            description="Per-class mean spectra [B, N, C]; one line is drawn per row.",
        ),
        "wavelengths": PortSpec(
            dtype=np.int32,
            shape=(-1,),
            description="Wavelength grid [C] in nm (x-axis).",
        ),
        "valid": PortSpec(
            dtype=torch.bool,
            shape=(-1, -1),
            description="Optional per-row validity [B, N]; False rows are skipped.",
            optional=True,
        ),
    }
    OUTPUT_SPECS = {
        "rgb_image": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, 3),
            description="Rendered plot frames [B, plot_height, plot_width, 3] in [0, 1].",
        ),
    }

    # plot_width/plot_height: enforced by `if plot_width < 32 or plot_height < 32: raise
    # ValueError(...)` below.
    # dpi: enforced by `if dpi < _MIN_DPI: raise ValueError(...)` below.
    HPARAM_SPECS = {
        "plot_width": {"min": 32},
        "plot_height": {"min": 32},
        "dpi": {"min": _MIN_DPI},
    }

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
        self._palette = [tuple(int(c) for c in rgb) for rgb in colors]
        # Each entry is divided by 255 into a matplotlib colour, which may carry an alpha.
        if any(len(rgb) not in (3, 4) or min(rgb) < 0 or max(rgb) > 255 for rgb in self._palette):
            raise ValueError(
                "palette entries must be (r, g, b) or (r, g, b, a) with values from 0 to 255"
            )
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

    def _render(self, spectra: np.ndarray, wl: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Render the [N, C] spectra as N coloured lines; return an [H, W, 3] uint8 array."""
        fig, ax = _new_figure(self.plot_width, self.plot_height, self.dpi, self.bg_color)
        for k in range(spectra.shape[0]):
            if not bool(valid[k]):
                continue
            color = tuple(c / 255.0 for c in self._palette[k % len(self._palette)])
            ax.plot(wl, spectra[k], color=color, linewidth=self.linewidth)
        ax.set_xlabel(self.xlabel, color=self.fg_color, fontsize=11)
        ax.set_ylabel(self.ylabel, color=self.fg_color, fontsize=11)
        if self.title:
            ax.set_title(self.title, color=self.fg_color, fontsize=12)
        if wl.size:
            ax.set_xlim(float(wl.min()), float(wl.max()))
        _style_axes(ax, self.fg_color, 9)
        return _render_to_frame(fig, self.dpi, self.plot_width, self.plot_height)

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
