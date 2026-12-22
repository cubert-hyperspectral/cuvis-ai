"""The rows a statistical fit works on, gathered from its input stream.

:func:`collect_frames` gives one row per frame, its mean spectrum. :func:`collect_pixels` gives
one row per pixel: all of them, or a seeded draw whose memory does not grow with the stream. Both
return spectra, target and fold row by row, in stream order, on the device of the batches.

A batch may carry ``fit_mask`` [B, H, W]: only its pixels above 0 enter the fit. Values outside it
are not looked at, so dead pixels there do no harm. A stream that gives no fit raises an error
that names the node and the port.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch
from cuvis_ai_schemas.execution import InputStream
from torch import Tensor

from cuvis_ai.node.losses import void_mask
from cuvis_ai_core.node import Node


@dataclass(frozen=True)
class FitSamples:
    """The rows of a fit: row ``i`` of every tensor belongs to the same frame or pixel.

    Attributes
    ----------
    blocks : tuple[Tensor, ...]
        One ``[N, C_k]`` matrix per block of the cube port.
    target : Tensor | None
        ``[N]`` or ``[N, T]``; ``None`` when the fit asked for no target.
    fold : Tensor | None
        ``[N]``; ``None`` when the fit asked for no fold.
    """

    blocks: tuple[Tensor, ...]
    target: Tensor | None
    fold: Tensor | None

    @property
    def x(self) -> Tensor:
        """The ``[N, C]`` matrix of a fit with one block."""
        if len(self.blocks) != 1:
            raise ValueError(f"the fit has {len(self.blocks)} blocks and no single matrix x")
        return self.blocks[0]


def _read(node: Node, batch: dict[str, Any], port: str) -> Any:
    """Return what ``batch`` holds for ``port``, or raise."""
    value = batch.get(port)
    if value is None:
        raise RuntimeError(f"{node.name}: the fit needs port '{port}' in every batch")
    return value


def _batches(
    node: Node, stream: InputStream, port: str
) -> Iterator[tuple[dict[str, Any], list[Tensor]]]:
    """Yield every batch with the cubes of ``port``, one or a variadic port's list.

    The cubes of a batch share their pixels, and every batch brings the same channels.
    """
    expected: list[int] = []
    for batch in stream:
        value = _read(node, batch, port)
        blocks = [value] if isinstance(value, Tensor) else list(value)
        pixels = blocks[0].shape[:3]
        for index, block in enumerate(blocks):
            if block.shape[:3] != pixels:
                raise RuntimeError(
                    f"{node.name}: '{port}[{index}]' has the frames {tuple(block.shape[:3])}, "
                    f"but '{port}[0]' has {tuple(pixels)}"
                )
        channels = [block.shape[3] for block in blocks]
        expected = expected or channels
        if channels != expected:
            raise RuntimeError(
                f"{node.name}: the channels of port '{port}' change from {expected} to "
                f"{channels} within the fit"
            )
        yield batch, blocks


def _read_labels(
    node: Node, batch: dict[str, Any], port: str, pixels: torch.Size, *, per_frame: bool = True
) -> Tensor:
    """Return ``port`` with one entry per pixel [B, H, W], or per frame where that is allowed."""
    value = _read(node, batch, port)
    of_frames = per_frame and value.ndim < 3 and value.shape[:1] == pixels[:1]
    if value.shape != pixels and not of_frames:
        raise RuntimeError(
            f"{node.name}: port '{port}' has the shape {tuple(value.shape)}, which does not fit "
            f"the frames {tuple(pixels)}"
        )
    return value


def _in_fit(node: Node, batch: dict[str, Any], cube: Tensor) -> Tensor:
    """Return the pixels of ``cube`` that enter the fit, as a bool mask [B, H, W]."""
    if batch.get("fit_mask") is None:
        return torch.ones(cube.shape[:3], dtype=torch.bool, device=cube.device)
    return _read_labels(node, batch, "fit_mask", cube.shape[:3], per_frame=False) > 0


def _require_finite(node: Node, samples: FitSamples, cube: str, target: str | None) -> None:
    """Raise when a spectrum or a target of the fit holds NaN or infinity."""
    single = len(samples.blocks) == 1
    rows = {cube if single else f"{cube}[{i}]": block for i, block in enumerate(samples.blocks)}
    if target is not None and samples.target is not None:
        rows[target] = samples.target
    for port, values in rows.items():
        if not torch.isfinite(values).all():
            raise RuntimeError(
                f"{node.name}: '{port}' holds a value that is not finite in the rows of the fit"
            )


@torch.no_grad()
def collect_frames(
    node: Node,
    stream: InputStream,
    *,
    cube: str = "cube",
    target: str | None = None,
    fold: str | None = None,
) -> FitSamples:
    """Gather the mean spectrum of every frame.

    Parameters
    ----------
    node : Node
        The node that is fitted; errors name it.
    stream : InputStream
        Batches by port name. ``fit_mask`` is used when a batch has it.
    cube : str, optional
        Port with a cube ``[B, H, W, C]``, or a variadic port with a list of them.
    target, fold : str | None, optional
        Ports with one entry per frame. ``None`` does not read the port.

    Returns
    -------
    FitSamples
        Blocks in float64, target and fold as the port gives them.
    """
    means: list[list[Tensor]] = []
    targets: list[Tensor] = []
    folds: list[Tensor] = []
    for batch, blocks in _batches(node, stream, cube):
        pixels = blocks[0].shape[:3]
        # copies, because a loader may refill its tensors for the next batch
        if target is not None:
            targets.append(_read_labels(node, batch, target, pixels).clone())
        if fold is not None:
            folds.append(_read_labels(node, batch, fold, pixels).clone())
        for index, inside in enumerate(_in_fit(node, batch, blocks[0])):
            if not inside.any():
                raise RuntimeError(
                    f"{node.name}: 'fit_mask' leaves no pixel of frame {len(means)} of the fit "
                    "(counted from 0)"
                )
            # one frame at a time, so only one is held in float64
            means.append(
                [block[index][inside].mean(dim=0, dtype=torch.float64) for block in blocks]
            )
    if not means:
        raise RuntimeError(f"{node.name}: the fit received no frame")
    samples = FitSamples(
        tuple(torch.stack(rows) for rows in zip(*means, strict=True)),
        torch.cat(targets) if targets else None,
        torch.cat(folds) if folds else None,
    )
    _require_finite(node, samples, cube, target)
    return samples


class _Draw:
    """A uniform draw without replacement of up to ``cap`` rows per group; 0 takes every row.

    Every offered row gets a random key, in stream order, and the rows with the smallest keys of
    their group stay. That is a uniform draw at every point of the stream, so no batch has to be
    kept for a later one, and the way the stream is cut into batches does not change it.

    The keys and all that is derived from them stay on the CPU: the same rows are drawn on every
    device, also on one without float64 (Apple MPS). Only the drawn rows are on that of the batches.
    """

    def __init__(self, cap: int, n_groups: int, seed: int) -> None:
        self._cap = cap
        # "cpu" is spelled out, because a caller can make another device the default.
        self._generator = torch.Generator("cpu").manual_seed(seed)
        self._keys = torch.zeros(0, dtype=torch.float64, device="cpu")
        self._groups = torch.zeros(0, dtype=torch.int64, device="cpu")
        # The key a row has to stay below: the largest kept one, once its group is full.
        self._limits = torch.full((n_groups,), torch.inf, dtype=torch.float64, device="cpu")
        self._parts: list[list[Tensor]] = []

    def offer(self, groups: Tensor, columns: list[tuple[Tensor, Tensor]]) -> None:
        """Offer a row per entry of ``groups``, a CPU tensor with the group of each.

        Row ``i`` of a column ``(values, index)`` is ``values[index[i]]``.
        """
        if self._cap == 0:
            self._parts.append([values[index] for values, index in columns])
            return
        held = self._keys.numel()
        keys = torch.rand(
            groups.numel(), dtype=torch.float64, generator=self._generator, device="cpu"
        )
        near = (keys < self._limits[groups]).nonzero().squeeze(1)
        if near.numel() == 0:
            return
        keys = torch.cat([self._keys, keys[near]])
        groups = torch.cat([self._groups, groups[near]])

        # Sorted by group and, within a group, by key: the rank is the place in the group.
        order = torch.argsort(keys)
        order = order[torch.argsort(groups[order], stable=True)]
        by_group = groups[order]
        rank = torch.arange(order.numel(), device="cpu") - torch.searchsorted(by_group, by_group)
        last = order[rank == self._cap - 1]
        self._limits[groups[last]] = keys[last]
        keep = order[rank < self._cap].sort().values  # back in stream order

        self._keys, self._groups = keys[keep], groups[keep]
        device = columns[0][1].device
        old = keep[keep < held].to(device)
        new = near[keep[keep >= held] - held].to(device)
        rows = [values[index[new]] for values, index in columns]
        if self._parts:
            rows = [
                torch.cat([kept[old], added])
                for kept, added in zip(self._parts[0], rows, strict=True)
            ]
        self._parts = [rows]

    def rows(self) -> list[Tensor]:
        """Return the drawn rows, one tensor per column; an empty list when none was offered."""
        return [torch.cat(column) for column in zip(*self._parts, strict=True)]


@torch.no_grad()
def collect_pixels(
    node: Node,
    stream: InputStream,
    *,
    max_samples: int,
    seed: int,
    cube: str = "cube",
    target: str | None = None,
    fold: str | None = None,
    n_classes: int | None = None,
    balanced: bool = False,
    ignore_index: int | None = None,
) -> FitSamples:
    """Gather pixels, all of them or a seeded draw, with the target and the fold of each.

    Of the batches it has read, a draw keeps at most ``max_samples`` rows. It is uniform and without
    replacement; the same seed gives the same pixels for the same frames, in batches of any size
    and on any device. Only the drawn rows are checked for NaN and infinity: no other pixel enters
    the fit.

    Parameters
    ----------
    node : Node
        The node that is fitted; errors name it.
    stream : InputStream
        Batches by port name. ``fit_mask`` is used when a batch has it.
    max_samples : int
        Largest number of rows; ``0`` takes every pixel.
    seed : int
        Seed of the draw.
    cube : str, optional
        Port with a cube ``[B, H, W, C]``, or a variadic port with a list of them.
    target, fold : str | None, optional
        Ports with one entry per pixel (``[B, H, W]``) or per frame, whose entry then repeats for
        each of its pixels. ``None`` does not read the port.
    n_classes : int | None, optional
        Says that ``target`` holds class ids, which have to lie in ``0`` to ``n_classes - 1``.
        Needs ``target``.
    balanced : bool, optional
        Draw up to ``max_samples // n_classes`` rows of every class. A class with fewer rows gives
        all it has, one without rows none. Needs ``n_classes``.
    ignore_index : int | None, optional
        Void label: pixels, or whole frames, with this class id stay out of the fit. Needs
        ``n_classes``.

    Returns
    -------
    FitSamples
        Blocks in float32, class ids in int64, other targets and the fold as the port gives them.
    """
    for_classes = balanced or ignore_index is not None
    if (for_classes and n_classes is None) or (n_classes is not None and target is None):
        raise ValueError(
            f"{node.name}: balanced and ignore_index need n_classes, and n_classes needs a target"
        )
    n_groups = n_classes if balanced and n_classes is not None else 1
    if max_samples != 0 and max_samples < n_groups:
        raise ValueError(
            f"{node.name}: max_samples has to be 0 or at least {n_groups}, one row per class of a "
            f"balanced draw; got {max_samples}"
        )
    draw = _Draw(max_samples // n_groups, n_groups, seed)
    label_ports = [port for port in (target, fold) if port is not None]
    n_blocks = 0
    for batch, blocks in _batches(node, stream, cube):
        n_blocks = len(blocks)
        shape = blocks[0].shape[:3]
        labels = [_read_labels(node, batch, port, shape) for port in label_ports]
        pixels = _in_fit(node, batch, blocks[0]).flatten().nonzero().squeeze(1)
        classes = None
        if n_classes is not None:
            values, index = _by_pixel(labels[0], pixels, shape)
            classes = values[index].long()
            name = f"{node.name}: port '{target}'"
            valid = ~void_mask(name, classes, ignore_index, num_classes=n_classes)
            pixels, classes = pixels[valid], classes[valid]
        if balanced and classes is not None:
            groups = classes.cpu()
        else:
            groups = torch.zeros(pixels.numel(), dtype=torch.int64, device="cpu")
        draw.offer(groups, [_by_pixel(values, pixels, shape) for values in (*blocks, *labels)])

    rows = draw.rows()
    if not rows or rows[0].shape[0] == 0:
        raise RuntimeError(f"{node.name}: no pixel of port '{cube}' entered the fit")
    drawn = dict(zip(label_ports, rows[n_blocks:], strict=True))
    if n_classes is not None:
        drawn[target] = drawn[target].long()
    samples = FitSamples(
        tuple(block.to(torch.float32) for block in rows[:n_blocks]),
        drawn.get(target),
        drawn.get(fold),
    )
    _require_finite(node, samples, cube, target)
    return samples


def _by_pixel(values: Tensor, pixels: Tensor, shape: torch.Size) -> tuple[Tensor, Tensor]:
    """Return ``(rows, index)`` with ``rows[index[i]]`` the entry of the flat pixel ``pixels[i]``."""
    if values.ndim >= 3:
        return values.flatten(0, 2), pixels
    return values, pixels // (shape[1] * shape[2])
