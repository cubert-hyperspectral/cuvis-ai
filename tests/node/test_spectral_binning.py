"""SpectralBinning: means of adjacent channels, wavelengths alike, short last group kept."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cuvis_ai.node.pretreatments import SpectralBinning

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("channels", "bin_size"),
    [(12, 2), (12, 3), (13, 2), (14, 4), (5, 5), (3, 8), (6, 1)],
)
def test_every_group_is_its_mean(channels, bin_size) -> None:
    cube = torch.rand(2, 3, 4, channels)

    binned = SpectralBinning(bin_size=bin_size).forward(cube)

    groups = [cube[..., i : i + bin_size].mean(dim=-1) for i in range(0, channels, bin_size)]
    assert set(binned) == {"cube"}
    torch.testing.assert_close(binned["cube"], torch.stack(groups, dim=-1))


def test_wavelengths_become_the_mean_of_their_group() -> None:
    """In whole nanometers, as the data modules deliver them; the last group is one channel."""
    wavelengths = np.array([450, 454, 458, 463, 800], dtype=np.int32)

    out = SpectralBinning(bin_size=2).forward(torch.rand(1, 1, 1, 5), wavelengths=wavelengths)

    assert out["cube"].shape[-1] == 3
    assert out["wavelengths"].dtype == np.int32
    assert out["wavelengths"].tolist() == [452, 460, 800]


@pytest.mark.parametrize("count", [3, 5, 8])
def test_wavelengths_of_another_cube_are_refused(count) -> None:
    """A channel selection in front, with the wavelengths of the full cube wired past it."""
    node = SpectralBinning(bin_size=2, name="bin")

    with pytest.raises(ValueError, match=rf"bin: .*{count} wavelengths.*4 channels"):
        node.forward(torch.rand(1, 1, 1, 4), wavelengths=np.arange(count, dtype=np.int32))


def test_the_default_bins_pairs() -> None:
    assert SpectralBinning().forward(torch.rand(1, 1, 1, 10))["cube"].shape[-1] == 5


@pytest.mark.parametrize("bin_size", [0, -2, 1.5, True, "two"])
def test_a_bin_size_that_is_no_count_is_refused(bin_size) -> None:
    with pytest.raises(ValueError, match="bin_size"):
        SpectralBinning(bin_size=bin_size)


def test_it_traces_with_a_short_last_group() -> None:
    node = SpectralBinning(bin_size=3).eval()
    program = torch.export.export(node, (), {"cube": torch.rand(1, 2, 2, 8)})

    other = torch.rand(1, 2, 2, 8)
    torch.testing.assert_close(program.module()(cube=other), node.forward(other))
