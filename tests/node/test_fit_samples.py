"""The rows a fit gathers from its stream: one per frame, or a seeded draw of pixels."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from cuvis_ai.node._fit_samples import collect_frames, collect_pixels

pytestmark = pytest.mark.unit

NODE = SimpleNamespace(name="model")
NAN = float("nan")


def _numbered(frames: int, height: int = 4, width: int = 5, channels: int = 3) -> torch.Tensor:
    """A cube whose channel 0 is the number of the pixel in the stream."""
    count = frames * height * width
    ids = torch.arange(count, dtype=torch.float32)
    return torch.stack([ids + 1000 * c for c in range(channels)], dim=1).reshape(
        frames, height, width, channels
    )


def _cut(data: dict[str, torch.Tensor], *sizes: int) -> list[dict[str, torch.Tensor]]:
    """The same frames as batches of the given sizes."""
    parts = {name: value.split(sizes) for name, value in data.items()}
    return [{name: part[i] for name, part in parts.items()} for i in range(len(sizes))]


def _ids(samples) -> torch.Tensor:
    return samples.blocks[0][:, 0].long()


class _LargestTensor(TorchDispatchMode):
    """Records the number of elements of the largest tensor any operation returns."""

    elements = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor):
            self.elements = max(self.elements, out.numel())
        return out


class _Float64Devices(TorchDispatchMode):
    """Records the devices on which an operation returns a float64 tensor."""

    def __init__(self) -> None:
        super().__init__()
        self.devices: set[str] = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor) and out.dtype == torch.float64:
            self.devices.add(out.device.type)
        return out


# ----- one row per frame ----------------------------------------------------------------------


def test_a_frame_gives_the_mean_spectrum_of_its_fit_mask() -> None:
    cube = torch.rand(2, 4, 5, 3)
    mask = torch.zeros(2, 4, 5, dtype=torch.int32)
    mask[0, 1:3, 2:] = 1
    mask[1, 0, 0] = 7
    cube[0, 0, 0] = NAN  # outside the mask, as dead pixels often are

    x = collect_frames(NODE, iter([{"cube": cube, "fit_mask": mask}])).x

    assert x.dtype == torch.float64
    torch.testing.assert_close(x[0], cube[0, 1:3, 2:].double().mean(dim=(0, 1)))
    torch.testing.assert_close(x[1], cube[1, 0, 0].double())


def test_frames_come_back_in_stream_order_with_their_target_and_fold() -> None:
    data = {
        "cube": _numbered(5),
        "target": torch.arange(10, dtype=torch.float32).reshape(5, 2),
        "fold": torch.tensor([2, 0, 1, 0, 2], dtype=torch.int32),
    }

    whole = collect_frames(NODE, iter(_cut(data, 5)), target="target", fold="fold")
    cut = collect_frames(NODE, iter(_cut(data, 1, 3, 1)), target="target", fold="fold")

    torch.testing.assert_close(whole.x, data["cube"].double().mean(dim=(1, 2)))
    assert torch.equal(whole.target, data["target"])
    assert torch.equal(whole.fold, data["fold"])
    assert torch.equal(cut.x, whole.x)
    assert torch.equal(cut.target, whole.target)
    assert torch.equal(cut.fold, whole.fold)


def test_frames_of_different_size_share_a_fit() -> None:
    small, large = torch.rand(1, 2, 2, 3), torch.rand(2, 6, 5, 3)

    x = collect_frames(NODE, iter([{"cube": small}, {"cube": large}])).x

    expected = torch.cat([small.double().mean(dim=(1, 2)), large.double().mean(dim=(1, 2))])
    torch.testing.assert_close(x, expected)


def test_a_variadic_port_gives_one_matrix_per_block() -> None:
    blocks = [torch.rand(3, 4, 5, 2), torch.rand(3, 4, 5, 6)]

    samples = collect_frames(NODE, iter([{"cubes": blocks}]), cube="cubes")

    assert [tuple(block.shape) for block in samples.blocks] == [(3, 2), (3, 6)]
    torch.testing.assert_close(samples.blocks[1], blocks[1].double().mean(dim=(1, 2)))
    with pytest.raises(ValueError, match="2 blocks"):
        _ = samples.x


def _frame_batch(**changes: object) -> dict[str, object]:
    batch: dict[str, object] = {
        "cube": torch.rand(2, 4, 5, 3),
        "target": torch.rand(2, 1),
        "fold": torch.tensor([0, 1], dtype=torch.int32),
    }
    return {name: value for name, value in {**batch, **changes}.items() if value is not None}


def _with_nan(*shape: int) -> torch.Tensor:
    value = torch.rand(*shape)
    value.view(-1)[-1] = NAN
    return value


BAD_FRAMES = [
    ([], "no frame"),
    ([_frame_batch(cube=None)], "'cube'"),
    ([_frame_batch(), _frame_batch(target=None)], "'target'"),
    ([_frame_batch(fold=None)], "'fold'"),
    ([_frame_batch(cube=_with_nan(2, 4, 5, 3))], "'cube'.*not finite"),
    ([_frame_batch(target=_with_nan(2, 1))], "'target'.*not finite"),
    # the second batch holds the frames 2 and 3 of the stream
    (
        [_frame_batch(), _frame_batch(fit_mask=torch.tensor([1, 0]).view(2, 1, 1).expand(2, 4, 5))],
        "'fit_mask'.*frame 3",
    ),
    ([_frame_batch(fit_mask=torch.ones(2, 5, 4))], r"'fit_mask'.*\(2, 5, 4\).*\(2, 4, 5\)"),
    ([_frame_batch(fit_mask=torch.ones(2))], r"'fit_mask'.*\(2,\).*\(2, 4, 5\)"),
    ([_frame_batch(target=torch.rand(3, 1))], r"'target'.*3.*2"),
    ([_frame_batch(fold=torch.zeros(1))], r"'fold'.*1.*2"),
    (
        [_frame_batch(cube=[torch.rand(2, 4, 5, 3), torch.rand(2, 4, 4, 3)])],
        r"'cube\[1\]'.*\(2, 4, 4\).*\(2, 4, 5\)",
    ),
    ([_frame_batch(cube=[torch.rand(2, 4, 5, 3), _with_nan(2, 4, 5, 6)])], r"'cube\[1\]'.*finite"),
]


@pytest.mark.parametrize(("batches", "message"), BAD_FRAMES, ids=[case[1] for case in BAD_FRAMES])
def test_frames_that_give_no_fit_name_the_node_and_the_port(batches, message) -> None:
    with pytest.raises(RuntimeError, match=f"^model: .*{message}"):
        collect_frames(NODE, iter(batches), target="target", fold="fold")


def test_a_port_the_fit_does_not_ask_for_is_not_read() -> None:
    batch = _frame_batch(target=_with_nan(2, 1), fold=torch.zeros(9))

    for collect in (collect_frames, _collect_all):
        samples = collect(NODE, iter([batch]))
        assert samples.target is None
        assert samples.fold is None


# ----- a draw of pixels -----------------------------------------------------------------------


def _collect_all(node, stream, **kwargs):
    return collect_pixels(node, stream, max_samples=0, seed=0, **kwargs)


def _labeled(frames: int = 6, channels: int = 3) -> dict[str, torch.Tensor]:
    """Numbered frames with a class per pixel, a value per frame and a fold per frame."""
    cube = _numbered(frames, channels=channels)
    return {
        "cube": cube,
        "class_of_pixel": (cube[..., 0] % 4).to(torch.int32),
        "value_of_frame": torch.arange(2 * frames, dtype=torch.float32).reshape(frames, 2),
        "class_of_frame": torch.arange(frames) % 4,
        "fold": torch.arange(frames, dtype=torch.int32),
    }


def test_without_a_cap_every_pixel_of_the_fit_mask_comes_back_in_stream_order() -> None:
    data = _labeled()
    data["fit_mask"] = (data["cube"][..., 0] % 3 == 0).to(torch.int32)
    data["fit_mask"][2] = 0  # a frame without foreground gives no rows and is no error

    samples = _collect_all(NODE, iter(_cut(data, 1, 2, 3)))

    expected = [i for i in range(120) if i % 3 == 0 and i // 20 != 2]
    assert _ids(samples).tolist() == expected
    assert samples.x.dtype == torch.float32


@pytest.mark.parametrize("max_samples", [0, 30])
def test_blocks_target_and_fold_belong_to_the_same_pixel(max_samples: int) -> None:
    data = _labeled()
    batches = _cut(data, 1, 2, 3)
    for batch in batches:
        batch["blocks"] = [batch["cube"], torch.cat([batch["cube"], batch["cube"]], dim=-1)]
    draw = {"cube": "blocks", "fold": "fold", "max_samples": max_samples, "seed": 3}

    of_pixel = collect_pixels(NODE, iter(batches), target="class_of_pixel", n_classes=4, **draw)
    of_frame = collect_pixels(NODE, iter(batches), target="value_of_frame", **draw)

    ids = _ids(of_pixel)
    assert ids.numel() == (max_samples or 120)
    assert torch.equal(of_pixel.blocks[1][:, 3].long(), ids)
    assert torch.equal(of_pixel.target, ids % 4)
    assert torch.equal(of_pixel.fold.long(), ids // 20)
    # the target is no part of the draw: the same pixels, now with the values of their frame
    assert torch.equal(_ids(of_frame), ids)
    assert torch.equal(of_frame.target, data["value_of_frame"][ids // 20])


@pytest.mark.parametrize("balanced", [False, True])
def test_the_draw_does_not_depend_on_the_batches(balanced: bool) -> None:
    data = _labeled(frames=12)
    draw = {"target": "class_of_pixel", "n_classes": 4, "max_samples": 40, "seed": 5}

    drawn = [
        _ids(collect_pixels(NODE, iter(_cut(data, *sizes)), balanced=balanced, **draw)).tolist()
        for sizes in ([12], [1] * 12, [5, 1, 6])
    ]

    assert drawn[0] == drawn[1] == drawn[2]
    assert drawn[0] == sorted(set(drawn[0])), "drawn twice, or not in stream order"
    assert len(drawn[0]) == 40


def test_the_seed_decides_the_draw() -> None:
    def draw(seed: int) -> list[int]:
        return _ids(
            collect_pixels(NODE, iter([{"cube": _numbered(6)}]), max_samples=20, seed=seed)
        ).tolist()

    assert draw(1) == draw(1)
    assert draw(1) != draw(2)


def test_every_pixel_is_drawn_equally_often() -> None:
    batches = _cut({"cube": _numbered(4, 2, 5)}, 1, 1, 2)  # 40 pixels
    draws, budget = 1500, 10
    counts = torch.zeros(40)
    for seed in range(draws):
        counts[_ids(collect_pixels(NODE, iter(batches), max_samples=budget, seed=seed))] += 1

    expected = draws * budget / 40
    # Chi-square of 39 degrees of freedom, corrected for a draw without replacement: its mean is
    # 39, its standard deviation 8.8.
    chi_square = float(((counts - expected) ** 2).sum() / expected) / (1 - budget / 40) * 39 / 40
    assert 39 - 4 * 8.8 < chi_square < 39 + 4 * 8.8


def test_a_balanced_draw_gives_every_class_the_same_share_and_keeps_a_rare_one() -> None:
    data = {"cube": _numbered(6), "classes": torch.zeros(6, 4, 5, dtype=torch.int32)}
    data["classes"][:, :, 2:] = 1
    data["classes"][4, 1, 1] = 2
    data["classes"][5, 3, 4] = 2

    samples = collect_pixels(
        NODE,
        iter(_cut(data, 2, 1, 3)),
        target="classes",
        n_classes=4,
        balanced=True,
        max_samples=50,
        seed=0,
    )

    # a share is 50 // 4; class 2 has 2 pixels, class 3 none
    assert torch.bincount(samples.target, minlength=4).tolist() == [12, 12, 2, 0]


def test_a_balanced_draw_without_a_cap_keeps_every_row() -> None:
    samples = _collect_all(
        NODE, iter([_labeled()]), target="class_of_pixel", n_classes=4, balanced=True
    )
    assert _ids(samples).tolist() == list(range(120))


@pytest.mark.parametrize("void", [-100, 3])
def test_void_pixels_and_frames_stay_out_of_the_fit(void: int) -> None:
    data = _labeled()
    data["class_of_pixel"][data["class_of_pixel"] == 3] = void
    data["class_of_frame"][data["class_of_frame"] == 3] = void
    of_pixel, of_frame = data["cube"].clone(), data["cube"].clone()
    of_pixel[data["class_of_pixel"] == void] = NAN
    of_frame[data["class_of_frame"] == void] = NAN
    rule = {"n_classes": 4, "ignore_index": void}

    pixels = _collect_all(NODE, iter([{**data, "cube": of_pixel}]), target="class_of_pixel", **rule)
    frames = _collect_all(NODE, iter([{**data, "cube": of_frame}]), target="class_of_frame", **rule)

    assert _ids(pixels).tolist() == [i for i in range(120) if i % 4 != 3]
    assert _ids(frames).tolist() == [i for i in range(120) if (i // 20) % 4 != 3]
    assert pixels.target.dtype == frames.target.dtype == torch.int64


def test_values_outside_the_fit_mask_are_not_checked() -> None:
    data = _labeled()
    outside = data["cube"][..., 0] % 2 == 1
    data["fit_mask"] = (~outside).to(torch.int32)
    data["cube"][outside] = NAN
    data["class_of_pixel"][outside] = 99

    samples = _collect_all(NODE, iter([data]), target="class_of_pixel", n_classes=4)

    assert _ids(samples).tolist() == list(range(0, 120, 2))


BAD_PIXELS = [
    ([], {}, "no pixel"),
    ([{"cube": _numbered(1), "fit_mask": torch.zeros(1, 4, 5)}], {}, "no pixel"),
    ([{"other": _numbered(1)}], {}, "'cube'"),
    # one entry per frame: read as pixels, it would pick the first ones of the batch
    ([{"cube": _numbered(2), "fit_mask": torch.ones(2)}], {}, r"'fit_mask'.*\(2,\)"),
    ([_labeled()], {"target": "absent"}, "'absent'"),
    ([_labeled()], {"fold": "absent"}, "'absent'"),
    ([{"cube": torch.full((1, 2, 2, 3), NAN)}], {}, "'cube'.*not finite"),
    (
        [{"cube": _numbered(1), "values": torch.full((1, 1), NAN)}],
        {"target": "values"},
        "'values'.*not finite",
    ),
    (
        [{"cube": _numbered(1), "classes": torch.zeros(1, 5, 4)}],
        {"target": "classes", "n_classes": 2},
        r"'classes'.*\(1, 5, 4\).*\(1, 4, 5\)",
    ),
    (
        [_labeled()],
        {"target": "class_of_pixel", "n_classes": 3},
        "'class_of_pixel'.*0 to 3.*0 to 2",
    ),
    (
        [_labeled()],
        {"target": "class_of_frame", "n_classes": 3},
        "'class_of_frame'.*0 to 3.*0 to 2",
    ),
]


@pytest.mark.parametrize("max_samples", [0, 10])
@pytest.mark.parametrize(
    ("batches", "ports", "message"), BAD_PIXELS, ids=[case[2] for case in BAD_PIXELS]
)
def test_pixels_that_give_no_fit_name_the_node_and_the_port(
    batches, ports, message, max_samples
) -> None:
    with pytest.raises((RuntimeError, ValueError), match=f"^model: .*{message}"):
        collect_pixels(NODE, iter(batches), max_samples=max_samples, seed=0, **ports)


MIXED_CUBES = [
    ([[3], [4]], r"\[3\] to \[4\]"),
    ([[3, 2], [3]], r"\[3, 2\] to \[3\]"),
]


@pytest.mark.parametrize("max_samples", [None, 0, 10])
@pytest.mark.parametrize(("channels", "message"), MIXED_CUBES)
def test_cubes_that_change_within_the_stream_are_named(channels, message, max_samples) -> None:
    batches = [{"cubes": [torch.rand(1, 4, 5, c) for c in blocks]} for blocks in channels]

    with pytest.raises(RuntimeError, match=f"^model: .*'cubes'.*{message}"):
        if max_samples is None:
            collect_frames(NODE, iter(batches), cube="cubes")
        else:
            collect_pixels(NODE, iter(batches), cube="cubes", max_samples=max_samples, seed=0)


@pytest.mark.parametrize(
    "options",
    [
        {"target": "class_of_pixel", "balanced": True},
        {"target": "class_of_pixel", "ignore_index": 0},
        # without the check the fold would be read as the class
        {"fold": "fold", "n_classes": 6},
    ],
)
def test_options_for_classes_need_the_classes(options) -> None:
    with pytest.raises(ValueError, match="model: .*n_classes.*target"):
        _collect_all(NODE, iter([_labeled()]), **options)


def test_only_the_drawn_pixels_are_checked_for_nan() -> None:
    cube = _numbered(6)
    drawn = _ids(collect_pixels(NODE, iter([{"cube": cube}]), max_samples=20, seed=1))
    left_out = [i for i in range(120) if i not in set(drawn.tolist())]
    cube.view(-1, 3)[left_out] = NAN

    again = collect_pixels(NODE, iter([{"cube": cube}]), max_samples=20, seed=1)

    assert torch.equal(_ids(again), drawn)


@pytest.mark.parametrize(("balanced", "max_samples"), [(True, 3), (False, -1)])
def test_a_cap_below_one_row_per_group_is_refused(balanced: bool, max_samples: int) -> None:
    least = 4 if balanced else 1
    with pytest.raises(ValueError, match=f"model: max_samples .* at least {least}.*{max_samples}"):
        collect_pixels(
            NODE,
            iter([_labeled()]),
            target="class_of_pixel",
            n_classes=4,
            balanced=balanced,
            max_samples=max_samples,
            seed=0,
        )


def test_the_draw_holds_one_batch_and_its_own_rows() -> None:
    def stream():
        for _ in range(30):
            yield {"cube": torch.zeros(1, 20, 20, 8)}

    with _LargestTensor() as largest:
        samples = collect_pixels(NODE, stream(), max_samples=100, seed=0)

    assert samples.x.shape == (100, 8)
    assert largest.elements == 20 * 20 * 8  # the batch itself; the stream holds 30 of them


def test_the_rows_do_not_keep_a_batch_alive() -> None:
    cube = _numbered(2)
    samples = _collect_all(NODE, iter([{"cube": cube}]))
    cube.zero_()
    assert _ids(samples).tolist() == list(range(40))


def test_a_loader_that_refills_its_buffers_does_not_change_earlier_rows() -> None:
    cube, target = torch.zeros(1, 2, 2, 3), torch.zeros(1, 1)
    fold = torch.zeros(1, dtype=torch.int32)

    def stream():
        for number in range(3):
            for buffer in (cube, target, fold):
                buffer.fill_(number)
            yield {"cube": cube, "target": target, "fold": fold}

    for collect in (collect_frames, _collect_all):
        samples = collect(NODE, stream(), target="target", fold="fold")
        assert samples.x[:, 0].unique().tolist() == [0, 1, 2]
        assert samples.target.unique().tolist() == [0, 1, 2]
        assert samples.fold.unique().tolist() == [0, 1, 2]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("balanced", [False, True])
def test_the_draw_puts_no_float64_on_the_gpu(balanced: bool) -> None:
    """Apple MPS has no float64, so a draw that needs it there would fail; CUDA stands in."""
    data = {name: value.cuda() for name, value in _labeled().items()}

    with _Float64Devices() as float64:
        collect_pixels(
            NODE,
            iter(_cut(data, 2, 4)),
            target="class_of_pixel",
            n_classes=4,
            balanced=balanced,
            max_samples=40,
            seed=0,
        )

    assert float64.devices == {"cpu"}


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_draw_works_when_cuda_is_the_default_device() -> None:
    batch = {"cube": _numbered(6)}
    expected = collect_pixels(NODE, iter([batch]), max_samples=20, seed=1).x
    with torch.device("cuda"):
        assert torch.equal(collect_pixels(NODE, iter([batch]), max_samples=20, seed=1).x, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("balanced", [False, True])
def test_a_gpu_stream_gives_the_rows_of_the_cpu_stream_on_the_gpu(balanced: bool) -> None:
    data = _labeled(frames=12)
    data["fit_mask"] = (data["cube"][..., 0] % 5 > 0).to(torch.int32)
    draw = {
        "target": "class_of_pixel",
        "fold": "fold",
        "n_classes": 4,
        "balanced": balanced,
        "max_samples": 40,
        "seed": 5,
    }

    on_cpu = collect_pixels(NODE, iter(_cut(data, 5, 7)), **draw)
    data = {name: value.cuda() for name, value in data.items()}
    on_gpu = collect_pixels(NODE, iter(_cut(data, 5, 7)), **draw)
    frames = collect_frames(NODE, iter(_cut(data, 5, 7)), fold="fold")

    for ours, theirs in (
        (on_gpu.x, on_cpu.x),
        (on_gpu.target, on_cpu.target),
        (on_gpu.fold, on_cpu.fold),
    ):
        assert ours.device.type == "cuda"
        assert torch.equal(ours.cpu(), theirs)
    assert frames.x.device.type == frames.fold.device.type == "cuda"
