"""Tests for scripts/sync_hf_readmes.py: the banner pair of a Hugging Face card becomes
the pair of Material images that the docs site shows one at a time, by color scheme.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import sync_hf_readmes as sync  # noqa: E402

pytestmark = pytest.mark.unit

LIGHT = sync.BANNER_URL
DARK = sync.BANNER_DARK_URL

HF_PAIR = (
    '<p align="center">\n'
    f'  <img class="dark:hidden" src="{LIGHT}" alt="Cubert Hyperspectral" width="560"/>\n'
    f'  <img class="hidden dark:block mx-auto" src="{DARK}" alt="Cubert Hyperspectral" width="560"/>\n'
    "</p>\n"
)
MATERIAL_PAIR = (
    '<p align="center">\n'
    f'  <img src="{LIGHT}#only-light" alt="Cubert Hyperspectral" width="560"/>\n'
    f'  <img src="{DARK}#only-dark" alt="Cubert Hyperspectral" width="560"/>\n'
    "</p>\n"
)
BADGES = (
    '<p align="center">\n'
    '  <a href="https://docs.cuvis.ai"><img src="https://img.shields.io/badge/Docs-docs.cuvis.ai-0aa" alt="Docs"/></a>\n'
    "</p>\n"
)


@pytest.mark.parametrize(
    ("card", "expected"),
    [
        pytest.param(HF_PAIR + "\n" + BADGES, MATERIAL_PAIR + "\n" + BADGES, id="hf-pair"),
        pytest.param(
            f'<img alt="Cubert Hyperspectral" src="{LIGHT}" width="560" class="dark:hidden"/>\n'
            f'<img alt="Cubert Hyperspectral" src="{DARK}" width="560" class="hidden dark:inline"/>\n',
            f'<img alt="Cubert Hyperspectral" src="{LIGHT}#only-light" width="560"/>\n'
            f'<img alt="Cubert Hyperspectral" src="{DARK}#only-dark" width="560"/>\n',
            id="other-attribute-order-and-class",
        ),
        pytest.param(
            f"<img class='dark:hidden' src='{LIGHT}' alt='Cubert Hyperspectral'/>\n"
            f'<img class="hidden dark:block" src=\'{DARK}\' alt="Cubert Hyperspectral"/>\n',
            f"<img src='{LIGHT}#only-light' alt='Cubert Hyperspectral'/>\n"
            f"<img src='{DARK}#only-dark' alt=\"Cubert Hyperspectral\"/>\n",
            id="single-and-mixed-quotes",
        ),
        pytest.param(
            f'<IMG Class = "dark:hidden" SRC = "{LIGHT}" alt="Cubert Hyperspectral"/>\n'
            f'<img class="hidden dark:block" Src="{DARK}" alt="Cubert Hyperspectral"/>\n',
            f'<IMG src="{LIGHT}#only-light" alt="Cubert Hyperspectral"/>\n'
            f'<img src="{DARK}#only-dark" alt="Cubert Hyperspectral"/>\n',
            id="spaces-and-capitals-around-the-attributes",
        ),
        pytest.param(
            f'<img class="dark:hidden" src="{LIGHT}" data-src="{LIGHT}" alt="Cubert Hyperspectral"/>\n'
            f'<img class="hidden dark:block" src="{DARK}" alt="Cubert Hyperspectral"/>\n',
            f'<img src="{LIGHT}#only-light" data-src="{LIGHT}" alt="Cubert Hyperspectral"/>\n'
            f'<img src="{DARK}#only-dark" alt="Cubert Hyperspectral"/>\n',
            id="banner-url-repeated-in-another-attribute",
        ),
        pytest.param(
            f'<img class="dark:hidden" data-src="{LIGHT}" src="{LIGHT}" alt="Cubert Hyperspectral"/>\n'
            f'<img class="hidden dark:block" src="{DARK}" alt="Cubert Hyperspectral"/>\n',
            f'<img data-src="{LIGHT}" src="{LIGHT}#only-light" alt="Cubert Hyperspectral"/>\n'
            f'<img src="{DARK}#only-dark" alt="Cubert Hyperspectral"/>\n',
            id="data-src-before-src",
        ),
        pytest.param(
            '<img class="dark:hidden" data-src="https://example.org/lazy.png" '
            f'src="{LIGHT}" alt="Cubert Hyperspectral"/>\n'
            f'<img class="hidden dark:block" src="{DARK}" alt="Cubert Hyperspectral"/>\n',
            '<img data-src="https://example.org/lazy.png" '
            f'src="{LIGHT}#only-light" alt="Cubert Hyperspectral"/>\n'
            f'<img src="{DARK}#only-dark" alt="Cubert Hyperspectral"/>\n',
            id="other-url-in-data-src-before-src",
        ),
        pytest.param(
            f'<img class="dark:hidden" alt="Cubert > Hyperspectral" src="{LIGHT}"/>\n'
            f'<img class="hidden dark:block" src="{DARK}" alt="Cubert Hyperspectral"/>\n',
            f'<img alt="Cubert > Hyperspectral" src="{LIGHT}#only-light"/>\n'
            f'<img src="{DARK}#only-dark" alt="Cubert Hyperspectral"/>\n',
            id="angle-bracket-inside-a-quoted-value",
        ),
        pytest.param(
            f'```html\n<img class="hidden dark:block" src="{DARK}" alt="Cubert Hyperspectral"/>\n```\n',
            f'```html\n<img class="hidden dark:block" src="{DARK}" alt="Cubert Hyperspectral"/>\n```\n',
            id="dark-banner-only-in-a-fenced-example",
        ),
        pytest.param(
            f'Use `<img src="{DARK}">` for the dark theme.\n',
            f'Use `<img src="{DARK}">` for the dark theme.\n',
            id="dark-banner-only-in-inline-code",
        ),
        pytest.param(
            HF_PAIR + f'\n~~~html\n<img class="dark:hidden" src="{LIGHT}"/>\n~~~\n',
            MATERIAL_PAIR + f'\n~~~html\n<img class="dark:hidden" src="{LIGHT}"/>\n~~~\n',
            id="pair-next-to-a-fenced-example",
        ),
        pytest.param(
            f'<img src="{LIGHT}" alt="Cubert Hyperspectral"/>\n'
            f'<!-- <img class="hidden dark:block" src="{DARK}" alt="Cubert Hyperspectral"/> -->\n',
            f'<img src="{LIGHT}" alt="Cubert Hyperspectral"/>\n'
            f'<!-- <img class="hidden dark:block" src="{DARK}" alt="Cubert Hyperspectral"/> -->\n',
            id="commented-dark-banner-next-to-the-light-one",
        ),
        pytest.param(
            f'<!--\n<img class="hidden dark:block" src="{DARK}" alt="Cubert Hyperspectral"/>\n-->\n',
            f'<!--\n<img class="hidden dark:block" src="{DARK}" alt="Cubert Hyperspectral"/>\n-->\n',
            id="commented-dark-banner-alone",
        ),
        pytest.param(
            HF_PAIR + f'<!-- old banner: <img src="{LIGHT}" alt="Cubert Hyperspectral"/> -->\n',
            MATERIAL_PAIR
            + f'<!-- old banner: <img src="{LIGHT}" alt="Cubert Hyperspectral"/> -->\n',
            id="pair-next-to-a-commented-banner",
        ),
        pytest.param(
            f'<img src="{LIGHT}" alt="Cubert Hyperspectral"/>\n\n[Dark banner]({DARK})\n',
            f'<img src="{LIGHT}" alt="Cubert Hyperspectral"/>\n\n[Dark banner]({DARK})\n',
            id="dark-banner-only-linked-in-prose",
        ),
        pytest.param("# Dataset\n\nNo banner here.\n", "# Dataset\n\nNo banner here.\n", id="none"),
        pytest.param(
            f'<p align="center">\n  <img src="{LIGHT}" alt="Cubert Hyperspectral" width="560"/>\n</p>\n',
            f'<p align="center">\n  <img src="{LIGHT}" alt="Cubert Hyperspectral" width="560"/>\n</p>\n',
            id="old-light-only-banner",
        ),
        pytest.param(MATERIAL_PAIR, MATERIAL_PAIR, id="already-rewritten"),
        pytest.param(
            '<img class="dark:hidden" src="https://example.org/logo.png" alt="Logo"/>\n',
            '<img class="dark:hidden" src="https://example.org/logo.png" alt="Logo"/>\n',
            id="other-image-with-theme-classes",
        ),
    ],
)
def test_banner_pair_becomes_material_theme_images(card: str, expected: str) -> None:
    assert sync._banner_to_material_images(card) == expected


def test_dark_banner_whose_light_partner_is_only_a_code_example_fails() -> None:
    card = (
        f'```html\n<img class="dark:hidden" src="{LIGHT}"/>\n```\n'
        f'<img class="hidden dark:block" src="{DARK}" alt="Cubert Hyperspectral"/>\n'
    )

    with pytest.raises(sync.UnpairedBannerError):
        sync._banner_to_material_images(card)


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the script at a temporary output folder and a one-card dataset list."""
    monkeypatch.setattr(sync, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sync, "OUTPUT_DIR", tmp_path / "datasets")
    monkeypatch.setattr(sync, "DATASETS", (("Slug", "Repo"),))
    return tmp_path / "datasets"


@pytest.mark.usefixtures("sandbox")
def test_sync_one_writes_the_header_and_the_rewritten_banner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sync, "_fetch", lambda url: "---\nlicense: mit\n---\n\n" + HF_PAIR)

    page = sync.sync_one("Slug", "Repo").read_text(encoding="utf-8")

    assert page.startswith('!!! info "Mirrored from HuggingFace"\n')
    assert MATERIAL_PAIR in page
    assert "dark:" not in page


def test_card_with_an_unpaired_dark_banner_fails_and_is_not_written(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    card = f'<img class="hidden dark:block" src="{DARK}" alt="Cubert Hyperspectral"/>\n'
    monkeypatch.setattr(sync, "_fetch", lambda url: card)

    assert sync.main() == 1
    assert "Slug" in capsys.readouterr().err
    assert not (sandbox / "Slug.md").exists()
