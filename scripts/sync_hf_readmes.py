"""Sync HuggingFace dataset READMEs into docs/catalogs/datasets/.

Internal maintainer tooling — not run in CI and not part of
``mkdocs build``. Invoke manually after an upstream README change on
HuggingFace. The generated Markdown is committed to the repo, so
``mkdocs build`` stays hermetic and the regenerated pages show up in
PR diffs for review.

Usage::

    uv run python scripts/sync_hf_readmes.py

The script fetches ``https://huggingface.co/datasets/<org>/<hf_repo>/raw/main/README.md``
for each dataset, strips the HuggingFace YAML frontmatter (MkDocs
would otherwise interpret it as page metadata), rewrites relative
image links to absolute HF ``resolve/main`` URLs so they render outside
the HF UI, turns the card's light and dark banner (shown one at a time by HF's
theme classes) into Material's ``#only-light`` / ``#only-dark`` pair, inserts
the blank line MkDocs needs before a list that follows prose (``tests/docs``
enforces it for every page), prepends a small "Mirrored from HuggingFace"
attribution admonition, and writes the result to
``docs/catalogs/datasets/<display_slug>.md``. A card that shows the dark banner
without the light one is not written and counts as a failed card.

The display slug can differ from the HF repo name — useful when the HF
repo carries a long descriptive name but the docs want a shorter label
(e.g. ``XMR_Demo_Industrial_FOD_Lentils`` ←
``XMR_Demo_Industrial_Foreign_Object_Detection_Lentils``). All in-body
URLs and the attribution admonition still cite the real HF repo.

Adding a new dataset
--------------------

1. Publish the dataset on HuggingFace under the ``cubert-gmbh`` org and add its
   row to cuvis-ai-core's public-dataset registry (the catalog index is generated
   from it by ``scripts/generate_dataset_catalog.py``).
2. Append a ``(display_slug, hf_repo_name)`` pair to the ``DATASETS``
   tuple in this module. Use the same value twice when no short alias
   is needed.
3. Run ``uv run python scripts/sync_hf_readmes.py``.
4. Add a nav entry in ``mkdocs.yml`` under ``Catalogs → Datasets``
   pointing at ``catalogs/datasets/<display_slug>.md``.
5. Add the card to ``CARDS`` in ``scripts/generate_dataset_catalog.py``.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ORG = "cubert-gmbh"

DATASETS: tuple[tuple[str, str], ...] = (
    ("XMR_Demo_Blood_Perfusion", "XMR_Demo_Blood_Perfusion"),
    (
        "XMR_Demo_Industrial_FOD_Lentils",
        "XMR_Demo_Industrial_Foreign_Object_Detection_Lentils",
    ),
    ("XMR_Demo_Object_Tracking", "XMR_Demo_Object_Tracking"),
    ("XMR_Lentils", "XMR_Lentils"),
    (
        "XMR_Industrial_FOD_Lentils",
        "XMR_Industrial_Foreign_Object_Detection_Lentils",
    ),
    (
        "X4_SWIR_Industrial_FOD_Bedding",
        "X4_SWIR_Industrial_Foreign_Object_Detection_Bedding",
    ),
    (
        "XMR_Industrial_FOD_Walnuts",
        "XMR_Industrial_Foreign_Object_Detection_Walnuts",
    ),
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "docs" / "catalogs" / "datasets"
RAW_URL = "https://huggingface.co/datasets/{org}/{name}/raw/main/README.md"
RESOLVE_URL_BASE = "https://huggingface.co/datasets/{org}/{name}/resolve/main/"
HF_PAGE_URL = "https://huggingface.co/datasets/{org}/{name}"

FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)
RELATIVE_IMG_RE = re.compile(
    r"(!\[[^\]]*\]\()(?!https?://|data:|/)([^)\s]+)(\))",
)
RELATIVE_LINK_RE = re.compile(
    r"(?<!!)(\[[^\]]+\]\()(?!https?://|mailto:|#|/)([^)\s#]+)(\))",
)
LIST_ITEM_RE = re.compile(r"^[ \t]*(?:[-*+]|\d+\.)\s+")
FENCE_LINE_RE = re.compile(r"^[ \t]*(```|~~~)")

BANNER_URL = (
    "https://raw.githubusercontent.com/cubert-hyperspectral/cuvis.sdk/main/branding/logo/banner.png"
)
BANNER_DARK_URL = BANNER_URL.removesuffix(".png") + "_dark.png"
# HTML comments, fenced code blocks and inline code are matched whole, so an <img> inside them
# is neither counted nor rewritten. A quoted attribute value may contain ">".
IMG_OR_SKIPPED_RE = re.compile(
    r"(?P<skipped><!--.*?-->|^[ \t]*(?P<fence>```|~~~).*?^[ \t]*(?P=fence)|`[^`\n]+`)"
    r"""|<img\b(?:[^>"']|"[^"]*"|'[^']*')*>""",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)
IMG_SRC_RE = re.compile(r"""(?<![\w-])src\s*=\s*(["'])(.*?)\1""", re.IGNORECASE)
IMG_CLASS_RE = re.compile(r"""\s+class\s*=\s*(["']).*?\1""", re.IGNORECASE)


class UnpairedBannerError(ValueError):
    """A card shows the dark banner without the light one, so no theme pair can be built."""


def _fetch(url: str) -> str:
    req = Request(url, headers={"User-Agent": "cuvis-ai-docs-sync/1.0"})
    with urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def _strip_frontmatter(text: str) -> str:
    return FRONTMATTER_RE.sub("", text, count=1)


def _absolutise_assets(text: str, hf_repo: str) -> str:
    base = RESOLVE_URL_BASE.format(org=ORG, name=hf_repo)
    text = RELATIVE_IMG_RE.sub(lambda m: f"{m.group(1)}{base}{m.group(2)}{m.group(3)}", text)
    text = RELATIVE_LINK_RE.sub(lambda m: f"{m.group(1)}{base}{m.group(2)}{m.group(3)}", text)
    return text


def _blank_line_before_lists(text: str) -> str:
    """Insert an empty line between prose and a following list block (outside code fences).

    Python-Markdown only starts a list after a blank line, and ``tests/docs`` enforces the
    rule for every page under ``docs/``; upstream READMEs do not always follow it.
    """
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if FENCE_LINE_RE.match(line.lstrip()):
            in_fence = not in_fence
        elif (
            not in_fence
            and LIST_ITEM_RE.match(line)
            and out
            and out[-1].strip()
            and not LIST_ITEM_RE.match(out[-1])
        ):
            out.append("")
        out.append(line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def _banner_to_material_images(text: str) -> str:
    """Turn the card's light and dark banner into Material's ``#only-light`` / ``#only-dark`` pair.

    On Hugging Face the pair is two ``<img>`` tags that HF's theme classes show one at a time.
    MkDocs knows none of those classes and would show both, so each banner gets Material's
    fragment instead and loses its ``class``. Only ``<img>`` tags whose ``src`` is one of the
    two ``cuvis.sdk`` branding URLs are touched, and only when the card shows both; a card that
    shows the light banner alone stays as it is. Images inside HTML comments, fenced code blocks
    (three backticks or tildes) and one-line single-backtick code spans are not shown, so they
    are neither counted nor changed. The scan does not recognize longer fences, multi-line or
    double-backtick code spans, indented code, or ``src=`` written inside another attribute's
    value: an image there counts as shown, which can fail the card, or let through a card that
    already shows only the dark banner on Hugging Face.

    Raises:
        UnpairedBannerError: The card shows the dark banner as an image but not the light one,
            so the page would show the dark banner on the light scheme.
    """
    tags = [m.group(0) for m in IMG_OR_SKIPPED_RE.finditer(text) if not m["skipped"]]
    sources = {src.group(2) for tag in tags if (src := IMG_SRC_RE.search(tag))}
    if BANNER_DARK_URL not in sources:
        return text
    if BANNER_URL not in sources:
        raise UnpairedBannerError(f"dark banner without its light partner: {BANNER_DARK_URL}")
    fragments = {BANNER_URL: "#only-light", BANNER_DARK_URL: "#only-dark"}

    def rewrite(match: re.Match[str]) -> str:
        tag = match.group(0)
        src = None if match["skipped"] else IMG_SRC_RE.search(tag)
        if src is None or src.group(2) not in fragments:
            return tag
        quote, url = src.group(1), src.group(2)
        tag = f"{tag[: src.start()]}src={quote}{url}{fragments[url]}{quote}{tag[src.end() :]}"
        return IMG_CLASS_RE.sub("", tag)

    return IMG_OR_SKIPPED_RE.sub(rewrite, text)


def _header(hf_repo: str) -> str:
    page = HF_PAGE_URL.format(org=ORG, name=hf_repo)
    return (
        f'!!! info "Mirrored from HuggingFace"\n'
        f"    This page mirrors the README of [`{ORG}/{hf_repo}`]({page}).\n\n"
    )


def _empty_body_fallback(hf_repo: str) -> str:
    page = HF_PAGE_URL.format(org=ORG, name=hf_repo)
    return (
        f"# {hf_repo}\n\n"
        f"The upstream dataset card on HuggingFace is currently sparse — "
        f"the dataset is available at [`{ORG}/{hf_repo}`]({page}) but the "
        f"README has no descriptive body yet. Refer to the linked HuggingFace "
        f"page for files, splits, and download instructions.\n"
    )


def sync_one(display_slug: str, hf_repo: str) -> Path:
    url = RAW_URL.format(org=ORG, name=hf_repo)
    print(f"  fetching {url}")
    body = _fetch(url)
    body = _strip_frontmatter(body)
    body = _absolutise_assets(body, hf_repo)
    body = _banner_to_material_images(body)
    body = _blank_line_before_lists(body)
    if not body.strip():
        body = _empty_body_fallback(hf_repo)
    output = OUTPUT_DIR / f"{display_slug}.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_header(hf_repo) + body, encoding="utf-8")
    print(f"  wrote {output.relative_to(REPO_ROOT)}")
    return output


def main() -> int:
    print(
        f"Syncing {len(DATASETS)} HuggingFace dataset READMEs to {OUTPUT_DIR.relative_to(REPO_ROOT)}/"
    )
    failures: list[tuple[str, str]] = []
    for display_slug, hf_repo in DATASETS:
        try:
            sync_one(display_slug, hf_repo)
        except (HTTPError, URLError, UnpairedBannerError) as exc:
            print(f"  FAILED {display_slug} ({hf_repo}): {exc}", file=sys.stderr)
            failures.append((display_slug, str(exc)))
    if failures:
        print(f"\n{len(failures)} dataset(s) failed:", file=sys.stderr)
        for name, err in failures:
            print(f"  - {name}: {err}", file=sys.stderr)
        return 1
    print("\nAll datasets synced successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
