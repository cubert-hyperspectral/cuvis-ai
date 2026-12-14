"""bump-plugin-pins: its two GitHub readers (release tag, raw file contents) and its drift check."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

import pytest

from scripts import bump_plugin_pins

pytestmark = pytest.mark.unit


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _serve(monkeypatch, *, status: int, body: bytes = b"", seen: list | None = None):
    def fake_urlopen(request, timeout=None):
        if seen is not None:
            seen.append(request)
        if status != 200:
            raise urllib.error.HTTPError(request.full_url, status, "nope", {}, None)
        return _Response(body)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)


def test_latest_release_tag_reads_the_tag_name(monkeypatch):
    seen: list = []
    _serve(monkeypatch, status=200, body=json.dumps({"tag_name": "v0.5.1"}).encode(), seen=seen)
    monkeypatch.setenv("GITHUB_TOKEN", "t0k")
    assert bump_plugin_pins._latest_release_tag("org/repo") == "v0.5.1"
    request = seen[0]
    assert request.full_url == "https://api.github.com/repos/org/repo/releases/latest"
    assert request.get_header("Accept") == "application/vnd.github+json"
    assert request.get_header("Authorization") == "Bearer t0k"


def test_latest_release_tag_is_none_without_a_release(monkeypatch):
    _serve(monkeypatch, status=404)
    assert bump_plugin_pins._latest_release_tag("org/repo") is None


def test_fetch_text_returns_the_raw_file_or_none(monkeypatch):
    seen: list = []
    _serve(monkeypatch, status=200, body=b"name: sam3\n", seen=seen)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    assert bump_plugin_pins._fetch_text("org/repo", "plugin.yaml", "v1") == "name: sam3\n"
    request = seen[0]
    assert request.full_url == "https://api.github.com/repos/org/repo/contents/plugin.yaml?ref=v1"
    assert request.get_header("Accept") == "application/vnd.github.raw"
    assert request.get_header("Authorization") is None
    _serve(monkeypatch, status=404)
    assert bump_plugin_pins._fetch_text("org/repo", "plugin.yaml", "v1") is None


def test_other_http_errors_propagate(monkeypatch):
    _serve(monkeypatch, status=500)
    with pytest.raises(urllib.error.HTTPError):
        bump_plugin_pins._latest_release_tag("org/repo")
    with pytest.raises(urllib.error.HTTPError):
        bump_plugin_pins._fetch_text("org/repo", "plugin.yaml", "v1")


def _write_manifest(
    path, name: str, classes: list[str], repo: str = "https://github.com/org/plug.git"
) -> None:
    caps = "".join(f"- class_name: {c}\n" for c in classes)
    path.write_text(
        f'name: {name}\nrepo: "{repo}"\ntag: "v0.1.0"\ncapabilities:\n{caps}', encoding="utf-8"
    )


def _release(monkeypatch, tmp_path, nodes: set[str]) -> list:
    """Serve ``v0.2.0`` declaring ``nodes``; return the repos the node set was fetched for."""
    fetched: list = []
    monkeypatch.setattr(bump_plugin_pins, "CATALOG", tmp_path)
    monkeypatch.setattr(bump_plugin_pins, "_latest_release_tag", lambda _repo: "v0.2.0")

    def released(owner_repo, name, tag):
        fetched.append((owner_repo, name))
        return set(nodes)

    monkeypatch.setattr(bump_plugin_pins, "_released_node_set", released)
    return fetched


@pytest.mark.parametrize(
    "train_repo",
    [
        "https://github.com/org/plug.git",
        "https://github.com/org/plug",
        "git@github.com:org/plug.git",
        "https://github.com/Org/Plug/",
    ],
    ids=["same-url", "without-dot-git", "ssh", "case-and-trailing-slash"],
)
def test_drift_check_counts_every_manifest_of_one_repo(monkeypatch, tmp_path, train_repo):
    _write_manifest(tmp_path / "plug.yaml", "plug", ["p.A", "p.B"])
    _write_manifest(tmp_path / "plug_train.yaml", "plug_train", ["p.T"], train_repo)
    fetched = _release(monkeypatch, tmp_path, {"p.A", "p.B", "p.T"})

    bumps, drifts = bump_plugin_pins.bump_pins()

    assert bumps == [("plug", "v0.1.0", "v0.2.0"), ("plug_train", "v0.1.0", "v0.2.0")]
    assert drifts == []
    assert fetched == [("org/plug", "plug")]  # one node-set check per repo
    for name in ("plug", "plug_train"):
        assert 'tag: "v0.2.0"' in (tmp_path / f"{name}.yaml").read_text(encoding="utf-8")


def test_a_new_node_is_reported_once_per_repo(monkeypatch, tmp_path):
    _write_manifest(tmp_path / "plug.yaml", "plug", ["p.A"])
    _write_manifest(tmp_path / "plug_train.yaml", "plug_train", ["p.T"])
    _release(monkeypatch, tmp_path, {"p.A", "p.T", "p.New"})

    _, drifts = bump_plugin_pins.bump_pins()

    assert drifts == [("plug, plug_train", {"p.New"})]
