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


def _release(monkeypatch, tmp_path, nodes: set[str] | dict[str, set[str]]) -> list:
    """Serve ``v0.2.0`` declaring ``nodes``, or per manifest name what its upstream file
    declares; return the repos the node set was fetched for."""
    fetched: list = []
    monkeypatch.setattr(bump_plugin_pins, "CATALOG", tmp_path)
    monkeypatch.setattr(bump_plugin_pins, "_latest_release_tag", lambda _repo: "v0.2.0")

    def released(owner_repo, name, tag):
        fetched.append((owner_repo, name))
        return nodes.get(name) if isinstance(nodes, dict) else set(nodes)

    monkeypatch.setattr(bump_plugin_pins, "_released_node_set", released)
    return fetched


@pytest.mark.parametrize(
    "train_repo",
    [
        "https://github.com/org/plug.git",
        "https://github.com/org/plug",
        "git@github.com:org/plug.git",
        "https://github.com/Org/Plug/",
        "https://github.com/org/plug.git/",
    ],
    ids=["same-url", "without-dot-git", "ssh", "case-and-trailing-slash", "dot-git-and-slash"],
)
def test_drift_check_counts_every_manifest_of_one_repo(monkeypatch, tmp_path, train_repo):
    _write_manifest(tmp_path / "plug.yaml", "plug", ["p.A", "p.B"])
    _write_manifest(tmp_path / "plug_train.yaml", "plug_train", ["p.T"], train_repo)
    fetched = _release(monkeypatch, tmp_path, {"p.A", "p.B", "p.T"})

    bumps, drifts = bump_plugin_pins.bump_pins()

    assert bumps == [("plug", "v0.1.0", "v0.2.0"), ("plug_train", "v0.1.0", "v0.2.0")]
    assert drifts == []
    # every manifest name is looked up upstream, in one check for the repo
    assert fetched == [("org/plug", "plug"), ("org/plug", "plug_train")]
    for name in ("plug", "plug_train"):
        assert 'tag: "v0.2.0"' in (tmp_path / f"{name}.yaml").read_text(encoding="utf-8")


def test_a_new_node_of_the_variant_manifest_alone_is_reported(monkeypatch, tmp_path):
    """A repo that ships one manifest per variant (cuvis_ai_builtin and cuvis_ai_onnx)."""
    _write_manifest(tmp_path / "plug.yaml", "plug", ["p.A"])
    _write_manifest(tmp_path / "plug_train.yaml", "plug_train", ["p.T"])
    _release(monkeypatch, tmp_path, {"plug": {"p.A"}, "plug_train": {"p.T", "p.New"}})

    _, drifts = bump_plugin_pins.bump_pins()

    assert drifts == [("plug, plug_train", {"p.New"})]


def test_a_repo_without_any_upstream_node_list_is_unverified(monkeypatch, tmp_path):
    _write_manifest(tmp_path / "plug.yaml", "plug", ["p.A"])
    _write_manifest(tmp_path / "plug_train.yaml", "plug_train", ["p.T"])
    _release(monkeypatch, tmp_path, {})

    _, drifts = bump_plugin_pins.bump_pins()

    assert drifts == [("plug, plug_train", set())]


def test_the_release_is_asked_for_by_owner_and_repo_alone(monkeypatch, tmp_path):
    """GitHub answers 404 for ``owner/repo.git``, which would skip the bump."""
    _write_manifest(tmp_path / "plug.yaml", "plug", ["p.A"], "https://github.com/org/plug.git/")
    _release(monkeypatch, tmp_path, {"p.A"})
    asked: list[str] = []
    monkeypatch.setattr(
        bump_plugin_pins, "_latest_release_tag", lambda repo: asked.append(repo) or "v0.2.0"
    )

    bump_plugin_pins.bump_pins()

    assert asked == ["org/plug"]


def test_a_new_node_is_reported_once_per_repo(monkeypatch, tmp_path):
    _write_manifest(tmp_path / "plug.yaml", "plug", ["p.A"])
    _write_manifest(tmp_path / "plug_train.yaml", "plug_train", ["p.T"])
    _release(monkeypatch, tmp_path, {"p.A", "p.T", "p.New"})

    _, drifts = bump_plugin_pins.bump_pins()

    assert drifts == [("plug, plug_train", {"p.New"})]
