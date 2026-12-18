"""The helper that regenerates plugin manifests in one scratch environment per plugin.

Nothing here touches the network or builds an environment: the commands the helper would
run are captured and compared.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import click
import pytest
import yaml
from click.testing import CliRunner

from scripts import regenerate_plugin_manifests as helper

pytestmark = pytest.mark.unit

_NODE = {"class_name": "pkg.node.Thing"}
_DATA_MODULE = {"kind": "data_module", "class_name": "pkg.data.Module", "data_module_name": "m"}


def _write(plugins_dir: Path, stem: str, **document: object) -> Path:
    path = plugins_dir / f"{stem}.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return path


def _git_manifest(plugins_dir: Path, stem: str = "sam3", **overrides: object) -> Path:
    document: dict[str, object] = {
        "name": stem,
        "package_name": f"cuvis-ai-{stem}",
        "repo": f"https://github.com/cubert-hyperspectral/cuvis-ai-{stem}.git",
        "tag": "v1.2.3",
        "capabilities": [_NODE],
    }
    document.update(overrides)
    return _write(plugins_dir, stem, **document)


def test_read_pin_of_a_git_sourced_node_manifest(tmp_path):
    pin = helper.read_pin(_git_manifest(tmp_path))
    assert pin == helper.Pin(
        name="sam3",
        package="cuvis-ai-sam3",
        repo="https://github.com/cubert-hyperspectral/cuvis-ai-sam3.git",
        tag="v1.2.3",
    )
    assert pin.requirement == (
        "cuvis-ai-sam3 @ git+https://github.com/cubert-hyperspectral/cuvis-ai-sam3.git@v1.2.3"
    )


def test_read_pin_installs_the_manifest_extras(tmp_path):
    """A variant manifest (rfdetr_train) is checked in an env that has its extra."""
    repo = "https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr.git"
    manifest = _git_manifest(
        tmp_path, "rfdetr_train", package_name="cuvis-ai-rfdetr", repo=repo, extras=["train"]
    )
    pin = helper.read_pin(manifest)
    assert pin.extras == ("train",)
    assert pin.requirement == f"cuvis-ai-rfdetr[train] @ git+{repo}@v1.2.3"


def test_read_pin_leaves_out_the_extras_the_table_names_for_that_manifest(tmp_path):
    """rfdetr_tensorrt is checked without TensorRT; another manifest keeps the same extra."""
    repo = "https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr.git"
    variant = {"package_name": "cuvis-ai-rfdetr", "repo": repo, "extras": ["tensorrt", "train"]}
    tensorrt = helper.read_pin(_git_manifest(tmp_path, "rfdetr_tensorrt", **variant))
    other = helper.read_pin(_git_manifest(tmp_path, "rfdetr_train", **variant))

    assert tensorrt.extras == ("train",)
    assert tensorrt.requirement == f"cuvis-ai-rfdetr[train] @ git+{repo}@v1.2.3"
    assert other.extras == ("tensorrt", "train")


def test_read_pin_leaves_out_an_extra_written_another_way(tmp_path):
    """Extras compare as PEP 685 names: ``TensorRT`` is the ``tensorrt`` the table names."""
    pin = helper.read_pin(_git_manifest(tmp_path, "rfdetr_tensorrt", extras=["TensorRT"]))
    assert pin.extras == ()


def test_every_extra_left_out_is_one_its_manifest_asks_for():
    """An entry that no longer matches (a renamed extra) would let the download back in."""
    for name, left_out in helper.EXTRAS_NOT_INSTALLED.items():
        path = helper.PLUGINS_DIR / f"{name}.yaml"
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        asked = {helper.extra_name(extra) for extra in document.get("extras") or []}
        missing = {helper.extra_name(extra) for extra in left_out} - asked
        assert not missing, f"{name}.yaml does not ask for {sorted(missing)}"


@pytest.mark.parametrize("extras", ["train", [["train"]], {"train": True}])
def test_read_pin_refuses_extras_that_are_no_list_of_names(tmp_path, extras):
    with pytest.raises(ValueError, match="rfdetr_train.yaml: extras must be a list"):
        helper.read_pin(_git_manifest(tmp_path, "rfdetr_train", extras=extras))


@pytest.mark.parametrize(
    ("stem", "document"),
    [
        ("local", {"name": "local", "path": "../somewhere", "capabilities": [_NODE]}),
        (
            "local_override",
            {
                "name": "local_override",
                "path": "../somewhere",
                "package_name": "cuvis-ai-local-override",
                "repo": "https://example.invalid/x.git",
                "tag": "v1.0.0",
                "capabilities": [_NODE],
            },
        ),
        (
            "data_only",
            {
                "name": "data_only",
                "package_name": "cuvis-ai-dataloader",
                "repo": "https://example.invalid/x.git",
                "tag": "v1.0.0",
                "capabilities": [_DATA_MODULE],
            },
        ),
        (
            "own",
            {
                "name": "own",
                "package_name": "cuvis-ai",
                "repo": "https://github.com/cubert-hyperspectral/cuvis-ai.git",
                "tag": "v1.0.0",
                "capabilities": [_NODE],
            },
        ),
    ],
    ids=["path source", "path next to a release", "data modules only", "this repository"],
)
def test_read_pin_leaves_out_what_no_plugin_environment_can_regenerate(tmp_path, stem, document):
    assert helper.read_pin(_write(tmp_path, stem, **document)) is None


@pytest.mark.parametrize("missing", ["tag", "repo"])
def test_read_pin_refuses_a_release_that_is_named_by_half(tmp_path, missing):
    """A repo without a tag (or the reverse) is a mistake, not a manifest to leave out."""
    path = _git_manifest(tmp_path, "sam3", **{missing: None})
    with pytest.raises(ValueError, match=f"sam3.yaml.*{missing}"):
        helper.read_pin(path)


def test_read_pin_takes_the_logical_name_for_a_manifest_without_a_package_name(tmp_path):
    """A git manifest may leave ``package_name`` out; the package is then called like the plugin."""
    pin = helper.read_pin(_git_manifest(tmp_path, "sam3", package_name=None))
    assert pin is not None
    assert pin.package == "sam3"
    assert pin.requirement.startswith("sam3 @ git+")


def test_external_node_manifests_are_sorted_by_file_name(tmp_path):
    _git_manifest(tmp_path, "zeta")
    _git_manifest(tmp_path, "alpha")
    _write(tmp_path, "local", name="local", path="../x", capabilities=[_NODE])
    assert [pin.name for pin in helper.external_node_manifests(tmp_path)] == ["alpha", "zeta"]


# Manifests the drift workflow cannot check, each with its reason. A CI runner has no access
# to a private repository; such a manifest is regenerated and checked on a developer machine.
_NOT_CHECKED_IN_CI = {
    "wafer_thickness": "the plugin repository is private",
    "patchcore": (
        "its manifest leaves the plugin's weights block out on purpose (the rows sit in a "
        "gated repository), and the check reports a missing block as drift"
    ),
    "rfdetr_tensorrt": (
        "without its left-out extra it builds the rfdetr environment again and checks the one "
        "RFDETRSegmenter entry that rfdetr already checks; test_rfdetr_manifest_sync.py keeps "
        "the two entries equal"
    ),
}


def test_ci_checks_every_external_node_manifest_of_the_plugins_directory():
    """The matrix of the drift workflow is kept by hand; it has to name every such manifest."""
    workflow = yaml.safe_load(
        Path(".github/workflows/weights_compat.yml").read_text(encoding="utf-8")
    )
    matrix = workflow["jobs"]["weights-compat"]["strategy"]["matrix"]["plugin"]
    expected = [
        pin.name for pin in helper.external_node_manifests() if pin.name not in _NOT_CHECKED_IN_CI
    ]
    assert sorted(matrix) == expected
    assert set(_NOT_CHECKED_IN_CI) <= {pin.name for pin in helper.external_node_manifests()}


def test_locked_core_version_is_read_from_the_lock_file(tmp_path):
    lock = tmp_path / "uv.lock"
    lock.write_text(
        'version = 1\n\n[[package]]\nname = "click"\nversion = "8.1.0"\n\n'
        '[[package]]\nname = "cuvis-ai-core"\nversion = "0.21.0"\n',
        encoding="utf-8",
    )
    assert helper.locked_core_version(lock) == "0.21.0"


def test_locked_core_version_needs_the_package_in_the_lock_file(tmp_path):
    lock = tmp_path / "uv.lock"
    lock.write_text('version = 1\n\n[[package]]\nname = "click"\nversion = "8.1.0"\n', "utf-8")
    with pytest.raises(click.ClickException):
        helper.locked_core_version(lock)


def test_core_requirement_is_the_locked_version_a_given_version_or_a_checkout(tmp_path):
    lock = tmp_path / "uv.lock"
    lock.write_text('[[package]]\nname = "cuvis-ai-core"\nversion = "0.21.0"\n', encoding="utf-8")
    checkout = tmp_path / "core"
    checkout.mkdir()
    (checkout / "pyproject.toml").write_text("[project]\nname = 'cuvis-ai-core'\n", "utf-8")

    assert helper.core_requirement(None, lock) == "cuvis-ai-core==0.21.0"
    assert helper.core_requirement("0.22.1", lock) == "cuvis-ai-core==0.22.1"
    assert helper.core_requirement(str(checkout), lock) == f"cuvis-ai-core @ {checkout.as_uri()}"


def test_core_requirement_refuses_a_folder_that_is_no_checkout(tmp_path):
    """A folder without pyproject.toml is a wrong path, not a version to hand to uv."""
    lock = tmp_path / "uv.lock"
    outer = tmp_path / "cuvis-ai-core"
    outer.mkdir()

    with pytest.raises(click.ClickException, match="pyproject.toml"):
        helper.core_requirement(str(outer), lock)


@pytest.mark.parametrize("value", ["cuvis-ai-cor", "main", "", " "])
def test_core_requirement_refuses_a_word_that_is_no_version(tmp_path, value):
    """A mistyped folder name without a slash is no version to hand to uv either."""
    with pytest.raises(click.ClickException, match="pyproject.toml"):
        helper.core_requirement(value, tmp_path / "uv.lock")


@pytest.mark.parametrize(
    ("value", "requirement"),
    [
        ("v0.22.1", "cuvis-ai-core==v0.22.1"),
        ("V0.22.1", "cuvis-ai-core==V0.22.1"),
        (" 0.22.1 ", "cuvis-ai-core==0.22.1"),
        ("1!0.22.1rc1", "cuvis-ai-core==1!0.22.1rc1"),
    ],
)
def test_core_requirement_takes_the_spellings_a_version_may_have(tmp_path, value, requirement):
    """A leading v in either case and spaces around it are part of the version syntax."""
    assert helper.core_requirement(value, tmp_path / "uv.lock") == requirement


def test_core_requirement_keeps_a_checkout_path_as_it_was_given(tmp_path, monkeypatch):
    """A space belongs to a folder name: only a version is trimmed, never a path."""
    for name in ("core", " core"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "pyproject.toml").write_text(
            "[project]\nname = 'cuvis-ai-core'\n", "utf-8"
        )
    monkeypatch.chdir(tmp_path)

    requirement = helper.core_requirement(" core", tmp_path / "uv.lock")

    assert requirement == f"cuvis-ai-core @ {(tmp_path / ' core').resolve().as_uri()}"


class _Recorder:
    """Stands in for subprocess.run: records each command and fails the ones it is told to."""

    def __init__(self, fail_when: str | None = None) -> None:
        self.calls: list[tuple[list[str], dict[str, str]]] = []
        self._fail_when = fail_when

    def __call__(self, command, *, env=None, cwd=None, check=False):
        command = [str(part) for part in command]
        self.calls.append((command, dict(env or {})))
        failed = self._fail_when is not None and any(self._fail_when in part for part in command)
        return subprocess.CompletedProcess(command, 1 if failed else 0)


def _run(
    monkeypatch,
    tmp_path,
    *arguments: str,
    fail_when: str | None = None,
    stems: tuple[str, ...] = ("alpha", "zeta"),
):
    plugins_dir = tmp_path / "plugins"
    plugins_dir.mkdir()
    for stem in stems:
        _git_manifest(plugins_dir, stem)
    lock = tmp_path / "uv.lock"
    lock.write_text('[[package]]\nname = "cuvis-ai-core"\nversion = "0.21.0"\n', encoding="utf-8")
    recorder = _Recorder(fail_when)
    monkeypatch.setattr(helper.subprocess, "run", recorder)
    monkeypatch.setattr(helper, "PLUGINS_DIR", plugins_dir)
    monkeypatch.setattr(helper, "LOCK", lock)
    result = CliRunner().invoke(
        helper.main, ["--envs-dir", str(tmp_path / "envs"), *arguments], catch_exceptions=False
    )
    return result, recorder, plugins_dir


def test_one_environment_per_plugin_with_the_plugin_at_its_tag(monkeypatch, tmp_path):
    result, recorder, plugins_dir = _run(monkeypatch, tmp_path)

    assert result.exit_code == 0, result.output
    assert "2 of 2" in result.output
    commands = [command for command, _ in recorder.calls]
    assert len(commands) == 6  # per plugin: environment, install, emit_metadata
    venv, install, emit = commands[:3]
    assert venv[:2] == ["uv", "venv"]
    environment = Path(venv[-1])
    assert environment.parent.parent == tmp_path / "envs"
    assert environment.parent.name.startswith("alpha-")
    assert install[:3] == ["uv", "pip", "install"]
    assert (
        "cuvis-ai-alpha @ git+https://github.com/cubert-hyperspectral/cuvis-ai-alpha.git@v1.2.3"
        in install
    )
    assert "cuvis-ai-core==0.21.0" in install and "ruamel.yaml" in install
    assert emit[1:4] == ["-m", "scripts.emit_metadata", "--strict"]
    assert emit[-2:] == ["--manifest", str(plugins_dir / "alpha.yaml")]
    assert "--check" not in emit
    assert all(env.get("UV_TORCH_BACKEND") == "cpu" for _, env in recorder.calls)


def test_check_mode_and_a_single_plugin(monkeypatch, tmp_path):
    result, recorder, _ = _run(monkeypatch, tmp_path, "--check", "--plugin", "zeta")

    assert result.exit_code == 0, result.output
    commands = [command for command, _ in recorder.calls]
    assert len(commands) == 3
    assert "--check" in commands[2]
    assert "1 of 1" in result.output


def test_a_manifest_that_leaves_its_weights_out_is_checked_without_them(monkeypatch, tmp_path):
    result, recorder, plugins_dir = _run(
        monkeypatch, tmp_path, "--check", stems=("adaclip", "zeta")
    )

    assert result.exit_code == 0, result.output
    adaclip, zeta = [command for command, _ in recorder.calls if "scripts.emit_metadata" in command]
    module = helper.WEIGHTS_MODULE_OVERRIDES["adaclip"]
    assert adaclip[-4:] == [
        "--weights-module",
        module,
        "--manifest",
        str(plugins_dir / "adaclip.yaml"),
    ]
    assert "--check" in adaclip
    assert "--weights-module" not in zeta


def test_every_weights_override_names_a_manifest_without_a_weights_block():
    for name in helper.WEIGHTS_MODULE_OVERRIDES:
        document = yaml.safe_load((helper.PLUGINS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
        assert "weights" not in document, f"{name}.yaml carries a weights block"


def test_a_manifest_with_a_commercial_weights_module_is_checked_against_it(monkeypatch, tmp_path):
    result, recorder, plugins_dir = _run(
        monkeypatch, tmp_path, "--check", stems=("steervit", "zeta")
    )

    assert result.exit_code == 0, result.output
    (steervit, steervit_env), (zeta, zeta_env) = [
        (command, env) for command, env in recorder.calls if "scripts.emit_metadata" in command
    ]
    assert steervit[-4:] == [
        "--weights-module",
        helper.COMMERCIAL_WEIGHTS_MODULES["steervit"],
        "--manifest",
        str(plugins_dir / "steervit.yaml"),
    ]
    assert "--weights-module" not in zeta
    # The module is this repository's: its root is on the path whatever `python -m` adds, since
    # emit_metadata reads a module it cannot find as "no weights" and would skip the comparison.
    assert steervit_env["PYTHONPATH"].split(os.pathsep)[0] == str(Path.cwd())
    assert zeta_env.get("PYTHONPATH") == os.environ.get("PYTHONPATH")


def test_every_commercial_weights_module_is_a_scripts_file_for_a_manifest_with_weights():
    assert not set(helper.COMMERCIAL_WEIGHTS_MODULES) & set(helper.WEIGHTS_MODULE_OVERRIDES)
    for name, module in helper.COMMERCIAL_WEIGHTS_MODULES.items():
        package, _, stem = module.partition(".")
        assert package == "scripts" and Path("scripts", f"{stem}.py").is_file(), module
        document = yaml.safe_load((helper.PLUGINS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
        assert document.get("weights"), f"{name}.yaml carries no weights block"


def test_a_plugin_named_twice_runs_once(monkeypatch, tmp_path):
    result, recorder, _ = _run(monkeypatch, tmp_path, "--plugin", "zeta", "--plugin", "zeta")

    assert result.exit_code == 0, result.output
    assert len(recorder.calls) == 3
    assert "1 of 1" in result.output


def test_an_unknown_plugin_is_an_error_not_a_skip(monkeypatch, tmp_path):
    result, recorder, _ = _run(monkeypatch, tmp_path, "--plugin", "missing")

    assert result.exit_code != 0
    assert "missing" in result.output
    assert recorder.calls == []


def test_a_plugin_that_does_not_install_fails_the_run_and_the_others_still_run(
    monkeypatch, tmp_path
):
    result, recorder, _ = _run(monkeypatch, tmp_path, fail_when="cuvis-ai-alpha @")

    assert result.exit_code == 1
    assert "1 of 2" in result.output
    assert "alpha" in result.output
    emitted = [command for command, _ in recorder.calls if "scripts.emit_metadata" in command]
    assert len(emitted) == 1 and emitted[0][-1].endswith("zeta.yaml")


def test_drift_fails_the_run(monkeypatch, tmp_path):
    result, _, _ = _run(monkeypatch, tmp_path, "--check", fail_when="scripts.emit_metadata")

    assert result.exit_code == 1
    assert "0 of 2" in result.output


def test_a_folder_that_was_there_before_is_left_alone(monkeypatch, tmp_path):
    """The environments folder may hold anything, a checkout named like a plugin included."""
    theirs = tmp_path / "envs" / "alpha"
    theirs.mkdir(parents=True)
    (theirs / "work.txt").write_text("not ours", encoding="utf-8")

    result, _, _ = _run(monkeypatch, tmp_path, "--check")

    assert result.exit_code == 0, result.output
    assert (theirs / "work.txt").read_text(encoding="utf-8") == "not ours"
    assert [path.name for path in (tmp_path / "envs").iterdir()] == ["alpha"]


def test_every_run_builds_its_own_environment_and_removes_it(monkeypatch, tmp_path):
    """Two runs at once must not share an environment, and none is left behind."""
    result, recorder, _ = _run(monkeypatch, tmp_path, fail_when="cuvis-ai-zeta @")
    first = [command[-1] for command, _ in recorder.calls if command[:2] == ["uv", "venv"]]

    monkeypatch.undo()
    (tmp_path / "second").mkdir()
    again, second_recorder, _ = _run(monkeypatch, tmp_path / "second")
    second = [command[-1] for command, _ in second_recorder.calls if command[:2] == ["uv", "venv"]]

    assert result.exit_code == 1 and again.exit_code == 0
    assert len(set(first)) == 2 and set(first).isdisjoint(second)
    assert list((tmp_path / "envs").iterdir()) == []


def test_a_scratch_folder_that_cannot_be_removed_is_named(monkeypatch, tmp_path):
    """A folder with a file still open stays behind on Windows; the run says which one."""
    monkeypatch.setattr(helper.shutil, "rmtree", lambda *args, **kwargs: None)

    result, _, _ = _run(monkeypatch, tmp_path, "--check", "--plugin", "zeta")

    assert result.exit_code == 0, result.output
    (left,) = (tmp_path / "envs").iterdir()
    assert f"Could not remove {left}" in result.output
