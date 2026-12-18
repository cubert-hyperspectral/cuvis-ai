"""Regenerate the node metadata of external plugin manifests from the plugins themselves.

A plugin manifest under ``cuvis_ai/configs/plugins/`` lists the plugin's nodes with their
ports, tags, icon and hyperparameter specs (``hparams``). cuvis-ai-core's
``scripts.emit_metadata`` writes that block from the live node classes, so it needs the
plugin installed. This helper does that for every manifest that names a plugin by ``repo`` and
``tag``: it builds one scratch environment per plugin (the plugin at its pinned tag, CPU
torch, the chosen cuvis-ai-core), runs ``emit_metadata --strict`` in it and reports how many
manifests went through.

Left out: manifests with a local ``path`` source, manifests without a node entry, and this
repository's own manifests (``package_name: cuvis-ai``), which are regenerated from the
checkout with ``python -m scripts.emit_metadata``.

With ``--check`` nothing is written: the run fails when a committed manifest differs from what
its plugin gives. ``.github/workflows/weights_compat.yml`` runs that for every plugin whose
repository is public.

Two manifests take more than a public clone, so a run over all of them reports them as
failed unless they are handled. cuvis-ai-wafer-thickness is a private repository: its run
needs access to it. The patchcore manifest leaves the plugin's weights block out on purpose
(its header says why): ``--check`` reports that as drift, and a run without ``--check``
writes the block, which has to come out again before the manifest is committed.

The adaclip manifest leaves its weights out as well (gated mirrors), but it is still checked:
``WEIGHTS_MODULE_OVERRIDES`` points emit_metadata at a weights module that does not exist,
so the weights comparison is skipped and the node metadata is still checked and written.

The steervit manifest carries the plugin's weights without its research-use original:
``COMMERCIAL_WEIGHTS_MODULES`` points emit_metadata at ``scripts/commercial_weights_steervit.py``,
which keeps the plugin's rows whose license allows commercial use, so every other row is still
compared and written. That module imports the plugin and is found only from the repository root.

``EXTRAS_NOT_INSTALLED`` names extras a manifest asks for that its environment here leaves out.
rfdetr_tensorrt is regenerated without TensorRT that way. CI has no job for it: it would build
the rfdetr environment again for the same RFDETRSegmenter entry, which
``tests/plugins/test_rfdetr_manifest_sync.py`` keeps equal to the one in rfdetr.yaml.

What a manifest says about a hyperparameter is what the plugin's code at the pinned tag says.
A wrong or missing description, range or choice is corrected in the plugin and arrives with
its next release, never by editing the manifest by hand: the check would report it as drift.

Usage, from the repository root::

    uv run python -m scripts.regenerate_plugin_manifests
    uv run python -m scripts.regenerate_plugin_manifests --plugin sam3 --check
    uv run python -m scripts.regenerate_plugin_manifests --core ../cuvis-ai-core
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

import click
import yaml

PLUGINS_DIR = Path("cuvis_ai/configs/plugins")
LOCK = Path("uv.lock")
_OWN_PACKAGE = "cuvis-ai"
_CORE_PACKAGE = "cuvis-ai-core"

# Manifests that leave the plugin's weights block out on purpose and are still checked. Each
# names a weights module the plugin does not have: emit_metadata then skips the weights
# comparison and checks the node metadata alone.
WEIGHTS_MODULE_OVERRIDES = {
    "adaclip": "cuvis_ai_adaclip.manifest_omits_weights",  # gated mirrors, see its header
}

# Manifests that carry only the plugin's rows whose license allows commercial use. Each names a
# module of this repository's scripts/ that emit_metadata reads instead of the plugin's own
# weights module. It imports the plugin, so only the plugin's environment loads it, and it is
# found there because the environment runs from the repository root, where scripts/ merges with
# cuvis-ai-core's scripts namespace.
COMMERCIAL_WEIGHTS_MODULES = {
    "steervit": "scripts.commercial_weights_steervit",  # the original checkpoint: research use
}

# Extras a manifest asks for that its environment here leaves out, because its node classes
# import them only when they run and emit_metadata only imports and reads the classes. A
# regeneration of rfdetr_tensorrt then downloads no TensorRT (about 2.5 GB).
EXTRAS_NOT_INSTALLED = {
    "rfdetr_tensorrt": ("tensorrt",),
}


def extra_name(extra: str) -> str:
    """An extra's name normalised per PEP 685 (``TensorRT`` and ``tensor_rt`` read as one).

    The same rule as ``packaging.utils.canonicalize_name``; the drift workflow runs this helper
    with click and pyyaml only.
    """
    return re.sub(r"[-_.]+", "-", extra).lower()


@dataclass(frozen=True)
class Pin:
    """The release of a plugin that a manifest names."""

    name: str
    package: str
    repo: str
    tag: str
    extras: tuple[str, ...] = ()

    @property
    def requirement(self) -> str:
        """The pip requirement that installs the plugin at its tag, with the manifest's extras."""
        extras = f"[{','.join(self.extras)}]" if self.extras else ""
        return f"{self.package}{extras} @ git+{self.repo}@{self.tag}"


def read_pin(manifest_path: Path) -> Pin | None:
    """Return the pinned release of a manifest, or None when no plugin environment applies.

    None for a manifest with a local ``path`` source, for one without a node entry, and for
    this repository's own manifests. A git manifest may leave ``package_name`` out: the
    package is then called like the plugin. A release that is named by half, a ``repo``
    without a ``tag`` or the reverse, is a mistake in the manifest and raises ``ValueError``:
    left out, it would drop from the check without a word. The manifest's ``extras`` go into
    the requirement, except those ``EXTRAS_NOT_INSTALLED`` names for it; anything but a list of
    names raises ``ValueError`` (a bare ``train`` would otherwise become the extras ``t``,
    ``r``, ``a``, ``i``, ``n``).
    """
    document = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    if document.get("path"):
        return None  # a local source, also while the release it stands in for is still named
    repo, tag = document.get("repo"), document.get("tag")
    if bool(repo) != bool(tag):
        missing = "tag" if repo else "repo"
        raise ValueError(
            f"{manifest_path.name}: a release needs a repo and a tag; this manifest has no {missing}"
        )
    package = document.get("package_name") or document.get("name")
    if not (package and repo and tag) or package == _OWN_PACKAGE:
        return None
    capabilities = document.get("capabilities") or []
    if not any(entry.get("kind", "node") == "node" for entry in capabilities):
        return None
    extras = document.get("extras") or []
    if not isinstance(extras, list) or not all(isinstance(e, str) for e in extras):
        raise ValueError(
            f"{manifest_path.name}: extras must be a list of names, such as [train]; got {extras!r}"
        )
    left_out = {extra_name(e) for e in EXTRAS_NOT_INSTALLED.get(manifest_path.stem, ())}
    extras = tuple(extra for extra in extras if extra_name(extra) not in left_out)
    return Pin(name=manifest_path.stem, package=package, repo=repo, tag=tag, extras=extras)


def external_node_manifests(plugins_dir: Path | None = None) -> list[Pin]:
    """Every manifest of the plugins directory that a plugin environment regenerates."""
    pins = (read_pin(path) for path in sorted((plugins_dir or PLUGINS_DIR).glob("*.yaml")))
    return [pin for pin in pins if pin is not None]


def locked_core_version(lock: Path | None = None) -> str:
    """The cuvis-ai-core version that ``uv.lock`` pins."""
    lock = lock or LOCK
    packages = tomllib.loads(lock.read_text(encoding="utf-8")).get("package", [])
    for package in packages:
        if package.get("name") == _CORE_PACKAGE:
            return str(package["version"])
    raise click.ClickException(f"{lock} does not lock {_CORE_PACKAGE}.")


def core_requirement(core: str | None, lock: Path | None = None) -> str:
    """The pip requirement for cuvis-ai-core: a checkout, a version, or the locked version."""
    if core is None:
        return f"{_CORE_PACKAGE}=={locked_core_version(lock)}"
    # A path is taken as it was given: a space can be part of a folder name.
    checkout = Path(core)
    if core.strip() and (checkout / "pyproject.toml").is_file():
        return f"{_CORE_PACKAGE} @ {checkout.resolve().as_uri()}"
    # A version starts with a digit, or with a "v" before it; anything else is a mistyped path.
    version = core.strip()
    looks_like_a_version = (
        re.match(r"[vV]?\d", version) and "/" not in version and "\\" not in version
    )
    if not looks_like_a_version or checkout.is_dir():
        raise click.ClickException(
            f"--core {core!r} is neither a checkout (a folder with a pyproject.toml) nor a version."
        )
    return f"{_CORE_PACKAGE}=={version}"


def _environment_python(environment: Path) -> Path:
    """The interpreter of a virtual environment on this platform."""
    if sys.platform == "win32":
        return environment / "Scripts" / "python.exe"
    return environment / "bin" / "python"


def _regenerate(pin: Pin, *, core: str, envs_dir: Path, python: str, check: bool) -> bool:
    """Build the plugin's environment and run emit_metadata in it; False when a step fails.

    The environment sits in a folder this call makes and removes again, so nothing that was
    in ``envs_dir`` before is touched and two runs at once never share an environment.
    """
    workspace = Path(tempfile.mkdtemp(prefix=f"{pin.name}-", dir=envs_dir))
    environment = workspace / "env"
    interpreter = _environment_python(environment)
    emit = [str(interpreter), "-m", "scripts.emit_metadata", "--strict"]
    if check:
        emit.append("--check")
    weights_module = WEIGHTS_MODULE_OVERRIDES.get(pin.name) or COMMERCIAL_WEIGHTS_MODULES.get(
        pin.name
    )
    if weights_module:
        emit += ["--weights-module", weights_module]
    emit += ["--manifest", str(PLUGINS_DIR / f"{pin.name}.yaml")]
    steps = [
        ["uv", "venv", "--python", python, str(environment)],
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(interpreter),
            pin.requirement,
            core,
            "ruamel.yaml",
        ],
        emit,
    ]
    # CPU wheels of torch: the node classes are only imported and read, never run.
    env = {**os.environ, "UV_TORCH_BACKEND": "cpu"}
    if pin.name in COMMERCIAL_WEIGHTS_MODULES:
        # emit_metadata reads a weights module it cannot find as "the plugin has no weights" and
        # skips the comparison, so the repository root goes on the path explicitly instead of
        # relying on `python -m` adding the working directory.
        env["PYTHONPATH"] = os.pathsep.join(
            part for part in (str(Path.cwd()), os.environ.get("PYTHONPATH")) if part
        )
    try:
        return all(subprocess.run(step, env=env, check=False).returncode == 0 for step in steps)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
        if workspace.exists():
            # A file still open in the folder keeps it on Windows; the result stands.
            click.echo(f"Could not remove {workspace}; delete it by hand.", err=True)


@click.command(name="regenerate-plugin-manifests")
@click.option(
    "--plugin",
    "plugins",
    multiple=True,
    help="Manifest name without .yaml; repeatable. Default: every external node manifest.",
)
@click.option("--check", is_flag=True, help="Write nothing; fail when a manifest has drifted.")
@click.option(
    "--core",
    default=None,
    help="cuvis-ai-core as a version or a path to a checkout. Default: the version in uv.lock.",
)
@click.option(
    "--envs-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Where the per-plugin environments are built. Default: a folder in the temp directory.",
)
@click.option("--python", default="3.11", show_default=True, help="Python of the environments.")
def main(
    plugins: tuple[str, ...], check: bool, core: str | None, envs_dir: Path | None, python: str
) -> None:
    """Regenerate, or with --check verify, the external plugin manifests."""
    try:
        known = {pin.name: pin for pin in external_node_manifests()}
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    unknown = [name for name in plugins if name not in known]
    if unknown:
        raise click.ClickException(
            f"No external node manifest named {', '.join(unknown)}. Known: {', '.join(known)}."
        )
    selected = [known[name] for name in dict.fromkeys(plugins)] or list(known.values())
    requirement = core_requirement(core)
    envs_dir = envs_dir or Path(tempfile.gettempdir()) / "cuvis-ai-plugin-envs"
    envs_dir.mkdir(parents=True, exist_ok=True)

    failed: list[str] = []
    for pin in selected:
        click.echo(f"{pin.name}: {pin.package} {pin.tag} with {requirement}")
        if not _regenerate(pin, core=requirement, envs_dir=envs_dir, python=python, check=check):
            failed.append(pin.name)

    verb = "in sync" if check else "regenerated"
    click.echo(f"{len(selected) - len(failed)} of {len(selected)} manifests {verb}.")
    if failed:
        click.echo(f"Failed: {', '.join(failed)}", err=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
