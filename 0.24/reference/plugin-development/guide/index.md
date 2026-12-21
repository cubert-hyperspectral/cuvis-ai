# Plugin Development Guide

This guide covers the minimum structure needed to build a cuvis-ai plugin that can be loaded through a manifest.

## Required Structure

```text
my-plugin/
├── pyproject.toml
├── my_plugin/
│   ├── __init__.py
│   └── node/
│       ├── __init__.py
│       └── custom_node.py
└── tests/
    └── test_custom_node.py
```

- `pyproject.toml` is required because plugin dependency installation reads project metadata from it.
- Export node classes from import paths that can be listed in a manifest `capabilities:` section.

## Minimal `pyproject.toml`

```toml
[project]
name = "cuvis-ai-my-plugin"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "cuvis-ai-core>=0.1.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

## Node Requirements

- Inherit from `cuvis_ai_core.node.node.Node`.
- Define `INPUT_SPECS` and `OUTPUT_SPECS`.
- Implement `forward()`.
- Pass serializable constructor arguments through `super().__init__(...)`.
- Declare pretrained weights in a side-effect-free `weights.py` (`WEIGHTS`, a tuple of `cuvis_ai_schemas.plugin.PluginWeightEntry` rows pinned to a `cubert-gmbh` mirror) that the package registers with `ModelWeights.register` at import, and load them through `ModelWeights.resolve()` or `ModelWeights.materialize()` from `cuvis_ai_core.data.model_weights` instead of hardcoding an upstream repo id. cuvis-ai's `emit_metadata` projects the tuple into the plugin manifest's `weights:` block, so the offline child runtime and CuvisNEXT find what `download-model` provisioned (see [Model Weights](https://docs.cuvis.ai/latest/workflows/model-weights/index.md)).

## Manifest for Local Development

```yaml
# my_plugin.yaml (one file per plugin)
name: my_plugin
path: "../my-plugin"
capabilities:
  - class_name: my_plugin.node.custom_node.CustomNode
```

Relative paths resolve from the manifest file location, not from the current shell directory.

## Manifest for a Tagged Release

```yaml
# my_plugin.yaml
name: my_plugin
repo: "https://github.com/your-org/cuvis-ai-my-plugin.git"
tag: "v0.1.0"
capabilities:
  - class_name: my_plugin.node.custom_node.CustomNode
```

Each `capabilities` entry needs at least `class_name` (a fully-qualified path); it may also carry palette metadata (`category`, `tags`, `icon_svg`, `input_specs`, `output_specs`, `doc_summary`, `hparams`). See [Plugin System Overview](https://docs.cuvis.ai/latest/reference/plugin-development/overview/index.md).

## Hyperparameter specs (`hparams`)

The palette metadata of an entry is written by a tool, not by hand. cuvis-ai-core's `scripts.emit_metadata` imports each node class a manifest names and writes the entry from it, including `hparams`: one hyperparameter spec per constructor parameter, in signature order.

```yaml
capabilities:
  - class_name: my_plugin.node.custom_node.CustomNode
    hparams:
      threshold: {type: float, default: 0.5, min: 0.0, max: 1.0, description: Score cutoff.}
      mode: {type: enum, default: fast, choices: [fast, exact]}
      labels: {type: int, list: true, nullable: true}
```

What the tool reads from the class:

- The type comes from the annotation: `int`, `float`, `bool`, `str`, a `Literal[...]` or an `Enum` (type `enum` with its values as choices), a list, sequence or tuple of one of those (`list: true`). Anything else that JSON can carry is type `json`.
- The default comes from the signature. A hyperparameter without one is `required`; a default of `None` makes it `nullable`, and such a spec carries no `default` key (`labels` above): its default is `None`.
- The description is the first paragraph of the hyperparameter's entry in the docstring of the class or of `__init__` (numpy `Parameters` or Google `Args:`).
- Hyperparameters of a base class are included while the subclass passes `**kwargs` on, except the ones the subclass sets itself in its `super().__init__(...)` call.

Two class attributes steer the result where the signature cannot:

```python
class CustomNode(Node):
    # Never offered: the constructor accepts it through **kwargs but this class ignores it.
    HPARAM_EXCLUDE = ("legacy_scale",)
    # Per hyperparameter: description, min, max, choices. Choices turn a str, int or float
    # hyperparameter into an enum.
    HPARAM_SPECS = {
        "threshold": {"min": 0.0, "max": 1.0},
        "kernel": {"choices": ["linear", "rbf"]},
    }
```

State a range or a set of choices only where building the node refuses a value outside it, and state every one. Check a parameter when the node is built, not when it first runs: a value that torch or a drawing library would refuse on the first batch is refused by the constructor, so that the limit can be declared. Two tests hold the declarations for the built-in nodes (`tests/plugins/test_builtin_manifest_sync.py`). One builds each node on its declared bounds and choices and expects the next value out to be refused. The other sets each hyperparameter to a few values its spec admits (0, -1, 1.5, an unknown word) and expects the node to build. A bound on a list hyperparameter holds for each item, and both tests move one item of the list. Bounds are inclusive, so a check such as `0 < x` on a float has no entry; such a hyperparameter, like one bound to another hyperparameter or to a format, gets a row with the reason in that test's `REFUSED_WITHIN_SPEC` table. Keep one text per hyperparameter: an `HPARAM_SPECS` description wins over the docstring entry. `HPARAM_EXCLUDE` cannot name a hyperparameter without a default, since nobody could pass it then.

Regenerate a manifest after the node classes changed:

```bash
# this repository's own manifests, from the checkout (the tool writes YAML with ruamel.yaml,
# which cuvis-ai-core lists in its dev extra only)
uv run --with ruamel.yaml python -m scripts.emit_metadata --strict --manifest cuvis_ai/configs/plugins/cuvis_ai_builtin.yaml

# an external plugin: installs the plugin at its pinned tag in a scratch environment first
uv run python -m scripts.regenerate_plugin_manifests --plugin sam3
```

`--strict` fails on a class that does not import and on a hyperparameter that cannot be described. With `--check` nothing is written and a difference fails the run; CI does that for every plugin manifest whose repository is public (`.github/workflows/weights_compat.yml`). The specs of an external plugin are what its code at the pinned tag gives. A wrong description or range is corrected in the plugin and arrives with its next release, not by editing the manifest.

## Optional heavy dependencies

A node plugin with an optional backend (TensorRT for `RFDETRSegmenter`, a download of about 2.5 GB) keeps it behind a pip extra of its own `pyproject.toml` (`[project.optional-dependencies]`) and lets a second, minimal manifest request it with a manifest-level `extras:` (cuvis-ai-schemas 0.13.0, cuvis-ai-core 0.18.1). cuvis-ai ships it as `cuvis_ai/configs/plugins/rfdetr_tensorrt.yaml`:

```yaml
# rfdetr_tensorrt.yaml without its header and the generated node metadata:
# the same package as the plain `rfdetr` manifest, one node, one extra
name: rfdetr_tensorrt
repo: "https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr.git"
tag: "v0.7.0"
package_name: "cuvis-ai-rfdetr"   # a git variant needs it: the composer merges manifests by package
extras: [tensorrt]
capabilities:
  - class_name: cuvis_ai_rfdetr.node.rfdetr_segmenter.RFDETRSegmenter
```

- A manifest's `extras` are installed whenever that manifest is in the pipeline's plugin set, united with the selected data module's extras (a `kind: data_module` entry's `extras` apply only to the run that selects that module). Names are PEP 508 extras normalised per PEP 685; a duplicate after normalisation is rejected by the schema.
- Manifests that install one package (the same canonical `package_name`, the same repo and tag or the same path) merge into one requirement, `cuvis-ai-rfdetr[tensorrt]`. The same package from two different sources fails the compose naming both manifests.
- A pipeline that needs the backend lists **both** manifests, `plugins: [rfdetr, rfdetr_tensorrt]`. Warm-child reuse in the gRPC server compares manifest names: a child composed for both serves a plain `[rfdetr]` pipeline, a child composed for the variant alone does not.
- A pipeline for a Jetson (Linux aarch64) lists only `rfdetr`. There the `tensorrt` extra asks for `tensorrt-cu13`, which PyPI has no aarch64 wheels for, so a compose with `rfdetr_tensorrt` fails in `uv` with an error about that package.
- An extra the package does not declare fails the compose right after `uv lock` (uv itself only warns) with the extras the lock resolved; a git variant without `package_name` fails uv's metadata check (`Package metadata name ... does not match given name`).

Where a node goes depends on whether it can be built without the extra. `RFDETRSegmenter` runs on torch without TensorRT, so it stays in the plain manifest and the variant lists it again. With two providers, `suggest-plugins-fix` reports `RFDETRSegmenter` as ambiguous and suggests nothing for a pipeline that uses it, so such a pipeline gets its `plugins:` list by hand. The RF-DETR training nodes cannot be built without the `train` extra, so they live only in the variant, `rfdetr_train.yaml`: a pipeline that lists only `rfdetr` then fails at load and names the missing classes, instead of composing an environment without the extra and failing when the node is built. One provider per node also keeps `suggest-plugins-fix` unambiguous. A training-only pipeline lists `rfdetr_train` alone; one that also uses another RF-DETR node lists both.

To see what a pipeline will install before any compose:

```bash
uv run provision --pipeline-path my_pipeline.yaml --plugins-dir configs/plugins
# uv pip install 'cuvis-ai-rfdetr[tensorrt] @ git+https://github.com/cubert-hyperspectral/cuvis-ai-rfdetr.git@v0.7.0'
```

The server logs the same merged requirement when it composes (`Composing for cuvis-ai-rfdetr[tensorrt]`), and the composed entry's `env_desc.md` records the plugin set.

## Dependency resolution in composed child environments

When the orchestrated gRPC server runs a pipeline, it composes an isolated child environment from the declared plugin manifests (see [Cache and Isolation](https://docs.cuvis.ai/latest/reference/plugin-development/overview/#cache-and-isolation)). Dependency resolution in that environment follows a few rules worth knowing before you publish a plugin:

- **Plugins cannot influence resolver configuration.** The composer owns the child environment's `pyproject.toml`; a plugin contributes only its package as a requirement. Its declared dependencies and version floors still constrain what resolves, but it cannot add indexes or sources. The manifest-level knobs are two pip-extras lists: `extras` on a `kind: data_module` capability, installed for a run that selects that module, and the manifest's own `extras`, installed whenever the manifest is in a pipeline's plugin set (see [Optional heavy dependencies](#optional-heavy-dependencies)).
- **Torch mirrors the host.** As of cuvis-ai-core 0.12.1 the composed child environment mirrors the composing host's installed torch build: the exact `torch` / `torchvision` versions are pinned, and the matching PyTorch wheel index (`cpu`, `cuNNN`, `rocm`, or `xpu`) is emitted with `explicit = true`, so the child resolves the same accelerator build the host runs.
- **Host edge cases.** A host with no torch installed leaves children resolving transitive torch from PyPI (CPU wheels on Windows). A host torch whose local version tag is unrecognized, or mixed across `torch` and `torchvision`, gets its versions pinned without an index, so the child's resolution fails with a no-candidates error; fix the host environment in that case.
- **Floors above the host fail fast.** A plugin whose torch floor is above the host's installed torch fails composition outright. Keep torch floors as low as the plugin genuinely needs.
- **`[tool.uv.sources]` and `[[tool.uv.index]]` do travel from git and path dependencies.** uv reads those tables from a git- or path-sourced dependency's `pyproject.toml` while resolving the consumer; only registry wheels are immune. An unscoped `torch = { index = "pytorch-cu128" }` in a plugin therefore reaches every composed child environment and collides with the host-mirrored index on any host that is not cu128 (`Requirements contain conflicting indexes for package torch`, seen on a Jetson Thor with cu130). Keep a development-only CUDA pin scoped to a dependency group that only the plugin's own checkout installs: `[dependency-groups] cuda = ["torch", "torchvision"]`, `[tool.uv] default-groups = ["dev", "cuda"]`, and `torch = { index = "pytorch-cu128", group = "cuda" }`. Consumers never install a dependency's groups, so the pin binds nothing outside that checkout.

## Verification

Use `uv` for local validation:

```bash
uv run pytest tests/ -q

# Dev-mode check: load the manifest directly and list the registered plugins
uv run python -c "from cuvis_ai_core.utils.node_registry import NodeRegistry; r=NodeRegistry(); r.register_plugin('plugins.yaml'); print(r.list_plugins())"

# End-to-end: run a pipeline that declares `plugins: [my_plugin]`
uv run restore-pipeline --pipeline-path <pipeline>.yaml --plugins-dir <dir-with-manifest>
```

## Release Notes

- Tag releases with semver-style Git tags such as `v0.1.0`.
- Keep `capabilities` stable across patch releases unless you are intentionally making a breaking change.
- Test the tagged manifest before referencing it from this repo.

See [Plugin System Overview](https://docs.cuvis.ai/latest/reference/plugin-development/overview/index.md) for loader behavior and [Plugin Nodes](https://docs.cuvis.ai/latest/catalogs/nodes/index.md) for end-user loading examples.
