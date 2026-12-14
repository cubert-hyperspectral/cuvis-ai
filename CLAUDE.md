# cuvis-ai

The **node library** of the Cuvis.AI ecosystem, built on `cuvis-ai-core`. Ships the
concrete processing nodes (channel selectors/mixers, false-RGB, normalization, anomaly
detectors, spectral angle mapper, conversion/decision nodes, mask/compositing ops, video and
JSON writers, visualization helpers) plus ready-to-run pipeline and plugin configs.

## Part of the Cuvis.AI ecosystem

`cuvis-ai-schemas` (contracts) → `cuvis-ai-core` (framework) → **`cuvis-ai`** (this repo:
nodes + CLIs) → plugins. Datasets live on Hugging Face
(<https://huggingface.co/cubert-gmbh>); `cuvis-ai-agentic-skills` = private/internal Claude Code
plugin (local checkout only, not published or referenced from public docs);
`dev-docs` = internal ticket docs.

## Layout

- `cuvis_ai/node/` — the node library (one module per family; `anomaly/`, `deciders/` subdirs).
- `cuvis_ai/configs/` — `pipeline/`, `plugins/`, `training/`, `trainrun/`, `data/` YAML manifests
  (packaged with the library so `CONFIG_ROOT` resolves on a pip install, not just a source checkout).
- `tests/` — pytest suite; `tools/` — helper scripts.
- `scripts/` — top-level CLIs (stub generator, pipeline renderers). PEP 420 **namespace package**
  (no `__init__.py`) so it merges with `cuvis-ai-core`'s `scripts/`; register CLIs as `scripts.<mod>:main`.

## Build & test

- Install: `uv sync` (use `uv`, never bare `pip`).
- Tests: `uv run pytest`. Nodes are tested with **pure-tensor mocking** — no heavy model downloads.
- Docs: `uv run mkdocs build --strict` (Material + gen-files node catalog + llmstxt; needs the `docs` extra).
- CLI entry points: `restore-pipeline`, `restore-trainrun`, `dataset`, `create-stubs`.
- Enable hooks once: `git config core.hooksPath .githooks`.
  - **pre-commit**: strips notebook video outputs, `ruff format`, `ruff check --fix`, re-stages.
  - **pre-push**: `uv sync --all-extras` → notebook-video check → `ruff format` → `ruff check --fix`
    → `interrogate cuvis_ai/ --fail-under 95` (docstring coverage) → `pytest -m "not slow and not gpu"`.
- **Pre-push gotcha:** the `uv sync --all-extras` step uninstalls editable deps not listed in
  `pyproject.toml` (e.g. `cuvis-ai-ui`, local experiment packages). Push from a clean venv, or
  re-install editables afterward.

## Plugins

- Each external plugin has a bare manifest at `cuvis_ai/configs/plugins/<name>.yaml` (one file = one plugin):
  an explicit `name:` (never derived from the filename), a source (`path:` or `repo:` + `tag:`), and a
  `capabilities:` list of `class_name` entries (optional `category` / `tags` / `icon_svg` / port specs;
  a `kind: data_module` entry instead carries `data_module_name` + `extras`).
  `cuvis_ai/configs/plugins/cuvis_ai_builtin.yaml` exposes this repo's own nodes the same way.
- One package may have variant manifests that ask for a pip extra with a top-level `extras:`, with the same
  source and `package_name` (`cuvis_ai_onnx`, `rfdetr_train`); see "Optional heavy dependencies" in
  `docs/reference/plugin-development/guide.md` for when a node moves to the variant.
- Pipelines reference plugins by **bare name only** — a top-level `plugins:` list (e.g.
  `- cuvis_ai_builtin`, `- sam3`). Each name resolves to a manifest in the plugins directory; there
  are no inline or catalog refs.
- Load a pipeline against a plugins directory with `--plugins-dir` (`--plugins-path` was removed).
- Dependency floors are pinned in `pyproject.toml`; the `dep_compat` / `registry_compat` CI
  workflows keep those floors compatible with the published plugin release tags — bump with care.

## Data layer

- cuvis-ai pins **no** `cuvis` SDK. cu3s/cu3 I/O (and `tiff_paired`) live in the
  `cuvis-ai-dataloader` plugin (`[cu3s]` extra); its manifest ships at
  `cuvis_ai/configs/plugins/cuvis_ai_dataloader.yaml`.
- `restore-pipeline` picks data with `--data-module <name>` + repeatable `--data-arg key=value`
  (no `--cu3s-file-path` / `--processing-mode`). It runs **in-process**, so the env must have the
  data plugin installed for a cu3s run; the gRPC orchestrator composes a child env per run instead.
- Trainrun `data:` is `{data_module, splits, params}` with a **selector** split model
  (`{kind: file_indices, source, ids}`), not flat `train_ids`. `SingleCu3sDataset` /
  `SingleCu3sDataModule` are gone (now `Cu3sDataModule` in `cuvis_ai_dataloader`).

## Key patterns for nodes

- Inherit `cuvis_ai_core.node.Node`; define `INPUT_SPECS`/`OUTPUT_SPECS` as class dicts of
  `PortSpec` (`shape=(-1, ...)` for dynamic dims; mark fan-in ports `variadic`). Call
  `super().__init__(**params, **kwargs)` last.
- Register a plugin/package via `NodeRegistry().auto_register_package("pkg.node")` in the
  package `__init__.py`.

## Conventions

- ruff line length **100**.
- New node classes omit the `Node` suffix (e.g. `SpectralAngleMapper`).
- Anomaly nodes expose `scores: [B,H,W,1]` + `anomaly_score: [B]` — never `anomaly_map` / `image_score`.
- No Jira IDs / "Phase N" / migration tags in shipped code, comments, or docstrings.
- No Claude/AI mentions or `Co-Authored-By` trailers in commit messages.
- See `CONTRIBUTING.md` for the full contributor workflow.
- Words: `GLOSSARY.md` defines the terms of cuvis-ai, cuvis-ai-core and cuvis-ai-schemas; prose, docs and
  new names use them (existing code names stay).

<!-- codegraph:start -->
## Code graph (codegraph)

This repo is indexed locally with [codegraph](https://github.com/colbymchenry/codegraph) (MIT). The
index lives in `.codegraph/` inside each checkout, and git ignores it.

Setup, once per machine:

- `npm i -g @colbymchenry/codegraph@1.6.7`
- set `DO_NOT_TRACK=1` as a user environment variable, so codegraph sends no telemetry
- register `codegraph serve --mcp --no-telemetry` as an MCP server named `codegraph` in your MCP
  client, with `DO_NOT_TRACK=1` and `CODEGRAPH_MCP_TOOLS=explore,node,search,callers,impact` in its
  environment (without that list the server offers only `codegraph_explore`)
- in each checkout or worktree: `codegraph init --local-only`

Use it like this:

- Before editing a function, class or method, run `codegraph impact <symbol>` (MCP tool
  `codegraph_impact`) and look at its dependents. Before a commit, do the same for the symbols your
  diff touches.
- The MCP server keeps the index of its own checkout fresh. Before a CLI query, or an MCP query on
  another checkout, run `codegraph sync` in that checkout.
- `codegraph callers <symbol>` lists the call sites. Renames go through it plus a text search;
  codegraph has no rename tool.
- `codegraph explore "<question>"` answers questions about how a part of the code works.
- codegraph does not see QML usage, gRPC calls between repos, or class names written as strings in
  YAML pipelines and manifests. Use grep for those.
- Zero callers does not prove a symbol is unused. Confirm with grep before deleting anything.
- Without codegraph installed, do the same checks with grep.
<!-- codegraph:end -->
