Status: Needs Review

This page has not been reviewed for accuracy and completeness. Content may be outdated or contain errors.

______________________________________________________________________

# Contributing Guide

Welcome to the cuvis-ai community! We're excited to have you contribute to our open-source hyperspectral image analysis framework.

## Introduction & Philosophy

cuvis-ai is built on the principle of community-driven open source development. We believe the best software is created through collaboration and diverse perspectives. Cubert GmbH is committed to fostering an open, inclusive, and positive community where everyone can contribute meaningfully.

### Primary Contribution Path: Plugins

The **recommended way** to extend cuvis-ai is through the **plugin system**. By creating plugins in your own repository, you can:

- Maintain independent version control and release cycles
- Manage your own dependencies without affecting the core framework
- Share your work with the community through the central plugin registry
- Keep your proprietary algorithms separate while still integrating with cuvis-ai pipelines

### Secondary Path: Built-in Nodes

Contributing directly to the core framework is also valuable for:

- Core functionality improvements
- General-purpose nodes that benefit all users
- Performance optimizations to the framework itself

Built-in contributions require more rigorous review and integration testing, but they become part of the official cuvis-ai distribution.

______________________________________________________________________

## Ways to Contribute

### 🔌 Plugin Nodes (Recommended)

**What:** Create custom nodes in your own repository that extend cuvis-ai functionality.

**When to use:** When you want to add domain-specific algorithms, experimental methods, or proprietary techniques.

**How:**

1. Follow the [Plugin Development Guide](https://docs.cuvis.ai/latest/reference/plugin-development/guide/index.md) to create your plugin
1. Implement nodes inheriting from `cuvis_ai_core.node.Node`
1. Test with cuvis-ai pipelines using local plugin loading
1. Publish to GitHub and submit to the central registry (see [Plugin Contribution Workflow](#plugin-contribution-workflow) below)

**Benefits:** Independent versioning, faster development cycles, easier maintenance, community sharing.

### 🏗️ Built-in Nodes

**What:** Contribute nodes directly to the cuvis-ai core codebase.

**When to use:** When your node provides general-purpose functionality that benefits all users.

**How:**

1. Follow the [Add Built-in Node Guide](https://docs.cuvis.ai/latest/reference/contributing/add-builtin-node/index.md)
1. Submit a pull request with comprehensive tests
1. Undergo code review and integration testing

**Requirements:** Must follow core coding standards, include thorough documentation, pass all tests.

### 📖 Documentation

Improve guides, tutorials, API documentation, or fix typos. Documentation PRs are always welcome!

### 🐛 Bug Reports

Found a bug? [Open an issue](https://github.com/cubert-hyperspectral/cuvis-ai/issues) with:

- Clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- Environment details (OS, Python version, CUDA version)
- Minimal code example demonstrating the bug

### 💡 Feature Requests

Have an idea for improvement? [Open a discussion](https://github.com/cubert-hyperspectral/cuvis-ai/discussions) to:

- Describe the feature and its use case
- Explain why it would benefit the community
- Discuss potential implementation approaches

______________________________________________________________________

## Plugin Contribution Workflow

This section describes the **complete process** for contributing a plugin to the central registry, making your custom nodes discoverable and usable by the entire cuvis-ai community.

### Step 1: Develop Your Plugin

Follow the comprehensive [Plugin Development Guide](https://docs.cuvis.ai/latest/reference/plugin-development/guide/index.md) to create your plugin from scratch.

**Key requirements:**

- **Node Implementation:** Inherit from `cuvis_ai_core.node.Node`
- **Project Structure:** Create proper `pyproject.toml` with dependencies and metadata
- **Documentation:** Write comprehensive README with usage examples
- **Testing:** Add tests using pytest

**Example plugin structure:**

```text
my-plugin/
├── my_plugin/
│   ├── __init__.py
│   └── nodes/
│       ├── __init__.py
│       └── custom_detector.py  # Your node classes
├── tests/
│   └── test_custom_detector.py
├── pyproject.toml
├── README.md
└── LICENSE
```

**Example node implementation:**

```python
from cuvis_ai_core.node import Node

class CustomDetector(Node):
    """Custom anomaly detector using proprietary algorithm."""

    def __init__(self, threshold: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.threshold = threshold

    def process(self, data):
        # Your implementation here
        return processed_data
```

### Step 2: Test Locally

Before publishing, thoroughly test your plugin with cuvis-ai pipelines.

**Create a local manifest** (`my_plugin.yaml`, one file per plugin):

```yaml
name: my_plugin
path: "../my-plugin"  # Local directory path for development
capabilities:
  - class_name: my_plugin.nodes.CustomDetector
```

**Test with example pipelines:**

```bash
# Test plugin loading
uv run python -c "
from cuvis_ai_core.utils.node_registry import NodeRegistry
registry = NodeRegistry()
registry.register_plugin('my_plugin.yaml')
CustomDetector = NodeRegistry.get('CustomDetector', instance=registry)
print('Plugin loaded successfully!')
"

# Test with full pipeline (the pipeline yaml must declare `plugins: [my_plugin]`;
# a pipeline under cuvis_ai/configs/ resolves against the plugins directory next to it)
uv run restore-pipeline --pipeline-path cuvis_ai/configs/pipeline/my_test_pipeline.yaml
```

**Verify:**

- ✅ All dependencies install correctly
- ✅ Nodes load without errors
- ✅ Nodes work in actual pipelines
- ✅ All tests pass: `pytest tests/`

### Step 3: Publish to GitHub

Prepare your plugin for public distribution.

**Requirements:**

- **Public GitHub repository** (required for central registry)
- **Semantic version tag:** `v1.0.0`, `v0.1.0-beta`, `v2.0.0-rc.1`
- **LICENSE file:** Permissive open source license recommended (MIT, Apache-2.0, BSD)

**Create a comprehensive README** covering: installation (plugins YAML snippet), nodes provided, usage example, dependencies, and license.

**Create Git tag:**

```bash
git tag -a v1.0.0 -m "Initial release"
git push origin v1.0.0
```

### Step 4: Add a Plugin Manifest

Register your plugin with cuvis-ai by adding a dedicated manifest file so users can discover and load it.

**4.1 Fork the cuvis-ai repository**

Navigate to [github.com/cubert-hyperspectral/cuvis-ai](https://github.com/cubert-hyperspectral/cuvis-ai) and click "Fork".

**4.2 Add `cuvis_ai/configs/plugins/<plugin_name>.yaml`**

Create a new file named after your plugin (use [`cuvis_ai/configs/plugins/adaclip.yaml`](https://github.com/cubert-hyperspectral/cuvis-ai/blob/main/cuvis_ai/configs/plugins/adaclip.yaml) as the template):

```yaml
# My Plugin Manifest
#
# Load my_plugin: declare `plugins: [my_plugin]` in the pipeline yaml and point
# the CLI at the plugins directory that holds this manifest:
#   uv run restore-pipeline --pipeline-path <pipeline>.yaml --plugins-dir cuvis_ai/configs/plugins

name: my_plugin
repo: "https://github.com/yourorg/my-plugin.git"
tag: "v1.0.0"  # Your release tag
package_name: "my-plugin"  # the [project].name of the plugin's pyproject.toml
capabilities:
  - class_name: my_plugin.nodes.CustomDetector
  - class_name: my_plugin.nodes.HelperNode  # list all public nodes
```

The ports, tags, icon and hyperparameter specs (`hparams`) of each entry are generated from the node classes, not written by hand. With the tag published, run

```bash
uv run python -m scripts.regenerate_plugin_manifests --plugin my_plugin
```

It installs the plugin at its tag in a scratch environment and fills every entry. Add the plugin to the matrix of `.github/workflows/weights_compat.yml` as well: that job reports when the manifest and the plugin drift apart, and a test fails until the matrix names the new manifest.

**4.3 Add documentation entry**

Edit `docs/reference/plugin-development/overview.md` under the "Community Plugins" section:

```markdown
### Community Plugins

- **[cuvis-ai-adaclip](https://github.com/cubert-hyperspectral/cuvis-ai-adaclip)** - AdaCLIP vision-language anomaly detection
- **[my-plugin](https://github.com/yourorg/my-plugin)** - Brief description of your plugin's functionality and use cases
```

**4.4 (Optional) Add showcase example**

Add a showcase notebook under `notebooks/use_cases/` or a packaged pipeline YAML under `cuvis_ai/configs/pipeline/<plugin-name>/` in this repo with:

- Sample pipeline configuration using your plugin
- Example data or instructions
- README explaining the example

### Step 5: Create Pull Request

Submit your plugin registration for review.

**PR title format:** `plugin: add [my-plugin] to registry`

**PR description should include:** plugin name, repository URL, version, purpose, nodes provided, example usage YAML, testing performed, and dependencies.

**Checklist:**

- Added `cuvis_ai/configs/plugins/<plugin_name>.yaml`
- Added documentation to `docs/reference/plugin-development/overview.md`
- Included LICENSE file
- README has installation and usage examples
- (Optional) Added a showcase notebook or packaged pipeline YAML to this repo

**Add label:** `plugin-contribution`

### Step 6: Review Process

The core team will review your submission (typical turnaround: 3-5 business days). We check YAML syntax validity, successful NodeRegistry loading, licensing, documentation, and tests. All feedback is provided through PR comments.

### Step 7: Post-Acceptance Maintenance

Keep your plugin compatible with new cuvis-ai releases. When releasing new versions, submit PRs to update the `tag:` field in `cuvis_ai/configs/plugins/<plugin_name>.yaml`. Follow [semantic versioning](https://semver.org/).

______________________________________________________________________

## Important Requirements for Plugins

- Only Git tags supported (no branches/commits) for reproducibility
- Valid tag formats: `v1.2.3`, `v0.1.0-alpha`, `2.0.0-rc.1` (semantic versioning)
- Proper `pyproject.toml` with all dependencies declared
- Comprehensive README with usage examples
- Permissive open source license (MIT, Apache-2.0, BSD preferred)
- Loading test passes (NodeRegistry can import all provided classes)

During development, you can use local directory paths (`path: "../my-plugin"`) instead of Git repositories in your `plugins.yaml`.

______________________________________________________________________

## Development Environment Setup

### Prerequisites

- **Python 3.11.5 or newer, below 3.14.** The package installs from Python 3.11.0, but `uv.lock` resolves for 3.11.5 and newer, so `uv sync` in a checkout needs at least that.
- **uv** package manager: [Install instructions](https://github.com/astral-sh/uv)
- **Git** for version control
- **CUDA** (optional, for GPU acceleration)

### Clone and Install

```bash
# Clone the repository
git clone https://github.com/cubert-hyperspectral/cuvis-ai.git
cd cuvis-ai

# Install with all dependencies including dev tools
uv sync --all-extras --dev
```

### Set Up Git Hooks

```bash
pre-commit install
```

### Running Tests

```bash
pytest -v                                      # All tests
pytest --cov=cuvis_ai_core --cov-report=html   # With coverage
```

______________________________________________________________________

## Code Standards

### Style Guide

We follow **PEP 8** with enforcement through **Ruff** (line length: 100, double quotes, 4-space indent). Pre-commit hooks auto-format your code.

### Type Hints

**Type hints are required** for all public functions:

```python
def process_data(
    data: np.ndarray,
    threshold: float = 0.5
) -> tuple[np.ndarray, dict[str, Any]]:
    """Process hyperspectral data."""
    ...
```

### Docstrings

We use **Google-style docstrings**. See the [Docstrings Guide](https://docs.cuvis.ai/latest/reference/contributing/docstrings/index.md) for detailed formatting requirements.

**Example:**

````python
class CustomNode(Node):
    """Brief one-line description.

    More detailed explanation of what the node does,
    its purpose, and how it fits into pipelines.

    Args:
        param1: Description of param1
        param2: Description of param2

    Attributes:
        attribute1: Description of attribute1

    Example:
        ```python
        node = CustomNode(param1=value1)
        result = node.process(data)
        ```
    """
    ...
````

### Testing

All new code requires tests:

- **Unit tests** for individual functions/methods
- **Integration tests** for node interactions
- **Use pytest fixtures** for common setup
- **Aim for 80%+ code coverage**

______________________________________________________________________

## Pull Request Guidelines

### Branch Naming

Use descriptive branch names with prefixes:

- `feature/add-custom-detector` - New features
- `fix/memory-leak-in-pipeline` - Bug fixes
- `docs/update-plugin-guide` - Documentation updates
- `refactor/simplify-node-registry` - Code refactoring

### Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/) style:

```text
type(scope): brief description

Longer explanation if needed (wrap at 72 chars).

- Bullet points for multiple changes
- Use present tense ("add" not "added")
```

**Types:** `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

**Examples:**

```text
feat(nodes): add spectral angle mapper node

docs(plugin-system): update contribution workflow

fix(pipeline): resolve memory leak in batch processing
```

### Before Submitting

- All tests pass: `pytest -v`
- Pre-commit hooks pass: `pre-commit run --all-files`
- Documentation updated (if applicable)
- Docstrings and type hints included
- CHANGELOG updated (for significant changes)

______________________________________________________________________

## Community Values

Cubert GmbH is committed to creating an **open, inclusive, and positive community**. We expect all contributors to:

- Be respectful and welcoming to newcomers
- Provide constructive feedback
- Focus on what's best for the community
- Show empathy towards others

We have zero tolerance for harassment, discrimination, or abusive behavior.
