"""The weight rows the packaged plugin manifests may carry: licenses that allow commercial use.

CUVIS.NEXT and ``download-model`` provision the rows of the plugin manifests under
``cuvis_ai/configs/plugins/`` (``weights.index.json``), and CUVIS.NEXT installs only files whose
license allows commercial use. A plugin can still declare another row for its own use; its
manifest here then carries the other rows only: ``COMMERCIAL_WEIGHTS_MODULES`` in
``scripts/regenerate_plugin_manifests.py`` points emit_metadata at a module of this folder that
passes the plugin's ``WEIGHTS`` through :func:`commercial_rows`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, TypeVar

# The license strings of the weight rows that CUVIS.NEXT may provision. A new string is added
# here only after its terms were read: a row under any other license fails
# tests/plugins/test_weights_declarations.py once it reaches weights.index.json.
COMMERCIAL_LICENSES = frozenset({"Apache-2.0", "MIT", "SAM License"})


class _Licensed(Protocol):
    license: str


_Row = TypeVar("_Row", bound=_Licensed)


def commercial_rows(rows: Iterable[_Row]) -> tuple[_Row, ...]:
    """The rows whose license is in :data:`COMMERCIAL_LICENSES`, in their order."""
    return tuple(row for row in rows if row.license in COMMERCIAL_LICENSES)
