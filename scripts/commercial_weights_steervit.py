"""The steervit rows of the packaged manifest: the plugin's rows whose license allows commercial use.

The plugin also declares its original SteerViT checkpoint, ``steervit_dinov2_base``, which the
upstream model card marks for research use, so the manifest under ``cuvis_ai/configs/plugins/``
leaves it out. emit_metadata reads this module in the steervit plugin's environment
(``--weights-module``, from ``scripts/regenerate_plugin_manifests.py``); cuvis-ai's own
environment does not install the plugin and never imports it.
"""

from __future__ import annotations

from cuvis_ai_steervit.weights import WEIGHTS as PLUGIN_WEIGHTS

from scripts.commercial_weights import commercial_rows

WEIGHTS = commercial_rows(PLUGIN_WEIGHTS)
