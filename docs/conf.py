"""Sphinx configuration for the FirstLight documentation."""

project = "FirstLight"
author = "FirstLight authors"
extensions = ["myst_parser"]
source_suffix = {".md": "markdown"}
exclude_patterns = ["_build", "figures/*.md", "style-map.md"]
html_theme = "furo"
myst_heading_anchors = 3
# README.md is included as a page, so its links to docs/ and figures resolve from the repo root,
# not from docs/readme.md. These two warnings are expected and listed here on purpose.
suppress_warnings = ["myst.xref_missing", "image.not_readable"]
