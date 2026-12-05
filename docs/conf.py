"""Sphinx configuration for the FirstLight documentation."""

project = "FirstLight"
author = "FirstLight authors"
extensions = ["myst_parser"]
source_suffix = {".md": "markdown"}
exclude_patterns = ["_build"]
html_theme = "furo"
myst_heading_anchors = 3
