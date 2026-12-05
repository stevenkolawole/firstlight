"""Sphinx configuration for the FirstLight documentation."""

project = "FirstLight"
author = "FirstLight authors"
extensions = ["myst_parser"]
source_suffix = {".md": "markdown"}
exclude_patterns = ["_build", "README.md"]
html_theme = "furo"
html_title = "FirstLight"
html_static_path = ["_static"]
html_css_files = ["cpu-demo.css"]
html_theme_options = {
    "light_logo": "logo-light.svg",
    "dark_logo": "logo-dark.svg",
    "sidebar_hide_name": True,
    "light_css_variables": {"color-brand-primary": "#2B7A8C", "color-brand-content": "#2B7A8C"},
    "dark_css_variables": {"color-brand-primary": "#3fb8ae", "color-brand-content": "#3fb8ae"},
}
myst_heading_anchors = 3
