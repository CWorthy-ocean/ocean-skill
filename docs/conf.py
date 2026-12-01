"""Sphinx configuration for the ocean-metrics documentation."""

import importlib.metadata
import os
import pathlib
import sys
from datetime import datetime

from sphinx.application import Sphinx

root = pathlib.Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(root))


def _version() -> str:
    try:
        return importlib.metadata.version("ocean-metrics")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


# -- Project information -----------------------------------------------------

project = "ocean-metrics"
copyright = f"{datetime.now().year}, [C]Worthy"
author = "ocean-metrics developers"
release = _version()
version = ".".join(release.split(".")[:2]) if release != "unknown" else release

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinxcontrib.programoutput",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
templates_path = ["_templates"]
# changes/ holds the release-note fragments (towncrier); they are not pages.
exclude_patterns = ["_build", "changes", "**.ipynb", "**.ipynb_checkpoints", ".DS_Store"]

myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]
myst_heading_anchors = 4

autosummary_generate = True
# A function and a class whose names differ only in case (``overlap``/``Overlap``,
# ``field``/``Field``) would write the same stub file on a case-insensitive filesystem
# (macOS, Windows), so the functions get distinct file names.
autosummary_filename_map = {
    "ocean_metrics.catalog.overlap": "ocean_metrics.catalog.overlap-function",
    "ocean_metrics.field.field": "ocean_metrics.field.field-function",
}
autodoc_typehints = "none"
autodoc_member_order = "bysource"

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_param = False
napoleon_use_rtype = False


def get_pydantic_exclusions() -> set[str]:
    """Names inherited from ``pydantic.BaseModel`` that are not worth documenting."""
    return {
        "Config",
        "construct",
        "copy",
        "dict",
        "json",
        "from_orm",
        "model_computed_fields",
        "model_config",
        "model_construct",
        "model_copy",
        "model_dump",
        "model_dump_json",
        "model_extra",
        "model_fields",
        "model_fields_set",
        "model_json",
        "model_json_schema",
        "model_parametrized_name",
        "model_post_init",
        "model_rebuild",
        "model_validate",
        "model_validate_json",
        "model_validate_strings",
        "parse_file",
        "parse_obj",
        "parse_raw",
        "schema",
        "schema_json",
        "update_forward_refs",
        "validate",
    }


def autodoc_skip_member(app, what, name, obj, skip, options) -> bool:
    """Skip private names and pydantic ``BaseModel`` members."""
    if name.startswith("_") or name in get_pydantic_exclusions():
        return True
    return skip


def setup(app: Sphinx) -> None:
    """Configure the Sphinx app."""
    app.connect("autodoc-skip-member", autodoc_skip_member)


# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_book_theme"
html_title = "ocean-metrics"
html_theme_options = {
    "repository_url": "https://github.com/CWorthy-ocean/ocean-metrics",
    "use_repository_button": True,
    "use_issues_button": True,
    "path_to_docs": "docs",
}

# Keep programoutput deterministic and independent of the terminal width.
os.environ.setdefault("COLUMNS", "88")
# programoutput runs the CLIs by name: make sure the interpreter's own bin/ is on PATH.
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
