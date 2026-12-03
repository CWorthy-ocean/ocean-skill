"""Graft low-level docstrings onto the user-facing wrappers that forward to them.

Several methods on :class:`~ocean_metrics.comparison.Comparison`,
:class:`~ocean_metrics.comparison.ComparisonSet`, :class:`~ocean_metrics.field.Field`, and
:class:`~ocean_metrics.field.FieldSet` take a closed set of named parameters plus
``**kwargs``, and forward that ``**kwargs`` untouched to a lower-level plotting
function. Their own docstrings can only name a handful of the forwarded keywords by
hand without drifting out of sync with the function that actually defines them.

This module appends the real keyword documentation onto those wrappers' ``__doc__`` at
class-definition time, so ``help(fn)``/``fn?`` shows the full surface without any of it
being retyped. It does this by parsing the target's source file with :mod:`ast` rather
than importing it: the dynamic plotters (``.plot()``/``.movie()``) resolve their actual
family -- ``field_row``, ``skill_map``, ``series``, ... -- from the data at call time,
and those families live in :mod:`ocean_metrics.plot.matplotlib_renderer`, a module heavy
with cartopy/matplotlib imports that ``import ocean_metrics`` deliberately does not pull
in. Reading source text imports nothing, so it can't reintroduce that weight or create
an import-order cycle with the modules doing the decorating.

Only ``__doc__`` is touched -- no signature, behavior, or runtime path changes.
"""

from __future__ import annotations

import ast
import functools
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

_PKG = Path(__file__).resolve().parent

_F = TypeVar("_F", bound=Callable)


@functools.cache
def _parsed(rel_path: str) -> ast.Module:
    """Parse ``ocean_metrics/<rel_path>`` once, cached by path."""
    path = _PKG / rel_path
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _extract_docstring(rel_path: str, func_name: str) -> str:
    """Return ``func_name``'s docstring from ``ocean_metrics/<rel_path>``.

    Walks the module's top-level and class bodies for a function or method definition
    named ``func_name`` and returns its docstring. Raises ``LookupError`` if none is
    found, so a future rename of the target breaks loudly at import time rather than
    silently shipping a wrapper with no forwarded documentation.
    """
    tree = _parsed(rel_path)
    func_types = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(tree):
        if isinstance(node, func_types) and node.name == func_name:
            doc = ast.get_docstring(node, clean=True)
            if doc:
                return doc
            raise LookupError(f"{func_name!r} in {rel_path} has no docstring to graft")
    raise LookupError(f"no function named {func_name!r} found in {rel_path}")


def _append[F: Callable](fn: F, block: str) -> F:
    """Append ``block`` to ``fn.__doc__``, after its own docstring."""
    base = (fn.__doc__ or "").rstrip()
    fn.__doc__ = f"{base}\n\n{block}" if base else block
    return fn


def graft_from(rel_path: str, func_name: str, *, label: str) -> Callable[[_F], _F]:
    """Append ``func_name``'s docstring (from ``ocean_metrics/<rel_path>``) as a section.

    Parameters
    ----------
    rel_path
        Path to the source file, relative to the ``ocean_metrics`` package directory,
        e.g. ``"plot/summary.py"``.
    func_name
        Name of the module-level function or method whose docstring is the single
        source of truth for the forwarded keywords.
    label
        Fully-qualified dotted name to reference in the graft's header, e.g.
        ``"ocean_metrics.plot.summary.taylor"``.
    """

    def decorator(fn: _F) -> _F:
        doc = _extract_docstring(rel_path, func_name)
        header = (
            "Forwarded keyword arguments\n"
            "---------------------------\n"
            f"Forwarded to :func:`{label}`, whose docstring is the single source of\n"
            "truth for these:\n"
        )
        return _append(fn, f"{header}\n{doc}")

    return decorator


#: Shared keyword documentation for the *dynamic* plotting entry points --
#: ``Comparison``/``ComparisonSet``/``Field``/``FieldSet``'s ``.plot()``/``.movie()``.
#: These resolve their actual plot family (``field_row``, ``field_grid``, ``series``,
#: ``profile``, ``section_row``, ``time_depth``, ``skill_map``, ...) from the data at
#: call time, so unlike the single-target wrappers above there is no one function whose
#: docstring is authoritative -- this is written once by hand and shared, rather than
#: grafted, and is the one place to update if the shared option families change.
_PLOT_OPTIONS_DOC = """\
Forwarded keyword arguments
---------------------------
Forwarded to whichever renderer family the data selects (``field_row``,
``field_grid``, ``field_facet``, ``series``, ``profile``, ``section``,
``section_row``, ``time_depth``, or ``skill_map`` -- see :attr:`family`), so the
exact set
accepted varies with the data rather than with this method. Option families
shared across most of them: ``color_by``/``marker_by`` (grouping), ``labels``,
``title``, ``domain`` (map extent), ``robust`` (colour-limit clipping),
``colorbar_label_clipped`` (write the true min/max at a clipped colourbar end),
``vmin``/``vmax`` (exact colour limits -- on the single-field families
``field_facet``, ``section``, ``cross``, ``time_depth``, and on the comparison
families (``field_row``/``field_grid``, ``field_map_grid``, the ``section_row``/
``time_depth_row`` rows and grids, movies), where they pin the test/reference scale
and the difference panel keeps its own; not ``skill_map``),
``figsize``/``size``/``zoom``/``font_scale`` (sizing), ``save``, ``ncols``/
``nrows`` (grid layout; ``rows``/``cols`` facet a stacked ``section``/``time_depth``
grid), ``shared_limits``/``shared_axes``, ``row_label_kwargs`` (a stacked
``section_row``/``field_grid``), the contour options ``contours`` (a second
variable's object -- or ``True`` for the plotted one's own -- drawn as contour lines
over a section's or a map's fill), ``contour_levels``,
``contour_kwargs`` and ``fill_levels`` (band count/edges for ``mark="contourf"``),
``casts``/``cast_kwargs``, ``bathymetry``/``seafloor_kwargs`` and ``cast_fill``
(a section built from casts: a labelled line per cast, the test model's seafloor
underneath, and the gaps between casts filled so each reaches its own bottom), and
``section_x`` (what runs along a section's x axis: ``"auto"`` picks longitude,
latitude or kilometres of distance from where the path runs, or force ``"distance"``,
``"lon"`` or ``"lat"``), and the
``*_kwargs`` styling dicts (``title_kwargs``, ``colorbar_kwargs``,
``gridline_kwargs``, ``legend_kwargs``, ...), each merging onto a built-in
default and unpacked straight into one matplotlib/cartopy call. See
``docs/guide/plot-styling.md`` for the full, per-family list with
defaults and examples.
"""


def graft_plot_options() -> Callable[[_F], _F]:
    """Append the shared :data:`_PLOT_OPTIONS_DOC` block to a dynamic plot method."""

    def decorator(fn: _F) -> _F:
        return _append(fn, _PLOT_OPTIONS_DOC)

    return decorator
