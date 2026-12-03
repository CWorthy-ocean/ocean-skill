"""Write an intake v2 catalog as YAML with each repeated part written once.

A catalog with one entry per station repeats the same metadata (``standard_names``,
``units``, ``qc``, ...) and the same reading steps (a column rename, a filter, a time
conversion) in every entry. :func:`dump` writes a mapping or list that repeats within
``data`` or ``entries``, and takes at least :data:`MIN_SHARED_LINES` lines, in full where
it first appears, under a YAML anchor named for it (``&standard_names``); later copies
are aliases (``*standard_names``). A second, different value of the same name gets
``_2``.

Anchors and aliases are plain YAML that the parser resolves: the file loads, in intake or
any YAML reader, to exactly the document a plain dump would. So nothing reads differently,
and :func:`ocean_metrics.catalog.fingerprint` -- which hashes the parsed document -- gives
every entry the cache key it had before.
"""

from __future__ import annotations

import re
from typing import Any

#: The sections of a catalog document whose repeats :func:`dump` writes once. The
#: catalog-level ``metadata`` is left out: it is the summary a reader looks for, and an
#: alias there would point into some entry.
SHARED_SECTIONS = ("data", "entries")

#: The fewest lines a repeated mapping or list must take, written out, before :func:`dump`
#: writes it once and refers back to it. Below this an anchor and an alias cost the reader
#: more than the lines they save.
MIN_SHARED_LINES = 3

#: An intake pipeline step's function, as the catalog writes it: ``{func(module:Name)}``.
_STEP_FUNC = re.compile(r"^\{func\([\w.]+:(\w+)\)\}$")


def dump(doc: dict[str, Any], stream) -> None:
    """Write the catalog document ``doc`` (``Catalog.to_dict()``) to ``stream``."""
    import yaml

    counts: dict[Any, int] = {}
    for section in SHARED_SECTIONS:
        _count(doc.get(section), counts)
    names: dict[int, str] = {}  # id(shared object) -> anchor name
    canonical: dict[Any, Any] = {}  # frozen value -> its one shared object
    out = dict(doc)
    for section in SHARED_SECTIONS:
        if section in doc:
            out[section] = _share(doc[section], (section,), counts, canonical, names)

    used: set[str] = set()

    class Dumper(yaml.SafeDumper):
        def represent(self, data):
            # represent_data files each object's node under id(object); the anchor
            # names, keyed by object, have to be keyed by node for generate_anchor.
            node = self.represent_data(data)
            self.node_names = {
                id(self.represented_objects[key]): name
                for key, name in names.items()
                if key in self.represented_objects
            }
            self.serialize(node)
            self.represented_objects = {}
            self.object_keeper = []
            self.alias_key = None

        def generate_anchor(self, node):
            base = self.node_names.get(id(node))
            if base is None:
                return super().generate_anchor(node)
            name, n = base, 1
            while name in used:
                n += 1
                name = f"{base}_{n}"
            used.add(name)
            return name

    yaml.dump(out, stream, Dumper=Dumper, default_flow_style=False)


def _frozen(value: Any) -> Any:
    """A hashable form of a YAML value: equal only if the two would load the same.

    Scalars carry their type, so ``1``, ``1.0`` and ``True`` -- equal in Python -- stay
    apart, and so do a mapping and a list of the same items.
    """
    if isinstance(value, dict):
        return ("map", frozenset((_frozen(k), _frozen(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return ("seq", tuple(_frozen(v) for v in value))
    return (type(value).__name__, value)


def _lines(value: Any) -> int:
    """How many lines ``value`` takes, written out in YAML's block style."""
    nested = lambda v: isinstance(v, (dict, list, tuple)) and bool(v)  # noqa: E731
    if isinstance(value, dict):  # a nested value starts on the line after its key
        return sum(1 + _lines(v) if nested(v) else 1 for v in value.values())
    if isinstance(value, (list, tuple)):  # a nested item starts on its own "- " line
        return sum(_lines(v) if nested(v) else 1 for v in value)
    return 1


def _count(value: Any, counts: dict[Any, int]) -> None:
    """Add how often each mapping and list under ``value`` appears, by value."""
    if isinstance(value, dict):
        children = value.values()
    elif isinstance(value, (list, tuple)):
        children = value
    else:
        return
    key = _frozen(value)
    counts[key] = counts.get(key, 0) + 1
    for child in children:
        _count(child, counts)


def _share(
    value: Any,
    path: tuple,
    counts: dict[Any, int],
    canonical: dict[Any, Any],
    names: dict[int, str],
) -> Any:
    """``value`` rebuilt with each repeated, large-enough part one shared object.

    PyYAML writes an object it meets twice as an anchor and an alias, so making equal
    parts *the same* object is all :func:`dump` has to do; ``names`` records what each
    shared object's anchor is to be called.
    """
    if not isinstance(value, (dict, list, tuple)):
        return value
    key = _frozen(value)
    repeated = (
        counts.get(key, 0) > 1
        and _lines(value) >= MIN_SHARED_LINES
        and not _is_input_step(value)
    )
    if repeated and key in canonical:
        return canonical[key]
    if isinstance(value, dict):
        out: Any = {
            k: _share(v, (*path, k), counts, canonical, names) for k, v in value.items()
        }
    else:
        out = [
            _share(v, (*path, i), counts, canonical, names) for i, v in enumerate(value)
        ]
    if repeated:
        canonical[key] = out
        names[id(out)] = _anchor_name(value, path)
    return out


def _is_input_step(value: Any) -> bool:
    """Whether ``value`` is a pipeline's first step, ``["{data(<token>)}", [], {}]``.

    Already a reference to the reader it reads, and the token says which; an alias for it
    would only hide that.
    """
    from ocean_metrics.catalog import _ENTITY_REF

    return (
        isinstance(value, list)
        and len(value) == 3
        and isinstance(value[0], str)
        and _ENTITY_REF.match(value[0]) is not None
        and value[1:] == [[], {}]
    )


def _anchor_name(value: Any, path: tuple) -> str:
    """A readable YAML anchor name for the shared ``value`` found at ``path``.

    A mapping or list is named for the key it sits under (``standard_names``,
    ``columns``); a pipeline step, which sits in a list, for what it does (``rename``,
    ``to_datetime``).
    """
    base = None
    if isinstance(value, list) and len(value) == 3 and isinstance(value[0], str):
        match = _STEP_FUNC.match(value[0])
        if match:  # [func, args, kwargs]: one step of an intake Pipeline
            kwargs = value[2] if isinstance(value[2], dict) else {}
            func = kwargs.get("func")
            inner = _STEP_FUNC.match(func) if isinstance(func, str) else None
            base = str(
                kwargs.get("method_name")
                or (inner and inner.group(1))
                or match.group(1)
            )
    if base is None:
        keys = [p for p in path if isinstance(p, str)]
        base = keys[-1] if keys else "shared"
        if isinstance(path[-1], int):
            base = f"{base}_item"
    return re.sub(r"[^0-9A-Za-z_-]+", "_", base).strip("_") or "shared"
