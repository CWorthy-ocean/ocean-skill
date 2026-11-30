"""Keep the Python examples in the docs and README honest.

Every fenced ``python`` block in ``docs/**/*.md`` and ``README.md`` is parsed and checked
against the real package. Argument *values* are never evaluated, so nothing reads data and
nothing heavy runs. What is checked:

* ``om.<name>...`` attribute chains must resolve (``om.cache.info``, ``om.Comparison.plot``);
* ``from ocean_metrics import x``, ``from ocean_metrics.mod import y`` and
  ``import ocean_metrics.mod as m`` must import, and the names they bind are checked like
  ``om`` (``build.add_source(...)``, ``vocabulary.register(...)``). ``ocean_metrics`` is
  resolved to ``ocean_skill`` until the rename, and to itself once it exists. Aliasing the
  package as anything but ``om`` is an error;
* a call must bind to the real signature: keyword names, positional count and *required
  arguments* (``inspect.Signature.bind``). A call with ``*args``/``**kwargs`` or a literal
  ``...`` argument is only checked for what is written (``bind_partial``);
* methods called on the result of ``om.compare`` / ``om.field`` / ``om.health`` /
  ``om.rivers`` / ``om.input_health`` (directly, or through ``x = om.compare(...)`` then
  ``x.method(...)``) must exist on the returned class and accept the arguments given.
  Only these simple assignments are tracked (see ``FACTORIES`` and ``RETURNS``); results
  of other calls, loops and containers are not followed;
* a block that does not parse fails, unless it is a doctest-style block (first line
  starts with ``>>>``) or the line above it is ``<!-- docs-check: skip -->`` (or
  ``% docs-check: skip``).

What is *not* checked: argument values, whether a call works on real data, and anything
about names not rooted at the package.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import re
from pathlib import Path

import pytest

import ocean_skill as om
from ocean_skill.input_integrity import InputHealth
from ocean_skill.river_inputs import RiverInputs
from ocean_skill.run_health import RunHealth

ROOT = Path(__file__).resolve().parent.parent
SKIP_MARKER = re.compile(r"^\s*(<!--\s*docs-check:\s*skip\s*-->|%\s*docs-check:\s*skip)\s*$")
FENCE = re.compile(r"^(?P<indent>\s*)(?P<fence>`{3,}|~{3,})\s*(?P<info>.*?)\s*$")
PYTHON_INFO = re.compile(r"^(\{(code-block|code-cell|sourcecode)\}\s*)?(python3?|py|ipython3?)\b")
EXCLUDED_DIRS = {"_build", "changes", "generated", "_templates"}


def _markdown_files() -> list[Path]:
    files = [ROOT / "README.md"]
    docs = ROOT / "docs"
    if docs.is_dir():
        files += sorted(
            p
            for p in docs.rglob("*.md")
            if not EXCLUDED_DIRS & set(p.relative_to(docs).parts)
        )
    return [p for p in files if p.is_file()]


def python_blocks(text: str) -> list[tuple[int, str]]:
    """Return ``(line_of_first_code_line, code)`` for each checkable python block."""
    lines = text.splitlines()
    blocks: list[tuple[int, str]] = []
    i = 0
    while i < len(lines):
        m = FENCE.match(lines[i])
        if not m:
            i += 1
            continue
        fence, indent, info = m["fence"], m["indent"], m["info"]
        # the closing fence: same character, at least as long
        j = i + 1
        while j < len(lines):
            c = FENCE.match(lines[j])
            if (
                c
                and not c["info"]
                and c["fence"][0] == fence[0]
                and len(c["fence"]) >= len(fence)
            ):
                break
            j += 1
        if PYTHON_INFO.match(info):
            k = i - 1
            while k >= 0 and not lines[k].strip():
                k -= 1
            skipped = k >= 0 and SKIP_MARKER.match(lines[k]) is not None
            if not skipped:
                body = [ln[len(indent) :] if ln.startswith(indent) else ln.lstrip() for ln in lines[i + 1 : j]]
                # MyST directive options (":caption: ...") precede the code
                while body and body[0].startswith(":"):
                    body.pop(0)
                first = next((ln for ln in body if ln.strip()), "")
                if not first.lstrip().startswith(">>>"):  # doctest-style: not code
                    blocks.append((i + 2, "\n".join(body)))
        i = j + 1
    return blocks


def _package_name() -> str:
    """The importable package behind the docs' ``ocean_metrics`` (``ocean_skill`` until renamed)."""
    return "ocean_metrics" if importlib.util.find_spec("ocean_metrics") else "ocean_skill"


PACKAGE = _package_name()
DOC_NAME = "ocean_metrics"


def _import_module(name: str):
    """Import ``ocean_metrics[.sub]`` from the package that currently provides it."""
    if name == DOC_NAME or name.startswith(DOC_NAME + "."):
        name = PACKAGE + name[len(DOC_NAME) :]
    return importlib.import_module(name)


# What the factory calls return, so that ``x = om.compare(...)`` then ``x.method(...)``
# can be checked. ``compare`` always returns a ComparisonSet; ``field`` a Field or FieldSet.
FACTORIES = {
    om.compare: (om.ComparisonSet,),
    om.field: (om.Field, om.FieldSet),
    om.health: (RunHealth,),
    om.rivers: (RiverInputs,),
    om.input_health: (InputHealth,),
}
# Methods that return another object of a known class.
RETURNS = {
    (om.ComparisonSet, "sel"): (om.ComparisonSet,),
    (om.ComparisonSet, "pool"): (om.ComparisonSet,),
    (om.ComparisonSet, "average"): (om.ComparisonSet,),
    (om.ComparisonSet, "relabel"): (om.ComparisonSet,),
    (om.FieldSet, "sel"): (om.FieldSet,),
}


def _bind(obj, call: ast.Call, *, owner: type | None = None, name: str = ""):
    """Bind the call's argument names to ``obj``'s signature; return an error text or ``None``.

    Required arguments are enforced (``Signature.bind``) unless the call unpacks
    ``*args``/``**kwargs`` or has a literal ``...`` argument (an elision), where only
    what is written is checked (``bind_partial``).
    """
    drop_self = False
    if owner is not None:
        static = inspect.getattr_static(owner, name)
        if isinstance(static, property):
            return None
        drop_self = not isinstance(static, (staticmethod, classmethod))
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    positional = [a for a in call.args if not isinstance(a, ast.Starred)]
    elided = any(
        isinstance(a, ast.Constant) and a.value is Ellipsis for a in positional
    )
    unpacked = len(positional) != len(call.args) or any(
        kw.arg is None for kw in call.keywords
    )
    n_pos = len(positional) - sum(
        isinstance(a, ast.Constant) and a.value is Ellipsis for a in positional
    )
    args = ([None] if drop_self else []) + [None] * n_pos
    kwargs = {kw.arg: None for kw in call.keywords if kw.arg is not None}
    try:
        if elided or unpacked:
            sig.bind_partial(*args, **kwargs)
        else:
            sig.bind(*args, **kwargs)
    except TypeError as err:
        return str(err)
    return None


class _Checker(ast.NodeVisitor):
    """Walk a block in source order, tracking what each name is bound to."""

    def __init__(self) -> None:
        self.env: dict[str, object] = {"om": om}  # name -> package object
        self.inst: dict[str, tuple[type, ...]] = {}  # name -> possible classes
        self.problems: list[tuple[int, str]] = []

    # -- bindings -----------------------------------------------------------
    def _forget(self, name: str) -> None:
        self.env.pop(name, None)
        self.inst.pop(name, None)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            top = alias.name.split(".")[0]
            if top != DOC_NAME:
                self._forget(alias.asname or top)
                continue
            try:
                module = _import_module(alias.name)
            except ImportError:
                self.problems.append((node.lineno, f"import {alias.name} fails"))
                continue
            if alias.asname:
                if alias.name == DOC_NAME and alias.asname != "om":
                    self.problems.append(
                        (node.lineno, f"alias the package as om, not {alias.asname}")
                    )
                self.env[alias.asname] = module
            else:
                self.env[DOC_NAME] = _import_module(DOC_NAME)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        if node.level or mod.split(".")[0] != DOC_NAME:
            for alias in node.names:
                self._forget(alias.asname or alias.name)
            return
        try:
            module = _import_module(mod)
        except ImportError:
            self.problems.append((node.lineno, f"from {mod} import ...: no such module"))
            return
        for alias in node.names:
            bound = alias.asname or alias.name
            if hasattr(module, alias.name):
                self.env[bound] = getattr(module, alias.name)
                self.inst.pop(bound, None)
                continue
            try:
                self.env[bound] = _import_module(f"{mod}.{alias.name}")
            except ImportError:
                self.problems.append(
                    (node.lineno, f"from {mod} import {alias.name}: no such name")
                )

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        classes = self._infer(node.value)
        for target in node.targets:
            self.visit(target)
            if isinstance(target, ast.Name) and classes:
                self.inst[target.id] = classes

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store):
            self._forget(node.id)

    # -- resolution -----------------------------------------------------------
    def _root_chain(self, node: ast.AST) -> tuple[str, list[str]] | None:
        names: list[str] = []
        while isinstance(node, ast.Attribute):
            names.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name) and node.id in self.env:
            return node.id, names[::-1]
        return None

    def _resolve(self, root: str, attrs: list[str]):
        obj = self.env[root]
        for k, name in enumerate(attrs):
            try:
                obj = getattr(obj, name)
            except AttributeError:
                raise LookupError(f"{'.'.join([root, *attrs[: k + 1]])} does not exist") from None
        return obj

    def _infer(self, node: ast.AST) -> tuple[type, ...] | None:
        """Classes the expression's value can be, if it is a known factory or method result."""
        if isinstance(node, ast.Name):
            return self.inst.get(node.id)
        if not isinstance(node, ast.Call):
            return None
        chain = self._root_chain(node.func)
        if chain is not None:
            try:
                obj = self._resolve(*chain)
            except LookupError:
                return None
            if obj in FACTORIES:
                return FACTORIES[obj]
            return (obj,) if isinstance(obj, type) and obj in INSTANCE_CLASSES else None
        if isinstance(node.func, ast.Attribute):
            owners = self._infer(node.func.value)
            if owners:
                out = tuple(
                    c for o in owners for c in RETURNS.get((o, node.func.attr), ())
                )
                return out or None
        return None

    # -- checks ---------------------------------------------------------------
    def _check_method(self, node: ast.Call, owners: tuple[type, ...]) -> None:
        name = node.func.attr
        having = [o for o in owners if hasattr(o, name)]
        kinds = "/".join(o.__name__ for o in owners)
        if not having:
            self.problems.append((node.lineno, f"{kinds} has no method {name}"))
            return
        errors = []
        for owner in having:
            err = _bind(getattr(owner, name), node, owner=owner, name=name)
            if err is None:
                return
            errors.append(err)
        self.problems.append((node.lineno, f"{kinds}.{name}(...): {errors[-1]}"))

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        chain = self._root_chain(func)
        if chain is not None:
            dotted = ".".join([chain[0], *chain[1]])
            try:
                obj = self._resolve(*chain)
            except LookupError as err:
                self.problems.append((func.lineno, str(err)))
            else:
                owner = None
                if len(chain[1]) and isinstance(self._resolve(chain[0], chain[1][:-1]), type):
                    owner, attr = self._resolve(chain[0], chain[1][:-1]), chain[1][-1]
                err = (
                    _bind(obj, node, owner=owner, name=attr)
                    if owner
                    else _bind(obj, node)
                )
                if err:
                    self.problems.append((node.lineno, f"{dotted}(...): {err}"))
        elif isinstance(func, ast.Attribute):
            owners = self._infer(func.value)
            if owners:
                self._check_method(node, owners)
            self.visit(func.value)
        else:
            self.visit(func)
        for a in node.args:
            self.visit(a)
        for kw in node.keywords:
            self.visit(kw.value)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        chain = self._root_chain(node)
        if chain is None:
            self.generic_visit(node)
            return
        try:
            self._resolve(*chain)
        except LookupError as err:
            self.problems.append((node.lineno, str(err)))


INSTANCE_CLASSES = {om.XY, om.TS, om.Comparison, om.Field, om.FieldSet, om.ComparisonSet}


def check_code(code: str) -> list[tuple[int, str]]:
    """Return ``(line_in_block, problem)`` for each unresolved name, bad import or bad call.

    A block that does not parse is itself a problem (the caller has already excluded
    doctest-style blocks and blocks marked ``docs-check: skip``).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as err:
        return [(err.lineno or 1, f"does not parse ({err.msg}); fix it or mark the block skip")]
    checker = _Checker()
    checker.visit(tree)
    return sorted(checker.problems)


@pytest.mark.parametrize(
    "path", _markdown_files(), ids=lambda p: str(p.relative_to(ROOT))
)
def test_examples_match_the_api(path: Path):
    failures = []
    for first_line, code in python_blocks(path.read_text(encoding="utf-8")):
        for line, problem in check_code(code):
            failures.append(
                f"{path.relative_to(ROOT)}:{first_line + line - 1}: {problem}"
            )
    assert not failures, "\n".join(failures)


# --- the checker itself ------------------------------------------------------


def test_checker_flags_unknown_names_and_keywords():
    assert check_code("om.nope()") != []
    assert check_code("om.compare(reference='a', test='b', bogus_kw=1)") != []
    assert check_code("om.cache.no_such_thing") != []


def test_checker_accepts_real_calls_and_skips_chains():
    ok = (
        "om.compare(reference='a', test='b', variables=['t'])"
        ".plot(whatever=1)\n"
        "om.plot([x, y], renderer='matplotlib')\n"
        "om.cache.info()\n"
        "om.find(**anything)\n"
    )
    assert check_code(ok) == []


def test_checker_requires_required_arguments_and_catches_bad_blocks():
    assert check_code("om.compare(reference='a')") != []  # test, variables missing
    assert check_code("om.compare(..., over='time')") == []  # elision: partial check
    assert check_code("om.compare(**kw)") == []
    assert check_code("om.compare(reference=")[0][1].startswith("does not parse")
    assert check_code("import ocean_metrics as foo") != []


def test_checker_resolves_imports_and_bound_names():
    assert check_code("from ocean_metrics import build\nbuild.new_catalog()") == []
    assert check_code("from ocean_metrics import build\nbuild.nope()") != []
    assert check_code("from ocean_metrics.build import nope") != []
    assert check_code("from ocean_metrics import nope_module") != []
    assert check_code("import ocean_metrics.build as b\nb.nope()") != []


def test_checker_follows_returned_objects():
    ok = "c = om.compare(reference='a', test='b', variables=['t'])\nc.plot(renderer='x')"
    assert check_code(ok) == []
    assert check_code(ok.replace("c.plot(renderer='x')", "c.no_such_method()")) != []
    pooled = ok + "\nc.pool(by='variable').no_such_method()"
    assert check_code(pooled) != []
    assert check_code(ok + "\nc = something_else()\nc.no_such_method()") == []


def test_skip_marker_and_fence_parsing():
    text = (
        "intro\n\n"
        "<!-- docs-check: skip -->\n"
        "```python\nom.nope()\n```\n\n"
        "```python\nom.cache.info()\n```\n\n"
        "```bash\nom.nope()\n```\n"
    )
    blocks = python_blocks(text)
    assert [code for _, code in blocks] == ["om.cache.info()"]
    doctest = "```python\n>>> om.nope()\n```\n"
    assert python_blocks(doctest) == []
