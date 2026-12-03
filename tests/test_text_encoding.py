"""Every text file the package reads or writes names its encoding.

Without ``encoding=``, Python uses the platform's locale encoding: UTF-8 on Linux
and macOS, but usually cp1252 on Windows, where reading a UTF-8 file with a
non-ASCII character fails. ``import ocean_metrics`` failed on Windows this way,
because ``_docs.py`` reads the package's own source. ruff's PLW1514 only catches
calls whose receiver it can infer to be a ``pathlib.Path``, so this test checks by
syntax instead.
"""

import ast
from pathlib import Path

import ocean_metrics

PKG = Path(ocean_metrics.__file__).parent

# Openers from other libraries that default to binary mode or take no encoding.
_LIBRARY_OPENERS = {"fsspec", "Image", "tarfile", "zipfile", "gzip", "os", "io"}


def _mode(call: ast.Call, pos: int):
    if len(call.args) > pos and isinstance(call.args[pos], ast.Constant):
        return call.args[pos].value
    for kw in call.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
            return kw.value.value
    return "r"


def _text_io_without_encoding(path: Path) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call) or any(
            kw.arg == "encoding" for kw in node.keywords
        ):
            continue
        f = node.func
        if isinstance(f, ast.Name) and f.id == "open":
            mode = _mode(node, 1)
        elif isinstance(f, ast.Attribute) and f.attr in ("read_text", "write_text"):
            mode = "r"
        elif (
            isinstance(f, ast.Attribute)
            and f.attr == "open"
            and node.args
            and isinstance(f.value, ast.Name)
            and f.value.id not in _LIBRARY_OPENERS
        ):
            # Path.open("w") and the like; a bare .open() is left alone, since
            # fsspec's OpenFile.open() takes no mode and is binary here.
            mode = _mode(node, 0)
        else:
            continue
        if isinstance(mode, str) and "b" not in mode:
            found.append(f"{path.relative_to(PKG.parent)}:{node.lineno}")
    return found


def test_package_text_io_names_its_encoding():
    found = [
        site
        for path in sorted(PKG.rglob("*.py"))
        for site in _text_io_without_encoding(path)
    ]
    assert not found, (
        'add encoding="utf-8" to these text reads/writes (Windows defaults to '
        f"cp1252): {found}"
    )
