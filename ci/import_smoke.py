#!/usr/bin/env python3
"""
Import ``ocean_metrics`` and every submodule, then report what failed.

Run in an environment with only the pip-installable core (no xesmf, pyfes, or
the interactive extras): a plain ``import`` of any module must work there,
because the packages that need optional dependencies import them lazily, inside
the function that uses them. A module that fails with ``ModuleNotFoundError`` for
one of those dependencies is a packaging bug.

Usage:
    python ci/import_smoke.py

Exits non-zero when any module fails to import.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys
import traceback

import ocean_metrics


def main() -> int:
    names = ["ocean_metrics"]
    walk_errors: list[str] = []

    def on_error(name: str) -> None:
        walk_errors.append(name)

    names += [
        m.name
        for m in pkgutil.walk_packages(
            ocean_metrics.__path__, prefix="ocean_metrics.", onerror=on_error
        )
    ]
    failures: dict[str, str] = {}
    for name in sorted(set(names) | set(walk_errors)):
        try:
            importlib.import_module(name)
        except Exception:  # noqa: BLE001 - report every failure, whatever its type
            failures[name] = traceback.format_exc(limit=-3)
    print(f"ocean_metrics {getattr(ocean_metrics, '__version__', '?')}")
    print(f"Imported {len(set(names) | set(walk_errors)) - len(failures)} modules.")
    for name, tb in failures.items():
        print(f"\nFAILED: {name}\n{tb}", file=sys.stderr)
    if failures:
        print(f"\n{len(failures)} module(s) failed to import.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
