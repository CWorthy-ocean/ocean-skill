"""A suite (YAML) and its runner.

A suite (``ocean_metrics.config.SuiteConfig``) is an ordered list of *pages* -- each
one a single ``om.field``, ``om.compare``, ``om.summary``, ``om.XY`` or ``om.TS``
call -- plus shared defaults and output settings. The same suite is invoked manually, on
a schedule, or by a during-run hook. See :mod:`ocean_metrics.suites.run` and
``docs/guide/suites.md``.
"""

from __future__ import annotations

__all__ = ["run_suite"]

from ocean_metrics.suites.run import run_suite
