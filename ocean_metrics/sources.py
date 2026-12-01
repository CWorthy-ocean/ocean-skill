"""Reading sources: ``om.read`` opens an intake v2 catalog entry, standardized.

Opens the entry with intake (``cat[name].read()``), then standardizes: ROMS entries
(``metadata.model == "roms"``) route through :mod:`ocean_metrics.roms`; other gridded/obs
entries get a light CF rename from the entry's ``standard_names`` map (fuller handling
lives in :mod:`ocean_metrics.cf`), and a Dataset's renamed variables have their own
``standard_name`` attribute set to match -- the catalog outranks the file's attribute.
Returns a **known type** by featureType: point featureTypes →
:class:`pandas.DataFrame`; gridded/multidim → :class:`xarray.Dataset`.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import re
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from ocean_metrics import casts, time_zone
from ocean_metrics.catalog import SourceRef, resolve

__all__ = ["TimePins", "erddap_constraints", "read", "truncate_time"]

#: In-process memo of :func:`read`'s standardized result, keyed on source identity +
#: catalog-file freshness + the call's own qc/kwargs (see ``_read_cache_key`` below).
#: Bounded (see ``_READ_CACHE_MAXSIZE``) since only lazy objects are held -- dask data
#: is never realized, and even a ROMS entry's eagerly-read coords are a few MiB.
#: Exists because a station-fan ``compare()`` (one :class:`~ocean_metrics.comparison
#: .Comparison` per reference) otherwise reopens and re-standardizes the *same* test
#: source once per station -- for a large ROMS history file (tens of thousands of
#: dask chunks), that open/standardize cost dwarfs the few-column point read each
#: comparison actually needs. Cleared by :func:`ocean_metrics.cache.clear` and disabled
#: alongside :func:`ocean_metrics.cache.disable` -- see the ``cache.enabled()`` guard
#: below -- so the existing cache controls also govern this one.
_READ_CACHE: OrderedDict[tuple, Any] = OrderedDict()
_READ_CACHE_MAXSIZE = 8

#: Entry name -> ``(steps, anchor, pins, stride)``: how many time steps :func:`read`
#: keeps at each end of it, the source whose last time bounds them (or ``None``), the
#: :class:`TimePins` of further steps to keep, and the horizontal stride (1 = whole
#: grid). Set only inside :func:`truncate_time` (``ocean-metrics-run --smoke``). Applied
#: to every result *after* the memo above, never before it: the memo and the on-disk
#: cache keys know nothing about it, so what they hold must stay the full record.
_TRUNCATE: dict[str, tuple[int, str | None, TimePins, int]] = {}

#: The staggered horizontal dims of a ROMS grid and the rho dim each sits between:
#: a staggered dim is one shorter than its rho dim (``len(xi_u) == len(xi_rho) - 1``),
#: which the velocity code (``roms._average_to_rho``) relies on. Used by
#: :func:`_strided`.
_STAGGERED = {
    "xi_u": "xi_rho",
    "xi_psi": "xi_rho",
    "eta_v": "eta_rho",
    "eta_psi": "eta_rho",
}

#: The fewest cells a strided horizontal dim may be left with; below it a transect,
#: a boundary strip or a regridding has nothing to work on.
_STRIDE_MIN_CELLS = 3

#: In-process memo of the *truncated* result of :func:`read`, keyed on the read memo's
#: key plus the source's :data:`_TRUNCATE` entry (``(steps, anchor, pins, stride)`` --
#: all hashable, :class:`TimePins` being a frozen dataclass of tuples). Exists because
#: cutting is not free: working out the kept steps may read the anchor source, and an
#: ``isel`` on a dask-backed model with ~100k chunks builds a new graph every call, so
#: a page that reads the same source a few dozen times spent minutes cutting it. Keeps
#: the full record out of it by construction (only cut results are stored, and only
#: while a truncation is active), and is emptied whenever :data:`_READ_CACHE` is
#: cleared and when :func:`truncate_time` exits, so a later full or differently
#: pinned read never meets a stale cut. Bounded like the read memo, and, like it,
#: bypassed while :func:`ocean_metrics.cache.disable` is in force.
_TRUNCATED_CACHE: OrderedDict[tuple, Any] = OrderedDict()
_TRUNCATED_CACHE_MAXSIZE = 32

#: Slack allowed past the anchor's last time, for sources stamped slightly differently.
_ANCHOR_TOLERANCE = "12h"  # under a daily step, so it admits no extra one

#: How far from a pinned instant the nearest step may be and still be kept.
PIN_TOLERANCE = "2D"

#: Longest window that pins steps. A longer one (a whole-run ``period``) is already
#: covered by the first and last steps.
PIN_WINDOW_MAX = "62D"

_PIN_DATE = re.compile(r"\d{4}-\d{2}")


@dataclass(frozen=True)
class TimePins:
    """Times a suite's pages name, which a truncated read must still reach.

    ``instants`` are single moments (the nearest step within :data:`PIN_TOLERANCE` is
    kept); ``windows`` are ``(start, end)`` pairs no longer than :data:`PIN_WINDOW_MAX`
    (the first and last steps inside each are kept). Both hold ``pandas.Timestamp``.
    """

    instants: tuple = ()
    windows: tuple = ()

    def __bool__(self) -> bool:
        return bool(self.instants or self.windows)

    @classmethod
    def from_values(cls, values) -> TimePins:
        """Return the pins named by time specs ``values`` (``select`` time values).

        A scalar date (a string such as ``"2010-01-31"``, a ``date``/``datetime``) at
        most a day wide is an instant; a coarser string (``"2010-01"``) is the window
        it spans, as is a ``{"min", "max"}`` window with both ends, under
        :data:`PIN_WINDOW_MAX`. A list holds one spec per entry. Anything else (a
        resample, ``"latest"``, a season mask with no window, a longer window) names no
        pin.
        """
        import numpy as np
        import pandas as pd

        limit = pd.Timedelta(PIN_WINDOW_MAX)
        instants: set = set()
        windows: set = set()

        def bounds(value):
            if isinstance(value, str):
                if not _PIN_DATE.match(value):
                    return None
                try:
                    period = pd.Period(value)
                    lo, hi = period.start_time, period.end_time
                except (TypeError, ValueError):
                    return None
            elif isinstance(value, (datetime.date, np.datetime64)):
                try:
                    lo = hi = pd.Timestamp(value)
                except (TypeError, ValueError):
                    return None
            else:
                return None
            if pd.isna(lo):
                return None
            if lo.tzinfo is not None:
                lo, hi = lo.tz_convert(None), hi.tz_convert(None)
            return lo, hi

        def visit(value):
            if isinstance(value, (list, tuple)):
                for item in value:
                    visit(item)
            elif isinstance(value, dict):
                if "min" in value and "max" in value:
                    lo, hi = bounds(value["min"]), bounds(value["max"])
                    if lo and hi and pd.Timedelta(0) <= hi[1] - lo[0] < limit:
                        windows.add((lo[0], hi[1]))
            else:
                b = bounds(value)
                if b is None:
                    return
                if b[1] - b[0] <= pd.Timedelta(days=1):
                    instants.add(b[0])
                elif b[1] - b[0] < limit:
                    windows.add(b)

        for value in values:
            visit(value)
        return cls(tuple(sorted(instants)), tuple(sorted(windows)))


@contextlib.contextmanager
def truncate_time(
    names,
    steps: int,
    *,
    anchor: str | None = None,
    pins: TimePins | None = None,
    stride: int = 1,
):
    """Make :func:`read` return only the first and last ``steps`` steps of ``names``.

    For a quick look at a long model run (``--smoke``): every comparison, field and
    time-index lookup that goes through :func:`read` sees the shortened record, so a
    suite expands and draws consistently, in a fraction of the time. Scoped to the
    ``with`` block -- the previous setting is restored on the way out, even on an
    error -- and applied after :func:`read`'s own memo, so nothing truncated is ever
    stored under a key that means "the full record". The on-disk cache has no such
    protection (its keys do not know about the truncation), which is why a caller must
    also point the results cache somewhere separate (:func:`ocean_metrics.cache.scoped`).
    A source with no time axis (an observation climatology, say) is returned whole.

    ``anchor`` names the test source the other sources are compared against: the steps
    of every *other* name are taken from those no later than the anchor's last time
    (plus 12 hours), so a reference run that continues past the test's end does not
    end up entirely outside the window. If none qualifies, its own first and last.

    ``pins`` (:class:`TimePins`) adds the steps a suite's pages name: the nearest step
    to each pinned instant (within :data:`PIN_TOLERANCE`, else none) and the first and
    last ``steps`` inside each pinned window. They are chosen from the same steps the
    first-and-last rule draws on, so the anchoring above still bounds them.

    ``stride`` (default 1, the whole grid) also thins the horizontal grid of every named
    source to every ``stride``-th cell (:func:`_strided`), because a test run that only
    shortens time still reads and draws the full grid on every page. It is a test
    device, not a faithful coarsening: staggered u/v points and cell areas no longer
    describe the strided cells, so the values are physically inconsistent.
    """
    if steps < 1:
        raise ValueError(f"truncate_time: steps must be at least 1, got {steps}")
    if stride < 1:
        raise ValueError(f"truncate_time: stride must be at least 1, got {stride}")
    saved = dict(_TRUNCATE)
    _TRUNCATE.update(
        dict.fromkeys(names, (int(steps), anchor, pins or TimePins(), int(stride)))
    )
    try:
        yield
    finally:
        _TRUNCATE.clear()
        _TRUNCATE.update(saved)
        _TRUNCATED_CACHE.clear()  # cut under pins that no longer apply


def _anchor_end(anchor: str):
    """Return the last time of the ``anchor`` source (truncation never moves it)."""
    from ocean_metrics import operators

    obj = read(anchor)
    dim = operators.resolve_dim(obj, "time") if hasattr(obj, "dims") else None
    if dim is None or dim not in obj.indexes or not len(obj.indexes[dim]):
        return None
    return obj.indexes[dim][-1]


def _truncated(ref: SourceRef, obj):
    """Cut ``obj`` to the steps and cells :data:`_TRUNCATE` keeps, if ``ref`` is named.

    Time first, then the horizontal stride: the time cut may join several runs of steps,
    and striding that one result is cheaper than striding each run.
    """
    entry = _TRUNCATE.get(ref.name) if _TRUNCATE else None
    if entry is None or not hasattr(obj, "dims"):
        return obj
    return _strided(_time_cut(ref, obj, entry), entry[3])


def _strided(obj, stride: int):
    """Return ``obj`` on every ``stride``-th horizontal cell (``obj`` itself for 1).

    Rho dims (``xi_rho``/``eta_rho``) take ``slice(0, None, stride)``. A staggered dim
    (:data:`_STAGGERED`) is cut so it stays one shorter than its strided rho dim, as the
    velocity code assumes: it takes every ``stride``-th point from the start, the first
    ``n - 1`` of them. Done on the standardized object, so the grid coordinates attached
    to it (lon/lat/h/mask/angle, ``cell_area``, the depth coordinate) are strided with
    the data; vertical dims are untouched. An object with none of these dims (an
    observation, a forcing file) is returned whole, and so is a dim the stride would
    leave under :data:`_STRIDE_MIN_CELLS` cells (a warning says so): a transect or a
    regridding needs something to work on.
    """
    if stride <= 1:
        return obj
    indexers: dict[str, slice] = {}
    for rho in ("xi_rho", "eta_rho"):
        if rho not in obj.dims:
            continue
        n = len(range(0, obj.sizes[rho], stride))
        if n < _STRIDE_MIN_CELLS:
            warnings.warn(
                f"smoke: a stride of {stride} would leave only {n} cell(s) along "
                f"{rho} (of {obj.sizes[rho]}); keeping that dimension whole",
                stacklevel=2,
            )
            continue
        indexers[rho] = slice(0, None, stride)
        for stag, owner in _STAGGERED.items():
            if owner == rho and stag in obj.dims:
                if obj.sizes[stag] == obj.sizes[rho] - 1:
                    indexers[stag] = slice(0, (n - 1) * stride, stride)
                else:  # not the usual C-grid shape: stride it as it stands
                    indexers[stag] = slice(0, None, stride)
    return obj.isel(indexers) if indexers else obj


def _time_cut(ref: SourceRef, obj, entry):
    """Cut ``obj`` to the time steps ``entry`` (a :data:`_TRUNCATE` value) keeps."""
    steps, anchor, pins, _stride = entry
    from ocean_metrics import operators

    dim = operators.resolve_dim(obj, "time")
    if dim is None or dim not in obj.dims:
        return obj
    candidates = list(range(obj.sizes[dim]))
    if anchor is not None and dim in obj.indexes:
        try:
            # the anchor itself is plain last-N (and must not be asked for its own end)
            end = None if resolve(anchor).name == ref.name else _anchor_end(anchor)
            if end is not None:
                import pandas as pd

                limit = end + pd.Timedelta(_ANCHOR_TOLERANCE)
                inside = [i for i, t in enumerate(obj.indexes[dim]) if t <= limit]
                if inside:
                    candidates = inside
        except (TypeError, ValueError) as exc:  # calendars or types that do not compare
            warnings.warn(
                f"smoke: could not bound {ref.name!r} by the end of {anchor!r} "
                f"({type(exc).__name__}: {exc}); keeping its last {steps} step(s)",
                stacklevel=2,
            )
    keep = set(_ends(candidates, steps))
    if pins and dim in obj.indexes:
        try:
            keep |= _pinned(obj.indexes[dim], candidates, steps, pins)
        except (TypeError, ValueError) as exc:  # calendars or types that do not compare
            warnings.warn(
                f"smoke: could not keep the steps the pages pin of {ref.name!r} "
                f"({type(exc).__name__}: {exc}); keeping only its first and last "
                f"{steps} step(s)",
                stacklevel=2,
            )
    runs = _as_slices(sorted(keep))
    if len(runs) <= 1:
        return obj.isel({dim: runs[0] if runs else slice(0, 0)})
    # Each run cut by a slice, then joined: an integer list would be a dask ``take``,
    # whose shuffle layer over ~100k chunks is rebuilt at every later compute (a
    # minute a lane on a full ROMS run). Variables without the time axis ride along.
    import xarray as xr

    return xr.concat(
        [obj.isel({dim: run}) for run in runs],
        dim=dim,
        data_vars="minimal",
        coords="minimal",
        compat="override",
        join="override",
    )


def _as_slices(positions: list[int]) -> list[slice]:
    """``positions`` (sorted, distinct) as the slices of its contiguous runs.

    A slice of a dask-backed object keeps its chunks as they are, whereas an integer
    list is a ``take`` that builds a far larger graph (for ~100k chunks, seconds per
    compute). ``[0, 1, 5, 6, 7]`` -> ``[slice(0, 2), slice(5, 8)]``.
    """
    runs: list[slice] = []
    for pos in positions:
        if runs and runs[-1].stop == pos:
            runs[-1] = slice(runs[-1].start, pos + 1)
        else:
            runs.append(slice(pos, pos + 1))
    return runs


def _ends(index: list[int], steps: int) -> list[int]:
    """The first and the last ``steps`` positions of ``index``, each once, in order.

    Both ends, so a smoke run still reaches the pages pinned to the start of a run
    (initial conditions, its first month) as well as the latest ones.
    """
    return sorted(set(index[:steps]) | set(index[-steps:]))


def _pinned(index, candidates: list[int], steps: int, pins: TimePins) -> set[int]:
    """Positions among ``candidates`` of ``index`` that ``pins`` ask to keep.

    The nearest step to each instant, if within :data:`PIN_TOLERANCE`; the first and
    last ``steps`` steps inside each window. Raises ``TypeError`` for an index that
    does not compare with a ``Timestamp`` (a cftime calendar).
    """
    import numpy as np
    import pandas as pd

    if not candidates:
        return set()
    sub = index.take(candidates)
    if not isinstance(sub, pd.DatetimeIndex):
        raise TypeError(f"a {type(sub).__name__} time axis cannot be pinned")
    pos = np.asarray(candidates)
    tolerance = pd.Timedelta(PIN_TOLERANCE)
    keep: set[int] = set()
    for t in pins.instants:
        gap = np.abs((sub - t) / tolerance)  # in tolerances, whatever the unit
        nearest = int(gap.argmin())
        if gap[nearest] <= 1:
            keep.add(int(pos[nearest]))
    for lo, hi in pins.windows:
        inside = pos[(sub >= lo) & (sub <= hi)]
        keep.update(int(i) for i in inside[:steps])
        keep.update(int(i) for i in inside[-steps:])
    return keep


def _read_cache_key(ref: SourceRef, qc: Any, kwargs: dict[str, Any]) -> tuple | None:
    """The memo key for one ``read()`` call, or ``None`` to skip caching it.

    Identity is ``(path, name)``; freshness is the catalog file's own
    ``(mtime_ns, size)``, the same pair :func:`ocean_metrics.catalog._catalog_fingerprint`
    already uses to notice a rebuilt catalog -- an edited/rewritten catalog file
    changes this key, so a stale open is never served past that edit. This says
    nothing about the *data* the catalog entry points at (a model rerun in place,
    say) -- exactly like the on-disk aligned-pair cache, which the module docstring
    there already documents as identity-keyed, not content-keyed; ``om.cache.clear()``
    remains the way to force a rebuilt/rerun source to be reread, and now clears this
    memo too. ``None`` when the catalog file cannot be stat'd (a remote or otherwise
    unusual path) -- failing open (no memo) rather than caching under a freshness
    signal that cannot actually detect a change.
    """
    import os

    try:
        st = os.stat(ref.path)
    except (AttributeError, OSError, TypeError):  # (a stub ref has no path to stat)
        return None
    qc_key = json.dumps(qc, sort_keys=True, default=str)
    kwargs_key = json.dumps(kwargs, sort_keys=True, default=str)
    cast = getattr(ref, "cast", None)  # one cast of a transect is its own result
    key = (str(ref.path), ref.name, cast, st.st_mtime_ns, st.st_size)
    return (*key, qc_key, kwargs_key)


def read(source: str | SourceRef, *, qc: Any = None, **kwargs: Any):
    """Open a catalog source and return a CF-standardized Dataset or DataFrame.

    Parameters
    ----------
    source
        An entry name (``"glodap"`` or ``"catalog:name"``) or a :class:`SourceRef`.
    qc
        Per-call override of the entry's own provider-QC policy (a tabular source
        only — see :mod:`ocean_metrics.qc`, whose module docstring is the fuller
        spec): a dict such as ``{"keep": ["GOOD", "SUSPECT"]}`` narrows or widens
        which flag meanings survive, and the string ``"off"`` leaves provider flag
        values completely untouched (fill masking still runs). ``None`` (the
        default) uses the entry's own saved contract unchanged; an entry with no
        ``qc`` contract at all is a no-op regardless of what is passed here.
        Keyword-only so it is never mistaken for a reader keyword and passed on to
        ``entry(**kwargs)`` below.
    **kwargs
        Reader keywords, overriding the entry's own. The one that earns this is
        ``constraints=`` on an ERDDAP table: a mooring's whole record is a large
        download, and ``om.read(entry, constraints={"time>=": "2015-01-01"})``
        subsets it *server-side*, where a later ``select={"time": ...}`` cannot.
        These used to be accepted and silently discarded.

    Repeat calls naming the same entry, the same ``qc=``/``**kwargs``, and an
    unchanged catalog file reuse one already-opened, already-standardized lazy
    result rather than reopening it (see :data:`_READ_CACHE`) -- each caller still
    gets its own shallow copy (independent ``.attrs``/coords, shared lazy data), so
    mutating one caller's result is never visible to another's. Governed by
    :mod:`ocean_metrics.cache`: :func:`ocean_metrics.cache.disable` also disables this
    memo, and :func:`ocean_metrics.cache.clear` also empties it -- call
    ``read.cache_clear()`` directly to do just that without touching the on-disk
    cache. Under :func:`truncate_time` the cut result is memoized too (see
    :data:`_TRUNCATED_CACHE`), so a source is cut once per truncation, not per call.
    A bare ``cache=False`` passed to :func:`ocean_metrics.compare`/``align()``
    is a per-call flag, not :func:`ocean_metrics.cache.disable`, so it still benefits
    from (and populates) this memo across one fan's comparisons.
    """
    from ocean_metrics import cache as _cache

    ref = source if isinstance(source, SourceRef) else resolve(source)
    meta = ref.metadata

    use_memo = _cache.enabled()
    key = _read_cache_key(ref, qc, kwargs) if use_memo else None
    # a source being cut is looked up (and stored) under its own truncated key, so the
    # cut -- which can read another source and builds a dask graph -- happens once
    entry = _TRUNCATE.get(ref.name) if _TRUNCATE else None
    tkey = (key, entry) if key is not None and entry is not None else None
    if tkey is not None and tkey in _TRUNCATED_CACHE:
        _TRUNCATED_CACHE.move_to_end(tkey)
        return _TRUNCATED_CACHE[tkey].copy(deep=False)

    if key is not None and key in _READ_CACHE:
        _READ_CACHE.move_to_end(key)
        obj = _READ_CACHE[key]
    else:
        obj = _read_uncached(ref, meta, qc, kwargs)
        if key is not None:
            _READ_CACHE[key] = obj
            _READ_CACHE.move_to_end(key)
            while len(_READ_CACHE) > _READ_CACHE_MAXSIZE:
                _READ_CACHE.popitem(last=False)

    if key is None:  # memo disabled (or no stat-able catalog file): nothing is stored
        return _truncated(ref, obj)
    cut = _truncated(ref, obj.copy(deep=False))
    if tkey is not None:
        _TRUNCATED_CACHE[tkey] = cut
        _TRUNCATED_CACHE.move_to_end(tkey)
        while len(_TRUNCATED_CACHE) > _TRUNCATED_CACHE_MAXSIZE:
            _TRUNCATED_CACHE.popitem(last=False)
        return cut.copy(deep=False)
    return cut


def _cache_clear() -> None:
    """Empty the open memo and its truncated cuts, and the cast tables built from it."""
    _READ_CACHE.clear()
    _TRUNCATED_CACHE.clear()
    casts._TABLES.clear()


read.cache_clear = _cache_clear  # type: ignore[attr-defined]


def _read_uncached(
    ref: SourceRef, meta: dict[str, Any], qc: Any, kwargs: dict[str, Any]
):
    """The actual open + standardize, uncached -- see :func:`read`'s own memo."""
    if getattr(ref, "cast", None) is not None:  # one cast of a transect, not an entry
        return casts.read_cast(ref, qc=qc, **kwargs)
    import intake

    cat = intake.from_yaml_file(str(ref.path))
    entry = cat[ref.name]
    # An intake v2 entry is called to re-parameterize it; calling it with nothing would
    # also work but reads oddly, so only when there is something to say.
    url = None
    if entry.kwargs.get("engine") == "kerchunk":
        # A chained reader has no single data object and intake raises ValueError from
        # the property; such an entry is not a kerchunk one.
        with contextlib.suppress(Exception):
            url = entry.data.url
    if isinstance(url, str):
        # A kerchunk reference is opened by build.open_reference rather than by the
        # reader's own read(): one dask layer at the storage chunks, and a
        # remote_protocol given instead of guessed -- see that function. The entry's
        # kwargs are what the catalog saved; the caller's override them, as when an
        # intake entry is called.
        from ocean_metrics import build

        merged = {**entry.kwargs, **kwargs}
        obj = build.open_reference(
            url,
            storage_options=entry.data.storage_options or None,
            **{k: v for k, v in merged.items() if k not in ("args", "engine")},
        )
    else:
        obj = entry(**kwargs).read() if kwargs else entry.read()
    subject = meta.get("datasetID") or meta.get("title") or ref.name

    if meta.get("model") == "roms" or meta.get("loader") == "ocean_metrics.roms":
        from ocean_metrics import roms

        # derive_velocity left at its default (False): geographic velocity is
        # derived on demand instead, only once a caller's request actually names
        # it -- see roms.standardize's own docstring and
        # ocean_metrics.comparison.prepare_source/_variable_available.
        # `time` is the coordinate standardize leaves, whatever the file called it.
        return _in_utc(roms.standardize(obj, meta), meta, "time", subject=subject)

    # Point sources (e.g. ERDDAP tabledap, via add_erddap_source) come back as a
    # DataFrame rather than a Dataset — same metadata contract, different renaming and
    # time-decoding calls, since pandas has no .variables/.assign_coords.
    is_frame = hasattr(obj, "columns")

    if is_frame:
        # Applied here, before the standard_names rename just below: the saved
        # contract's flags/pairs reference the original (unrenamed) column names --
        # see ocean_metrics.qc's module docstring.
        from ocean_metrics.qc import apply as _apply_qc

        obj = _apply_qc(obj, meta, qc)
        # The entry's name, so a table's warnings (tabular._subject_of) can say which
        # source they are about when the entry declares no datasetID or title.
        obj.attrs = {**obj.attrs, "source_name": ref.name}

        # A table whose time is split over several columns (``time_columns``) gets one
        # time column here: after qc, whose contract names the original columns, and
        # before the rename below, which has no business with the pieces.
        if meta.get("time_columns"):
            from ocean_metrics import tabular

            obj = tabular.apply_table_options(obj, meta, subject=subject)

    if not is_frame:
        # The entry's ``units`` map, ``{original_variable_name: unit}``, stamped onto
        # each named variable's ``units`` attribute. A product that spells its units
        # some other way (Cravatte et al.'s ADCP sections carry ``unit: "cm/s"``, which
        # nothing downstream reads) is declared right once, in the catalog, rather
        # than patched in every caller. Keyed by the *original* names and applied
        # before the standard_names rename just below, the same keying the table path
        # uses (see ocean_metrics.tabular._units_map, which reads this same key for a
        # DataFrame -- the reason a frame is left out here). A name the data does not
        # carry is skipped. Functional, so the Dataset the reader handed back is never
        # touched.
        for name, unit in (meta.get("units") or {}).items():
            if name in obj.variables:
                obj = obj.assign({name: obj[name].assign_attrs(units=str(unit))})

    # Generic/obs: light CF rename from the entry's standard_names map (cf.standardize
    # will do axis detection + units later). Skip any rename whose target already exists
    # or is claimed twice — the mapping has to stay one-to-one for rename() to work.
    rename: dict[str, str] = {}
    existing = set(obj.columns) if is_frame else set(getattr(obj, "variables", {}))
    for src, dst in (meta.get("standard_names") or {}).items():
        if src not in existing or dst in rename.values() or dst in existing:
            continue
        rename[src] = dst
    if rename:
        obj = obj.rename(columns=rename) if is_frame else obj.rename(rename)
    if rename and not is_frame:
        # The catalog's declared standard name is the authority, so each renamed
        # variable's own ``standard_name`` attribute is made to agree with it,
        # overwriting whatever the file said. Renaming alone leaves a wrong attribute
        # standing, and downstream code reads ``attrs["standard_name"] or name`` (see
        # ocean_metrics.units.find_variable, and the pair-spec mismatch check in
        # ocean_metrics.comparison): a product like the Holte & Talley MLD climatology
        # carries self-named attributes (``mld_dt_mean`` says ``"mld_dt_mean"``), so the
        # variable would be renamed to its CF name and still be reported, and looked
        # up, under the old one. A DataFrame has no per-column attrs, so this is the
        # Dataset's alone.
        #
        # Functional, one variable at a time: ``assign`` builds a new Dataset, and
        # each step reads the previous one so a coordinate carried inside a later
        # variable's DataArray already has its stamp. Nothing is written into an
        # existing attrs dict, so the Dataset the reader handed back -- which it may
        # still hold -- is never touched. ``assign`` with an existing name keeps a
        # coordinate a coordinate and a data variable a data variable, so there is no
        # need to sort the renamed names into the two. Only a renamed variable whose
        # attribute is missing or disagrees is touched, which leaves an entry whose
        # attributes already match -- the usual case, since the map was derived from
        # them -- on exactly the path it took before; nothing else changes.
        for dst in rename.values():
            if obj[dst].attrs.get("standard_name") != dst:
                obj = obj.assign({dst: obj[dst].assign_attrs(standard_name=dst)})

    # A moored/fixed station read directly as xarray (rather than built through
    # ocean_metrics.tabular.to_dataset, which already collapses this for a table) can
    # carry its position as size-1 X/Y *dimension* coordinates on their own separate
    # dims (SEANOE's ADCP moorings, e.g. LATITUDE/LONGITUDE each on their own length-1
    # dim) rather than the scalar lon/lat every station-shaped consumer expects
    # (ocean_metrics.align.point_of, and tabular's own convention). A coordinate on a
    # dim the data variable doesn't share is silently dropped when the variable is
    # extracted (ds[var]), so the fixed position never reaches it -- point_of then
    # sees no position at all and the field is mistaken for a bare grid facet.
    # Squeezed here (kept as a scalar, not dropped) so every variable in the Dataset
    # carries it, the same shape ocean_metrics.tabular.to_dataset already produces for
    # a point read as a table. A real grid is left alone -- a size-1 horizontal axis
    # there is a genuine (if degenerate) grid cell, not a station's fixed position --
    # and resolve_dim already returns None for a 2-D (curvilinear) lon/lat, so those
    # are never touched either way.
    if not is_frame and str(meta.get("featureType") or "").lower() != "grid":
        from ocean_metrics.operators import resolve_dim

        singleton_horizontal = [
            d
            for d in (resolve_dim(obj, "X"), resolve_dim(obj, "Y"))
            if d is not None and d in obj.dims and obj.sizes[d] == 1
        ]
        if singleton_horizontal:
            obj = obj.squeeze(singleton_horizontal, drop=False)

    # Sources are opened with decode_times=False (ocean time units are often non-CF and
    # make xarray refuse the whole file), so decode here instead — otherwise time comes
    # back as raw integers (Dataset) or ISO8601 strings (DataFrame, e.g. ERDDAP's
    # "time (UTC)"). Undecodable units (WOA's "months since ...") return None and are
    # left alone.
    tname = (meta.get("axes") or {}).get("T")
    if is_frame and not tname and meta.get("time_columns"):
        from ocean_metrics import tabular

        tname = tabular.joined_time_column(obj, meta)  # the joined column is the axis
    if is_frame and tname and tname in obj.columns:
        from ocean_metrics import tabular

        # Naive timestamps are the entry's declared local time (time_zone /
        # utc_offset_h) and become UTC here, once; with nothing declared they were UTC
        # all along, and an offset-carrying one is converted as it stands.
        # decode_time_column also reads a CF "<n> since <date>" stated in the column's
        # own name, which a bare pandas parse turns into dates in 1970.
        decoded = tabular.decode_time_column(obj[tname], tname, meta, subject=subject)
        obj = obj.assign(**{tname: decoded})
    elif not is_frame and tname and tname in getattr(obj, "variables", {}):
        from ocean_metrics.build import _decode_times

        decoded = _decode_times(obj, obj[tname])
        if decoded is not None:
            # on its own dims: a bare array makes a transect's time a new dimension
            obj = obj.assign_coords({tname: (obj[tname].dims, decoded)})
    if not is_frame:
        obj = _in_utc(obj, meta, tname, subject=subject)
        obj = _with_month_coordinate(obj, meta)
    return obj


def _in_utc(obj, meta: dict[str, Any], tname: str | None, *, subject: str):
    """Return ``obj`` with its time coordinate shifted from the declared zone to UTC.

    An xarray ``datetime64`` is always naive, so it cannot say what zone it is in; an
    entry that declares ``time_zone`` / ``utc_offset_h`` (see
    :mod:`ocean_metrics.time_zone`) is saying its clock readings are *local*. They are
    shifted to UTC here, once, as the tabular read does for a column of timestamps, and
    the coordinate gains ``source_time_zone`` to say what the source kept. ``tname`` is
    the entry's time axis; failing that, a coordinate called ``time``. Returns ``obj``
    untouched when nothing is declared (or UTC is), which is every source that does not
    say -- no values change.

    A declared zone on a time axis that never became ``datetime64`` (undecodable units,
    cftime dates) cannot be applied; that is warned about rather than silently dropped.
    """
    label = time_zone.time_zone_label(meta)  # also validates the declaration
    if label is None:
        return obj
    variables = getattr(obj, "variables", {})
    name = next((n for n in (tname, "time") if n and n in variables), None)
    if name is None:
        return obj
    time = obj[name]
    if time.dtype.kind != "M":
        import warnings

        warnings.warn(
            f"{subject}: declares time_zone {label}, but its time axis {name!r} is not "
            f"a datetime64 (dtype {time.dtype}) -- the zone could not be applied and "
            "the times are as the file states them.",
            stacklevel=2,
        )
        return obj
    shifted = time_zone.localize_naive_datetime64(time.values, meta, subject=subject)
    return obj.assign_coords(
        {name: (time.dims, shifted, {**time.attrs, "source_time_zone": label})}
    )


def _with_month_coordinate(obj, meta: dict[str, Any]):
    """Return ``obj`` with a 1-D ``month`` coordinate (1..12) on a monthly climatology.

    The time axis of WOA's monthly climatology is left undecoded on purpose (see
    :func:`ocean_metrics.build._decode_times`): ``months since 1955-01-01`` names no
    fixed span, and the twelve steps are not dates in any year. That is exactly what
    keeps ``aggregate={"time": {"groupby": "month", ...}}`` from working on them --
    there is no calendar to read a month from -- unless the months are given as a
    coordinate of their own, which :func:`ocean_metrics.operators._time_group_key` then
    groups by. This supplies it.

    The month is read off the time *values*, not their order in the file: a step is
    ``floor(value)`` months after the epoch of the units, so with an epoch in month
    ``E`` it is month ``(E - 1 + floor(value)) % 12 + 1``. WOA stamps each month at
    its middle (``396.5`` against ``months since 1955-01-01`` is January, ``397.5``
    February), and flooring is what takes the half-month off. The epoch's own month
    is honoured rather than assumed to be January, since a product is free to count
    from anywhere.

    Applied to a climatology declared ``climatology_period: monthly``, and to any
    climatology whose undecoded time has exactly twelve steps. Everything else --
    a single month's entry, an annual climatology, a decoded calendar axis -- is
    returned untouched, as is an object that already has a ``month``. A declared
    monthly climatology whose time cannot be read this way (no ``months since``
    units, or twelve steps that are not twelve different months) warns rather than
    staying silent, since the aggregate it was built for will then fail on grouping.
    """
    import re
    import warnings

    import numpy as np

    from ocean_metrics.operators import resolve_dim

    declared = str(meta.get("climatology_period") or "").lower() == "monthly"
    if not meta.get("climatology") or "month" in getattr(obj, "coords", {}):
        return obj
    dim = resolve_dim(obj, "T")
    if dim is None or dim not in obj.coords or obj.coords[dim].dims != (dim,):
        return obj
    time = obj.coords[dim]
    if np.issubdtype(time.dtype, np.datetime64) or not (declared or time.size == 12):
        return obj

    match = re.match(
        r"\s*months\s+since\s+(\d{4})-(\d{1,2})",
        str(time.attrs.get("units", "")),
        re.IGNORECASE,
    )
    months = None
    if match and time.size == 12:
        values = np.asarray(time.values, dtype=float)
        if np.isfinite(values).all():
            months = (int(match.group(2)) - 1 + np.floor(values).astype(int)) % 12 + 1
    if months is None or len(set(months.tolist())) != 12:
        if declared:
            warnings.warn(
                f"{meta.get('title') or 'a monthly climatology'} is declared "
                "climatology_period: monthly, but its time axis does not hold twelve "
                "different months ('months since ...' units, twelve steps), so no "
                "'month' coordinate was added and a groupby month will not work on it.",
                stacklevel=2,
            )
        return obj
    return obj.assign_coords(
        month=(dim, months, {"long_name": "calendar month of the climatology step"})
    )


#: Keys naming the time axis in a ``select``, in any accepted spelling. An entry's own
#: ``axes["T"]`` (ERDDAP spells it ``"time (UTC)"``) is added to these per call.
_TIME_KEYS = frozenset({"time", "T", "t"})


def erddap_constraints(
    meta: dict[str, Any],
    select: dict[str, Any] | None = None,
    time_window: tuple[Any, Any] | None = None,
) -> dict[str, str]:
    """Return the ERDDAP ``constraints`` narrowing a tabledap read to the time wanted.

    Tabledap hands back a finished table in one request, so a read narrowed *after* it
    returns has already been paid for in full — unlike a lazily-opened gridded source,
    where xarray simply never fetches what a later ``select`` discards. That is why
    this exists for one protocol rather than as a general feature: it turns the time
    part of a ``select``, and the window a skill map derives from its test lane, into
    ``time>=``/``time<=`` so the narrowing happens on the server.

    Both are honoured together, tightest bound winning, since they mean the same thing
    from different directions: one is the window the caller asked for, the other the
    window the pipeline worked out on its own.

    Purely an optimization. The caller applies the same ``select`` in memory either
    way — ERDDAP's inclusive string comparison is not quite xarray's slice, and the
    in-memory pass is what makes the result identical whether or not this fires. So
    every ``{}`` returned here (a gridded entry, a ``select`` naming no time, a value
    that will not read as one) costs bandwidth and never correctness.

    ``meta`` is the entry's metadata. Anything without a ``tabledap`` endpoint returns
    ``{}``: every non-ERDDAP catalog, and ERDDAP's own griddap entries, which are
    opened as OPeNDAP and are lazy already.
    """
    if not meta.get("tabledap"):
        return {}

    names = _TIME_KEYS | {(meta.get("axes") or {}).get("T")}
    lo = hi = None
    for key, value in (select or {}).items():
        if key in names:
            lo, hi = _tightest((lo, hi), _time_span(value))
    if time_window is not None:
        start, stop = time_window
        lo, hi = _tightest((lo, hi), (_stamp(start), _stamp(stop)))

    out: dict[str, str] = {}
    if lo is not None:
        out["time>="] = lo.strftime("%Y-%m-%dT%H:%M:%SZ")
    if hi is not None:
        out["time<="] = hi.strftime("%Y-%m-%dT%H:%M:%SZ")
    return out


def _stamp(value: Any):
    """Return ``value`` as a tz-naive UTC :class:`pandas.Timestamp`, or ``None``.

    ``None`` for anything that will not read as a time, which is the check standing
    between a non-time ``select`` and a nonsense constraint: ``pd.Timestamp(0)`` is
    a perfectly good 1970, and ``select={"depth": 0}`` must not become one.
    """
    import pandas as pd

    if value is None or isinstance(value, bool):
        return None
    try:
        t = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if t is pd.NaT:
        return None
    return t.tz_convert("UTC").tz_localize(None) if t.tz is not None else t


def _time_span(value: Any) -> tuple[Any, Any]:
    """Return ``(start, stop)`` covering one ``select`` value, ``(None, None)`` if none.

    Follows :func:`ocean_metrics.operators.select`'s reading of the same value, so the
    server is asked for exactly what the in-memory pass will keep. In particular a
    partial date is a *span*: ``"2012-01"`` is all of January, and the ``stop`` of
    ``slice("2012-01", "2012-03")`` is the end of March, not its first instant —
    xarray's partial-datetime indexing, which a bare ``Timestamp`` would truncate to
    a single day and quietly drop the rest of the month from the download.
    """
    import pandas as pd

    if isinstance(value, dict):  # the YAML-friendly spelling of a slice
        value = slice(value.get("min"), value.get("max"))
    if isinstance(value, slice):
        return _span_of(value.start)[0], _span_of(value.stop)[1]
    if isinstance(value, list | tuple | set):
        spans = [s for v in value if (s := _span_of(v)) != (None, None)]
        if not spans:
            return None, None
        return min(s[0] for s in spans), max(s[1] for s in spans)
    if isinstance(value, str) and value in ("mean", "surface"):
        # a reduction or a depth keyword that wandered in; not a time
        return None, None
    if hasattr(value, "__array__") and not isinstance(value, pd.Timestamp):
        return _time_span(list(pd.Series(value)))
    return _span_of(value)


def _span_of(value: Any) -> tuple[Any, Any]:
    """Return ``(start, stop)`` for one scalar: a period's extent, or an instant."""
    import pandas as pd

    if isinstance(value, str):
        try:
            period = pd.Period(value)
        except (TypeError, ValueError):
            return None, None
        return _stamp(period.start_time), _stamp(period.end_time)
    stamp = _stamp(value)
    return stamp, stamp


def _tightest(a: tuple[Any, Any], b: tuple[Any, Any]) -> tuple[Any, Any]:
    """Intersect two ``(lo, hi)`` bounds, ignoring the ``None`` ends of either."""
    los = [x for x in (a[0], b[0]) if x is not None]
    his = [x for x in (a[1], b[1]) if x is not None]
    return (max(los) if los else None, min(his) if his else None)
