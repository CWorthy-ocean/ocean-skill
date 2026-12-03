"""Helpers for building intake v2 catalogs with the ocean-metrics metadata contract.

Two steps, deliberately simple:

1. :func:`make_kerchunk` — turn a list of files into one virtual store (VirtualiZarr →
   kerchunk reference). For ROMS the separate grid file can be merged in, so the
   store is self-contained.
2. :func:`add_source` — add that store (or any readable source) to a catalog,
   deriving metadata by *querying the data*: time/lon/lat/depth extents, the coordinate
   and variable mappings (cf-xarray), and a featureType guess from the dimensions.

Typical use::

    from ocean_metrics.build import make_kerchunk, new_catalog, add_source, save

    make_kerchunk(sorted(out.glob("output_bgc.*.nc")), "refs/gom_bgc.parquet",
                  grid=GRID)

    cat = new_catalog(title="GOM offline run")
    add_source(cat, "GOM_bgc", "refs/gom_bgc.parquet")
    save(cat, "catalogs/gom.yaml")

Two one-call wrappers cover the shapes that repeat, so neither the per-stream
kerchunk dance nor a column of near-identical ``add_source`` lines has to be
written out each time:

:func:`build_kerchunk` — a model run's output streams, one reference each. Its
return value is exactly what :func:`build_catalog` takes, so the two compose::

    refs = build_kerchunk({"GOM_bgc": "output_bgc.*.nc", "GOM_his": "output_his.*.nc"},
                          root=run_dir, grid=GRID)
    # restart files hold more than one time record per file; keep="latest-per-file"
    # drops the earlier ones instead of letting them scramble the time axis
    refs |= build_kerchunk({"GOM_rst": "output_rst.*.nc"}, root=run_dir, grid=GRID,
                           keep="latest-per-file")
    build_catalog(refs, "catalogs/gom.yaml", title="GOM offline run")

:func:`build_catalog` — many URLs sharing one set of options::

    build_catalog(
        {"MODIS Aqua January Monthly Climatology": jan_url,
         "MODIS Aqua February Monthly Climatology": feb_url},
        "catalogs/modis_aqua.yaml",
        title="MODIS Aqua",
        storage_options={"simplecache": {"same_names": True}},
    )

:func:`ensure_catalog` — both of the above, run only when the output changed. For a
notebook that should build the catalog the first time and rebuild it only if the model
was rerun (it also clears :mod:`ocean_metrics.cache`, which is keyed on the catalog, not
the data)::

    ensure_catalog({"his": "run_his.*.nc", "bgc": "run_bgc.*.nc"},
                   root=run_dir, grid=GRID, out="catalogs/run.yaml")

Catalog authoring is expected to become its own project eventually; this is the minimum
that keeps ocean-metrics self-sufficient.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import os
import re
import struct
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ocean_metrics import _stacklevel, depth_convention, time_zone
from ocean_metrics.cf import find_coord

__all__ = [
    "ROMS_STANDARD_NAMES",
    "add_boundary_sources",
    "add_catalog",
    "add_copernicus_source",
    "add_erddap_source",
    "add_forcing_source",
    "add_initial_conditions",
    "add_river_source",
    "add_source",
    "add_sources",
    "build_catalog",
    "build_kerchunk",
    "detect_concat",
    "discover_opendap_files",
    "ensure_catalog",
    "guess_feature_type",
    "join_boundary_sides",
    "make_kerchunk",
    "new_catalog",
    "order_segments",
    "save",
    "tolerant_hdf_attrs",
]

#: Fallback variable → CF standard_name map for ROMS/MARBL output, which mostly lacks
#: ``standard_name`` attributes. Variables carrying their own ``standard_name`` win --
#: except, for ROMS output, the grid variables (``h``, ``mask_rho``, ... -- never
#: mapped, see :data:`ocean_metrics.roms.GRID_VARIABLE_NAMES`) and ``zeta``, which is
#: always the entry below whatever the file says, since the loader finds the grid and
#: the free surface by those names. After this map ``_probe`` also tries
#: :func:`ocean_metrics.vocabulary.resolve_name` --
#: this map exists for names the shared vocabulary deliberately doesn't carry (``zeta``,
#: ``u``, ``v``, ``hbls``, ``FG_CO2`` are too short/generic to be global aliases); most
#: of the tracer names below (``NO3``, ``PO4``, ...) are already in the vocabulary too,
#: kept here so this map alone still fully describes ROMS/MARBL output on its own.
#: Component chlorophylls (spChl/diatChl/…) are unmapped: CF's name means the total.
ROMS_STANDARD_NAMES: dict[str, str] = {
    "temp": "sea_water_potential_temperature",
    "salt": "sea_water_practical_salinity",
    "zeta": "sea_surface_height_above_geoid",
    "u": "sea_water_x_velocity",
    "v": "sea_water_y_velocity",
    "w": "upward_sea_water_velocity",
    # UCLA ROMS calc_pflx online diagnostic: baroclinic pressure flux, grid-relative
    # and staggered like u/v; m4 s-3 = W m-1 / rho0. ocean-metrics custom names (CF has none).
    "up": "x_baroclinic_pressure_flux",
    "vp": "y_baroclinic_pressure_flux",
    # ROMS' KPP surface boundary-layer depth is CF's "mixed layer thickness defined by
    # mixing scheme": the model's own diagnostic, not a threshold-criterion MLD (those
    # are the ``mld`` calculator's). The vocabulary still relates it to the broad
    # ``ocean_mixed_layer_thickness``, so a search for ``mld`` finds it either way.
    "hbls": "ocean_mixed_layer_thickness_defined_by_mixing_scheme",
    "NO3": "mole_concentration_of_nitrate_in_sea_water",
    "PO4": "mole_concentration_of_phosphate_in_sea_water",
    "SiO3": "mole_concentration_of_silicate_in_sea_water",
    "NH4": "mole_concentration_of_ammonium_in_sea_water",
    "Fe": "mole_concentration_of_dissolved_iron_in_sea_water",
    "O2": "mole_concentration_of_dissolved_molecular_oxygen_in_sea_water",
    "DIC": "mole_concentration_of_dissolved_inorganic_carbon_in_sea_water",
    "ALK": "sea_water_alkalinity_expressed_as_mole_equivalent",
    "FG_CO2": "surface_downward_mole_flux_of_carbon_dioxide",
}


# --------------------------------------------------------------------------- kerchunk


@contextlib.contextmanager
def tolerant_hdf_attrs():
    r"""Let the HDF parser survive attributes that are not valid UTF-8.

    ROMS ``tides.F90`` leaves its ``info`` buffer uninitialized and ignores the
    ``nf90_get_att`` status, so output carries a ``forcing_info`` global attribute with
    raw memory bytes (e.g. ``b'TIDES:\\xc0\\x89\\x0ck\\x01'``). virtualizarr's parser
    decodes attributes strictly and dies on it. Patching the files works but the bug
    recurs on every run until ROMS itself is fixed, so decode leniently here instead.
    """
    import numpy as np
    import virtualizarr.parsers.hdf.hdf as vzhdf

    hidden = {
        "REFERENCE_LIST",
        "CLASS",
        "DIMENSION_LIST",
        "NAME",
        "_Netcdf4Dimid",
        "_Netcdf4Coordinates",
        "_nc3_strict",
        "_NCProperties",
    }
    original = vzhdf._extract_attrs

    def lenient(h5obj, links_and_references=False):
        # Newer virtualizarr passes an opt-in flag for its links/object-references
        # convention, which nothing here turns on; leave that path to its own code.
        if links_and_references:
            return original(h5obj, links_and_references)
        attrs = {}
        for name, v in h5obj.attrs.items():
            if name in hidden:
                continue
            if isinstance(v, bytes):
                v = v.decode("utf-8", errors="replace") or " "
            elif isinstance(v, np.ndarray | np.number | np.bool_):
                if v.dtype.kind == "S":
                    v = v.astype(str)
                elif v.size == 1:
                    v = v.flatten()[0]
                    if isinstance(v, np.ndarray | np.number | np.bool_):
                        v = v.tolist()
                else:
                    v = v.tolist()
            elif isinstance(v, vzhdf.h5py._hl.base.Empty):
                v = ""
            if isinstance(v, str) and v == "DIMENSION_SCALE":
                continue
            attrs[name] = v
        return attrs

    vzhdf._extract_attrs = lenient
    try:
        yield
    finally:
        vzhdf._extract_attrs = original


@contextlib.contextmanager
def _silence_unstable_zarr_dtype():
    r"""Mute zarr-python's ``UnstableSpecificationWarning`` while building refs.

    ROMS char variables (e.g. ``spherical``, a single ``'T'``) are numpy ``|S1``.
    virtualizarr models every array's metadata as a Zarr **V3** object internally, and
    zarr-python warns that ``|S1`` has no ratified V3 spec. But we only ever serialize
    **kerchunk** references, which are Zarr **V2** metadata where ``|S1`` is fully
    specified and stable — so the warning is noise here. It is scoped to the kerchunk
    write path on purpose: if a V3-native writer (icechunk, ``to_zarr``) is ever added,
    it must NOT be wrapped in this, because then the instability is real.
    """
    try:
        from zarr.errors import UnstableSpecificationWarning
    except ImportError:  # older/newer zarr without this symbol: nothing to mute
        yield
        return
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UnstableSpecificationWarning)
        yield


def _is_remote(target) -> bool:
    """Whether ``target`` is an http(s) URL rather than a local path."""
    return str(target).startswith(("http://", "https://"))


def _local_path(target) -> Path:
    """``target`` as an absolute local path, with ``~`` expanded.

    Relative paths are anchored to the cwd: obstore needs an absolute one, and a bare
    ``grid.nc`` otherwise becomes ``file://grid.nc`` with an empty store root, failing
    with "InvalidPath" and no mention of the path being relative. ``abspath`` rather
    than ``resolve``: it collapses ``..`` but leaves symlinks alone, so a symlinked run
    directory stays the path written into the reference.
    """
    return Path(os.path.abspath(Path(target).expanduser()))


def _store_for(target):
    """Return ``(url, store)`` for one file, local or remote.

    virtualizarr reads chunks through an obstore backend, so a remote source needs
    an ``HTTPStore`` rather than a ``LocalStore``. Remote only works where the server
    serves the **raw file with byte ranges** — a plain OPeNDAP/DAP endpoint does not
    (it speaks a query protocol, not file bytes) and will fail here even though
    ``xarray.open_dataset`` reads it happily. See :func:`make_kerchunk`.
    """
    from obstore.store import HTTPStore, LocalStore

    url = str(target)
    if _is_remote(url):
        # allow_http is off by default in object_store, and a plain http:// URL then
        # fails to even build the request ("BadScheme"). Real archives are https, but
        # test servers and intranet hosts are not, and the default error names neither.
        return url, HTTPStore.from_url(
            url.rsplit("/", 1)[0],
            client_options={"allow_http": url.startswith("http://")},
        )
    # expanduser: "~/refs/grid.nc" reaches obstore as a *literal* tilde directory and
    # fails with "Unable to canonicalize filesystem root", which gives no hint that the
    # path simply was not expanded. Absolute: see _local_path.
    path = _local_path(url)
    # is_file: obstore reports a missing file as "Unable to canonicalize filesystem
    # root: <parent dir>" — naming the wrong path and never saying the file is absent,
    # so a path copied from another machine reads as a broken store, not an absent file.
    if not path.is_file():
        raise FileNotFoundError(f"no such file: {path}")
    return f"file://{path}", LocalStore(prefix=path.parent)


#: Leading bytes that identify a file's container format. NetCDF is two unrelated
#: formats wearing one extension: netCDF-4 is HDF5, netCDF-3 ("classic"/64-bit/CDF-5)
#: is not, and each needs a different virtualizarr parser. ROMS commonly writes
#: netCDF-4 output alongside a netCDF-3 grid file, so one store can need both.
_MAGIC = {
    b"\x89HDF": "hdf5",
    b"CDF\x01": "netcdf3",
    b"CDF\x02": "netcdf3",
    # CDF-5 is netCDF-3's 64-bit-data variant, kept distinct from "netcdf3" because
    # whether it can be read at all depends on which virtualizarr is installed: the
    # kerchunk-backed NetCDF3Parser is scipy-backed and scipy supports CDF-1/CDF-2
    # only, while the native parser reads all three. See _netcdf3_reads_cdf5.
    b"CDF\x05": "cdf5",
}


def _file_format(target) -> str | None:
    """Container format of ``target`` from its magic number; ``None`` if unreadable.

    Sniffing the bytes rather than trusting the extension: ``.nc`` says nothing about
    which of the two formats is inside, and guessing wrong surfaces as h5py's
    "file signature not found", which names neither the file nor the reason.
    """
    if _is_remote(target):
        return None  # would need a range request; callers fall back to the default
    try:
        with open(Path(target).expanduser(), "rb") as fh:
            head = fh.read(4)
    except OSError:
        return None
    return _MAGIC.get(head)


#: Byte width of one value of each classic-format ``nc_type`` code (the enum is fixed
#: across CDF-1/2/5; only how *counts* and *offsets* are encoded changes with version).
_NC3_ITEMSIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 4, 6: 8, 7: 1, 8: 2, 9: 4, 10: 8, 11: 8}


def _netcdf3_expected_size(path: Path) -> int | None:
    """Compute the byte size ``path``'s own classic-format header says it should be.

    Unlike HDF5, netCDF-3/64-bit-offset/CDF-5 keep no field recording the file's true
    total size, so ``netCDF4.Dataset`` (and even a full read of a variable's data)
    opens a truncated file without error -- confirmed empirically: cutting anywhere
    from 8 bytes to a whole record off the end of a real CDF-5 file still opens and
    reads clean, the missing tail coming back silently zero-filled. This walks the
    header by hand (the same information netCDF-C's own ``NC_begins`` derives it from)
    and computes the size the file needs to actually be, so the caller can compare it
    against ``path.stat().st_size`` itself.

    Reimplements enough of the classic header layout to do this -- there is no
    virtualizarr/scipy/netCDF4 call that exposes it, and scipy's own classic-netCDF
    reader (``kerchunk``'s ``NetCDF3Parser`` when it isn't the native one) cannot even
    open CDF-5 to begin with. CDF-1 (classic), CDF-2 (64-bit offset), and CDF-5
    (64-bit data) share one layout; only the widths of list/name/dimension-length
    counts (4 bytes for CDF-1/2, 8 for CDF-5) and of a variable's ``begin`` offset
    (4 bytes for CDF-1, 8 for CDF-2/5) differ, both handled via ``version`` below.
    Verified byte-for-byte against ``netCDF4``-python-written CDF-1/2/5 files across
    fixed-only, record, single-unpadded-record-variable, and zero-record shapes.

    Returns ``None`` when the record count is the "streaming" sentinel (all bits set)
    -- a shape used by some writers that means "unknown, check the file" and gives no
    number to size the record section against; the caller then falls back to
    considering the file ready (nothing here says otherwise).
    """
    with open(path, "rb") as fh:

        def read(n: int) -> bytes:
            chunk = fh.read(n)
            if len(chunk) != n:
                raise EOFError(f"header ends after {fh.tell()} byte(s)")
            return chunk

        def int32() -> int:
            return struct.unpack(">i", read(4))[0]

        def ceil4(n: int) -> int:
            return (n + 3) & ~3

        magic = read(4)
        if magic[:3] != b"CDF" or magic[3] not in (1, 2, 5):
            raise ValueError(f"not a netCDF classic-format header: {magic!r}")
        version = magic[3]

        # NON_NEG: a count, name length, or dimension length -- 8 bytes in CDF-5,
        # 4 bytes (the usual case) in CDF-1/CDF-2.
        def nonneg() -> int:
            return struct.unpack(">q", read(8))[0] if version == 5 else int32()

        # OFFSET: where a variable's data begins -- 8 bytes from CDF-2 onward (large
        # files were the reason 64-bit-offset exists at all), 4 bytes in CDF-1 only.
        def offset() -> int:
            return struct.unpack(">q", read(8))[0] if version >= 2 else int32()

        def name() -> None:
            read(ceil4(nonneg()))  # length-prefixed, then padded; bytes unused here

        def skip_attr_list() -> None:
            tag = int32()
            n = nonneg()
            if tag == 0 and n == 0:
                return  # ABSENT
            if tag != 0x0C:
                raise ValueError(f"bad attribute-list tag {tag:#x}")
            for _ in range(n):
                name()
                nc_type = int32()
                nelems = nonneg()
                read(ceil4(nelems * _NC3_ITEMSIZE[nc_type]))

        numrecs = nonneg()
        streaming = -1  # the sentinel (all bits set) reads back as -1 either width
        if numrecs == streaming:
            numrecs = None

        tag = int32()
        ndims = nonneg()
        if not (tag == 0x0A or (tag == 0 and ndims == 0)):
            raise ValueError(f"bad dimension-list tag {tag:#x}")
        dim_lengths = []
        for _ in range(ndims):
            name()
            dim_lengths.append(nonneg())  # 0 marks the one unlimited/record dim

        skip_attr_list()  # global attributes

        tag = int32()
        nvars = nonneg()
        if not (tag == 0x0B or (tag == 0 and nvars == 0)):
            raise ValueError(f"bad variable-list tag {tag:#x}")
        max_fixed_end = 0
        record_vars = []  # [(begin, padded_slab_bytes), ...]
        for _ in range(nvars):
            name()
            ndims_v = nonneg()
            dimids = [nonneg() for _ in range(ndims_v)]
            skip_attr_list()  # this variable's attributes
            nc_type = int32()
            nonneg()  # vsize: redundant (derivable from the shape+type above), unused
            begin = offset()
            is_record_var = ndims_v > 0 and dim_lengths[dimids[0]] == 0
            slab = _NC3_ITEMSIZE[nc_type]
            for d in dimids[1:] if is_record_var else dimids:
                slab *= dim_lengths[d]
            padded = ceil4(slab)
            if is_record_var:
                record_vars.append((begin, padded, slab))
            else:
                max_fixed_end = max(max_fixed_end, begin + padded)

        expected = max(fh.tell(), max_fixed_end)
        if record_vars:
            if numrecs is None:
                return None
            # netCDF-C packs a *lone* record variable back-to-back with no per-record
            # padding (nothing to align it to, since there's no sibling record slab
            # after it) -- every other case sums each variable's own padded slab into
            # one interleaved per-record stride.
            recsize = (
                record_vars[0][2]
                if len(record_vars) == 1
                else sum(p for _, p, _ in record_vars)
            )
            begin_rec = min(b for b, _, _ in record_vars)
            expected = max(expected, begin_rec + numrecs * recsize)
        return expected


def _unfinished_reason(path: Path, *, min_age: float, now: float) -> str | None:
    """Why ``path`` looks unfinished (still being written), or ``None`` if it is ready.

    Read-only and lock-free (``h5py.File(..., locking=False)``): safe to run against a
    file a model is actively writing. Checked, in order, cheapest first:

    1. it vanished between globbing and here (a glob/stat race);
    2. it is zero bytes (created but nothing written yet);
    3. it was modified more recently than ``min_age`` seconds ago, when that guard is
       enabled (``min_age > 0``);
    4. its first four bytes don't match a known netCDF-3/HDF5 header (the header
       hasn't landed yet, or it isn't a netCDF file at all);
    5. for HDF5 (netCDF-4), it doesn't actually open -- this is what catches h5py's
       "truncated file: eof = ... stored_eof = ..." for a file whose header claims
       more bytes than exist on disk;
    6. for netCDF-3/64-bit-offset/CDF-5, the file is shorter than its own header says
       it must be (see :func:`_netcdf3_expected_size`) -- the equivalent check, since
       these formats keep no on-disk field recording the true file size the way HDF5
       does: ``netCDF4.Dataset`` opens a truncated one without error and even a full
       variable read comes back silently zero-filled for the missing tail, so the
       header has to be walked by hand to tell a truncated file from a finished one.

    A file that opens cleanly is kept even if it is still growing: ROMS syncs each
    record as it is written, so a partially-written-but-flushed file is internally
    consistent and its available records are worth having. Only a header/data section
    that is actually broken -- the ordinary state of the file currently being
    appended to -- gets skipped here. A file *larger* than its header implies is also
    kept: that is a new record being appended whose ``numrecs`` hasn't been bumped
    yet, not a broken one, and the records already counted are all complete.
    """
    try:
        st = path.stat()
    except OSError:
        return "vanished after globbing"
    if st.st_size == 0:
        return "empty (0 bytes)"
    if min_age > 0 and (age := now - st.st_mtime) < min_age:
        return f"modified {age:.0f}s ago (min_age={min_age:g}s)"
    fmt = _file_format(path)
    if fmt is None:
        return "header is not netCDF-3 or HDF5"
    if fmt == "hdf5":
        import h5py

        try:
            with h5py.File(path, "r", locking=False):
                pass
        except OSError as exc:
            return f"unreadable HDF5: {exc}"
    else:  # "netcdf3" or "cdf5": classic format keeps no EOF marker; derive it instead
        try:
            expected = _netcdf3_expected_size(path)
        except (EOFError, ValueError) as exc:
            return f"unreadable netCDF-3 header: {exc}"
        # +3: netCDF-C can omit a lone record variable's final padding bytes (see
        # _netcdf3_expected_size); a real truncation is never that small.
        if expected is not None and st.st_size + 3 < expected:
            return (
                f"truncated netCDF-3: {st.st_size} byte(s) on disk, header implies "
                f"at least {expected}"
            )
    return None


def _partition_unfinished(
    paths: list, *, min_age: float
) -> tuple[list, dict[Path, str]]:
    """Split ``paths`` into (ready, {path: reason}) via :func:`_unfinished_reason`.

    Remote paths (strings, not :class:`~pathlib.Path`) are never probed -- there is no
    cheap local stat/open for them -- and always count as ready.
    """
    import time

    now = time.time()
    ready: list = []
    skipped: dict[Path, str] = {}
    for p in paths:
        if not isinstance(p, Path):
            ready.append(p)
            continue
        reason = _unfinished_reason(p, min_age=min_age, now=now)
        if reason is None:
            ready.append(p)
        else:
            skipped[p] = reason
    return ready, skipped


@functools.cache
def _netcdf3_reads_cdf5() -> bool:
    """Whether the installed ``NetCDF3Parser`` can read CDF-5.

    Two implementations ship under that name. The older one wraps
    ``kerchunk.netCDF3.NetCDF3ToZarr``, which subclasses scipy's header reader and so
    inherits scipy's CDF-1/CDF-2-only support; the native one (VirtualiZarr PR #1086,
    released in 2.8.0) parses the header itself and handles all three classic formats.

    ``virtualizarr>=2.8.0`` is a core requirement, so this should always be true; the
    probe for the native module's ``_parse_header`` is kept to give a clear error,
    rather than scipy's ``IndexError``, in an environment that has an older virtualizarr.
    """
    try:
        netcdf3 = importlib.import_module("virtualizarr.parsers.netcdf3")
    except ImportError:  # pragma: no cover - virtualizarr is a hard dependency
        return False
    return hasattr(netcdf3, "_parse_header")


def _parser_for(target):
    """Return the virtualizarr parser matching ``target``'s container format.

    Raises on CDF-5 when the installed parser cannot read it, which is better than the
    ``IndexError`` deep inside scipy that it otherwise produces — that error names
    neither the file nor the format.
    """
    from virtualizarr.parsers import HDFParser, NetCDF3Parser

    fmt = _file_format(target)
    if fmt == "cdf5" and not _netcdf3_reads_cdf5():
        raise ValueError(
            f"{target} is netCDF-3 CDF-5 (64-bit data), which this virtualizarr "
            "cannot kerchunk: its NetCDF3Parser is scipy-backed and scipy reads "
            "CDF-1/CDF-2 only. Convert it first, then pass the converted file:\n"
            f"    nccopy -k netCDF-4 {target} converted.nc\n"
            "(ncdump -k names the format of any file.)"
        )
    return NetCDF3Parser() if fmt in ("netcdf3", "cdf5") else HDFParser()


def detect_concat(file) -> tuple[str, tuple[str, ...]]:
    """Return ``(concat_dim, loadable_variables)`` inferred from one output file.

    Replaces per-model configuration with one rule that holds for any model: files
    concatenate along whichever dimension the *time* variable lives on, and that
    variable must be loaded as real values rather than left virtual, because a
    concatenation needs its values to order the result.

    Finding "the time variable" is :func:`find_coord`'s job — cf-xarray first, which
    settles every CF-compliant model immediately, then
    :data:`ocean_metrics.vocabulary.COORD_FALLBACKS`'s name list. That fallback is
    what a model costs: one string, not a configuration block. (It is load-bearing
    for ROMS, whose output has *no* coordinate variables at all and writes
    ``units="second"``, so cf-xarray finds nothing — verified, not assumed.)

    Raises if no time variable can be found, rather than guessing a dimension:
    concatenating along the wrong axis silently scrambles the record order.
    """
    import xarray as xr

    # A remote file is opened through fsspec: xarray's netcdf4 engine takes a *path*
    # and would treat the URL as one. h5netcdf reads the file object fsspec returns.
    if _is_remote(file):
        import fsspec

        opener = fsspec.open(str(file))
        handle = opener.open()
        ds = xr.open_dataset(handle, decode_times=False, engine="h5netcdf")
    else:
        handle = None
        ds = xr.open_dataset(file, decode_times=False, engine="netcdf4")

    with contextlib.closing(ds):
        time = find_coord(ds, "time")
        if time is None:
            raise ValueError(
                f"cannot find a time variable in {file} to concatenate along; pass "
                "concat_dim= and loadable_variables= explicitly, or add its name to "
                "ocean_metrics.vocabulary.COORD_VOCABULARY['T']['fallbacks']."
            )
        name = str(time.name)
        # The variable and its dimension are often named differently (ROMS:
        # ocean_time on dim "time"), so take the dimension from the variable.
        dim = str(time.dims[0]) if time.ndim == 1 else name
        result = (dim, (name,))
    if handle is not None:
        handle.close()
    return result


#: How the per-file pieces of a kerchunk are concatenated: only a variable that already
#: has the concat dimension is stacked along it, everything else is taken from the
#: first file. ``virtualizarr``'s defaults (``data_vars="all"``, ``coords="different"``)
#: stack *every* variable present in every file, so a static variable gained the record
#: dimension: ROMS output that carries its grid came out with ``h`` as ``(ocean_time,
#: eta_rho, xi_rho)``, ``hc`` as ``(ocean_time,)`` and a classic ``s_rho`` as
#: ``(ocean_time, s_rho)`` -- a store no longer recognised as ROMS, its grid unusable.
#: ``compat="override"`` is what lets a static variable pass without its values being
#: compared, which a still-virtual (unread) array cannot do. Used by both concatenations
#: here, the files' own and the rebuild after :func:`_dedup_concat_axis` drops records.
#: A scalar (0-d) variable now stays 0-d too, which is why :func:`_write_reference`
#: exists.
_STATIC_STAYS_STATIC = {
    "data_vars": "minimal",
    "coords": "minimal",
    "compat": "override",
}


def _warn_if_concat_axis_is_disordered(vds, concat_dim, loadable_variables, paths):
    """Warn when the concatenated coordinate is not strictly increasing.

    ``combine="nested"`` joins in the order given, so nothing checks that the result
    makes sense as a series: two output streams globbed into one call produce an axis
    that runs forward, jumps back, and runs forward again, and the store reads back
    without complaint. A real case mixed ROMS ``cdr`` averages with ``rst`` restart
    files — the restarts each hold two records, and their second one repeated a cdr
    timestamp exactly.

    Warns rather than sorting or dropping, deliberately: the duplicates are a symptom
    of the wrong files being combined, and a silently repaired axis would hide that
    while leaving averaged and instantaneous fields sharing a coordinate. See
    :func:`build_kerchunk` for building one reference per stream, which is the fix.
    """
    import numpy as np

    for name in loadable_variables:
        var = vds.variables.get(name)
        if var is None or var.dims != (concat_dim,) or var.size < 2:
            continue
        steps = np.diff(np.asarray(var.values))
        repeats = int((steps == 0).sum())
        backwards = int((steps < 0).sum())
        if not (repeats or backwards):
            continue
        first = int(np.argmax(steps <= 0)) + 1
        # Raw ROMS times are seconds since an epoch named only in the long_name, so
        # the bare number says nothing about *when* the axis doubled back.
        decoded = _decode_times(vds, var)
        at = decoded[first] if decoded is not None else var.values[first].item()
        warnings.warn(
            f"{name} is not strictly increasing across the {len(paths)} files "
            f"concatenated on {concat_dim!r}: {repeats} repeated and {backwards} "
            f"out-of-order step(s), first at index {first} ({at}). "
            "Combining more than one output stream is the usual cause — build one "
            "reference per stream instead. Nothing was reordered or dropped.",
            stacklevel=3,
        )


def _source_file_for_position(
    vds, concat_dim: str, data_vars: list[str], position: int
):
    """Return the source file path holding ``concat_dim`` position ``position``.

    Reads it straight out of a data variable's own chunk manifest -- the cheapest
    thing that can name a file, since every chunk in a :class:`ManifestArray`
    already carries the path it came from. Tries each of ``data_vars`` in turn
    (any one that varies along ``concat_dim`` will do) and returns ``None`` if
    none of them yields a manifest entry, rather than raising — this is only ever
    used to make an error message more useful, never to decide anything.
    """
    for name in data_vars:
        arr = vds[name].data
        manifest = getattr(arr, "manifest", None)
        metadata = getattr(arr, "metadata", None)
        if manifest is None or metadata is None:
            continue
        dims = vds[name].dims
        if concat_dim not in dims:
            continue
        axis = dims.index(concat_dim)
        chunk_shape = metadata.chunk_grid.chunk_shape
        chunk_idx = position // chunk_shape[axis]
        key = ".".join(str(chunk_idx) if i == axis else "0" for i in range(len(dims)))
        entry = manifest.dict().get(key)
        if entry and entry.get("path"):
            return entry["path"]
    return None


def _dedup_concat_axis(
    vds, concat_dim: str, loadable_variables: tuple[str, ...], paths, mode: str
):
    """Collapse timestamps that repeat on ``concat_dim``, checked by value.

    ``combine="nested"`` may join files whose own coverage overlaps: a restart
    segment repeating the record it restarted from, or a rerun that restarted a
    few days into a previous segment's coverage (both first surface as
    :func:`_warn_if_concat_axis_is_disordered`'s "not strictly increasing"
    warning, which still runs unconditionally before this).

    A repeated timestamp is *usually* the same record twice, but that is not
    something free to confirm: an uncompressed chunk's byte length is fixed by
    its shape and dtype alone, identical whether the values inside are the same
    or completely different (two different output streams — an averaged stream
    and an instantaneous one, say — colliding on one stamp would pass a
    byte-length check as readily as a genuine restart repeat, and so, on a real
    run, can two rerun segments that are not actually bit-reproducible). So
    this reads back and compares the *actual values* of every variable that
    varies along ``concat_dim`` — but only for the handful of records that
    repeat a timestamp, via a throwaway in-memory kerchunk reference over the
    still-virtual ``vds``, never the whole store: cost is proportional to the
    overlap, not the record count.

    ``mode`` decides which record a group keeps and what happens if the
    others disagree with it:

    - ``"last"``: keep the last-globbed record (a rerun/restart supersedes
      what it restarted from). Never raises — a group that disagrees still
      collapses, but with a loud warning naming the timestamp, files, and
      variables, since that shape is as consistent with two streams
      accidentally combined as with an ordinary diverging rerun and is worth
      a human's eyes either way.
    - ``"first"``: the same, keeping the first-globbed record instead.
    - ``"verify"``: keep the last-globbed record, but *raise* the moment any
      group disagrees, naming the timestamp and (via
      :func:`_source_file_for_position`) the conflicting files — the strict
      choice, for a build that should refuse to guess.

    A group whose members all agree is collapsed the same way under every
    mode, and only ever produces the quiet "N duplicates collapsed" warning.

    Rebuilding also sorts the whole axis: dropping duplicates and fixing order
    happen together since a rerun that produces one usually produces the other
    (see the module's own worked example). A no-op, returning ``vds`` unchanged,
    when nothing repeats, or when no data variable actually varies along
    ``concat_dim`` to compare (nothing to verify identity with, so nothing is
    collapsed).
    """
    import numpy as np
    import xarray as xr

    values = None
    for name in loadable_variables:
        var = vds.variables.get(name)
        if var is not None and var.dims == (concat_dim,) and var.size > 1:
            values = np.asarray(var.values)
            break
    if values is None:
        return vds

    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    _, first, counts = np.unique(sorted_values, return_index=True, return_counts=True)
    dup = counts > 1
    if not dup.any():
        return vds

    groups = [
        order[start : start + count].tolist()
        for start, count in zip(first[dup], counts[dup])
    ]

    data_vars = [v for v in vds.data_vars if concat_dim in vds[v].dims]
    if not data_vars:
        return vds

    refs = vds.vz.to_kerchunk(format="dict")
    check = xr.open_dataset(refs, engine="kerchunk", chunks={}, decode_times=False)

    def _values_equal(a, b):
        try:
            return np.array_equal(a, b, equal_nan=True)
        except TypeError:
            # equal_nan needs an inexact dtype; a non-numeric variable (rare, but
            # not impossible in a data_var) just compares plainly instead.
            return np.array_equal(a, b)

    which = "first" if mode == "first" else "last"
    drop_positions: list[int] = []
    identical_dropped = 0
    conflicts_seen: list[tuple] = []  # (at, files, variables) per disagreeing group
    for group in groups:
        sub = check[data_vars].isel({concat_dim: group}).load()
        kept_local = 0 if mode == "first" else len(group) - 1
        other_locals = [i for i in range(len(group)) if i != kept_local]
        conflicts = sorted(
            v
            for v in data_vars
            if any(
                not _values_equal(
                    sub[v].isel({concat_dim: other}).values,
                    sub[v].isel({concat_dim: kept_local}).values,
                )
                for other in other_locals
            )
        )
        if conflicts:
            decoded = _decode_times(vds, vds.variables[name])
            at = decoded[group[0]] if decoded is not None else values[group[0]]
            files = sorted(
                {
                    p
                    for p in (
                        _source_file_for_position(vds, concat_dim, data_vars, pos)
                        for pos in group
                    )
                    if p is not None
                }
            )
            if mode == "verify":
                files_msg = f" ({'; '.join(files)})" if files else ""
                raise ValueError(
                    f"{', '.join(conflicts)} disagree across {len(group)} records "
                    f"that all carry the same {concat_dim!r} timestamp "
                    f"({at}){files_msg}. This is the shape a wrong-files-combined "
                    "mistake takes (see build_kerchunk for building one reference "
                    "per stream), not a restart repeating its own last record, so "
                    "nothing was collapsed or dropped -- pass keep='last' (or "
                    "'first') if the divergence is expected, or keep='all' to keep "
                    "every record as-is."
                )
            conflicts_seen.append((at, files, conflicts))
        else:
            identical_dropped += len(other_locals)
        drop_positions.extend(group[i] for i in other_locals)

    keep_mask = np.ones(values.shape, dtype=bool)
    keep_mask[drop_positions] = False
    kept = np.nonzero(keep_mask)[0]
    kept = kept[np.argsort(values[kept], kind="stable")]

    pieces = [vds.isel({concat_dim: slice(int(i), int(i) + 1)}) for i in kept]
    vds = xr.concat(pieces, dim=concat_dim, **_STATIC_STAYS_STATIC)

    if identical_dropped:
        warnings.warn(
            f"{identical_dropped} record(s) on {concat_dim!r} repeated a "
            f"timestamp already seen across the {len(paths)} files concatenated "
            f"-- kept the {which}-globbed copy of each (verified identical by "
            "value) and dropped the rest. Pass keep='all' to keep every record "
            "instead.",
            stacklevel=3,
        )
    if conflicts_seen:
        shown = conflicts_seen[:5]
        lines = "\n".join(
            f"  {at}: {', '.join(v)}" + (f" ({'; '.join(files)})" if files else "")
            for at, files, v in shown
        )
        more = (
            f" (+{len(conflicts_seen) - len(shown)} more not shown)"
            if len(conflicts_seen) > len(shown)
            else ""
        )
        warnings.warn(
            f"{len(conflicts_seen)} timestamp(s) on {concat_dim!r} repeat across "
            f"files but the records DISAGREE -- kept the {which}-globbed copy of "
            f"each anyway (keep={mode!r}){more}:\n{lines}\n"
            "This is the shape a wrong-files-combined mistake takes (see "
            "build_kerchunk for building one reference per stream) as much as it "
            "is an ordinary restart/rerun that is not bit-reproducible -- confirm "
            "which this is before trusting the result. Pass keep='unique' to "
            "raise instead of guessing, or keep='all' to keep every record.",
            stacklevel=3,
        )
    return vds


def order_segments(
    groups: Sequence[Sequence[str | Path]], *, keep: str = "last"
) -> tuple[list[Path], list[tuple[str, Path, Path]]]:
    """Join output files from several folders into one list in time order.

    ``groups`` is one list of paths per glob, in the order the caller gave the globs
    (each already sorted): a run's output spread over several task folders, some of
    which repeat the same dates (a test segment, a rerun). The files come back sorted by
    their time stamps, ready for :func:`make_kerchunk`, which concatenates in the order
    it is handed -- globbing task folders by name gives an order that is not
    chronological (``first_half`` sorts before ``first_wk``).

    Where two files give the same time step the later one wins: a file of a later glob
    beats one of an earlier glob, and within a glob the later path in sorted order
    beats the earlier one. A file that gives one record (every file, once ``keep`` is
    ``"latest-per-file"`` has cut each to its newest) is dropped when another beats it,
    and the loss is reported; a file with several records that is not cut that way is
    never dropped here -- make_kerchunk's own ``keep`` rule collapses repeats among
    them, the later in the order it is given winning. A path named by more than one glob
    counts once, at its last place.

    Returns ``(ordered paths, replaced)`` with ``replaced`` a ``(time, winner path,
    loser path)`` per dropped file, ``time`` as ISO text.
    """
    import numpy as np
    import xarray as xr

    order: dict[Path, int] = {}
    for group in groups:
        for path in group:
            order[Path(path)] = len(order)  # a repeat moves to its later place
    paths = list(order)
    if not paths:
        return [], []
    _, (tname, *_) = detect_concat(paths[0])

    records: dict[Path, tuple] = {}
    for path in paths:
        with xr.open_dataset(path, decode_times=False, engine="netcdf4") as ds:
            var = ds[tname]
            raw = np.asarray(var.values).ravel()
            decoded = _decode_times(ds, var)
        stamps = raw if decoded is None else np.asarray(decoded).ravel()
        if not stamps.size:
            raise ValueError(f"{path} has no time records ({tname!r} is empty).")
        if keep == "latest-per-file":
            stamps = stamps[[int(np.argmax(raw))]]
        records[path] = tuple(stamps)

    holders: dict[Any, list[Path]] = {}
    for path, stamps in records.items():
        for stamp in stamps:
            holders.setdefault(stamp, []).append(path)
    dropped: dict[Path, tuple[Any, Path]] = {}
    for stamp, files in sorted(holders.items(), key=lambda item: item[0]):
        if len(files) < 2:
            continue
        winner = max(files, key=order.__getitem__)
        for path in files:
            if path != winner and len(records[path]) == 1:
                dropped[path] = (stamp, winner)

    kept = [p for p in paths if p not in dropped]
    kept.sort(key=lambda p: (max(records[p]), order[p]))

    def iso(stamp) -> str:
        if isinstance(stamp, np.datetime64):
            return str(np.datetime_as_string(stamp, unit="s"))
        return str(stamp)

    replaced = [
        (iso(stamp), winner, path)
        for path, (stamp, winner) in sorted(
            dropped.items(), key=lambda item: (item[1][0], order[item[0]])
        )
    ]
    return kept, replaced


def _keep_latest_per_file(concat_dim: str, loadable_variables: tuple[str, ...]):
    """Return a ``preprocess`` callable keeping only each file's latest record.

    ROMS restart files typically hold more than one time record per file, and with
    cycling restarts (``LcycleRST``) the newest record is not always written to the
    last slot. Selecting by the time variable's *value* — via ``argmax``, not a
    fixed position — is what makes cycled files come out right. A file with only
    one record is a no-op.
    """
    import numpy as np

    def preprocess(ds):
        name = next(
            (
                n
                for n in loadable_variables
                if (var := ds.variables.get(n)) is not None
                and var.dims == (concat_dim,)
            ),
            None,
        )
        if name is None:
            raise ValueError(
                "keep='latest-per-file' needs a time variable among "
                f"loadable_variables={loadable_variables!r} with dims=({concat_dim!r},); "
                "pass loadable_variables= explicitly if detection picked the wrong one."
            )
        i = int(np.argmax(np.asarray(ds[name].values)))
        return ds.isel({concat_dim: slice(i, i + 1)})

    return preprocess


def make_kerchunk(
    files,
    out: str | Path,
    *,
    grid: str | Path | None = None,
    concat_dim: str | None = None,
    loadable_variables: tuple[str, ...] | None = None,
    keep: str = "last",
    fmt: str | None = None,
    tolerant_attrs: bool = True,
    subchunk: dict[str, int] | None = None,
    target_chunk_mb: float | None = 128.0,
    min_age: float = 0.0,
) -> Path:
    """Build a kerchunk reference over ``files``, optionally merging in a grid file.

    Parameters
    ----------
    files
        Files for **one** output stream (mixing streams with different variables fails).
    out
        Reference path to write (``.parquet`` or ``.json``).
    grid
        A separate static-coordinate file to merge in, so the store carries lon/lat
        and any grid parameters and needs no companion file. (For ROMS this is the
        grid file, giving lon/lat/h/mask plus the s-coordinate parameters.) Not needed
        when the output files carry their own grid: see the Notes below.
    concat_dim, loadable_variables
        Both **detected from the first file** by :func:`detect_concat` when left
        ``None`` — no per-model configuration. Pass them to override, e.g. for a
        model whose files should be joined along something other than time.
    keep
        Which records to keep after concatenating, when timestamps repeat.
        Every choice below except ``"all"`` first reads back and compares the
        *actual values* of the repeating records — not just a byte-length check,
        which cannot tell an identical restart repeat from two genuinely
        different records (see :func:`_dedup_concat_axis`).

        - ``"last"`` (default) collapses a repeated timestamp to its
          *last*-globbed record — a rerun/restart supersedes what it restarted
          from. Never raises: a group whose records actually disagree still
          collapses to the last-globbed one, but with a loud warning naming the
          timestamp, files, and variables, since that shape is as consistent
          with two streams accidentally combined as with an ordinary rerun that
          is not bit-reproducible.
        - ``"first"`` is the same, keeping the *first*-globbed record of a
          disagreeing group instead.
        - ``"unique"`` also keeps the last-globbed record, but *raises* the
          moment any group disagrees rather than guessing — the strict choice,
          for a build that should refuse silently-questionable data.
        - ``"all"`` keeps every record exactly as concatenated, duplicates
          included — :func:`_warn_if_concat_axis_is_disordered` still warns
          about them, it just is not repaired.
        - ``"latest-per-file"`` keeps only the record with the latest time
          value in *each file* — the fix for ROMS restart files, which write
          more than one time record per file and, under cycling restarts, do
          not always write the newest one last. This selection happens per
          file, before concatenation, so it removes only the within-file
          duplication; any repeat *between* files still goes through
          ``"last"``'s own rule afterward (so this combination collapses both).
    target_chunk_mb
        Automatic manifest subchunking, on by default: any *uncompressed* variable
        whose stored chunk exceeds this many megabytes is split (see
        :func:`_auto_subchunk_spec`) along its leading dims only -- for ROMS-shaped
        output, that means time and/or the vertical, never the horizontal. A
        one-time-record-per-file chunk of ``(1, 100, 962, 1858)`` float64 (1.33 GiB)
        becomes ``(1, 5, 962, 1858)`` (~68 MB) at the default. Pass ``None`` to
        disable and keep whatever chunk grid the source files carry, unsplit.
        Silently leaves a compressed variable's chunks alone (splitting a
        compressed chunk is not possible after the fact — see ``subchunk`` below).
    subchunk
        Explicit manifest subchunking: ``{dim: resulting_chunk_length}``, the same
        shape as ``ds.chunk()``. Layers on top of (and overrides, per dim named)
        whatever ``target_chunk_mb`` chose automatically. Splitting only ever works
        along a variable's *outermost* dims -- once every dim before the one named
        is already a single chunk, that dim's bytes are contiguous and can be cut;
        a dim in the middle needs the ones before it named too (the error says so).
        This is why automatic mode never touches the trailing two (horizontal)
        dims, but ``subchunk`` can if a caller has reason to, e.g.
        ``{"eta_rho": 200}``. Raises on a spec that does not fit the store (wrong
        divisor, or a dim that is not actually outermost) rather than skipping —
        unlike a compressed variable, a bad request is something the caller can
        fix. Values are byte-identical to an unsplit build either way; only the
        read granularity changes. A ``concat_dim`` entry is also applied to each file
        *before* they are joined, which is what lets files whose stored chunks differ
        in length along it (monthly files of 28 to 31 steps, one chunk each) be
        concatenated at all: ``{"bry_time": 1}``.
    min_age
        Seconds a local file must have gone untouched before it is considered ready.
        ``0`` (default) skips only files that fail to open at all -- empty, a header
        that hasn't fully landed, or (for HDF5) an end-of-file marker that doesn't
        match the actual size -- which is what a file being actively written by ROMS
        usually looks like (ROMS flushes each record as it writes it, so a
        growing-but-consistent file opens fine and is kept). For netCDF-3,
        64-bit-offset, and CDF-5 -- formats with no such on-disk size field --
        truncation is instead caught by comparing the file against the size its own
        header implies (see :func:`_netcdf3_expected_size`), so ``0`` catches it there
        too, including a ROMS CDF-5 output file. Set ``min_age`` above ``0`` for a
        stricter guard beyond either check, e.g. for a model that does not flush
        per record and so can produce a growing-but-structurally-valid file mid-record.

        Every file skipped is named in a warning; the reference is still built from
        whatever remains, and only raises if nothing does. Remote files are never
        probed and are always considered ready.

    Notes
    -----
    Global attributes are merged with ``combine_attrs="drop_conflicts"``: attributes the
    output and grid agree on (``theta_s``/``theta_b``/``hc``) are kept, and ones that
    clash (e.g. ``title``) are dropped rather than raising.

    Only a variable that already has ``concat_dim`` is stacked along it. A variable
    without it -- a ROMS grid every output file carries (``h``, ``mask_rho``,
    ``lon_rho``, ``Cs_r``, ``hc``, ...), any static coordinate -- is taken from the
    first file and stays static, so output that carries its own grid builds a
    self-contained store with no ``grid=``. (Every such variable used to gain the record
    dimension -- ``h`` as ``(ocean_time, eta_rho, xi_rho)`` -- and the store was then
    not even recognised as ROMS; :func:`ocean_metrics.roms.standardize` still reads one
    built that way.) The values are not compared: a static variable that differs between
    files keeps the first file's.
    """
    import xarray as xr
    from obspec_utils.registry import ObjectStoreRegistry
    from virtualizarr import open_virtual_dataset, open_virtual_mfdataset

    _KEEP_MODES = ("all", "last", "first", "unique", "latest-per-file")
    if keep not in _KEEP_MODES:
        raise ValueError(
            f"make_kerchunk: keep={keep!r} not recognized; use one of {_KEEP_MODES}"
        )
    # Deliberately not Path() for remote sources: Path collapses the "//" in a URL
    # to "/", so http://host/f.nc becomes http:/host/f.nc and every downstream check
    # then treats it as a local relative path.
    paths = [str(f) if _is_remote(f) else Path(f).expanduser() for f in files]
    if not paths:
        raise ValueError("make_kerchunk: no files given")
    paths, unfinished = _partition_unfinished(paths, min_age=min_age)
    if unfinished:
        warnings.warn(
            f"make_kerchunk: skipping {len(unfinished)} file(s) that look "
            "unfinished (still being written, or never completed):\n"
            + "\n".join(f"  {p}: {why}" for p, why in unfinished.items())
            + "\nRebuild once the run has moved on; nothing else was changed.",
            stacklevel=3,
        )
    if not paths:
        raise FileNotFoundError(
            f"make_kerchunk: every one of the {len(unfinished)} matched file(s) "
            "looks unfinished (still being written, or never completed):\n"
            + "\n".join(f"  {p}: {why}" for p, why in unfinished.items())
        )
    if concat_dim is None or loadable_variables is None:
        detected_dim, detected_loadable = detect_concat(paths[0])
        concat_dim = detected_dim if concat_dim is None else concat_dim
        loadable_variables = (
            detected_loadable if loadable_variables is None else loadable_variables
        )
    parser = _parser_for(paths[0])
    if grid is not None and not _is_remote(grid):
        grid = _local_path(grid)
        # checked before the outputs are opened: virtualizing months of output only
        # to then trip over a bad grid path wastes the whole run
        if not grid.is_file():
            raise FileNotFoundError(f"grid file does not exist: {grid}")
    preprocess = (
        _keep_latest_per_file(concat_dim, loadable_variables)
        if keep == "latest-per-file"
        else None
    )
    if subchunk and concat_dim in subchunk:
        # Files whose chunks along the concat dim differ in length (monthly files of
        # 28-31 steps, one chunk each) cannot be concatenated as stored, so that one
        # dim is split in each file *before* they are joined; the full spec is applied
        # to the result below, as always.
        per_file = {concat_dim: subchunk[concat_dim]}
        first_pass = preprocess

        def preprocess(ds):
            if first_pass is not None:
                ds = first_pass(ds)
            return _subchunk(ds, per_file)

    with contextlib.ExitStack() as stack:
        if tolerant_attrs:
            stack.enter_context(tolerant_hdf_attrs())
        # scoped to this kerchunk (Zarr V2) path only — see the context manager
        stack.enter_context(_silence_unstable_zarr_dtype())
        urls = dict(_store_for(p) for p in paths)
        vds = open_virtual_mfdataset(
            urls=list(urls),
            registry=ObjectStoreRegistry(urls),
            parser=parser,
            combine="nested",
            concat_dim=concat_dim,
            loadable_variables=list(loadable_variables),
            preprocess=preprocess,
            **_STATIC_STAYS_STATIC,
        )
        _warn_if_concat_axis_is_disordered(vds, concat_dim, loadable_variables, paths)
        if keep != "all":
            # "latest-per-file" only handles the within-file case (its preprocess=,
            # above); the between-file dedup below still applies to it, with "last"
            # semantics -- a restart stream's between-file overlap collapses too.
            if keep == "unique":
                dedup_mode = "verify"
            elif keep == "first":
                dedup_mode = "first"
            else:
                dedup_mode = "last"
            vds = _dedup_concat_axis(
                vds, concat_dim, loadable_variables, paths, mode=dedup_mode
            )

        if grid is not None:
            gurl, gstore = _store_for(grid)
            # its own parser: a netCDF-3 grid beside netCDF-4 output is the norm
            # for ROMS, and the two formats need different readers
            vgrid = open_virtual_dataset(
                url=gurl,
                registry=ObjectStoreRegistry({gurl: gstore}),
                parser=_parser_for(grid),
            )
            vds = xr.merge(
                [vds, vgrid],
                compat="override",
                join="override",
                combine_attrs="drop_conflicts",
            )

        spec = (
            _auto_subchunk_spec(vds, target_chunk_mb * 1024**2)
            if target_chunk_mb is not None
            else {}
        )
        if subchunk:
            # explicit wins per dim named; auto fills the rest
            spec = {**spec, **subchunk}
        if spec:
            vds = _subchunk(vds, spec)

        # absolute: the returned path goes into a catalog, read from some other cwd
        out = _local_path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        _write_reference(vds, out, fmt or _kerchunk_format(out))
    return out


def _write_reference(vds, out: Path, fmt: str) -> None:
    """Write ``vds`` as a kerchunk reference at ``out`` (``fmt``: json or parquet).

    ``vds.vz.to_kerchunk`` with one repair, for the 0-d (scalar) variables a store now
    keeps: virtualizarr files the single chunk of a 0-d array under ``"<name>/"``, where
    a zarr reader looks for ``"<name>/0"``. Left alone, a JSON reference reads such a
    variable (a classic ROMS file's ``hc``/``Vtransform``, a grid file's ``xl``/``el``)
    back as its fill value -- NaN -- and a parquet one cannot be opened at all
    (``KeyError: 'hc/.zarray'``). The keys are renamed on the reference dict, which is
    then written the way ``to_kerchunk`` itself writes it (same format defaults); a
    virtualizarr that files them correctly leaves nothing to rename.
    """
    refs = vds.vz.to_kerchunk(format="dict")
    chunks = refs["refs"]
    for key in [k for k in chunks if k.endswith("/")]:
        chunks[key + "0"] = chunks.pop(key)
    if fmt == "json":
        import ujson

        with open(out, "w", encoding="utf-8") as fh:
            ujson.dump(refs, fh)
    elif fmt == "parquet":
        from kerchunk.df import refs_to_dataframe

        refs_to_dataframe(
            refs, url=str(out), record_size=100_000, categorical_threshold=10
        )
        _trim_parquet_padding(out)
    else:
        raise ValueError(f"Unrecognized output format: {fmt}")


def _trim_parquet_padding(out: Path) -> None:
    """Drop the null padding rows fsspec appends to each parquet record file.

    **An upstream workaround**, not a feature. ``kerchunk.df.refs_to_dataframe`` hands
    the references to fsspec's ``LazyReferenceMapper``, which pads every variable's
    last ``<field>/refs.<n>.parq`` out to ``record_size`` rows of ``path=null,
    raw=null``. Opening the store without a ``remote_protocol`` then makes
    ``ReferenceFileSystem.__init__`` scan the references for a protocol (see the
    ``isinstance(ref, list) and ref[0]`` loop in ``fsspec/implementations/
    reference.py``), visiting variables in ``LazyReferenceMapper.listdir()`` order --
    a ``set``, so the hash seed picks it -- and stopping at the first list reference
    with a truthy path. A fully inlined variable (the loadable time coordinate) has
    only ``raw`` rows, so the scan runs into its padding; fastparquet >= 2026.5 reads
    those null paths as ``pd.NA`` under pandas 3 (NaN in 2026.9), and ``bool()`` of
    either raises ``TypeError: boolean value of NA is ambiguous`` -- exactly when an
    inlined variable is visited first, i.e. intermittently. Older fastparquet/pandas
    read ``None``, which the scan skips.

    Trimming the padding at write time sidesteps it: only rows *past* a variable's
    last chunk are removed (``nchunks`` from its ``.zarray`` shape and chunks), so a
    chunk's row (``chunk number % record_size``) never moves and a genuinely missing
    chunk stays missing. Anything not in the layout fsspec writes today is left
    alone. Remove this once fsspec tolerates null paths in that scan.
    """
    import json
    import math

    import pandas as pd

    meta = json.loads((out / ".zmetadata").read_text(encoding="utf-8"))
    record_size = meta["record_size"]
    for key, zarray in meta["metadata"].items():
        if not key.endswith("/.zarray"):
            continue
        field = key.rsplit("/", 1)[0]
        # a 0-d array: empty product -> 1 chunk, like fsspec's ``size_ratio or [1]``
        nchunks = math.prod(
            math.ceil(s / c) for s, c in zip(zarray["shape"], zarray["chunks"])
        )
        if nchunks == 0:
            continue
        last, rem = divmod(nchunks - 1, record_size)
        keep = rem + 1
        path = out / field / f"refs.{last}.parq"
        if not path.exists():  # fsspec writes no file for an all-missing variable
            continue
        df = pd.read_parquet(path, engine="fastparquet")
        if list(df.columns) != ["path", "offset", "size", "raw"] or len(df) <= keep:
            continue
        df = df.iloc[:keep].copy()
        if not isinstance(df["path"].dtype, pd.CategoricalDtype):
            # what fsspec's own writer hands fastparquet: object dtype, None for nulls
            # (also avoids fastparquet #972, pandas-3 ``str`` columns failing to write)
            df["path"] = df["path"].astype(object).where(df["path"].notna(), None)
        df.to_parquet(
            path,
            engine="fastparquet",
            compression="zstd",
            index=False,
            stats=False,
            object_encoding={"raw": "bytes", "path": "utf8"},
            has_nulls=["path", "raw"],
        )


def _kerchunk_format(out: Path) -> str:
    """Kerchunk target format implied by ``out``'s extension.

    The extension has to drive this: a ``.json`` path written in parquet format
    silently produces a *directory* named ``x.json``, and the mismatch only surfaces
    much later as ``IsADirectoryError`` when something tries to read it back.
    """
    return "json" if out.suffix.lower() == ".json" else "parquet"


# ------------------------------------------------------------------------- subchunking


def _uncompressed(marr) -> bool:
    """Whether a :class:`~virtualizarr.manifests.ManifestArray`'s chunks are raw bytes.

    A stored chunk can only be split into byte-range sub-chunks if it carries no
    compression: an endian-only ``BytesCodec`` is fine (that's what an uncompressed
    HDF5 variable -- or a big-endian netCDF3 one -- carries), but any shuffle/deflate
    codec riding after it means the chunk is one opaque compressed blob, and splitting
    its byte range would slice into the compressed stream rather than the data.
    """
    import zarr

    codecs = marr.metadata.codecs
    return len(codecs) == 1 and isinstance(codecs[0], zarr.codecs.BytesCodec)


def _split_marr_axis(
    marr, axis: int, new_size: int, *, name: str, dim: str, dims: tuple[str, ...]
):
    """Split one axis of a ManifestArray's chunk grid into ``new_size``-length pieces.

    Works because a stored chunk is one contiguous run of bytes in C (row-major)
    order: once every axis before ``axis`` is already size 1 in the chunk grid, the
    bytes along ``axis`` are contiguous too, and can be cut into equal sub-ranges by
    offset arithmetic alone -- no bytes are read or moved, only the manifest's
    (path, offset, length) triples change. Everything after ``axis`` rides along
    unchanged in every sub-chunk. ``dims`` is ``marr``'s dimension names (``.zarray``
    metadata does not reliably carry them), used only to spell a clear error.

    Raises rather than skips on a bad request: an ineligible (compressed, inlined)
    variable is filtered out by the caller before this is ever reached (see
    :func:`_subchunk`), so reaching here with something unsplittable means the
    *request* was wrong, not the file -- worth failing loudly on rather than quietly
    doing nothing.
    """
    import numpy as np
    from virtualizarr.manifests import ChunkManifest, ManifestArray
    from virtualizarr.manifests.utils import copy_and_replace_metadata

    chunks = marr.metadata.chunks
    length = chunks[axis]
    if length % new_size != 0:
        raise ValueError(
            f"{name!r}: subchunk={{{dim!r}: {new_size}}} does not divide its stored "
            f"chunk length along {dim!r} ({length}) evenly."
        )
    factor = length // new_size
    if factor == 1:
        return marr  # already at (or coarser than) the requested size
    if any(c != 1 for c in chunks[:axis]):
        leading = dict(zip(dims[:axis], chunks[:axis], strict=True))
        raise ValueError(
            f"{name!r}: cannot subchunk {dim!r} on its own -- its chunk grid is not "
            f"size 1 along the dims before it ({leading}), so those bytes are not "
            "yet contiguous along this axis alone. This is the shape a "
            "*contiguously*-stored (unchunked) file carries: add the leading "
            f"dim(s) to subchunk= too, e.g. {{'{dims[axis - 1]}': 1, {dim!r}: "
            f"{new_size}}}."
        )

    man = marr.manifest
    if man._inlined:
        raise ValueError(
            f"{name!r} has inlined chunk data; subchunk= only rewrites byte-range "
            "references into the source file, so an inlined variable cannot be "
            "split."
        )
    paths, offsets, lengths = man._paths, man._offsets, man._lengths
    itemsize = marr.dtype.itemsize
    tail_shape = chunks[axis + 1 :]
    tail = int(np.prod(tail_shape, dtype=np.int64)) if tail_shape else 1
    sub_len = new_size * tail * itemsize

    # Every present chunk must be exactly prod(chunk_shape) * itemsize: a compressed
    # chunk's length varies record to record (that's what _uncompressed already
    # rules out), but this catches anything else unexpected -- a partial edge chunk,
    # say -- before it corrupts the split rather than after.
    expected = int(np.prod(chunks, dtype=np.int64)) * itemsize
    present = paths != ""
    if present.any() and not bool(np.all(lengths[present] == expected)):
        raise ValueError(
            f"{name!r}: not every stored chunk is exactly {expected} bytes -- "
            "refusing to subchunk it (an unexpectedly-shaped or partial chunk)."
        )

    g = paths.shape[axis]
    new_paths = np.repeat(paths, factor, axis=axis)
    new_lengths = np.full(new_paths.shape, np.uint64(sub_len), dtype=np.uint64)
    bcast_shape = [1] * paths.ndim
    bcast_shape[axis] = g * factor
    increments = (
        np.tile(np.arange(factor, dtype=np.uint64), g) * np.uint64(sub_len)
    ).reshape(bcast_shape)
    new_offsets = np.repeat(offsets, factor, axis=axis) + increments

    new_manifest = ChunkManifest.from_arrays(
        paths=new_paths, offsets=new_offsets, lengths=new_lengths, validate_paths=False
    )
    new_chunks = list(chunks)
    new_chunks[axis] = new_size
    new_metadata = copy_and_replace_metadata(marr.metadata, new_chunks=new_chunks)
    return ManifestArray(metadata=new_metadata, chunkmanifest=new_manifest)


def _subchunk(vds, spec):
    """Split each eligible variable's manifest chunks along the dims named in ``spec``.

    ``spec`` gives the *resulting* chunk length along each dim, ``ds.chunk()``-style
    -- e.g. ``{"s_rho": 5}`` turns a chunk of 100 into 20 pieces of 5. Applied per
    variable, dim by dim in ascending axis-index order (outermost first): splitting
    an axis needs every axis before it already collapsed to one chunk (see
    :func:`_split_marr_axis`), which is exactly why a contiguously-stored file needs
    its leading (record) dim named in ``spec`` too, ahead of the vertical.

    A variable that carries none of the named dims, or is not itself a
    :class:`~virtualizarr.manifests.ManifestArray` (a merged grid field, a
    ``loadable_variables`` entry already read into memory), passes through
    untouched. One that is compressed, or has inlined chunk data, is skipped with a
    warning rather than failing the whole build: that is a property of the source
    file the caller cannot change by asking differently, unlike a bad ``spec``
    (wrong dim, wrong divisor), which still raises.
    """
    from virtualizarr.manifests import ManifestArray

    out = vds.copy()
    for name, var in vds.variables.items():
        marr = var.data
        if not isinstance(marr, ManifestArray):
            continue
        axes = sorted(
            (var.dims.index(d), d, size) for d, size in spec.items() if d in var.dims
        )
        if not axes:
            continue
        if marr.manifest._inlined:
            warnings.warn(
                f"{name!r} has inlined chunk data and was left as stored -- "
                "subchunk= only rewrites byte-range references into the source "
                "file.",
                stacklevel=2,
            )
            continue
        if not _uncompressed(marr):
            warnings.warn(
                f"{name!r} is compressed and was left as stored -- a compressed "
                "chunk is the unit its codec decompresses, so it cannot be split "
                "after the fact. Choose a smaller chunk shape when the file "
                "itself is written instead.",
                stacklevel=2,
            )
            continue
        for axis, dim, size in axes:
            marr = _split_marr_axis(marr, axis, size, name=name, dim=dim, dims=var.dims)
        out[name].data = marr
    return out


def _auto_subchunk_spec(vds, target_bytes: float) -> dict[str, int]:
    """Derive a ``subchunk=`` spec that brings the largest chunk under ``target_bytes``.

    Automatic mode never touches the trailing two dims of a variable (the
    horizontal, for anything gridded) -- only the leading ones, time and/or depth in
    practice -- since those are what a user might reasonably want split without
    being asked, and a store is rarely written chunked across latitude/longitude in
    a way splitting could even help with. Works from the single worst-case variable
    (the biggest uncompressed, non-inlined chunk in the store): walks its dims
    outside-in, and for each picks the largest divisor of that dim's current chunk
    length that gets the chunk under target -- the coarsest split that works, not
    the finest -- moving to the next dim only if that one alone was not enough.

    Returns ``{}`` (no-op) if nothing needs splitting, or if the store has no
    eligible variable at all (all compressed, or none over target).
    """
    import numpy as np
    from virtualizarr.manifests import ManifestArray

    worst: tuple[str, tuple[str, ...], list[int], int, int] | None = None
    for name, var in vds.variables.items():
        marr = var.data
        if not isinstance(marr, ManifestArray):
            continue
        if marr.manifest._inlined or not _uncompressed(marr):
            continue
        itemsize = marr.dtype.itemsize
        nbytes = int(np.prod(marr.metadata.chunks, dtype=np.int64)) * itemsize
        if worst is None or nbytes > worst[4]:
            worst = (name, var.dims, list(marr.metadata.chunks), itemsize, nbytes)

    if worst is None or worst[4] <= target_bytes:
        return {}

    name, dims, chunks, itemsize, nbytes = worst
    spec: dict[str, int] = {}
    for axis in range(max(len(dims) - 2, 0)):
        if int(np.prod(chunks, dtype=np.int64)) * itemsize <= target_bytes:
            break
        length = chunks[axis]
        best = None
        for new_size in range(length, 0, -1):
            if length % new_size:
                continue
            trial = chunks.copy()
            trial[axis] = new_size
            if int(np.prod(trial, dtype=np.int64)) * itemsize <= target_bytes:
                best = new_size
                break
        chunks[axis] = best if best is not None else 1
        if chunks[axis] != length:
            spec[dims[axis]] = chunks[axis]

    if int(np.prod(chunks, dtype=np.int64)) * itemsize > target_bytes:
        warnings.warn(
            f"{name!r}'s chunk ({nbytes / 1024**2:.0f} MB) could not be brought "
            f"under target_chunk_mb={target_bytes / 1024**2:.0f} by splitting its "
            "leading dims alone -- pass an explicit subchunk= naming a horizontal "
            "dim to go further, or accept the remaining size.",
            stacklevel=2,
        )
    return spec


def _decode_times(ds, var):
    """Return ``var`` as datetime64 where possible, else ``None``.

    Handles three cases: already-decoded datetimes; standard CF units (via xarray's
    decoder); and ROMS' non-CF ``units="second"`` with the epoch buried in ``long_name``
    ("Time since 2000/01/01"). Returns ``None`` for units nothing can decode — notably
    climatologies like WOA's ``"months since 1965-01-01"``, where a date range isn't
    meaningful anyway (see ``climatology_period`` instead).
    """
    import numpy as np
    import xarray as xr

    vals = np.asarray(var)
    if np.issubdtype(vals.dtype, np.datetime64):
        return vals
    units = str(var.attrs.get("units", ""))

    if " since " in units.lower():
        try:
            return np.asarray(
                xr.coding.times.decode_cf_datetime(
                    vals, units, var.attrs.get("calendar", "standard")
                )
            )
        except Exception:
            return None  # e.g. "months since ..." — not a fixed-length unit

    # ROMS: units="second" (or roms-tools' "days"), epoch only in the long_name text
    from ocean_metrics.roms import decode_relative_time, time_epoch, time_unit_seconds

    epoch = time_epoch(var.attrs, {})
    per = time_unit_seconds(units)
    if epoch is None or per is None:
        return None
    return decode_relative_time(vals, per, epoch)


# ---------------------------------------------------------------------- featureType

#: CF standard-name modifiers (Appendix C). A ``standard_name`` of "<name> <modifier>"
#: marks an auxiliary field (uncertainty, counts, flags) — not an independently
#: comparable variable, so these are recorded but kept out of ``variables``.
_SN_MODIFIERS = frozenset(
    {
        "detection_minimum",
        "number_of_observations",
        "standard_error",
        "status_flag",
    }
)

#: Canonical CF featureType spellings, keyed by lowercase (datasets are inconsistent —
#: WOA declares "Grid", CF wants camelCase for the point types).
_FEATURE_TYPES = {
    ft.lower(): ft
    for ft in (
        "point",
        "timeSeries",
        "trajectory",
        "profile",
        "timeSeriesProfile",
        "trajectoryProfile",
        "grid",
    )
}


def _canonical_feature_type(value: str) -> str:
    """Normalize a declared featureType to its canonical spelling ("Grid" -> "grid")."""
    return _FEATURE_TYPES.get(str(value).strip().lower(), str(value).strip())


def guess_feature_type(ds) -> tuple[str, str]:
    """Guess a CF ``featureType`` for ``ds``; returns ``(featureType, source)``.

    ``source`` is ``"declared"`` when the dataset says so itself, else ``"inferred"``.
    Inference uses the dimensionality of the cf-xarray-detected X/Y/Z/T axes:

    ==========================  ===  ===  =====================
    X/Y                         T    Z    featureType
    ==========================  ===  ===  =====================
    2-D, or two distinct dims   any  any  ``grid``
    fixed point (size 1)        yes  no   ``timeSeries``
    fixed point (size 1)        no   yes  ``profile``
    fixed point (size 1)        yes  yes  ``timeSeriesProfile``
    vary along one shared dim   yes  no   ``trajectory``
    vary along one shared dim   yes  yes  ``trajectoryProfile``
    ==========================  ===  ===  =====================

    ``trajectory`` and ``timeSeries`` have the same shape, so they are separated by
    whether the positions actually vary. The guess is a default — override it in the
    catalog when it matters.
    """
    import numpy as np

    declared = ds.attrs.get("featureType")
    if declared:
        return _canonical_feature_type(declared), "declared"

    x = find_coord(ds, "longitude")
    y = find_coord(ds, "latitude")
    t = find_coord(ds, "time")
    z = find_coord(ds, "vertical")

    if x is None or y is None:
        return "grid", "inferred"  # no positional info; treat as gridded

    xy_dims = set(x.dims) | set(y.dims)
    horizontal_dims = {d for d in xy_dims if ds.sizes.get(d, 1) > 1}
    has_t = t is not None and t.size > 1
    has_z = z is not None and z.size > 1

    # two independent horizontal dims (or 2-D curvilinear coords) => gridded
    if len(horizontal_dims) >= 2:
        return "grid", "inferred"

    if len(horizontal_dims) == 0:  # a fixed point
        if has_t and has_z:
            return "timeSeriesProfile", "inferred"
        if has_t:
            return "timeSeries", "inferred"
        if has_z:
            return "profile", "inferred"
        return "point", "inferred"

    # positions vary along exactly one dim: trajectory if they really move
    moves = False
    try:
        moves = bool(np.nanstd(np.asarray(x)) > 0 or np.nanstd(np.asarray(y)) > 0)
    except Exception:  # pragma: no cover - defensive
        moves = True
    if moves:
        return ("trajectoryProfile" if has_z else "trajectory"), "inferred"
    return ("timeSeriesProfile" if has_z else "timeSeries"), "inferred"


# ------------------------------------------------------------------------ resolution

#: km per degree of latitude (mean meridional degree on the WGS84 ellipsoid).
_KM_PER_DEG = 111.195

#: featureTypes with a horizontal grid. Everything else is a point, a profile or a
#: track, where a "horizontal resolution" would describe nothing.
_GRIDDED_FEATURE_TYPES = frozenset({"grid"})

#: fraction by which spacings may vary and still count as evenly spaced.
_REGULAR_TOL = 0.01


def _spacing(values) -> tuple[float, bool] | None:
    """Median absolute spacing of a coordinate, and whether it is even.

    The median rather than the mean because composite products are not evenly
    spaced and the mean quietly launders that: MODIS 8-day bins restart every
    January 1, so one bin a year spans 5 days, and hourly model output has
    outages. The median reports the spacing that actually dominates, and the
    ``regular`` flag says whether reporting a single number was honest at all.
    """
    import numpy as np

    arr = np.asarray(values)
    arr = arr[np.isfinite(arr)] if np.issubdtype(arr.dtype, np.floating) else arr
    if arr.ndim > 1:  # curvilinear: step along the axis that actually varies
        arr = arr[0, :] if arr.shape[1] > 1 else arr[:, 0]
    if arr.size < 2:
        return None
    diffs = np.abs(np.diff(np.asarray(arr, dtype="float64")))
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if not diffs.size:
        return None
    median = float(np.median(diffs))
    if median <= 0:
        return None
    regular = bool(np.all(np.abs(diffs - median) <= _REGULAR_TOL * median))
    return median, regular


def _iso_duration(seconds: float) -> str:
    """Seconds -> an ISO-8601 duration, snapped to the period a product means.

    Composite periods are never exact — a "monthly" mean steps 28-31 days and a
    "daily" one drifts by minutes when the files are stamped at acquisition time —
    so a literal conversion would render P1M as P30DT10H27M and make two monthly
    products look like different cadences.
    """
    days = seconds / 86400.0
    if 27 <= days <= 32:
        return "P1M"
    if 355 <= days <= 375:
        return "P1Y"
    if days >= 1:
        rounded = round(days)
        close = abs(days - rounded) <= 0.05 * days
        return f"P{rounded:g}D" if close else f"P{days:.1f}D"
    hours = seconds / 3600.0
    if hours >= 1:
        return f"PT{round(hours):g}H"
    minutes = seconds / 60.0
    return f"PT{round(minutes):g}M" if minutes >= 1 else f"PT{round(seconds):g}S"


def _resolution_metadata(
    ds, coords: dict[str, Any], feature_type: str
) -> dict[str, Any]:
    """Horizontal, temporal and vertical resolution, derived from the axes themselves.

    Read rather than believed, for the same reason the extents are: products
    misdeclare it. CoastWatch's Metop-C ASCAT product advertises 0.25 degrees in
    both its title and ``geospatial_lat_resolution`` while its latitude axis steps
    0.3333; AVISO's ``erdTAgeo1day`` is titled "1 Day Composite" and steps about six
    days. A catalog that copied the attribute would have published both.

    Horizontal resolution is recorded only for gridded sources. A moored time series
    has a location, not a spacing, and storing one would invite a
    ``find(resolution=...)`` to rank buoys against satellites.
    """
    import numpy as np

    md: dict[str, Any] = {}

    if feature_type in _GRIDDED_FEATURE_TYPES:
        steps: dict[str, float] = {}
        regular = True
        for kind, key in (("latitude", "lat"), ("longitude", "lon")):
            if (coord := coords.get(kind)) is None:
                continue
            if (found := _spacing(coord)) is None:
                continue
            steps[key], even = found
            regular &= even
        if steps:
            lat_deg = steps.get("lat", steps.get("lon"))
            # Latitude drives the scalar: a degree of longitude shrinks with cos(lat),
            # so a global product reporting its lon spacing would state a resolution
            # true only at the equator.
            md["grid_resolution_deg"] = round(lat_deg, 6)
            md["grid_resolution_km"] = round(lat_deg * _KM_PER_DEG, 3)
            md["grid_regular"] = regular
            # Both axes recorded only when they disagree -- on every product checked
            # they match, so carrying two near-identical numbers everywhere buys
            # nothing, while an anisotropic grid is worth seeing.
            if len(steps) == 2 and not np.isclose(
                steps["lat"], steps["lon"], rtol=1e-3
            ):
                md["grid_resolution_lat_deg"] = round(steps["lat"], 6)
                md["grid_resolution_lon_deg"] = round(steps["lon"], 6)

    if (time_coord := coords.get("time")) is not None:
        decoded = _decode_times(ds, time_coord)
        if decoded is not None and decoded.size > 1:
            as_seconds = np.asarray(decoded, dtype="datetime64[s]").astype("float64")
            if (found := _spacing(as_seconds)) is not None:
                step, _even = found
                md["time_resolution_s"] = round(step, 3)
                md["time_resolution"] = _iso_duration(step)

    if (vertical := coords.get("vertical")) is not None:
        arr = np.asarray(vertical)
        if arr.ndim == 1 and arr.size > 1:
            md["vertical_levels"] = int(arr.size)
            diffs = np.abs(np.diff(np.asarray(arr, dtype="float64")))
            diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
            if diffs.size:
                # A range, not a scalar: ocean level spacing is stretched by design
                # (GLORYS is ~1 m at the surface and ~450 m at depth), so one number
                # would be wrong nearly everywhere.
                md["vertical_resolution_min"] = round(float(diffs.min()), 3)
                md["vertical_resolution_max"] = round(float(diffs.max()), 3)
    return md


# --------------------------------------------------------------------------- THREDDS


def discover_opendap_files(
    directory_url: str,
    pattern: str = "*.nc",
    *,
    recurse: bool = False,
    max_dirs: int = 500,
) -> list[str]:
    """List data-access URLs under a THREDDS/Hyrax OPeNDAP directory.

    Both server families publish a THREDDS ``catalog.xml`` for every directory —
    this fetches and parses it rather than scraping the HTML page, so the browser
    catalog URL (``.../catalog/path/catalog.html``) can be pasted in directly.
    Returns one OPeNDAP URL per leaf dataset (a real file, not a sub-directory)
    whose filename matches ``pattern`` (:mod:`fnmatch` syntax). The two families
    place data differently, and each leaf says which it is:

    - A true THREDDS Data Server (NCEI's ``thredds-ocean``, for example) serves
      catalogs under ``/catalog/`` but data under a separate OPeNDAP service base
      (``/thredds-ocean/dodsC/``); its leaves carry the data path in a ``urlPath``
      attribute, which is joined onto that declared base.
    - Hyrax (NASA's ``oceandata.sci.gsfc.nasa.gov``) serves ``catalog.xml``
      alongside the data itself and its leaves have no ``urlPath`` attribute, so
      the URL is the directory joined with the dataset's own name — the same form
      the directory's browser links use, which is more reliable than Hyrax's
      declared service base (installations have been seen to point it at the
      wrong path).

    Parameters
    ----------
    recurse
        Follow ``<catalogRef>`` sub-directory links too (breadth-first), not just
        list ``directory_url`` itself. **Scope this deliberately**: MODIS Aqua alone
        is a year -> 365 day directories -> ~500 files each, and that is one of
        several temporal products (daily/8-day/monthly/monthly-climatology/annual) at
        one of two resolutions — "the whole archive" is tens of millions of URLs, not
        a few thousand. Point ``directory_url`` at the narrowest directory that
        contains what you actually want (one year, one product) rather than the
        server root.
    max_dirs
        Hard cap on directories visited when ``recurse=True`` — a backstop against
        pointing this at something far larger than intended, not a target to reach
        for. Raises once exceeded rather than silently truncating the results, since
        a partial crawl that looks complete is worse than one that visibly stopped.

    Use this for a THREDDS/Hyrax server that lets you browse its directory structure;
    for a predictable per-date URL scheme (as MODIS L3 files have) a plain URL
    template plus a date range needs no network round-trip per file at all — see the
    OceanSODA/MODIS examples in ``docs/``.
    """
    import fnmatch
    import xml.etree.ElementTree as ET
    from collections import deque
    from urllib.parse import urljoin, urlsplit
    from urllib.request import urlopen

    ns = {"t": "http://www.unidata.ucar.edu/namespaces/thredds/InvCatalog/v1.0"}

    for suffix in ("catalog.html", "catalog.xml"):
        directory_url = directory_url.removesuffix(suffix)

    def _list_one(url: str):
        base = url.rstrip("/") + "/"
        with urlopen(base + "catalog.xml", timeout=30) as resp:
            root = ET.fromstring(resp.read())
        service_base = next(
            (
                svc.attrib["base"]
                for svc in root.iter(f"{{{ns['t']}}}service")
                if svc.attrib.get("serviceType", "").lower() == "opendap"
                and svc.attrib.get("base")
            ),
            None,
        )
        origin = "{0.scheme}://{0.netloc}".format(urlsplit(base))
        files, subdirs = [], []
        # A leaf file carries <dataSize>; a <catalogRef> is a sub-directory link
        # (followed only if recurse=True) — everything else (the outer wrapping
        # <dataset>) is neither and is skipped.
        for ds in root.iter(f"{{{ns['t']}}}dataset"):
            name = ds.attrib.get("name", "")
            if ds.find("t:dataSize", ns) is None or not fnmatch.fnmatch(name, pattern):
                continue
            url_path = ds.attrib.get("urlPath")
            if url_path and service_base:  # TDS leaf; Hyrax leaves have no urlPath
                files.append(
                    urljoin(origin, service_base.rstrip("/") + "/")
                    + url_path.lstrip("/")
                )
            else:
                files.append(base + name)
        for ref in root.iter(f"{{{ns['t']}}}catalogRef"):
            href = ref.attrib.get("{http://www.w3.org/1999/xlink}href", "")
            if href:
                subdirs.append(urljoin(base, href).removesuffix("catalog.xml"))
        return files, subdirs

    if not recurse:
        return _list_one(directory_url)[0]

    urls: list[str] = []
    import warnings

    queue = deque([directory_url])
    visited = 0
    while queue:
        if visited >= max_dirs:
            raise RuntimeError(
                f"discover_opendap_files: stopped after {max_dirs} directories "
                f"({len(urls)} files found so far) — narrow directory_url, or raise "
                "max_dirs if you deliberately want a crawl this large."
            )
        current = queue.popleft()
        visited += 1
        try:
            files, subdirs = _list_one(current)
        except Exception as exc:  # a server hiccup on one dir shouldn't kill the crawl
            warnings.warn(f"skipping {current} ({exc})", stacklevel=2)
            continue
        urls.extend(files)
        queue.extend(subdirs)
    return urls


# -------------------------------------------------------------------------- catalog


def new_catalog(**metadata: Any):
    """Return an empty intake v2 catalog with catalog-level metadata."""
    import intake

    return intake.entry.Catalog(metadata=metadata)


def _validate_catalog_name(stem: str, path: str | Path) -> None:
    """Raise if a catalog's file stem -- its unique ``name`` -- has whitespace in it.

    ``ocean_metrics.catalog.discover`` uses a catalog's file stem, unqualified, as
    its identity: it's what ``find(catalog=...)``, the ``"catalog:source"``
    qualifier, and every "Known catalogs:" message key off. A space there would
    make those handles impossible to type without quoting, defeating the point of
    using the file name as a clean identifier. A human-readable, space-friendly
    label belongs in ``title=``/``description=`` instead -- both are independent
    of the name and freely searchable via :func:`ocean_metrics.find`'s own
    ``title=``/``description=`` filters.
    """
    if any(ch.isspace() for ch in stem):
        raise ValueError(
            f"Catalog file {Path(path).name!r} would have the name {stem!r}, which "
            "contains whitespace. A catalog's name (its file stem) is its unique "
            "identifier and must not contain spaces -- rename the file, and put "
            "any human-readable label in title= (e.g. title='MODIS Aqua') instead."
        )


def save(cat, path: str | Path) -> Path:
    """Write ``cat`` to ``path`` (intake v2 YAML), updating catalog-level extents.

    ``path``'s stem becomes the catalog's ``name`` (see
    :func:`ocean_metrics.catalog.discover`) and must not contain whitespace --
    raises :class:`ValueError` otherwise. See :func:`build_catalog` for
    ``title=``/``description=``, the freeform fields that may contain spaces.
    """
    path = Path(path).expanduser()
    _validate_catalog_name(path.stem, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _rollup_metadata(cat)
    with open(path, "w", encoding="utf-8") as stream:
        _dump_catalog(cat.to_dict(), stream)
    _print_match_summary(path, cat)
    return path


#: The sections of a catalog document whose repeats :func:`_dump_catalog` writes once.
#: The catalog-level ``metadata`` is left out: it is the summary a reader looks for, and
#: an alias there would point into some entry.
_SHARED_SECTIONS = ("data", "entries")

#: The fewest lines a repeated mapping or list must take, written out, before
#: :func:`_dump_catalog` writes it once and refers back to it. Below this an anchor
#: and an alias cost the reader more than the lines they save.
_MIN_SHARED_LINES = 3


def _dump_catalog(doc: dict[str, Any], stream) -> None:
    """Write an intake v2 catalog document as YAML, each repeated part written once.

    A catalog with one entry per station repeats the same metadata (``standard_names``,
    ``units``, ``qc``, ...) and the same reading steps (a column rename, a filter, a
    time conversion) for every entry. Here a mapping or list that appears more than once
    in ``data`` or ``entries`` and takes at least :data:`_MIN_SHARED_LINES` lines is
    written in full where it first appears, under a YAML anchor named for it
    (``&standard_names``), and later copies are aliases (``*standard_names``).

    Anchors and aliases are plain YAML, resolved by the parser: the file loads, in
    intake or any YAML reader, to exactly the document a plain dump would. So
    nothing reads differently, and :func:`ocean_metrics.catalog.fingerprint` -- which
    hashes the parsed document -- gives every entry the cache key it had before.
    """
    import yaml

    names: dict[int, str] = {}
    shared = dict(doc)
    canonical: dict[Any, Any] = {}
    counts = _subtree_counts([doc.get(s) for s in _SHARED_SECTIONS])
    for section in _SHARED_SECTIONS:
        if section in doc:
            shared[section] = _share(doc[section], (section,), counts, canonical, names)

    class Dumper(yaml.SafeDumper):
        def represent(self, data):
            node = self.represent_data(data)
            self._anchors = _reading_order_anchors(
                node, self.represented_objects, names
            )
            self.serialize(node)
            self.represented_objects = {}
            self.object_keeper = []
            self.alias_key = None

        def generate_anchor(self, node):
            return self._anchors.get(id(node)) or super().generate_anchor(node)

    yaml.dump(shared, stream, Dumper=Dumper, default_flow_style=False)


def _reading_order_anchors(
    root, represented: dict[int, Any], names: dict[int, str]
) -> dict[int, str]:
    """``{id(node): anchor}`` for each shared node, numbered in the order it is read.

    ``represented`` is PyYAML's ``{id(object): node}``; ``names`` the base name
    :func:`_share` gave each shared object. A second ``standard_names`` gets ``_2``
    where it first appears in the file, which is not the order PyYAML itself would
    name them in.
    """
    from yaml import MappingNode, SequenceNode

    base = {
        id(represented[key]): name for key, name in names.items() if key in represented
    }
    seen: dict[int, int] = {}
    order: list[Any] = []

    def walk(node) -> None:
        if id(node) in seen:
            seen[id(node)] += 1
            return
        seen[id(node)] = 1
        order.append(node)
        if isinstance(node, SequenceNode):
            for item in node.value:
                walk(item)
        elif isinstance(node, MappingNode):
            for key, value in node.value:
                walk(key)
                walk(value)

    walk(root)
    anchors: dict[int, str] = {}
    used: set[str] = set()
    for node in order:
        if seen[id(node)] < 2 or id(node) not in base:
            continue
        name, n = base[id(node)], 1
        while name in used:
            n += 1
            name = f"{base[id(node)]}_{n}"
        used.add(name)
        anchors[id(node)] = name
    return anchors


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


def _subtree_counts(roots: list[Any]) -> dict[Any, int]:
    """How often each mapping and list appears, by value, anywhere under ``roots``."""
    counts: dict[Any, int] = {}

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            children = value.values()
        elif isinstance(value, (list, tuple)):
            children = value
        else:
            return
        key = _frozen(value)
        counts[key] = counts.get(key, 0) + 1
        for child in children:
            walk(child)

    for root in roots:
        walk(root)
    return counts


def _share(
    value: Any,
    path: tuple,
    counts: dict[Any, int],
    canonical: dict[Any, Any],
    names: dict[int, str],
) -> Any:
    """``value`` rebuilt with each repeated, large-enough part one shared object.

    PyYAML writes an object it meets twice as an anchor and an alias, so making equal
    parts *the same* object is all :func:`_dump_catalog` has to do; ``names`` records
    what each shared object's anchor is to be called (before any ``_2`` suffix).
    """
    if not isinstance(value, (dict, list, tuple)):
        return value
    key = _frozen(value)
    repeated = (
        counts.get(key, 0) > 1
        and _lines(value) >= _MIN_SHARED_LINES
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

    Already a reference to the reader it reads, and the token says which; an alias for
    it would only hide that.
    """
    from ocean_metrics.catalog import _ENTITY_REF

    return (
        isinstance(value, list)
        and len(value) == 3
        and isinstance(value[0], str)
        and _ENTITY_REF.match(value[0]) is not None
        and value[1:] == [[], {}]
    )


#: An intake pipeline step's function, as the catalog writes it: ``{func(module:Name)}``.
_STEP_FUNC = re.compile(r"^\{func\([\w.]+:(\w+)\)\}$")


def _anchor_name(value: Any, path: tuple) -> str:
    """A readable YAML anchor name for the shared ``value`` found at ``path``.

    A mapping or list is named for the key it sits under (``standard_names``,
    ``columns``); a pipeline step, which sits in a list, for what it does (``rename``,
    ``to_datetime``). :func:`_dump_catalog` adds ``_2`` to a second, different value
    of the same name.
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


def _print_match_summary(path: Path, cat) -> None:
    """Print a one-time vocabulary match summary for the catalog just saved.

    Nothing here is written into ``cat`` or the YAML file -- only printed, and only
    for this one build. A persisted ``{nickname: [variables]}`` map would go stale
    the moment the vocabulary gains a new alias or pattern and nobody rebuilds this
    catalog; see :class:`ocean_metrics.vocabulary.MatchReport`. Rerun
    :func:`ocean_metrics.match_report` on the saved catalog any time afterward for a
    report against whatever the vocabulary looks like *then* -- no rebuild needed.
    """
    from ocean_metrics.vocabulary import match_report

    names = cat.metadata.get("standard_names") or []
    n_sources = len(list(cat) or list(getattr(cat, "entries", {})))
    report = match_report(names)
    n_matched = sum(len(v) for v in report.matched.values())
    print(
        f"ocean-metrics: {path.name} — {len(names)} variables across {n_sources} "
        f"sources: {n_matched} matched, {len(report.unmatched)} unmatched"
    )
    if report.unmatched:
        print(f"  unmatched: {', '.join(report.unmatched)}")


def _rollup_metadata(cat) -> None:
    """Set catalog-level envelope (extents, featureTypes, names) from entries."""
    mins, maxs = {}, {}
    ftypes, snames = set(), set()
    for name in list(cat) or list(getattr(cat, "entries", {})):
        try:
            md = cat[name].metadata
        except Exception:  # pragma: no cover - defensive
            continue
        for k in (
            "geospatial_lat_min",
            "geospatial_lon_min",
            "geospatial_vertical_min",
        ):
            if k in md:
                mins[k] = min(mins.get(k, md[k]), md[k])
        for k in (
            "geospatial_lat_max",
            "geospatial_lon_max",
            "geospatial_vertical_max",
        ):
            if k in md:
                maxs[k] = max(maxs.get(k, md[k]), md[k])
        if md.get("featureType"):
            ftypes.add(md["featureType"])
        snames.update(md.get("variables") or [])
        for k, agg in (("time_coverage_start", min), ("time_coverage_end", max)):
            if k in md:
                cur = cat.metadata.get(k)
                cat.metadata[k] = agg(cur, md[k]) if cur else md[k]
    cat.metadata.update(mins)
    cat.metadata.update(maxs)
    if ftypes:
        cat.metadata["featureTypes"] = sorted(ftypes)
    if snames:
        cat.metadata["standard_names"] = sorted(snames)


# Decoded bytes per dask chunk when open_reference() is asked for byte-sized time
# blocks (``chunks="time_blocks"``): the target the time-chunk size is rounded to. This
# is NOT the default open, which is one dask layer at the storage chunks. Time blocks
# are opt-in because any arithmetic before a time selection (including the land mask
# roms.standardize applies to every ROMS read) loads whole dask chunks, so a block of
# n steps reads n times the bytes of a snapshot. Half of comparison.CHUNK_WARN_BYTES, so
# a chunk chosen here never trips that warning. Read at call time, so a test (or a user
# on a small-memory machine) can set `om.build.KERCHUNK_CHUNK_BYTES` and be heard.
KERCHUNK_CHUNK_BYTES = 256 * 2**20

# _reference_protocol() memo: the answer costs a file read (a remote one for a remote
# reference), and every open of the same reference would otherwise pay it again.
_REFERENCE_PROTOCOLS: dict[Any, str | None] = {}


def _reference_protocol(url) -> str | None:
    """Protocol of the *files a kerchunk reference points at* (``None`` if unknown).

    Not the protocol of the reference itself -- a ``.parquet`` on local disk usually
    indexes ``s3://`` or ``/gpfs/...`` files, and it is the latter that
    ``remote_protocol`` has to name. fsspec's ``ReferenceFileSystem`` guesses it when
    it is not given, by scanning *every* reference value; under pandas 3 a parquet
    row for a missing chunk carries ``pd.NA`` as its path and that scan raises
    ``TypeError: boolean value of NA is ambiguous`` (depending on the hash seed, which
    decides whether the scan meets such a row before a real one). Saying the protocol
    up front skips the scan, and the crash with it.

    Only the first real file path is read: the first non-empty string reference of a
    ``.json``, or of the first ``refs.0.parq`` that exists in a ``.parquet`` store.
    A store mixing protocols is not something a reference builder produces. The answer
    is memoised per (path, mtime, size) for a local reference and per URL for a
    remote one. It is only ever an optimisation, so anything unexpected -- an
    unreadable file, a layout this does not know, no path found -- gives ``None``
    and today's behaviour; this never raises.
    """
    import json
    import os

    try:
        locator = str(url)
        key: Any = locator
        if "://" not in locator:
            st = os.stat(os.path.expanduser(locator))
            key = (locator, st.st_mtime_ns, st.st_size)
        if key in _REFERENCE_PROTOCOLS:
            return _REFERENCE_PROTOCOLS[key]

        import fsspec
        from fsspec.core import split_protocol

        path = None
        low = locator.lower().rstrip("/")
        if low.endswith(".json"):
            with fsspec.open(locator, "rt") as fh:
                refs = json.load(fh)
            refs = refs.get("refs", refs)
            for value in refs.values():
                if isinstance(value, list) and value:
                    first = value[0]
                    if isinstance(first, str) and first:
                        path = first
                        break
        elif low.endswith(".parquet"):
            import pandas as pd

            root = locator.rstrip("/")
            with fsspec.open(f"{root}/.zmetadata", "rt") as fh:
                meta = json.load(fh).get("metadata", {})
            fs, _, _ = fsspec.get_fs_token_paths(root)
            for name in meta:
                if not name.endswith("/.zarray"):
                    continue
                part = f"{root}/{name[: -len('/.zarray')]}/refs.0.parq"
                if not fs.exists(part):
                    continue
                with fsspec.open(part, "rb") as fh:
                    column = pd.read_parquet(fh, columns=["path"])["path"]
                found = column.dropna()
                found = found[found.astype(str).str.len() > 0]
                if len(found):
                    path = str(found.iloc[0])
                    break
        protocol = None
        if path is not None:
            protocol = split_protocol(path)[0] or "file"
        if protocol is not None:  # an unreadable reference may be readable next time
            _REFERENCE_PROTOCOLS[key] = protocol
        return protocol
    except Exception:
        return None


def _time_chunks(ds, target: int | None = None) -> dict[str, int]:
    """Dask chunk size along time, in whole storage chunks, for ~``target`` bytes.

    Used only by ``open_reference(chunks="time_blocks")``; the default open keeps the
    storage chunks. A kerchunk reference of a model run is usually stored one time step
    per chunk, and a block of consecutive steps per dask task lets the fetches inside it
    overlap (zarr issues them concurrently), which a high-latency file system or object
    store can use. The size is chosen by *bytes*, not by a step count, because the right
    count depends on the store's per-step size: 256 MiB is ~22 steps of a CIOFS
    temperature field but ~100 of the smaller Iceland one. One count applies to every
    variable on the time axis, set by the largest of them. The catch: any arithmetic
    before a time selection (the land mask ``roms.standardize`` applies to every ROMS
    read, say) loads whole dask chunks, so a block of n steps reads n times the bytes of
    a snapshot or of scattered times.

    The block is the largest multiple of the stored time chunk that keeps the *largest*
    variable (per time step, decoded) under ``target`` bytes, never less than one
    stored chunk and never more than the whole axis. ``target`` defaults to
    :data:`KERCHUNK_CHUNK_BYTES`, read at call time. Only data variables with at least
    two dimensions count: a 1-D variable along time (``ocean_time`` in UCLA output is a
    data variable, stored as one chunk of the whole record) says nothing about the
    fields that dominate the bytes, and once made the block the entire record. Returns
    ``{}`` -- i.e. leave xarray at the storage chunks -- when there is no time dimension
    or no variable reports its storage chunks, which is the case for a dataset not
    opened lazily from a zarr-style store. Only the time dimension is touched:
    horizontal and depth chunks stay as stored.
    """
    import math

    from ocean_metrics.align import _time_name

    if target is None:
        target = KERCHUNK_CHUNK_BYTES

    tdim = None
    name = _time_name(ds)
    if name is not None and name in ds.variables and ds[name].ndim == 1:
        tdim = ds[name].dims[0]
    if tdim is None:
        tdim = next((d for d in ("time", "ocean_time") if d in ds.dims), None)
    if tdim is None:
        return {}

    stored_t = 0
    per_step = 0.0
    # Data variables of two or more dimensions only: a 1-D variable along time (a
    # coordinate, or UCLA's ``ocean_time`` data variable) is usually stored whole, and
    # its "chunk" of the entire axis would say nothing about how the fields that
    # dominate the bytes are stored.
    for var in ds.data_vars.values():
        if tdim not in var.dims or var.ndim < 2:
            continue
        shape = var.encoding.get("chunks") or var.encoding.get("preferred_chunks")
        if isinstance(shape, Mapping):
            shape = tuple(shape.get(d) for d in var.dims)
        if not shape or len(shape) != len(var.dims) or None in shape:
            continue
        along = int(shape[var.dims.index(tdim)])
        if along < 1:
            continue
        stored_t = max(stored_t, along)
        per_step = max(per_step, math.prod(shape) * var.dtype.itemsize / along)
    if not stored_t:
        return {}

    n = stored_t
    if per_step > 0:
        n = max(int(target // per_step) // stored_t, 1) * stored_t
    return {tdim: int(min(n, max(ds.sizes[tdim], 1)))}


def open_reference(url, *, storage_options=None, chunks="auto", **kwargs):
    """Open a kerchunk reference (``.json`` / ``.parquet``) quickly.

    What ``xr.open_dataset(url, engine="kerchunk", chunks={})`` does is correct but
    slow on a model run, for three reasons this function fixes (measured in
    ``docs/guide/kerchunk.md``):

    1. **One dask layer, not two.** kerchunk's backend opens the store with
       ``xr.open_zarr``, which already returns dask arrays at the storage chunk;
       ``chunks={}`` then wraps *those* in a second layer, and every outer task slices
       and computes the inner array, whose optimisation walks the whole reference
       (1.8 million chunks for 26 years of hourly output) -- about a second per
       storage chunk before any bytes move. The inner open is made lazy
       (``open_dataset_options={"chunks": None}``) so there is one layer, chunked once.
    2. **Chunks at the storage chunks by default.** ``chunks="auto"`` (also ``{}``, the
       value already baked into catalogs written before this existed) is one open, one
       dask layer at the stored chunks (xarray takes them from the store's preferred
       chunks). That never reads more bytes than the old open and removes the
       per-chunk graph overhead. Byte-sized time blocks are opt-in,
       ``chunks="time_blocks"``: a lazy pass, :func:`_time_chunks` for a block of
       consecutive steps of about :data:`KERCHUNK_CHUNK_BYTES`, and a reopen with that.
       They help a high-latency store read many steps, but any arithmetic before a
       time selection (including the land mask ``roms.standardize`` applies to every
       ROMS read) loads whole dask chunks, so multi-step blocks multiply the bytes read
       for snapshots and scattered times (and a 1-D whole-record variable once made the
       block the entire record). ``None`` returns the lazy dataset untouched; any other
       ``chunks`` is used as given.
    3. **``remote_protocol`` is given, not guessed.** See :func:`_reference_protocol`:
       the guess scans every reference and can crash under pandas 3. A
       ``remote_protocol`` in the caller's ``storage_options`` wins over the one found.

    ``kwargs`` go to ``xr.open_dataset`` (``decode_times`` and the rest, untouched); an
    ``engine`` among them is dropped, as this is always kerchunk. The lazy opens use
    ``cache=False`` so that nothing the lazy pass touches is kept alive.
    """
    import os

    import xarray as xr

    url = os.fspath(url) if isinstance(url, os.PathLike) else url
    kwargs.pop("engine", None)
    protocol = _reference_protocol(url)
    so = {
        **({"remote_protocol": protocol} if protocol else {}),
        **(storage_options or {}),
    }
    options = {**(kwargs.pop("open_dataset_options", None) or {}), "chunks": None}

    def _open(chunking, **extra):
        return xr.open_dataset(
            url,
            engine="kerchunk",
            chunks=chunking,
            storage_options=so or None,
            open_dataset_options=options,
            **extra,
            **kwargs,
        )

    if chunks is None:
        return _open(None, cache=False)
    if (isinstance(chunks, str) and chunks == "auto") or (
        isinstance(chunks, dict) and not chunks
    ):
        # One layer at the storage chunks: xarray reads them off the store's preferred
        # chunks, and the engine's own open is lazy (options["chunks"] is None).
        return _open({})
    if isinstance(chunks, str) and chunks == "time_blocks":
        # The lazy pass is only to read the storage chunks off the variables'
        # encoding; it is closed before the real open.
        lazy = _open(None, cache=False)
        try:
            blocks = _time_chunks(lazy)
        finally:
            lazy.close()
        if not blocks:
            return _open({})
        with warnings.catch_warnings():
            # A 1-D time coordinate is stored whole, so a block that does not divide
            # it evenly draws xarray's "chunks separate the stored chunks" warning --
            # about a few kilobytes of coordinate, on every open. Only for chunks
            # chosen here: a caller's own chunks keep the warning.
            warnings.filterwarnings(
                "ignore", message=".*separate the stored chunks.*", category=UserWarning
            )
            return _open(blocks)
    return _open(chunks)


def _reader_for(
    url: str | Sequence[str],
    storage_options: dict[str, Any] | None = None,
    **kwargs,
):
    """Build an intake reader for ``url`` (kerchunk ref, OPeNDAP, or NetCDF).

    ``storage_options`` are fsspec options and belong on the *data* object, not the
    reader — that is where intake looks for them. Use them for caching and remote
    access, e.g. ``{"simplecache": {"cache_storage": "./cache", "same_names": True}}``
    with a ``simplecache::`` URL.

    ERDDAP is deliberately not one of the protocols dispatched here — see
    :func:`add_erddap_source`/:func:`add_erddap_catalog` instead, which build via
    ``intake_erddap``'s own reader classes directly rather than this function
    inventing a URL convention to parse.

    ``url`` may be a *list* of NetCDF files, which the reader opens together
    (``xarray.open_mfdataset``, which intake's reader calls whenever it is handed more
    than one path) -- twelve monthly files read as one source, say. How they are
    joined is the caller's to say in ``combine=``/``concat_dim=``/... (reader
    keywords, passed on verbatim), since there is no default that is right for both a
    time series cut into files and a climatology's twelve months. The first file
    decides which reader is built; a list is for files of one kind.
    """
    from intake.readers import datatypes, readers

    # Local paths are stored absolute: a catalog holding relative paths only resolves
    # from the directory it was built in, which breaks as soon as a notebook or script
    # in a subdirectory opens it.
    def _absolute(one) -> str:
        if "://" not in str(one):
            candidate = Path(str(one)).expanduser()
            if candidate.exists():
                return str(candidate.resolve())
        return str(one)

    urls = [str(u) for u in url] if isinstance(url, (list, tuple)) else None
    if urls is not None:
        if not urls:
            raise ValueError("_reader_for was given an empty list of urls")
        url = [_absolute(u) for u in urls]
    else:
        url = _absolute(url)
    # What the readers below are handed: the list itself when there was one.
    locator = url if urls is not None else str(url)

    # decode_times=False by default: ocean data is full of non-CF time units (ROMS'
    # "second", WOA's "months since ...") xarray refuses. We decode in _decode_times.
    kwargs = {"decode_times": False, **kwargs}
    low = str(url[0] if urls is not None else url).lower()
    so = storage_options or None

    if low.endswith((".parquet", ".json")):
        # placeholder type; engine drives the read. storage_options ride on the data
        # object so open_reference() can hand them to the reference filesystem (they
        # were dropped here before); None leaves the saved YAML exactly as it was.
        data = datatypes.HDF5(url=locator, storage_options=so)
        kwargs.setdefault("engine", "kerchunk")
        kwargs.setdefault("chunks", {})
        return readers.XArrayDatasetReader(data, **kwargs)
    # ERDDAP griddap *is* a DAP endpoint, so xarray opens it the same way — but the URL
    # says neither "opendap" nor "dods", and without this it falls through to the
    # NetCDF branch and fails. griddap matters because one griddap dataset is the whole
    # time series (7,115 daily MODIS steps in one entry), which is the alternative to a
    # catalog holding one entry per daily file.
    dap = ("griddap", "dodsc", "opendap")
    if any(token in low for token in dap) or low.endswith(".nc.dods"):
        return readers.XArrayDatasetReader(datatypes.OpenDAP(url=locator), **kwargs)

    # An ARCO Zarr store, which the HDF5 branch below would hand to h5netcdf and fail
    # on. ``engine`` is set here rather than left to the caller so that passing it in
    # ``reader_kwargs`` is not required; note that Copernicus Marine's stores are Zarr
    # **v2** and zarr-python 3 probes for v3 first, so those need
    # ``reader_kwargs={"zarr_format": 2}`` -- without it the 403 from the v3 probe
    # surfaces as an authentication failure rather than a version mismatch.
    if low.endswith(".zarr") or ".zarr/" in low:
        data = datatypes.Zarr(url=locator, storage_options=so)
        kwargs.setdefault("engine", "zarr")
        return readers.XArrayDatasetReader(data, **kwargs)

    # Anything fsspec has to open (a remote URL, or a cache/chain like
    # "simplecache::https://...") arrives as a *file object*, which the netcdf4 C
    # backend rejects outright. h5netcdf reads file objects, so it is the right engine
    # for those; keep netcdf4 for plain local paths, where it is faster. An explicit
    # ``engine`` in ``reader_kwargs`` overrides this auto-detection — e.g. a remote
    # *classic-format* netCDF3 file (magic ``CDF\x01``) needs ``engine="scipy"``,
    # since h5netcdf can only read netCDF4/HDF5.
    remote = "://" in low
    kwargs.setdefault("engine", "h5netcdf" if remote else "netcdf4")
    kwargs.setdefault("chunks", {})
    data = datatypes.HDF5(url=locator, storage_options=so)
    return readers.XArrayDatasetReader(data, **kwargs)


def _roms_metadata(ds) -> dict[str, Any]:
    """Detect ROMS output and return the metadata its adapter needs, else ``{}``.

    The tell is the s-coordinate stretching array ``Cs_r`` plus the sigma values
    themselves, carried either as a ``sigma_r`` variable (UCLA-ROMS / roms-tools) or
    as the ``s_rho`` coordinate itself (classic Rutgers ROMS). Without this block
    :func:`ocean_metrics.sources.read` would not route through
    :mod:`ocean_metrics.roms`, so land would never be masked and no depth coordinate
    would be built — a silent correctness bug, since ROMS writes 0.0 (not NaN) on land.
    """
    import re

    from ocean_metrics.roms import _record_dims, time_epoch

    # A store that stacked its files' grids along the record dimension (see
    # ocean_metrics.roms._static_grid_fields) has ``s_rho`` as ``(ocean_time, s_rho)`` and
    # ``hc`` as ``(ocean_time,)``: still the same sigma values and the same scalar.
    record_dims = set(_record_dims(ds))
    has_sigma = "sigma_r" in ds.variables
    if not has_sigma and "s_rho" in ds.variables:
        dims = ds["s_rho"].dims
        has_sigma = len(dims) == 1 or (
            dims[-1] == "s_rho" and set(dims[:-1]) <= record_dims
        )
    if "Cs_r" not in ds.variables or not has_sigma:
        return {}
    md: dict[str, Any] = {
        "model": "roms",
        "loader": "ocean_metrics.roms",
        "self_contained_grid": "lon_rho" in ds.variables,
    }

    def _scalar(name):
        """Global attribute ``name`` first, else a 0-d data variable, else ``None``.

        UCLA-ROMS writes the vertical-grid scalars as global attributes; classic
        Rutgers ROMS writes them as 0-d variables -- or, in a store that stacked its
        files' grids, one per record, of which the first stands for them all. The value
        comes back as a plain Python number (never a numpy scalar) so it survives a YAML
        catalog round trip.
        """
        if name in ds.attrs:
            return ds.attrs[name]
        if name in ds.variables and set(ds[name].dims) <= record_dims:
            # ``.values``: a stacked scalar read from a store is a dask array here,
            # which has no ``.item()`` of its own
            return ds[name].isel({d: 0 for d in ds[name].dims}).values.item()
        return None

    hc, vt = _scalar("hc"), _scalar("Vtransform")
    if hc is not None:
        md["vertical"] = {
            "s_dim": "s_rho",
            "hc": float(hc),
            "Vtransform": int(vt) if vt is not None else 2,
        }
        for k in ("theta_s", "theta_b"):
            if (v := _scalar(k)) is not None:
                md["vertical"][k] = float(v)
    if "ocean_time" in ds.variables:
        t = ds["ocean_time"]
        # ocean_metrics.roms._decode_time decodes seconds, hours and days and raises on
        # anything else, so record the file's own unit here: a file in "days since ..."
        # is then decoded as days rather than silently as seconds. Units with no
        # "since" (some UCLA files) keep today's "seconds".
        um = re.match(r"^\s*(\w+)\s+since\s+", str(t.attrs.get("units", "")), re.I)
        md.update(
            time_coord="ocean_time",
            time_dim="time",
            time_units=um.group(1).lower() if um else "seconds",
            reference_date=time_epoch(t.attrs, {}) or "2000-01-01",
        )
    return md


def _domain_outline(lon, lat) -> list[list[float]] | None:
    """Return a YAML-plain ``domain_outline`` for 2-D ``lon``/``lat``, else ``None``.

    A 1-D (rectilinear) source gets nothing here — its ``geospatial_lon/lat_min/max``
    bbox already *is* its perimeter, so :func:`~ocean_metrics.comparison._domain_of`
    covers it without this key. Only a curvilinear grid's true, possibly rotated,
    boundary needs recording. Values are plain Python floats rounded to 3 decimals
    (~100 m — far finer than the boundary needs to be, and small in the catalog
    YAML), never a numpy scalar, since ``ruamel``/``pyyaml`` don't know how to dump
    one and intake's ``to_yaml_file`` would otherwise fail on exactly the metadata
    this adds.
    """
    import numpy as np

    from ocean_metrics.align import perimeter_of

    if lon is None or lat is None:
        return None
    lon, lat = np.asarray(lon), np.asarray(lat)
    if lon.ndim != 2 or lat.ndim != 2:
        return None
    ring = perimeter_of(lon, lat)
    if ring is None:
        return None
    return [[round(float(lo), 3), round(float(la), 3)] for lo, la in ring]


def _probe(
    ds,
    name_map: dict[str, str] | None,
    *,
    qc: dict[str, Any] | None = None,
    declared: dict[str, Any] | None = None,
    subject: str | None = None,
) -> dict[str, Any]:
    """Derive extents, axis mapping, variable mapping and featureType from a dataset.

    Works for a gridded ``xarray.Dataset`` or a tabular (point) ``pandas.DataFrame``
    alike — dispatching here rather than each reader/protocol needing its own
    metadata-deriving code, so an ERDDAP source, say, is probed the same way as a
    kerchunk one: by reading it and looking, not by a source-specific shortcut.

    ``qc`` (the builder's own ``qc=`` argument) only means anything for the tabular
    branch — see :func:`_probe_dataframe` — a gridded Dataset's QC flags are CF
    ``flag_values``/``flag_meanings`` attributes already, out of scope here (see
    the plan's "out of scope" list: ADCP/NetCDF flag handling is noted, not wired).

    ``declared`` is the metadata the caller handed :func:`add_source` (the probe never
    overrides it; see :func:`_attach`), consulted for what changes *how the data is
    read*: a declared ``time_zone`` / ``utc_offset_h`` puts the time coverage in UTC
    rather than in the source's own clock, and for a table the declared ``axes`` columns
    and ``time_columns`` decide which columns the extents come from. ``subject`` names
    the source in the warnings that raises. The vertical coordinate's own name and CF
    attributes are also read for what they say about the depth convention (``positive``,
    pressure in decibars) and recorded under ``depth_convention["inferred"]``, kept
    apart from anything the caller declares so a rebuild never overwrites a person's
    word. ROMS output is skipped for that: its ``s_rho`` is a stretched coordinate, not
    an observation's depth.

    ROMS output is also the one place a file's own ``standard_name`` does *not* win
    (see :data:`ocean_metrics.roms.GRID_VARIABLE_NAMES`): its grid variables are never
    recorded, and ``zeta`` is always recorded as ``sea_surface_height_above_geoid``,
    because :mod:`ocean_metrics.roms` finds them by those names and a rename away from
    them takes the depth coordinate and the land mask with it. And a ROMS store on
    ``eta_rho``/``xi_rho`` is ``featureType: grid`` whatever its size (see
    :func:`guess_feature_type`, which would take a one-cell file for a fixed point).
    """
    if hasattr(ds, "columns"):
        return _probe_dataframe(ds, qc=qc, declared=declared, subject=subject)
    import numpy as np

    md: dict[str, Any] = {}
    coords = {
        k: find_coord(ds, k) for k in ("longitude", "latitude", "time", "vertical")
    }

    # --- coordinate/axis mapping ---
    axes = {
        ax: coords[kind].name
        for ax, kind in (
            ("X", "longitude"),
            ("Y", "latitude"),
            ("T", "time"),
            ("Z", "vertical"),
        )
        if coords[kind] is not None
    }
    if axes:
        md["axes"] = axes

    # --- extents ---
    def _extent(kind):
        v = coords[kind]
        if v is None:
            return None
        arr = np.asarray(v)
        if not arr.size or not np.issubdtype(arr.dtype, np.number):
            return None
        return float(np.nanmin(arr)), float(np.nanmax(arr))

    if (lon := _extent("longitude")) is not None:
        md["geospatial_lon_min"], md["geospatial_lon_max"] = lon
        md["lon_convention"] = "0-360" if lon[1] > 180 else "-180-180"
    if (lat := _extent("latitude")) is not None:
        md["geospatial_lat_min"], md["geospatial_lat_max"] = lat
    lon_coord, lat_coord = coords["longitude"], coords["latitude"]
    if (outline := _domain_outline(lon_coord, lat_coord)) is not None:
        md["domain_outline"] = outline
    if (dep := _extent("vertical")) is not None:
        md["geospatial_vertical_min"], md["geospatial_vertical_max"] = dep

    if coords["time"] is not None:
        t = _decode_times(ds, coords["time"])
        if t is not None and t.size:
            if t.dtype.kind == "M" and time_zone.tzinfo_of(declared) is not None:
                # The file's clock readings are local time in the declared zone, and
                # coverage is stated in UTC (as it is read): shift before taking dates.
                t = time_zone.localize_naive_datetime64(
                    t, declared, subject=subject or "this source"
                )
            md["time_coverage_start"] = str(
                np.datetime_as_string(np.nanmin(t), unit="D")
            )
            md["time_coverage_end"] = str(np.datetime_as_string(np.nanmax(t), unit="D"))
    if "time_coverage_start" not in md:
        # No usable time axis -- but a product may still declare its coverage in
        # global attributes. MODIS L3-mapped files are the case in point: they carry
        # no time dimension at all, yet state time_coverage_start/end, so reading
        # only the axis left fourteen entries untimed for no reason.
        for key in ("time_coverage_start", "time_coverage_end"):
            value = ds.attrs.get(key)
            if value:
                md[key] = str(value)[:10]  # ISO date; the time of day adds nothing here

    # --- variable -> standard_name (declared attrs win, then name_map, then the
    # shared vocabulary for anything neither of those two covers) ---
    from ocean_metrics.roms import FREE_SURFACE_NAMES, GRID_VARIABLE_NAMES
    from ocean_metrics.vocabulary import is_known, resolve_name

    # Decided up front because ROMS output breaks the "declared attrs win" rule below:
    # the loader reads its grid (``h``, ``mask_rho``, ``angle``, ...) and free surface
    # by the model's own names, so a file's ``standard_name`` on one of them (``h``:
    # ``sea_floor_depth``, ``zeta``: ``sea_surface_elevation_anomaly``) must not become
    # a rename that hides it from the loader -- see ocean_metrics.roms.standardize.
    roms_md = _roms_metadata(ds)  # {} unless this is ROMS output
    is_roms = bool(roms_md)

    std: dict[str, str] = {}
    auxiliary: dict[str, str] = {}
    duplicates: dict[str, str] = {}
    claimed: set[str] = set()
    for var in ds.data_vars:
        varname = str(var)
        if is_roms and varname in GRID_VARIABLE_NAMES:
            continue  # kept under its own name, never mapped
        sn = (
            ds[var].attrs.get("standard_name")
            or (name_map.get(varname) if name_map else None)
            or (resolve_name(varname) if is_known(varname) else None)
        )
        if is_roms and varname == "zeta":
            sn = FREE_SURFACE_NAMES[-1]  # whatever the file or the table calls it
        if not sn:
            continue
        _base, _, modifier = str(sn).partition(" ")
        if modifier and modifier in _SN_MODIFIERS:
            auxiliary[varname] = str(sn)  # uncertainty/count/flag field
        elif sn in claimed:
            # Several variables can claim one standard_name (WOA's n_an
            # objectively-analyzed vs n_mn statistical mean). First wins; the rest are
            # recorded but not renamed, so the mapping stays one-to-one.
            duplicates[varname] = str(sn)
        else:
            std[varname] = str(sn)
            claimed.add(str(sn))
    if std:
        md["standard_names"] = std
        md["variables"] = sorted(set(std.values()))
    if auxiliary:
        md["auxiliary_variables"] = auxiliary
    if duplicates:
        md["duplicate_standard_names"] = duplicates

    ftype, source = guess_feature_type(ds)
    if is_roms and source == "inferred" and {"eta_rho", "xi_rho"} <= set(ds.dims):
        # ROMS output on its rho dimensions is a model grid whatever its size. The
        # generic guess counts a horizontal dim only when it is longer than one, so a
        # one-cell file (a point extraction) came out as a timeSeriesProfile/timeSeries/
        # profile/point and a one-cell-wide strip as a trajectory -- and everything
        # downstream is written for a grid. A featureType the file itself declares is
        # still believed, and the caller's own (add_source's) still wins in _attach.
        ftype = "grid"
    md["featureType"] = ftype
    md["featureType_source"] = source
    md.update(_resolution_metadata(ds, coords, ftype))
    md.update(roms_md)  # model-specific block when this is ROMS output
    if md.get("model") != "roms" and coords["vertical"] is not None:
        vertical = coords["vertical"]
        found = depth_convention.infer_from_coordinate(vertical.name, vertical.attrs)
        if found:
            reason = f"vertical coordinate {vertical.name!r}"
            md["depth_convention"] = {"inferred": {**found, "reason": reason}}
    if md.get("model") == "roms":
        # A classic ROMS file carries s_rho as a *valued* coordinate, so the generic
        # probe above takes it for "vertical" and records its sigma values
        # (-0.98..-0.017) as if they were metres. UCLA output has a bare s_rho dim
        # and records none; dropping these makes ROMS sources look the same whatever
        # the layout. ROMS depth comes from z_rho at read time, not from these keys.
        for k in (
            "geospatial_vertical_min",
            "geospatial_vertical_max",
            "vertical_resolution_min",
            "vertical_resolution_max",
        ):
            md.pop(k, None)

    if md.get("model") == "roms" and "variables" in md:
        # ocean_metrics.roms.standardize derives true eastward/northward velocity
        # from ROMS' grid-relative sea_water_x/y_velocity (rotated by the grid
        # angle) whenever a source has both -- advertise that here too, so
        # compare()'s catalog pre-filter (`_offers`) and om.find()/search() see a
        # ROMS source as offering geographic velocity without opening the file,
        # the same way they already do for temperature or salinity. One source of
        # truth (ocean_metrics.roms.derived_geographic_velocities) so this list
        # cannot drift from what standardize actually produces.
        from ocean_metrics.roms import derived_geographic_velocities

        derived = derived_geographic_velocities(md["variables"])
        if derived:
            md["variables"] = sorted(set(md["variables"]) | set(derived))

    return md


def _probe_dataframe(
    df,
    *,
    qc: dict[str, Any] | None = None,
    declared: dict[str, Any] | None = None,
    subject: str | None = None,
) -> dict[str, Any]:
    """Return the tabular counterpart of :func:`_probe` above.

    Same contract (axes, extents, standard_names, variables, featureType), derived
    by reading the actual data — no source-specific metadata endpoint, so any
    DataFrame-returning reader (ERDDAP or otherwise) is probed identically.

    Columns are read as ``"<name>"``, ``"<name> (<units>)"``, or ``"<name>[<units>]"``
    (the parenthesized form is ``intake_erddap``'s own convention; the bracketed one
    turns up on mooring CSVs that are not ERDDAP-sourced) — coordinate columns
    (time/lon/lat/depth) are recognized under any of those spellings, case-insensitive
    and by regex rather than an exact name, via :func:`ocean_metrics.tabular
    .coord_column`. A ``<name>_qc_agg``/``<name>_qc_tests`` QARTOD pair alongside a
    column, or any column whose name contains the word "flag", is recognized and
    excluded (it describes a variable rather than being one), the same
    modifier-exclusion :func:`_probe` applies to a Dataset's auxiliary fields.

    That column vocabulary lives in :mod:`ocean_metrics.tabular`, which is also what
    *reads* such a table into xarray — one spelling of the convention, so a catalog
    entry cannot describe a frame differently from how the pipeline later opens it.

    ``qc`` is the builder's own ``qc=`` argument (see :mod:`ocean_metrics.qc` — its
    module docstring is the fuller spec). It is resolved into a contract exactly
    once, here, via :func:`ocean_metrics.qc.resolve_contract`, *before* the axes/
    extents below are computed, for two reasons: the resolved ``flags`` mapping is
    what tells :func:`ocean_metrics.tabular.coord_column` which columns to refuse as
    axis candidates (a ``Pressure_flag`` column's own name still contains the word
    "pressure", and its 1-9 codes would otherwise become a nonsense vertical
    extent); and a declared ``fill_values`` is what a *working copy* of ``df`` gets
    masked with before any extent is read off it — needed even for a source with
    no flags at all (a mooring's 9999 sentinel poisoning both the geospatial extent
    *and*, unmasked, the trajectory-vs-timeSeries featureType guess below, via a
    lon/lat value that only ever differs because of the fill).

    ``declared`` is the metadata the caller handed :func:`add_source` (see
    :func:`_probe`), and it changes what is read, not just what is recorded. A declared
    ``axes`` column wins over the name-based pick for its axis -- a table with both a
    ``depth`` and a ``sensor_depth`` column gets its vertical extent from the one the
    caller named -- and ``time_columns`` makes the joined column the time axis (the
    table is joined here if the caller has not done so, see
    :func:`ocean_metrics.tabular.apply_table_options`). A declared ``time_zone`` /
    ``utc_offset_h`` puts the coverage dates in UTC instead of the source's own clock.
    The Z column's own name and units are read for a depth convention (``Pressure
    (dbar)`` is a pressure: decibars, measured below the free surface), recorded as
    ``md["depth_convention"] = {"inferred": {...}}`` -- the probe's finding, kept apart
    from any declaration (see :func:`ocean_metrics.depth_convention.merge_probed`).
    ``geospatial_vertical_min``/``_max`` stay the column's raw values: whoever reads
    them converts through the convention.
    """
    import numpy as np

    from ocean_metrics import qc as _qc
    from ocean_metrics.tabular import (
        FIXED_POSITION_TOLERANCE,
        apply_table_options,
        coord_column,
        decode_time_column,
        is_coordinate_column,
        is_qc_column,
        joined_time_column,
        numeric_in_range,
        split_units,
    )

    md: dict[str, Any] = {}
    declared = declared or {}
    subject = subject or declared.get("datasetID") or declared.get("title")
    subject = subject or "this source"
    df = apply_table_options(df, declared, subject=subject)  # no-op once joined

    contract = _qc.resolve_contract(qc, df)
    flag_cols: frozenset[str] = (
        frozenset(contract.get("flags") or {}) if contract is not None else frozenset()
    )

    # Which column each axis is read from: the one the caller declared, else (for time)
    # the joined time_columns column, else the one the column names give away. Picked
    # once, up front, so a declared column the table lacks is warned about once.
    declared_axes = declared.get("axes") or {}

    def _pick(axis: str) -> str | None:
        named = declared_axes.get(axis)
        if named is not None:
            if named in df.columns:
                return str(named)
            warnings.warn(
                f"{subject}: axes[{axis!r}] names column {named!r}, which the table "
                f"does not have (its columns: {[str(c) for c in df.columns]}); reading "
                f"the {axis} axis from the column names instead.",
                stacklevel=_stacklevel.find(),
            )
        if axis == "T" and (joined := joined_time_column(df, declared)) is not None:
            return joined
        return coord_column(df, axis, exclude=flag_cols)

    picks = {axis: _pick(axis) for axis in ("X", "Y", "T", "Z")}

    fill_values = (contract or {}).get("fill_values")
    work = df
    if fill_values:
        work = _qc.mask_fill_values(df, fill_values, time_col=picks["T"])

    axes: dict[str, str] = {}
    if lon_col := picks["X"]:
        # numeric_in_range drops out-of-range fill values (e.g. a "not reported" row
        # written as 9999 rather than left blank) the same way it already drops
        # non-numeric/NaN -- otherwise one such row reports 9999 as this source's
        # easternmost longitude. Read off `work`, so a declared fill_values sentinel
        # is already masked before the range check runs.
        lo = numeric_in_range(work[lon_col], "X").dropna()
        if not lo.empty:
            axes["X"] = lon_col
            md["geospatial_lon_min"], md["geospatial_lon_max"] = (
                float(lo.min()),
                float(lo.max()),
            )
            md["lon_convention"] = (
                "0-360" if md["geospatial_lon_max"] > 180 else "-180-180"
            )
    if lat_col := picks["Y"]:
        la = numeric_in_range(work[lat_col], "Y").dropna()
        if not la.empty:
            axes["Y"] = lat_col
            md["geospatial_lat_min"], md["geospatial_lat_max"] = (
                float(la.min()),
                float(la.max()),
            )
    if time_col := picks["T"]:
        # decode_time_column honors a CF "<n> since <date>" encoding stated in the
        # column's own name (e.g. "Time[days_since_1950-01-01T00:00:00Z]") -- plain
        # pd.to_datetime on the raw numbers instead reads them as nanoseconds since
        # the Unix epoch, landing every timestamp within a heartbeat of 1970-01-01. It
        # also reads naive stamps in the declared time zone, so the coverage dates
        # below are UTC dates.
        t = decode_time_column(
            work[time_col], time_col, declared, subject=subject
        ).dropna()
        if not t.empty:
            axes["T"] = time_col
            md["time_coverage_start"] = str(t.min().date())
            md["time_coverage_end"] = str(t.max().date())
    if depth_col := picks["Z"]:
        # Written for the catalog's own sake (search, map hover text -- see
        # plot/locations._format_depth) and as depth_of's rung-3 fallback for a
        # frame whose column depth_of's own (narrower, exact) alias list still
        # misses -- not consulted by coord_column/coord_axis_of again, so a
        # mismatch here can never desync axes from what to_dataset later excludes.
        finite = numeric_in_range(work[depth_col], "Z").dropna()
        if not finite.empty:
            axes["Z"] = depth_col
            md["geospatial_vertical_min"], md["geospatial_vertical_max"] = (
                float(finite.min()),
                float(finite.max()),
            )
            # What the column's own name and units say about the convention (a
            # pressure in dbar is measured below the free surface); nothing a table
            # column can say about its sign, so `positive` is left to the read.
            if found := depth_convention.infer_from_coordinate(depth_col):
                md["depth_convention"] = {
                    "inferred": {**found, "reason": f"Z column {depth_col!r}"}
                }
    if axes:
        md["axes"] = axes

    std: dict[str, str] = {}
    units: dict[str, str] = {}
    for col in df.columns:
        if is_qc_column(col) or str(col) in flag_cols:
            continue
        base, unit = split_units(col)
        if is_coordinate_column(col):
            continue
        std[col] = base
        if unit:
            units[col] = unit
    if std:
        md["standard_names"] = std
        md["units"] = units
        md["variables"] = sorted(set(std.values()))

    # featureType by which axes actually vary -- the tabular counterpart of
    # guess_feature_type's point-family branch. A gridded product never arrives as a
    # DataFrame (grids go through _probe as a Dataset), so the grid/2-D split it makes
    # on shared dimensions has no analogue here; only the point family applies. A fixed
    # position with time varying is the common ERDDAP-mooring case (timeSeries); a fixed
    # position with depth varying and no spread in time is a CTD-style cast (profile);
    # both varying at a fixed position is a timeSeriesProfile; positions that actually
    # vary make it a trajectory (a profiler among them, a trajectoryProfile). Override
    # via add_source's **metadata when this guess is wrong.
    def _spread(axis: str, *, numeric: bool = True) -> bool:
        col = axes.get(axis)
        if col is None:
            return False
        # Read off the fill-masked working copy, and via numeric_in_range/
        # decode_time_column rather than a bare pd.to_numeric/to_datetime: an axis that
        # is actually fixed but carries a stray fill-value row (a declared fill, or an
        # out-of-range sentinel numeric_in_range drops) would otherwise look like it
        # "varies", misclassifying a mooring as a trajectory.
        series = (
            numeric_in_range(work[col], axis)
            if numeric
            else decode_time_column(work[col], col, declared, subject=subject)
        )
        if axis in ("X", "Y"):
            # A position axis asks "does this station actually move", not "does it
            # carry more than one distinct value" -- ordinary GPS/re-anchoring noise
            # between visits (float precision alone can do it) would otherwise fail
            # a fixed station as a trajectory. Same tolerance tabular._scalar_position
            # uses at read time, so the probe's guess and the reader's own "fixed vs.
            # moving" call cannot disagree.
            finite = series.dropna().to_numpy()
            return finite.size > 0 and float(np.ptp(finite)) > FIXED_POSITION_TOLERANCE
        return series.nunique(dropna=True) > 1

    position_varies = _spread("X") or _spread("Y")
    has_z = _spread("Z")
    has_t = _spread("T", numeric=False)
    if position_varies:
        ftype = "trajectoryProfile" if has_z else "trajectory"
    elif has_t and has_z:
        ftype = "timeSeriesProfile"
    elif has_z:
        ftype = "profile"
    else:
        ftype = "timeSeries"
    md["featureType"] = ftype
    md["featureType_source"] = "inferred"

    if contract is not None:
        md["qc"] = contract
    return md


def _build_reader(reader, url, storage_options, reader_kwargs):
    """Instantiate a named/importable intake reader with its own keyword arguments."""
    if isinstance(reader, str):
        module, _, attr = reader.partition(":")
        reader = getattr(importlib.import_module(module), attr)
    kwargs = dict(reader_kwargs)
    if url is not None:
        kwargs.setdefault("url", str(url))
    if storage_options:
        kwargs.setdefault("storage_options", storage_options)
    return reader(**kwargs)


def _is_catalog(obj) -> bool:
    """Whether ``obj`` is an already-built intake catalog rather than a spec mapping.

    Checked structurally rather than by import, so any object presenting intake's
    catalog surface works. A ``Catalog`` is deliberately *not* a dict/Mapping and has
    no ``.items()``, so it can never be confused with the ``{name: spec}`` form.
    """
    return (
        not isinstance(obj, dict | list | tuple)
        and hasattr(obj, "__getitem__")
        and hasattr(obj, "aliases")
    )


# How probing rides out a flaky remote server. A probe opens each source once, and
# against a server like CalOOS's `sensors.erddap` that read fails now and then for
# reasons that clear on their own -- a 500, a read timeout, a dropped connection. So
# the probe re-attempts a failed read this many times, waiting PROBE_RETRY_BACKOFF
# seconds and doubling each attempt, before the failure counts. Set at module scope
# rather than as a per-call argument so `build_catalog(discovered, out, probe=True)`
# needs nothing extra; assign `om.build.PROBE_RETRIES = 0` to switch it off, or turn
# it up for an especially unreliable server. Retries only ever cost time on a read
# that was already failing, so a local build never pays for them.
PROBE_RETRIES = 3
PROBE_RETRY_BACKOFF = 1.0


def _read_reader(reader):
    """``reader.read()``, but a kerchunk reader is opened by :func:`open_reference`.

    The reader still says *what* to open (its data's url and storage_options, its
    kwargs); :func:`open_reference` decides *how*, so the probe and every later read
    of the entry get the one-layer open at the storage chunks. A reader whose url is a
    list (not a single reference) keeps the plain read.
    """
    kwargs = getattr(reader, "kwargs", None) or {}
    url = None
    if kwargs.get("engine") == "kerchunk":
        # A chained reader has no single data object, and intake raises ValueError (not
        # AttributeError) from the property; such a reader is not a kerchunk one.
        with contextlib.suppress(Exception):
            url = reader.data.url
    if isinstance(url, str):
        return open_reference(
            url,
            storage_options=reader.data.storage_options or None,
            **{k: v for k, v in kwargs.items() if k not in ("args", "engine")},
        )
    return reader.read()


def _read_with_retries(reader, name):
    """Call ``reader.read()``, re-attempting a transient failure a few times.

    A remote sweep against a flaky server — CalOOS's ``sensors.erddap`` is the case
    in point — fails a read now and then for reasons that clear on their own: a 500,
    a read timeout, a dropped connection. This re-attempts such a read with
    exponential backoff (:data:`PROBE_RETRIES` times, :data:`PROBE_RETRY_BACKOFF`
    seconds and doubling) before giving up, so one server hiccup does not cost a
    dataset that would have opened on the very next try.

    Only the *read* is retried, never the metadata derivation that follows it: a read
    failure is the network-shaped one worth re-attempting, whereas a probe failure is
    deterministic and would fail identically on every attempt. The counts are read
    from the module globals on each call, so setting ``PROBE_RETRIES = 0`` restores
    the plain single-attempt behaviour everywhere.
    """
    import time

    attempt = 0
    while True:
        try:
            return _read_reader(reader)
        except FileNotFoundError:
            # A missing path is a typo, not a server hiccup: it will be missing on
            # every retry, so fail fast rather than sleeping through backoff for it.
            raise
        except Exception as exc:
            if attempt >= PROBE_RETRIES:
                raise
            wait = PROBE_RETRY_BACKOFF * 2**attempt
            warnings.warn(
                f"read of {name!r} failed ({exc}); retrying in {wait:g}s "
                f"(attempt {attempt + 1} of {PROBE_RETRIES})",
                stacklevel=_stacklevel.find(),
            )
            time.sleep(wait)
            attempt += 1


def _merge_standard_names(
    probed: dict[str, Any], caller: dict[str, Any]
) -> dict[str, Any]:
    """Return ``caller`` with its ``standard_names`` merged over the probed map.

    ``caller`` is the metadata handed to :func:`add_source`; ``probed`` is what
    :func:`_probe` derived (``{}`` when probing was skipped or failed). What comes
    back is what :func:`_attach` applies on top of the probe: every other key of
    ``caller`` untouched -- the plain "caller beats derived" rule -- and, when
    ``caller`` names ``standard_names``, the merged map plus the ``variables`` and
    ``duplicate_standard_names`` entries that have to move with it.

    ``standard_names`` is the one key where overriding wholesale is the wrong rule. A
    product that mislabels a single variable needs *that entry* fixed, not the dozen
    correct ones beside it re-declared: the Holte & Talley Argo mixed-layer-depth
    climatology sets each variable's ``standard_name`` attribute to the variable's own
    name (``mld_dt_mean`` says ``"mld_dt_mean"``), attributes win in the probe, and
    the fix is the one line ``"standard_names": {"mld_dt_mean": <the CF name>}`` --
    which must leave ``lat -> latitude`` and the rest of the probed map standing.
    So the caller's map is an overlay:

    * The caller wins per raw variable.
    * A probed entry for a *different* variable that claims a name the caller has just
      given to another is dropped. Two raw variables on one standard name is exactly
      what the read-time rename cannot apply (:func:`ocean_metrics.sources.read` skips
      the second claim), and which of the two the caller means is not in doubt. The
      loser goes into ``duplicate_standard_names`` beside whatever the probe already
      recorded there, so the information is kept rather than silently lost -- and a
      variable the caller has now named explicitly is taken out of that record, since
      it no longer lost anything.
    * ``variables`` follows the merged map, unless the caller passed ``variables`` of
      their own, which is kept verbatim. It is adjusted from the *probed* list rather
      than rebuilt from the map's values, because the probe may have added names no
      map value carries (a ROMS source's derived geographic velocities): the names the
      probed map contributed and the merged map no longer holds come out, the
      caller's targets go in, and the list stays sorted.

    An empty or ``None`` ``standard_names`` overlays nothing, so the probed map
    survives as it was -- ``None`` is what an optional pass-through argument looks
    like, and neither one reads as "declare no names". With nothing probed the
    caller's map is the whole map, and ``variables`` is then just its targets.
    """
    if "standard_names" not in caller:
        return caller
    rest = {k: v for k, v in caller.items() if k != "standard_names"}
    overlay = dict(caller["standard_names"] or {})
    if not overlay:
        return rest

    base = dict(probed.get("standard_names") or {})
    taken = set(overlay.values())
    displaced = {
        raw: sn for raw, sn in base.items() if raw not in overlay and sn in taken
    }
    merged = {raw: sn for raw, sn in base.items() if raw not in displaced}
    merged.update(overlay)  # a probed key keeps its place; only its value changes
    out = {**rest, "standard_names": merged}

    # Written whenever the probe recorded duplicates or this merge displaced one -- an
    # empty result included, so a stale record the caller's own names have cleared does
    # not survive in the entry -- but never over a value the caller supplied.
    probed_duplicates = dict(probed.get("duplicate_standard_names") or {})
    if "duplicate_standard_names" not in rest and (probed_duplicates or displaced):
        out["duplicate_standard_names"] = {
            **{r: sn for r, sn in probed_duplicates.items() if r not in overlay},
            **displaced,
        }

    if "variables" not in rest:
        gone = set(base.values()) - set(merged.values())
        out["variables"] = sorted(
            (set(probed.get("variables") or []) - gone) | set(overlay.values())
        )
    return out


def _drop_absent_standard_names(
    name: str, metadata: dict[str, Any], data
) -> dict[str, Any]:
    """Drop, with a warning, each ``standard_names`` key naming nothing in ``data``.

    ``metadata`` is the caller's metadata as :func:`_attach` receives it, and ``data``
    is what the probe just read. The read-time renames
    (:func:`ocean_metrics.sources.read`, and :func:`ocean_metrics.roms.standardize` for
    ROMS output) only ever rename a name the data carries, so a key that names
    nothing -- a column the table lacks, a variable the file lacks -- could never take
    effect. Merged in anyway, it would put its target into ``variables``, advertising
    a variable ``read()`` never produces. Each such key warns once and is left out of
    the map that comes back; ``metadata`` itself is never modified, and is returned as
    the same object when there is nothing to drop.

    The likeliest cause is a table column named without its units suffix (``"TEMP"``
    for ``"TEMP (degree_Celsius)"``): a table's columns are matched exactly as they
    are spelled. The warning's "Did you mean" hint names the column whose name
    without its units is exactly the key first, before any close-spelling match, so
    a flag column like ``TEMP_QC`` cannot win it.
    A DataFrame's names are its columns and a Dataset's are its variables,
    coordinates included -- the same sets the read-time renames test a key against.
    Only ``standard_names`` is looked at; every other key passes through untouched.
    With nothing readable in ``data`` there is nothing to check against, so nothing
    is dropped.
    """
    is_frame = hasattr(data, "columns")
    present = {
        str(n) for n in (data.columns if is_frame else getattr(data, "variables", ()))
    }
    requested = dict(metadata.get("standard_names") or {})
    if not requested or not present:
        return metadata
    absent = [raw for raw in requested if str(raw) not in present]
    if not absent:
        return metadata

    from ocean_metrics.catalog import _did_you_mean
    from ocean_metrics.tabular import split_units

    kind = "column" if is_frame else "variable"
    options = sorted(present)
    for raw in absent:
        # A table key missing its units suffix is the likeliest slip, and edit distance
        # would rank the short flag column beside it first (TEMP_QC over "TEMP
        # (degree_Celsius)"), so a column that is the key once its units are stripped
        # is named before any close-spelling match gets a say.
        bare = (
            [c for c in options if split_units(c)[0].lower() == str(raw).lower()]
            if is_frame
            else []
        )
        hint = (
            f" Did you mean: {', '.join(bare)}?"
            if bare
            else _did_you_mean(str(raw), options)
        )
        warnings.warn(
            f"{name!r}: ignoring standard_names[{raw!r}] -- the data has no {kind} "
            f"named that, so read() could never rename it.{hint}",
            stacklevel=_stacklevel.find(),
        )
    kept = {raw: sn for raw, sn in requested.items() if str(raw) in present}
    return {**metadata, "standard_names": kept}


#: The two alternative ways of declaring what a naive timestamp means.
_TIME_ZONE_KEYS = frozenset({"time_zone", "utc_offset_h"})


class _DeclarationError(ValueError):
    """A declaration in the metadata a caller passed is invalid.

    A subclass of ``ValueError`` of its own so that :func:`add_sources` can let it
    through as itself: a bad ``time_zone`` is a mistake in the builder's call, not a
    source that failed to open, and wrapping it in the "failed adding ..."
    ``RuntimeError`` every other failure gets would hide what it is.
    """


def _canonical_declarations(name: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """Return ``metadata`` with its read-semantics declarations validated, canonical.

    Five declarations change how a source is *read* rather than describing it, and each
    has a vocabulary a catalog author can get wrong -- so each is checked once, here, at
    build time, and stored in its canonical form instead of being trusted at every read:

    * ``time_zone`` / ``utc_offset_h`` -- what a naive timestamp means
      (:func:`ocean_metrics.time_zone.canonicalize_time_zone`). The two are alternatives;
      only the canonical one is kept (``"america/anchorage"`` becomes
      ``"America/Anchorage"``).
    * ``time_columns`` / ``time_format`` -- a time split over several columns
      (:func:`ocean_metrics.tabular.canonicalize_time_options`).
    * ``depth_convention`` -- where depth is measured from and which way it counts
      (:func:`ocean_metrics.depth_convention.canonicalize`). Only what the caller
      declared lives here; the probe's own finding is merged in by :func:`_attach`.
    * ``axes`` -- must be a mapping of axis to column name; merged per axis, not
      replaced, by :func:`_attach`.
    * ``casts`` -- how a ``trajectoryProfile`` is cut into casts
      (:func:`ocean_metrics.casts.canonicalize`).

    Any problem is a :class:`_DeclarationError` (a ``ValueError``) naming the entry and
    quoting the helper's own message, which says what is allowed. ``None`` and blank
    values are not declarations. ``metadata`` itself is never modified.
    """
    from ocean_metrics import casts, tabular

    out = dict(metadata)
    try:
        # pop first: the zone keys are replaced by their canonical form (one of them).
        out.update(
            time_zone.canonicalize_time_zone(
                out.pop("time_zone", None), out.pop("utc_offset_h", None)
            )
        )
        out.update(
            tabular.canonicalize_time_options(
                out.pop("time_columns", None), out.pop("time_format", None)
            )
        )
        if "depth_convention" in out:
            canonical = depth_convention.canonicalize(out.pop("depth_convention"))
            if canonical is not None:
                out["depth_convention"] = canonical
        if "casts" in out:
            canonical = casts.canonicalize(out.pop("casts"))
            if canonical is not None:
                out["casts"] = canonical
        axes = out.get("axes")
        if axes is not None and not isinstance(axes, Mapping):
            raise ValueError(
                "axes: give a mapping of axis to column name, e.g. "
                f"{{'Z': 'sensor_depth'}}, got {axes!r}"
            )
    except ValueError as exc:
        raise _DeclarationError(f"{name!r}: {exc}") from exc
    return out


def _join_time_columns(name: str, data, metadata: dict[str, Any]):
    """Return a probed table with the entry's ``time_columns`` joined (see tabular).

    A declaration that does not describe the table (a column it lacks, a joined text no
    row parses) is the caller's mistake, so it surfaces as a :class:`_DeclarationError`
    -- unlike a probe failure, which only costs the entry its searchable extents.
    """
    if not metadata.get("time_columns"):
        return data
    from ocean_metrics.tabular import apply_table_options

    try:
        return apply_table_options(data, metadata, subject=name)
    except ValueError as exc:
        raise _DeclarationError(f"{name!r}: {exc}") from exc


def _merge_declarations(
    target: dict[str, Any],
    name: str,
    probed: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    """Apply the declarations whose merge with the probe is not "caller wins whole".

    ``target`` is the entry's metadata, to which the probe and the caller's metadata
    have already been applied key by key (the plain override); this puts right the keys
    where that is the wrong rule:

    * ``axes`` merge **per axis**. A caller who declares only ``{"Z": "sensor_depth"}``
      is naming one column, not asking the probe's time, longitude and latitude to be
      forgotten -- which replacing the whole mapping did.
    * ``depth_convention`` keeps the caller's fields at the top and the probe's finding
      under ``inferred`` (:func:`ocean_metrics.depth_convention.merge_probed`), so a
      rebuild re-probes without ever overwriting what a person wrote.
    * ``time_zone`` and ``utc_offset_h`` are alternatives: the one declared is stored
      and the other, if the entry carried one from earlier, is removed.
    """
    if "axes" in metadata:
        target["axes"] = {**(probed.get("axes") or {}), **(metadata["axes"] or {})}
    try:
        merged = depth_convention.merge_probed(
            probed.get("depth_convention"), metadata.get("depth_convention")
        )
    except ValueError as exc:  # e.g. a declared datum on what the probe found surface
        raise _DeclarationError(f"{name!r}: {exc}") from exc
    if merged is not None:
        target["depth_convention"] = merged
    for kept, dropped in (("time_zone", "utc_offset_h"), ("utc_offset_h", "time_zone")):
        if kept in metadata:
            target.pop(dropped, None)


def _attach(
    cat,
    name,
    reader,
    *,
    probe,
    name_map,
    metadata,
    qc: dict[str, Any] | None = None,
    resolve_qc=None,
):
    """Probe a reader, attach metadata, and put it in ``cat`` under ``name``.

    The step every source shares once its reader exists — whether that reader was
    built from a URL, named explicitly, or came from an already-built catalog.

    Two different failures hide inside "probing failed", and they deserve opposite
    treatment:

    * the source cannot be **read** — a typo'd path, a dead URL. The entry is
      unusable, so this propagates and the caller decides (``skip_errors``).
      Swallowing it would bank a dead entry whose failure surfaces much later, far
      from the typo that caused it. A *transient* read failure gets a few more
      chances first (see :func:`_read_with_retries`), since on a flaky remote server
      the read that raised here often succeeds moments later.
    * the source reads but cannot be **probed** — odd axes, no recognizable
      coordinates. "Could not derive metadata" is not "this entry is invalid": it
      still reads fine, it is only less searchable. That warns and keeps the entry.

    ``qc`` is threaded to :func:`_probe` (and, for a tabular source, resolved into
    the saved contract there) *separately* from ``metadata`` on purpose: the
    ``reader.metadata.update(metadata)`` call below runs after the probe result is
    already merged in, so a caller's own metadata ordinarily overrides anything
    derived — which is right for most keys, but wrong for ``qc``, where the
    *resolved* contract (built from the raw ``qc=`` spec plus the actual data) is
    what belongs in the saved entry, not the raw, unresolved spec clobbering it
    after the fact. Callers (:func:`add_source`/:func:`add_sources`/
    :func:`add_erddap_source`) keep ``qc`` out of ``metadata`` for exactly this
    reason.

    ``resolve_qc`` is for a builder whose ``qc`` spec depends on the data itself.
    :func:`add_erddap_source` fills in what the caller's ``qc`` leaves unsaid from the
    flag attributes ERDDAP declares for the flag columns the table actually carries,
    and which columns those are is only known once the table has been read. It is
    called with what the probe read and returns the spec :func:`_probe` gets in place
    of ``qc``, so one read serves both the lookup and the probe. A failure in it is a
    probe failure like any other: it warns, and the entry is kept.

    ``standard_names`` is a second special case, and the mirror image of ``qc``:
    where ``qc`` keeps the caller's raw value from clobbering the probe's resolved
    one, the caller's map is meant to win here -- but only for the variables it
    names. It is therefore *merged* over the probed map (see
    :func:`_merge_standard_names`) rather than replacing it, so a product whose own
    attributes mislabel one variable is fixed by naming just that variable: the rest
    of the probed map, and the ``variables`` list that follows it, come through
    intact instead of having to be re-declared. The probe's result is held on to here
    for that reason, rather than only pushed into the reader, so the merge has
    something to be a merge *of*; with probing skipped or failed it is empty and the
    caller's map stands alone. Every other key keeps the plain override.

    What the probe read is also what the caller's map is checked against: a key that
    names nothing in it is dropped with a warning before the merge (see
    :func:`_drop_absent_standard_names`). The read-time renames skip a key the data
    does not carry, so merging it anyway would only make ``variables`` advertise a
    name ``read()`` never produces. With probing skipped there is no data to check
    against, and the map is taken as given.

    A third group of keys describes how the source is *read*: ``time_zone`` /
    ``utc_offset_h``, ``time_columns`` / ``time_format``, ``depth_convention`` and
    ``axes`` (see :func:`add_source`). They are validated before anything is read, in
    :func:`_canonical_declarations`, and a bad one raises ``ValueError`` -- it is a
    mistake in the call, so it must not be mistaken for "could not derive metadata" and
    survive as a warning. ``time_columns`` is applied to the table the probe reads, so
    the probe sees the joined time column and not its pieces, and the declarations
    that need the probe's finding are merged in :func:`_merge_declarations`.
    """
    metadata = _canonical_declarations(name, metadata)
    probed: dict[str, Any] = {}
    if probe:
        # unreadable => unusable; let the caller decide, but retry a transient failure first
        data = _read_with_retries(reader, name)
        if hasattr(data, "columns"):
            data = _join_time_columns(name, data, metadata)
        try:
            if resolve_qc is not None:
                qc = resolve_qc(data)
            probed = _probe(data, name_map, qc=qc, declared=metadata, subject=name)
            reader.metadata.update(probed)
        except Exception as exc:
            warnings.warn(
                f"read {name!r} but could not derive metadata from it ({exc}); "
                "adding it anyway, though om.find() will not see its extents.",
                stacklevel=_stacklevel.find(),
            )
        metadata = _drop_absent_standard_names(name, metadata, data)
    reader.metadata.update(_merge_standard_names(probed, metadata))
    _merge_declarations(reader.metadata, name, probed, metadata)
    if "featureType" in metadata:
        # A caller-supplied featureType overrides the probe's guess (the update
        # above), but was never run through the same canonicalization the probe's
        # own declared-attribute path gets (see _canonical_feature_type) -- so
        # add_source(..., featureType="timeseriesprofile") would otherwise save
        # that exact casing rather than "timeSeriesProfile", and the entry would
        # keep featureType_source: "inferred" despite the caller having said so
        # explicitly. Both are fixed here, once, for every caller.
        reader.metadata["featureType"] = _canonical_feature_type(
            metadata["featureType"]
        )
        reader.metadata["featureType_source"] = "declared"
    ftype = reader.metadata.get("featureType")
    if reader.metadata.get("casts") and ftype and ftype != "trajectoryProfile":
        warnings.warn(
            f"{name!r}: casts= is ignored -- it cuts a trajectoryProfile into its "
            f"casts, and this entry is a {ftype}.",
            stacklevel=_stacklevel.find(),
        )
    # A ROMS entry with its grid still a separate file (not merged into the store by
    # make_kerchunk's grid= at build time) never sees lon_rho/lat_rho in the probed
    # `data` above — self_contained_grid was already False by then, so :func:`_probe`
    # could derive neither the geospatial extent nor an outline. Now that the caller's
    # `grid=` path has landed in metadata, the grid file itself can supply the shape
    # the model output alone could not — the same file
    # :func:`ocean_metrics.roms.standardize` opens at read time, just read here for its
    # lon_rho/lat_rho rather than its data.
    if (
        reader.metadata.get("model") == "roms"
        and not reader.metadata.get("self_contained_grid")
        and reader.metadata.get("grid")
        and "domain_outline" not in reader.metadata
    ):
        try:
            from ocean_metrics.roms import _open_grid

            grid = _open_grid(reader.metadata)
            outline = _domain_outline(grid["lon_rho"], grid["lat_rho"])
        except Exception as exc:
            warnings.warn(
                f"{name!r} declares a separate ROMS grid file but it could not be "
                f"read for a domain outline ({exc}); comparisons will fall back to "
                "the bounding box.",
                stacklevel=_stacklevel.find(),
            )
        else:
            if outline is not None:
                reader.metadata["domain_outline"] = outline
    cat[name] = reader
    cat.aliases[name] = name  # otherwise list(cat) is empty
    return reader


def add_source(
    cat,
    name: str,
    url: str | Path | Sequence[str | Path] | None = None,
    *,
    reader: Any = None,
    name_map: dict[str, str] | None = ROMS_STANDARD_NAMES,
    probe: bool = True,
    storage_options: dict[str, Any] | None = None,
    reader_kwargs: dict[str, Any] | None = None,
    qc: dict[str, Any] | None = None,
    **metadata: Any,
):
    """Add a source to ``cat``, deriving metadata by querying the data.

    Parameters
    ----------
    cat, name
        Catalog and the entry name (``om.read(name)``).
    url
        A kerchunk reference (``.parquet``/``.json``), an OPeNDAP URL, or a NetCDF
        path — anything :func:`_reader_for` can pick a reader for — or a *list* of
        NetCDF files, opened together as one source (pair it with
        ``reader_kwargs={"combine": "nested", "concat_dim": "time", ...}`` -- a
        climatology's twelve monthly files, say). Omit it when passing ``reader``.
    reader
        An intake v2 reader class, or its ``"module:Class"`` import path, for a
        source no URL convention describes: a remote tarball
        (``"ocean_metrics.readers:PoochTarNetCDF"``) or an ERDDAP table
        (``"intake_erddap.erddap:TableDAPReader"``). ``reader_kwargs`` is passed to
        it verbatim, so the reader's own arguments — ``member_glob``,
        ``dataset_id``, ``server`` — go there. Every source type then reaches a
        catalog through this one function, rather than each needing its own.
    name_map
        Fallback variable→standard_name map for data lacking ``standard_name`` attrs;
        defaults to :data:`ROMS_STANDARD_NAMES`. Checked after attrs and before the
        shared :mod:`ocean_metrics.vocabulary` (which most datasets need no map for at
        all -- this one exists for the few ROMS/MARBL names too short/generic to be
        global vocabulary aliases: ``zeta``, ``u``, ``v``, ``hbls``, ``FG_CO2``).
        Pass ``None`` to skip straight to the vocabulary, not to attrs-only. A
        variable whose own ``standard_name`` *attribute* is wrong is not this map's
        to fix, since attrs win over it -- name it in the ``standard_names`` metadata
        below instead.
    probe
        Open the source once to derive extents/axes/variables/featureType. Opening is
        cheap locally; for remote sources it costs one round-trip per entry at build
        time (never at read time). Set ``False`` to skip it — worth doing when the
        source is large and a cache would download the whole file just to look. A
        probe read that fails transiently is re-attempted first (see
        :data:`PROBE_RETRIES`), so a flaky remote server does not cost the entry.
        ``qc`` is only resolvable when ``probe=True`` (it needs the actual data to
        detect/pair flag columns against), so it is a no-op when probing is skipped.
    storage_options
        fsspec options, e.g. ``{"simplecache": {"cache_storage": "./cache"}}`` paired
        with a ``simplecache::https://...`` URL.
    reader_kwargs
        Passed to ``reader`` verbatim; see ``reader`` above.
    qc
        Provider QC flags for a tabular (point) source — see :mod:`ocean_metrics.qc`,
        whose module docstring is the fuller spec. ``None`` (the default) still
        runs flag *detection*; only scheme resolution needs anything declared here,
        and even that can auto-adopt under the consensus rule. Kept as its own
        parameter rather than folded into ``**metadata`` so the *resolved* contract
        :func:`_probe` derives from it is what gets saved, not the raw spec
        clobbering that resolution afterward — see :func:`_attach`.
    **metadata
        Extra metadata; caller values override derived ones -- except
        ``standard_names``, which merges over the probed map instead of replacing it.
        The caller wins per raw variable, the rest of the probed map stays, and
        ``variables`` follows the result (a ``variables`` passed here is kept
        verbatim). That makes it the way to correct a product whose own attributes
        mislabel a variable -- the Holte & Talley mixed-layer-depth climatology sets
        each variable's ``standard_name`` attribute to the variable's own name, and
        attributes win in the probe::

            add_source(
                cat, "holte_talley_mld_clim", url, name_map=None,
                standard_names={
                    "mld_dt_mean": "ocean_mixed_layer_thickness_defined_by_sigma_theta"
                },
            )

        A probed variable that claims a name the caller has just given to another is
        dropped from the map and noted under ``duplicate_standard_names``. At read
        time (:func:`ocean_metrics.sources.read`) each variable the map renames also has
        the catalog's name stamped onto its own ``standard_name`` attribute,
        overwriting the bogus one. A key naming nothing in the data, as the probe
        reads it, is ignored with a warning (for a table the keys are its column
        names, units suffix included: ``"TEMP (degree_Celsius)"``, not ``"TEMP"``).
        See :func:`_merge_standard_names` for the full rules.

        Five more keys say how the source is **read** rather than what it is. Each is
        validated here -- a bad value raises ``ValueError``, it is never a warning --
        and saved in canonical form. They belong to the *entry*, not the catalog: one
        catalog may mix conventions, source by source.

        ``depth_convention``
            Where an observed depth is measured from, and which way it counts. Either a
            shorthand origin or a mapping of ``origin`` (``"surface"``: below the moving
            free surface, as a CTD cast or a pressure sensor measures it; ``"fixed"``: a
            position fixed in space), ``positive`` (``"up"``/``"down"``: the sign of the
            stored values), ``units`` (``"m"``/``"dbar"``), ``datum_z_m`` (``fixed``
            only: the height of the observation's datum in the model's z, default 0) and
            ``support`` (``"point"``, or the model's ``"surface"``/``"bottom"`` cell),
            plus per-variable overrides under ``variables``. What nobody declares falls
            back to what the probe read off the vertical coordinate (kept apart under
            ``inferred``, so a rebuild never overwrites a person's word), then to
            ``surface`` for a profile or a pressure and ``fixed`` for the rest. At read
            time every depth becomes metres positive down below that origin::

                add_source(
                    cat, "ctd_casts", url,
                    depth_convention={"origin": "surface", "positive": "up"},
                )

        ``time_zone`` / ``utc_offset_h``
            What a **naive** timestamp -- one with no ``Z`` or offset of its own --
            means; it is read as UTC if nothing is declared, and a timestamp that
            carries an offset is never shifted. The two are alternatives (giving both is
            an error). ``time_zone`` is an IANA name and follows daylight saving;
            ``utc_offset_h`` is a fixed offset, **local clock minus UTC** (ISO 8601:
            ``-8`` for Alaska daylight time, ``-9`` for Alaska standard time, ``5.5``
            for India), for a logger that keeps local standard time all year. UTC is the
            stamp minus the offset, so ``12:00`` at ``-8`` is ``20:00`` UTC::

                add_source(cat, "mooring_a", url_a, time_zone="America/Anchorage")
                add_source(cat, "mooring_b", url_b, utc_offset_h=-9)

        ``time_columns`` / ``time_format``
            A table whose time is split over columns: the named columns (two or more)
            are joined with a space into one time column, which becomes the time axis.
            ``time_format`` is the ``strptime`` format of the joined text, for when it
            cannot be guessed::

                add_source(
                    cat, "logger", url,
                    time_columns=["Date", "Time"], time_format="%d/%m/%Y %H:%M",
                )

        ``axes``
            Which column is each axis (``"T"``, ``"X"``, ``"Y"``, ``"Z"``), where the
            names the probe guessed are wrong. Merged **per axis** with the probed ones
            (the caller wins for the axes it names; the rest stay), and a declared ``Z``
            is the instrument depth wherever the table has other depth-like columns::

                add_source(cat, "pier_sonde", url, axes={"Z": "sensor_depth"})

        ``casts``
            How a ``trajectoryProfile`` is cut into casts, each a source of its own
            (``"<entry>[<cast id>]"``, see :mod:`ocean_metrics.casts`): ``id`` (the column
            or variable naming them), else ``gap`` and ``distance_m`` (where to split),
            and ``position`` (``"median"``, ``"first"`` or ``"mean"``). Declaring it
            (any key) is what splits a table: without it, or a netCDF ``profile_id``,
            a ``trajectoryProfile`` is compared as one moving platform. Ignored, with
            a warning, on any other featureType.
    """
    if reader is None:
        if url is None:
            raise TypeError("add_source needs either a url or a reader")
        reader = _reader_for(
            [str(u) for u in url] if isinstance(url, (list, tuple)) else str(url),
            storage_options=storage_options,
            **(reader_kwargs or {}),
        )
    else:
        reader = _build_reader(reader, url, storage_options, reader_kwargs or {})
    return _attach(
        cat, name, reader, probe=probe, name_map=name_map, metadata=metadata, qc=qc
    )


def add_sources(
    cat,
    sources: dict[str, Any] | list[tuple[str, Any]],
    *,
    skip_errors: bool = False,
    **shared: Any,
) -> dict[str, Any]:
    """Add many sources to ``cat`` with one set of shared options.

    ``sources`` maps entry name -> URL, or entry name -> a dict of per-source
    keyword arguments containing ``url``. Anything in ``**shared`` applies to every
    entry, with a per-source dict overriding it — so the common case (one
    ``storage_options`` for a whole catalog) is stated once::

        add_sources(
            cat,
            {
                "MODIS Aqua January Monthly Climatology": jan_url,
                "MODIS Aqua February Monthly Climatology": feb_url,
                # a dict adds per-source keys on top of the shared ones
                "MODIS Aqua Daily Chlorophyll 2012-01-01": {
                    "url": day_url,
                    "time_coverage_start": "2012-01-01",
                },
            },
            storage_options={"simplecache": {"same_names": True}},
        )

    Keep ``probe=True`` (the default) unless a source is genuinely too large to open
    once at build time: probing is what fills in the extents, variables and
    featureType that make an entry findable by :func:`ocean_metrics.find`, and an
    unprobed entry is nearly opaque to search.

    ``skip_errors=True`` warns and carries on past an entry that fails to open,
    which matters when the list is long and remote: one flaky OPeNDAP URL should
    not discard a build that has already opened twenty others. It is off by default
    so a silently short catalog is never the quiet outcome.

    A *transient* probe read is re-attempted before it counts as a failure (see
    :data:`PROBE_RETRIES`) — the complement to ``skip_errors``, which decides what to
    do once every retry is spent. On a flaky server the two go together: retry the
    reads that will recover, skip the few that genuinely will not.

    ``qc=`` (see :func:`add_source`/:mod:`ocean_metrics.qc`) works in ``**shared`` the
    same as any other option -- one shared ``qc={"scheme": "woce_bottle"}`` for a
    catalog whose entries all use the same flag convention, overridden per source
    by putting ``qc`` in that source's own spec dict.

    Extra metadata -- any other keyword, in ``**shared`` or in a source's own spec
    dict (see :func:`add_source`'s ``**metadata``) -- is applied over what the probe
    derived, caller values overriding derived ones. The exception is
    ``standard_names``, which *merges* over the probed map: the caller wins per raw
    variable and the rest of the probed map stays, with ``variables`` following the
    result (:func:`_merge_standard_names` has the full rules). That is what lets one
    line correct a single mislabelled variable without re-declaring the others::

        SIGMA_THETA = "ocean_mixed_layer_thickness_defined_by_sigma_theta"
        add_sources(
            cat,
            {
                "holte_talley_mld_clim": {
                    "url": url,
                    "standard_names": {"mld_dt_mean": SIGMA_THETA},
                },
            },
            name_map=None,
        )

    A per-source ``standard_names`` replaces a shared one before that merge happens,
    exactly as any other per-source key replaces its shared value: the two are not
    combined with each other, only each with the probe.

    The keys that say how a source is *read* -- ``time_zone``/``utc_offset_h``,
    ``depth_convention``, ``time_columns``/``time_format``, ``axes``, ``casts`` (see
    :func:`add_source`) -- work the same way, which is what lets one catalog mix
    conventions entry by entry: a shared value is the default and a source's own dict
    overrides it. A bad value raises ``ValueError``: a shared one before anything is
    opened, a per-source one for that entry (``skip_errors=True`` skips such an entry
    with a warning, like any other that fails)::

        add_sources(
            cat,
            {
                "visit_2023": {"url": url_a, "utc_offset_h": -8},
                "visit_2024": {"url": url_b, "time_zone": "America/Anchorage"},
                "visit_2025": url_c,  # declares nothing: naive times are UTC
            },
        )

    Returns ``{name: reader}`` for the entries actually added.
    """
    # An already-built catalog carries readers, so there is nothing to construct --
    # only the shared probe/attach step. This is what makes
    # `build_catalog(ERDDAPCatalogReader(...).read(), out)` work.
    # A shared declaration that is wrong is wrong for every entry: say so now, before
    # any (possibly slow) read, rather than once per entry as each one is skipped.
    _canonical_declarations("the shared options", shared)

    from_catalog = _is_catalog(sources)
    if from_catalog:
        names = list(sources) or list(getattr(sources, "entries", {}))
        items = [(name, sources[name]) for name in names]
    elif isinstance(sources, dict):
        items = list(sources.items())
    else:
        items = list(sources)

    added: dict[str, Any] = {}
    for name, spec in items:
        opts = {**shared, **spec} if isinstance(spec, dict) else {**shared}
        if isinstance(spec, dict) and spec.keys() & _TIME_ZONE_KEYS:
            # time_zone and utc_offset_h are alternatives, so a source that says
            # anything about its zone replaces the shared declaration outright: a
            # per-source utc_offset_h must not meet a shared time_zone (and fail as
            # "both given"), and an explicit ``time_zone=None`` clears the shared one.
            for key in _TIME_ZONE_KEYS - spec.keys():
                opts.pop(key, None)
        url = (
            None
            if from_catalog
            else (spec.get("url") if isinstance(spec, dict) else spec)
        )
        opts.pop("url", None)
        try:
            if from_catalog:
                added[name] = _attach(
                    cat,
                    name,
                    spec,
                    probe=opts.get("probe", True),
                    name_map=opts.get("name_map"),
                    qc=opts.get("qc"),
                    metadata={
                        k: v
                        for k, v in opts.items()
                        if k
                        not in (
                            "probe",
                            "name_map",
                            "storage_options",
                            "reader_kwargs",
                            "qc",
                        )
                    },
                )
            else:
                added[name] = add_source(cat, name, url, **opts)
        except Exception as exc:
            if not skip_errors:
                if isinstance(exc, _DeclarationError):
                    raise  # a mistake in the call, not a source that failed to open
                raise RuntimeError(f"failed adding {name!r} ({url}): {exc}") from exc
            warnings.warn(f"skipping {name!r} ({url}): {exc}", stacklevel=2)
    return added


#: The four boundaries of a ROMS grid, with the rho-grid dimension that runs *along*
#: each, the one it is fixed on, and the index of the grid row/column it sits on.
_BOUNDARY_SIDES = {
    "south": ("xi_rho", "eta_rho", 0),
    "north": ("xi_rho", "eta_rho", -1),
    "west": ("eta_rho", "xi_rho", 0),
    "east": ("eta_rho", "xi_rho", -1),
}

#: Velocity names left out of a boundary entry: grid-relative components on staggered
#: u/v points. ``u_north`` is on ``xi_u`` and ``v_north`` on ``xi_rho`` with a cross-
#: boundary half-cell offset, and neither is rotated to east/north, so they cannot sit
#: on the rho grid row the entry carries without being wrong by up to half a cell.
_BOUNDARY_VELOCITIES = ("u", "v", "ubar", "vbar")

#: The grid variables a roms-tools forcing entry takes from the grid file (if present).
_FORCING_GRID_VARIABLES = (
    "lon_rho",
    "lat_rho",
    "h",
    "mask_rho",
    "angle",
    "pm",
    "pn",
    "sigma_r",
    "Cs_r",
    "sigma_w",
    "Cs_w",
)


def _forcing_grid(
    grid,
    vertical: dict[str, Any] | None,
    *,
    file_attrs: Mapping[str, Any] | None = None,
    file_has_cs: bool = False,
) -> tuple[list[str], dict]:
    """Check a roms-tools grid file and return its variables to merge and ``vertical``.

    ``vertical`` is what :mod:`ocean_metrics.roms` needs for depth: ``hc`` (and
    ``theta_s``/``theta_b``) from the grid's global attributes, the roms-tools
    ``Vtransform`` of 2 unless the file or the caller says otherwise.

    ``file_attrs`` are the global attributes of the data file itself, for a file that
    states part of the vertical grid (an initial-conditions file has ``theta_s`` and
    ``theta_b``, and sometimes ``hc``): they win over the grid file's, and the
    caller's ``vertical`` wins over both. ``file_has_cs`` says the data file carries
    its own ``Cs_r``, so the grid file need not (see :func:`add_initial_conditions`).
    """
    import xarray as xr

    with xr.open_dataset(str(grid), decode_times=False) as g:
        names = [v for v in _FORCING_GRID_VARIABLES if v in g.variables]
        missing = {"lon_rho", "lat_rho", "h"} - set(names)
        if not file_has_cs and "Cs_r" not in names:
            missing.add("Cs_r")
        if "sigma_r" not in names and "s_rho" not in g.variables:
            missing.add("sigma_r")
        if missing:
            raise ValueError(
                f"{grid} is not a roms-tools grid file: it has no {sorted(missing)}."
            )
        attrs = dict(g.attrs)
    vert: dict[str, Any] = {"s_dim": "s_rho"}
    for key in ("hc", "theta_s", "theta_b"):
        for source in (attrs, file_attrs or {}):
            if key in source:
                vert[key] = float(source[key])
    vtransform = (file_attrs or {}).get("Vtransform", attrs.get("Vtransform", 2))
    vert["Vtransform"] = int(vtransform)
    vert.update(vertical or {})
    if "hc" not in vert:
        raise ValueError(
            f"No 'hc' (the s-coordinate's critical depth) in {grid}"
            + (" or in the data file" if file_attrs is not None else "")
            + "; pass vertical={'hc': ...} (and Vtransform), or hc: on a "
            "refresh.forcing entry."
        )
    return names, vert


def _forcing_reader(files, concat_dim: str, ref: Path | None = None):
    """Build an intake reader for a roms-tools file, or a list joined on ``concat_dim``.

    A list is opened together (``xarray.open_mfdataset``) and concatenated along the
    time dimension only; the grid-less file carries nothing else that varies, so
    variables without it are taken from the first file.

    With ``ref`` (a kerchunk reference :func:`_forcing_reference` built over ``files``)
    the reader opens that instead and no forcing file is touched: the reference is
    already the joined record. It is opened the way :func:`open_reference` opens a model
    reference (one dask layer at the storage chunks, the files' protocol named rather
    than guessed), which a reader inside a chain cannot get from :func:`open_reference`
    itself.
    """
    if ref is not None:
        protocol = _reference_protocol(ref)
        return _reader_for(
            str(ref),
            storage_options={"remote_protocol": protocol} if protocol else None,
            open_dataset_options={"chunks": None},
        )
    if isinstance(files, (str, Path)):
        return _reader_for(str(files))
    paths = [str(f) for f in files]
    if len(paths) == 1:
        return _reader_for(paths[0])
    return _reader_for(
        paths,
        combine="nested",
        concat_dim=concat_dim,
        data_vars="minimal",
        coords="minimal",
        compat="override",
    )


#: What a forcing time axis must have, said once for the layout and the time metadata.
_FORCING_NO_MONTH = (
    "climatology=True needs the file's 'month' variable (roms-tools writes "
    "one, 1 to 12, on every climatology file); this one has none."
)


def _forcing_check_time(ds, time_name: str, climatology: bool) -> None:
    """Raise ``ValueError`` unless ``ds`` has the variable that carries its time axis.

    ``month`` for a climatology, else ``time_name``.
    """
    if climatology:
        if "month" not in ds.variables:
            raise ValueError(_FORCING_NO_MONTH)
    elif time_name not in ds.variables:
        raise ValueError(
            f"No time coordinate {time_name!r} in the file (it has "
            f"{sorted(map(str, ds.variables))[:12]}); pass time_coord=."
        )


def _forcing_time_layout(
    ds, time_name: str, climatology: bool
) -> tuple[str, tuple[str, ...]]:
    """Return ``(time dimension, variables a reference must load)`` for a forcing file.

    The time *variable* and the dimension it lives on need not share a name: a
    roms-tools CO2 file has ``xco2_time`` on the dimension ``time``, and a climatology
    may have no time variable at all, only ``month`` (a plain data variable, not a
    coordinate). So the dimension is read off the variable -- ``month`` for a
    climatology, else ``time_name`` -- and the variables a kerchunk reference has to
    load (it concatenates on their values) are that one, plus ``month`` when the file
    has it.
    """
    _forcing_check_time(ds, time_name, climatology)
    first, other = ("month", time_name) if climatology else (time_name, "month")
    dim = str(ds[first].dims[0])
    loadable = tuple(
        n
        for n in dict.fromkeys((first, other))
        if n in ds.variables and ds[n].dims == (dim,)
    )
    return dim, loadable


_FORCING_REMOTE = (
    "ref= needs local forcing files, got {f}: a reference's freshness is "
    "judged from each file's size and modification time."
)


def _file_stamps(files, *, what: str = "") -> list[dict[str, Any]]:
    """Each file's resolved path, size and mtime, in the order given.

    What a reference built over ``files`` was true of: a file that is touched or
    replaced no longer matches, and neither does a different set. The order is kept
    because the files are concatenated in it.

    ``what`` is the error text for a remote file, with ``{f}`` standing for it; the
    default says freshness is judged from size and modification time, so the files
    must be local.
    """
    what = what or (
        "freshness is judged from each file's size and modification time, so the "
        "files must be local; got {f}"
    )
    stamps = []
    for f in files:
        if _is_remote(f):
            raise ValueError(what.format(f=f))
        path = Path(f).expanduser().resolve()
        st = path.stat()
        stamps.append(
            {"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
        )
    return stamps


def _read_sidecar(
    target: Path, also_needs: Sequence[Path] = ()
) -> dict[str, Any] | None:
    """Return what ``<target>.sources.json`` records, or ``None`` if none is usable.

    ``None`` too when ``target`` or any path in ``also_needs`` is missing: a sidecar
    without what it describes vouches for nothing.
    """
    import json

    side = Path(str(target) + ".sources.json")
    if not (target.exists() and all(Path(p).exists() for p in also_needs)):
        return None
    if not side.is_file():
        return None
    try:
        state = json.loads(side.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return state if isinstance(state, dict) else None


def _forcing_layout(
    first, files, ref: Path | None, time_name: str, climatology: bool
) -> tuple[str, tuple[str, ...]]:
    """:func:`_forcing_time_layout` of a forcing set, without opening a file if it can.

    A fresh reference's sidecar already says the time dimension and what was loaded, so
    a set whose reference is up to date is never opened. Otherwise ``first`` is, once.
    """
    if ref is not None:
        state = _read_sidecar(_local_path(ref))
        if state is not None and state.get("files") == _file_stamps(
            files, what=_FORCING_REMOTE
        ):
            loadable = tuple(state.get("loadable_variables") or ())
            if ("month" if climatology else time_name) in loadable:
                return str(state["concat_dim"]), loadable
    import xarray as xr

    with xr.open_dataset(str(first), decode_times=False) as ds:
        return _forcing_time_layout(ds, time_name, climatology)


def _forcing_check_subchunk(subchunk, ref) -> None:
    """Raise ``ValueError`` for a ``subchunk`` given without the ``ref`` it shapes."""
    if subchunk and ref is None:
        raise ValueError(
            "subchunk= shapes the kerchunk reference, so it needs ref= (without one "
            "the files are opened as they are)."
        )


def _forcing_reference(
    files,
    ref: str | Path,
    *,
    concat_dim: str,
    loadable_variables: Sequence[str],
    keep: str = "last",
    subchunk: dict[str, int] | None = None,
) -> Path:
    """Return ``ref``, a kerchunk reference over ``files``, building it only if stale.

    A 37 GB-per-file hourly forcing set takes minutes to open with ``open_mfdataset``
    on every read; a reference makes later opens take seconds. Next to it,
    ``<ref>.sources.json`` records what it was built from: every file's resolved path,
    size and mtime (in the order given), and the arguments that shaped it
    (``concat_dim``, ``loadable_variables``, ``keep``, and ``subchunk`` when given). The
    reference is reused when the sidecar matches the call exactly; a touched or added
    file, or any other difference, rebuilds it. The stale sidecar is removed *before*
    the rebuild and the new one written (temp file, ``os.replace``) only *after* it
    succeeds, so a crash never leaves a sidecar vouching for a broken reference. A file
    that looks unfinished (:func:`_partition_unfinished`) raises rather than being left
    out, so the sidecar always describes every file the reference holds.

    ``subchunk`` (``{dim: chunk length}``, passed to :func:`make_kerchunk`) splits each
    file's stored chunks, e.g. ``{"bry_time": 1}``. Files whose time chunks differ in
    length (monthly files of 28 to 31 steps, one chunk each) cannot be concatenated
    otherwise, and the build then raises ``ValueError`` saying so and naming the fix.
    It works only for uncompressed files (netCDF-3, or netCDF-4 without compression).

    The grid is not merged here (the reader chain merges it), and nothing else is
    changed from :func:`make_kerchunk`'s defaults. Two entries over the same files may
    share one ``ref``: the second finds it fresh. Concurrent builds of the same ``ref``
    from different processes are not guarded against.
    """
    import json

    ref = _local_path(ref)
    stamps = _file_stamps(files, what=_FORCING_REMOTE)
    want = {
        "files": stamps,
        "concat_dim": concat_dim,
        "loadable_variables": list(loadable_variables),
        "keep": keep,
        # recorded only when given, so a reference built without it stays fresh
        **({"subchunk": dict(subchunk)} if subchunk else {}),
    }
    if _read_sidecar(ref) == want:
        return ref
    side = Path(str(ref) + ".sources.json")
    side.unlink(missing_ok=True)
    # make_kerchunk leaves out a file that looks unfinished and builds from the rest,
    # which is right for a live run's output but not here: the sidecar would vouch
    # for every file and the gap would never be rebuilt. Forcing is written once, so
    # such a file is an error (truncated, or still open in this process).
    _, unfinished = _partition_unfinished(
        [Path(s["path"]) for s in stamps], min_age=0.0
    )
    if unfinished:
        raise ValueError(
            f"cannot build the reference {ref}: "
            + "; ".join(f"{p} ({why})" for p, why in unfinished.items())
        )
    try:
        make_kerchunk(
            [s["path"] for s in stamps],
            ref,
            concat_dim=concat_dim,
            loadable_variables=tuple(loadable_variables),
            keep=keep,
            **({"subchunk": dict(subchunk)} if subchunk else {}),
        )
    except ValueError as exc:
        if subchunk or "inconsistent chunk shapes" not in str(exc):
            raise
        raise ValueError(
            f"{exc}\nThe files' time chunks differ in length (monthly files of "
            "different numbers of steps). Give the entry "
            f"subchunk: {{{concat_dim}: 1}} to split them into equal chunks; this "
            "works for uncompressed (netCDF-3) files."
        ) from exc
    tmp = side.with_name(side.name + ".tmp")
    tmp.write_text(json.dumps(want, indent=1), encoding="utf-8")
    os.replace(tmp, side)
    return ref


def _forcing_time(
    ds,
    time_name: str,
    climatology: bool,
    metadata: dict[str, Any],
    source: Any = None,
):
    """Return the time ``metadata`` of a roms-tools forcing entry.

    ``source`` is the file ``ds`` was read from, named in the error for a time unit
    this package cannot decode.
    """
    from ocean_metrics.roms import TIME_UNIT_SECONDS, time_epoch, time_unit_seconds

    _forcing_check_time(ds, time_name, climatology)
    if climatology:
        return {"climatology": True, "climatology_period": "monthly"}
    attrs = ds[time_name].attrs
    # roms-tools writes a bare "days" (the epoch is in long_name); an attribute that is
    # absent or empty means the same. A unit this package cannot decode is an error
    # now, not a silent days: that would shift every time by the wrong factor.
    words = str(attrs.get("units") or "days").split()
    unit = words[0].lower() if words else "days"
    if time_unit_seconds(unit) is None:
        raise ValueError(
            f"{source or 'the file'}: time variable {time_name!r} counts in {unit!r} "
            f"(units={attrs.get('units')!r}), which cannot be decoded; expected one "
            f"of {sorted(TIME_UNIT_SECONDS)}."
        )
    epoch = time_epoch(attrs, metadata)
    if epoch is None:
        raise ValueError(
            f"{time_name!r} states no 'since <date>' epoch; pass reference_date=."
        )
    return {
        "time_coord": "time",
        "time_dim": "time",
        "time_units": unit,
        "reference_date": epoch,
    }


def _forcing_entry(
    first,
    time_name: str,
    climatology: bool,
    vert: dict[str, Any],
    metadata: dict[str, Any],
    probe,
    ref: Path | None = None,
):
    """Open ``first`` once and return ``(entry skeleton, probe(probe_ds))``.

    The skeleton is the metadata every roms-tools forcing entry shares (model, loader,
    self-contained grid, ``featureType``, ``vertical``, the time block and the caller's
    ``**metadata``); ``probe`` is called with the opened dataset, which is closed after.
    The caller adds whatever else its entries carry (``boundary_side``, standard names).
    With ``ref`` the reference is opened instead of ``first``, so no forcing file is.
    """
    import xarray as xr

    if ref is not None:
        probe_ds = open_reference(str(ref), decode_times=False)
    else:
        probe_ds = xr.open_dataset(str(first), decode_times=False)
    with probe_ds:
        time_md = _forcing_time(probe_ds, time_name, climatology, metadata, first)
        found = probe(probe_ds)
    skeleton = {
        "model": "roms",
        "loader": "ocean_metrics.roms",
        "self_contained_grid": True,
        "featureType": "grid",
        "vertical": vert,
        **time_md,
    }
    return skeleton, found


def _forcing_chain(
    files,
    grid,
    grid_names: list[str],
    *,
    keep: dict[str, str],
    time_dim: str,
    time_var: str,
    time_name: str,
    fixed: tuple[str, int] | None,
    climatology: bool,
    ref: Path | None = None,
):
    """Build the reader chain every roms-tools forcing entry shares.

    Reads ``files`` (a list is joined along the file's ``time_dim``; with ``ref`` the
    kerchunk reference over them is read instead), keeps the variables named in ``keep``
    (``{name in file: name in the entry}``) and renames them. The file's time variable
    ``time_var`` is kept too and becomes the coordinate ``time_name`` on a dimension of
    that name -- a boundary file's ``bry_time`` is the ``time`` the probe and the reader
    look for, and a CO2 file's ``xco2_time`` is made the time axis in place of its
    dimension ``time`` (``time_dim``, where the two differ). The grid's lon/lat/depth
    variables are merged in.

    For a boundary, ``fixed = (dim, index)`` names the grid row or column it lies on:
    the variables get that dimension back at length 1 (the file drops it) and the grid
    is cut to the same row, so a boundary reads as a one-row ROMS field, which is what
    lets it be a section (``{"transect": {"eta_rho": 0}}``) or be compared along its
    path.

    A climatology has ``month`` (1 to 12) as its time axis instead, kept through the
    selection because roms-tools writes it as a plain variable, and it need not have a
    ``time_var`` at all.
    """
    chain = _forcing_reader(files, time_dim, ref)
    axis = "month" if climatology else time_var
    chain = chain[[*keep, *([axis] if axis not in keep else [])]]
    renames = {old: new for old, new in keep.items() if old != new}
    if not climatology:
        if time_var != time_dim:
            # the time variable is on a dimension of another name: make it the
            # dimension's coordinate, so the rename below leaves one axis called "time"
            chain = chain.set_coords(time_var).swap_dims({time_dim: time_var})
        if time_var != time_name:
            renames[time_var] = time_name
    if renames:
        chain = chain.rename(renames)
    grid_reader = _reader_for(str(grid))[grid_names]
    if fixed is not None:
        dim, index = fixed
        chain = chain.expand_dims(**{dim: 1})
        grid_reader = grid_reader.isel(**{dim: [index]})
    lead = time_dim if climatology else time_name
    chain = (
        chain.transpose(lead, "s_rho", "eta_rho", "xi_rho", missing_dims="ignore")
        .drop_vars("abs_time", errors="ignore")  # roms-tools' absolute time: raw here
        .merge(other=grid_reader)
    )
    if climatology:
        # ``month`` (1..12) replaces the time axis, as it does for the other monthly
        # climatologies, so ``select={"month": 8}`` picks a month. The file's own
        # relative times are of no use across years, so they go.
        chain = chain.set_coords("month").swap_dims({time_dim: "month"})
        chain = chain.drop_vars([time_var, time_name], errors="ignore")
    return chain


def add_boundary_sources(
    cat,
    name: str,
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    *,
    sides: Sequence[str] = ("south", "north", "east", "west"),
    variables: Sequence[str] | None = None,
    climatology: bool = False,
    strip: Sequence[str] | None = None,
    vertical: dict[str, Any] | None = None,
    ref: str | Path | None = None,
    subchunk: dict[str, int] | None = None,
    **metadata: Any,
) -> list[str]:
    """Add a roms-tools boundary-forcing file as one ROMS entry per side of the grid.

    roms-tools writes a run's open-boundary conditions as one file per month (or one
    climatology) with every variable once per side -- ``temp_south``, ``temp_north``,
    ... on ``(bry_time, s_rho, xi_rho)`` or ``(..., eta_rho)`` -- and no coordinates
    but time. Each side becomes its own entry, ``f"{name}_{side}"``, that reads like
    a slice of ROMS output: the side's variables renamed to ``temp``, ``salt``, ``NO3``
    ..., the grid row or column the boundary lies on merged in (so ``lon``/``lat``,
    ``mask_rho`` and a ``z_rho`` depth coordinate exist) with the cross-boundary
    dimension kept at length 1, and ``bry_time`` decoded to datetimes. Two runs'
    entries on one grid compare directly; one entry is a section along the boundary
    with ``select={"transect": {"eta_rho": 0}}`` (south; ``-1`` for north, and
    ``xi_rho`` for west and east); and a section compares with an observed climatology
    like WOA23 or GLODAP along its path.

    The reader is an ordinary intake chain saved in the catalog: ``files`` (one path,
    or a list of monthly files joined along ``bry_time``), a variable subset and rename,
    ``expand_dims`` and the grid ``merge``. No custom reader, and nothing to repeat at
    read time.

    Parameters
    ----------
    cat, name
        Catalog, and the entry-name stem.
    files
        The boundary file(s). A list is concatenated along ``bry_time``.
    grid
        The run's roms-tools grid file (``lon_rho``, ``lat_rho``, ``h``, ``mask_rho``,
        ``sigma_r``/``Cs_r``, ...; ``hc``/``theta_s``/``theta_b`` as global attributes).
    sides
        Which of ``"south"``, ``"north"``, ``"east"``, ``"west"`` to add.
    variables
        Base names to keep (``["temp", "salt"]``); default every variable the side
        has. Only variables on the grid's rho points are supported: ``zeta``,
        temperature, salinity, the biogeochemical tracers. The velocities (``u``,
        ``v``, ``ubar``, ``vbar``) are grid-relative and on staggered points, so
        they are left out of the default and naming one raises ``ValueError``.
    climatology
        A 12-step climatology file (roms-tools' ``..._clim.nc``): ``bry_time`` is
        replaced by a ``month`` dimension (1 to 12), and the entry is marked
        ``climatology`` / ``climatology_period: monthly``, so ``select={"month": 8}``
        picks a month.
    strip
        Sides to also join into one more entry, ``f"{name}_strip"``: ``["west",
        "south"]`` is the west boundary run north to south, then the south boundary run
        west to east, the corner cell once -- the strip ``select={"transect":
        {"boundary": [...]}}`` draws from model output
        (:func:`ocean_metrics.transect.boundary_strip`), here as a catalog entry of its
        own (see :func:`join_boundary_sides`). It is a section already: ``s_rho`` by
        ``along`` (kilometres along the strip) plus time (or ``month``), carrying the
        corner marks a section draws. The sides must each meet the next at a grid corner
        and be among ``sides``; only the variables every one of them has are kept.
        Written to the entry's reader chain, so nothing beyond the per-side entries is
        saved or opened. ``None`` (the default) adds no strip.
    vertical
        Overrides for the entry's ``vertical`` block (``hc``, ``Vtransform``,
        ``theta_s``, ``theta_b``), which default to the grid file's attributes and a
        ``Vtransform`` of 2.
    ref
        A kerchunk reference to build over ``files`` and read the entries from
        (``.parquet`` or ``.json``), instead of opening the netCDF files. A big set
        (months of hourly files, tens of GB each) takes minutes to open every time it
        is read; a reference makes later opens take seconds. It is built once, with
        ``bry_time`` (and ``month``) loaded, and reused while the files it matched are
        unchanged (path, size and modification time, recorded in ``<ref>.sources.json``
        beside it); a touched or added file rebuilds it. All the sides share it, and so
        may other entries over the same files. ``None`` (the default) opens the files.
    subchunk
        ``{dim: chunk length}`` passed to :func:`make_kerchunk` when ``ref`` is built,
        e.g. ``{"bry_time": 1}``: it splits each file's stored chunks so files whose
        time chunks differ in length (months of 28 to 31 steps) can be joined, which
        they cannot be otherwise (the build then raises, naming this fix). Only valid
        for uncompressed (netCDF-3) files. It shapes the reference, so it needs ``ref``
        (``ValueError`` without one); a change rebuilds the reference.
    **metadata
        Anything else :func:`add_source` takes (``standard_names`` merges over the
        ROMS names this adds; ``name_map``, ``probe``, ...) and entry metadata.

    Returns the names of the entries added, in the order of ``sides``, the strip's last.
    """
    bad = [s for s in sides if s not in _BOUNDARY_SIDES]
    if bad:
        raise ValueError(
            f"Unknown boundary side(s) {bad}; expected {list(_BOUNDARY_SIDES)}."
        )
    if variables is not None and (
        vel := [v for v in variables if v in _BOUNDARY_VELOCITIES]
    ):
        raise ValueError(
            f"Boundary velocities {vel} are not supported: they are grid-relative and "
            "on staggered u/v points, so they do not sit on the rho-point grid row an "
            "entry carries. Leave them out of variables=."
        )
    if strip is not None:
        from ocean_metrics.transect import check_boundary_sides

        strip = check_boundary_sides(strip, f"{name!r}: strip={list(strip)!r}")
        outside = [side for side in strip if side not in sides]
        if outside:
            raise ValueError(
                f"{name!r}: strip={strip} names {outside}, which are not among "
                f"sides={list(sides)} -- the strip joins entries this call adds."
            )
    _forcing_check_subchunk(subchunk, ref)
    first = files if isinstance(files, (str, Path)) else next(iter(files))
    grid_names, vert = _forcing_grid(grid, vertical)
    file_list = [files] if isinstance(files, (str, Path)) else list(files)
    time_dim, loadable = _forcing_layout(first, file_list, ref, "bry_time", climatology)
    if ref is not None:
        ref = _forcing_reference(
            file_list,
            ref,
            concat_dim=time_dim,
            loadable_variables=loadable,
            subchunk=subchunk,
        )
    base_entry, file_vars = _forcing_entry(
        first,
        "bry_time",
        climatology,
        vert,
        metadata,
        lambda ds: {str(k): v.dims for k, v in ds.data_vars.items()},
        ref,
    )

    def side_keep(side: str) -> dict[str, str]:
        """Return ``{variable in the file: base name}`` for this side's rho row."""
        along = _BOUNDARY_SIDES[side][0]
        keep: dict[str, str] = {}
        for var, dims in file_vars.items():
            base, _, tail = var.rpartition("_")
            if tail != side or base in _BOUNDARY_VELOCITIES:
                continue
            if variables is not None and base not in variables:
                continue
            if not set(dims) <= {time_dim, "s_rho", along}:
                continue  # not on this side's rho points (u_north is on xi_u)
            keep[var] = base
        return keep

    def side_chain(side: str, keep: dict[str, str]):
        _, fixed_dim, index = _BOUNDARY_SIDES[side]
        return _forcing_chain(
            files,
            grid,
            grid_names,
            keep=keep,
            time_dim=time_dim,
            time_var="bry_time",
            time_name="time",
            fixed=(fixed_dim, index),
            climatology=climatology,
            ref=ref,
        )

    def standard_names(keep: dict[str, str]) -> dict[str, str]:
        return {
            b: ROMS_STANDARD_NAMES[b] for b in keep.values() if b in ROMS_STANDARD_NAMES
        }

    added: list[str] = []
    kept: dict[str, dict[str, str]] = {}
    for side in sides:
        keep = side_keep(side)
        if not keep:
            warnings.warn(
                f"{name!r}: no {side} variables on rho points"
                + (f" among {list(variables)}" if variables is not None else "")
                + f"; no {side} entry added.",
                stacklevel=_stacklevel.find(),
            )
            continue
        kept[side] = keep
        std = standard_names(keep)
        entry = {
            **base_entry,
            "boundary_side": side,
            **({"standard_names": std} if std else {}),
            **metadata,
        }
        entry_name = f"{name}_{side}"
        add_source(cat, entry_name, reader=side_chain(side, keep), **entry)
        added.append(entry_name)

    if strip:
        missing = [side for side in strip if side not in kept]
        if missing:
            warnings.warn(
                f"{name!r}: no {name}_strip entry added: strip={strip} needs "
                f"{missing}, which have no variables on rho points.",
                stacklevel=_stacklevel.find(),
            )
            return added
        common = set.intersection(*(set(kept[side].values()) for side in strip))
        if not common:
            raise ValueError(
                f"{name!r}: the sides of strip={strip} have no variable in common "
                f"({ {side: sorted(set(kept[side].values())) for side in strip} })."
            )
        dropped = sorted({b for side in strip for b in kept[side].values()} - common)
        if dropped:
            warnings.warn(
                f"{name!r}: {name}_strip leaves out {dropped}, which not every side "
                f"of {strip} has.",
                stacklevel=_stacklevel.find(),
            )
        chains = {
            side: side_chain(side, {k: b for k, b in kept[side].items() if b in common})
            for side in strip
        }
        joined = chains[strip[0]].apply(
            join_boundary_sides,
            sides=list(strip),
            **{f"side{i}": chains[side] for i, side in enumerate(strip) if i > 0},
        )
        std = standard_names({b: b for b in common})
        entry = {
            **base_entry,
            "boundary_strip": list(strip),
            **({"standard_names": std} if std else {}),
            **metadata,
        }
        add_source(cat, f"{name}_strip", reader=joined, **entry)
        added.append(f"{name}_strip")
    return added


def join_boundary_sides(first, *, sides: Sequence[str], **rest):
    """Join the per-side datasets of a boundary-forcing entry into one strip.

    The function a ``<name>_strip`` entry's reader chain calls
    (:func:`add_boundary_sources` ``strip=``); an importable module-level function so a
    saved catalog can name it. ``first`` is the first side's dataset as the per-side
    chain reads it -- ``(time, s_rho, eta_rho, xi_rho)`` with the boundary's own row or
    column at length 1 on the dimension it lies across, the grid row/column merged in
    -- and ``side1``, ``side2``, ... the following sides' (``sides`` names all of them
    in walk order).

    The sides are joined the way :func:`ocean_metrics.transect.boundary_strip` walks
    model output (:func:`ocean_metrics.transect.boundary_walk`): each side runs from the
    corner it shares with the previous side to the one it shares with the next, so
    ``["west", "south"]`` is the west column north to south, then the south row west to
    east, the corner cell kept once.

    The result reads like a *south* entry whose single row is the whole strip: the
    same dimensions (``eta_rho`` of length 1 and ``xi_rho`` running along the strip),
    the grid's ``lon_rho``/``lat_rho``/``h``/``mask_rho``/... on them, so the loader
    masks land and builds ``z_rho`` as it does for any entry, and
    ``select={"transect": {"eta_rho": 0}}`` cuts it into a section whose ``along``
    coordinate is the cumulative great-circle distance over the joined lon/lat. The
    corner cells are recorded as the dataset attributes ``boundary_sides``
    (``"west,south"``) and ``boundary_corner_km`` (the along distance of each corner),
    which :func:`ocean_metrics.transect.grid_slice` puts on the ``along`` coordinate for
    a section to draw the corner lines from, as it does for a strip cut from model
    output.
    """
    import numpy as np
    import xarray as xr

    from ocean_metrics.align import _haversine_km
    from ocean_metrics.transect import boundary_walk

    ordered = [first, *(rest[k] for k in sorted(rest, key=lambda k: int(k[4:])))]
    if len(ordered) != len(sides):
        raise ValueError(
            f"join_boundary_sides: {len(sides)} sides named ({list(sides)}) but "
            f"{len(ordered)} datasets given."
        )
    pieces = []
    for i, (side, piece, ascending) in enumerate(
        zip(sides, ordered, boundary_walk(list(sides)), strict=True)
    ):
        if _BOUNDARY_SIDES[side][0] == "eta_rho":
            # a west/east column runs along eta: swap the two dimension names so every
            # side runs along xi_rho, as a south row does (rename cannot swap in one go)
            piece = piece.rename({"eta_rho": "_along", "xi_rho": "eta_rho"}).rename(
                {"_along": "xi_rho"}
            )
        if not ascending:
            piece = piece.isel(xi_rho=slice(None, None, -1))
        if i > 0:
            piece = piece.isel(xi_rho=slice(1, None))  # the corner, once
        pieces.append(piece)
    joined = xr.concat(
        pieces, dim="xi_rho", data_vars="minimal", coords="minimal", compat="override"
    )
    lead = "month" if "month" in joined.dims else "time"
    joined = joined.transpose(
        lead, "s_rho", "eta_rho", "xi_rho", ..., missing_dims="ignore"
    )
    lon = np.asarray(joined["lon_rho"], dtype="float64").ravel()
    lat = np.asarray(joined["lat_rho"], dtype="float64").ravel()
    legs = _haversine_km(lon[:-1], lat[:-1], lon[1:], lat[1:])
    along = np.concatenate([[0.0], np.cumsum(legs)])
    corner_at = np.cumsum([piece.sizes["xi_rho"] for piece in pieces])[:-1] - 1
    joined.attrs["boundary_sides"] = ",".join(sides)
    joined.attrs["boundary_corner_km"] = [float(along[k]) for k in corner_at]
    return joined


def add_forcing_source(
    cat,
    name: str,
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    *,
    time_coord: str = "time",
    variables: Sequence[str] | None = None,
    climatology: bool = False,
    vertical: dict[str, Any] | None = None,
    ref: str | Path | None = None,
    subchunk: dict[str, int] | None = None,
    **metadata: Any,
) -> str:
    """Add a roms-tools 2-D forcing file on the model grid as a ROMS entry.

    For the surface-forcing files (``Tair``, ``qair``, ``rain``, ``swrad``, ``lwrad``,
    ``uwnd``, ``vwnd``), surface BGC forcing, restoring/climatology fields: anything
    on ``(time, eta_rho, xi_rho)``. The file carries no grid, so the chain merges the
    whole grid in and the entry reads like ROMS output (``lon``/``lat``, land mask,
    ``time`` decoded from ``time_coord``). ``files`` may be a list of files, joined
    along the time dimension. Variables not on ``(eta_rho, xi_rho)`` (river forcing is
    indexed by ``nriver``, which this does not support) are left out.

    The variables keep their raw roms-tools names (``uwnd``, ``swrad``, ...), which
    :func:`ocean_metrics.compare` and :func:`ocean_metrics.field` take as they are: none
    has a CF equivalent that is safe to assert (``uwnd``/``vwnd`` are rotated to the
    grid's x/y, ``swrad`` is a corrected downward flux). Names the ROMS table or the
    shared vocabulary know (``temp``, ``salt``, ``NO3``, ...) are mapped as usual, and
    ``standard_names=`` adds more.

    See :func:`add_boundary_sources` for ``grid``, ``climatology``, ``vertical``,
    ``ref``, ``subchunk`` and ``**metadata``; ``time_coord`` is the file's time
    *variable* (``"time"`` in a roms-tools surface file, ``"xco2_time"`` in a CO2
    file), which need not be named like the dimension it lies on (that is read from the
    file), and ``variables`` restricts which variables are kept. A climatology needs no
    time variable: it is read by its ``month`` variable. ``ref`` is most worth giving
    here: a decade of hourly surface forcing at tens of GB a file is where
    ``open_mfdataset`` takes minutes, and the reference is reused until a file changes.
    Returns the entry name.
    """
    _forcing_check_subchunk(subchunk, ref)
    first = files if isinstance(files, (str, Path)) else next(iter(files))
    grid_names, vert = _forcing_grid(grid, vertical)
    file_list = [files] if isinstance(files, (str, Path)) else list(files)
    time_dim, loadable = _forcing_layout(first, file_list, ref, time_coord, climatology)
    if ref is not None:
        ref = _forcing_reference(
            file_list,
            ref,
            concat_dim=time_dim,
            loadable_variables=loadable,
            subchunk=subchunk,
        )
    entry, keep = _forcing_entry(
        first,
        time_coord,
        climatology,
        vert,
        metadata,
        lambda ds: {
            str(k): str(k)
            for k, v in ds.data_vars.items()
            if {"eta_rho", "xi_rho"} <= set(v.dims)
            and (variables is None or str(k) in variables)
        },
        ref,
    )
    if not keep:
        raise ValueError(
            f"{first} has no variables on (eta_rho, xi_rho)"
            + (f" among {list(variables)}" if variables is not None else "")
            + "."
        )
    chain = _forcing_chain(
        files,
        grid,
        grid_names,
        keep=keep,
        time_dim=time_dim,
        time_var=time_coord,
        time_name="time",
        fixed=None,
        climatology=climatology,
        ref=ref,
    )
    add_source(cat, name, reader=chain, **{**entry, **metadata})
    return name


#: The variables a roms-tools river-forcing file must have to be catalogued as one.
_RIVER_REQUIRED = ("river_volume", "river_tracer", "river_index", "river_fraction")


def add_river_source(
    cat,
    name: str,
    files: str | Path | Sequence[str | Path],
    grid: str | Path,
    *,
    ref: str | Path | None = None,
    **metadata: Any,
) -> list[str]:
    """Add a roms-tools river-forcing file as one entry, for :func:`ocean_metrics.rivers`.

    River forcing is not a field on the model grid: ``river_volume`` (discharge, m3/s)
    is ``(river_time, nriver)``, ``river_tracer`` is ``(river_time, ntracers, nriver)``,
    and ``river_index``/``river_fraction`` map each river ID onto the grid cells it
    enters at. A big domain has 100,000+ rivers and the tracer array is tens of GB, so
    the entry is the file as it is -- an ordinary lazy reader (``files`` may be a list,
    joined along ``river_time``), no custom reader, no grid merged in -- and the grid
    file's path is recorded in the entry's ``river_grid`` metadata so
    :func:`ocean_metrics.river_inputs.rivers` can place each river's mouth
    (``river_index`` cells, weighted by ``river_fraction``) without ever loading the
    tracer array whole.

    See :func:`add_boundary_sources` for ``ref`` (a kerchunk reference over a long list
    of files) and ``**metadata``. ``grid`` is the run's roms-tools grid file
    (``lon_rho``, ``lat_rho``, ...). The file's ``abs_time`` (absolute days since the
    date in its units) is the time axis to decode, ``river_time`` being relative to a
    different epoch. Returns the entry names added: ``[name]``.
    """
    import xarray as xr

    file_list = [files] if isinstance(files, (str, Path)) else list(files)
    if not file_list:
        raise ValueError(f"{name!r}: no river files given.")
    first = file_list[0]
    with xr.open_dataset(str(first), decode_times=False) as ds:
        missing = [v for v in _RIVER_REQUIRED if v not in ds.variables]
        if missing:
            raise ValueError(
                f"{first} is not a roms-tools river-forcing file: it has no "
                f"{missing} (it has {sorted(map(str, ds.variables))[:12]})."
            )
        loadable = tuple(
            v
            for v in ("river_time", "abs_time")
            if v in ds.variables and ds[v].dims == ("river_time",)
        )
    with xr.open_dataset(str(grid), decode_times=False) as g:
        absent = {"lon_rho", "lat_rho"} - set(g.variables)
    if absent:
        raise ValueError(
            f"{grid} is not a roms-tools grid file: it has no {sorted(absent)}."
        )
    if ref is not None:
        ref = _forcing_reference(
            file_list, ref, concat_dim="river_time", loadable_variables=loadable
        )
    reader = _forcing_reader(files, "river_time", ref)
    entry = {
        "river_grid": str(Path(grid).expanduser().resolve()),
        **metadata,
    }
    add_source(cat, name, reader=reader, name_map=None, **entry)
    return [name]


#: Variables of a roms-tools initial-conditions file that are the s-coordinate's, not
#: fields: kept in the entry (the file's own stretching beats the grid file's) but never
#: offered as data.
_IC_VERTICAL_VARIABLES = ("Cs_r", "Cs_w", "sigma_r", "sigma_w")


def add_initial_conditions(
    cat,
    name: str,
    file: str | Path | Sequence[str | Path],
    grid: str | Path,
    *,
    variables: Sequence[str] | None = None,
    vertical: dict[str, Any] | None = None,
    **metadata: Any,
) -> str:
    """Add a roms-tools initial-conditions file as one ROMS entry, like model output.

    The file is one model state on the ROMS grid -- ``temp``, ``salt``, the BGC tracers
    and ``zeta`` on ``(ocean_time, s_rho, eta_rho, xi_rho)``, ``u``/``v`` on their
    staggered points -- with its own ``Cs_r``/``Cs_w`` and the vertical grid's
    ``theta_s``/``theta_b`` (and, from some roms-tools versions, ``hc``) as global
    attributes, and no grid. The entry is an ordinary reader chain that merges the
    run's grid file in (``lon_rho``/``lat_rho``/``h``/``mask_rho``/``sigma_r``/...), so
    it reads like a restart: ``lon``/``lat``, a land mask, a ``z_rho`` depth coordinate
    and the one time step decoded, and ``compare()``/``field()`` select a depth on it
    (``depth: surface``, ``200``) exactly as they do on model output. Compared with the
    same run's first restart it shows what the model did to its own start.

    Parameters
    ----------
    cat, name
        Catalog, and the entry name.
    file
        The initial-conditions file; one file (a list of one is the same).
    grid
        The run's roms-tools grid file (see :func:`add_boundary_sources`). Its ``Cs_r``
        is used only when the file has none of its own.
    variables
        Names to keep (``["temp", "salt", "NO3"]``); default every field in the file.
    vertical
        Overrides for the entry's ``vertical`` block (``hc``, ``Vtransform``,
        ``theta_s``, ``theta_b``). ``theta_s``/``theta_b``/``hc`` are taken from the
        file's attributes, else the grid file's: roms-tools 4.0.0 writes no ``hc`` in an
        initial-conditions file, so ``hc`` then comes from the grid file, and when
        neither has one this raises ``ValueError`` asking for ``vertical={"hc": ...}``.
    **metadata
        Anything else :func:`add_source` takes, and entry metadata.

    The time is ``ocean_time``, seconds since the file's ``model_reference_date``; it
    is checked against the file's own ``ini_time`` and a disagreement raises
    ``ValueError`` rather than shifting the entry. Returns the entry name.
    """
    import re

    import numpy as np
    import xarray as xr

    from ocean_metrics.roms import (
        TIME_UNIT_SECONDS,
        decode_relative_time,
        time_epoch,
        time_unit_seconds,
    )

    paths = [file] if isinstance(file, (str, Path)) else list(file)
    if len(paths) != 1:
        raise ValueError(
            f"{name!r}: an initial-conditions entry is one file, got {len(paths)}"
            + (f" ({paths[0]} first)" if paths else "")
            + "."
        )
    path = paths[0]
    with xr.open_dataset(str(path), decode_times=False) as ds:
        attrs = dict(ds.attrs)
        if "ocean_time" not in ds.variables:
            raise ValueError(
                f"{path} has no 'ocean_time' variable: not a roms-tools "
                "initial-conditions file (it has "
                f"{sorted(map(str, ds.variables))[:12]})."
            )
        t = ds["ocean_time"]
        cs_vars = [v for v in ("Cs_r", "Cs_w") if v in ds.variables]
        fields = {
            str(k): v.dims
            for k, v in ds.data_vars.items()
            if v.dims[:1] == t.dims and str(k) not in _IC_VERTICAL_VARIABLES
        }
        values = np.asarray(t.values)
        t_attrs = dict(t.attrs)
    if not fields:
        raise ValueError(
            f"{path} has no fields along its time dimension {t.dims[0]!r}."
        )
    if variables is not None:
        unknown = [v for v in variables if v not in fields]
        if unknown:
            raise ValueError(
                f"{name!r}: {unknown} are not variables of {path} "
                f"(it has {sorted(fields)})."
            )
        fields = {k: v for k, v in fields.items() if k in variables}

    unit_match = re.match(r"^\s*(\w+)\s+since\s+", str(t_attrs.get("units", "")), re.I)
    unit = unit_match.group(1).lower() if unit_match else "seconds"
    per = time_unit_seconds(unit)
    if per is None:
        raise ValueError(
            f"{path}: ocean_time counts in {unit!r}, which cannot be decoded; expected "
            f"one of {sorted(TIME_UNIT_SECONDS)}."
        )
    epoch = time_epoch({"long_name": attrs.get("model_reference_date", "")}, {})
    epoch = epoch or time_epoch(t_attrs, {})
    if epoch is None:
        raise ValueError(
            f"{path}: no 'model_reference_date' attribute and no 'since <date>' in "
            "ocean_time's units; cannot tell what its seconds count from."
        )
    start = decode_relative_time(values, per, epoch)[0]
    if "ini_time" in attrs:
        stated = np.datetime64(str(attrs["ini_time"]).strip().replace(" ", "T"))
        if abs(int((start - stated) / np.timedelta64(1, "s"))) > 1:
            raise ValueError(
                f"{path}: ocean_time decodes to {start} (seconds since {epoch}) but "
                f"the file's ini_time says {attrs['ini_time']!r}; refusing to guess "
                "which is right."
            )

    grid_names, vert = _forcing_grid(
        grid, vertical, file_attrs=attrs, file_has_cs="Cs_r" in cs_vars
    )
    # the file's own stretching, not the grid file's
    grid_names = [n for n in grid_names if n not in cs_vars]
    keep = [*fields, "ocean_time", *cs_vars]
    chain = _reader_for(str(path))[keep].drop_vars("abs_time", errors="ignore")
    chain = chain.merge(other=_reader_for(str(grid))[grid_names])
    std = {b: ROMS_STANDARD_NAMES[b] for b in fields if b in ROMS_STANDARD_NAMES}
    entry = {
        "model": "roms",
        "loader": "ocean_metrics.roms",
        "self_contained_grid": True,
        "featureType": "grid",
        "vertical": vert,
        "time_coord": "ocean_time",
        "time_dim": "time",
        "time_units": unit,
        "reference_date": epoch,
        "initial_conditions": True,
        **({"standard_names": std} if std else {}),
        **metadata,
    }
    add_source(cat, name, reader=chain, **entry)
    return name


def build_catalog(
    sources: dict[str, Any] | list[tuple[str, Any]],
    out: str | Path,
    *,
    title: str | None = None,
    description: str | None = None,
    skip_errors: bool = False,
    catalog_metadata: dict[str, Any] | None = None,
    **shared: Any,
) -> Path:
    """Build and save a catalog from ``{name: url}`` plus shared options.

    Returns the catalog path.

    The whole build in one call::

        build_catalog(
            {
                "MODIS Aqua January Monthly Climatology": jan_url,
                "MODIS Aqua February Monthly Climatology": feb_url,
            },
            "catalogs/modis_aqua.yaml",
            title="MODIS Aqua",
            description="Monthly chlorophyll climatology from MODIS Aqua L3.",
            storage_options={"simplecache": {"same_names": True}},
        )

    replacing :func:`new_catalog`, a run of :func:`add_source` calls each repeating
    the same options, and :func:`save`. See :func:`add_sources` for per-source
    overrides and ``skip_errors``; ``catalog_metadata`` adds catalog-level keys
    beyond ``title``/``description``.

    The catalog's **name** -- its unique identifier, used by
    ``ocean_metrics.find(catalog=...)`` and every "Known catalogs:" message -- is
    always ``out``'s file stem (e.g. ``"modis_aqua.yaml"`` -> ``"modis_aqua"``) and
    must not contain whitespace; :func:`save` raises :class:`ValueError`
    otherwise. ``title`` and ``description`` are separate, optional, freeform
    fields -- unlike the name, they may contain spaces, and are searched
    individually via ``ocean_metrics.find``'s own ``title=``/``description=``
    filters (and together via ``text=``).

    Probing already re-attempts a transient read (see :data:`PROBE_RETRIES`), so a
    plain ``build_catalog(discovered, out, probe=True)`` rides out a flaky server's
    hiccups with nothing extra at the call site. Pair it with ``skip_errors=True``
    when a live sweep may still contain a few entries that never open at all.
    """
    out = Path(out)
    _validate_catalog_name(out.stem, out)  # fail before any (possibly slow) probing
    meta: dict[str, Any] = {}
    if title is not None:
        meta["title"] = title
    if description is not None:
        meta["description"] = description
    meta.update(catalog_metadata or {})
    cat = new_catalog(**meta)
    add_sources(cat, sources, skip_errors=skip_errors, **shared)
    return save(cat, out)


#: A path part holding a glob wildcard (what the ``glob`` module calls "magic").
_GLOB_MAGIC = re.compile(r"[*?[]")


def _resolve_files(spec, root: str | Path | None) -> list[Path]:
    """Turn a glob, a path, or an iterable of paths into a sorted file list.

    A relative glob resolves against ``root`` (default: the working directory), an
    absolute one against its own leading folders. Either way the wildcards may sit in
    any part, folders included (``tasks/segment*/output/*.nc``, ``**``).
    """
    if isinstance(spec, str | Path):
        pattern = Path(spec).expanduser()
        if pattern.is_absolute():
            base, parts = Path(pattern.anchor), pattern.parts[1:]
        else:
            base = Path(root).expanduser() if root is not None else Path()
            parts = pattern.parts
        # glob from the last folder before the first wildcard: Path.glob takes only
        # a relative pattern, and the literal leading folders need no searching
        first = next((i for i, p in enumerate(parts) if _GLOB_MAGIC.search(p)), None)
        if first is None:
            path = base.joinpath(*parts)
            return [path] if path.exists() else []
        return sorted(base.joinpath(*parts[:first]).glob(str(Path(*parts[first:]))))
    return sorted(Path(f) for f in spec)


def _resolve_streams(streams: dict[str, Any], root) -> dict[str, list[Path]]:
    """:func:`_resolve_files` per stream; ``FileNotFoundError`` if one matches none."""
    resolved = {name: _resolve_files(spec, root) for name, spec in streams.items()}
    empty = [name for name, files in resolved.items() if not files]
    if empty:
        where = f" under {root}" if root is not None else ""
        raise FileNotFoundError(
            f"no files matched for stream(s) {empty}{where}: "
            f"{ {k: str(streams[k]) for k in empty} }"
        )
    return resolved


def build_kerchunk(
    streams: dict[str, Any],
    *,
    root: str | Path | None = None,
    grid: str | Path | None = None,
    out_dir: str | Path = "refs",
    **kerchunk_kwargs: Any,
) -> dict[str, Path]:
    """Build one kerchunk reference per named stream. Returns ``{name: reference}``.

    The model-representation half of catalog building; :func:`build_catalog` is the
    other half, and this returns exactly the ``{name: url}`` mapping it takes::

        refs = build_kerchunk(
            {"GOM_bgc": "output_bgc.*.nc", "GOM_his": "output_his.*.nc"},
            root=run_dir, grid=GRID,
        )
        build_catalog(refs, "catalogs/gom.yaml", title="GOM offline run")

    Kept separate rather than fused into one call because the two halves have very
    different costs: kerchunking a hundred files takes minutes, writing the YAML
    takes milliseconds. Split, you can fix a title or add metadata without
    rebuilding a single reference — and ``refs | {"woa": opendap_url}`` mixes
    virtual stores and remote URLs in one catalog with no special path.

    Safe to point at a run that is still writing output: a file that fails to open —
    empty, truncated, or a header that hasn't fully landed — is skipped with a warning
    naming it, and the reference is built from whatever files are actually readable.
    Pass ``min_age=`` (seconds, forwarded via ``**kerchunk_kwargs``) for a stricter
    guard that also excludes anything modified in the last ``min_age`` seconds.

    Parameters
    ----------
    streams
        Entry name -> the files for that stream: a glob (relative to ``root``, or
        absolute), a single path, or an explicit list. One entry per stream is
        required, not stylistic: :func:`make_kerchunk` combines files sharing a
        variable set, and mixing streams fails.
    root
        Directory that relative globs resolve against.
    grid
        A separate static-coordinate file merged into every reference.
    out_dir
        Where the references are written. They are *inputs* to the catalog, not
        regenerable scratch — it points at them by path, so they must outlive it
        (which is why they do not live in :mod:`ocean_metrics.cache`).
    **kerchunk_kwargs
        Forwarded to :func:`make_kerchunk` (``concat_dim``, ``loadable_variables``,
        ``keep``, ``fmt``, ``tolerant_attrs``, ``target_chunk_mb``, ``subchunk``,
        ``min_age``).
        Model differences belong here, as arguments — the defaults are detected per
        file, so nothing needs to know a model by name. Applied to every stream in
        this call, so a restart stream needing ``keep="latest-per-file"`` goes in
        its own call, merged with ``|`` — see the module docstring. Likewise a
        stream whose variables need a different ``subchunk=`` (different vertical
        axis length, say) than the rest.
    """
    out_dir = Path(out_dir).expanduser()
    resolved = _resolve_streams(streams, root)
    return {
        name: make_kerchunk(
            files, out_dir / f"{name}.parquet", grid=grid, **kerchunk_kwargs
        )
        for name, files in resolved.items()
    }


def ensure_catalog(
    streams: dict[str, Any],
    *,
    out: str | Path,
    root: str | Path | None = None,
    grid: str | Path | None = None,
    refs_dir: str | Path | None = None,
    title: str | None = None,
    description: str | None = None,
    catalog_kwargs: dict[str, Any] | None = None,
    verbose: bool = True,
    **kerchunk_kwargs: Any,
) -> Path:
    """Build the references and catalog for a model run, only if its output changed.

    One call for a notebook: the first time it runs :func:`build_kerchunk` and
    :func:`build_catalog`; later calls return at once while the files are as they were
    and rebuild when they are not::

        ensure_catalog(
            {"his": "Iceland2_MARBL_2024_his.*.nc",
             "bgc": "Iceland2_MARBL_2024_bgc.*.nc"},
            root=model_dir, grid=grid_file, out="catalogs/iceland2.yaml",
        )

    Freshness is judged from each file's resolved path, size and modification time
    (so the files must be local), the grid file's, and the arguments of the call
    (``title``, ``description``, ``catalog_kwargs``, ``kerchunk_kwargs`` and where the
    references go). A file added, removed or rewritten, a stream added or removed, or
    any argument changed triggers a rebuild; a missing catalog or reference does too.
    What was built from is recorded in ``<out>.sources.json`` next to the catalog
    (catalog discovery globs only ``*.yaml``, so it is never mistaken for one). It is
    removed before a rebuild and written, atomically, only after the rebuild
    succeeds, so a crash never leaves a record vouching for a broken build.

    A rebuild of a catalog that already existed also clears :mod:`ocean_metrics.cache`.
    The cache is keyed on the catalog's definition, not on the data behind it, so a
    model that was rerun to the same file names would otherwise serve the old
    comparisons. The first build from nothing and an up-to-date call never clear it.

    If a file looks unfinished (a run still writing; see :func:`build_kerchunk`), the
    build proceeds without it, a message names it, and no record is written, so the
    next call rebuilds. Pass ``min_age=`` (seconds) to treat recently modified files
    as unfinished.

    Parameters
    ----------
    streams
        Entry name -> files, as for :func:`build_kerchunk`.
    out
        The catalog YAML to write.
    root, grid
        As for :func:`build_kerchunk`.
    refs_dir
        Where the references go. Default ``<out's parent's parent>/refs/<out stem>``,
        so ``catalogs/iceland2.yaml`` gives ``refs/iceland2/``; the per-catalog
        folder keeps generic stream names (``his``) from colliding.
    title, description
        Passed to :func:`build_catalog`.
    catalog_kwargs
        Further keyword arguments for :func:`build_catalog`.
    verbose
        ``False`` silences the messages here and also what the builds print or warn
        (vocabulary summary, skipped unfinished files, duplicate records). Exceptions
        still propagate.
    **kerchunk_kwargs
        Forwarded to :func:`build_kerchunk`.

    Returns
    -------
    pathlib.Path
        ``out``.

    Notes
    -----
    Concurrent calls on the same ``out`` are not guarded against.
    """
    import io
    import json

    out = Path(out).expanduser()
    refs_dir = (
        Path(refs_dir).expanduser()
        if refs_dir is not None
        else out.parent.parent / "refs" / out.stem
    ).resolve()
    resolved = _resolve_streams(streams, root)

    def say(msg: str) -> None:
        if verbose:
            print(f"{out}: {msg}")

    def norm(d):
        return json.loads(json.dumps(d or {}, sort_keys=True, default=repr))

    stamps = {name: _file_stamps(files) for name, files in resolved.items()}
    want = {
        "streams": stamps,
        "grid": _file_stamps([grid])[0] if grid is not None else None,
        "refs": {name: str(refs_dir / f"{name}.parquet") for name in stamps},
        "title": title,
        "description": description,
        "catalog_kwargs": norm(catalog_kwargs),
        "kerchunk_kwargs": norm(kerchunk_kwargs),
    }
    side = Path(str(out) + ".sources.json")
    old = _read_sidecar(out, also_needs=[Path(p) for p in want["refs"].values()])
    n_files = sum(len(v) for v in stamps.values())
    if old == want:
        say(f"up to date ({n_files} files across {len(stamps)} streams)")
        return out

    if not out.exists():
        say("building (no catalog yet)")
    else:
        raw = None
        if old is None:
            try:
                raw = json.loads(side.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raw = None
            except (OSError, ValueError):
                raw = None
        prev = old if old is not None else raw
        changes = _sources_diff(prev, want, grid) if prev is not None else []
        if prev is None:
            say("rebuilding (no record of what it was built from)")
        elif not changes:
            # the record still matches; what it describes is gone (a deleted ref)
            say("rebuilding (a reference it points at is missing)")
        else:
            say("rebuilding, the model output changed:")
            if verbose:
                for line in changes:
                    print(f"{out}: {line}")

    existed = out.exists() or side.exists()
    side.unlink(missing_ok=True)
    _, unfinished = _partition_unfinished(
        [Path(s["path"]) for v in stamps.values() for s in v],
        min_age=kerchunk_kwargs.get("min_age", 0.0),
    )

    with contextlib.ExitStack() as stack:
        if not verbose:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(warnings.catch_warnings())
            warnings.simplefilter("ignore")
        refs = build_kerchunk(
            streams, root=root, grid=grid, out_dir=refs_dir, **kerchunk_kwargs
        )
        build_catalog(
            refs, out, title=title, description=description, **(catalog_kwargs or {})
        )

    if existed:
        from ocean_metrics import cache

        n = cache.clear()
        say(
            f"cleared {n} cached comparison entries "
            "(the cache is keyed on the catalog, not the data)"
        )

    if unfinished:
        for path, why in unfinished.items():
            say(f"{path} looks unfinished ({why}); the next call will rebuild")
    else:
        tmp = side.with_name(side.name + ".tmp")
        tmp.write_text(json.dumps(want, indent=1), encoding="utf-8")
        os.replace(tmp, side)
    return out


def _sources_diff(old: dict, want: dict, grid) -> list[str]:
    """Human-readable differences between a recorded sidecar and ``want``."""
    lines: list[str] = []
    old_streams = old.get("streams") if isinstance(old.get("streams"), dict) else {}
    new_streams = want["streams"]
    for name in new_streams:
        if name not in old_streams:
            lines.append(f"  stream added: {name}")
    for name in old_streams:
        if name not in new_streams:
            lines.append(f"  stream removed: {name}")
    for name, new in new_streams.items():
        if name not in old_streams:
            continue
        try:
            before = {s["path"]: (s["size"], s["mtime_ns"]) for s in old_streams[name]}
        except (TypeError, KeyError):
            lines.append(f"  {name}: record unreadable")
            continue
        after = {s["path"]: (s["size"], s["mtime_ns"]) for s in new}
        for p, stamp in after.items():
            if p not in before:
                lines.append(f"  {name}: added {p}")
            elif before[p] != stamp:
                lines.append(f"  {name}: rewritten {p}")
        for p in before:
            if p not in after:
                lines.append(f"  {name}: removed {p}")
    if old.get("grid") != want["grid"]:
        lines.append(f"  grid changed: {grid}")
    if any(
        old.get(k) != want[k]
        for k in ("refs", "title", "description", "catalog_kwargs", "kerchunk_kwargs")
    ):
        lines.append("  build arguments changed")
    return lines


def add_catalog(
    cat,
    external,
    *,
    probe: bool = True,
    name_map: dict[str, str] | None = None,
    **metadata: Any,
) -> list[str]:
    """Merge every entry of an already-built external intake catalog into ``cat``.

    Now a thin call onto :func:`add_sources`, which accepts a catalog as one of its
    source forms — see :func:`build_catalog` for the one-call version. Kept because
    "merge this catalog into that one" reads better than the general function at the
    call site, and because it returns just the names.

    ``external`` was built by whatever tool knows how to talk to that source
    (``intake_erddap.ERDDAPCatalogReader`` is the motivating case), and nothing here
    knows anything about that protocol: *building* is inherently source-specific,
    *enriching* never is.

    A transient probe read is already re-attempted before ``skip_errors`` retires the
    entry (see :data:`PROBE_RETRIES`) — the pairing that makes a flaky-server sweep
    like CalOOS's land most of its datasets: retry the reads that recover, skip only
    those that truly do not.
    """
    # skip_errors=True preserves this function's long-standing behaviour: a live
    # server sweep always has a few datasets that will not open, and losing the
    # other forty because of them would be useless.
    return list(
        add_sources(
            cat,
            external,
            probe=probe,
            name_map=name_map,
            skip_errors=True,
            **metadata,
        )
    )


def _erddap_variable_attrs(
    reader, server: str, dataset_id: str
) -> dict[str, dict[str, Any]]:
    """Per-variable attributes ERDDAP declares for ``dataset_id``: ``{var: {attr: v}}``.

    Reuses ``intake_erddap``'s own ``TableDAPReader._get_dataset_metadata`` -- one
    ``GET /info/<dataset_id>/index.json``, with ``int``-typed lists such as
    ``flag_values`` already parsed. intake_erddap calls it inside ``_read()`` only to
    validate the requested ``variables`` and then discards the result (nothing lands
    on ``reader.metadata``), so the builder has to ask again: a small second request
    that only happens when no explicit ``qc`` scheme was given. One helper, so a test
    can stand in for the network and so an upstream change (or a public accessor,
    which would also remove the duplicate request) has a single place to land.
    """
    return dict(reader._get_dataset_metadata(server, dataset_id).get("variables") or {})


def _declared_qc_spec(reader, server: str, dataset_id: str, df, qc):
    """Build the ``qc`` spec :func:`add_erddap_source` hands to :func:`_probe`.

    The caller's own spec, filled in from the dataset's declared flag metadata
    where the caller said nothing. An explicit ``scheme`` or ``flag_to_qartod``
    settles the contract and skips the ``/info`` request entirely. Otherwise the
    flag columns actually in ``df`` (the caller's ``flags`` if given, else
    :func:`ocean_metrics.qc.detect_flag_columns`) are looked up in ERDDAP's
    declared attributes and :func:`ocean_metrics.qc.spec_from_declared_flags`
    reads them; whatever it derives goes *under* the caller's keys
    (``{**derived, **qc}`` -- explicit wins value by value, as
    :func:`ocean_metrics.qc.expand_scheme` does). A failure to fetch or parse that
    side-channel metadata warns and derives nothing: it must never fail the
    entry, which still reads fine and then behaves exactly as before this tier
    existed (consensus rule, or recorded-not-applied).
    """
    spec = dict(qc or {})
    if spec.get("scheme") or spec.get("flag_to_qartod"):
        return spec
    from ocean_metrics import qc as _qc
    from ocean_metrics.tabular import split_units

    try:
        attrs = _erddap_variable_attrs(reader, server, dataset_id)
    except Exception as exc:
        warnings.warn(
            f"{dataset_id!r}: could not read ERDDAP's declared flag metadata ({exc}); "
            "falling back to the observed flag values.",
            stacklevel=_stacklevel.find(),
        )
        attrs = {}
    flags_input = spec.get("flags")
    flag_cols = (
        {str(c) for c in flags_input}
        if flags_input is not None
        else set(_qc.detect_flag_columns(df))
    )
    # ERDDAP names the variable bare ("TEMP_QC"); intake_erddap may spell the column
    # with units appended -- match on the units-stripped base, as the probe does.
    by_base = {
        split_units(str(c))[0]: str(c) for c in df.columns if str(c) in flag_cols
    }
    declared = {
        by_base[var]: a
        for var, a in attrs.items()
        if var in by_base
        and isinstance(a, dict)
        and a.get("flag_values") is not None
        and a.get("flag_meanings") is not None
    }
    derived = (
        _qc.spec_from_declared_flags(declared, subject=str(dataset_id))
        if declared
        else None
    )
    merged = {**(derived or {}), **spec}
    return merged or None


def add_erddap_source(
    cat,
    name: str,
    server: str,
    dataset_id: str,
    *,
    variables: list[str] | None = None,
    mask_failed_qartod: bool = True,
    probe: bool = True,
    reader_kwargs: dict[str, Any] | None = None,
    qc: dict[str, Any] | None = None,
    **metadata: Any,
):
    """Add one ERDDAP dataset (a *known* ``dataset_id``) to ``cat``.

    Built via ``intake_erddap.TableDAPReader`` directly — the class that package
    itself provides for exactly this case. ``ERDDAPCatalogReader`` (see
    :func:`add_erddap_catalog`) has no equivalent "give me this one dataset_id" mode
    — it is a search interface (``search_for``/``bbox``/``standard_names``/...), so
    it is the right tool for discovery but an awkward one when you already know
    which dataset you want.

    Probing and metadata go through the same attach step as :func:`add_source`
    (:func:`_attach`): a transient read failure is retried (:data:`PROBE_RETRIES`), a
    table that reads but cannot be probed is kept with a warning, and a caller's
    ``featureType`` is normalized and recorded as declared.

    Parameters
    ----------
    server
        ERDDAP base URL, e.g.
        ``"https://erddap.dataexplorer.oceanobservatories.org/erddap"``.
    dataset_id
        The ERDDAP dataset ID — find one via that server's
        ``/search/index.csv?searchFor=...``.
    variables
        The ERDDAP variables (columns) to request, ``None`` for all of them. This is
        not the ``variables`` metadata key, which the probe derives and which follows
        the merged ``standard_names``. With ``mask_failed_qartod`` each variable's
        ``<name>_qc_agg`` flag column is requested too (a dataset without one simply
        drops it), since a list naming only the data brings no flags back to mask by.
    mask_failed_qartod
        Apply the provider's own QARTOD aggregate flags on read (the default): failed
        observations come back as NaN instead of needing separate QC downstream. As
        in intake-erddap, flags 1 and 2 (good, not evaluated) are kept and 3/4/9 are
        masked -- the contract's ``keep`` is ``["GOOD", "UNKNOWN"]`` unless ``qc``
        sets its own.
        intake-erddap's own masking needs the flag columns in the table and then
        misses them anyway, as its ``"<name> (<units>)"`` data headers never equal
        ``"<name>_qc_agg"``; the flags that come back are masked by
        :mod:`ocean_metrics.qc` through the ``qc`` contract the probe resolves (see
        ``qc`` below).
    probe
        Open the table once to derive extents/axes/variables/featureType and to
        resolve ``qc`` (see :func:`add_source`). A read that fails transiently is
        re-attempted first, and a table that reads but cannot be probed is kept with
        a warning, as above.
    qc
        Provider QC flags for the tabular source -- see :mod:`ocean_metrics.qc` (its
        module docstring is the spec) and :func:`add_source`. Threaded to
        :func:`_probe` separately from ``**metadata`` for the reason :func:`_attach`
        gives: the *resolved* contract is what belongs in the saved entry, not the
        raw spec clobbering it afterwards. Only meaningful with ``probe=True``.

        Where ``qc`` declares no ``scheme``/``flag_to_qartod``, the dataset's own
        declared flag metadata is consulted first: ERDDAP publishes each variable's
        ``flag_values``/``flag_meanings``/``conventions`` at ``/info/<dataset_id>``,
        and :func:`ocean_metrics.qc.spec_from_declared_flags` reads them (OceanSITES
        reference table 2, for instance, *is* the ``"argo"`` scale). That fills in
        what the caller left unsaid -- an explicit ``qc`` still wins key by key --
        and turns the consensus rule's "recorded but NOT applied" into an applied
        contract for a dataset whose observed values alone were ambiguous.
        ``qc={"scheme": ...}`` (or ``flag_to_qartod``) pins it outright and skips
        the extra ``/info`` request.
    **metadata
        Extra metadata; caller values override derived ones -- except
        ``standard_names``, which merges over the probed map instead of replacing it
        (see :func:`add_source`): the caller wins per column and the rest of the
        probed map stays. Its keys are the table's raw column names with the units
        suffix, exactly as the probe records them. Each probed value is that column's
        name with the units removed, which is a CF standard name only where the
        server names its variables by one (PMEL's Station Papa ``TEMP``/``PSAL`` are
        not). So one mislabelled column is corrected with
        ``standard_names={"TEMP (degree_Celsius)": "sea_water_temperature"}``, the
        other columns keeping their probed names. A key naming no column is ignored
        with a warning.
    """
    from intake_erddap.erddap import TableDAPReader

    from ocean_metrics.tabular import is_qc_column

    requested = list(variables) if variables else None
    if requested and mask_failed_qartod:
        # intake-erddap masks only with the flags in the frame, and drops names the
        # dataset lacks -- so ask for every variable's, whether or not it has one
        flags = [f"{v}_qc_agg" for v in requested if not is_qc_column(v)]
        requested += [f for f in flags if f not in requested]
    reader = TableDAPReader(
        server,
        dataset_id,
        variables=requested,
        mask_failed_qartod=mask_failed_qartod,
        **(reader_kwargs or {}),
    )
    reader.metadata.update({"server": server, "dataset_id": dataset_id})

    def resolve_qc(df):
        spec = _declared_qc_spec(reader, server, dataset_id, df, qc)
        if mask_failed_qartod and not (spec or {}).get("keep"):
            from ocean_metrics.qc import detect_flag_columns

            if spec or detect_flag_columns(df):
                # "mask failed" is intake-erddap's rule: keep QARTOD 1 and 2, so a
                # stretch whose tests never ran (qc_agg 2) survives. A caller's keep
                # wins.
                spec = {**(spec or {}), "keep": ["GOOD", "UNKNOWN"]}
        return spec

    return _attach(
        cat,
        name,
        reader,
        probe=probe,
        name_map=None,
        metadata=metadata,
        # the frame the probe reads also serves the declared-flag lookup
        resolve_qc=resolve_qc,
    )


#: The two ARCO chunking layouts Copernicus Marine publishes for each dataset, and how
#: each is surfaced in a catalog: the ``copernicusmarine`` ``service`` value that opens
#: it, the nickname ``suffix`` a user selects by, and the human-facing ``chunking``
#: label recorded in metadata. timeChunked (``arco-time-series``) chunks the full time
#: axis with a small spatial footprint -- fast for a time series at a point/small area;
#: geoChunked (``arco-geo-series``) chunks broad space with few time steps -- fast for
#: maps. See :class:`ocean_metrics.readers.CopernicusMarineReader`.
COPERNICUS_SERVICES: dict[str, dict[str, str]] = {
    "arco-time-series": {"suffix": "timeseries", "chunking": "time-series"},
    "arco-geo-series": {"suffix": "geo", "chunking": "geo"},
}


def add_copernicus_source(
    cat,
    name: str,
    dataset_id: str,
    *,
    services: tuple[str, ...] = ("arco-time-series", "arco-geo-series"),
    dataset_version: str | None = None,
    probe: bool = True,
    reader_kwargs: dict[str, Any] | None = None,
    **metadata: Any,
):
    """Add a Copernicus Marine dataset to ``cat`` — one entry per ARCO chunking layout.

    Copernicus Marine publishes each dataset in two chunkings, and which one you want
    depends on the access pattern, so this adds a *separate, separately-named* entry for
    each requested ``service`` rather than picking one for you. The nickname gains a
    suffix the user selects by — ``"<name>_timeseries"`` (timeChunked; fast time series
    at a point/small area) and ``"<name>_geo"`` (geoChunked; fast spatial maps) — and
    each entry records its layout under the ``chunking`` metadata key (plus ``service``
    and ``dataset_id``) so the choice is visible in ``om.find()`` and the written YAML.

    Each entry is a :class:`ocean_metrics.readers.CopernicusMarineReader`, i.e. every read
    is delegated to ``copernicusmarine.open_dataset`` (authenticated); the anonymous
    store URL cannot be read for data (see that class). Only the stable ``dataset_id``
    is stored — the toolbox resolves the current version at read time — so pass
    ``dataset_version`` only to pin one.

    Parameters
    ----------
    cat, name
        Catalog and the *base* entry name; the service suffix is appended per entry.
    dataset_id
        The Copernicus Marine dataset ID, e.g.
        ``"cmems_obs-oc_glo_bgc-plankton_my_l4-gapfree-multi-4km_P1D"``.
    services
        Which ARCO layouts to add, from :data:`COPERNICUS_SERVICES`. Defaults to both.
        Pass a single-element tuple to add just one.
    probe
        Open each entry once at build time to derive variables/extents (the default).
        This needs ``copernicusmarine`` installed and a valid ``copernicusmarine
        login``, and costs one authenticated open per entry. Set ``False`` to record the
        entry without opening it (no metadata beyond what you pass in).
    reader_kwargs
        Extra keyword arguments forwarded to ``copernicusmarine.open_dataset`` (e.g.
        ``variables=``); ``dataset_id``/``service``/``dataset_version`` are supplied
        here.
    **metadata
        Extra metadata applied to every entry; caller values override derived ones,
        except ``standard_names``, which merges over the probed map (see
        :func:`add_source`).

    Returns
    -------
    dict[str, Any]
        The readers added, keyed by their suffixed entry name.
    """
    added: dict[str, Any] = {}
    for service in services:
        try:
            spec = COPERNICUS_SERVICES[service]
        except KeyError:
            raise ValueError(
                f"unknown Copernicus service {service!r}; expected one of "
                f"{sorted(COPERNICUS_SERVICES)}"
            ) from None
        entry_name = f"{name}_{spec['suffix']}"
        rk: dict[str, Any] = {
            "dataset_id": dataset_id,
            "service": service,
            **(reader_kwargs or {}),
        }
        if dataset_version is not None:
            rk["dataset_version"] = dataset_version
        added[entry_name] = add_source(
            cat,
            entry_name,
            reader="ocean_metrics.readers:CopernicusMarineReader",
            reader_kwargs=rk,
            probe=probe,
            dataset_id=dataset_id,
            service=service,
            chunking=spec["chunking"],
            **metadata,
        )
    return added


# def add_erddap_catalog(
#     cat,
#     server: str,
#     *,
#     mask_failed_qartod: bool = True,
#     probe: bool = True,
#     **search_kwargs: Any,
# ) -> list[str]:
#     """Bulk-discover ERDDAP datasets into ``cat``.

#     A thin call into ``intake_erddap.ERDDAPCatalogReader`` (which builds the
#     catalog) followed by :func:`add_catalog` (which merges and enriches it); see
#     that function's docstring for what "enrich" means here.

#     **No ``search_kwargs`` at all** discovers every dataset the server has
#     (verified: a plain ``add_erddap_catalog(cat, SERVER)`` against OOI's ERDDAP
#     found all ~766 of its datasets, not just one array) — so this is equally "one
#     OOI catalog" or "one Papa catalog", depending only on whether you narrow the
#     search.

#     Parameters
#     ----------
#     **search_kwargs
#         Forwarded to ``ERDDAPCatalogReader`` — most usefully ``search_for=["papa"]``,
#         ``standard_names=[...]``, ``bbox=(...)``, ``start_time=``/``end_time=``. See
#         that class's docstring for the full set. Omit entirely for the whole server.

#     Returns
#     -------
#     list[str]
#         The dataset IDs added.
#     """
#     from intake_erddap.erddap_cat import ERDDAPCatalogReader

#     discovered = ERDDAPCatalogReader(
#         server, mask_failed_qartod=mask_failed_qartod, **search_kwargs
#     ).read()
#     return add_catalog(cat, discovered, probe=probe)
