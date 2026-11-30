# Kerchunk references

A kerchunk reference turns thousands of files into **one** catalog entry. It stores
*(file, offset, length)* byte ranges for every storage chunk, plus the metadata to read them
as one dataset, so nothing is copied, rechunked or recompressed. This page covers building
references (local and remote), what limits them, and how they are read.

## Build a reference

```python
from ocean_metrics.build import make_kerchunk

make_kerchunk(sorted(run_dir.glob("output_his.*.nc")), "refs/his.parquet", grid=GRID)
```

`make_kerchunk` takes a list of local paths or `http(s)://` URLs for **one** output stream
(files with different variable sets must be built separately). `concat_dim` and
`loadable_variables` are detected from the first file. `grid=` merges a static grid file in,
so the store carries lon/lat and needs no companion file. The output format follows the
extension, `.json` or `.parquet`.

```python
urls = [f"{base}/AQUA_MODIS.{d}.L3m.DAY.CHL.chlor_a.9km.nc" for d in days]
make_kerchunk(urls, out="modis_daily_chl.json")
```

To build several streams at once, `build_kerchunk` takes `{name: files}` and returns the
`{name: reference}` dict that `build_catalog` takes:

```python
from ocean_metrics.build import build_catalog, build_kerchunk

refs = build_kerchunk({"GOM_bgc": "output_bgc.*.nc", "GOM_his": "output_his.*.nc"},
                      root=run_dir, grid=GRID)
refs |= build_kerchunk({"GOM_rst": "output_rst.*.nc"}, root=run_dir, grid=GRID,
                       keep="latest-per-file")      # restarts hold several records per file
build_catalog(refs, "catalogs/gom.yaml", title="GOM offline run")
```

Useful options:

| Option | Effect |
|---|---|
| `keep` | what to do when timestamps repeat after concatenating: `"last"` (default, a rerun supersedes what it restarted from), `"first"`, `"unique"` (raise if repeats disagree), `"all"`, `"latest-per-file"` (restart files) |
| `min_age` | skip files modified in the last `min_age` seconds |
| `subchunk`, `target_chunk_mb` | split oversized uncompressed chunks; see [below](#chunk-size) |
| `fmt` | `"json"` or `"parquet"`, overriding the extension |

It is safe to point at a run that is still writing output. A file that fails to open
(empty, truncated, header not yet written) is skipped with a warning naming it, and the
reference is built from what is readable. References are *inputs* to the catalog, which
points at them by path, so keep them somewhere that outlives it, not in the cache.

## Remote files need byte ranges

Kerchunk later re-reads the byte ranges it recorded, so the server must serve the **raw file
over HTTP range requests** (`Accept-Ranges: bytes`, `206 Partial Content`).

| Source | `xr.open_dataset` | kerchunk |
|---|---|---|
| local path | works | works |
| HTTPS server honoring ranges | works | works |
| S3 / GCS / Azure object store | works | works |
| OPeNDAP / DAP endpoint | works | **no** |
| host that refuses ranges | works | **no** |

An OPeNDAP endpoint never qualifies: DAP is a query protocol where the server computes each
response, so there is no stable byte layout to point at. A host can also refuse ranges
outright, which is more common and easy to mistake for an OPeNDAP problem. NASA's OB.DAAC
(`oceandata.sci.gsfc.nasa.gov`) answers `416 Range Not Satisfiable` for every URL, even its
HTML homepage, so no URL on that host can be kerchunked, authenticated or not. When an
archive refuses ranges, either download once and kerchunk locally, or use a cloud copy of
the same data (object stores serve ranges by definition).

**Check a server before a long build.** It takes thirty seconds:

```python
import obstore
from obstore.store import HTTPStore

store = HTTPStore.from_url(base)
print(obstore.head(store, name)["size"])                              # reachable at all?
print(len(bytes(obstore.get_range(store, name, start=0, end=100))))   # 100 means ranges work
```

If the second line raises `RangeNotSupported` or returns the whole file, kerchunk will not
work against that server however the reference is built. Where a host needs authentication,
`HTTPStore` carries headers:
`HTTPStore.from_url(base, client_options={"default_headers": {"Authorization": f"Bearer {token}"}})`.
Plain `http://` URLs are allowed automatically (`allow_http`), since the underlying library
refuses non-TLS URLs by default with an error that names neither HTTP nor the option.

## JSON or parquet

Both read back reliably. Parquet is the better target for very large references (JSON holds
every chunk record in memory); for a few thousand daily files JSON is fine. On one year of a
multi-decade hourly record the two read at the same speed and parquet opens faster.

If you open a parquet reference yourself with
`xr.open_dataset(..., engine="kerchunk")` you may hit an intermittent
`TypeError: boolean value of NA is ambiguous`. With no `remote_protocol`, fsspec scans the
references to guess one, and under pandas 3 a missing-chunk row reads back as `pd.NA`. Which
row it hits first depends on the hash seed, so a given seed always fails or always passes.
Either pass `storage_options={"remote_protocol": "file"}` (or `"https"`, `"s3"`, to match where
the data is), or open through the package's own opener, which works the protocol out from where
the chunks live:

```python
from ocean_metrics.build import open_reference

ds = open_reference("refs/his.parquet")
```

`om.read` and catalog builds already use it. Parquet stores written by an older version
carry padding rows that make the failure likelier; rebuild them.

## Chunk size

A reference does not choose a chunk shape. It records whatever the source files have. ROMS
writes one time record per file with the full water column, so a variable of shape
`(time, s_rho, eta_rho, xi_rho)` with 100 levels becomes **one chunk of about 1.3 GiB per time
step**. That storage chunk is the unit of I/O and decompression: any read fetches and decodes
whole chunks, so reading or reducing it pulls the whole thing into memory.

`make_kerchunk` splits the manifest itself, which is possible because an **uncompressed**
chunk's bytes are one contiguous run: once a leading axis (time, typically) is down to one
chunk, the next axis (the vertical) is contiguous too and can be cut into byte-range
sub-chunks with no data movement. It is on by default (`target_chunk_mb=128`, leading
dimensions only, never the horizontal) or explicit:

```python
make_kerchunk(files, "refs/gom_bgc.parquet", grid=GRID, subchunk={"s_rho": 5})
# (1, 100, 962, 1858) float64 (1.33 GiB) -> (1, 5, 962, 1858) (~68 MB)
```

Values are byte-identical either way; only the read granularity changes. A bad request
(wrong divisor, a dimension that is not outermost) raises instead of being skipped.

**This does not work on compressed output.** A compressed chunk is the unit its codec
decompresses, so `subchunk=` and `target_chunk_mb` leave a compressed variable's chunks as
stored, with a warning that names it. If future output is written compressed, choose the
chunk shape **when the file is written** (something like `(1, 5-10 levels, full eta, full
xi)`). A file already written with oversized compressed chunks can be repacked
(`nccopy -c ocean_time/1,s_rho/5,... -d 4`, or `h5repack`) at the cost of rewriting it once.

## How references are read, and how fast

A reference changes how a dataset is *opened*, not the bytes or the decompression. Reading
the same compressed chunks costs the same either way. What differs is everything around that
work, so how a reference is opened decides the speed.

- **One dask layer.** The package opens references through `build.open_reference` with a
  single dask layer chunked at the storage chunks. Stacking a second layer (opening with
  `engine="kerchunk", chunks={}`) makes every outer task compute over a graph of every
  storage chunk in the record. On a 26-year hourly CIOFS3 record that cost 0.3 to 1.1 s per
  chunk, and it was the whole reason reading it through a reference seemed about 30 times
  slower than reading the netCDF files. With one layer the same reference was the fastest way
  to read a point time series on every storage tested: local SSD, GlusterFS, GPFS and S3
  (18 to 42 ms per chunk against 92 to 97 ms with `netCDF4` on the daily files, on the
  GlusterFS machine).
- **Why a reference wins.** zarr fetches and decodes many chunks concurrently, while a
  netCDF reader handles them one at a time. A reference also opens in 0.2 to 1.5 s, where
  opening the 9,374 daily files it indexes costs about 0.15 s each, roughly 23 minutes before
  any data is read. On S3 a single file takes about 11 s to open, and a day of hourly data
  read 9 to 38 times faster through a reference.
- **Time blocks are opt-in.** On high-latency storage (a GPFS read of about 0.45 s each) the
  number of reads in flight decides the speed, and dask chunks spanning about 24 time steps
  were fastest for a long contiguous point series (28 ms per chunk, against 90 to 100 ms for
  plain zarr and 127 to 236 ms for `netCDF4`). `chunks="time_blocks"` in a catalog entry's
  `reader_kwargs` asks for blocks of about 256 MiB (set `ocean_metrics.build.KERCHUNK_CHUNK_BYTES` to change the target, for example on a small-memory machine). It is not the default, because ROMS
  standardization masks land with `.where(mask_rho)` before any time selection, and dask
  loads every block it touches whole: one full-field step read 1.07 GB instead of 47 MiB on a
  synthetic 26-year store, and three scattered steps read 3.2 GB instead of 139 MiB. Use it
  only for a long contiguous point series on slow storage.

| Situation | Faster route |
|---|---|
| opening a long multi-file record | the reference (one index read against N metadata parses) |
| point time series from compressed files, with one dask layer or none | the reference, 2 to 4 times faster than `netCDF4` cold on GlusterFS and 4 to 8 times on GPFS |
| a full-field snapshot at a few times | the reference opened lazily, without dask: dask's per-compute graph cost dominates when few chunks are read |
| files on S3 or HTTP | the reference, by a wide margin |
| uncompressed files with large chunks (a whole 2-D field per chunk), a small window, a long record on cold or remote storage | possibly the files: a reference fetches the whole chunk (14 MB per step on one 2-D product), where a netCDF reader can fetch just the box. On a short record no difference was measured |

Two cautions from the measurements. The gain from fixing the nested layers grows with record
length, so a 144-step record has almost none to remove; and after the fix the floor is
decompression (about 40 to 45 ms per chunk on GlusterFS), so heavy, repeated multi-year
station work is best served by a time-series-chunked copy (zarr or icechunk, chunked like
`(8760, 30, 32, 32)`), which is the only route below that floor.

CNES's [`chunkindex`](https://github.com/CNES/netCDFchunkindex) (a sidecar index for
decompressing part of a compressed chunk) and dask's expression arrays (`dask-array`)
remove other costs but are standalone or process-wide changes at an early version; they are
worth watching, not depending on.
