# Native Zarr I/O for Iris

> **This is a living document.** §12 is the single progress record for the
> programme — pull request states, open questions and the decision log. Update
> §12 as work lands; do not track status anywhere else. The table below is a
> summary of §12.1 and nothing more, so it moves when §12.1 moves: a reader
> who stops at the header must not be told something §12 contradicts.

| | |
|---|---|
| **Phase** | In delivery |
| **Progress** | All nine feature PRs merged into `brownfield`; the whole-branch audit actioned in [#7354](https://github.com/SciTools/iris/pull/7354); merge-back open as [#7309](https://github.com/SciTools/iris/pull/7309) — see §12.1 |
| **Next action** | The merge-back — see §12.1 |
| **Blocked on** | Nothing |
| **Branch** | `zarr-io-design` on `bjlittle/iris`, targeting `SciTools/iris:brownfield` |
| **Delivery** | Nine pull requests into `brownfield`, then one merge-back into `main` — §5 |
| **Resolves** | SciTools/iris#6977, #6979, #6980 — at merge-back, not before |

**Created:** 2026-09-21 · **Last updated:** 2026-10-28 (see §12.6)
**Baseline:** `brownfield` at `b0ab90b98`, Iris `3.17.0.dev4`
**Verified against:** zarr-python 3.4.0, numcodecs 0.16.5, Python 3.13,
dask 2026.7.1, xarray 2026.7.0

Line references in this document are accurate as of the baseline commit.
Claims marked **[verified]** were checked by running code against the versions
above; everything else is read from source or specification.

---

## 1. Summary

Iris can already read and write Zarr, but only through the netCDF-c NCZarr
driver, which implements the **Zarr version 2** specification and writes scalar
variables as length-one arrays. This document specifies **native Zarr support**
built on zarr-python: reading Zarr version 2 and version 3 stores, and writing
version 3 stores.

The work is structured as nine pull requests against the `brownfield` branch.
Four of them are behaviour-preserving refactors that promote
`iris.fileformats.cf` to a package and extract the format-agnostic CF machinery
out of `iris.fileformats.netcdf`; four add user-visible Zarr capability, or
change behaviour, on top; the last changes prose only. No pull request both
moves code and changes behaviour.

The central design move is a `CFDataset` abstraction: a narrow, explicit
interface describing what a CF-conforming array store must provide, with one
implementation per backend. The CF variable classes, the loader and the saver
are rewritten against that interface instead of against the netCDF4 Python API.

Every rule in §4 is derived from the Zarr and CF specifications. Real published
stores are cited as evidence that a code path will be exercised, and where such
a store is non-conforming it is named as a malformation and handled with a
warning — never by bending the reader to fit one publisher's files.

Where the two specifications are silent and an established *de-facto*
convention has filled the gap, that is a third case, distinct from both a
specification rule and a publisher's mistake — and misreading it as the latter
is its own failure mode (§4.4, `_FillValue`). Such a convention is adopted only
when it is named, its source cited, and the cost of ignoring it stated. The
test of one is whether an independent reader depends on it, not whether a file
happens to contain it.

---

## 2. What exists today

### 2.1 The CF layer reaches straight into netCDF4

`lib/iris/fileformats/cf.py` (1721 lines) classifies the variables in a file
into `CFDataVariable`, `CFCoordinateVariable`, `CFGridMappingVariable` and so
on. It is nominally format-agnostic, but in practice it calls netCDF4 directly:

- `CFVariable.__init__` (cf.py:92-118) calls `data.ncattrs()` and
  `data.group().filepath()`.
- `CFVariable.__getattr__` (cf.py:198-206) forwards every unknown attribute to
  the underlying netCDF4 variable, conflating **properties** (`shape`, `dtype`,
  `dimensions`) with **CF attributes** (`standard_name`, `units`). It caches the
  result onto the instance, so the touch-tracking used by `cf_attrs_used()`
  registers only the first access.
- `CFReader.__init__` (cf.py:1336) branches on `self._dataset.file_format`, and
  (cf.py:1356) calls `set_auto_chartostring(False)`.

Across `cf.py`, `_nc_load_rules/` and `netcdf/`, there are 86 `getattr(cf_*`
or `hasattr(cf_*` call sites and 57 direct uses of netCDF-only APIs
(`ncattrs`, `getncattr`, `setncattr`, `chunking()`, `file_format`).

### 2.2 The loader and saver are generic code shaped around netCDF

`netcdf/loader.py` (979 lines) and `netcdf/saver.py` (3190 lines) are mostly CF
logic. The genuinely netCDF-specific parts are small and identifiable:

| Module | netCDF-only content |
|---|---|
| `loader.py` | `_get_cf_var_data` chunking and proxy selection; VLEN handling; `_bytecoding_datasets` string machinery |
| `saver.py` | dataset open/close; `_setncattr`; `_create_cf_dimensions`; `_create_generic_cf_array_var`; write proxies; `_dask_locks` |

Everything else — `CFNameCoordMap`, `_get_dim_names`, `_add_aux_coords`,
`_add_cell_measures`, `_add_aux_factories`, `_create_cf_grid_mapping`, the CF
constant tables, `ChunkControl` — is format-agnostic and currently
unreachable from any other format.

### 2.3 The load and save chain assumes a single seekable file

A Zarr store is a **directory**, or a URL. Both break the existing chain:

- `iris.io.load_files` (io/__init__.py:241) does `open(fn, "rb")` on every path,
  which raises `IsADirectoryError` for a store.
- `iris.io.expand_filespecs` (io/__init__.py:196-199) calls
  `Path(fn.removeprefix("//")).expanduser().absolute()` on every spec, which
  mangles `s3://bucket/data.zarr` into `/<cwd>/s3:/bucket/data.zarr`.
- `iris.loading._generate_cubes` (loading.py:110) raises
  `ValueError("Iris cannot handle the URI scheme: %s")` for any scheme that is
  not `file`, `http`, `https`, `nczarr` or `data`.
- `iris.io.save` (io/__init__.py:530) sends a `CubeList` to a per-cube append
  loop unless `"iris.fileformats.netcdf" in saver.__module__`.
- `iris.mesh.load_meshes` carries a second copy of the same scheme dispatch in
  `netcdf/ugrid_load.py:156-183`.

### 2.4 Zarr facts that shape the design

All **[verified]** against zarr-python 3.4.0:

- Version 3 arrays carry `metadata.dimension_names` as a tuple. Version 2
  arrays have no such field; zarr-python raises `ValueError("Zarr format 2
  arrays do not support dimension names.")` if you try. Version 2 stores use
  the xarray convention of an `_ARRAY_DIMENSIONS` attribute holding a list.
- Scalar arrays have `shape == ()` and `dimension_names is None`.
- Attributes are JSON. NumPy scalars, NumPy arrays, `bytes` and `numpy.int64`
  all raise `TypeError: Object of type ... is not JSON serializable`. Python
  floats, ints, strings, lists and `numpy.str_` are accepted. A failed
  assignment leaves the in-memory attributes mapping dirty, so every later
  write to that mapping fails with the **first** error, not its own. Iris never
  reaches that state, because §4.5 converts every value *before* handing it to
  zarr, so a value zarr would reject is caught by Iris and reported against its
  own attribute name. The dirty mapping is a zarr-python defect worth reporting
  upstream rather than a constraint Iris has to design around.
- `float("nan")` is accepted and round-trips, written as the bare token `NaN`,
  which is not valid strict JSON. Python's own `json` module writes and reads
  that token by default — `allow_nan=True` on both `dump` and `load`, and
  turning it off takes a deliberate argument — so the round trip holds for any
  Python reader. It is a reader that is strict, or not Python, that would
  reject it; §6's cross-reader conformance test is what covers that.
- Reads return a plain `numpy.ndarray`. Zarr applies **no** masking and **no**
  `scale_factor`/`add_offset` handling; netCDF4 does both automatically.
- `zarr.Array` is picklable, and `dask.array.from_zarr` produces an unmasked
  `numpy.ndarray` dask meta.
- `zarr.consolidate_metadata` warns that consolidated metadata is not part of
  the version 3 specification.

Further facts come from the Zarr *specifications* rather than from
zarr-python, and they set the boundary between what Iris must support and what
Iris must merely defend against:

- An attribute value is **an arbitrary JSON literal**. Nested objects and
  arrays are legal Zarr. CF's attribute model is flat scalars, strings and
  one-dimensional numeric vectors, so any conforming Zarr store may carry
  attributes that CF cannot express.
- **`dimension_names` is optional, its entries may be null, and a name carries
  no guarantee outside its own array.** The version 3 core specification says
  the field "must be an array of strings or null objects with the same length
  as `shape`", that "an unnamed dimension is indicated by the null object",
  that "it is recommended but not required that all non-null dimension names
  are distinct" within one array, and that it "does not place any restrictions
  on the use of the same dimension name across multiple arrays within the same
  Zarr hierarchy". Every one of those is a case a conforming store may present,
  so none of them may be an error. §4.4 sets out the contract that follows.
- An array's `fill_value` is a **required** version 3 metadata field. For a
  float the permitted encodings are a JSON number, `"NaN"`, `"Infinity"`,
  `"-Infinity"`, or the hex string form `"0xYYYYYYYY"`; base64 is not among
  them. CF's `_FillValue` is an *optional attribute*. These are two different
  things, and the design reconciles them rather than conflating them.
- **`fill_value` says what unwritten storage reads as. It does not say the
  value is missing.** The two are easy to conflate and the conflation is
  destructive: zarr-python defaults `fill_value` to **zero** — `np.int16(0)`
  for `int16`, `np.float32(0.0)` for `float32`, on both version 2 and version
  3 **[verified]**. Treating it as a CF missing-value sentinel masks every
  valid zero in an array that simply never specified one. And because the
  field is *required* on version 3, there is no "array without a usable
  `fill_value`" case for a CF attribute to fall back into. §4.4 sets the
  precedence accordingly.

---

## 3. Constraints and decisions taken

These were agreed before design and are not revisited here.

| Decision | Choice |
|---|---|
| Dependency | `zarr` is **optional** and lazily imported. Absent, Zarr tests skip and Zarr use raises a clear `ImportError`. |
| Module layout | Extract the format-agnostic CF machinery out of `fileformats/netcdf/` into generic siblings. |
| Write support | **Version 3 only**, but the saver must be shaped so version 2 write is a later, small addition. |
| Read support | **Version 2 and version 3.** |
| Deprecation | Relocated public names keep working and warn on use. |
| Remote stores | URLs are passed through to zarr-python. Iris adds no dependency and handles no credentials. |
| Groups | Root group by default; a `group=` keyword selects another, on both load and save. |
| Real-world data | NOAA GFS from dynamical.org, and ESA EOPF Sentinel Zarr samples. |

One further constraint comes from the repository's own agent rules
(`lib/iris/AGENTS.md`): identifiers are never constructed at runtime, because
exact text search is how both agents and newcomers find code. The design
honours this; where it cannot, it says so.

---

## 4. Design

### 4.1 Module layout

`iris.fileformats.cf` becomes a **package**. It is where all format-agnostic
CF machinery ends up, and a flat module cannot hold a dataset abstraction, a
loader and a saver alongside 1721 lines of variable classification.

```
lib/iris/fileformats/
    cf/
        __init__.py      # public surface: re-exports + __all__, nothing else
        dataset.py       # NEW  CFDataset / CFDatasetVariable
        loader.py        # NEW  generic CF -> Cube  (from netcdf/loader.py)
        saver.py         # NEW  generic Cube -> CF  (from netcdf/saver.py)
        _variables.py    # every CFVariable subclass, classic and UGRID (was cf.py)
        _group.py        # CFGroup                                      (was cf.py)
        _reader.py       # CFReader                                     (was cf.py)
    netcdf/
        _dataset.py      # NEW  NetCDFDataset, NetCDFDatasetVariable
        loader.py        # netCDF load_cubes + deprecating aliases
        saver.py         # netCDF Saver, save, save_mesh
        ...              # _thread_safe_nc, _bytecoding_datasets, _dask_locks unchanged
    zarr/
        __init__.py      # NEW  public: load_cubes, save, Saver
        _dataset.py      # NEW  ZarrDataset, ZarrDatasetVariable
        _decode.py       # NEW  CF masking and unpacking that netCDF4 does for free
        _encode.py       # NEW  CF packing and attribute conversion that netCDF4 does for free
        loader.py        # NEW
        saver.py         # NEW
```

Every public name that `iris.fileformats.cf` exports today is re-exported from
`__init__.py`, so `from iris.fileformats.cf import CFReader` is unaffected and
no deprecation is needed for the move itself. This is the shape `iris.mesh`
already has: a 36-line `__init__.py` over `components.py` and `utils.py`.

The private split cuts at the three seams already in `cf.py`, each of which
is a different kind of thing: the variable classifiers (cf.py:78-1116), the
`CFGroup` mapping that collects them (cf.py:1117-1280) and the `CFReader`
that drives the whole thing (cf.py:1281-1721). That gives `_variables.py` at
roughly 1120 lines, `_group.py` at 180 and `_reader.py` at 460.

`_variables.py` sits just over the ~1000-line aim in `lib/iris/AGENTS.md`,
and stays there deliberately. Do not split the three `CFUGrid*` classes into a
fourth module to get under the number; that is a line count in search of a
rationale. The UGRID classes are not a separate
concern from the classic ones — they are `CFVariable` subclasses with the
same shape (`cf_identity`, `cf_identities`, a classmethod `identify`), doing
the same job of classifying a CF-netCDF variable by its attributes.
`CFReader._variable_types` lists all ten in one tuple (cf.py:1291-1302);
`CFGroup.non_data_variable_names` enumerates `connectivities`, `ugrid_coords`
and `meshes` alongside `bounds`, `labels` and `cell_measures`; and the
module-private `_is_str_dtype` (cf.py:78) is called from both sets, so the
split would export a private helper across a module boundary to buy nothing.
The `iris.mesh` analogy does not hold either: that package holds cube-level
data-model objects, whereas these are variable classifiers doing the work of
`CFAuxiliaryCoordinateVariable`. `lib/iris/AGENTS.md` settles it — *"Cohesion
wins. Do not fragment into micro-modules purely to shrink files."*

The re-export layer in `__init__.py` is the ordinary Iris pattern, not a
concession. `iris.mesh` re-exports from four modules, two of them in a
different subtree entirely (`iris.fileformats.netcdf.saver`,
`iris.fileformats.netcdf.ugrid_load`), so that users import `MeshXY` and
`save_mesh` from one place. Surfacing objects where users expect them is a
genuine convenience, and it is what leaves the private file layout free to
change. `lib/iris/AGENTS.md` says so explicitly; its "do not add indirection"
rule governs implementation layers, not API surface.

The re-exports are verbatim and static — `from ._reader import CFReader`, name
for name, gathered into `__all__` — so `class CFReader` still finds the
definition in one grep. No renaming, no conditional imports, no logic in
`__init__.py`.

`_variables.py`, `_group.py` and `_reader.py` are private because
they are a file layout, not an API. Third-party code that reaches past
`iris.fileformats.cf` into a submodule is reaching into the split itself, which
is exactly the thing that should stay free to move.

`iris.fileformats.zarr` shadows the third-party `zarr` distribution by name.
Absolute imports mean `import zarr` inside that package still resolves to the
third-party one; xarray has the same arrangement. The package docstring says so.

### 4.2 The `CFDataset` interface

`cf/dataset.py` defines two abstract classes. They are small — only what the
CF variable classes, `cf/loader.py` and `cf/saver.py` actually need — but they
are **complete in their own terms**. The interface describes what a
CF-conforming array store is, not what netCDF and Zarr happen to have in
common, and nothing above it may reason about which implementation it holds.

```python
class CFDatasetVariable(ABC):
    """One named array in a CF-conforming dataset."""
    name: str
    location: str                      # the dataset's path or URL; F2
    format: str                        # the concrete format; see below
    dimensions: tuple[str | None, ...] # None where unnamed; 4.4
    shape: tuple[int, ...]
    dtype: np.dtype
    size: int
    fill_value: Any | None
    chunking: tuple[int, ...] | None   # None when the store is unchunked
    storage_settings: Mapping[str, Any]        # backend storage settings; see below
    attributes: MutableMapping[str, Any]   # materialised once

    def __getitem__(self, keys) -> np.ndarray: ...
    def __setitem__(self, keys, values) -> None: ...
    def __len__(self) -> int: ...       # defaults to self.shape[0]; F5
    ndim: int                           # defaults to len(self.shape)

    def write_handle(self) -> Any: ...  # picklable __setitem__ target; see 4.5
    def deprecated_netcdf_member(self, name: str) -> Any: ...   # see 4.3


class CFDataset(ABC):
    """A CF-conforming array store, open for reading or writing."""
    location: str                       # path or URL, for messages and proxies
    format: str                         # the concrete format; see below
    mode: str                           # "r" | "r+" | "a" | "w" | "w-"; 4.5
    closed: bool                        # F3
    variables: Mapping[str, CFDatasetVariable]
    dimensions: Mapping[str, int]
    storage_settings: Mapping[str, Any]         # backend store settings; see below
    attributes: MutableMapping[str, Any]

    def create_dimension(self, name: str, size: int | None) -> None: ...
    def create_variable(self, name, dtype, dimensions=(), *,
                        fill_value=None, **storage_settings) -> CFDatasetVariable: ...
    def supports_dtype(self, dtype: np.dtype) -> bool: ...   # see below
    def sync(self) -> None: ...
    def finalise(self) -> None: ...     # one-shot; NOT part of close()
    def close(self) -> None: ...

    def __enter__(self) -> "CFDataset": ...     # returns self; concrete
    def __exit__(self, *exc_info) -> None: ...  # calls close(); concrete
```

#### The interface is not a two-backend intersection

A third backend is not planned, but the interface is written so that one would
not require it to change shape, and so that a reader can understand it without
knowing what implements it. Two rules follow, and they bind the loader and the
saver as much as the dataset classes:

- **No code above `cf/dataset.py` tests the implementation type.** No
  `isinstance`, no checking a class name, no `hasattr` probe standing in for
  one. Where generic code needs to behave differently, the difference is a
  declared member that every implementation answers — which is a contract, so
  a fourth implementation satisfies it by implementing it rather than by
  inheriting from the right class.
- **Where the generic layer needs a capability, it asks for the capability,
  not the format.** `format` is for messages, diagnostics and the user; it is
  not a branch key.

`supports_dtype` is the first case and the reason the rule is written down.
`saver.py:1479` and `:1500` today ask
`self._dataset.dataset.file_format in ("NETCDF3_CLASSIC", "NETCDF3_64BIT",
"NETCDF4_CLASSIC")` before deciding whether an `int64` or unsigned value must
be cast down to `int32`. That is a netCDF question with a netCDF answer, and
it sits in code PR 5 relocates to `cf/saver.py`, where it would become generic
code naming netCDF format strings. The question it is really asking is "can
this store hold this dtype?", so that is what the interface offers.
`NetCDFDataset` answers it from `file_format`; `ZarrDataset` answers `True`
for every dtype Zarr has a data type for. The error message that follows
names `format`, so the user still reads `NETCDF3_CLASSIC`.

**The question is narrower than it looks, so `ZarrDataset` answers `True`
and stops.** `_ensure_valid_dtype` is the only generic caller, and it asks
only about `int64` and the unsigned integers — the types a netCDF 3 file has
no room for. Zarr has a data type for every one of them, so nothing is ever
narrowed for a Zarr store. A dtype Zarr genuinely cannot hold is refused by
zarr-python inside `create_variable`, with a `ValueError` naming the dtype,
and the group is left as it was **[verified]**.

Answering the wider question here as well would mean Iris keeping a second
table of what zarr-python can store. That was tried, and it was wrong in
both directions: it refused `datetime64`, an ordinary structured dtype, a
zero-length `U0` and an eight-byte void, all of which zarr-python stores
**[verified]**, while no saver ever asked about any of them. A table like
that also goes stale as zarr-python gains data types, and nothing checks it.

**Byte order is taken out of the question by `create_variable`.** A Zarr
array is created in the platform's own byte order whatever order it was
asked for, and NumPy converts on assignment, so the values stored are the
caller's and only the layout is the store's. Zarr version 3 has no
big-endian data type: endianness lives in the `bytes` codec, which
zarr-python leaves at `little`, so asking for `>f4` writes the same store as
asking for `<f4` and only the returned `zarr.Array` object remembers the
difference **[verified]**. Taking the caller's order literally would
therefore leave `ZarrDatasetVariable.dtype` reporting an endianness the
store does not have. The netCDF saver already gives this data the same
answer — a `>f4` cube is `float32` in the file it writes **[verified]** — so
the Zarr path is matching it, not inventing a second rule. A PP or GRIB load
hands the saver big-endian arrays, so this is ordinary Iris data.

#### `format` and `storage_settings`

`format` names the concrete format an implementation provides — `"NETCDF4"`,
`"NETCDF3_CLASSIC"`, `"ZARR_V2"`, `"ZARR_V3"`. Some parts of the loader and
the saver legitimately need to *say* which format they are working with, in a
warning, an error or a `LOAD_PROBLEMS` record, and reconstructing that from
the class is exactly the type test the rule above forbids. On a variable it
repeats its dataset's value, for the same reason `location` does: so a
variable can answer for itself without a back-reference.

`storage_settings` is the open-ended bag of backend storage settings: what
`create_variable` was given on write, and what the store actually holds on
read — `zlib`, `complevel`, `chunksizes` for netCDF; `compressors`, `filters`,
`serializer`, `chunks`, `shards`, `zarr_format` for Zarr. The three codec keys
are zarr-python's own `Array` properties rather than raw metadata fields,
because the metadata spells compression differently on each store version —
version 3 has `codecs`, version 2 has `compressor` and `filters` — and a
caller reading this mapping should not have to establish which version wrote
an array before it knows which key to read. `serializer` is `None` on version
2, which has no such concept. Its keys are backend-specific by nature and
the generic layer never constructs or interprets them, but it must be
*readable*, because a format-aware caller — a benchmark, a round trip that
preserves chunking, a user asking why a load is slow — otherwise has to reach
through to the underlying `zarr.Array` or `netCDF4.Variable` to find out, and
that is the abstraction leaking at exactly the point it is supposed to hold.

It overlaps `chunking` deliberately and they are not duplicates. `chunking` is
what generic code depends on: it is typed, it is guaranteed present on every implementation,
and §4.4's chunk calculation reads it. `storage_settings["chunks"]` is a backend's own
spelling of its own settings, which generic code must never depend on.

Three members exist only to keep multi-process writing reachable later, and
are explained in §4.5: `write_handle`, `mode` and `finalise`. They cost
almost nothing now — `mode` is a string the implementations already track
internally, `write_handle` returns `self` for Zarr, and `finalise` is a no-op
for netCDF — and their absence is what would force a breaking interface
change later. `finalise` is defined but not yet called: PR 2 left
`Saver.__exit__` alone rather than guess at an ordering only Zarr can
exercise, and PR 6 wires it.

`attributes` is materialised once and does *not* track reads. Tracking is a
`CFVariable` concern, because `CFReader` builds a second `CFVariable` over
the same backing variable when it promotes one, and the two must keep
independent read sets (§4.3). `CFDatasetVariable.attributes` is therefore a
plain mapping, and `CFVariable.attributes` is a tracking view over it. The
view's class, `TrackedAttributes`, lives in `cf/dataset.py` beside the two
abstract classes, because it is part of the same contract.

`location` repeats `CFDataset.location` on the variable so that a variable
can name its own file without a back-reference to its dataset. Two things
depend on it: it is the `path` of a read proxy, and so part of the dask
array cache key, and it is what `LOAD_PROBLEMS.record()` reports.

`closed` is on the interface because `Saver.complete()` has to refuse to run
until the file is released, and `isopen()` is netCDF vocabulary. A dataset
the caller opened is closed by the caller, so an implementation answers from
the store where it can, not only from its own flag.

`create_dimension` accepts `size=None` to request an unlimited dimension; a
store with no such concept raises. `create_variable`'s `dimensions` defaults
to `()`, because grid-mapping variables are scalar.

The split that matters is `attributes` versus everything else. Today
`cf_var.units` might be a CF attribute or a netCDF property and the caller
cannot tell. After this change, CF attributes are only ever reached through
`.attributes`, and properties are named fields.

`create_variable` takes `**storage_settings` against the general rule about keyword
passthrough, because the accepted keys are backend-specific by nature
(`zlib`/`complevel`/`chunksizes` for netCDF, `compressors`/`chunks`/`shards`
for Zarr). Each implementation documents its own accepted keys, and
`cf/saver.py` never constructs them. What it is given is retained and surfaced
on `CFDatasetVariable.storage_settings`, so create-time configuration is readable
afterwards rather than write-only.

### 4.3 `CFVariable.__getattr__` and backwards compatibility

`CFVariable.__getattr__` (cf.py:198) does two unrelated jobs today, and the
refactor separates them. Counting what reaches it from inside Iris:

| Reached via `__getattr__` | Count | Job |
|---|---|---|
| `.dimensions` | 28 | proxy the backing netCDF4 variable |
| `.shape` | 11 | proxy |
| `.dtype` | 11 | proxy |
| `.getncattr` | 6 | proxy |
| `.size`, `.group`, `.chunking` | 7 | proxy |
| CF attribute names (`units`, `bounds`, `coordinates`, ...) | the rest | open-ended data |

`self.getncattr(attr)` at cf.py:223 is the clearest case: `CFVariable` does not
define `getncattr`, so the call resolves through `__getattr__` onto the netCDF4
object. Everything in the "proxy" rows is exactly what `CFDatasetVariable`
(§4.2) declares explicitly and typed, so the refactor does not have to defend
`__getattr__` - it shrinks it to the one job that justifies it.

**The surviving job is legitimate but is not kept.** CF attributes are an
open-ended set of data keys read from a file; there is no schema to enumerate,
so forwarding them through `__getattr__` is defensible, on the condition that
`.attributes` is the path library code takes and `__getattr__` is only a
convenience accessor over it. The accessor is removed anyway (§12.4).

That case is correctly argued and removing `__getattr__` is not a judgement on
it. The accessor is removed because `.attributes` already does the whole job.
`cf_var.units` and `cf_var.attributes["units"]` perform the *same* read with
the *same* side effect: both record the attribute as used, and that record is
what decides which attributes survive onto the loaded cube.
So this is not a convenience layer over a plain getter. It is a second way of
spelling one operation — the spelling that cannot be type-checked, and that
silently loses to any class member of the same name (see the known limitation
below).

**It is deprecated, not deleted.** `.attributes` does not exist on released
Iris, so until the merge-back ships there is no spelling a user can move to.
Removing `__getattr__` in the same release that introduces its replacement
would leave no version where both work, which is what a deprecation cycle is
for. So:

- `__getattr__` keeps working and warns on use, naming `.attributes` and the
  key, under `IrisDeprecation` and marked `.. deprecated:: 3.17`. Removal
  follows NEP 29, one cycle later.
- The warning costs nothing in the ordinary case. Every read inside Iris goes
  through `.attributes` directly after PR 2, so the warning fires only for
  code outside Iris, and a normal load is silent.
- `CFVariable` is documented public API — it is in `iris.fileformats.cf`'s
  `__all__` and on the generated API reference page — but it is API reached
  only by going to `iris.fileformats.cf` deliberately. Nothing a user does
  through `iris.load` can hold one. That is what makes the eventual removal
  proportionate; it is not a reason to skip the cycle.

This is delivered by **PR 2.5** (§5), a small behaviour-only pull request,
because PR 2 has already merged and the programme's rule is that no pull
request both moves code and changes behaviour.

So, on `CFVariable`, for as long as `__getattr__` survives its deprecation
cycle:

- `__getattr__` resolves against `self.attributes` - one implementation on the
  base class, **identical for netCDF and Zarr**. It must not raise `TypeError`
  for Zarr-backed variables: that would put a hole in the public accessor of
  the very abstraction §4.2 exists to provide, and deprecating a thing is not
  the same as letting it rot. A missing key raises plain `AttributeError`,
  which is correct: `getattr(nc_var, "bounds", None)` is a deliberate idiom
  throughout the loader and depends on `hasattr` semantics working.
- **No `setattr(self, name, value)` caching.** Today's version caches by
  mutating `self.__dict__`, so an instance's shape depends on its access
  history - that genuinely is the "dynamically generated attributes"
  anti-pattern. A read-through to a mapping materialised once at construction
  is faster than today's *first* access and stays inspectable.
- On a miss, a netCDF-backed variable falls back to the backing netCDF4 object
  and issues a deprecation warning naming the `CFDatasetVariable` member that
  replaces it, so `cf_var.getncattr("units")` and `cf_var.ndim` keep working
  for one cycle. A Zarr-backed variable has no such object, so the fallback
  simply does not apply - consistent, not a special case.

**Known limitation, now fixed by removal.** `__getattr__` fires only when
normal lookup fails, so a file carrying an attribute named `filename`,
`cf_name` or `spans` is silently shadowed by the class member of that name. CF
reserves no namespace, so this cannot be ruled out, and it cannot be fixed
while the accessor exists — the shadowing *is* how Python attribute lookup
works. `.attributes` has no such ambiguity. This was the practical argument
for making the mapping the library path; it is now also the practical argument
for the mapping being the only path.

**Consequence for attribute tracking, the sharpest edge in PR 2.** The
`_cf_attrs` "which attributes were read" set is currently a side effect of
`__getattr__`, and `cf_attrs_unused()` has exactly one consumer:
`netcdf/loader.py:190`, which decides which attributes survive onto the cube.
Move the reads to `.attributes` and the tracking must move with them, or every
CF-reserved attribute silently leaks onto loaded cubes. `.attributes` is
therefore a tracking mapping, not a plain `dict`, and PR 1's tests must pin
`cf_attrs_unused()` before PR 2 touches it.

`CFVariable.attributes` is a `TrackedAttributes` view, constructed per
`CFVariable` over a snapshot of `cf_data.attributes`. It records reads —
which is how `cf_attrs_unused()` decides what reaches `cube.attributes` —
and it is a snapshot rather than a live view because a backend's attribute
mapping may write through to the file, and loading must never write.

### 4.4 Reading

#### Dimension names, and the dimension contract

A Zarr dimension name is weaker than a netCDF one in three ways at once, and
the design has to say what each means rather than treat any of them as a file
defect. §2.4 quotes the specification: `dimension_names` is optional, an entry
may be null, a name need not be unique within an array, and a name shared
between two arrays guarantees nothing — not even that the two dimensions have
the same length. All four are conforming Zarr. None may raise.

**Do not raise when dimension names are absent, and do not synthesise them.**
Raising is wrong because such a store is legal and is perfectly loadable.
Synthesising is wrong because invented names collide with each other and
produce silently mismatched cubes. The two look like the only options and they
are not: the dimension is **anonymous**, and Iris has had anonymous dimensions
all along. A cube whose dimensions carry no coordinates is an ordinary Iris
cube.

`ZarrDatasetVariable.dimensions` therefore returns a tuple of length `ndim`
whose entries are names or `None`:

| store | result |
|---|---|
| version 3, `dimension_names` present | its entries, null becoming `None` |
| version 3, `dimension_names` absent | `(None,) * ndim` |
| version 2, `_ARRAY_DIMENSIONS` present | its entries |
| version 2, `_ARRAY_DIMENSIONS` absent | `(None,) * ndim` |
| any version, scalar array | `()` |

A `dimension_names` whose length is not `ndim` *is* a malformation — the
specification says "must" — so it is ignored with an `IrisCfLoadWarning`
naming the array, and the array loads with anonymous dimensions. zarr-python
enforces the length match on **read** as well as on write, so this case
reaches Iris only through a version 2 store: `_ARRAY_DIMENSIONS` is a plain
attribute with no such check, where a version 3 array in the same shape is
rejected before `open_group` ever returns it. The check in the reader is
written for both versions regardless, as defensive code that costs nothing
and happens to be exercised by only one of them.

**Two attributes are storage conventions rather than CF metadata, and are
withheld from `attributes` for that reason.** `_ARRAY_DIMENSIONS` is version
2's own carrier for the dimension names above — `dimensions` already reads
it, so leaving it in `attributes` too would put it on every cube loaded from
a version 2 store. `_NCProperties` is netCDF-c's own bookkeeping stamp,
written onto the root group of every store its NCZarr driver produces;
netCDF4-python already hides it from `Dataset.ncattrs()`, so it has never
reached a cube loaded through netCDF, and Zarr has no equivalent convention
to hide it by. Left in, it would surface only on cubes loaded from an
NCZarr-written store, so the same data would produce cubes that differ by a
provenance string depending on which writer made the store. `_ARRAY_DIMENSIONS`
is withheld from an array's own `attributes`, where it lives; `_NCProperties`
is withheld from a group's, where it lives. Neither is withheld from the other
kind of node, because neither ever appears there: `_ARRAY_DIMENSIONS` is not a
group attribute and `_NCProperties` is not an array attribute.

The group rule is written as every group rather than the root alone, although
netCDF-c stamps only the root. A `ZarrDataset` is one group, and which group
it is is the caller's choice, so a root-only rule would be a condition on
something no other part of the class asks about, guarding a case that cannot
arise: a subgroup has no `_NCProperties` to withhold.

**The identity that links two variables is the pair `(name, size)`, and an
anonymous dimension has no identity.** One rule covers every case above:

- Two variables share a dimension when they name it identically *and* it is
  the same length in both. A name reused at two lengths links nothing, which
  is the only reading that cannot produce a wrong cube.
- An anonymous dimension never matches anything — not a named dimension, and
  not another anonymous dimension, including within the same variable. There
  is no information to match on, so claiming a match would be invention.
- A variable may name a dimension the dataset does not list, and may name some
  of its dimensions and not others. Neither is an error.

For netCDF this changes nothing: dimension names are unique within a group, so
`(name, size)` and `name` are the same key, and no netCDF variable ever has an
anonymous dimension. It is a widening of the contract to admit what Zarr
allows, not a change to existing behaviour — but it is a change to generic
code. `CFVariable.spans` and its three overrides compare dimension *names*
today (`_variables.py:221`, and `:530`, `:606`, `:929`); they must compare the
pairs, and must treat `None` as unmatchable. PR 4 makes that change and tests
it on both backends, since it is reachable only from Zarr but must not disturb
netCDF.

**The same rule decides which cube dimensions a coordinate is attached to.**
`spans` is only the first half of the question. Once a coordinate is found to
span the data variable, the loading rules have to say *which* of the data
variable's dimensions it covers, and they did that by name alone —
`cf_var.dimensions.index(name)`, in `_add_dimension_coordinate`,
`_add_auxiliary_coordinate`, `_add_cell_measure` and `_add_ancil_var`. Given a
data variable whose dimensions are `('d', 'd')` at sizes `(2, 3)` and a
three-point coordinate on `d`, `spans` says yes and `.index('d')` answers 0,
so the coordinate is rejected as the wrong length and lands in
`LOAD_PROBLEMS` — with the axis it belongs on uniquely identifiable. The
identity rule is therefore a function, `_dimension_identities(cf_variable)` in
`cf/_variables.py`, used by `spans` and by one shared
`helpers._common_data_dims`: one rule, not two that can drift. netCDF cannot
observe the difference, its dimension names being unique within a group.

**`CFDataset.dimensions` is the names that are used consistently.** It maps
name to size, as it does for netCDF, and on Zarr it is assembled from the
arrays. A name that appears at two different sizes is not an error and is not
silently merged: it is omitted from the mapping, with an `IrisCfLoadWarning`
naming the dimension and the conflicting sizes. The variables that use it keep
it in their own `dimensions`, where the `(name, size)` rule stops it linking
them. The saver's use of this mapping — "has this dimension been created
yet?", `saver.py:787` and three others — is unaffected, because the saver
creates every dimension it uses.

What Iris does **not** offer is a control to force two same-named,
same-length dimensions apart. Treating that pair as one dimension is what
xarray, NCZarr and netCDF itself all do, so it is the only sane default; a
store that means otherwise is relying on something no reader implements. It is
recorded as Q9 (§12.3) in case a real store turns up that needs it.

NCZarr-written stores use a `_scalar_` pseudo-dimension for scalar variables.
`cf.py` already handles this in `CFVariable.spans` (cf.py:179-184) via
`_NCZARR_SCALAR_DIMENSION`. The three subclasses that override `spans`
(`CFBoundaryVariable` cf.py:415, `CFClimatologyVariable` cf.py:491,
`CFLabelVariable` cf.py:814) do **not**, which is a latent bug on the existing
NCZarr path. It is fixed in PR 2, and is the only `bugfix` fragment the
merge-back owes: everything else in the programme is new capability, a
relocation or a deprecation.

#### Fill values: storage fact versus masking instruction

Zarr's array-level `fill_value` and CF's `_FillValue` attribute are different
things — see §2.4 — and the difference runs the opposite way to the intuitive
one. `fill_value` is a *storage* fact: it is what a chunk that was never
written reads back as. `_FillValue` is a *semantic* one: it declares a value to
mean "missing". Only the second is a masking instruction, so **the CF attribute
governs masking and the storage field does not.**

The precedence is therefore version-aware, matching what released xarray does
(`use_zarr_fill_value_as_mask`, `xarray/backends/zarr.py:1989-1995`):

| | masking source |
|---|---|
| **Version 3** | the CF `_FillValue`/`missing_value` attributes only. `Array.fill_value` is *not* a mask source |
| **Version 2** | `Array.fill_value` is used as the mask source when no CF attribute is present, because version 2 stores predate the convention and this is what their writers meant |

Reading `Array.fill_value` as a sentinel on version 3 would mask valid data in
the ordinary case, not the exotic one: zarr-python defaults the field to zero,
so an `int16` array holding `[0, 1, 2]` with no CF attributes at all has its
valid zero masked **[verified]**. And since the field is *required* on version
3, an "only when the array carries no usable one" fallback would never fire, so
a genuine CF sentinel that differs from the storage fill — `_FillValue = -999`
over a default `fill_value = 0` — could never win. Both cases were reproduced
against a store written by xarray **[verified]**.

`Array.fill_value` is still read, and still used: it is what an unwritten chunk
yields, it round-trips through `create_variable` on save (§4.5), and on version
2 it is the mask source above. It is simply not a CF missing-value declaration.

#### A floating `_FillValue` is base64 on version 3

That is a convention, not a malformation. Released xarray encodes a
floating-point `_FillValue` attribute as base64 of a little-endian `float64` —
`struct.pack("<d", value)` — for *every* floating dtype including `float32`,
and its reader *requires* that form, raising `TypeError` for a plain JSON number
(`FillValueCoder.encode`/`decode`, `xarray/backends/zarr.py:144-149` and
`185-191`).

Do not treat a base64 `_FillValue` as a file malformation to defend against.
The NOAA GFS store's `'AAAAAAAA+H8='` is the obvious candidate, and it is not a
publisher's CF violation: `base64(struct.pack("<d", float("nan")))` **is**
`'AAAAAAAA+H8='` **[verified]**, and writing a `float32` NaN with xarray
produces that literal string **[verified]**. It is the de-facto encoding for
Zarr version 3, and most version 3 data in the wild will carry it. Warning on
it would mean warning on essentially every xarray-written store.

So Iris **reads** both forms on version 3 — a base64 string decoded as
`float64` and narrowed to the array dtype, or a JSON number — and writes the
base64 form (§4.5). CF §2.5.1 does require "the scalar attribute with the name
`_FillValue` and of the same type as its variable", and base64 is a deliberate,
documented deviation from that, taken because interoperability with the other
Zarr readers is the reason for native Zarr support in the first place. It is
one narrow exception for one attribute whose dtype every reader depends on; it is not a
general permission to reshape the reader around whatever a file happens to
contain, and it does not reopen the base64-envelope rejection for general
attributes (§4.5).

A `_FillValue` that is neither a number nor a decodable base64 string of the
right width is still a producer error: Iris ignores it and emits an
`IrisCfLoadWarning` naming the variable and the value.

Ignoring it does not make the variable one that declared nothing. The version
2 fallback above is conditioned on the *presence* of a CF attribute, not on
its usability, so a malformed declaration keeps the storage fill value out
just as a valid one does. The fallback's premise is that the store predates
the convention and its writer meant the storage fill value as the sentinel,
and a store carrying the attribute at all does not, however badly it is
written. Conditioned on usability instead, a producer's typo would mask every
valid zero in an array whose storage fill value is zarr-python's default of
zero, and would warn that the variable "declares no `_FillValue`" while one
sits in front of the reader — the same failure §4.4 describes for a vector
`missing_value` read as a scalar.

The cut-down NOAA fixture keeps the attribute verbatim, now as the
**cross-reader conformance case** rather than as a malformation sample.

#### Attributes whose value is a nested JSON object or array

Do not describe this set as "attributes that are not scalars or strings". That
names the wrong set, and it would send the reader looking for a problem where
there is none. A JSON string is an ordinary CF attribute. So is a flat JSON
array of numbers: that is a CF vector attribute, which is what `valid_range`
has always been, and it needs no special handling. The gap is narrower and
stranger. It is values with *structure* — an object, or an array of arrays —
which CF cannot express at any rank.

This one *is* a property of Zarr: the version 3 specification says an attribute
value can be an arbitrary JSON literal, and CF has no nested-attribute concept,
so the gap exists for every conforming store. It is also an established habit
rather than one team's slip — the GFS store gives `valid_time` a
`statistics_approximate` attribute
whose value is `{'min': ..., 'max': ...}`, and the ESA EOPF product root
carries `stac_discovery`, `other_metadata` and `processing_history` as nested
objects **[verified, two independent producers]**.

Iris carries such values onto the cube unchanged, does not interpret them, and
does not write them back through the netCDF saver. A cube carrying one
therefore cannot be saved as netCDF: the attempt fails inside netCDF4 with a
`TypeError` naming the attribute — `illegal data type for attribute
b'stac_discovery', ..., got O` — but not the cube, since checking attribute
content before saving and raising a message that does both is
[#7329](https://github.com/SciTools/iris/issues/7329), out of scope here
(§4.5, §9). This is the provisional answer; the durable one needs the
attribute-model discussion in SciTools/iris#7288 (§10).

#### Masking and unpacking

netCDF4 applies `_FillValue`/`missing_value` masking,
`valid_min`/`valid_max`/`valid_range` masking and
`scale_factor`/`add_offset` unpacking for free. Zarr does none of it, so
`zarr/_decode.py` implements the same CF rules. It is Zarr-side rather than
shared because the netCDF path gets the behaviour from the C library and has
nothing to reuse.

`missing_value` may be a **vector**. CF section 2.5.1 makes it "a scalar or
vector containing values indicating missing data", and netCDF4 masks on every
element of one, so a store and a file carrying the same attribute have to mask
the same values. `_FillValue` is not read that way: the same section makes it
a scalar, and a vector there warns and is ignored. Read as a scalar, a vector
`missing_value` fails twice over — the declared sentinels do not mask, and on
version 2 the variable then looks as though it declared no CF attribute at
all, so the storage fill value becomes the sentinel and every valid zero is
masked.

Decoding is applied as **explicit dask graph layers** over the raw array —
`da.map_blocks(_mask_and_scale, raw, ...)` — not hidden inside an opaque
`__getitem__`. Each rule is a small pure function of `(block, parameters)`,
unit-testable on a plain ndarray with no store at all; the layers are visible
in the graph, fuse with neighbours, and keep the lazy contract. A proxy whose
`__getitem__` silently returned something other than what the store holds is
exactly the "behaviour not derivable from the file in front of you" that
`lib/iris/AGENTS.md` warns against.

#### Laziness: there is no `ZarrDataProxy`

Do not mirror `NetCDFDataProxy` on the Zarr side. It is the obvious move and it
is the wrong one, because every reason `NetCDFDataProxy` exists is a
netCDF4/HDF5 reason:

- `netCDF4.Variable` is not picklable, so it cannot travel in a dask graph.
- The netCDF4 Python package is not re-entrant, so every call into it
  serialises on `_GLOBAL_NETCDF4_LOCK`. Note what that lock is and is not: one
  process-wide lock guarding the netCDF4 API
  (`_thread_safe_nc.py:19`, and `:355-357`, where `NetCDFDataProxy.__getitem__`
  takes it directly). Iris has **no** per-file read lock and needs none — the
  per-file locking in `_dask_locks.py` is a write-path mechanism.
- A `Dataset` is an open OS file handle that must not be held for the lifetime
  of a lazy graph — hence the open/read/close on every `__getitem__`
  (`_thread_safe_nc.py:353-366`).

None of the three holds for Zarr. `zarr.Array` **is** picklable and round-trips
shape and chunks **[verified]**. A chunk is an independent object in a
key-value store, so concurrent reads of distinct chunks need no lock. A store
is a namespace, not an open handle, so there is nothing to leave open. And this
is the mainstream path rather than a novelty: `dask.array.from_zarr` is a thin
wrapper that calls `from_array` on the `zarr.Array` itself **[verified]**.

So `zarr/loader.py` hands the `zarr.Array` to `as_lazy_data` directly and adds
the decode layers on top. The three things a proxy might look necessary for
all survive without one:

1. **`CHUNK_CONTROL`.** Chunking is computed by the loader from
   `CFDatasetVariable.chunking` *before* `as_lazy_data` is called. It never
   depended on proxy-ness.
2. **Masked dask meta.** `meta` is an argument to `as_lazy_data`, not something
   a proxy supplies. With decoding as a graph layer the mask arrives with the
   decode layer, so a masked meta is correct by construction. Note the honest
   ordering — passing a masked meta with no decode layer beneath it would be a
   meta that lies about its own graph.
3. **The dask cache key.** This is the one real point, and it wants a hashable
   identity, not a class. See below.

#### The dask cache key

**Replacing the `NetCDFDataProxy` special case.** `iris/_lazy_data.py` imports
`NetCDFDataProxy` from `iris.fileformats.netcdf` (line 302) purely to
recognise it (lines 333-337) and build a cache key from `repr(data)`, so that
many cubes sharing a coordinate array share one dask array. That is a backwards
import — the lazy-data layer reaching into a file format — and adding a second
`isinstance` branch for Zarr would double it.

PR 3 replaces it with a caller-supplied `cache_key=` keyword on
`as_lazy_data`. The netCDF loader passes `repr(proxy)`, which is
byte-for-byte the key computed today, so the change is behaviour-preserving and
testable as such. `_lazy_data` then knows about no file format at all.

**The Zarr key must carry the array's metadata, not just its address.** Do not
key on `(store location, array path, zarr format)`. That is an *address*, and
`CACHE` is a process-wide `LRUCache(100)` (`_lazy_data.py:262`),
so the address goes stale the moment a store is rewritten in place — which
`mode="w"` supports and which a notebook or a long-running service does
routinely. Two failure modes were reproduced against the real key shape
**[verified]**:

- an array reopened after its shape changed from `(4,)` to `(6,)` under fixed
  chunking returned the **cached four values**, silently truncating;
- an array whose storage `fill_value` changed from `-1` to `-2`, with chunks
  left unwritten, returned the **old fill**, while a fresh open returned the
  new one. Under the rules above that feeds the version 2 mask, so stale
  metadata becomes wrongly masked data.

Note that an address-only key would be **weaker than the netCDF key it
replaces**: `repr(NetCDFDataProxy)` already includes shape and dtype
(`_thread_safe_nc.py:370-376`), so the first case above cannot happen on the
netCDF path today. A relocation that quietly loosened that invariant would not
be behaviour-preserving.

The Zarr loader therefore passes `(store location, array path,
json.dumps(Array.metadata.to_dict(), sort_keys=True))`. The metadata document
covers shape, chunks, shards, dtype, `fill_value`, codecs, `dimension_names`
and attributes in one value; it is stable across reopen and distinguishes both
cases above **[verified]**, at a few hundred characters per key.

**`to_dict()` is zarr-python's rendering, not a specification guarantee, and
that is handled by a test rather than by enumerating our own key.** Nothing in
the Zarr specification defines what that method returns, so Iris must not
assume it keeps carrying what the key needs.

Do not fix that by listing the components Iris cares about and building the key
from those. It trades the risk for a worse one. The two failure modes are not
symmetrical: a key that changes when nothing meaningful did costs a cache miss,
while a key that *fails* to change when something meaningful did serves stale
data, which is the bug this subsection exists to prevent. A hand-written list
is exactly what goes stale when a zarr-python release adds a metadata field
that matters, and nothing fails when it does.

So the key stays complete-by-construction and is treated as opaque, and the
assumption is made checkable instead. §6 pins it: the key must be stable
across a reopen of an unchanged array, and must change when each of shape,
chunks, shards, dtype, `fill_value`, codecs, `dimension_names` and attributes
changes. A zarr-python release that stopped carrying one of those fails a named
test rather than quietly weakening the cache.

This narrows the window rather than closing it: metadata identity still cannot
detect a store whose *chunk contents* changed under identical metadata. Neither
can the netCDF key, so this is the existing standard and not a regression — but
it is the reason the cache is an optimisation for array sharing *within* a
load, and §12.3 Q6 records scoping it to a load session as the durable fix.

#### Read-side chunk alignment

§4.5 fixes a write-side invariant: the dask chunking must tile the Zarr chunk
grid exactly. Reading needs the same invariant for a different reason, and it
is *not* free.

A Zarr chunk is the atomic unit of storage: a read of any part of it fetches
and decompresses the whole object. So if the dask chunking subdivides a store
chunk into N pieces, N tasks each pull and decompress that entire chunk — N
times the bytes and N times the CPU, and over a remote store, N HTTP GETs for
the same object.

`_optimum_chunksize` does the right thing in the ordinary case, expanding to
whole multiples of the store chunk **[verified]**:

| store chunk | array shape | dask chunk | multiple |
|---|---|---|---|
| `(512, 512)` | `(4096, 4096)` | `(4096, 4096)` | 8 × 8 |
| `(1000, 1000)` | `(10000, 10000)` | `(1000, 10000)` | 1 × 10 |

But when the store chunk is *itself* larger than the `dask.array.chunk-size`
target (128 MiB by default) it shrinks below it **[verified]**:

| store chunk | size | array shape | dask chunk | result |
|---|---|---|---|---|
| `(8000, 8000)` | 488 MiB | `(16000, 16000)` | `(2000, 8000)` | 4 × re-read |
| `(6000, 6000)` | 275 MiB | `(6000, 6000)` | `(2000, 6000)` | 3 × re-read |

Subdividing buys nothing here. Peak memory per task is still a whole
decompressed chunk, because that is what the store hands back; only the I/O
and decompression multiply.

**Iris does not correct for this, and warns instead.** The loader sizes
chunks with `_optimum_chunksize` and stops there, for both storage backends.
When a stored chunk is larger than the dask target it emits an
`IrisLoadWarning` naming the variable, and `CHUNK_CONTROL` is how a caller
who wants the other trade-off takes it.

An earlier revision of this section had the Zarr path round the computed
chunking **up** to a whole multiple of the store chunk. That was removed on
review (#7336), on grounds of proportionality rather than mechanism:

- The mechanism was never in doubt, and measurement sharpened it. Against a
  33.6 MiB store chunk subdivided into quarters, aligned chunking held lower
  peak RSS at every worker count above one (305 MiB against 446 MiB at four
  workers) and ran in roughly half the time, with 1.0 fetches per store chunk
  against 3.2 **[verified]**.
- But alignment only ever changes the answer in the shrink case above.
  Wherever `_optimum_chunksize` expands, it already lands on a whole multiple
  and alignment is a no-op **[verified]**. So the whole of it existed to
  override one decision.
- And that decision is one the netCDF path makes too. Both backends pass the
  file's own chunking into the same `_optimum_chunksize`, and netCDF has
  always accepted the subdivision — `NetCDFDataProxy` additionally reopens the
  `Dataset` on every `__getitem__`, discarding HDF5's chunk cache between
  tasks. Correcting it on one path only would make two formats behave
  differently over physics they share, and would make `CHUNK_CONTROL` mean
  different things depending on what was loaded.

Iris's usual preference decides it: give the user the tools to adapt their own
case rather than second-guess it. The warning is what makes that fair — it
says the situation exists and names the tool — and it now covers both
backends, from `iris.fileformats.cf.loader`. The remaining asymmetry is only
that this costs far more over a network than over a page cache, which is an
argument for the user reaching for `CHUNK_CONTROL` sooner, not for Iris
choosing on their behalf.

**Chunks are sized on the decoded dtype, not the stored one.** A packed
variable's values are unpacked block by block, on the way out of the graph, so
what a task holds is the decoded block: an `int8` array with a `scale_factor`
that unpacks to `float64` is eight times its stored size the moment the decode
layer runs. Sized on the stored dtype, a `(512, 512, 512)` `int8` array gets
one chunk spanning the array — 128 MiB stored, 1 GiB decoded, against a 128
MiB target. The netCDF path reaches the same answer from the other end: its
data proxy declares the decoded dtype, and `as_lazy_data` sizes on the array
it is given. `_optimum_chunksize` therefore takes the decoded dtype, which for
an unpacked variable is the stored one.

`CHUNK_CONTROL.as_dask()` is not exempt. That setting hands sizing to Dask,
and `da.from_array` sizes on the array it is given — which is the stored one,
so the same multiplier survives there. The Zarr path therefore calls
`dask.array.core.normalize_chunks("auto", shape, dtype=decoded_dtype)`
itself and passes the result on with every dimension fixed. The algorithm and
the configured target are still Dask's; only the dtype it budgets against is
supplied rather than inferred. Fixing the dimensions is what stops
`as_lazy_data` re-sizing the result on the stored dtype and undoing it — and
is the thing to watch in that branch, since Iris's own sizing or the store
alignment creeping back in on top would make `as_dask()` mean something other
than what it says.

`CFDatasetVariable.chunking` returns the store's own chunk shape, which
`cf/loader.py` uses exactly as it uses `chunking()` today.

#### The read unit is the inner chunk, even when the array is sharded

Do not have `chunking` return `Array.shards` when present, on the reasoning
that "the shard is the unit a reader actually fetches". That is not how
sharding works. Zarr's sharding codec is *indexed*: a reader fetches the
shard index, then byte ranges for only the inner chunks it needs. The inner
chunk is the independently decodable unit, and it stays the right unit for the
chunk calculation.

Requiring shard-sized dask blocks actively destroys that, and it does so
*because* of the explicit decode layers above. Bare dask slicing can push a
slice down into the array's own `__getitem__`, but a `map_blocks` layer in
between cannot, so the block is materialised in full. On a `shape=(1024,)`,
`chunks=(8,)`, `shards=(1024,)` int32 array, reading the first eight values
**[verified]**:

| dask blocks | decode layer | bytes fetched |
|---|---|---|
| inner-chunk `(8,)` | no | 2,084 |
| inner-chunk `(8,)` | yes | 2,084 |
| shard `(1024,)` | no | 2,084 |
| shard `(1024,)` | **yes** | **6,148** — the whole shard |

2,052 of those bytes are the shard index and 32 are the data actually wanted.
So `chunking` returns `Array.chunks`, never a shard boundary — the read unit
is the inner chunk, and that is what the chunking policy and the warning above
are both sized against. This is not academic: the NOAA GFS fixture is sharded
(§7).

Shard-sized blocks remain a *write* requirement, for a different reason and in
one direction only. §4.5 keeps them there.

#### Async concurrency

Zarr's own async concurrency is left at its default. Iris does not write to
`zarr.config`; the interaction between `zarr_async_concurrency` and the dask
worker count is documented instead.

### 4.5 Writing

Writing is version 3 only. The shape that keeps version 2 cheap to add later is
that **`cf/saver.py` never mentions a Zarr version.** Everything version-specific
lives in `ZarrDataset`:

- how dimension names are recorded (`dimension_names` field versus
  `_ARRAY_DIMENSIONS` attribute);
- which codecs are available;
- whether sharding is offered.

`ZarrDataset.__init__` takes `zarr_format: int | None = None`, matching
`NetCDFDataset.__init__`'s `netcdf_format=None`. A write resolves `None` to
`_DEFAULT_ZARR_FORMAT` and raises `NotImplementedError` for a version outside
`_WRITABLE_ZARR_FORMATS`, in one place. Adding version 2 write means
implementing those three points and adding 2 to that tuple.

A read drops the value rather than passing it on. zarr-python does not ignore
`zarr_format` on a read, it constrains detection: a store whose version
disagrees is reported as a missing group, which names the wrong problem.
Verified against zarr-python 3.4.1.

#### Dimensions

Zarr has no dimension objects. `ZarrDataset.create_dimension` records name and
size in a plain dict, and `create_variable` writes the names onto each array.
The dict is what lets the saver check for the size conflicts it checks for
today.

#### Attributes

Values are converted to JSON-native types **before** being handed to zarr,
never after, because a rejected value leaves the attributes mapping dirty
**[verified]**. The conversion is: NumPy scalar to its Python equivalent, NumPy
array to a list, `bytes` to `str` via ASCII, everything else unchanged.
Anything still unserialisable raises with the attribute name in the message.

**An attribute the format cannot hold is an error, and is not quietly turned
into a string.** Do not generalise the known-object conversions in
`netcdf/_attribute_handlers.py` — STASH codes, cell methods — into "convert
*anything* unrecognised to its string form and warn". The rule holds for both
backends (@trexfeathers, §12.4):

> I confidently see `_attribute_handlers` as a special case for things where
> there is an obvious and understood way to represent something as a string.
> This does not generalise to everything that might not be storable in the
> file (e.g. someone assigns an object which has a `__str__` and `__repr__`,
> but neither of which is adequate for reconstructing said object
> downstream; that would be a very different decision we are making). In Iris
> we are typically very careful about Cube-to-Cube roundtripping — can I save
> a Cube to a file then load back a Cube that is the same as the original —
> and falling back on converting all unsaveable content to a string seems to
> deviate from that.

The existing handlers convert where the string form is defined and reversible,
and the reverse direction is implemented beside it. `str(some_object)` has
neither property. A warning is also the wrong instrument: it does not stop the
save, so the user gets a file, is told in passing that part of it is now prose,
and finds out at load time.

The netCDF saver owes the same policy a check it does not yet make. netCDF
accepts only scalars, strings and one-dimensional arrays as attribute values,
so a two-dimensional array attribute fails inside netCDF4 with a message
naming neither the attribute nor the cube. Checking first, and raising, is the
answer there too. It is a behaviour change to the netCDF saver, so it is
**not** in this programme — PR 5 relocates that code without changing it.
[#7329](https://github.com/SciTools/iris/issues/7329).

This loses the NumPy dtype of attributes. That is the same trade-off xarray makes,
and it is what makes the output readable by every other Zarr consumer. The
alternative offered in #6961 — a base64 envelope carrying `dtype` and `raw` —
is **rejected** for general use: it would make Iris output opaque to xarray and
to the GeoZarr tooling, which is the whole point of writing Zarr rather than
netCDF. Round-trip tests therefore compare attribute **values**, not dtypes.

This is the provisional answer to the wider question of how the CF attribute
model maps onto JSON in both directions — the same question the nested-object
paragraph in §4.4 runs into from the read side. §10 and SciTools/iris#7288
record it as parked for a dedicated discussion; nothing else in the design
depends on how it is settled.

#### `_FillValue` and `missing_value`: a dtype-dependent encoding

These two attributes are exempt from the JSON-native conversion above, because
readers depend on their dtype. They are written in the encoding released xarray
reads, which on version 3 is **dtype-dependent**:

| array dtype | `_FillValue` attribute written |
|---|---|
| floating | base64 of `struct.pack("<d", value)` — a `float64` payload, including for `float32` |
| integer | a plain JSON integer |

The array's own `fill_value` is set to the same value in its native type, so an
unwritten chunk still reads back as missing.

The floating case is the deviation from CF §2.5.1 argued in §4.4, and the
encoding is what makes the store readable: writing a plain JSON number instead makes
the store **unreadable by default xarray**, which raises

```
TypeError: Failed to decode fill_value: expected str or bytes for dtype float32, got float
```

and fails the whole dataset open, not merely the one variable **[verified]**.
An Iris-written store that no other Zarr reader can open would defeat the
purpose of writing Zarr rather than netCDF. Note the check that catches this
already existed on paper: §6 promises that xarray must read what Iris writes,
and says "if xarray cannot read Iris output, the decision was wrong". That test
now has a specific case to carry.

`_bytes_if_ascii` and `_setncattr` (saver.py:271, 290) coerce attribute values
to ASCII `bytes` for netCDF. That coercion stays on the netCDF path only.

#### Masked data

Masked arrays are stored as `data.filled(fill_value)` with the array's
`fill_value` set to match, as recommended in #6961. Writing a separate mask
array is rejected as over-engineering for no CF benefit.

The saver **must also write a `_FillValue` attribute** in this case, in the
encoding above, even when the source cube carries no such attribute of its own.
This follows directly from §4.4: on version 3 the CF attribute is the masking
declaration and the storage `fill_value` is not, so a store written with the
storage field alone would read back with **every masked point silently
unmasked** — a round trip that loses the mask. Setting `fill_value` without
`_FillValue` is the write-side form of the same conflation the read-side
precedence made. §6 pins it with a masked round-trip test.

#### String data

The Zarr string type is chosen by the NumPy dtype kind of the data:

| array dtype | stored as | loads back as |
|---|---|---|
| `O` | `string` | `O` |
| `T` | `string` | `O` |
| `U` | `fixed_length_utf32` | `U` |
| `S` | `U`, converted before writing | `U` |

Writing `U` as `fixed_length_utf32` gives the stored length explicitly, which
zarr-python needs. `S` is converted to `U` before it reaches the store, so
no byte-string store is written. **[verified]**

Masked string data is **refused** from its type, before any variable is
created, so no lazy content is computed to decide it. The message names the
variable and points to `iris.util.convert_strings`, which fills masked points
with a chosen string. No `fill_value` works, for the reason recorded in
§12.4.

An `O` array is checked one chunk at a time as it streams. An element that is
not a Python `str` raises during the save, without a pre-scan, so a large
array is not read twice. The check is in the dataset's `__setitem__`, which
runs only for the `O` kind. **[verified]**

#### Deferred writes, and what permits `lock=False`

The netCDF saver defers lazy writes by closing the file, returning a
`Delayed`, and reopening per chunk under a whole-file lock. Zarr needs no
reopen: the store stays valid, and writes to *distinct chunks* are independent
objects. The Zarr saver builds one
`da.store(..., compute=False, lock=False)` over all lazy sources and returns it
from `save(..., compute=False)`, matching the netCDF signature. This is also
why the NCZarr special case in `Saver.__exit__` (saver.py:485-498) is
untouched: it is a different, older path.

`lock=False` is permitted by an invariant, not by Zarr being inherently safe.
Two dask tasks that touch the *same stored object* race: each reads it,
modifies its slice and writes the whole object back, so one update is silently
lost.

#### The write-alignment invariant

**The stored object is the shard, not the chunk, whenever sharding is
enabled.** Stating this invariant over the chunk grid alone is insufficient,
and the gap is not theoretical — it silently destroys data. With
`da.arange(128, chunks=8)` stored into an array with `chunks=(8,)`
and `shards=(64,)`, the dask chunking tiles the chunk grid *exactly*, yet
threaded `da.store(..., lock=False)` lost 72–96 of 128 values in **12 of 12
trials** **[verified]**. Eight inner chunks share one shard; eight tasks
read-modify-write that one object. Therefore:

> **Write-alignment invariant.** Every Zarr array Iris writes has a *write
> grid* that the lazy source's dask chunking tiles exactly, where the write
> grid is `Array.shards` when the array is sharded and `Array.chunks`
> otherwise. Each concurrent task owns at least one whole write-grid cell; no
> cell is touched by two tasks. A truncated final cell is permitted.

The fix was checked on the same reproduction **[verified]**: aligning the
source to the shard (`chunks=64`) or to a whole multiple of it (`chunks=128`)
gives 0 of 12 corrupt trials, as does the unsharded case. Serialising with
`lock=True` also fixes it, at the cost of the concurrency the design exists to
get.

`create_variable` derives the write grid from the source's dask chunking by
default, so the invariant holds by construction. Where the caller forces
`chunksizes=` or a `shards=` encoding that the source does not tile, the saver
rechunks the dask source to match before storing. It never issues an unaligned
concurrent write.

This is the same guarantee xarray spells `safe_chunks`, and xarray states it
over the same unit — `effective_write_chunks = encoding.get("shards") or
encoding["chunks"]`, added for exactly this corruption
(`xarray/backends/zarr.py:1304-1316`, pydata/xarray#10831). Citing
`safe_chunks` as precedent without also matching its unit is the specific trap
here.

It is a correctness requirement today, not only a precondition for the future
work below, and it binds even though the saver does not offer a `shards=`
keyword yet: the invariant is what permits `lock=False`, so it has to be
stated over the unit that will exist when sharding is offered (the version 3
list) or when Iris writes into a store someone else sharded.

#### Consolidation is a separate, one-shot step

`CFDataset.finalise()` writes consolidated metadata; `close()` only releases
resources. They are split because a worker that writes one region of a store
must not consolidate — N workers consolidating the same single metadata object
is a race. Under
`compute=False` the returned `Delayed` owns the `finalise()` call, after every
chunk write. For netCDF, `finalise()` is a no-op.

#### The write proxy: why netCDF needs one, and Zarr does not

`NetCDFWriteProxy` is easy to read as multi-process machinery, because it
carries the file lock. That is its *second* job. Its first is more basic: to be
a `__setitem__` target that survives the file being closed.

The netCDF deferred save closes the dataset before the `Delayed` is computed —
`Saver.delayed_completion` says so explicitly, and computing with the file
still open hangs. A `netCDF4.Variable` cannot outlive its `Dataset`, and is not
picklable, so it cannot be the target handed to `da.store`. The proxy replaces
it with `(path, varname, lock)` and reopens per chunk, retrying up to five
times because HDF5 sometimes refuses a file Python believes it has released
(`_thread_safe_nc.py:412-433`). So the proxy is needed for a **single-threaded**
deferred save too, not only a distributed one. The lock is what makes it also
work across workers.

Neither job exists for Zarr. There is no handle to close, so nothing has to
outlive one; `zarr.Array` is picklable and keeps writing after a pickle
round trip **[verified]**; and distinct chunks are distinct objects, so the
alignment invariant above removes the need for a lock rather than deferring it.
The end-to-end property was checked directly: a `da.store(..., compute=False,
lock=False)` over a `zarr.Array` still lands correctly after every in-process
reference to the group is dropped, **and the whole delayed graph survives
`pickle.dumps`/`loads` before computing** **[verified]** — which is the
property a `distributed` scheduler actually requires.

**Native Zarr therefore restores a feature NCZarr had to give up.** The
existing saver cannot defer NCZarr writes at all: `Saver.__exit__`
(saver.py:485-498) computes them eagerly with `da.store` while the file is
still open, commenting that "the deferred reopen-write pattern used for netCDF
is not supported". That is a limitation of reaching Zarr through netCDF-c, not
of Zarr. Going direct, `iris.save(cubes, "out.zarr", compute=False)` returns a
deferred save like the netCDF path — this is a *gain* over the status quo for
the distributed-write use case, and PR 6 must include a test asserting it.

So `write_handle()` earns its place, but not as future-proofing: it is needed
today, by netCDF, for exactly the reason above. `NetCDFDatasetVariable` returns
the write proxy; `ZarrDatasetVariable` returns its `zarr.Array`. `cf/saver.py`
asks for a handle and stores into it, knowing nothing about locks, reopening or
schedulers.

One correction to the accounting in §4.5 below: library code never instantiates
`_thread_safe_nc.NetCDFWriteProxy` directly. `_lazy_stream_data` builds
`_bytecoding_datasets.EncodedNetCDFWriteProxy`, a subclass, and says why
(saver.py:2638-2643). The base class survives as public API and as the
superclass. The relocation must preserve both.

**A live defect in the machinery this inherits.** With `dask 2026.7.1`,
`da.store(sources, targets, compute=False)` returns a **tuple** when `sources`
is a sequence, not a `Delayed` **[verified]**. `Saver.delayed_completion` is
annotated `-> Delayed` and returns that value unchanged, so
`iris.save(cubes, path, compute=False)` returns a tuple and the documented
idiom fails:

```
>>> result = iris.save(cubes, path, compute=False)
>>> result.compute()
AttributeError: 'tuple' object has no attribute 'compute'
```

`dask.compute(result)` works, which is why nothing caught it. The cause is
known: #6451 adapted Iris to `dask/dask#11844` for dask 2025.4, correctly
switching every internal caller to `dask.compute()`, and relaxed the test
assertion to a helper accepting either shape. The public return type changed
with it, but `Saver.delayed_completion`, `save()` and
`docs/src/user_manual/explanation/real_and_lazy_data.rst` still promise a
`Delayed` completed by `result.compute()`. Raised as
[#7291](https://github.com/SciTools/iris/issues/7291).

This is a netCDF-side defect, not a Zarr one, and it is **not** fixed by this
programme — PR 5 relocates the saver without changing behaviour. But it is
recorded here because the Zarr saver inherits the same shape, so `zarr/saver.py`
wraps its `da.store` result in `dask.delayed` and returns a real `Delayed`, and
its tests assert `.compute()` works. Tracked as Q5 in §12.3 and as #7291.

#### Durability: what an interrupted save leaves behind

Zarr has no multi-object transaction. A store's metadata and its chunks are
separate objects, so an edit that touches both can be interrupted between them
and leave the two disagreeing. Two consequences, both confirmed against
`zarr 3.4.0` **[verified]**:

- A missing chunk is **not an error**. Remove one chunk object from a complete
  array and it reads back as `fill_value` with no warning. An interrupted save
  therefore leaves a store that opens cleanly and silently under-reports data.
- Consolidated metadata goes **silently stale**. Add an array to a consolidated
  store without re-consolidating, and a default reader — which uses
  consolidated metadata when it is present — does not see the new array at all.
  An unconsolidated reader of the same store does.

Neither is fixable from inside Iris; they are properties of the format. What
Iris can do is never create the conditions for them.

> **Create-once invariant.** Array metadata is written when the array is
> created and never edited afterwards. Iris does not resize, rechunk, or change
> the dtype, `fill_value`, codecs or dimension names of an array that already
> exists.

That is what makes `iris.save(cubes, "new.zarr")` desynchronisation-free by
construction rather than by luck: the chain is create-arrays, write-chunks,
consolidate, with metadata written once at the front. It is stated here as a
constraint on future work, not merely as a description of today's.

**Writing into a store that already exists** is the case the invariant does not
cover, and `save(..., group=...)` reaches it within the current scope.

Read the next two paragraphs before the rules. `mode="a"` is easily read as a
promise of something this design does not offer and should not.

**Adding to a store is not appending to data.** `mode="a"` lets a second
`iris.save` call put a *new* array, or a new group, into a store that already
holds others. It never extends, rewrites, resizes or re-chunks an array that
is already there. That is what the create-once invariant above forbids, and
the invariant binds every mode. There is no `mode="a+"` and no `append=`
keyword.

The restraint is deliberate. Iris does not support appending to a netCDF file
either, and the reason is not that nobody built it: an earlier attempt ran
into the problem of deciding whether incoming data is *compatible* with what
the file already holds — matching dimensions, coordinate values, attributes,
units. That problem lives in the data model, not in the storage format. Zarr
makes the write mechanically safer and solves none of it. §9 lists appending
as out of scope so that `mode="a"` is not mistaken for a half-built version of
it.

Rules:

- `save` takes `mode`, using zarr's vocabulary. The default is **`"w-"`:
  create, and raise if the target already exists.** This deliberately differs
  from the netCDF saver, which clobbers, because a Zarr clobber is many
  non-atomic deletes: an interrupt destroys the old store without completing
  the new one. `mode="w"` opts back in to replacement; `mode="a"` adds to an
  existing store and is what `group=` needs. The error message names `mode`.
- Under `mode="a"`, a name that already exists in the target group is an
  **error**, not an overwrite and not a merge. The message names the array and
  the group.
- When Iris adds to a store that already carries consolidated metadata, it
  **must** re-consolidate as its final act. If it cannot — the root is not
  writable, say — it raises rather than returning, because leaving stale
  consolidated metadata hides the data just written.
- `finalise()` is always the last write. Under `compute=False` the returned
  `Delayed` owns it, so consolidation follows the last chunk rather than
  preceding it.

**What Iris does not promise.** An interrupted save leaves a partial store, and
Iris cannot detect a half-written store, and offers no rollback. The usual mitigation — write
to a temporary name and rename on success — is not adopted: directory rename is
atomic on POSIX but object stores have no equivalent, so the guarantee would
evaporate precisely where Zarr is most used, which is worse than not offering
it. Callers needing transactional writes want Icechunk, which is out of scope
(§9). The Zarr documentation section says so plainly rather than leaving users
to discover it.

**Tests.** Deleting a chunk object from a saved store and asserting the read is
silently filled; adding an array to a consolidated store and asserting the
default reader misses it until re-consolidation; and `mode="w-"` raising on an
existing target. These pin format behaviour Iris depends on, so they should
fail loudly if a zarr-python release changes it.

#### Multi-process writes: kept reachable, not built

Coordinated writing to one target from many processes is something Iris
offers for netCDF and other libraries do not, and is explicitly wanted for Zarr. It is out of
scope here (§9) purely for size. These are the provisions that keep it a
later addition rather than a redesign.

**zarr-python will not do it for us.** Version 3.4.0 dropped the version 2
synchroniser machinery: `zarr.create_array` has no `synchronizer` parameter at
all, and `zarr.open_group(synchronizer=...)` is accepted but warns
`"synchronizer is not yet implemented"` **[verified]**. `zarr.ProcessSynchronizer`
and `zarr.sync` no longer exist. Any coordination Iris offers must therefore be
Iris's own, exactly as `_dask_locks.py` is for netCDF today. §9's bullet is
worded accordingly.

1. **`_dask_locks.py` moves to `cf/`, in PR 5.** Despite its netCDF-flavoured
   docstring it imports only `threading` and four `dask` modules — **no netCDF
   whatsoever** **[verified]**. It is scheduler-aware, file-identity-based
   locking that is generic already. Relocating it costs one `git mv` and an
   updated docstring, and it is the difference between a future Zarr
   implementation reaching for an existing toolkit and growing a parallel one.

2. **`CFDatasetVariable.write_handle()` is the coordination seam.** It returns
   a picklable object supporting `__setitem__`, which is what a dask worker
   receives. netCDF returns today's write proxy — in practice
   `EncodedNetCDFWriteProxy` — which carries the `distributed.Lock` keyed on
   the file path. Zarr returns the `zarr.Array`
   itself — verified picklable, round-tripping shape and chunks under
   `zarr 3.4.0` **[verified]** — because no lock is needed while the alignment
   invariant holds. If Zarr later needs coordination, the Zarr implementation
   returns a lock-carrying proxy instead: **no change to the interface and no
   change to `cf/saver.py`**. This is the precise sense in which the design
   does not preclude the feature.

3. **The lock lives in the dataset implementation, never in `cf/saver.py`.**
   The generic saver asks for write handles and stores into them; it holds no
   lock and knows no scheduler. That is what lets the two backends coordinate
   differently — and lets Zarr coordinate *better*, since a whole-store lock
   would throw away the parallel throughput that is the reason to write Zarr.

4. **`mode` is on `CFDataset` from the start.** The Zarr shape of this feature
   is a region write: open an existing store `"r+"` and have each process fill
   its own region, rather than serialise every worker behind one lock. That needs
   a dataset that can be opened for update without creating anything, which an
   interface whose only verbs are `create_dimension` and `create_variable`
   cannot express. Adding `mode` afterwards would be a breaking change to a
   published ABC with two implementations and deprecation aliases pointing at
   it; adding it now is one attribute.

Nothing here builds the feature. Together they mean building it later is new
code in `zarr/_dataset.py` plus a keyword on `save`, with the generic layer
and the netCDF path untouched.

The durability hazards above get sharper under parallelism, and the
create-once invariant is most of the answer there too: workers that only fill
chunks of arrays created up front never touch metadata, so the one shared
mutable object is the consolidated metadata, written once at the end by the
process that owns `finalise()`. A design that let workers create or resize
arrays would have no such property, which is a further reason the invariant is
written down rather than assumed.

#### Encoding keywords

**The Zarr saver takes Zarr's vocabulary, not netCDF's.** `compressors=`,
`chunks=`, `shards=`, `filters=`, `serializer=` — the names zarr-python uses —
plus `consolidate_metadata=True` (default `True`, since consolidation is what
makes remote stores usable, with the zarr-python warning suppressed and
explained). A netCDF keyword passed to the Zarr saver raises `TypeError`
naming the Zarr equivalent where there is one, and saying there is none where
there is not.

**Do not translate netCDF keywords onto Zarr codecs** — `zlib`/`complevel`
onto Blosc or Gzip, `shuffle` onto Blosc shuffle, `chunksizes` onto `chunks`,
`fletcher32` onto Crc32c. The translation would make the Zarr saver inherit a
shape the netCDF saver is stuck with, and it is a shape worth not repeating:
Iris names every netCDF `createVariable` keyword in its own save signature and
passes each one through several call layers that have no interest in it.
`CHUNK_CONTROL` shows the better pattern, a context manager setting
per-variable controls. Reworking the netCDF side is a breaking change with a
wide reach and is
[#7328](https://github.com/SciTools/iris/issues/7328), not part of this
programme — but the Zarr saver is new API with no users and no compatibility
debt, so it starts clean.

Translating would also imply a false equivalence. `zlib=True` and a Blosc codec
are not the same decision, and a user who writes `complevel=4` expecting zlib
semantics and gets Blosc has been misled by the keyword that let them say it.

The cost is that `iris.save(cube, "out.nc", zlib=True)` and
`iris.save(cube, "out.zarr", zlib=True)` do not both work, which is a real
cost for someone switching format. It is paid once, at the point where the
compression model genuinely differs, and the `TypeError` names the replacement.

### 4.6 Groups

`load_cubes(..., group=None)` and `save(..., group=None)` both default to the
root group. A non-`None` `group` is a `/`-separated path within the store.

Writing to a non-root group means opening a store that may already exist, so
`save(..., group=...)` is governed by the existing-store rules in §4.5 — it
implies `mode="a"`, and re-consolidation is mandatory.

Iris loads **one** group per call, like xarray. Nested groups are not walked:
a Zarr store can legitimately hold unrelated datasets, and merging them into
one `CubeList` would be wrong. `iris.load("store.zarr")` therefore returns the
cubes in the root group, and a store whose root group holds no data variables
raises a message that names the groups that do.

Naming them means descending until the data is found, not listing the
immediate subgroups: an ESA EOPF Sentinel product keeps its arrays three
levels down, so an immediate name is a suggestion that fails in exactly the
way the message is explaining. Two steps, in two layers, because they are two
questions:

- `ZarrDataset.groups_holding_arrays` walks the whole hierarchy and reports
  every group holding arrays, shallowest first, as `/`-separated paths
  relative to the **store**, which is what the `group` keyword takes. A path
  relative to the group already selected is one the store does not have.
- `zarr.loader._groups_yielding_cubes` classifies each candidate exactly as a
  load of it would, and keeps the ones that produce cubes. Holding arrays is
  not enough: a group whose arrays are all coordinate variables yields
  nothing, so suggesting it raises the error being explained. Descendants of
  a group that loads are skipped, that group being a working answer and
  anything inside it a longer one.

The split is where the knowledge is. Whether a group holds arrays is the
store's question; whether those arrays make cubes is CF's, and the loader
already owns the predicate.

This is the one place nested groups are walked, and it contradicts nothing
above: it runs only on the path that is about to raise, and it realises no
data. On a consolidated store the whole hierarchy is already in memory; on a
store without consolidated metadata it costs one listing per group descended
into, plus each candidate's metadata.

### 4.7 Format detection and the load/save chain

A new `FormatSpecification` named `"Zarr"` is registered with a new
`ZarrStore` file element that, like `UriProtocol`, sets `requires_fh = False`
so it is consulted when no file handle is available. It matches when:

- **locally**, the target is a directory containing `zarr.json` (version 3) or
  `.zgroup` (version 2);
- **remotely**, the URI scheme is one of `s3`, `gs`, `az`, `abfs` and the path
  ends in `.zarr`.

The split is local-versus-remote, and the two tests are not alternatives for
the same target.

**The element answers `None` when a file handle is supplied**, so the
specification cannot match a target that opened as a file. `requires_fh =
False` means "consult me without a handle", not "consult me with one". Two
things go wrong otherwise. A store is a directory or a URL, so a target with a
handle is settled already. And the caller that opened the file —
`iris.io._load_files` — passes `pathlib.Path(fn).name`, a basename rather than
a path, which resolves against the working directory: a NIMROD file named
`weather` was classified as Zarr whenever the working directory happened to
contain a `weather/zarr.json`, the priority-5 Zarr specification being
consulted before priority-3 NIMROD.

**Do not add a third rule matching any path that ends in `.zarr`.** Joined by
"or" it swallows the remote rule whole, leaving the scheme test unreachable,
and it is the wrong rule locally in any case. Reading the marker file is what
distinguishes a real store from a directory someone happened to name `.zarr`,
and locally that costs one `stat`. Remotely it costs a network round trip
before Iris knows it wants the target at all, so there the suffix is all there
is to go on, and a remote `.zarr` that turns out not to be a store fails when
zarr-python opens it, with zarr-python's message.

Four changes make the chain reach that specification:

1. `iris.io.expand_filespecs` leaves a spec with a recognised remote scheme
   alone instead of absolutising it.
2. A new `iris.io.load_stores` handles every target that is a store rather
   than a file — a local directory or a remote URL.
   `iris.loading._generate_cubes` routes the remote schemes to it instead of
   raising, and routes a local path to it when the path is a directory.
3. `iris.io.find_saver` matches `.zarr` with or without a trailing separator,
   since `iris.save(cube, "out.zarr/")` is a natural thing to type.
4. `iris.io.save` decides which savers accept a `CubeList` directly from
   `iris.io._savers.cubelist_savers`, a set of the saver functions
   themselves, replacing the `"iris.fileformats.netcdf" not in
   saver.__module__` substring test. Registered by identity, so a saver a
   caller passes by hand is recognised as readily as one found by
   extension.

**`load_files` is not taught about directories.** Do not have it skip its
`open(fn, "rb")` and pass `None` as the buffer when the path is a directory.
A separate routine is both safer and more obvious: `load_files` keeps the
invariant that every path reaching it is a readable file, and "this target is
not a file" gets answered in one place for local and remote stores alike,
rather than once in `load_files` and again in the scheme dispatch.

The one thing this costs is that the file-or-store decision has to happen
*after* glob expansion and *before* format dispatch, because `iris.load` must
still accept `"data/*"` matching a mix of `.nc` files and `.zarr` stores. And
it must happen only **once**: `expand_filespecs` keys its own glob cache by
the spec string, so expanding an already-expanded list collapses two
identical paths matched by two different patterns into one. `load_files`
cannot simply receive the partitioned, already-expanded list, because its
public signature promises a glob-accepting `filenames` to every other caller.
So the expansion stays behind that signature — `load_files` expands once and
delegates to a private `_load_files`, which expects a list already expanded
— and `_generate_cubes` calls `_load_files` directly, with the list it has
already expanded for itself and partitioned between `_load_files` and
`load_stores`. Neither routine learns about the other's kind of target.

The duplicated dispatch in `netcdf/ugrid_load.py:156-183` is updated in step
with `loading.py`, so `iris.mesh.load_meshes` accepts Zarr stores too. It also
has to accept the Zarr *handler*, not only the Zarr scheme: the format spec it
gets back for a store names `iris.fileformats._load_zarr`, and a test against
`nc_loader.load_cubes` alone sends every store down the "ignore this" branch
while the scheme dispatch above says the store was fine.

**NCZarr is unaffected, and native Zarr is already the default.** No
precedence rule is needed to make it so, because the native reader and the
NCZarr one are never candidates for the same target **[verified]**:

- NCZarr is reached only through an explicit URL fragment —
  `file:///path/store.zarr#mode=nczarr,file`. `_is_nczarr_fragment`
  (`io/__init__.py:24`) is what selects it, on load (`loading.py:88`) and on
  save (`io/__init__.py:505`). A user who writes that has asked for NCZarr by
  name.
- A plain path has no fragment, so it never reaches NCZarr. At the baseline it
  reaches nothing at all: `iris.load("store.zarr")` raises `IsADirectoryError`
  and `iris.save(cube, "out.zarr")` raises
  `ValueError("Cannot save; no saver")`, because `_savers` has no `.zarr`
  entry. Both become native Zarr.

So the native path takes only what was an error at the baseline. Nothing that
worked changes meaning, nothing has to be deprecated to let the native reader
win, and `_uri_is_nczarr` is left exactly as it is.

`docs/src/user_manual/tutorial/s3_io.rst` currently says S3 is unsupported and
recommends FUSE mounting. It is updated to describe the Zarr route.

### 4.8 Deprecations

These names move and gain warn-on-use aliases at their old locations, following
the pattern in `iris/experimental/ugrid.py`:

| Old name | New name |
|---|---|
| `iris.fileformats.netcdf.loader.CHUNK_CONTROL` | `iris.fileformats.cf.loader.CHUNK_CONTROL` |
| `iris.fileformats.netcdf.loader.ChunkControl` | `iris.fileformats.cf.loader.ChunkControl` |
| `iris.fileformats.netcdf.CFNameCoordMap` | `iris.fileformats.cf.saver.CFNameCoordMap` |
| `iris.fileformats.netcdf.CF_CONVENTIONS_VERSION` | `iris.fileformats.cf.saver.CF_CONVENTIONS_VERSION` |
| `iris.fileformats.netcdf.MESH_ELEMENTS` | `iris.fileformats.cf.saver.MESH_ELEMENTS` |
| `iris.fileformats.netcdf.SPATIO_TEMPORAL_AXES` | `iris.fileformats.cf.saver.SPATIO_TEMPORAL_AXES` |

`CHUNK_CONTROL` is the one that matters: it is genuinely shared, and users
reach it by module path. The alias is the **same object**, not a copy, so
existing code keeps working including inside a `with CHUNK_CONTROL.set(...)`.

These names do **not** move, because they are netCDF API and should stay that
way: `netcdf.save`, `netcdf.Saver`, `netcdf.load_cubes`, `netcdf.save_mesh`,
`netcdf.NetCDFDataProxy`, `netcdf.DEBUG`.

Warnings are emitted on **use**, not on import, so simply importing
`iris.fileformats.netcdf` stays quiet. The deprecation is marked
`.. deprecated:: 3.17` and follows NEP 29.

---

## 5. The programme

Nine pull requests into `brownfield`, each opened separately so that every
step gets its own CI signal and can be verified on its own, followed by a
single merge-back into `main`. PR 2.5 was inserted after PR 2 had merged, so
the later numbers are unchanged from the original seven. Each carries the `Agentic` and
`Type: Feature Branch` labels and attributes the contribution to Claude. This
is the delivery plan, not a rehearsal for one: the pull requests below are the
work, and the merge-back is how it reaches users.

**Issues resolve at merge-back, not before.** A GitHub closing keyword only
fires when the pull request merges into the repository's *default* branch, so
`Closes #6977` on a pull request based on `brownfield` would link the issue and
never close it. The feature-branch pull requests therefore write
`Part of #6977`, and the merge-back pull request carries the closing keywords
for the three sub-issues and for any defect a feature-branch pull request
fixes along the way. This is bookkeeping, not caution: #6977, #6979, #6980 and
#7337 are genuinely resolved by this programme, just not one branch merge
earlier than they should be. Issue *state* is not tracked in this document at
all — that lives on GitHub (§12.2).

**Changelog fragments land with the merge-back.** Fragments are named
`<PR-number>.<type>.rst` (`changelog/AGENTS.md`), and a fragment numbered for a
feature-branch pull request would advertise a change that `main` has not yet
received. Established practice on this branch agrees: the two pull requests
already merged into `brownfield`, #7285 and #7287, carry no fragment, while
#7267 into `main` does **[verified]**. Each feature-branch pull request body
therefore states that its fragment is deferred, so the omission does not read
as an oversight, and §5's merge-back subsection lists the fragments owed.

### PR 1 — `iris.fileformats.cf` becomes a package, with tests first

`git mv cf.py cf/_variables.py` and split out `_group.py` and `_reader.py`
along the boundaries in §4.1, with an `__init__.py` that
re-exports the existing public names. Imports updated across the tree. **No
behaviour change and no API change**: the diff is a move plus import edits, so
a reviewer can skim it.

Brings in the unit test coverage from SciTools/iris#7259 by Martin Yeo, rebased
onto `brownfield` and credited in the pull request body.
That branch is named `cf_reader_zarr` and was written for exactly this
refactor; it adds roughly 2300 lines of coverage across nineteen test modules.
Landing it *here*, against today's behaviour, is what makes PR 2 reviewable:
the tests become regression coverage that was written before the rewrite and does
not move with it. A comment on #7259 explains the overlap before the pull
request is opened.

### PR 2 — `CFDataset`, and the CF variable classes rewritten against it

The subject of **#6977**. Adds `cf/dataset.py` and `netcdf/_dataset.py`. Rewrites the
86 `getattr`/`hasattr` sites and the 57 netCDF-API sites in the `cf` package,
`_nc_load_rules/` and `netcdf/` to go through the new interface. Rewires
`CFVariable.__getattr__` onto `.attributes`, with the deprecating
fallback and the attribute-read tracking of §4.3. Fixes the
`_NCZARR_SCALAR_DIMENSION` gap in the three overriding `spans` methods.

No behaviour change other than the `spans` fix. The suite from PR 1 must pass
untouched.

### PR 2.5 — Deprecate `CFVariable.__getattr__`

Inserted after PR 2 had merged (§12.4). `__getattr__` keeps resolving CF
attributes through `.attributes`, and warns when it does, naming `.attributes`
and the key. `IrisDeprecation`, `.. deprecated:: 3.17`, removal one cycle
later under NEP 29. §4.3.

Behaviour only, and deliberately tiny. It is its own pull request because PR 2
has merged and because the programme's rule is that no pull request both moves
code and changes behaviour — folding it into PR 3, a 1000-line relocation,
would bury the one line a reviewer needs to look at.

A normal load must stay silent, and four reads inside Iris stood in the way:
`bounds` and `climatology` in `_nc_load_rules/helpers.py`, `cf_role` and
`start_index` in `netcdf/ugrid_load.py`. The pull request moves them to
`.attributes` before it can claim silence. Finding them took instrumenting
`__getattr__` to log its caller and running the whole suite; grep found two of
the four.

The test that matters loads a file end to end, records the warnings, and
asserts no `IrisDeprecation` among them. It must not promote the warning to an
error instead. `iris.load` captures an exception raised while building a cube
into `iris.loading.LOAD_PROBLEMS`, so a filter of `error` drops the offending
coordinate and the load returns silent and degraded — a test written that way
passes against an implementation that still warns. The test therefore also
asserts the file contributed no `LOAD_PROBLEMS` entry. A second test reaches
`cf_var.units` directly and does warn.

`IrisDeprecation` lives in `iris._deprecation`, and is re-exported from
neither `iris.exceptions` nor `iris.warnings`. A `-W` filter naming either of
those matches nothing, so a test written with it passes either way.

### PR 3 — Relocate the CF loader

`git mv netcdf/loader.py cf/loader.py`, leaving a `netcdf/loader.py` that holds
the netCDF specifics and the deprecating aliases. Still netCDF-only behaviour;
the whole existing suite passes unchanged. Large, mechanical, independently
verifiable.

Also adds the `cache_key=` keyword to `as_lazy_data` and deletes the
`isinstance(data, NetCDFDataProxy)` special case in `iris/_lazy_data.py`
(§4.4), removing that module's import of `iris.fileformats.netcdf`. The
netCDF loader passes the same `repr(proxy)` key it produces today, so this
too is behaviour-preserving — and a test asserts the key is unchanged.

### PR 4 — Zarr loading

The subject of **#6979**. Adds `zarr` to the optional dependencies section of
`requirements/py3{12,13,14}.yml` and regenerates the lock files, once, here.
Adds `fileformats/zarr/` with `_dataset.py`, `_decode.py` and `loader.py`, the
format specification, and the four load-chain changes in §4.7 including the new
`iris.io.load_stores`. Documents Zarr loading in the user guide and the
`iris.fileformats` API reference, including the remote-store URL forms and the
`group=` keyword.

Carries the §6 read tests for the rules that are easiest to get wrong: the
version-aware masking split, both `_FillValue` encodings, the inner-chunk read
unit on a sharded array, and the cache-key staleness and sensitivity cases.

Also carries three changes to generic code that only Zarr can exercise:

- `dimensions` becomes `tuple[str | None, ...]`, and `CFVariable.spans` and
  its three overrides match on `(name, size)` pairs with an anonymous
  dimension matching nothing (§4.4). netCDF behaviour is unchanged by
  construction, and the tests say so on both backends.
- `storage_settings` on `CFDataset` and `CFDatasetVariable` (§4.2), reporting
  what the opened store actually holds.
- `format` on `CFDatasetVariable` (§4.2), naming the concrete Zarr version so
  the version-aware masking split (§4.4) can tell `ZARR_V2` from `ZARR_V3`.
  `CFDataset.format` arrived with PR 5, which merged first; this pull request
  adds the variable's half and `ZarrDataset`'s answer to both it and
  `supports_dtype` (§12.4).

**UGRID meshes load too**, through
`iris.fileformats.netcdf.ugrid_load`. Nothing in that module is netCDF-specific
— it reads a `CFReader`, and `CFReader` over a `ZarrDataset` answers the same
questions — so the Zarr loader calls into it rather than growing a second copy.
The mesh block that was inline in `netcdf/loader.py` becomes
`_prepare_mesh_coords` and `_attach_mesh_coords`, two functions because the
MeshCoords have to be built *before* `_load_cube` and attached *after* it: built
after, `helpers._add_unused_attributes` has already taken the data variable's
`mesh` and `location` attributes and left them on the cube as ordinary
attributes. One netCDF detail survives the move: the "mesh could not be found"
message keeps being raised on the `iris.fileformats.netcdf` logger rather than
`ugrid_load`'s own, which sits at `INFO` and would drop it.

After this pull request, `iris.load("store.zarr")` and
`iris.load("s3://bucket/store.zarr")` work for version 2 and version 3 stores,
mesh data included.

### PR 5 — Relocate the CF saver

`git mv netcdf/saver.py cf/saver.py`, same shape as PR 3. The largest code diff of
the nine, and the relocated module is a pure move, which is precisely why it
is on its own. The branch carries one behaviour change beside the move, in a
netCDF-only module the move does not touch: the #7337 fix below.

The generic half is `_CFSaver`, built from an open `CFDataset`, and private.
`iris.fileformats.netcdf.saver.Saver` subclasses it, supplying the netCDF
vocabulary of storage keywords and four hooks: `_create_string_variable`,
because netCDF stores unicode as bytes over a string dimension;
`_backend_write`, which claims the writes netCDF does itself, to an emulating
variable or to an NCZarr target that cannot be reopened; `_flush_before_close`,
which performs the second of those before the file closes; and `_patch_dataset`,
which hands `iris.site_configuration`'s `cf_patch` hook the unwrapped netCDF4
objects it has been documented as receiving since Iris 1.3. A Zarr saver
implements the first and inherits the rest.

Also `git mv`s `netcdf/_dask_locks.py` to `cf/_dask_locks.py` and rewrites its
netCDF-specific docstring. The code imports only `threading` and four `dask`
modules **[verified]**, so this is a relocation with no behaviour change — it
puts the scheduler-aware locking toolkit where a future Zarr implementation
can reach it (§4.5).

Adds `CFDataset.format` and `CFDataset.supports_dtype` (§4.2), and asks the
latter wherever relocated generic code would otherwise test netCDF format
strings. Gathering the question into one method is what makes #7337 a
one-constant fix: `NetCDFDataset` answers from a list of the formats that
cannot hold every dtype, and that list had been missing the name netCDF4
reports for a 64-bit-offset file. Fixed here rather than carried across
(§12.4, 2026-10-16).

### PR 6 — Zarr saving

The subject of **#6980**. Adds `zarr/saver.py`, the `ZarrDataset` write path, JSON
attribute conversion, masked-data filling, deferred writes, the Zarr-native
encoding keywords of §4.5 and `consolidate_metadata`. Registers the `zarr`
saver, and documents saving alongside the loading documentation from PR 4,
including the S3 pages.

Includes a test that `iris.save(cubes, "out.zarr", compute=False)` returns a
`Delayed` whose `.compute()` completes the store — the deferred save that the
NCZarr path cannot offer (§4.5), and the contract the netCDF path is currently
breaking (§12.3 Q5).

Also carries the §6 write tests for the rules that silently lose data without
them: the write-alignment invariant on a sharded target, the
existing-store refusals, the Zarr-native encoding keywords, and the
bidirectional cross-reader conformance test — xarray must open every store
Iris writes.

After this pull request, `iris.save(cubes, "out.zarr")` works.

### PR 7 — Real-world test data and benchmarks

Integration tests against the cut-down NOAA GFS sample, plus ASV coverage:
`ZarrSave` beside `NetcdfSave` in `benchmarks/benchmarks/save.py`, and a
`"Zarr"` file format in `LoadAndRealise` in `benchmarks/benchmarks/load/`.
Depends on a companion pull request to `SciTools/iris-test-data`, which
carries the store and teaches that repository's index generator to treat a
store as one item rather than descending into its chunks.

**The ESA EOPF sample is not shipped**, though §7 still describes it. Its
licence is a bespoke Copernicus instrument rather than a standard one, and
having it read by someone who handles Copernicus terms did not fit the
schedule it was needed on. What it would have covered is covered without it:
the raise when a root group holds no data variables, the version 2 fill-value
split and nested JSON attributes are each pinned by stores built in
`tmp_path`, and the one gap — reading a fixed-length unicode variable — is a
unit test this pull request adds. §7 keeps the store as cited evidence,
because the rules it motivated are unaffected by whether Iris ships a copy.

### PR 8 — The terms-of-art sweep

`.github/WRITING.md` bans introducing a term of art that appears exactly once
in the repository. This document and the plans under `docs/superpowers/plans/`
were written before that rule existed, so they may carry coinages it would now
reject. The cost is not that they read oddly. A later agent decides whether a
term is safe by checking whether the repository already uses it, so a coinage
that reaches `main` becomes indistinguishable from an established term and
gets copied in good faith. Removing them before the merge is the last point at
which that is cheap.

The sweep covers every prose line the branch adds: run `git diff
main...brownfield` over this document, the plans, the agent instruction files,
docstrings, comments, changelog fragments and the Zarr user documentation
written in PRs 4 and 6. For each candidate term, grep `main`. A term that
appears only on lines this branch added is a coinage — replace it with words
Iris already uses, or keep it and record why it earns its place.

Last of the nine because it reads the finished branch. It changes prose only;
a diff that touches behaviour belongs in the pull request that introduced the
behaviour.

### Merge back — `brownfield` into `main`

Labelled `Type: Merge Back`. This is where the programme becomes a release, and
where three obligations deferred by the feature-branch pull requests are met.

**Closing keywords** for #6977, #6979, #6980 and #7337.

**Changelog fragments**, numbered for the merge-back pull request. Per
`changelog/AGENTS.md`, one pull request may own several fragments of different
types, which is what this needs:

| Type | Covers |
|---|---|
| `feature` | Native Zarr version 2 and version 3 reading, and version 3 writing |
| `dependency` | `zarr` added as an optional dependency; xarray as a test dependency |
| `deprecation` | The relocated public names in §4.8, and `CFVariable.__getattr__` (§4.3) — all warn on use |
| `bugfix` | Attributes whose name collides with a netCDF4 Python member — `shape`, `size`, `dtype`, `name`, `dimensions`, `mask` — are no longer silently dropped on save, nor silently shadowed on load (§12.4, 2026-09-24). Saving int64 data to `NETCDF3_64BIT` narrows it to int32 instead of failing inside the netCDF C library (#7337) |
| `internal` | The `cf` package split and the CF loader/saver relocation |

Every fragment credits `` :user:`claude` `` per `changelog/AGENTS.md`.

**Documentation** is written in PRs 4 and 6, alongside the code it describes,
and becomes visible to users only here. The merge-back checks it builds clean
against `main` with `-W`, since the two branches can drift.

**Issues to raise, not to act on.** One deliberately deferred follow-up,
raised *here* rather than when it was found, so that nobody starts on it while
the programme's pull requests are still in flight and depending on each other:

Raised as [#7353](https://github.com/SciTools/iris/issues/7353), which the
`TODO` in `netcdf/ugrid_load.py` now names.

| What | Why it waits |
|---|---|
| Unify the cube-building loops in `netcdf/loader.py` and `zarr/loader.py`, and with them the format dispatch `load_meshes` duplicates (§2.3) | Raised by @pp-mo reviewing PR 4. Since PR 4 gave the Zarr loader the same mesh handling, the two bodies differ only in how the dataset is opened. The duplicated dispatch is the same defect wearing a different hat, and is the only reason `netcdf/ugrid_load.py` names Zarr: the mesh code it shares with the Zarr loader names no format at all. A `TODO` in that function points here. The refactor is internal — neither `load_cubes` signature moves — so it is safe to do later and disruptive to do now |

**Ordering rationale.** Refactor and feature alternate so that no feature pull
request is large, and every relocation is a separate, skimmable diff. Tests
land before the rewrite they protect. Loading lands before saving because it is
the higher-value half if the programme is cut short. PR 1 to PR 3 are
independent of any Zarr decision and could merge before the rest is agreed.

---

## 6. Testing

Per `lib/iris/tests/AGENTS.md`: pytest style, no network, no unittest classes
in new files.

**Unit.** `lib/iris/tests/unit/fileformats/zarr/` mirrors the module layout.
The `CFDataset` contract gets one shared test body run against both
implementations, so a netCDF/Zarr divergence fails loudly. Stores are built
in-memory or in `tmp_path`.

That shared body is also where `format`, `storage_settings` and
`supports_dtype` are pinned, since the point of each is that it works the
same way whatever is underneath: `format` names the concrete format;
`storage_settings` reports the settings an opened store actually holds, and
round-trips what `create_variable` was given; and `supports_dtype` answers
`False` for `int64` on `NETCDF3_CLASSIC` and `True` on `NETCDF4` and on Zarr.
A separate check greps the `cf` package for `isinstance` against an
implementation class and asserts there are none — the rule in §4.2 is only
worth writing down if something notices when it is broken.

**A capability answer binds the implementation that gave it, over the
dtypes a saver asks about.** Every dtype an Iris saver can reach
`create_variable` with — each numeric width, fixed-length text, and the
big-endian spellings a PP or GRIB load produces — is swept against
`ZarrDataset`, asserting both that `supports_dtype` says `True` and that
`create_variable` then creates it. The sweep does not extend to dtypes no
saver produces: `supports_dtype` is the question asked before narrowing an
integer (§4.2), not a general answer about what a store can hold, and a store that answers the wider
question needs a table of the storage library's data types that nothing
consults and nothing checks. What is pinned for those instead is that a
dtype zarr-python refuses leaves the group as it was.

**A store a test writes cannot pin how a store was written.** A test that
writes an array with zarr-python and reads it back with Iris moves when
zarr-python moves: change the encoding and both halves change together, so
the test still passes while a file written years earlier stops loading. That
is fine for the reader-against-writer question, which is most of them, and
useless for the interoperability question — *this* encoding, which a
published file already contains, must still load. The second needs bytes
that do not move, which means a committed fixture in `iris-test-data` and a
test under `integration/`. Both are worth having, and neither replaces the
other. Fixed-length unicode is the case where it bites, because `<U` is the
dtype whose Zarr encoding is least settled (§12.4, 2026-10-27).

**Integration.** `lib/iris/tests/integration/zarr/` covers round trips through
`stock.realistic_4d_w_everything()`, following the shape of the existing
`integration/netcdf/test_nczarr.py`.

**Chunking and decoding** are unit-testable without a store, which is the main
practical gain from dropping the proxy (§4.4). Each CF decode rule is a pure
function of `(block, parameters)` and is tested on plain ndarrays. The sizing
is tested on the `chunking` values alone:

- a store chunk smaller than the dask target expands to a whole multiple;
- a store chunk larger than the dask target **is** subdivided, because Iris
  sizes with `_optimum_chunksize` and does not then correct for the store's
  own layout (§4.4, 2026-10-20) — and the load warns, naming the variable and
  `CHUNK_CONTROL`;
- an explicit `CHUNK_CONTROL` setting is honoured whether it subdivides or
  not, and does **not** warn: a caller who has pinned a dimension has already
  taken that trade-off, and `AS_DASK` hands the whole decision to Dask;
- a **sharded** array chunks on `Array.chunks`, not `Array.shards`, and a
  partial read of one inner chunk does not fetch the whole shard — asserted on
  bytes fetched through an instrumented store, with the decode layer present,
  since that layer is what defeats slice pushdown (§4.4).

There is no read-side alignment requirement to test: the guard that would
have made the dask chunking tile the store grid in every case was removed on
review of #7336 (§4.4), and the warning is what replaced it. Write-side
alignment is a different invariant, still binding, and tested below.

**Fill values and masking** (§4.4) get the cases that the earlier precedence
got wrong, each on a store built in `tmp_path`:

- an `int16` version 3 array of `[0, 1, 2]` with **no** CF attributes and the
  default `fill_value=0` loads with **nothing masked**;
- a CF `_FillValue` that differs from the storage fill masks the CF value and
  not the storage one;
- the same array written as version 2 **does** use `fill_value` as the mask
  source, pinning the version split;
- a floating `_FillValue` reads correctly from both the base64 form and a plain
  JSON number, including a finite sentinel rather than only NaN;
- a `_FillValue` that is neither warns, names the variable, and loads;
- a **masked cube round-trips its mask** through save and load, which is the
  test that catches a saver setting the storage `fill_value` without also
  writing the `_FillValue` attribute (§4.5).

**Write alignment** (§4.5) is tested where it bites: a sharded target whose
shards are larger than its chunks, stored from a source aligned to the inner
chunk, must either be rechunked to the shard first or refused — never written
unaligned. The regression case is the reproduction in §4.5, which fails 12
times in 12 without the fix, so a single-trial test is enough to catch it.

**Writing into an existing store** (§4.5) is tested for what it refuses as
much as for what it does: `mode="w-"` raises on an existing target;
`mode="a"` with `group=` adds a group and leaves the existing one byte-for-byte
intact; `mode="a"` onto a name that already exists in the target group raises
and names it; and re-consolidation after an add is asserted by opening the
store with a default reader and seeing the new group. There is no append test
because there is no append.

**Encoding keywords** (§4.5) get one test each way: the Zarr-native names
reach the array (`compressors`, `chunks`, `shards` are readable back off
`Array.metadata`, and through `CFDatasetVariable.storage_settings`), and a
netCDF name such as `zlib=True` raises `TypeError` whose message names the
Zarr replacement. The second is the one that stops the translation layer
growing back by accident.

**Cross-reader conformance** (§4.5) is bidirectional and is the check that
would have caught the `_FillValue` encoding error: xarray opens every store
Iris writes — asserted on the dataset open, since the failure mode is a
`TypeError` during open — and Iris loads a store xarray wrote, for `float32`
NaN, a finite floating sentinel and an integer sentinel.

**The dimension contract** (§4.4) is tested as the contract, not as a list of
stores, because every case below is conforming Zarr that a reader may meet:

- an array with no `dimension_names` at all loads, with anonymous dimensions;
- an array with *some* null entries loads, naming the dimensions that are
  named and leaving the rest anonymous;
- two arrays sharing a name at the same length share a dimension, and their
  coordinates attach;
- two arrays sharing a name at **different** lengths do not, and the dataset
  warns rather than raising, and neither array gets the other's coordinates;
- two anonymous dimensions of the same length do not match each other, within
  one array or across two;
- a `dimension_names` whose length is not the array's rank warns and loads
  anonymous;
- the same `spans` suite runs against netCDF, where it must give identical
  answers, since `(name, size)` matching is a widening and not a change.

**The `cache_key=` change** (§4.4, PR 3) is pinned by asserting that the netCDF
loader produces the identical key to today's `repr(proxy)`, so the removal of
the `isinstance` branch in `iris/_lazy_data.py` cannot silently lose the
array-sharing it exists to provide. The Zarr key gets the staleness cases: a
store rewritten in place with a changed shape, and one with a changed
`fill_value` over unwritten chunks, must each miss the cache.

It also gets the sensitivity cases that make `Array.metadata.to_dict()` safe to
rely on without the Zarr specification defining it (§4.4): the key is stable
across a reopen of an unchanged array, and changes when each of shape, chunks,
shards, dtype, `fill_value`, codecs, `dimension_names` and attributes changes.
These are the tests that would fail if a zarr-python release stopped carrying
one of those, which is the whole reason for keying on an opaque document.

Note that the `["nczarr", "xarray"]` parametrisation in that module is **not**
about the xarray package: both are netCDF-c NCZarr URL modes, and `xarray` is
the mode that writes `_ARRAY_DIMENSIONS`.

**Cross-reader testing.** xarray is added as a **test-only** dependency, so
that a handful of integration tests can assert that xarray reads what Iris
writes. This is the check that justifies the JSON-native attribute decision in
§4.5: if xarray cannot read Iris output, the decision was wrong. The cost has
been measured — `conda install -n iris-dev -c conda-forge xarray` adds
**exactly one package** and updates nothing **[verified]**, because xarray's
runtime requirements (NumPy, pandas, packaging) are already Iris dependencies.
No `skip_gdal`-style guard is therefore needed, and xarray goes into the test
section of `requirements/py3{12,13,14}.yml` alongside the other test-only
packages. It lands in PR 6, with the saver it validates.

**Version 2 reading** is tested two ways. Synthetic fixtures are written by
zarr-python with `zarr_format=2` and `_ARRAY_DIMENSIONS` set by hand, since
zarr-python refuses to write version 2 dimension names itself **[verified]**.
Separately, the existing NCZarr `mode=xarray` save path already produces a
version 2 store with `_ARRAY_DIMENSIONS`, so it generates realistic version 2
fixtures with no new dependency, and gives a direct check that the native
reader and the NCZarr writer agree.

**Remote stores** are covered by an in-memory store and a local directory
store only. No test touches the network. The URL path is exercised by checking
that the right store is constructed, not by fetching.

**Skipping.** A `pytest.importorskip("zarr", minversion="3.1.0")` in each Zarr
test package's `__init__.py`, which covers everything written under it. A test
written *outside* those packages that reaches the Zarr backend carries its own
`importorskip` in the test body, rather than at the top of its module: the
module it is in also holds netCDF tests, and skipping those where Zarr is
missing would trade a new failure for a silent gap. Iris without zarr
installed must show no new failures and no quietly skipped netCDF test.

---

## 7. Real-world test data

Two sources. Only the first is contributed to `SciTools/iris-test-data`, via
the fork `trexfeathers/iris-test-data`, default branch `master`; §5 says why
the second is cited here but not shipped.

**NOAA GFS, dynamical.org** — the version 3 fixture. Confirmed by fetching
`https://data.dynamical.org/noaa/gfs/forecast/latest.zarr/zarr.json`:
`zarr_format: 3`, 33 consolidated members, CF attributes including
`standard_name`, `units`, `axis`, `calendar` and `_FillValue`, version 3
`dimension_names`, sharded Blosc/zstd codecs, and a scalar `spatial_ref`
variable carrying `crs_wkt`. Licensed CC BY 4.0; the attribution string and
DOI 10.5281/zenodo.18777399 travel with the data.

**This endpoint is documented as closing on 30 September 2026.** The subset has
therefore already been cut, ahead of the rest of the programme; §12.5 holds its
current location. It is 1.4 MB, 35 files, 12
members, 2 forecast initialisations x 8 lead times x 120 x 120 points, for
`temperature_2m`, `wind_u_10m`, `wind_v_10m` and `precipitation_surface`. It
keeps the sharding codec, the scalar `spatial_ref` variable, the
two-dimensional `valid_time` auxiliary coordinate, all source attributes
verbatim including the base64 `_FillValue`, and the `CC-BY-4.0` licence and
attribution in the root group.

`spatial_ref` is a CRS variable but **not** a grid mapping as CF defines one:
the data variables name it in `coordinates` and declare no `grid_mapping`
attribute, so Iris builds no coordinate system from it **[verified]**. §12.4
records what follows for the fixture, and it is why the synthetic store in
`integration/zarr/fixtures.py` is kept rather than replaced.

Two of those are depended on rather than incidental. The **sharding codec**
makes this the fixture that exercises the read-unit rule in §4.4 and the
write-alignment invariant in §4.5, the two rules in this design most easily got
wrong; keeping it is what stops those regressions being caught only in
synthetic tests. The **base64 `_FillValue`** is retained as the cross-reader conformance
case — it is xarray's version 3 encoding, not a producer defect (§4.4).

**ESA EOPF Sentinel samples** — the version 2 and deep-group-hierarchy
store, exercising the `group=` keyword and the `_ARRAY_DIMENSIONS` path.

**Cited as evidence, not shipped as a fixture.** PR 7 dropped it on licence
grounds (§5), so nothing below is a claim about a file in
`SciTools/iris-test-data`. It is all still a claim about a store that exists
and that a reader will meet, which is what §1 cites a real store for. Every
property named here was re-confirmed against the live service on 2026-10-26.

**Confirmed version 2 by reading the store** **[verified]**. For a Sentinel-2
L2A product under
`https://data.eodc.eu/collections/EOPF_ZARR/products/cpm_v270/S02MSIL2A/`,
`zarr.json` returns HTTP 404 while `.zgroup` returns HTTP 200 containing
`{"zarr_format": 2}`; opening the root with zarr-python reports
`zarr_format: 2`. Dimension names are carried on `_ARRAY_DIMENSIONS`
throughout. The service is migrating to version 3; until it does, this is a
more realistic version 2 sample than anything synthetic.

Two properties of this store earn it a place beyond "it is version 2":

- **The root group holds no arrays at all**, only subgroups:
  `conditions/geometry`, `conditions/mask/detector_footprint/{r10m,r20m,r60m}`,
  `conditions/meteorology/{cams,ecmwf}` and
  `measurements/reflectance/{r10m,r20m,r60m}`. Loading the default root group
  yields nothing, which makes the §4.6 design — raise a message naming the
  groups that *do* hold data — a necessity rather than a nicety.
- It uses `<U7` and `<U3` fixed-length unicode dtypes, which #6961 notes are
  not strictly Zarr-supported. A real store already contains them, so the
  reader needs a defined answer.

The `measurements/reflectance/r10m` group holds `b02`, `b03`, `b04` and `b08`
as `(10980, 10980)` `uint16` with `fill_value` 0, plus `x` and `y` coordinate
arrays — so a cropped window of one or two bands is the natural cut-down.
Each band carries `scale_factor`, `add_offset`, `units`, `long_name`,
`valid_min` and `valid_max` as flat, correct CF attributes — so this fixture
exercises the `zarr/_decode.py` unpacking path on real data — **and** a
redundant `_eopf_attrs` object duplicating them one level down
**[verified]**. The nested object is producer bookkeeping, not a relocation of
the CF metadata. It is the §4.4 nested-attribute case in its mildest form:
Iris reads the flat attributes and must simply carry the nested one through
without choking on it.

Target size is a few megabytes each: one or two variables, a handful of time
steps, a cropped spatial window, with the group structure and codec variety
preserved because that is what is being tested.

---

## 8. Risks

| Risk | Mitigation |
|---|---|
| dynamical.org closes before the subset is pulled | Pull within days; the design does not otherwise depend on it |
| PR 5 is a 3000-line diff | Pure `git mv` plus import edits, no behaviour change, full suite green |
| CF-Zarr conventions are still a moving target | Iris writes plain unprefixed CF attributes, which is what the draft and xarray both do; no `zarr_conventions` block is written until the specification settles |
| zarr-python uses Effective Effort Versioning, not semantic versioning | Pin `>=3.1.0`, the oldest release this code actually runs on, and rely on CI to catch drift. `>=3.0.8` was chosen for being above the known data-loss bug, but was never executed: 3.0.x returns a `DataType` enum from `Array.metadata.to_dict()`, which `cache_key` cannot serialise, so every lazy read fails **[verified]** |
| Attribute dtype loss surprises someone | Documented; round-trip tests assert values not dtypes; xarray reads the output (§6); base64 remains available as a later opt-in |
| Designing against one publisher's files produces brittle code | Every behaviour in §4 is justified from the Zarr and CF specifications first; a real file is cited only as evidence that a path will be exercised. Where a file is non-conforming it is labelled a malformation and handled with a warning, never by bending the reader (§4.4) |
| Mistaking a de-facto convention for a publisher's mistake — the inverse risk, and the one that actually bit | Before calling a file non-conforming, check whether an independent reader *depends* on the form. The `_FillValue` encoding failed that check: it was xarray's, and the numeric alternative made Iris output unopenable (§4.4). The bidirectional cross-reader tests in §6 are the standing guard |
| Consolidated metadata is not in the version 3 specification | Written by default because remote stores are unusable without it; controllable by keyword; readers that ignore it still work |

---

## 9. Out of scope

- Writing Zarr version 2.
- **Appending to, or modifying, data that a store already holds.** Iris does
  not do this for netCDF either, and the obstacle is not the storage format:
  deciding whether incoming data is compatible with what a file already holds
  — dimensions, coordinate values, units, attributes — is a data-model
  problem that Zarr leaves exactly where it found it. `mode="a"` adds *new*
  arrays and groups to an existing store and does nothing else; the
  create-once invariant in §4.5 is what holds the line.
- Reworking the netCDF saver's `createVariable` keyword API (§4.5,
  [#7328](https://github.com/SciTools/iris/issues/7328)), and checking
  attribute content against netCDF's constraints before saving (§4.5,
  [#7329](https://github.com/SciTools/iris/issues/7329)). Both are breaking or
  behaviour changes to the netCDF saver, which PR 5 relocates unchanged.
- Walking or loading multiple groups in one call.
- GeoZarr and the proposed Zarr-CS coordinate-system convention.
- Icechunk, virtual Zarr and Kerchunk reference stores. Icechunk is the
  ecosystem's answer to transactional Zarr writes; §4.5 says so where the
  limitation bites.
- **Building** multi-process write coordination for Zarr — see below.
- Any change to the existing NCZarr path other than the `spans` bug fix.
- Adding an fsspec, s3fs or gcsfs dependency to Iris.

Multi-process write coordination is deferred for size only. It is something Iris
offers for netCDF and other libraries do not, it is asked for by name, and zarr-python offers
nothing to build on — version 3.4.0 warns `"synchronizer is not yet
implemented"` **[verified]**, so it will be Iris's own machinery when it comes.
§4.5 lists the four provisions that keep it a later addition rather than a
redesign, and the write-alignment invariant it depends on is a correctness
requirement of the first release regardless. Anything in review that would
break those provisions should be treated as in scope, not out of it.

---

## 10. The parked question: the CF attribute model on JSON

Everything else raised at review is settled and recorded in the decision log
at §12.4. This one is not, and it is left open deliberately.

It is one question with two faces, and the design currently answers both
provisionally:

- *Writing* (§4.5): JSON-native conversion, losing the NumPy dtype of
  attributes, versus a base64 envelope carrying `dtype` and `raw` as offered in
  #6961.
- *Reading* (§4.4): what to do with an attribute value that is a legal JSON
  object or array and has no CF equivalent — carry it opaquely, flatten it,
  drop it with a warning, or define a convention.

The provisional answer in both cases is **JSON-native**: convert on write,
carry through untouched on read. It is what xarray does and what makes Iris
output readable by the wider Zarr ecosystem. The design is deliberately
arranged so that changing this answer later touches only the attribute
conversion in `zarr/_dataset.py` — nothing in the loader, the saver or the
`CFDataset` interface depends on it.

**SciTools/iris#7288** tracks the discussion, with the relevant specification
citations (Zarr v3 "arbitrary JSON literal"; CF §2.5.1 "of the same type as its
variable") and the two real-world examples from §4.4.

---

## 11. References

- SciTools/iris#6961 — Zarr I/O, parent issue
- SciTools/iris#6977, #6979, #6980 — the three sub-issues
- SciTools/iris#7259 — `cf.py` unit test coverage, by Martin Yeo
- SciTools/iris#7288 — the parked CF attribute model question (§10)
- Zarr specifications: https://zarr-specs.readthedocs.io/
- Zarr v3 core specification, the source for the `dimension_names` rules in
  §2.4 and the contract in §4.4:
  https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html
- zarr-python: https://zarr.readthedocs.io/
- CF conventions for Zarr: https://github.com/zarr-conventions/CF
- NCZarr: https://docs.unidata.ucar.edu/nug/current/ncZarr_head.html
- NOAA GFS archive: https://data.dynamical.org/noaa/gfs/forecast/
- xarray's Zarr backend, the reference implementation for the fill-value and
  write-alignment conventions in §4.4 and §4.5:
  https://github.com/pydata/xarray/blob/v2026.07.0/xarray/backends/zarr.py
- pydata/xarray#10831 — shard-aligned writes, the corruption §4.5 guards
  against: https://github.com/pydata/xarray/issues/10831

---

## 12. Progress

The live record for the programme. Everything with a state belongs here;
the rest of this document describes the design and should change only when
the design changes.

### 12.1 Pull requests

Scope for each is in §5. Dependencies are strictly sequential within the
`cf`/`netcdf` refactor chain (1 → 2 → 3 → 5); the Zarr features (4, 6) depend
on the relocation before them, and PRs 7 and 8 depend on everything. PR 2.5 is
the exception: it touches only `cf/_variables.py`, so it needs PR 2 and
nothing else, and can land beside any of the others.

| # | Title | State | Link |
|---|---|---|---|
| 1 | `iris.fileformats.cf` becomes a package, with tests first | Merged | [#7298](https://github.com/SciTools/iris/pull/7298) |
| 2 | `CFDataset`, and the CF variable classes rewritten against it | Merged | [#7303](https://github.com/SciTools/iris/pull/7303) |
| 2.5 | Deprecate `CFVariable.__getattr__` | Merged | [#7333](https://github.com/SciTools/iris/pull/7333) |
| 3 | Relocate the CF loader | Merged | [#7316](https://github.com/SciTools/iris/pull/7316) |
| 4 | Zarr loading | Merged | [#7336](https://github.com/SciTools/iris/pull/7336) |
| 5 | Relocate the CF saver | Merged | [#7338](https://github.com/SciTools/iris/pull/7338) |
| 6 | Zarr saving | Merged | [#7346](https://github.com/SciTools/iris/pull/7346) |
| 7 | Real-world test data and benchmarks | Merged | [#7349](https://github.com/SciTools/iris/pull/7349); the preview at [trexfeathers/iris#101](https://github.com/trexfeathers/iris/pull/101) is closed, and its review threads stay there |
| 8 | The terms-of-art sweep | Merged | [#7350](https://github.com/SciTools/iris/pull/7350) |
| 9 | Action the whole-branch audit of `brownfield` | In review | [#7354](https://github.com/SciTools/iris/pull/7354) |
| — | **Merge back** `brownfield` → `main`: closing keywords, changelog fragments, docs | In progress | [#7309](https://github.com/SciTools/iris/pull/7309), labelled and carrying the closing keywords. The five fragments of §5 are on `brownfield`, numbered for it. Still owed: the `-W` documentation build against `main` |

Companion work outside `SciTools/iris`:

| Repository | Purpose | State | Link |
|---|---|---|---|
| `SciTools/iris-test-data` | Cut-down NOAA GFS (v3) fixture for PR 7, and a `.zarr` directory indexed as one item | Merged, released as v2.31 | [#98](https://github.com/SciTools/iris-test-data/pull/98) |
| `SciTools/iris-test-data` | The repository-wide licence statement, which #98's data does not fit | Raised, not for this programme to settle | [#99](https://github.com/SciTools/iris-test-data/issues/99) |
| `SciTools/iris-test-data` | Stored `<U3` and `<U7` fixtures in Zarr v2 and v3, so that reading them is pinned against bytes that do not move | Merged, released as v2.32 | [#100](https://github.com/SciTools/iris-test-data/pull/100) |

States are `Not started`, `Drafted`, `Built, awaiting PR N` (work complete on
a branch based on another pull request not yet merged, with no number of its
own worth recording), `In review`, `Changes requested`, `Merged` or
`Abandoned`. Record the pull request number and its state as soon as it is
opened, not when it merges.

There is deliberately no `Closes` column and no changelog-fragment column:
both obligations belong to the merge-back, not to the feature-branch pull
requests. See §5.

### 12.2 Related work

Issue state is tracked on GitHub, not here. This table says what each item is
*for* in this programme, and nothing about whether it is open. The three
sub-issues are resolved by the merge-back pull request, which is where the
closing keywords live (§5).

| Item | What it is to this programme |
|---|---|
| [#6961](https://github.com/SciTools/iris/issues/6961) | The requirement. Parent issue for Zarr I/O |
| [#6977](https://github.com/SciTools/iris/issues/6977) | Implemented by PR 2; closed at merge-back |
| [#6979](https://github.com/SciTools/iris/issues/6979) | Implemented by PR 4; closed at merge-back |
| [#6980](https://github.com/SciTools/iris/issues/6980) | Implemented by PR 6; closed at merge-back |
| [#7288](https://github.com/SciTools/iris/issues/7288) | The parked attribute-model question this design raised (§10) |
| [#7291](https://github.com/SciTools/iris/issues/7291) | The deferred-save return type this design turned up (§4.5, Q5). Not fixed by this programme |
| [#7328](https://github.com/SciTools/iris/issues/7328) | The netCDF `createVariable` keyword API (§12.4). Out of scope (§9); the Zarr saver avoids the pattern rather than inheriting it (§4.5) |
| [#7329](https://github.com/SciTools/iris/issues/7329) | Checking attribute content against netCDF's constraints before saving (§12.4). Out of scope (§9); the Zarr write path already has the policy (§4.5) |
| [#7332](https://github.com/SciTools/iris/issues/7332) | The UGRID loader's unguarded `cf_role` and `start_index` reads, turned up by PR 2.5 (§5). Not fixed by this programme |
| [#7337](https://github.com/SciTools/iris/issues/7337) | The netCDF saver's int64 failure on `NETCDF3_64BIT`, turned up by PR 5. Fixed by PR 5; closed at merge-back |
| [#7259](https://github.com/SciTools/iris/pull/7259) | @trexfeathers' unit test coverage for `cf.py` (`cf_reader_zarr`, +2361/-643), carried into PR 1 with credit. Post a courtesy comment before opening PR 1 |

### 12.3 Open questions

| # | Question | Provisional answer | Tracked | Blocks |
|---|---|---|---|---|
| Q1 | How should the CF attribute model map onto JSON, on write and on read? | JSON-native both ways (§4.4, §4.5) | #7288, §10 | Nothing. Changing it touches only the attribute conversion in `zarr/_dataset.py` |
| Q9 | Should a user be able to tell the loader that two same-named, same-length dimensions in different Zarr arrays are *not* the same dimension? The version 3 specification permits it, since a name guarantees nothing across arrays | No control. Treating that pair as one dimension is what xarray, NCZarr and netCDF all do, so a store meaning otherwise is relying on something no reader implements. Add one if a real store turns up that needs it | §4.4 | Nothing |
| Q5 | `iris.save(..., compute=False)` returns a tuple, not the documented `Delayed`, so `result.compute()` raises `AttributeError` **[verified]** | Caused by #6451 adapting to dask/dask#11844; the code is right and the docstrings were left behind. Not fixed here — PR 5 is behaviour-preserving. `zarr/saver.py` returns a real `Delayed` and tests it | [#7291](https://github.com/SciTools/iris/issues/7291) | Nothing. `zarr/saver.py` returns a real `Delayed` and tests `.compute()`; the netCDF path is unchanged |
| Q6 | The `as_lazy_data` cache is process-wide and keyed on metadata, so it cannot detect a store whose chunk contents changed under identical metadata. Should it be scoped to a load session instead? | Metadata identity closes the cases that were reproduced (§4.4) and matches the netCDF key's existing strength, so it ships. Session scoping is the durable fix and would cover both formats | §4.4 | Nothing |
| Q7 | Iris writes a floating `_FillValue` as base64 to stay readable by xarray, deviating from CF §2.5.1. Should the deviation be raised with the CF-Zarr conventions group rather than carried privately? | Carry it now, since the alternative is unreadable output; take it upstream to zarr-conventions/CF so the convention settles rather than each reader guessing | §4.4, §4.5 | Nothing |
| Q8 | `_add_grid_mapping_to_dataset` sets its CF grid-mapping parameters by Python attribute assignment, bypassing the ASCII-to-bytes coercion every other saved attribute goes through — so `crs_wkt` is written as `NC_STRING` while `grid_mapping_name` is `NC_CHAR`. Should they be regularised? | Not in this programme. PR 2 kept them on a named netCDF4 handle (`grid_variable`) rather than change what lands in the file. Regularising is a one-line-per-parameter change with a real CDL diff, and belongs in its own pull request | §4.5 | Nothing. PR 6 added the `_grid_mapping_writer` hook, which hands back a function taking a parameter name and a value: netCDF's writes onto its own object and keeps its own encoding, every other store's writes into `.attributes`. Review asked for the function rather than an assignment proxy, so that the store-dependent step is visible at each call site; that also leaves the call sites in the shape regularisation needs, reducing it to deleting netCDF's override |

Close a question by moving it to §12.4 with the date and the answer. Do not
delete it.

### 12.4 Decision log

Append-only. Each entry is the decision, not the discussion.

**2026-09-21 — before design, agreed with @trexfeathers**

- `zarr` is an optional, lazily imported dependency.
- Extract the format-agnostic CF machinery out of `iris.fileformats.netcdf`,
  with warn-on-use deprecation aliases at the old public names.
- Write Zarr version 3 only, shaped so version 2 write is a later small change.
- Read both version 2 and version 3.
- Pass remote URLs straight to zarr-python; add no fsspec/s3fs dependency and
  handle no credentials.
- Load and save the root group by default, with a `group=` keyword.
- Source real-world test data from NOAA GFS (dynamical.org) and the ESA EOPF
  Sentinel samples.
- Carry the test modules from #7259 into the programme, with credit.

**2026-09-21 — at review of the first draft, agreed with @trexfeathers**

- **Module layout:** `iris.fileformats.cf` becomes a package, not three flat
  sibling modules. §4.1. The move became PR 1, on its own, so the programme
  went from six pull requests to seven.
- **Cross-reader testing:** xarray is added as a test-only dependency. Measured
  at exactly one extra conda package in `iris-dev`, so no `skip_gdal`-style
  guard is needed. §6.
- **EOPF's role:** confirmed Zarr version 2 by reading `.zgroup`, so it keeps
  its role as the version 2 and deep-group fixture. §7.
- **Attribute model:** parked rather than decided; JSON-native is provisional.
  Q1 above, issue #7288, §10.
- **Method:** behaviour is justified from the Zarr and CF specifications, and a
  real file is cited only as evidence that a code path gets exercised. Two
  earlier claims credited to "real data" were re-examined under this rule:
  ~~the base64 `_FillValue` turned out to be a publisher's CF violation~~
  **— wrong, corrected 2026-09-23 below; it is xarray's version 3 encoding —**
  and nested JSON attributes turned out to be already in the Zarr
  specification. Now recorded in `lib/iris/AGENTS.md`.

**2026-09-22 — agreed with @trexfeathers**

- ~~**This programme is a proof of concept**, with official pull requests to
  follow.~~ **Superseded the same day** — see the next entry.
- **Issue state is not tracked in this document.** It lives on GitHub. §12.2.
  *(Survives the retraction above; it is a rule about what a spec is for.)*
- **Seven separate pull requests**, not a collapsed branch. Per-step CI and
  independent verification are worth the extra cycles.

**2026-09-22 — retraction, agreed with @trexfeathers**

- **This is the delivery plan, not a proof of concept.** @trexfeathers: "I was
  mistaken to introduce talk of proof-of-concept. This spec is THE spec we will
  be using, and I need to see your strategy for real, even if everything is
  being isolated to the feature branch." The programme is unchanged in shape;
  what changes is that it is expected to reach users.
- **Issues resolve at merge-back.** A closing keyword only fires on merge into
  the default branch, so the feature-branch pull requests write `Part of
  #NNNN` and the merge-back carries `Closes`. §5.
- **Changelog fragments land with the merge-back**, for the same structural
  reason and matching established practice on this branch: #7285 and #7287
  carry no fragment, #7267 into `main` does **[verified]**. The merge-back owes
  five fragments; §5 lists them. This supersedes the earlier "changelog no"
  reasoning, which was justified by the proof-of-concept framing rather than by
  how the repository works.
- **Tests are required on every pull request**, unchanged. `tests/AGENTS.md`.

**2026-09-22 — cross-cutting design review, with @trexfeathers**

- **The `CFUGrid*` classes stay with the other variable classes.** @trexfeathers
  asked why they warranted a private module of their own; they did not. They
  are peers of the classic classifiers, share the private `_is_str_dtype`
  helper, and appear in the same tuples in `CFReader` and `CFGroup`. The
  earlier four-way split was a line count in search of a rationale. `cf`
  splits three ways instead, and `_variables.py` is allowed over the
  ~1000-line aim. §4.1.
- **`CFVariable.__getattr__` works identically for both backends.** @trexfeathers
  asked whether `lib/iris/AGENTS.md` overreached in banning `__getattr__`. It
  did, in one place, and the spec was worse: it had the accessor raise
  `TypeError` for Zarr-backed variables, which put a hole in the abstraction §4.2
  exists to provide. `__getattr__` now reads through `.attributes` on the base
  class for netCDF and Zarr alike, drops the `setattr` instance caching, and
  keeps a one-release deprecating fallback to the netCDF4 object. §4.3.
- **The `getattr` rules in `lib/iris/AGENTS.md` are narrowed, not lifted.**
  `getattr(var, "cf_role", "")` was never banned — the rule says *computed*
  names and *string dispatch*, and `iris.fileformats` has 42 constant-name
  lookups and **zero** dispatch sites **[verified]**. That stands, with a
  clarifying clause. The blanket `__getattr__` ban is replaced by a checkable
  exception: open-ended data keys read from a file, forwarding to a declared
  `Mapping`, with that `Mapping` as the path library code takes.
- **Re-exporting from `cf/__init__.py` needs no justification.** @trexfeathers
  noted that `lib/iris/AGENTS.md` made surfacing low-level objects at a higher
  level read as naughty, and that the spec had written a defensive paragraph in
  response. Neither was right: `iris.mesh` already re-exports from four
  modules across two subtrees, and the "do not add indirection" rule is about
  implementation layers. `AGENTS.md` now states the pattern positively, with
  the conditions that keep it greppable — verbatim, static, `__all__`, no
  renaming, no conditional imports. §4.1.
- **Multi-process writing stays out of scope, but the design must not
  preclude it.** @trexfeathers: it is "SPECIFICALLY DESIRED by multiple users, and
  is a USP of Iris when it comes to NetCDF". Four provisions added in §4.5:
  `_dask_locks.py` relocates to `cf/` in PR 5, `CFDatasetVariable.write_handle`
  becomes the coordination seam, the lock stays inside the dataset
  implementation, and `CFDataset` carries `mode` from the start.
- **The chunk-alignment invariant is a correctness requirement now.** Writing
  `da.store(..., lock=False)` is only safe where the lazy source tiles the Zarr
  chunk grid exactly; two tasks sharing a chunk silently lose one update. The
  saver derives `chunks` from the source's dask chunking, and rechunks the
  source when the caller forces a conflicting `chunksizes=`. §4.5.
- **`finalise()` is separate from `close()`.** Consolidating metadata is
  one-shot and belongs to the returned `Delayed` under `compute=False`; N
  workers consolidating one metadata object would race. §4.2, §4.5.
- **Store durability was an oversight; now covered in §4.5.** @trexfeathers asked
  whether metadata/data desynchronisation is impossible in the Iris write
  chain. It is for a fresh store — metadata is written once at array creation
  and never edited — but not for `save(..., group=...)`, which writes into a
  store that may already exist. Both hazards confirmed against zarr 3.4.0
  **[verified]**: a missing chunk reads back as `fill_value` with no warning,
  and consolidated metadata goes silently stale so a default reader cannot see
  arrays added without re-consolidation.
- **The create-once invariant is written down as a constraint**, not left as an
  accident of the current chain: Iris never resizes, rechunks or changes the
  dtype, `fill_value`, codecs or dimension names of an existing array. It is
  also most of the safety argument for future parallel writes. §4.5.
- **`save` defaults to `mode="w-"` — raise if the target exists.** Chosen by
  @trexfeathers over matching the netCDF saver's clobber, because a Zarr clobber is
  many non-atomic deletes and an interrupt destroys the old store without
  completing the new one. `mode="w"` opts back in; `mode="a"` is what `group=`
  needs. Re-consolidation is mandatory when adding to a consolidated store.
- **No detection of a half-written store, and write-to-temp-then-rename is rejected.**
  Directory rename is atomic on POSIX but object stores have no equivalent, so
  the guarantee would evaporate where Zarr is most used. Icechunk is the
  ecosystem's answer and stays out of scope; the documentation says so. §4.5.
- **There is no `ZarrDataProxy`.** @trexfeathers asked whether the netCDF proxy
  classes are actually necessary for Zarr, given that chunks are inherent to
  the store. They are not. Every reason `NetCDFDataProxy` exists is a
  netCDF4/HDF5 reason — an unpicklable `Variable`, a thread-unsafe library, an
  open file handle — and none holds for Zarr, where `zarr.Array` is picklable
  **[verified]** and a chunk is an independent object needing no lock. Two of
  the draft's three justifications for a proxy were false on inspection; the
  third, the dask cache key, wants a hashable identity rather than a class.
  §4.4.
- **CF decoding is an explicit dask graph layer**, not hidden inside a proxy's
  `__getitem__`: lazy, inspectable, fuseable, and testable without a store.
  §4.4.
- **`as_lazy_data` gains `cache_key=`**, and `iris/_lazy_data.py` stops
  importing `NetCDFDataProxy` from `iris.fileformats.netcdf`. The netCDF loader
  passes the key it produces today, so the change is behaviour-preserving.
  PR 3. §4.4.
- **Read-side chunk alignment, mirroring the write-side invariant.** A Zarr
  chunk is the atomic unit of storage, so dask chunking must never subdivide
  it. `_optimum_chunksize` ordinarily expands to whole multiples, but **shrinks
  below the store chunk when the store chunk already exceeds the 128 MiB dask
  target** — `(8000, 8000)` becomes `(2000, 8000)`, so four tasks each fetch
  and decompress the same 488 MiB object **[verified]**. The Zarr loader rounds
  up instead, and warns when the store's layout is the binding constraint.
  §4.4.
- **No `ZarrWriteProxy` either, but `write_handle()` stays.** @trexfeathers asked
  whether the write proxy is purely multi-process machinery and so purely
  future scope. It is not: `NetCDFWriteProxy`'s first job is to be a
  `__setitem__` target that outlives the closed `Dataset`, which a deferred
  save needs even single-threaded. The lock is its second job. Zarr needs
  neither — nothing to close, `zarr.Array` picklable, distinct chunks
  independent — and the delayed graph was verified to survive
  `pickle.dumps`/`loads` before computing. `write_handle()` is therefore
  justified by present netCDF need, not by future-proofing. §4.5.
- **Native Zarr restores deferred saving, which NCZarr gave up.**
  `Saver.__exit__` computes NCZarr writes eagerly because netCDF-c cannot
  reopen a Zarr store for deferred writes. Going direct removes that
  limitation, so `compute=False` works for Zarr; PR 6 tests it. §4.5.
- **Found in passing, not fixed:** `iris.save(..., compute=False)` returns a
  tuple rather than the documented `Delayed`, so the documented
  `result.compute()` raises **[verified]**. Untested because every internal
  caller uses `dask.compute`. Q5 in §12.3; a netCDF issue of its own.

**2026-09-23 — review of #7292 by OpenAI Codex, posted by @bjlittle**

Five findings, all reproduced against `zarr 3.4.0` / `dask 2026.7.1` /
`xarray 2026.7.0` and all accepted. Three were outright design errors, not
omissions. The pattern behind four of the five is the same: a *storage*
property was read as a *semantic* one.

- **Shards, not chunks, are the write-alignment unit.** The invariant licensing
  `lock=False` was stated over the chunk grid. Dask chunks that tile the chunk
  grid exactly still lost 72–96 of 128 values in 12 of 12 trials when eight
  inner chunks shared a shard **[verified]**. Restated over the write grid;
  aligning to the shard fixes it. xarray already does this and the earlier
  draft cited `safe_chunks` while under-specifying it. §4.5.
- **Zarr `fill_value` does not mean CF missing.** The precedence had the
  storage field beat the CF attribute. zarr-python defaults `fill_value` to
  zero, so `[0, 1, 2]` with no CF attributes had its valid zero masked, and
  since the field is required on version 3 the CF fallback was dead code
  **[verified]**. Now version-aware, matching xarray's
  `use_zarr_fill_value_as_mask`. §2.4, §4.4.
- **The base64 `_FillValue` is xarray's convention, not a malformation.**
  `base64(struct.pack("<d", nan))` is exactly `'AAAAAAAA+H8='` **[verified]**,
  and writing the numeric form the spec specified makes the store
  **unreadable** by default xarray, failing the whole dataset open with
  `TypeError` **[verified]**. Iris reads both forms and writes base64 for
  floats: a single deliberate exception for one attribute whose dtype every
  reader depends on, taken because interoperability is the point of native Zarr.
  It does not reopen the base64-envelope rejection for general attributes, and
  it is not permission to conform to whatever a file contains. Q7 takes it
  upstream. This reverses the 2026-09-21 entry above, which had credited the
  encoding to a publisher's CF violation — an inversion of the very rule that
  entry established. §4.4, §4.5.
- **Inner chunks, not shards, are the read unit.** Sharding is *indexed*: a
  reader fetches the index and only the byte ranges it needs. Requiring
  shard-sized dask blocks turned a 2,084-byte partial read into a 6,148-byte
  whole-shard read — but only with the decode layer present, because that layer
  is what defeats dask's slice pushdown **[verified]**. The read and write
  units are now separate and stated separately. §4.4.
- **The Zarr cache key needs metadata, not an address.** `(store, path,
  format)` went stale across an in-place `mode="w"`, returning four cached
  values for a six-element array and an old `fill_value` over unwritten chunks
  **[verified]** — and was weaker than the netCDF key it replaced, whose
  `repr` already carries shape and dtype, so the relocation would not have been
  behaviour-preserving. Keyed on `Array.metadata` instead; Q6 records session
  scoping as the durable fix. §4.4.

Every one of these is now a named test in §6. The cross-reader test that
catches the third was already promised there before the review; it had simply
not been written yet.

**2026-09-24 — during PR 2**

- `CFDatasetVariable.attributes` does not track reads; `CFVariable` does.
  Two `CFVariable`s can share one backing variable, and they must not share
  a read set.
- `CFVariable.attributes` is a snapshot. A backend attribute mapping writes
  through to the file, and a read-mode load must not write.
- The `spans` gap §5 called a latent bug is unreachable from Iris:
  `_NCZARR_SCALAR_DIMENSION` only ever appears alone, so the `len == 1`
  guard it lacks can never fire. PR 2 characterises the behaviour instead of
  changing it, and the "one behaviour change" §5 allows is spent elsewhere.
- Saving a coordinate attribute whose name collides with a netCDF4 Python
  member — `shape`, `size`, `dtype`, `name`, `dimensions`, `mask` — now
  writes it, where the `hasattr()` "don't clobber" check used to drop it
  silently. This is the saver-side half of the same defect the `__getattr__`
  rewrite fixes on the load side.
- `finalise()` is on the interface but unwired until PR 6.
- The five declared properties — `dimensions`, `shape`, `ndim`, `dtype` and
  `size` — stay typed properties on `CFVariable` and keep resolving to the
  storage object. What changed is that the read is no longer *recorded*, so a
  file attribute of one of those names is no longer consumed and now reaches
  `cube.attributes`. A different mechanism from the bullet above, with the
  same headline; the two must not be described as one.
- A name `ncattrs()` lists but `getncattr()` cannot fetch yields `""` rather
  than raising, so a malformed file that used to fail now loads. The netCDF
  dataset layer already shipped that leniency, and two answers for the same
  malformed file depending on which layer read it is worse than one lenient
  answer.
- CF attribute reads move from attribute access to a `Mapping` subscript, so
  an absent name raises `KeyError` where it used to raise `AttributeError`.
  Accepted as the cost of making `.attributes` the path library code takes.
- `CFReader` writes its synthesised `bounds` link into the attributes mapping,
  so a formula-term or derived-bounds variable that falls back to
  `build_raw_cube` carries that key into `IRIS_RAW`. Accepted rather than
  filtering inside `build_raw_cube`, which reads the mapping unfiltered by
  design.
- A borrowed *bare* `netCDF4.Dataset` — one that is not already an Iris
  wrapper — is now wrapped in an `EncodedDataset`, so a borrow behaves like
  every other input and character data decodes. The wrapping is
  unconditional and does not consult `DECODE_TO_STRINGS_ON_READ`.
- A dataset that *emulates* netCDF4 must now expose three more members:
  `Dimension.size`, `Dataset.ncattrs()` and `Variable.ncattrs()`. No
  `getattr` fallback was added — all three are public `netCDF4` API, and
  `lib/iris/AGENTS.md` bans defensive wrapping for an unconfirmed problem.
  Unverified against ncdata, which is not installed in `iris-dev`.
- `cf_patch` keeps receiving netCDF4 objects. Both the dataset and the
  variable handed to the hook are the netCDF4 ones, not the CF dataset
  wrappers, because the hook's documented contract is netCDF4 attribute
  assignment.
- Two test modules join `_PERMITTED_SUFFIXES` in
  `.hooks/check_netcdf4_imports.py` — `test_NetCDFDataset.py` and
  `test_CFReader__dataset.py`. Both need a genuinely bare, unwrapped
  `netCDF4.Dataset`, which is precisely the input whose handling changed.

**2026-10-01 — during PR 3**

- `load_cubes` stays in `iris.fileformats.netcdf.loader`. Opening a list of
  file sources is the format's own business, and §4.8 lists
  `netcdf.load_cubes` among the names that do not move. It imports the four
  CF-layer functions it drives.
- `DEBUG` stays too, and the moved `_load_cube_inner` reaches back for it
  through the module. §4.8 lists it as a name that does not move, and it is a
  flag users set by assignment: a module `__getattr__` can forward a read but
  cannot intercept a write (PEP 562 defines no `__setattr__` hook), so
  forwarding it would have made `netcdf.loader.DEBUG = True` silently stop
  working. Only `CHUNK_CONTROL` and `ChunkControl` are forwarded.
- The storage seam is one method, `CFDatasetVariable.read_data(chunking_policy)`,
  taking a zero-argument callable that the implementation invokes only once
  the result is known to be lazy. The alternative — hoisting the
  `CHUNK_CONTROL.from_file()` check into the CF layer, which is where the
  "is this the cube's data variable" fact lives — would have made small
  unchunked cubes raise `KeyError` where they load today, because that check
  sits behind the "small enough to read whole" shortcut.
- `as_lazy_data` takes its cache key from the caller rather than testing
  `isinstance(data, NetCDFDataProxy)`. This is the `cache_key=` change §4.4
  called for, landed here because the CF loader cannot import a netCDF proxy
  class.
- `_LAZYVAR_MIN_BYTES` moves with the loader and is repointed at all eight of
  its call sites rather than aliased. It is private, so no deprecation is
  owed — and several of those sites *assign* to it, which an alias could not
  have supported.
**2026-10-12 — review of #7292 by @pp-mo, decisions with @trexfeathers**

Eighteen comments from several days' reading by a netCDF and Iris-I/O
specialist, on a spec that had had one afternoon's proofing. Fourteen changed
the design or the document, two were already covered, one was declined and one
is a correction to the review. Nothing here touches PR 3, which was in review
at the time.

The pattern across the substantive ones is a single theme: the design had
taken *netCDF's* guarantees as if they were properties of CF, and Zarr
provides weaker ones. Dimension names are the clearest case, but the same
shape appears in the format-string branch in the saver, and in the assumption
that a store detected by suffix must be local.

- **The interface must be complete in its own terms, and nothing above it may
  test the implementation type.** §4.2 said the abstraction held "only what the
  CF variable classes, `cf/loader.py` and `cf/saver.py` actually need", which
  reads as an intersection of two backends. It now states the rule and the one
  place that breaks it: `saver.py:1479`/`:1500` compare `file_format` against
  netCDF format strings, inside code PR 5 relocates to `cf/saver.py`. Replaced
  by `CFDataset.supports_dtype`, which asks the capability question the code is
  really asking. §4.2, PR 5.
- **`CFDataset` gains `format` and `encoding`.** `format` so that the loader
  and saver can *name* a format in a message without reconstructing it from
  the class, which is the type test the rule above forbids. `encoding` so that
  create-time configuration — zarr sharding and compressors, netCDF
  `chunksizes` — is readable rather than write-only, instead of a format-aware
  caller having to reach through to the `zarr.Array`. §4.2.
- **`CFVariable.__getattr__` is deprecated, for removal one cycle later.**
  @pp-mo argued for dropping it outright; @trexfeathers chose a cycle. What
  settled *whether* is that `.attributes` already does the whole job.
  `cf_var.units` and `cf_var.attributes["units"]` perform the same read with
  the same side effect, so one is an alias for the other, and it is the alias
  that loses silently to a class member of the same name. What settled *how*
  is that `.attributes` does not exist on released Iris, so removing
  `__getattr__` in the same release as its replacement leaves no version where
  both work. Reverses the 2026-09-22 entry above, which kept it and narrowed
  `lib/iris/AGENTS.md` to state an exception for it. That exception now
  describes code scheduled for removal and should be revisited when the
  removal lands. New PR 2.5. §4.3.
- **A Zarr store with no dimension names loads, with anonymous dimensions.**
  The spec had it raise `ValueError`. The version 3 core specification makes
  `dimension_names` optional, permits null entries for unnamed dimensions,
  only *recommends* that names are distinct within an array, and explicitly
  declines to restrict reuse of a name across arrays — so all four are
  conforming stores and none may be an error. @pp-mo asked whether the AI had
  read the specification rather than guessed; it had not read it closely
  enough, and the quoted text is now in §2.4. **Closes Q3**, which asked
  whether the error needed an escape hatch and never questioned the error.
- **The dimension contract is `(name, size)`, and an anonymous dimension
  matches nothing.** One rule covering every case above, including the one the
  spec previously called an error: a name used at two lengths links nothing,
  and `CFDataset.dimensions` omits it with a warning. `CFVariable.spans` and
  its three overrides compare names today and must compare pairs. netCDF is
  unaffected, because its names are unique within a group. §4.4, PR 4. The
  question of a user control to split same-named same-length dimensions is
  Q9.
- **Attributes that CF cannot express are structured ones, not non-strings.**
  The §4.4 heading said "attributes that are not scalars or strings", which
  names the wrong set: a flat JSON array of numbers is an ordinary CF vector
  attribute. §4.4.
- **An attribute the format cannot hold is an error, not a warning.** @pp-mo
  suggested generalising `netcdf/_attribute_handlers.py` into "stringify
  anything unknown and warn". Declined by @trexfeathers, quoted in §4.5: the
  existing handlers convert where the string form is defined and reversible,
  `str(some_object)` is neither, and Iris is careful about cube-to-cube round
  tripping. The other half of the comment — explicit checks when saving content
  netCDF cannot hold — is accepted, raising rather than warning, and is a
  netCDF behaviour change outside this programme.
  [#7329](https://github.com/SciTools/iris/issues/7329).
- **The Zarr saver takes Zarr's keyword vocabulary, not netCDF's.** @pp-mo
  objects to Iris naming every netCDF `createVariable` keyword in its own save
  signature and passing each through several call layers, and holds up
  `CHUNK_CONTROL` as the better pattern. Reworking the netCDF side is a
  breaking change with wide reach and gets
  [#7328](https://github.com/SciTools/iris/issues/7328). But the
  Zarr saver is new API with no compatibility debt, and the netCDF→codec
  translation layer the spec described was the mechanism by which it would
  have inherited the pattern — so the translation goes and the Zarr names
  stand alone. §4.5.
- **`mode="a"` adds new arrays and groups; it is not append.** @pp-mo read it
  as promising append-to-existing-data and asked for that to be ruled out.
  It was never offered — the create-once invariant forbids it — but the
  writing invited the reading. §4.5 now says so before the rules rather than
  after, `mode="a"` onto an existing name is an error, and §9 lists appending
  as out of scope with the reason: the obstacle is compatibility between
  existing and incoming data, which is a data-model problem Zarr does not
  touch.
- **The format-detection rules were local-versus-remote, written as three
  alternatives.** The bare "path ends in `.zarr`" test subsumed the
  scheme-qualified one, making it unreachable, and was the rule that should
  never have applied locally — reading the marker file costs one `stat` there
  and a network round trip remotely. §4.7.
- **`load_files` is not taught about directories.** @pp-mo asked for a separate
  routine rather than a buffer-is-`None` special case, and that is adopted:
  `iris.io.load_stores` takes every target that is a store, local directory or
  remote URL, and `load_files` keeps the invariant that every path reaching it
  is a readable file. The cost is that the file-or-store partition has to
  happen between glob expansion and format dispatch, so that a glob matching
  both still works. §4.7.
- **The dask cache key stays `Array.metadata.to_dict()`, and the assumption
  becomes a test.** @pp-mo is right that nothing in the Zarr specification
  defines that method's output. The suggested remedy — enumerate our own
  components — trades a harmless failure for a harmful one, because a
  hand-written list goes stale when zarr-python adds a field that matters and
  nothing fails when it does. The key stays complete-by-construction and §6
  now pins its stability and its sensitivity to each component. §4.4.
- **Two factual corrections to §2.4 and §4.4.** There is no per-file read lock
  in Iris: `_GLOBAL_NETCDF4_LOCK` is one process-wide lock guarding a
  non-re-entrant netCDF4 package, and the per-file locking in `_dask_locks.py`
  is a write-path mechanism. And zarr's dirty-attributes-mapping behaviour,
  which @pp-mo called plain nasty, is never reached by Iris, because §4.5
  converts values before handing them to zarr; it is a zarr-python defect worth
  reporting upstream, not a constraint.
- **`NaN` in JSON, confirmed and recorded.** @pp-mo confirmed that strict JSON
  has no NaN and that Python implements it as an extension, round-tripping by
  default via `allow_nan`. Added to §2.4, because it says precisely which
  reader would break: a strict one, or one that is not Python. The cross-reader
  test is what covers it.

Two comments needed no change:

- **`finalise()` really is a no-op for netCDF.** @pp-mo read it as a likely
  typo for "for *Zarr*". It is not: `finalise()` writes consolidated metadata,
  which is a Zarr concept with no netCDF equivalent, and §4.2 says the same.
- **Native Zarr already takes precedence over NCZarr, with no rule needed.**
  NCZarr is reachable only through an explicit `#mode=nczarr` URL fragment, on
  load and on save. A plain `.zarr` path reaches neither at the baseline: load
  raises `IsADirectoryError` and save raises
  `ValueError("Cannot save; no saver")`, because `_savers` has no `.zarr`
  entry **[verified]**. The native path takes only what was an error, so
  nothing changes meaning. §4.7 says this rather than leaving it to be
  inferred.

Also corrected in passing, and not from the review: §5's merge-back table still
owed a `bugfix` fragment for the `_NCZARR_SCALAR_DIMENSION` `spans` gap, which
the 2026-09-24 entry above records as unreachable and characterised rather than
fixed. The fragment is now the attribute-name collision that PR 2 did change.

**2026-10-13 — during PR 4**

- `CFDataset.format` lands in PR 4, not PR 5. `ZarrDataset` cannot answer
  `ZARR_V2` versus `ZARR_V3` without it, and PR 4 merges first.
  `supports_dtype` is a saver question and stays in PR 5. §5's PR 4 and PR 5
  entries are amended to match.
- The shared `CFDataset` contract is split into a read half and a write
  half. PR 4 implements the Zarr read path only, so the write half is
  unrunnable against it; one class with half of it skipped would hide an
  incomplete implementation behind a skip, which is the opposite of what §6
  asks a shared body to do. PR 6 adds the write half for Zarr.
- **Closes Q2.** `<U7`-style fixed-length unicode arrays read as themselves
  on both Zarr versions, verified against zarr-python 3.4.1. #6961's note
  that they are "not strictly Zarr-supported" describes the specification
  rather than zarr-python's behaviour, so no special handling is needed.
- `iris.io.load_files` is a public wrapper over a private `_load_files`. The
  load chain expands globs once, before partitioning files from stores;
  expanding again inside `load_files` would collapse duplicate glob matches,
  because the expansion is keyed by resolved path. The split keeps
  `load_files`'s documented glob-accepting contract intact for external
  callers, while the partition path in `iris.loading._generate_cubes` calls
  the private form directly. §4.7.
- `ZarrDataset.attributes` withholds `_NCProperties` alongside
  `_ARRAY_DIMENSIONS`. §4.4.
**2026-10-14 — review of #7316 by @stephenworsley, decision by @trexfeathers**

- **The `getattr` anti-patterns leave `lib/iris/AGENTS.md`.** The rule never
  caught anything. Twice it has been argued against and twice the code was
  kept: `CFVariable.__getattr__` on 2026-09-22, which ended in the rule being
  narrowed to admit it, and the PR 3 deprecation shim here, a module-level
  `__getattr__` of the kind PEP 562 added for exactly that job, which opened
  the pull request on a request for a ruling. Neither occasion changed a line
  of code. @stephenworsley found the rule ambiguous on its own terms;
  @trexfeathers judged that a rule whose whole effect is to ask for the
  argument costs more than it earns, and removed all three bullets —
  dynamically generated members, `eval`/`exec`/`getattr` string dispatch, and
  the `__getattr__`/metaclass ban with its narrow exception. `eval` and `exec`
  came straight back as their own bullet: they shared a sentence with `getattr`
  dispatch but none of its ambiguity, and nothing in the programme has ever
  had to argue about them. The greppability rule against constructing
  identifiers at runtime is untouched and still carries the reasoning the
  anti-patterns were standing in for. This reverses
  the narrowing recorded on 2026-09-22 and the "revisit when the removal
  lands" note of 2026-10-12; §3 and §4.3 no longer cite an exception that
  exists. The design is unchanged: §4.3 removes `__getattr__` because
  `.attributes` already does the whole job, which was never an argument from
  the rule.

**2026-10-14 — actioning the Codex review of PR 4**

All four findings reproduced and fixed; none disputed.

- The `(name, size)` identity rule carries through to coordinate attachment,
  not only to `spans`. It becomes a function rather than a method, used by
  both. §4.4.
- `missing_value` may be a vector, per CF section 2.5.1; `_FillValue` may
  not. §4.4.
- Chunks are sized on the decoded dtype, which is what a task holds, on
  the `CHUNK_CONTROL.as_dask()` path as well as the default one. §4.4.
- The `ZarrStore` file element answers `None` when a file handle is supplied,
  so a file's basename is never resolved against the working directory. §4.7.

**2026-10-14 — PR 5, the CF saver relocation**

- The generic saver is `_CFSaver`, constructed from an open `CFDataset` rather
  than from a filename. Each format's `Saver` opens its own store and passes it
  down.
- `_CFSaver` is private, unlike `CFDataset`. The two look like peers and are
  not. Every member of `CFDataset` is something a format must implement, so
  its public surface and its contract are the same set of names, and a user
  can hold one of its variables through `CFVariable.cf_data`. What a format
  implements on the saver is four hooks, all private, and the Zarr saver
  supplies one of them and inherits three; everything public on the class is
  the caller's API, which each format's own public `Saver` inherits unchanged.
  Making the class public would promise the shape of thirty-six methods on one
  subclass's evidence, and only a deprecation cycle could take it back.
  Private costs nothing and PR 6 can promote it. The `cf/saver.py` module
  stays public either way - it holds the four relocated names of §4.8, and its
  docstring is where a format author is told what to subclass. This matches
  `cf/loader.py`, whose generic body is likewise private functions in a public
  module.
- Four hooks are what a format supplies beyond the dataset:
  `_create_string_variable`, `_backend_write`, `_flush_before_close` and
  `_patch_dataset`. Two of them raise on the base class rather than guessing a
  generic answer, because storing a string and patching a netCDF4 object have no
  generic answer to guess.
- `write()` is the one method whose signature differs between the two classes.
  The netCDF one keeps its twelve documented keywords, which `save()` passes by
  position; the generic one takes `**encoding` plus a `compression_kwargs` dict
  for what applies to every variable rather than only the data variable.
- The saver's unit tests stay under `tests/unit/fileformats/netcdf/`. They drive
  the generic machinery through the only subclass that exists; a shared body is
  worth factoring out when PR 6 adds the second one.
- `supports_dtype` answers the capability question, and the saver keeps the
  question of which dtypes are worth narrowing to int32. Splitting it that way
  lets a backend answer honestly about dtypes the narrowing never sees.
- The grid-mapping handle stays netCDF's, and the work it needs is larger than a
  fifth hook. `_add_grid_mapping_to_dataset` takes `cf_var_grid.variable` and
  writes the CF grid-mapping parameters straight onto the netCDF4 variable,
  bypassing the ASCII coercion `attributes` applies (Q8). It does not go through
  `CFDatasetVariable.deprecated_netcdf_member()`, so a store with no netCDF4
  object behind it raises a bare `AttributeError` rather than a diagnosable one.
  The job is to make grid-mapping attribute writing store-agnostic, and it
  blocks PR 6's grid mappings.
- `cf/saver.py` keeps one import from the netCDF package:
  `ATTRIBUTE_HANDLERS`, which `_create_cf_data_variable` uses. It is the
  module's only runtime reach into `iris.fileformats.netcdf`, and it closes a
  two-way import cycle, because `netcdf/saver.py` imports `cf.saver` and
  `cf.saver` imports back. The cycle survives because `_attribute_handlers`
  imports nothing from `iris.fileformats.cf`. Traced from five entry points,
  `cf.saver`'s body runs while the netCDF package is itself part-way through
  importing, so a netCDF submodule that reached back into `cf.saver` would find
  it half-built. The eager `from . import name, netcdf, nimrod, pp, um` in
  `lib/iris/fileformats/__init__.py` fixes which order that happens in, and is
  not what makes it work: patched out in memory, with the module-level
  `netcdf.load_cubes` references made lazy, all nine modules still import first
  cleanly. Relocating
  `_attribute_handlers` is PR 6's, to keep this relocation's overlap with the
  parallel Zarr loading work small.
- `cf/saver.py` ships at the size it already was, about 2500 lines against the
  roughly 1000 that `lib/iris/AGENTS.md` asks of a new module. A relocation
  inherits its subject's size. Splitting it is worth doing in its own pull
  request, once PR 6 has shown where the seams between the two formats really
  fall.

**2026-10-15 — PR 6, Zarr saving**

- Grid-mapping parameters reach a non-netCDF store through a fifth hook,
  `_grid_mapping_writer`, which returns the function that writes one parameter.
  netCDF's writes onto its own variable, so what lands in a netCDF file is
  unchanged; everything else writes into `.attributes`. Q8's regularisation
  stays out of this programme.
- `_attribute_handlers` moved to `cf/`, closing the last two-way import
  between the CF and netCDF packages.
- `zarr/_encode.py` added to §4.1's layout, holding the write-side value
  conversions as pure functions, mirroring `_decode.py`.
- `missing_value` is written as a plain JSON number, not base64. Only
  `_FillValue` takes the packed encoding: xarray reads the first as an
  ordinary attribute, where a packed string masks nothing, and the second
  through zarr's fill-value parser, which fails the whole dataset open on a
  plain number.
- A masked source with no declared fill takes netCDF's default fill for its
  dtype, for every dtype that table covers, and the value is always written
  as `_FillValue`. zarr-python's own default is 0 for every dtype, which would
  make a masked point of a float array read back as a real zero — so a dtype
  the table does not cover, such as `float16`, is refused when the data turns
  out to be masked, and saves normally when it does not.
- The write-alignment invariant is enforced by rechunking the lazy source to
  the array's write grid at write time, not by deriving the grid from the
  source at create time: `create_variable` never sees the data. The data
  variable's `chunks` defaults to the cube's own lazy chunking, where the cube
  has one and the caller passed no `shards`.
- `finalise()` is wired into the Zarr saver's `delayed_completion`, not into
  `_CFSaver`'s: the generic version would put a `netCDF4.Dataset` into a
  delayed closure, and it does not pickle.
- `xarray` added to the test section of the requirement files. The lock files
  were deliberately left alone while #7336 was outstanding, since that pull
  request regenerated all three and doing it twice guarantees a conflict and
  a second slow rebuild; they were regenerated by hand once it landed, so CI
  runs the cross-reader tests rather than skipping them.
- `packing=` is applied by the Zarr write path itself, not inherited from
  netCDF's. The generic saver sets `scale_factor` and `add_offset` as
  attributes and streams the data unchanged, because netCDF4-python applies
  the transform itself on assignment; zarr-python has no such behaviour. A
  `pack` function in `zarr/_encode.py`, mirroring `_decode.unpack`, does the
  arithmetic for Zarr, applied by `ZarrDatasetVariable.__setitem__` before the
  masked fill. The Zarr saver refuses a non-integer packing dtype, matching
  the netCDF saver's own check and its message.
- `iris.save` reaches the Zarr saver through `iris.io._zarr_save`, a deferred-
  import wrapper beside `_dot_save` and `_grib_save`, which is where review
  asked for it. It imports `save` from the package, not from `.saver`, so the
  package's `__getattr__` runs and with it the zarr version check: an
  installation with no zarr, or too old a zarr, gets the same message from
  `iris.save` as from `iris.load`. An earlier `_save_cubes` shim in the
  package repeated those checks by hand, because importing from `.saver`
  bypasses `__getattr__`; importing from the package makes it redundant.
- Both routes to a Zarr save are registered as taking a `CubeList` whole: the
  `_zarr_save` wrapper, registered in `iris.io._check_init_savers` beside the
  netCDF saver, and `iris.fileformats.zarr.save` itself, which registers at
  the foot of `zarr/saver.py`. A caller reaches the same save either way -
  by extension, or by passing the saver as `saver=` - and only the first was
  recognised, so the second looped over the cubes and the second cube met a
  store `mode="w-"` refuses. The saver registers itself rather than being
  named in `iris.io`, because `iris.io` must not import `zarr` to list it,
  and by the time `zarr/saver.py` is imported the dependency is loaded
  anyway. Review caught it; a test now covers both routes.
- A cube with a mesh saves, carrying the full CF-UGRID structure. It was
  written against a loader that could not rebuild a mesh from a store, so
  the round trip was a strict `xfail`; the mesh loading added to #7336 on
  2026-10-22 closed that gap, and the `xfail` came off when this branch was
  rebased onto it. The round trip is an ordinary passing test.
- `mode="a"` writes new coordinate arrays beside the ones a store already
  holds, rather than matching and reusing them — a second `latitude` is
  written as `latitude_0`. Deciding when two coordinates are the same across
  unequal values, differing units and different calendars is its own piece of
  work. A data variable's own name is the one collision that is an error
  rather than a rename.
- A masked string variable is **refused**, not written. The only sentinel a
  Zarr string array could carry is the empty string, which is also a
  legitimate label — and `zarr/_decode.py` does not restore a mask from one:
  it warns that the attribute is neither a number nor the base64 of a
  float64, and reads the empty strings back as data. So writing it would lose
  the mask in silence, which is the failure this design is least willing to
  accept. The netCDF saver cannot store a masked string coordinate either, so
  refusing is parity with it rather than a step back from it. The message
  names the variable and points to `iris.util.convert_strings`, which fills
  the masked points with a string the caller chooses. No `fill_value` is
  offered, because none would work. The check reads the array's type, so it
  fetches no lazy content. §4.5 "String data".
- The deferred completion is a module-level function, with the dataset and
  the consolidation flag bound as plain values rather than reached through
  `self`, so the `Delayed` a deferred save returns survives a plain `pickle`
  round trip and not only cloudpickle.

**2026-10-15 — actioning the whole-branch review of PR 6**

Every finding sat in the seam between the generic saver and the Zarr one:
`cf/saver.py` had only ever been driven by a saver that creates its store
from scratch, so the places where "the store already holds something"
matters were not all swept. All reproduced; none disputed.

- The dimensions a group already carries seed the generic saver's
  `_existing_dim`, so that `_get_dim_names` disambiguates against them. Two
  cubes with no dim coord both call their dimension `dim0`, and the generic
  layer declares nothing for a name it already sees — so a second save sized
  its array from the store's length rather than the cube's, and zarr-python
  truncated the write in silence. §4.5.
- `ZarrDatasetVariable.__setitem__` refuses a value whose shape does not
  match the selection, naming the array. The second line of defence under
  the same rule: Zarr neither resizes an array nor reports an oversized
  write. §4.5.
- The cube-attribute marshalling that decides which attributes a store holds
  globally is now `cf.saver.marshal_attributes`, called by both savers. It
  was written into `netcdf/saver.save` and the Zarr saver did not have it, so
  every cube global attribute was dropped under split-attribute saving, and a
  `CubeList` whose cubes disagreed collapsed to the last cube's value under
  the legacy one. The netCDF path is unchanged except that the deprecation
  message now names its format; the Zarr path now emits that deprecation too,
  which it should, the legacy mode being deprecated for every format. §4.5.
- A dtype with no entry in the netCDF default-fill table falls back to
  zarr-python's own default rather than raising, so `float16` and `S1` save.
  `supports_dtype` answers True for every NumPy dtype, and a store that
  refused what it said it could hold contradicted it. The refusal moved to
  where the mask is known. §4.5.
- `json_native` recurses into a `list` or `tuple`, so a sequence of NumPy
  scalars — `[data.min(), data.max()]` — is an attribute, as it is for
  netCDF. §4.5.
- `order` is refused rather than accepted and discarded: zarr-python takes it
  for a version 2 array and Iris writes version 3, where it has no effect.
  `append` gets a message naming `mode="a"`. §4.5.
- `chunks` no longer defaults to the cube's own lazy chunking when `shards`
  is given: a shard holds a whole number of inner chunks, and Dask's chunking
  has no reason to divide one the user chose, so the pair failed over a
  number the user never passed. §4.5.

**2026-10-16 — Q10 closed, at review of #7338 by @stephenworsley**

- #7337 is fixed in PR 5, not carried across it. Saving int64 data to
  `NETCDF3_64BIT` narrows to int32, as every other restricted format already
  did, and a value too large to narrow raises `ValueError`. The fix is
  `"NETCDF3_64BIT_OFFSET"` added to `_RESTRICTED_FORMATS` in
  `netcdf/_dataset.py`, which netCDF4 reports for a file created under the
  other spelling.
- The relocated module is untouched by the fix. `cf/saver.py` asks
  `supports_dtype` and is a pure move either way, so the one promise the
  relocation's review rests on survives.
- Fixing it on `main` instead would have conflicted at the merge-back. `main`
  has no `netcdf/_dataset.py`; the same defect lives in an inline tuple in
  `netcdf/saver.py` that this branch has already deleted, so the merge would
  have had to be resolved by editing a third file.
- The `ValueError` names `NETCDF3_64BIT_OFFSET`, which is not the string the
  caller passed. Left as it is, and pinned by a test: the message names the
  format of the file that was opened, which is the honest answer and the same
  rule every other format follows.

**2026-10-23 — Q4 closed, and §12.3 reconciled, at the Codex review of #7346**

- Q4 asked whether the netCDF read path should get the same read-side
  alignment guard as Zarr. There is no such guard on either path: it was
  removed on 2026-10-20, leaving both backends sizing with
  `_optimum_chunksize` and both warning when a stored chunk is larger than
  the dask target. The asymmetry the question existed to resolve cannot
  arise, so there is nothing to raise separately, and `CHUNK_CONTROL` is the
  answer on either format for a caller who wants the other trade-off.
- Q10's row was still standing in §12.3 saying the `NETCDF3_64BIT` defect was
  preserved rather than fixed, a week after it was closed into this log on
  2026-10-16. Removed. A question is closed by moving it, and half a move
  leaves the table disagreeing with the log.
- The `CFDataset` member renamed `storage_settings` on 2026-10-20 was renamed
  in §4.2 only; §5 and §6 still called it `encoding`, which is not a member
  of anything. Both corrected. §6's read-alignment bullets still described
  the guard removed the same day, and its skipping rule still described one
  `importorskip` per test package when a test outside those packages now
  needs its own.

**2026-10-23 — Actioned the Codex review of #7346**

Five findings in this pull request's own work, all reproduced and fixed, and
all in the write path's boundaries rather than its middle:

- A save into a subgroup with `consolidate_metadata=False` left the root's
  consolidated document in place, so a default reader saw no subgroup and the
  data was in the store and invisible. The user guide already promised the
  document was removed; nothing removed it. `ZarrDataset` gains
  `drop_consolidated_metadata`, the other half of `finalise`, and the saver's
  completion calls one or the other rather than one or nothing. The test that
  passed throughout was a root-level save, where writing an array happens to
  rewrite the root metadata without the document — a promise kept by side
  effect is kept only where the side effect reaches.
- `ZarrDataset.create_dimension` checked a new declaration against the
  declarations made in that session and not against the arrays already in the
  group, so `mode="a"` accepted a size that contradicted an array §4.5 says
  is never resized. It now checks `dimensions`, which is both.
- `create_variable` cast the storage fill to the array's dtype and wrote the
  caller's original value as `_FillValue`, so an `int16` array asked for
  `fill_value=1.5` stored `1` and declared `1.5`. Iris read it back correctly
  by narrowing the sentinel, which is what hid it; xarray compares against
  the attribute and would have masked nothing. A sentinel the dtype cannot
  hold is now refused. The floating case is deliberately still allowed to
  lose precision: every `float32` sentinel written as a Python float does.
- `ZarrDataset.supports_dtype` answered `True` for every dtype, including
  ones `create_variable` then refused. It was changed to answer from a table
  of the dtypes every accepted zarr-python version holds, with
  `create_variable` asking it rather than letting zarr-python raise. **That
  change was reversed** when the version floor moved; see the end of this
  log for why, and §4.2 for what the method does now.
- Byte order was taken out of that question, and stays out. `create_variable`
  creates in the platform's own byte order whatever order it was asked for:
  the values are the caller's, the layout is the store's, and the netCDF
  saver has always answered this data the same way **[verified]**.
- The write half of the shared `CFDataset` contract had no Zarr subclass,
  which §6 requires and which the module's own docstring said would arrive
  with the saver. Added, passing unchanged.

And one finding each side of this pull request:

- The new `cf/saver/test_grid_mapping_writer.py` imported the Zarr saver
  unguarded, so an Iris without zarr installed gained a test error — the one
  thing §6 says adding Zarr must not do. The guard is per test rather than
  per module, because the module's other tests are netCDF's.
- `zarr.loader._check_has_data_variables` names only the immediate subgroups
  of an empty root, where §4.6 promises the groups that contain data: for
  data under `measurements/reflectance/r10m` it suggests `measurements`,
  which has no data arrays either. Inherited from #7336, not introduced here,
  and deferred by @trexfeathers to a whole-branch review of `brownfield` at
  the end of the programme rather than fixed in passing.

**The version floor moves to 3.1.0.** §8 pinned `>=3.0.8` for being above
zarr-python's known data-loss bug, and nothing ever ran there: the code was
written and executed against 3.4.1, and the audit above recorded actual
3.0.8 compatibility as unverified. It was measured afterwards, by running
the Zarr suite against every zarr-python release from 3.0.8 to 3.4.0.

| zarr-python | Result |
|---|---|
| 3.0.8 | 43 failed |
| 3.0.9, 3.0.10 | 42 failed |
| 3.1.0 to 3.1.5 | 1 failed |
| 3.1.6 and above | green, matching 3.4.1 |

One defect accounts for every library failure. `cache_key` serialises
`Array.metadata.to_dict()`, and on 3.0.x that mapping holds values `json`
cannot encode: a `DataType` enum on a version 3 array, the codec object on a
version 2 one, and a `numpy.float32` fill value. 3.1.0 replaced the fixed
enum of data types with a registry and made `to_dict()` return plain JSON.
`cache_key` is read on every lazy read and `_LAZYVAR_MIN_BYTES` is 5000, so
every array worth loading failed on 3.0.x **[verified]**.

The single remaining failure between 3.1.0 and 3.1.5 is a test helper, not
the library. `CountingStore` subclasses `zarr.storage.WrapperStore`, which
only grew `_with_store` and `with_read_only` in 3.1.6; the helper now
supplies its own, so the floor is 3.1.0 rather than 3.1.6. The behaviour
under test holds on 3.1.0 either way **[verified]**.

**The `supports_dtype` table goes with it.** The table above was written to
be the intersection across 3.0.8 and 3.4, and @stephenworsley objected in
review that it reads as a change to backend behaviour nothing exercises.
That is what it was. `_ensure_valid_dtype` is the only generic caller and it
asks only about `int64` and the unsigned integers, every one of which Zarr
holds on every version, so no Zarr save ever consults the rest of the table.
Only the tests supplied `datetime64`, an object array or a `float128`.

Removing it also removed four wrong answers. The table refused
`datetime64`, an ordinary structured dtype, a zero-length `U0` and an
eight-byte void; zarr-python stores all four, and `U0` it stores as a
variable-width string **[verified]**. What is left is `return True`, with
zarr-python refusing a dtype it has no data type for inside
`create_variable` and the group left as it was.

The byte-order coercion stays, for a reason that is not the one it was
written for. 3.0.8 having no big-endian data type was the original
justification; the lasting one is that Zarr version 3 has no big-endian data
type either. Endianness lives in the `bytes` codec, zarr-python leaves it at
`little`, and asking for `>f4` writes the same store as asking for `<f4`
**[verified]**. Passing the caller's order through would change nothing on
disk and leave `ZarrDatasetVariable.dtype` reporting an endianness the store
does not have.

**2026-10-26 — PR 7, and what the published store showed**

- **The published NOAA GFS store does not exercise the grid-mapping path.**
  Its data variables name `spatial_ref` in `coordinates` and carry no
  `grid_mapping` attribute at all, so `spatial_ref` arrives as a scalar
  auxiliary coordinate carrying `crs_wkt` and the cube's `latitude` has no
  coordinate system **[verified]**. §7 said the subset keeps "the scalar
  `spatial_ref` grid mapping", which was true of the variable and false of
  the reference; §7 now says so.

  **Settled, and not an open question.** CF §5.6 makes `grid_mapping` the way
  a data variable points at its grid mapping, so Iris is already right and
  nothing changes. A fallback — reading `crs_wkt` off an unreferenced scalar
  coordinate — was proposed and rejected by @trexfeathers: a library that
  second-guesses every file it might meet has given up the specification as
  the thing that decides, which is the rule §1 states and the one the
  `_FillValue` episode in §12.4 was the single deliberate exception to. The
  behaviour is pinned by test so that the absent coordinate system reads as
  the data's doing rather than as a regression. It is also why the synthetic
  fixture in `integration/zarr/fixtures.py` is kept rather than replaced: it
  gives its data variable a `grid_mapping` attribute, so it is the more
  CF-conforming of the two and reaches code the published store does not.
- **The published store carries an attribute named `dtype`.** Three of its
  coordinates hold `dtype: "timedelta64[us]"` as producer bookkeeping. That
  is one of the six names this log records as having been silently shadowed
  on load, so the fix for it now meets a store that contains one: the
  attribute reads back as `"timedelta64[us]"` while the coordinate's own
  dtype is float64 **[verified]**.
- **A round trip does not preserve a store's chunk layout.** The published
  arrays are sharded `(1, 4, 120, 120)` over inner chunks `(1, 2, 40, 40)`;
  saved back they are `chunks=(2, 8, 120, 120)` with no shards
  **[verified]**. Iris sizes chunks itself and neither §4.4 nor §4.5 promises
  otherwise, so this is pinned rather than changed. Nothing warns about it.
- **`mode="w"` had no test.** §4.5 offers three modes; `test_save.py` pinned
  what `"w-"` refuses and what `"a"` adds, and nothing pinned that `"w"`
  replaces. A benchmark found it the hard way: ASV re-runs a timing function
  many times between `setup()` calls, so a Zarr save benchmark written like
  the netCDF one raises `FileExistsError` on its second call.
- **Reading a fixed-length unicode variable had no test either.** Every `<U`
  test in the Zarr package was on the write side. A `<U3` array loads as a
  string auxiliary coordinate on both versions **[verified]**, which is the
  one thing the dropped EOPF fixture would have covered that stores built in
  `tmp_path` did not.
- **The EOPF subset was dropped on licence grounds, not technical ones.** The
  store is still live and still version 2 **[verified]**, and cutting it was
  shown to be practical. §5 and §7 record the decision and what replaced it.

**2026-10-27 — actioning @pp-mo's review of PR 7**

- **The custom skip guard is gone, and `skip_data` stays.** The GFS module
  carried both a `skipif` on the store's own existence and the standard
  decorator. Two reviewers objected from opposite sides — @pp-mo that the
  decorators were redundant, @trexfeathers that the custom guard made these
  the only tests in the suite not using the standard one, with no
  backwards-compatibility contract for older `iris-test-data` to justify it.
  `skip_data` is the one to keep, because it also honours `IRIS_TEST_NO_DATA`
  and the custom guard did not: keeping only the custom guard would have run
  these tests for someone who had asked the suite not to touch external data
  **[verified]**. The guard existed only because the data was unreleased.
- **The save benchmarks are one class parametrised over `file_format`**, as
  `LoadAndRealise` and `TimeConstraint` already were, rather than a
  near-duplicate `ZarrSave` beside `NetcdfSave`. `time_save_mesh` is guarded
  on the format rather than skipped: ASV's skip facility raises out of
  `setup()`, which applies to every benchmark in the class, so it cannot skip
  one method for one parameter value. This renames the netCDF benchmarks, so
  their ASV history does not carry across — accepted deliberately.
- **`TimeConstraint` gained Zarr too.** Its omission was scope, not a
  technical reason. `STASHConstraint` is left alone: it omits netCDF as well,
  so adding formats there changes existing coverage rather than doing Zarr
  work.
- **A generated `<U` test cannot pin what it claims**, which is the review
  finding behind the §6 rule above and behind `iris-test-data` #100. The
  stored fixtures are synthetic and ours, following the EOPF
  `conditions/geometry` shapes and dtypes with invented values, so they raise
  no licence question. They record `"dtype": "<U7"` on version 2 and
  `fixed_length_utf32` with `length_bytes: 28` on version 3 **[verified]**,
  and a test asserts those strings so that regenerating the fixtures — which
  would destroy their only value — fails rather than passing quietly.
- **That test is committed red**, against the usual rule that a branch stays
  green. A reviewer cannot review a file that is not there, and a pull
  request exists to be reviewed; the alternative was holding the test
  back until the fixtures released, which would have put the new file in
  front of nobody. Decided by @trexfeathers. The four failures are
  `FileNotFoundError` on `Zarr/unicode_coords_v2.zarr` and go away with the
  `IRIS_TEST_DATA_VERSION` bump — against a checkout that has the fixtures
  the Zarr integration package is 86 passed **[verified]**. The red ended on
  2026-10-27, the same day it was committed, when v2.32 released.

**2026-10-28 — actioning the whole-branch audit of `brownfield`, decisions with @trexfeathers**

- **`storage_settings` reports compression through zarr-python's `Array`
  properties** — `compressors`, `filters`, `serializer` — not the raw `codecs`
  metadata field. Version 2 has no `codecs` field, so a GZip-compressed
  version 2 array reported nothing about its compression. Reporting each
  version's own fields verbatim was rejected: a caller would have to establish
  which version wrote an array before knowing which key to read. §4.2.
- **A malformed `_FillValue` counts as a declaration.** The version 2 storage
  fill fallback now turns on the attribute being present, not usable. Its
  premise is that the store predates the CF convention, which a store carrying
  the attribute does not, however badly written. Keeping the masking and
  fixing only the warning was rejected, as was amending the specification to
  bless it. §4.4.
- **The deprecated netCDF member warning names the replacement member**, from
  a table, falling back to the general message where there is no CF
  equivalent. §4.3.
- **`_NCProperties` filtering stays on every group** rather than narrowing to
  the root. netCDF-c stamps only the root, so a subgroup has none to withhold
  and the narrower rule would guard a case that cannot arise. §4.4 restated to
  say so.
- Three fixes needed no decision: `iris.mesh.load_meshes` routes through the
  Zarr dependency gate, which it had bypassed by importing `._dataset`;
  `storage_settings["consolidated"]` reads the store rather than the open
  group, which on a writable dataset can never report a document it has just
  written; and the three module-level Zarr guards outside the Zarr test
  packages are per test, restoring 22 netCDF and I/O checks on an Iris without
  zarr. §6.

**2026-10-28 — actioning the Codex verification, decision with @trexfeathers**

- **A suggested group is verified, not assumed.** The audit response had the
  empty-group walk stop at the first group holding arrays, on the premise that
  such a group loads. A group holding only coordinate variables holds arrays
  and yields no cubes, so the premise was wrong.
  `ZarrDataset.groups_holding_arrays` now reports candidates and
  `zarr.loader._groups_yielding_cubes` classifies each as a load of it would,
  keeping those that produce cubes. A heuristic — an array whose name is not
  one of its own dimension names — was rejected for skipping a genuine data
  variable named after its dimension. §4.6.
- **Suggestions are relative to the store**, not to the group already
  selected, which is what the `group` keyword takes. §4.6.
- **The deprecated-member advice for `setncattr` and `delncattr` names
  `cf_var.cf_data.attributes`.** `CFVariable.attributes` is a snapshot, so the
  advice first written would have turned a write into a silent no-op. Advice
  replacing a deprecated operation has to preserve the effect, and its test
  has to exercise the effect rather than the warning text. §4.3.
- **The shape-rewrite cache test is restored under a fixed chunking policy.**
  It was discarded as unfalsifiable, which held only for default chunk sizing:
  `as_lazy_data` keys on the chunks, so only a caller-fixed chunking leaves
  `cache_key` as the one thing that can notice a rewrite. §6.

**2026-12-17 — string dtypes on the Zarr path**

- **The string type follows the NumPy kind.** `O` and `T` are written as Zarr
  `string`, `U` as `fixed_length_utf32`, and `S` is converted to `U` first, so
  a byte-string store is never written. The table is in §4.5 "String data".
  `O` and `T` load as `O`, and `U` loads as `U`. This replaces the earlier
  rule, which wrote every string as `U`.
- **The one-kind hook is widened, not forked.** The generic saver routed only
  `U` to `_create_string_variable`. It now reads a class attribute,
  `_STRING_DTYPE_KINDS`, which netCDF leaves at `U` and Zarr sets to
  `O`, `S`, `T` and `U`. netCDF's behaviour is unchanged. The hook list is in
  §5, PR 5.
- **Masked strings are refused from their type.** `np.ma.is_masked` would
  compute the array, so the check uses `is_masked_data`, which reads only the
  type. The error names `iris.util.convert_strings`, which is the one way
  through.
- **A non-`str` element in an `O` array is refused during the save, not
  before it.** A pre-scan would read the whole array once more, and a lazy
  array would be computed twice. The check runs on each written chunk.
  §4.5 "String data".



| Artefact | Location | State |
|---|---|---|
| Cut-down NOAA GFS fixture, 1.4 MB, 12 members, Zarr v3 | `iris-test-data` v2.31, as `test_data/Zarr/gfs_forecast_sample.zarr` | Released. The cut it was made from is at `~/iris-zarr-testdata/gfs_forecast_sample.zarr` |
| Cut-down ESA EOPF fixture, Zarr v2 | — | Not pursued. §5 and §7 say why |
| Fixed-length unicode fixtures, 80 KB and 84 KB, Zarr v2 and v3 | `iris-test-data` v2.32, as `test_data/Zarr/unicode_coords_v{2,3}.zarr` | Released by [#100](https://github.com/SciTools/iris-test-data/pull/100). Synthetic and ours, so no third-party licence; `make_unicode_coords.py` beside them is provenance, not a build step |

The GFS subset was cut ahead of the rest of the programme because its source
endpoint is documented as closing on **30 September 2026** (§8).

Contributing it meant giving `iris-test-data` its first per-directory licence
record, in `test_data/Zarr/README.md`. That repository's `README.rst` offers
everything in it under the Open Government Licence as British Crown copyright,
which has not been true since a CC BY-SA 4.0 CMIP6 file landed there in 2019.
Correcting a repository-wide licence statement is a SciTools decision and is
raised as its own issue, not taken in a pull request that adds test data.

### 12.6 Document history

| Date | Change |
|---|---|
| 2026-09-21 | First draft: design, six-pull-request programme, four open decisions. |
| 2026-09-21 | Grounded against the real NOAA GFS store. |
| 2026-09-21 | Package layout adopted; programme grew to seven pull requests; the two "real data" findings re-framed as one specification fact and one publisher malformation; EOPF confirmed version 2; three decisions settled and the attribute-model question parked to #7288. |
| 2026-09-21 | Added this progress record (§12). |
| 2026-09-22 | Reframed as a proof of concept; removed issue-closure claims and issue-state tracking. |
| 2026-09-22 | Confirmed seven separate pull requests; tests required, changelog fragments deferred. |
| 2026-09-22 | Proof-of-concept framing retracted. Added the merge-back step (§5) that carries the closing keywords, the five changelog fragments and the documentation. |
| 2026-09-22 | Dropped the proposed `cf/_ugrid.py`; the `cf` package splits three ways, not four. |
| 2026-09-22 | Rewrote §4.3: `__getattr__` separated from the backend-proxy job, made backend-agnostic, and the attribute-tracking consequence for PR 2 called out. `lib/iris/AGENTS.md` narrowed to match. |
| 2026-09-22 | Dropped the apologetic framing of the `cf/__init__.py` re-exports; `lib/iris/AGENTS.md` now endorses the pattern. |
| 2026-09-22 | Multi-process writing kept reachable: chunk-alignment invariant, `write_handle` seam, `_dask_locks` relocation, `mode` and `finalise` on the ABC. |
| 2026-09-22 | Added store durability (§4.5): the create-once invariant, `mode="w-"` by default, mandatory re-consolidation, and the two format hazards verified against zarr 3.4.0. |
| 2026-09-22 | Dropped `ZarrDataProxy` (§4.4): decoding becomes an explicit dask graph layer, `as_lazy_data` gains `cache_key=`, and the read-side chunk-alignment guard was added after `_optimum_chunksize` was shown to subdivide large store chunks. |
| 2026-09-22 | Covered the write proxy (§4.5): no Zarr equivalent needed, `write_handle()` justified by present netCDF need, native Zarr regains the deferred saving NCZarr gave up, and the `da.store` return-type defect recorded as Q5. |
| 2026-09-23 | Accepted all five findings of the #7292 review, all reproduced. Write alignment restated over shards; fill-value masking made version-aware and taken off the storage field; the base64 `_FillValue` corrected from "malformation" to xarray's convention, and now written as well as read; the read unit separated from the write unit; the Zarr cache keyed on `Array.metadata`. Tests named in §6; Q6 and Q7 opened. |
| 2026-09-23 | Structural pass for readability. §4.4 and §4.5 given `####` subheadings throughout — they were 617 lines navigated only by run-in bold lead-ins, and `Encoding` had been nested under multi-process writes by accident. Design history recast from "an earlier draft said X" into the rule it implies ("do not do X, because Y"): same guidance against re-deriving the rejected answer, without depending on knowledge of a draft the reader never saw. No normative content changed. |
| 2026-09-24 | PR 2 built. §4.2 reconciled with the implemented interface: `location`, `__len__` and `ndim` on the variable, `closed`, `__enter__` and `__exit__` on the dataset, `attributes` no longer tracking, `create_dimension(size=None)` and `create_variable(dimensions=())`. §4.3 says what `CFVariable.attributes` is. Q8 opened on the grid-mapping assignments; thirteen decisions logged. |
| 2026-10-01 | PR 3 built. The CF loader relocated to `iris.fileformats.cf.loader`; `load_cubes`, `NetCDFDataProxy` and `DEBUG` stayed. `CFDatasetVariable.read_data` added as the storage seam; `as_lazy_data` gained `cache_key=`. Five decisions logged. |
| 2026-10-02 | PR 3 raised as #7316. §12.1 records it, and #7298 corrected to Merged. |
| 2026-10-02 | #7303 merged; #7316 rebased onto `brownfield` so it carries only its own ten commits. |
| 2026-10-12 | Actioned the #7292 review by @pp-mo. Dimension names made optional and the `(name, size)` contract written down; `format`, `encoding` and `supports_dtype` added to the interface with the rule that nothing above it tests the implementation type; `CFVariable.__getattr__` deprecated, adding PR 2.5; the Zarr saver's netCDF keyword translation dropped; `mode="a"` separated from append, and append declared out of scope; format detection split local from remote; `load_files` left alone in favour of `load_stores`; the cache key's assumption turned into a test. Q3 closed, Q9 opened, two issues raised. |
| 2026-10-12 | PR 2.5 built, correcting §5's account of it. Four reads inside Iris still reached `__getattr__` after PR 2, not none; they are named, and so is the measurement that found them. The silent-load test records warnings rather than promoting them to errors, because `iris.load` captures a build exception into `LOAD_PROBLEMS` and an `error` filter degrades the load instead of failing the test. `IrisDeprecation`'s module corrected to `iris._deprecation`. |
| 2026-10-13 | PR 4 built, on a branch based on PR 3. `format` moved to PR 4 (§5); the shared `CFDataset` contract split into read and write halves, so PR 4 runs only the read half; `load_files` split into a public glob-expanding wrapper over a private `_load_files` (§4.7); `_NCProperties` withheld from `ZarrDataset.attributes` alongside `_ARRAY_DIMENSIONS` (§4.4). Q2 closed. Four decisions logged. |
| 2026-10-14 | The three `getattr` anti-patterns removed from `lib/iris/AGENTS.md`, and the passages in §3 and §4.3 that leaned on them rewritten to stand on their own. No design change. |
| 2026-10-14 | Actioned the Codex review of PR 4. Four findings, all reproduced and fixed: the `(name, size)` rule extended through coordinate attachment (§4.4); vector `missing_value` decoded (§4.4); chunks sized on the decoded dtype, including under `CHUNK_CONTROL.as_dask()` (§4.4); the `ZarrStore` element ruled out when a file handle is supplied (§4.7). |
| 2026-10-14 | PR 5 raised. §5 records the shape the saver relocation takes - `CFSaver` and the four hooks - and §12.3 records the `NETCDF3_64BIT` defect found while doing it. §12.4 records what the relocation leaves netCDF-specific inside `cf/saver.py`, and §12.1 corrected to Merged for #7316 and #7333. |
| 2026-10-15 | PR 6 built, on a branch merging PR 4 and PR 5. Grid-mapping writing made store-agnostic through a fifth hook (Q8 unblocked, not closed); `_attribute_handlers` relocated to `cf/`; `zarr/_encode.py` added to §4.1; `missing_value` separated from `_FillValue` on the write side; the default fill made netCDF's for every dtype; the write-alignment invariant enforced by rechunking at write time. Fifteen decisions logged. |
| 2026-10-15 | Actioned the whole-branch review of PR 6. Seven findings, all reproduced and fixed, all in the seam between the generic saver and the Zarr one: the group's own dimensions seed `_existing_dim`, so `mode="a"` no longer truncates a cube whose anonymous dimension name collides; a shape guard in `ZarrDatasetVariable.__setitem__`; cube-attribute marshalling extracted to `cf.saver.marshal_attributes` and shared with the netCDF saver, which had been the only caller; a dtype outside netCDF's default-fill table falls back to zarr's own; `json_native` recurses into sequences; `order` and `append` refused with reasons; `chunks` no longer defaulted when `shards` is given (§4.5). |
| 2026-10-16 | The generic saver renamed `_CFSaver` and made private, following review of #7338 by @stephenworsley. §5 and §12.4 say why it is private where `CFDataset` is public, and what would have to be true for PR 6 to promote it. |
| 2026-10-16 | #7337 fixed inside PR 5 rather than carried across it, following review of #7338 by @stephenworsley. Q10 closed into §12.4, and §12.1 now records the issue as closed by PR 5. |
| 2026-10-16 | Added PR 8, the terms-of-art sweep: this document and the plans predate the rule in `.github/WRITING.md`, and a coinage that reaches `main` passes the test a later agent applies to decide whether a term is already in use. The programme goes from eight pull requests to nine. No design change. |
| 2026-10-20 | Read-side chunk alignment removed (§4.4), reversing the 2026-09-22 entry that added it. The mechanism held up under measurement, but alignment only ever changed the answer where a stored chunk exceeds the dask target, and that is a trade-off the netCDF path has always accepted; correcting one backend would make two formats differ over shared physics. The warning it carried is kept and moved to `iris.fileformats.cf.loader`, where it covers both backends, and `CHUNK_CONTROL` is the answer for a caller who wants the other trade-off. Decided with @trexfeathers on #7336, following review by @pp-mo. |
| 2026-10-20 | #7338 merged, and PR 4 merged `brownfield` back in. The three predicted collisions resolved as PR 5's plan said they would: one copy of `format` kept on each class, PR 4's `encoding` kept beside it, and `supports_dtype` implemented on `ZarrDataset` (§4.2). |
| 2026-10-22 | UGRID meshes load from Zarr, closing a gap @pp-mo found reviewing #7336. §4.7 already said `load_meshes` would accept a store; it reached one and then rejected it, because the handler test named only `nc_loader.load_cubes`. Worse, `iris.load` on a UGRID store returned a cube that had silently dropped its mesh coordinates: `CFReader` classifies them as UGRID coords, and nothing then built the mesh. The fix is wiring, not machinery - `_meshes_from_cf` already built a correct `MeshXY` from a `ZarrDataset`. The inline mesh block in `netcdf/loader.py` became `_prepare_mesh_coords` and `_attach_mesh_coords`, shared by both loaders (§5). |
| 2026-10-22 | Unifying the two cube-building loops deferred to an issue raised at merge-back rather than acted on now (§5), per @trexfeathers: the refactor is internal and safe to do late, and raising the issue while the programme's pull requests are interdependent and in flight would invite someone to start on it. |
| 2026-10-23 | PR 6 rebased onto `brownfield` now that #7336 and #7338 have merged, and raised as #7346. The rebase met three things that landed while it was being built: the generic saver renamed `_CFSaver`, cubelist savers registered by identity rather than by module name, and UGRID mesh loading, which turned the mesh round trip from a strict `xfail` into a passing test. |
| 2026-10-23 | Actioned the Codex review of #7346. Five findings in PR 6's own work, all reproduced and fixed, and one unguarded Zarr import in a netCDF test module. §12.3 and §12.4 record them. The same review found this document contradicting itself in four places, each one a change made in §4.2 or in the decision log and not carried through to §5, §6 or §12.3: the `storage_settings` rename, the removal of read-side alignment, the skipping rule, and Q10's closure. Reconciled, and Q4 closed, its premise having been the alignment guard that was removed. No design change. |
| 2026-10-23 | `supports_dtype` restated in §4.2 as a table of the dtypes every accepted zarr-python version holds, rather than a list of the dtypes to exclude: the zarr-python 3.0.8 data-type enum is much smaller than 3.4's registry, so any exclusion list is wrong on the version floor Iris declares. The header table, which had gone stale against §12.1, now carries the rule that it is a summary of §12.1 and moves when §12.1 moves. |
| 2026-10-23 | Byte order removed from the capability question rather than documented as an exception to it: `create_variable` creates in the platform's own byte order, so `supports_dtype` can answer `True` for a big-endian dtype on every accepted version. §4.2 says why neither obvious answer was tenable. The version claims are run rather than read — zarr-python 3.0.8 installed in a throwaway environment, every dtype in the table created in turn, on 3.0.8 and 3.4.1 both. |
| 2026-10-26 | PR 7 built: the NOAA GFS subset contributed to `iris-test-data`, eleven integration tests over it, a read-side test for a fixed-length unicode variable, `ZarrSave` and a `"Zarr"` file format in `LoadAndRealise`. The ESA EOPF fixture dropped on licence grounds and §5 and §7 amended to say so; §7 keeps the store as cited evidence. Six findings logged, four of them things the published store does that no synthetic fixture did. |
| 2026-10-27 | [SciTools/iris-test-data#98](https://github.com/SciTools/iris-test-data/pull/98) merged and released as v2.31, so `IRIS_TEST_DATA_VERSION` is bumped in both workflow files and PR 7's integration tests run rather than skip. The indexer's store handling was rewritten on review by @pp-mo, from filtering a full walk to recursive descent; that also removed a bug where a checkout under any directory named `*.zarr` suppressed the whole index. |
| 2026-10-27 | Actioned @pp-mo's review of PR 7. The custom skip guard removed in favour of the standard `skip_data`, which also honours `IRIS_TEST_NO_DATA`; the save benchmarks collapsed into one class parametrised over `file_format`; `TimeConstraint` given Zarr. His sharpest point was that a test writing a `<U` array and reading it back cannot pin that Iris reads one already written, so stored fixtures were added to `iris-test-data` ([#100](https://github.com/SciTools/iris-test-data/pull/100)) and §6 now states the rule. |
| 2026-10-27 | #7346 merged, so PR 7 rebased onto `brownfield` with `git rebase --onto upstream/brownfield zarr-io-pr-6 zarr-io-pr-7` and raised as [#7349](https://github.com/SciTools/iris/pull/7349). The rebase met nothing: `brownfield` after the squash is the same tree as PR 6's branch, so the only conflict was this document's own decision log, where both sides had appended. The preview is closed rather than retargeted, because a pull request cannot change repositories. One claim in its body had gone stale against the review above and is corrected in #7349's: parametrising the save benchmarks renames the netCDF ones, so their ASV history does not carry across, and a reviewer should see that said rather than inferred. |
| 2026-10-27 | [SciTools/iris-test-data#100](https://github.com/SciTools/iris-test-data/pull/100) merged and released as v2.32, so `IRIS_TEST_DATA_VERSION` is bumped in both workflow files and the stored unicode stores are read rather than missing. The Zarr integration package is 86 passed and the whole suite is green **[verified]**, which ends the deliberate red recorded above. Nothing else changed, as that entry promised. |
| 2026-10-27 | PR 8 built and raised as [#7350](https://github.com/SciTools/iris/pull/7350). The sweep found that almost every coinage was one of a handful used many times rather than the single use `.github/WRITING.md` names: "load-bearing" nineteen times, reaching the Zarr user documentation and a library docstring, and "trade" thirteen, where `cf/__init__.py` already said "trade-off". Two findings were not about terms of art at all. One route was spelled "one-cycle" in `cf/_variables.py` and "one-release" in `cf/dataset.py`, in the same docstring sentence; and five comments in `test___init__.py` cited "Review Focus N" and a plan section, which `.github/WRITING.md` and `lib/iris/tests/AGENTS.md` both forbid in shipped code. The write grid, the create-once invariant and greppability are kept, each being defined where it is introduced. |
| 2026-10-28 | A second sweep over #7350, after @trexfeathers asked why "carve-out" was not in the first one. It was not, and the reason was method rather than attention: the first sweep ranked candidates by frequency and read the head of each list, while the rule in `.github/WRITING.md` targets the term used *once*. Re-ranking rarest-first and reading every candidate found seven more, among them "tunnelling" in §12.4 - the twin of a "tunnels" the first sweep had already replaced in §4.5, left behind to contradict it. Also "carve-out" where `lib/iris/AGENTS.md` says exemption, "the ledger's rulings" for the decision log, "in-band", "year-zero", "a smell", "a red-green cycle", and "belt and braces" in a shipped test comment. Stemming the candidate words against main is what made the list readable: it drops the inflections that made the first pass look 1,761 words long. |
| 2026-10-28 | Actioned the whole-branch audit of `brownfield`. Four contract decisions taken with @trexfeathers, each changing this document as well as the code. `storage_settings` reports compression through zarr-python's `Array` properties - `compressors`, `filters`, `serializer` - rather than the raw `codecs` metadata field, which version 2 does not have, so a GZip-compressed version 2 array no longer reports nothing (§4.2). The empty-group error descends until it finds arrays and reports `/`-separated paths, stopping at the first group holding data on each branch, where it had named immediate subgroups that were as empty as the root (§4.6). A malformed `_FillValue` now counts as a declaration, so a version 2 variable carrying one keeps the storage fill value out instead of masking every valid zero and warning that it declares nothing (§4.4). The deprecated netCDF member warning names the member that replaces the one asked for, from a table, falling back to the general message for members with no CF equivalent (§4.3). `_NCProperties` filtering is left applying to every group and the §4.4 sentence restated to say why, rather than narrowed to the root: a subgroup has none to withhold, so the narrower rule guards a case that cannot arise. Also fixed, needing no decision: `iris.mesh.load_meshes` routes through the Zarr package's dependency gate, where it had imported `._dataset` directly and given a bare `ModuleNotFoundError` on a missing zarr and no error at all on a zarr below the floor; `storage_settings["consolidated"]` reads the store rather than the open group, which on a writable dataset can never report a document it has just written. The three module-level Zarr guards outside the Zarr test packages are per test, restoring 22 tests on an Iris without zarr (§6). |
| 2026-10-28 | Actioned the Codex verification of the audit response. Five follow-ups, all reproduced. The group suggestion is now store-relative and *verified*: `groups_holding_arrays` reports candidates and `loader._groups_yielding_cubes` classifies each, because the stopping rule decided earlier today assumed a group holding arrays can produce cubes, and a group holding only coordinate variables cannot (§4.6; decided with @trexfeathers, who chose verification over a name-against-dimension heuristic). The deprecated-member table pointed `setncattr` and `delncattr` at `cf_var.attributes`, which is a snapshot: the advice answered the question and lost the effect, and now names `cf_var.cf_data.attributes`, with a test that writes through to the file rather than reading the message (§4.3). Three documentation corrections: the new attribute subsection used a tilde underline where the file uses carets, which failed the `-W` build; it promised a refusal "before anything is written", where the guarantee is per attribute assignment and the partial store of §4.5 remains; and the shape-rewrite cache test discarded this morning is restored under a fixed chunking policy, which was the flaw in discarding it - `as_lazy_data` keys on the chunks, so only *default* sizing makes a shape change miss the cache regardless of `cache_key` (§6). |
| 2026-10-28 | The audit actions raised as [#7354](https://github.com/SciTools/iris/pull/7354), against `brownfield` rather than carried into the merge-back, so that the behaviour changes are reviewed on their own. The merge-back's three remaining obligations are met: [#7309](https://github.com/SciTools/iris/pull/7309) is labelled `Type: Merge Back` and carries the closing keywords for #6977, #6979, #6980 and #7337; the five changelog fragments are committed, numbered for it; and the deferred loader-unification follow-up is [#7353](https://github.com/SciTools/iris/issues/7353). #7350's missing labels added. What the merge-back still owes is the `-W` documentation build against `main`, which can only run once `main` is merged in. |
| 2026-10-28 | The benchmarks made to run either side of the programme, after the merge-back's benchmark job failed on every commit before the CF loader relocated. Benchmark code is taken from the current checkout and run against every commit in a range, so it has to import on both sides of a name that moves: `load_realised` now tries `iris.fileformats.cf.loader` and falls back to the netCDF spelling. The same holds for a capability, and the save and load benchmarks parametrised over file format raise `NotImplementedError` for Zarr where Iris has none, which is how ASV is told to skip - the parameter stays in `params`, since removing it would rename the benchmark and ASV matches results by name. Verified by running both commits locally: on the pre-Zarr commit the Zarr parameter reports `n/a` beside a measured netCDF one, and `merge_concat.Merge.time_merge`, which reaches `load_realised`, runs where it used to fail. `benchmarks/README.md` carries both rules. |
| 2026-12-17 | String dtypes on the Zarr write and read paths changed, with §4.5 "String data" added and the masked-string refusal re-described in §12.4. Writes now follow the NumPy kind (`O`/`T` as `string`, `U` as `fixed_length_utf32`, `S` converted to `U`), and reads map `string` to `O` and `fixed_length_utf32` to `U`. Tests cover the round trip, the masked refusal and the non-`str` refusal, and the Zarr integration and unit suites pass against the updated iris-test-data. |

