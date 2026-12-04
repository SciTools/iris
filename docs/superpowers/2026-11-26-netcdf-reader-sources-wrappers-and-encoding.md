# NetCDF Reader Sources, Wrappers, and Character Conversion

Date: 2026-11-26

The reader has four layers: source selection, dataset wrapping, storage-variable
adaptation, and CF classification and loading rules. The ncdata case follows the
NetCDF-like route, but its variables can supply their arrays directly through
`_data_array`.

## Reader Sources

| Source | How it enters the reader | Wrapping and ownership |
| --- | --- | --- |
| A NetCDF path or URL | `CFReader` opens it as a `NetCDFDataset`. The NetCDF loader supports local NetCDF files, OPeNDAP URLs, and NcZarr URLs. | Iris owns the dataset it opens and closes it with the reader. Reads normally use `EncodedDataset`; `DECODE_TO_STRINGS_ON_READ=False` selects `DatasetWrapper` for this path. |
| An already-open NetCDF-like dataset | The non-path branch calls `NetCDFDataset.from_existing`. This includes a bare `netCDF4.Dataset` and ncdata's emulator. | Iris borrows it. If it has no `THREAD_SAFE_FLAG`, Iris wraps it in `EncodedDataset`, regardless of the read-decoding setting. An object already marked thread-safe is kept as supplied. An existing plain `DatasetWrapper` therefore stays plain; Iris does not upgrade it to `EncodedDataset`. |
| An existing `CFDataset` | `CFReader` uses it directly. | Iris adds no NetCDF wrappers and does not own it. Its backend provides the variables and their `read_data` behavior. This is the route for generic CF stores such as Zarr-backed datasets. |

These source cases are implemented in
[`_reader.py`](../../lib/iris/fileformats/cf/_reader.py) and
[`_dataset.py`](../../lib/iris/fileformats/netcdf/_dataset.py). The NetCDF
loader's supported path and URL types are documented in
[`loader.py`](../../lib/iris/fileformats/netcdf/loader.py).

## Native Zarr and NcZarr

Iris has two distinct Zarr routes. Native Zarr stores use Iris's Zarr backend;
NcZarr stores use the NetCDF backend with netCDF-C's Zarr driver.

For native Zarr, Iris identifies local stores by their Zarr marker files and
remote stores by their store URL scheme and `.zarr` suffix. Local stores are
handled as directories, not individual files. The format agent dispatches
these stores to the native Zarr loader. That loader opens a `ZarrDataset` and
passes it to `CFReader`. Because `ZarrDataset` implements
[`CFDataset`](../../lib/iris/fileformats/cf/dataset.py), `CFReader` uses it
directly. The Zarr loader owns and closes the dataset around the read.

`ZarrDataset.variables` adapts each `zarr.Array` to a `ZarrDatasetVariable`.
That adapter implements its own `read_data`: small arrays are read from the
Zarr array directly, while larger arrays are wrapped lazily with Dask. This
path does not use `NetCDFDatasetVariable`, the NetCDF data proxies, or Iris's
NetCDF lock wrappers. Its `read_data` path applies CF mask-and-scale decoding
through the Zarr backend's
[`_decode.py`](../../lib/iris/fileformats/zarr/_decode.py); it does not use
the NetCDF `VariableEncoder` character-data path. Native Zarr reading
supports Zarr versions 2 and 3.

NcZarr is selected by a URI fragment such as
`file:///path/to/store#mode=nczarr,file`. Iris dispatches it to the NetCDF
loader, which opens it as a `NetCDFDataset`. It therefore follows the NetCDF
wrapper, proxy, and character-conversion paths described above, including the
`EncodedDataset` selection for a normal read, subject to
`DECODE_TO_STRINGS_ON_READ`. NcZarr support is limited to Zarr Storage
Specification version 2.

The distinction is made by Iris's URI and format dispatch in
[`io/__init__.py`](../../lib/iris/io/__init__.py) and
[`fileformats/__init__.py`](../../lib/iris/fileformats/__init__.py). The native
Zarr loader and dataset adapter are in
[`loader.py`](../../lib/iris/fileformats/zarr/loader.py) and
[`_dataset.py`](../../lib/iris/fileformats/zarr/_dataset.py); NcZarr uses
[`netcdf/loader.py`](../../lib/iris/fileformats/netcdf/loader.py).

## Wrapper Layers

`DatasetWrapper` and `GroupWrapper` wrap datasets, groups, variables, and
dimensions. `EncodedDataset` substitutes `EncodedVariable` for variables and
recursively uses `EncodedGroup` for groups. The wrapper classes are defined in
[`_thread_safe_nc.py`](../../lib/iris/fileformats/netcdf/_thread_safe_nc.py)
and [`_bytecoding_datasets.py`](../../lib/iris/fileformats/netcdf/_bytecoding_datasets.py).

`NetCDFDataset.variables` adapts each wrapped NetCDF variable to a
`NetCDFDatasetVariable`. `CFReader` then classifies those storage adapters as
CF variables. Each CF variable keeps its storage object in `cf_data`; it adds
CF metadata and classification rather than another data-storage wrapper. The
adapter is in [`_dataset.py`](../../lib/iris/fileformats/netcdf/_dataset.py),
and CF variable classes are in
[`_variables.py`](../../lib/iris/fileformats/cf/_variables.py).

String variables referenced by a data variable's `coordinates` attribute can
be classified as `CFLabelVariable`. Iris builds these as auxiliary coordinates
through the ordinary data-loading route. See
[`_variables.py`](../../lib/iris/fileformats/cf/_variables.py) and
[`actions.py`](../../lib/iris/fileformats/_nc_load_rules/actions.py).

## Variable Classes and Method Calls

The class diagram shows the storage interface and its NetCDF and Zarr
implementations. `CFDataVariable`, `CFCoordinateVariable`, and
`CFLabelVariable` are examples of semantic CF subclasses; they all keep their
storage adapter in `cf_data`.

```mermaid
classDiagram
    direction LR

    class CFVariable {
        cf_data
        __getitem__(key)
    }
    class CFDataVariable
    class CFCoordinateVariable
    class CFLabelVariable

    class CFDatasetVariable {
        <<interface>>
        __getitem__(keys)
        __setitem__(keys, values)
        read_data(chunking_policy)
        write_handle()
    }
    class NetCDFDatasetVariable {
        __getitem__(keys)
        __setitem__(keys, values)
        read_data(chunking_policy)
        write_handle()
    }
    class ZarrDatasetVariable {
        __getitem__(keys)
        __setitem__(keys, values)
        read_data(chunking_policy)
    }

    class VariableWrapper {
        __getitem__(key)
        __setitem__(key, value)
    }
    class EncodedVariable {
        __getitem__(keys)
        __setitem__(keys, data)
        shape
        dimensions
        dtype
    }
    class ContainedVariable
    class VariableEncoder {
        from_var(variable)
        decode_bytes_to_stringarray(data)
        encode_strings_as_bytearray(data)
    }

    class NetCDFDataProxy {
        __getitem__(keys)
    }
    class EncodedNetCDFDataProxy {
        __getitem__(keys)
    }
    class NetCDFWriteProxy {
        __setitem__(keys, data)
    }
    class EncodedNetCDFWriteProxy {
        __setitem__(keys, data)
    }
    class ZarrArray

    CFVariable --> CFDatasetVariable : cf_data
    CFVariable <|-- CFDataVariable
    CFVariable <|-- CFCoordinateVariable
    CFVariable <|-- CFLabelVariable
    CFDatasetVariable <|.. NetCDFDatasetVariable : implements
    CFDatasetVariable <|.. ZarrDatasetVariable : implements

    NetCDFDatasetVariable --> VariableWrapper : _variable when plain
    NetCDFDatasetVariable --> EncodedVariable : _variable when encoded
    VariableWrapper <|-- EncodedVariable : subclass
    VariableWrapper --> ContainedVariable : _contained_instance
    EncodedVariable ..> VariableEncoder : indexed decode / assignment encode

    NetCDFDatasetVariable ..> NetCDFDataProxy : large plain reads
    NetCDFDatasetVariable ..> EncodedNetCDFDataProxy : large encoded reads
    NetCDFDataProxy <|-- EncodedNetCDFDataProxy : subclass
    EncodedNetCDFDataProxy ..> VariableEncoder : chunk decode

    NetCDFDatasetVariable ..> EncodedNetCDFWriteProxy : write_handle
    NetCDFWriteProxy <|-- EncodedNetCDFWriteProxy : subclass
    EncodedNetCDFWriteProxy ..> VariableEncoder : chunk encode

    ZarrDatasetVariable --> ZarrArray : _array
```

The next diagram follows the NetCDF read methods. Direct indexing and small
file reads use the variable wrapper; large reads use a proxy; ncdata's
`read_data` shortcut reads `_data_array` directly.

```mermaid
sequenceDiagram
    participant C as CFVariable or CF loader
    participant N as NetCDFDatasetVariable
    participant EV as EncodedVariable
    participant VW as VariableWrapper
    participant V as netCDF4.Variable or ncdata variable
    participant E as VariableEncoder
    participant P as NetCDFDataProxy
    participant EP as EncodedNetCDFDataProxy
    participant D as Dask

    alt Direct index or small file-backed read
        alt Direct CFVariable indexing
            C->>N: __getitem__(keys)
        else Small read through CF loader
            C->>N: read_data(policy)
            N->>N: self[:] calls __getitem__
        end
        alt EncodedVariable wrapper
            N->>EV: __getitem__(keys)
            EV->>VW: super().__getitem__(keys)
        else Plain VariableWrapper
            N->>VW: __getitem__(keys)
        end
        alt Contained variable has _data_array
            VW->>V: __getitem__ without Iris outer lock
        else File-backed variable
            VW->>V: __getitem__ through global-lock wrapper
        end
        V-->>VW: bytes or values
        alt EncodedVariable wrapper
            VW-->>EV: indexed data
            EV->>E: from_var + decode_bytes_to_stringarray
            E-->>EV: Unicode data
            EV-->>N: decoded data
        else Plain VariableWrapper
            VW-->>N: data
        end
        N-->>C: data
    else Large file-backed read
        C->>N: read_data(policy)
        alt EncodedVariable wrapper
            N->>EP: create proxy
            N-->>C: Dask array backed by proxy
            D->>EP: __getitem__(chunk)
            EP->>P: super().__getitem__(chunk)
            P->>V: reopen, read bytes, close under global lock
            V-->>P: bytes
            EP->>E: decode_bytes_to_stringarray
            E-->>D: decoded chunk
        else Plain VariableWrapper
            N->>P: create proxy
            N-->>C: Dask array backed by proxy
            D->>P: __getitem__(chunk)
            P->>V: reopen, read, close under global lock
            V-->>D: data chunk
        end
    else ncdata read_data shortcut
        C->>N: read_data(policy)
        N->>V: return attached _data_array
        opt Attached array has byte dtype S
            N->>E: from_var + decode_bytes_to_stringarray
            E-->>N: decoded array, possibly lazy
        end
        N-->>C: attached array
    end
```

The third diagram shows the paired write routes. The ncdata saver shortcut
encodes and assigns `_data_array` itself; it does not use either variable
`__setitem__` method.

```mermaid
sequenceDiagram
    participant S as NetCDF saver
    participant N as NetCDFDatasetVariable
    participant EV as EncodedVariable
    participant VW as VariableWrapper
    participant V as netCDF4.Variable
    participant E as VariableEncoder
    participant EWP as EncodedNetCDFWriteProxy
    participant WP as NetCDFWriteProxy
    participant X as ncdata variable

    alt Direct indexed write
        S->>N: __setitem__(keys, values)
        alt EncodedVariable wrapper
            N->>EV: __setitem__(keys, values)
            EV->>E: from_var + encode_strings_as_bytearray
            E-->>EV: byte data
            EV->>VW: super().__setitem__(keys, byte data)
        else Plain VariableWrapper
            N->>VW: __setitem__(keys, values)
        end
        VW->>V: __setitem__ under global lock
    else Deferred or chunked write
        S->>N: write_handle()
        N-->>S: EncodedNetCDFWriteProxy
        S->>EWP: __setitem__(chunk)
        EWP->>E: encode_strings_as_bytearray
        EWP->>WP: super().__setitem__(chunk, byte data)
        WP->>V: reopen and write under file and global locks
    else ncdata emulated save shortcut
        S->>S: _backend_write(cf_var, data)
        S->>E: encode Unicode when needed
        S->>X: assign encoded data to _data_array
    end
```

## How Data Is Fetched

Most cube data, auxiliary-coordinate points and bounds, cell measures, and
ancillary variables go through `_get_cf_var_data`. That function calls the
storage object's `read_data` method. See
[`loader.py`](../../lib/iris/fileformats/cf/loader.py) and
[`_dataset.py`](../../lib/iris/fileformats/netcdf/_dataset.py).

For a regular file-backed NetCDF variable, `read_data` reads small arrays
immediately with `self[:]`. Larger arrays use a Dask proxy that opens the file
for each chunk read. An encoded variable gets `EncodedNetCDFDataProxy`, which
requests byte data and decodes each chunk. An unencoded variable gets
`NetCDFDataProxy`.

Dimension-coordinate construction is an exception. It indexes points and
bounds directly with `[:]`, as shown in
[`helpers.py`](../../lib/iris/fileformats/_nc_load_rules/helpers.py). With
`monotonic=True`, coordinate identification can also index candidate
coordinates directly in
[`_variables.py`](../../lib/iris/fileformats/cf/_variables.py). These reads
pass through the variable wrapper rather than the generic `read_data` route.

## The ncdata Shortcut and Locking

Iris identifies an emulated variable by the presence of `_data_array`. For
`read_data`, it returns that attached NumPy or Dask array immediately, before
applying the normal size threshold or constructing a file proxy. If the
attached array contains byte-character data, Iris explicitly decodes it because
the emulator does not perform Iris's conversion itself. See
[`_dataset.py`](../../lib/iris/fileformats/netcdf/_dataset.py).

Direct indexing follows a separate path. `VariableWrapper.__getitem__` calls
the contained variable without Iris's outer lock when that variable has
`_data_array`. Other variables still use the locked implementation. If the
wrapper is an `EncodedVariable`, its `__getitem__` then decodes the returned
bytes. These paths are in
[`_thread_safe_nc.py`](../../lib/iris/fileformats/netcdf/_thread_safe_nc.py)
and [`_bytecoding_datasets.py`](../../lib/iris/fileformats/netcdf/_bytecoding_datasets.py).

## Character Conversion

Iris's custom encoding layer applies to fixed-width NetCDF character data,
typically `S1` data with a trailing character dimension. `VariableEncoder`
reads the underlying variable's dtype, `_Encoding`, and character-dimension
length. `EncodedVariable` presents that data as Unicode, removes the trailing
character dimension from its visible shape and dimensions, and decodes indexed
reads. Lazy data is decoded chunk by chunk with Dask `map_blocks`. See
[`_bytecoding_datasets.py`](../../lib/iris/fileformats/netcdf/_bytecoding_datasets.py).

The ncdata `read_data` shortcut is a separate decode site because it bypasses
`EncodedVariable.__getitem__`. It checks the attached array's dtype and
manually decodes byte arrays. Unicode arrays from the emulator need no
byte-to-string conversion.

NetCDF's automatic char-to-string conversion is disabled so Iris can control
conversion. Variable attributes are separate from variable data:
`_NetCDFAttributes` returns cached values from netCDF4, while writes convert
ASCII `str` values to bytes. This attribute handling is not the
`_Encoding`-based data conversion. See
[`_dataset.py`](../../lib/iris/fileformats/netcdf/_dataset.py).

Variable-length NetCDF strings are handled separately for sizing and lazy
loading. They are not fixed-width `S1` character arrays for `VariableEncoder`
to convert. See
[`_dataset.py`](../../lib/iris/fileformats/netcdf/_dataset.py).

## Paired Write-Side Conversion

The ordinary write path encodes Unicode in `EncodedVariable.__setitem__` or in
`EncodedNetCDFWriteProxy` for deferred writes. The ncdata saver shortcut
bypasses those writes, so it encodes Unicode itself before assigning the
result to the emulated variable's `_data_array`. These paths are in
[`_bytecoding_datasets.py`](../../lib/iris/fileformats/netcdf/_bytecoding_datasets.py)
and [`saver.py`](../../lib/iris/fileformats/netcdf/saver.py).

The label-variable creation code calculates the on-disk character-dimension
length. It does not convert the data there; the wrapper performs that
conversion later. The dimension-sizing fallback is `"ascii"`, while
`VariableEncoder` defaults both reading and writing to UTF-8 when `_Encoding`
is absent. See
[`saver.py`](../../lib/iris/fileformats/netcdf/saver.py) and
[`_bytecoding_datasets.py`](../../lib/iris/fileformats/netcdf/_bytecoding_datasets.py).
