# ncdata Lock-Sharing Deadlock Diagnosis

Date: 2026-11-16

## Summary

[Iris issue #7369](https://github.com/SciTools/iris/issues/7369) reports a
Python-lock deadlock, not an HDF5 file-lock failure. I reproduced it against
Iris source commit `2c05b4cc8` with ncdata `0.5.0.dev5`.

[Iris PR #7309](https://github.com/SciTools/iris/pull/7309) introduced an
encoding wrapper around borrowed ncdata datasets. That wrapper also acquires
the netCDF library lock. An emulated variable can compute a Dask array while
the lock is held. A worker reading the underlying file then needs the same
lock.

## Call Chain

`CFReader` calls `NetCDFDataset.from_existing()` for a borrowed dataset.
That method wraps a dataset without `THREAD_SAFE_FLAG` in an `EncodedDataset`.
An ncdata `Nc4DatasetLike` therefore acquires encoding wrappers around its
variables.

`EncodedVariable.__getitem__()` delegates to the indexing implementation
inherited from `_ThreadSafeWrapper`. That implementation holds
`_GLOBAL_NETCDF4_LOCK` while calling the contained variable's `__getitem__()`.

The contained ncdata `Nc4VariableLike.__getitem__()` calls `array.compute()`
when its data is lazy. With `enable_lockshare(iris=True, xarray=True)`, Iris
uses the same netCDF lock as xarray.

```text
Main thread acquires the shared netCDF lock
  -> indexes an ncdata variable
  -> ncdata calls Dask.compute()
  -> waits for a worker

Dask worker reads the underlying file through xarray
  -> waits for the same shared netCDF lock
```

Dimension-coordinate bounds expose the problem because their loader indexes
the variable directly. Returning a lazy array through the `_data_array`
shortcut does not itself trigger the deadlock.

Before PR #7309, `CFReader` used a borrowed dataset directly. It did not add
the outer locking wrapper.

## Suggested Fix

Keep the encoding wrappers, but avoid acquiring Iris's outer netCDF lock when
indexing an emulated variable. The underlying lazy array's backend must protect
its own netCDF calls.

A small candidate is an override in `VariableWrapper`, in
[lib/iris/fileformats/netcdf/_thread_safe_nc.py](../../lib/iris/fileformats/netcdf/_thread_safe_nc.py):

```python
def __getitem__(self, keys):
    if hasattr(self._contained_instance, "_data_array"):
        return self._contained_instance[keys]
    return super().__getitem__(keys)
```

This reuses Iris's existing emulation convention. `EncodedVariable` still
performs decoding. Real netCDF variables retain locked indexing.

This is a tested diagnostic candidate, not an implemented production fix.
A production change needs regression coverage for shared-lock lazy bounds,
string conversion, and retention of locking for native netCDF variables.

## Connection to Iris 3.16 Compatibility

[ncdata issue #255](https://github.com/SciTools/ncdata/issues/255) and
[Iris PR #7281](https://github.com/SciTools/iris/pull/7281) are directly
relevant. Encoding and locking are coupled through inheritance.

Removing `EncodedDataset` everywhere is insufficient. I tested a blanket
bypass for both loading and saving. It reproduced the string-coordinate
dimension mismatch reported in issue #255:

```text
ValueError: dimensions ('dim0', 'string3') must have the same length as the
number of data dimensions, ndim=1
```

The emulated-variable saving branch in
[lib/iris/fileformats/netcdf/saver.py](../../lib/iris/fileformats/netcdf/saver.py)
depends on the encoded variable reporting Unicode dtype. Removing the wrapper
also removes that signal. A load-only bypass passed the simple
string-coordinate roundtrip, but a blanket bypass broke saving.

An `RLock` would not solve the reported threaded deadlock. Reentrancy only
helps the owning thread; the Dask worker is a different thread. Disabling lock
sharing avoids the deadlock but removes cross-package netCDF protection.

Longer term, separating encoding from thread-safety would make this
distinction explicit. A reusable rule worth documenting is: never hold the
netCDF library lock while waiting for arbitrary Dask computation.

## Verification

I used the existing `ncdatadev_20261008_py314` conda environment with
`PYTHONPATH` pointing to both workspace repositories. The runtime used Python
3.14, xarray `2026.9.0`, and Dask `2026.8.0`. No packages were installed.

The unmodified reproducer ran in a bounded subprocess. Its stack dump showed
the main thread waiting inside ncdata's Dask compute and a worker waiting for
xarray's lock. I also confirmed that Iris and xarray shared the same lock
object.

| Check | Result |
| --- | --- |
| Original reproducer with shared locks | Deadlocked |
| Original reproducer without lock sharing | Passed |
| Shared locks with an encoding-wrapper bypass during loading | Passed; cube data remained lazy |
| Shared locks with emulation-aware indexing | Passed; cube data remained lazy |
| String-coordinate Iris/xarray roundtrip with emulation-aware indexing | Passed |
| Native netCDF load with emulation-aware indexing | Passed; used locked indexing |
| String-coordinate conversion with a blanket load/save wrapper bypass | Failed with the dimension mismatch above |

The candidate was tested using process-local monkeypatches. No production
source files were changed. I did not run the full test suite or test remote
Zarr stores.