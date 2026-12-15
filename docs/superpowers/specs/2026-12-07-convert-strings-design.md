# `convert_strings` design

**Status:** Draft for approval.

## Intent and scope

Add `convert_strings` to `iris.util`. It prepares string-bearing arrays on Iris
objects for workflows that need a specific string dtype or unmasked data. It
does not change Zarr or netCDF loading and saving.

The helper operates on a `Cube`, a dimensional component, a bare NumPy or Dask
array, or an iterable of any of these. For a cube, it processes the cube's data,
the points and bounds of coordinates, cell measures, and ancillary variables.
Coordinate bounds are converted on the same basis as points, whatever the dtype
of the points. It also accepts a standalone coordinate, cell measure, or
ancillary variable. It does not process metadata labels or factory-derived
coordinates. It does not reshape arrays or combine character dimensions into
string values.

## Approaches

- **Copy-only:** Always return transformed copies. This best matches Iris's
  usual non-mutating operations.
- **Opt-in in-place:** Return copies by default, with `in_place=True` to modify
  the supplied Iris objects. This retains the proposed API and makes mutation
  explicit.

The proposed contract uses opt-in in-place conversion, with `in_place=False`
as the default.

## Proposed API

```python
def convert_strings(
    cubes_or_components: (
        Cube
        | Coord
        | CellMeasure
        | AncillaryVariable
        | numpy.ndarray
        | dask.array.Array
        | Iterable[Cube]
        | Iterable[Coord | CellMeasure | AncillaryVariable | numpy.ndarray | dask.array.Array]
    ),
    as_type: numpy.typing.DTypeLike | None = None,
    *,
    fill_masked: str | None = None,
    in_place: bool = False,
) -> (
    Cube
    | Coord
    | CellMeasure
    | AncillaryVariable
    | numpy.ndarray
    | dask.array.Array
    | Iterable[Cube]
    | Iterable[Coord | CellMeasure | AncillaryVariable | numpy.ndarray | dask.array.Array]
):
    ...
```

The API documentation must name `CellMeasure` explicitly. Its inheritance
from `AncillaryVariable` is an implementation detail users should not need to
know. The public annotation should use public component classes rather than
expose the private `_DimensionalMetadata` base class. The existing public
utility module is `iris.util`, not `iris.utils`.

`as_type` accepts dtype-like values, including `"U20"`, `"T"`, and NumPy dtype
objects. Its resolved dtype must have kind `O`, `T`, or `U`. Other target
types raise an error. `None` leaves each candidate array's dtype unchanged.

## Behavior

1. A candidate array has dtype kind `O`, `T`, or `U`. The helper casts each
   candidate array with NumPy `astype` semantics when its dtype differs from
   `as_type`. It leaves array shapes unchanged. Arrays with other dtype kinds
   pass through unchanged, even when `as_type` is set.
2. The helper does not inspect object-array values. Callers must ensure that
   object arrays contain Python strings. Any conversion errors remain visible.
3. If `fill_masked` is `None`, the helper preserves masks. Otherwise, it
   replaces masked elements in candidate string arrays with the fill value.
   The result is a plain, unmasked array, or a plain lazy array for lazy input.
   It does not fill masks in non-string arrays.
4. The helper casts to `as_type` before filling. `fill_masked` must fit the
   resulting dtype. An over-width fill for a fixed-width dtype raises an
   error rather than being truncated.
5. Fixed-width casts follow NumPy behavior for existing values. A target such
   as `"U5"` can truncate longer strings, so callers must choose a width that
   fits their data.
6. Real and lazy arrays are supported. Conversion and filling preserve
   laziness. The only exception is the unsized `"U"` mode in rule 10, which
   computes lazy arrays to find their width without replacing them.
10. Unsized `as_type="U"` is a special mode. Each candidate array is resolved
    on its own. A fixed-width `U` array keeps its dtype. Any other array gets
    width `max(longest element, len(fill_masked))`, with a minimum of 1, so
    different arrays can have different dtypes. Masked elements count by their
    underlying value. Lazy arrays are scanned chunk by chunk, but only the
    scalar result is kept, and the source is not realised. For `O` and `U`
    input this matches `numpy.ndarray.astype("U")`. For `T` input NumPy cannot
    cast, so the helper computes the width itself. The public docstring warns
    that large dask arrays are computed.
7. With `in_place=False`, copy only objects and payloads that need
   modification. Return unchanged cubes and components by identity. Within a
   modified cube, copy only components that need modification; share unchanged
   components with the input cube. This avoids copying every cube in an
   iterable or every coordinate in a modified cube. The resulting cube and
   its input may therefore share unchanged component objects.
8. With `in_place=True`, replace payload arrays on the supplied Iris objects
   and return those objects. Shared component instances can expose in-place
   changes through every cube that references them.
9. A single input returns a single object. For iterable inputs, preserve
   `CubeList`, `list`, and `tuple` container types. Materialize other
   iterables, including generators, as a `list`. In-place conversion changes
   the Iris objects, not the iterable's membership.
10. A bare NumPy or Dask array is converted as a whole, under the same rules
    as a coordinate's points. The result is a new array, or the same object if
    nothing needs converting. A bare array's dtype cannot change in place, so
    `in_place=True` with any bare array raises `ValueError`. The check runs
    before any input is changed, so a mixed iterable is left untouched on
    error.

## Docstring guidance

The public docstring should name `CellMeasure` as a supported component type,
and state that bare NumPy and Dask arrays are supported. It should state the
supported array payloads, dtype kinds, mask behavior,
laziness, mutation behavior, and iterable return rules. It should require
string-only contents for object arrays. It should not describe the Zarr dtype
mapping as behavior guaranteed by this helper.

Use `fill_masked` consistently in the signature, parameter description, and
examples. Explain that masked values remain masked unless the caller supplies
a fill value.

Examples:

```python
cubes = convert_strings(cubes, "T")
convert_strings(cubes, "U20", in_place=True)
convert_strings(cubes, fill_masked="\0", in_place=True)
coord = convert_strings(cube.coord("expt"), "U5", fill_masked="\0")
```

The docstring should state that masked string arrays become unmasked arrays
when filled. It should state that non-string arrays are passed through
unchanged.

## Zarr documentation boundary

This helper alone does not ensure that an array can be saved by the existing
Zarr or netCDF handlers. A later Zarr documentation update should explain the
variable-length `O`/`T` and fixed-width `U` use cases, the mask-filling step,
and the compatibility limits of Zarr's `fixed_length_utf32` extension.

## Copying constraint

The minimum-copy behavior may require a targeted copy path. `Cube.copy()`
deep-copies its metadata, so using it directly for an out-of-place conversion
would also copy unchanged components. Tests should verify that untouched
cubes and components retain their identity and that modified inputs remain
unchanged.

## Approval boundary

This document specifies the utility only. Zarr load/save changes, Zarr
documentation edits, and implementation are not included.
