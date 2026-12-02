# Handover: MultiLevelDataset for one file per timestep

## Objective and status

Support a folder containing individual files, each representing one timestep,
as an efficient `MultiLevelDataset` under `xcube/core/mldataset`.

The initial analysis is recorded below. The user subsequently requested
implementation for a collection of COGs, each with three overviews.
`ConcatenatedMultiLevelDataset` and `open_ml_dataset_from_cogs` now implement
temporal concatenation with lazy pixel reads and collection-wide metadata
opening. The [12 COG experiment](../examples/mldataset/README.md) contains
usage instructions, validation details, and observed local timings. Deferred
opening of individual source files remains a possible future optimization.

## Recommended design

Introduce a proposed `ConcatenatedMultiLevelDataset`, derived from
`LazyMultiLevelDataset`, which concatenates corresponding spatial levels of
ordered child MLDs along time.

Keep folder discovery and timestamp extraction in a separate opener. This
allows temporal concatenation to work with sources beyond folders.

Conceptually:

```text
folder discovery
    -> ordered timestamp/source pairs
    -> one child MultiLevelDataset per timestep
    -> ConcatenatedMultiLevelDataset

get_dataset(level)
    -> retrieve corresponding child levels
    -> normalize singleton time dimensions
    -> concatenate along time
    -> cache the combined level dataset
```

Use existing children according to source format:

- NetCDF: `BaseMultiLevelDataset`.
- COG/JPEG 2000: existing `RasterioMultiLevelDataset`, preserving native overviews.
- Existing pyramids: `FsMultiLevelDataset`.

Accept one-file collections as well as larger collections.

## Existing code to inspect

- [MultiLevelDataset interface](../xcube/core/mldataset/abc.py)
- [Lazy level construction and caching](../xcube/core/mldataset/lazy.py)
- [Spatial levels derived from a base dataset](../xcube/core/mldataset/base.py)
- [Existing combination implementation](../xcube/core/mldataset/combined.py)
- [Raster implementation with native overview access](../xcube/core/store/fs/impl/rasterio.py)
- [Existing MLD tests](../test/core/mldataset/)
- [Reference-backed data store](../xcube/core/store/ref/store.py)

`CombinedMultiLevelDataset` already accepts a custom combiner, but retrieves
every child's requested level before combining, takes the first child's level
count, and lacks temporal compatibility validation. A dedicated temporal
implementation would make these requirements explicit.

## Alternatives and tradeoffs

| Approach | Appropriate use | Main limitation |
| --- | --- | --- |
| `open_mfdataset()` followed by `BaseMultiLevelDataset` | Simple NetCDF baseline | Opens all file metadata upfront; does not exploit raster overviews |
| Concatenate per-file MLDs | Recommended initial implementation | Straightforward version opens every child's metadata for each requested level |
| Virtual arrays with indexed chunk readers | Large or remote collections where upfront opens are expensive | Requires custom reading, caching, locking, and serialization |
| Persistent pyramid or reference-backed representation | Frequently reused collections | Preparation and invalidation; references alone do not generate spatial levels |

## Efficiency findings

Distinguish **lazy pixel reads** from **lazy file opening**.

A local experiment with xarray 2026.7.0 and 12 small NetCDF files used explicit
nested concatenation, singleton time chunks, and spatial chunks:

- Construction called `open_dataset()` for all 12 files.
- Construction executed zero Dask tasks.
- Computing one timestep and a spatial subset executed two optimized Dask tasks.

This demonstrates data laziness, not production latency or physical read
amplification. The successful experiment used the SciPy backend; `h5netcdf`
was unavailable in the local environment.

For truly deferred file access, maintain a timestamp/path index and schema
template, then create chunk readers that open only the selected source and
spatial window. Use bounded source caching and backend-appropriate locking.
For raster inputs, select native overviews before reading.

Avoid whole-timestep delayed reads: a tile request should load the required
spatial region. Without stored overviews, spatial aggregation still requires
reading its contributing source pixels.

## Required behaviour

- Order by timestamps; use filename ordering only when the naming convention
  guarantees it.
- Normalize existing singleton, scalar, or externally supplied time coordinates.
- Reject duplicate timestamps; allow irregular temporal spacing.
- Validate CRS, spatial coordinates, dimensions, variable schema, and level
  resolutions.
- Specify treatment of static variables, time bounds, and collection attributes.
- Preserve native overviews where available.
- Own and close source datasets explicitly, including cleanup after partial
  opening failures.
- Start with snapshot semantics; define refresh separately if needed.

For xarray concatenation, consider explicit `data_vars="minimal"`,
`coords="minimal"`, and `join="exact"` after time normalization. Avoid comparisons
that unexpectedly load data payloads.

## Open decisions

The preferred implementation depends on:

- Input formats and timestamp location.
- Expected file count and local versus remote storage.
- Dominant workload: single-date tiles or long time series.
- Available native overviews.
- Required aggregation methods and refresh behaviour.

## Suggested next steps and acceptance criteria

1. Establish representative inputs and workloads.
2. Implement temporal concatenation and folder opening, with explicit
   metadata-opening behaviour.
3. Verify chronological results, singleton collections, incompatibility errors,
   aggregation, and source cleanup.
4. Instrument source opens and reads to verify that selecting a timestep does
   not read unrelated pixel data.
5. Benchmark construction, first-tile latency, repeated requests, memory, and
   file handles.
6. Add indexed deferred readers if upfront metadata opening is a demonstrated
   bottleneck.

## External references

- [xarray multifile opening](https://docs.xarray.dev/en/stable/generated/xarray.open_mfdataset.html)
- [xarray concatenation semantics](https://docs.xarray.dev/en/stable/generated/xarray.concat.html)
- [Dask chunk alignment](https://docs.dask.org/en/stable/array-best-practices.html)
