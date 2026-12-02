# COG time series experiment

This experiment creates 12 artificial, monthly Cloud Optimized GeoTIFFs and
opens them as a `ConcatenatedMultiLevelDataset`. Each single-band COG has a
1024 by 1024 full-resolution image and three internal average overviews at
factors 2, 4, and 8. The four resulting datasets have shapes
`(12, 1024, 1024)`, `(12, 512, 512)`, `(12, 256, 256)`, and `(12, 128, 128)`.

Run from the repository root:

```shell
pixi run python examples/mldataset/cog_timeseries.py
```

The experiment runs only when invoked explicitly. It is outside the regular
test suite and is not executed by `pixi run tests` or default pytest discovery.
The regular COG tests use small, independent fixtures for correctness checks.

To explore the same synthetic data in the viewer, follow the first-use
generation instructions in the [COG time series serve demo](../serve/cog-timeseries-demo/README.md).

The default output is `.pixi/cog-timeseries-experiment/`, which is ignored by
Git. It contains `cogs/` and `report.json`. Use a fresh directory for each run;
the generator refuses to overwrite existing COGs:

```shell
pixi run python examples/mldataset/cog_timeseries.py --output-dir .pixi/cog-timeseries-run-02
```

## Open your own COG folder

For files named `2026-01-01.tif`, `2026-02-01.tif`, and so on:

```python
from pathlib import Path

import numpy as np

from xcube.core.mldataset import open_ml_dataset_from_cogs

ml = open_ml_dataset_from_cogs(
    "path/to/cogs",
    time_from_path=lambda path: np.datetime64(Path(path).stem, "ns"),
    tile_size=(256, 256),
)
try:
    # Level 2 opens each file's factor-four native overview.
    ds = ml.get_dataset(2)
    tile = ds.data.sel(time="2026-06-01").isel(
        y=slice(0, 64), x=slice(0, 64)
    ).compute()
finally:
    ml.close()
```

The result uses the `data` variable. Multiband inputs have an additional
`band` dimension; singleton band dimensions are squeezed by the raster opener.
Timestamps are sorted, duplicates are rejected, and irregular time spacing
is supported. A timestamp extraction callback is required because the opener
does not assume a filename convention. The file list is a snapshot.

Files must have matching grids, CRS, band schemas, and level counts, with
consecutive power-of-two overviews. Chunk sizes are measured at the requested
level. Construction opens metadata for all sources; pixel reads remain lazy.
Calling `close()` releases the owned child datasets, and subsequent calls to
`get_dataset()` raise an error.

For other source formats, construct children using the appropriate existing
MLD implementation and pass them to `ConcatenatedMultiLevelDataset`. Supply
`timestamps` explicitly or let it infer scalar or singleton source time
coordinates. Spatial variables acquire a time dimension; non-spatial variables
without a time dimension must be equal across children. Global attributes come
from the earliest child. The concatenation owns its children.

## What the experiment verifies

- COG layout and the three stored overview factors in every generated file.
- No raster pixel reads during construction of any combined level.
- One time chunk per file and chronological ordering.
- A June tile reads only the June COG, at the requested overview resolution.
- A point time series reads all 12 files.
- Pixel values agree with a known formula, including average overview values.

The source value is `month_index * 10000 + row + column`. Average overview
pixels therefore differ from simple stride sampling, making the value checks
sensitive to the use of the native average overviews.

`report.json` records generation and construction times, metadata file opens,
Dask task counts, source shapes, tile read windows, and time-series timings.
Level-count discovery is measured separately from per-level construction.
The experiment instruments a private rioxarray read method to observe pixel
reads. Production code uses the regular raster opener without instrumentation.
Grid validation may execute Dask tasks on coordinates without reading raster
pixels. Read windows describe backend requests, not physical disk bytes.

## Observed local run

On November 26, 2026, with Rasterio 1.5.0 and GDAL 3.12.4, the local experiment
gave the following results. These are small synthetic, sequential local reads,
not estimates of remote-storage performance.

| Level | Spatial shape | Level construction | June tile | Raster source files for tile |
| --- | --- | --- | --- | --- |
| 0 | 1024 by 1024 | 333 ms | 11 ms | 1 |
| 1 | 512 by 512 | 110 ms | 6 ms | 1 |
| 2 | 256 by 256 | 114 ms | 6 ms | 1 |
| 3 | 128 by 128 | 123 ms | 5 ms | 1 |

Each level construction opened metadata for 12 files and read zero raster
pixels. Each tile read one spatial Dask chunk. The point time series read all
12 source files at each level. Full-resolution grid validation is included in
the level-zero construction time; later levels reuse that validation.
