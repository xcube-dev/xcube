# Synthetic COG time series serve demo

This serve demo publishes 12 locally generated synthetic COGs in `cogs/`.
Each file represents one month of 2026 and contains a 1024 by 1024 float32
image plus three average overviews at factors 2, 4, and 8. The data cover
longitude -20 to -9.76 and latitude 49.76 to 60 in EPSG:4326.

## Generate the data before first use

Git ignores the generated COGs. From the repository root, run this command
once to create the files in the directory used by the demo configuration.

```shell
pixi run generate-cog-timeseries-demo
```

The generator refuses to overwrite existing COGs.

## Run the demo

```shell
pixi run server-cog-timeseries-demo
```

To also open the viewer:

```shell
pixi run viewer-cog-timeseries-demo
```

The equivalent direct server command is:

```shell
pixi run xcube serve -vvv -c examples/serve/cog-timeseries-demo/config.yaml
```

## Dataset creation

`config.yaml` uses `FileSystem: memory` and `Function: create_dataset` to load
the Python function in `cog_timeseries_dataset.py`. With no `InputDatasets`,
the function is a factory returning the complete `MultiLevelDataset`.
Functions with `InputDatasets` retain the existing behaviour of transforming
the corresponding levels of those datasets.

The configuration resolves the COG directory relative to itself and passes
the path and tile size through `InputParameters`. The function calls
`open_ml_dataset_from_cogs`, extracts timestamps from filenames, and returns
a `ConcatenatedMultiLevelDataset` with 12 time chunks and four spatial levels.
The server sets its dataset identifier to `synthetic_cogs` and owns its
lifetime.

The variable is named `data`. Use the viewer time slider to switch between
months and zoom to exercise the native overviews. The global colour range
is 0 to 112046, covering all months. Pixel values are
`month_index * 10000 + row + column`; native overviews use average resampling.
The data are synthetic and have no observational meaning.

Opening levels reads metadata for all files; computing a single-date tile
reads pixels from that date's COG. The performance experiment is separate
from serving and runs only when explicitly invoked; see the
[experiment instructions](../../mldataset/README.md).

