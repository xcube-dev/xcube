# Copyright (c) 2018-2026 by xcube team and contributors
# Permissions are hereby granted under the terms of the MIT License:
# https://opensource.org/licenses/MIT.

"""Create 12 COGs and measure native-overview time concatenation.

Run from the repository root:
    pixi run python examples/mldataset/cog_timeseries.py
"""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rasterio
from dask.callbacks import Callback
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.shutil import copy as copy_raster
from rasterio.transform import from_origin
from rioxarray._io import RasterioArrayWrapper

from xcube.core.mldataset import open_ml_dataset_from_cogs


def create_cogs(folder: Path, size: int = 1024):
    """Write monthly COGs with known values and average overviews 2, 4, 8."""
    folder.mkdir(parents=True, exist_ok=True)
    yy, xx = np.indices((size, size), dtype="float32")
    paths = []
    for month in range(1, 13):
        path = folder / f"2026-{month:02}-01.tif"
        if path.exists():
            raise FileExistsError(f"use a fresh output folder: {path}")
        with MemoryFile() as memory:
            with memory.open(
                driver="GTiff",
                width=size,
                height=size,
                count=1,
                dtype="float32",
                crs="EPSG:4326",
                transform=from_origin(-20, 60, 0.01, 0.01),
                tiled=True,
                blockxsize=256,
                blockysize=256,
            ) as source:
                source.write((month - 1) * 10000 + yy + xx, 1)
                source.build_overviews([2, 4, 8], Resampling.average)
                source.update_tags(ns="rio_overview", resampling="average")
            with memory.open() as source:
                copy_raster(
                    source,
                    path,
                    driver="COG",
                    BLOCKSIZE=256,
                    COMPRESS="DEFLATE",
                    OVERVIEWS="FORCE_USE_EXISTING",
                )
        with rasterio.open(path) as source:
            assert source.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
            assert source.overviews(1) == [2, 4, 8]
        paths.append(path)
    return paths


def run_experiment(output_dir: Path):
    start = perf_counter()
    paths = create_cogs(output_dir / "cogs")
    report = {
        "file_count": len(paths),
        "overview_factors": [2, 4, 8],
        "generation_seconds": perf_counter() - start,
        "versions": {
            "rasterio": rasterio.__version__,
            "gdal": rasterio.__gdal_version__,
        },
        "levels": [],
    }
    reads, opens, tasks = [], [], []
    original_getitem = RasterioArrayWrapper._getitem
    original_open = rasterio.open

    def record_read(array, key):
        source = array.manager.acquire()
        _, window, _, _ = array._get_indexer(key)
        reads.append(
            {
                "file": Path(source.name).name,
                "source_shape": [source.height, source.width],
                "window": window,
            }
        )
        return original_getitem(array, key)

    def record_open(*args, **kwargs):
        opens.append(
            {"path": str(args[0]), "overview_level": kwargs.get("overview_level")}
        )
        return original_open(*args, **kwargs)

    # The private rioxarray hook is only an experiment probe. Production
    # reading uses the existing raster MLD without any monkey-patching.
    with (
        patch.object(RasterioArrayWrapper, "_getitem", record_read),
        patch.object(rasterio, "open", record_open),
        Callback(pretask=lambda key, *args: tasks.append(str(key))),
    ):
        start = perf_counter()
        ml = open_ml_dataset_from_cogs(
            str(output_dir / "cogs"),
            time_from_path=lambda path: np.datetime64(Path(path).stem, "ns"),
            tile_size=(256, 256),
        )
        try:
            report["constructor_seconds"] = perf_counter() - start
            report["constructor_file_opens"] = len(opens)
            assert not reads and not tasks
            opens.clear()
            start = perf_counter()
            assert ml.num_levels == 4
            report["level_discovery_seconds"] = perf_counter() - start
            report["level_discovery_file_opens"] = len(opens)
            assert not reads
            for level in range(4):
                reads.clear()
                tasks.clear()
                opens.clear()
                start = perf_counter()
                ds = ml.get_dataset(level)
                construction_seconds = perf_counter() - start
                metadata_opens = len(opens)
                assert not reads
                construction_tasks = len(tasks)
                tasks.clear()
                factor = 2**level
                assert ds.data.shape == (12, 1024 // factor, 1024 // factor)
                assert ds.data.chunks[0] == (1,) * 12
                start = perf_counter()
                tile = (
                    ds.data.sel(time="2026-06-01")
                    .isel(y=slice(12, 76), x=slice(20, 84))
                    .compute(scheduler="synchronous")
                )
                tile_seconds = perf_counter() - start
                yy, xx = np.indices((64, 64))
                np.testing.assert_allclose(
                    tile, 50000 + (yy + 12) * factor + (xx + 20) * factor + factor - 1
                )
                assert {read["file"] for read in reads} == {paths[5].name}
                assert all(
                    read["source_shape"] == [1024 // factor] * 2 for read in reads
                )
                tile_reads = list(reads)
                tile_tasks = len(tasks)
                reads.clear()
                tasks.clear()
                start = perf_counter()
                series = ds.data.isel(y=12, x=20).compute(scheduler="synchronous")
                series_seconds = perf_counter() - start
                np.testing.assert_allclose(
                    series, np.arange(12) * 10000 + 32 * factor + factor - 1
                )
                assert {read["file"] for read in reads} == {path.name for path in paths}
                report["levels"].append(
                    {
                        "level": level,
                        "factor": factor,
                        "shape": list(ds.data.shape),
                        "construction_seconds": construction_seconds,
                        "construction_file_opens": metadata_opens,
                        "construction_pixel_reads": 0,
                        "construction_dask_tasks": construction_tasks,
                        "tile_seconds": tile_seconds,
                        "tile_dask_tasks": tile_tasks,
                        "tile_reads": tile_reads,
                        "timeseries_seconds": series_seconds,
                        "timeseries_dask_tasks": len(tasks),
                        "timeseries_source_files": len(
                            {read["file"] for read in reads}
                        ),
                    }
                )
        finally:
            ml.close()
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved report: {report_path.resolve()}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(".pixi/cog-timeseries-experiment")
    )
    run_experiment(parser.parse_args().output_dir)
