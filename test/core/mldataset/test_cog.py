# Copyright (c) 2018-2026 by xcube team and contributors
# Permissions are hereby granted under the terms of the MIT License:
# https://opensource.org/licenses/MIT.

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.shutil import copy as copy_raster
from rasterio.transform import from_origin

from xcube.core.mldataset import open_ml_dataset_from_cogs
from xcube.core.store.fs.impl.rasterio import RasterioMultiLevelDataset


def write_test_cog(path, bands=1, overviews=()):
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            width=32,
            height=32,
            count=bands,
            dtype="uint16",
            crs="EPSG:4326",
            transform=from_origin(0, 32, 1, 1),
        ) as writer:
            for band in range(1, bands + 1):
                writer.write(np.full((32, 32), band * 10, dtype="uint16"), band)
            if overviews:
                writer.build_overviews(overviews, Resampling.average)
        with memory.open() as reader:
            copy_raster(
                reader,
                path,
                driver="COG",
                OVERVIEWS="FORCE_USE_EXISTING" if overviews else "NONE",
            )


class CogTimeSeriesTest(unittest.TestCase):
    def test_closes_native_readers(self):
        with tempfile.TemporaryDirectory() as tmp:
            for date in ["2026-01-01", "2026-02-01"]:
                write_test_cog(Path(tmp) / f"{date}.tif", overviews=[2, 4, 8])
            readers = []
            original_open = rasterio.open

            def track_reader(*args, **kwargs):
                reader = original_open(*args, **kwargs)
                readers.append(reader)
                return reader

            with patch.object(rasterio, "open", track_reader):
                ml = open_ml_dataset_from_cogs(
                    tmp,
                    lambda p: np.datetime64(Path(p).stem, "ns"),
                    tile_size=(128, 128),
                )
                try:
                    ml.get_dataset(3).data.isel(time=0).compute()
                    ml.get_dataset(0)
                finally:
                    ml.close()
            self.assertTrue(readers)
            self.assertTrue(all(reader.closed for reader in readers))

    def test_cleanup_when_child_construction_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ["a.tif", "b.tif"]:
                (Path(tmp) / name).touch()
            with (
                patch.object(RasterioMultiLevelDataset, "close") as close,
                patch.object(
                    RasterioMultiLevelDataset,
                    "__init__",
                    side_effect=[None, OSError("failed")],
                ),
            ):
                with self.assertRaisesRegex(OSError, "failed"):
                    open_ml_dataset_from_cogs(tmp, lambda p: Path(p).stem)
                close.assert_called_once()

    def test_empty_folder_and_duplicate_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "no COG files"):
                open_ml_dataset_from_cogs(tmp, lambda p: Path(p).stem)
            for name in ["a.tif", "b.tif"]:
                (Path(tmp) / name).touch()
            with self.assertRaisesRegex(ValueError, "unique"):
                open_ml_dataset_from_cogs(tmp, lambda p: np.datetime64("2026-01-01"))

    def test_multiband_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "2026-01-01.tif"
            write_test_cog(path, bands=2)
            ml = open_ml_dataset_from_cogs(tmp, lambda p: np.datetime64(Path(p).stem))
            try:
                ds = ml.base_dataset
                self.assertEqual(("time", "band", "y", "x"), ds.data.dims)
                np.testing.assert_array_equal(
                    ds.data.isel(time=0, y=0, x=0).compute(), [10, 20]
                )
            finally:
                ml.close()
