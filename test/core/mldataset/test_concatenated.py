# Copyright (c) 2018-2026 by xcube team and contributors
# Permissions are hereby granted under the terms of the MIT License:
# https://opensource.org/licenses/MIT.

import unittest
from unittest.mock import Mock

import dask.array as da
import numpy as np
import xarray as xr
from dask.callbacks import Callback

from xcube.core.mldataset import (
    BaseMultiLevelDataset,
    ConcatenatedMultiLevelDataset,
)


def make_child(value=1, time=None, scalar=False, **kwargs):
    ds = xr.Dataset(
        {
            "v": (("lat", "lon"), da.full((16, 32), value, chunks=(8, 8))),
            "metadata": ((), 42),
        },
        coords={"lat": np.arange(16) + 0.5, "lon": np.arange(32) + 0.5},
        attrs={"source": str(value)},
    )
    if time is not None:
        if scalar:
            ds = ds.assign_coords(time=np.datetime64(time, "ns"))
        else:
            ds["v"] = ds.v.expand_dims(time=[np.datetime64(time, "ns")])
    kwargs.setdefault("num_levels", 3)
    return BaseMultiLevelDataset(ds, **kwargs)


class ConcatenatedMultiLevelDatasetTest(unittest.TestCase):
    def test_sorted_lazy_concatenation_at_every_level(self):
        children = [make_child(3), make_child(1), make_child(2)]
        ml = ConcatenatedMultiLevelDataset(
            children,
            np.array(["2026-03-01", "2026-01-01", "2026-02-01"], "datetime64[ns]"),
        )
        self.addCleanup(ml.close)
        tasks = []
        with Callback(pretask=lambda key, *args: tasks.append(key)):
            self.assertEqual(3, ml.num_levels)
            levels = ml.datasets
        self.assertEqual([], tasks)
        for level, ds in enumerate(levels):
            self.assertEqual((3, 16 // 2**level, 32 // 2**level), ds.v.shape)
            self.assertEqual((1, 1, 1), ds.v.chunks[0])
            np.testing.assert_array_equal(ds.v.isel(lat=0, lon=0).compute(), [1, 2, 3])
            self.assertEqual(42, ds.metadata.item())
            self.assertEqual("1", ds.attrs["source"])
            self.assertIs(ds, ml.get_dataset(level))
        self.assertIs(levels[-1], ml.get_dataset(-1))

    def test_inferred_scalar_and_singleton_times(self):
        ml = ConcatenatedMultiLevelDataset(
            [make_child(2, "2026-02-01", scalar=True), make_child(1, "2026-01-01")]
        )
        self.addCleanup(ml.close)
        ds = ml.get_dataset(1)
        np.testing.assert_array_equal(ds.v.isel(lat=0, lon=0).compute(), [1, 2])
        np.testing.assert_array_equal(
            ds.time, np.array(["2026-01-01", "2026-02-01"], "datetime64[ns]")
        )

    def test_single_child_and_explicit_time_override(self):
        ml = ConcatenatedMultiLevelDataset(
            [make_child(7, "2020-01-01")],
            timestamps=[np.datetime64("2026-01-01", "ns")],
        )
        self.addCleanup(ml.close)
        self.assertEqual(1, ml.base_dataset.sizes["time"])
        self.assertEqual(
            np.datetime64("2026-01-01", "ns"), ml.base_dataset.time.values[0]
        )

    def test_time_bounds_are_concatenated(self):
        children = []
        for date in ["2026-02-01", "2026-01-01"]:
            ds = make_child(1, date).base_dataset
            ds["time_bnds"] = (
                ("time", "bnds"),
                np.array([[date, date]], "datetime64[ns]"),
            )
            ds.time.attrs["bounds"] = "time_bnds"
            children.append(BaseMultiLevelDataset(ds, num_levels=3))
        ml = ConcatenatedMultiLevelDataset(children)
        self.addCleanup(ml.close)
        for ds in ml.datasets:
            self.assertEqual((2, 2), ds.time_bnds.shape)
            self.assertEqual("time_bnds", ds.time.attrs["bounds"])
            np.testing.assert_array_equal(ds.time_bnds[:, 0].compute(), ds.time)

    def test_scalar_time_with_bounds_coordinate(self):
        children = []
        for date in ["2026-01-01", "2026-02-01"]:
            ds = make_child(1, date, scalar=True).base_dataset
            ds = ds.assign_coords(
                time_bnds=("bnds", np.array([date, date], "datetime64[ns]"))
            )
            ds.time.attrs["bounds"] = "time_bnds"
            children.append(BaseMultiLevelDataset(ds, num_levels=3))
        ml = ConcatenatedMultiLevelDataset(children)
        self.addCleanup(ml.close)
        ds = ml.base_dataset
        self.assertIn("time_bnds", ds.coords)
        self.assertEqual(("time", "bnds"), ds.time_bnds.dims)
        np.testing.assert_array_equal(ds.time_bnds[:, 0].compute(), ds.time)

    def test_spatial_bounds_remain_static(self):
        children = []
        for value in [1, 2]:
            ds = make_child(value).base_dataset
            ds["lon_bnds"] = (
                ("lon", "bnds"),
                np.column_stack((ds.lon - 0.5, ds.lon + 0.5)),
            )
            ds.lon.attrs["bounds"] = "lon_bnds"
            children.append(BaseMultiLevelDataset(ds, num_levels=3))
        ml = ConcatenatedMultiLevelDataset(children, [1, 2])
        self.addCleanup(ml.close)
        self.assertEqual(("lon", "bnds"), ml.base_dataset.lon_bnds.dims)

    def test_invalid_constructor_arguments(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            ConcatenatedMultiLevelDataset([])
        with self.assertRaises(TypeError):
            ConcatenatedMultiLevelDataset([xr.Dataset()])
        for times, message in [
            ([], "one value"),
            ([None], "missing"),
            ([1, 1], "unique"),
        ]:
            children = [make_child()] * (2 if len(times) == 2 else 1)
            with self.subTest(times=times), self.assertRaisesRegex(ValueError, message):
                ConcatenatedMultiLevelDataset(children, times)

    def test_rejects_missing_and_multiple_times(self):
        missing = ConcatenatedMultiLevelDataset([make_child()])
        with self.assertRaisesRegex(ValueError, "one timestamp"):
            missing.base_dataset
        ds = make_child().base_dataset.expand_dims(time=[1, 2])
        multiple = ConcatenatedMultiLevelDataset([BaseMultiLevelDataset(ds)], [1])
        with self.assertRaisesRegex(ValueError, "one timestep"):
            multiple.base_dataset

    def test_rejects_different_level_counts_and_grids(self):
        a, b = make_child(), make_child(num_levels=2)
        ml = ConcatenatedMultiLevelDataset([a, b], [1, 2])
        with self.assertRaisesRegex(ValueError, "level count"):
            ml.base_dataset
        a = make_child()
        shifted = a.base_dataset.assign_coords(lon=a.base_dataset.lon + 1)
        ml = ConcatenatedMultiLevelDataset(
            [a, BaseMultiLevelDataset(shifted, num_levels=3)], [1, 2]
        )
        with self.assertRaisesRegex(ValueError, "spatial grids"):
            ml.base_dataset

    def test_rejects_variable_schema_and_static_value_changes(self):
        for change, message in [
            (lambda ds: ds.rename(v="other"), "matching variables"),
            (lambda ds: ds.assign(v=ds.v.astype("float32")), "incompatible schema"),
            (lambda ds: ds.assign(metadata=43), "conflicting values"),
        ]:
            with self.subTest(message=message):
                a = make_child()
                b = BaseMultiLevelDataset(
                    change(make_child().base_dataset), num_levels=3
                )
                ml = ConcatenatedMultiLevelDataset([a, b], [1, 2])
                with self.assertRaisesRegex(ValueError, message):
                    ml.base_dataset

    def test_closes_all_children_on_failure_and_close_is_idempotent(self):
        children = [make_child(), make_child()]
        for child in children:
            child.close = Mock(wraps=child.close)
        ml = ConcatenatedMultiLevelDataset(children)
        with self.assertRaises(ValueError):
            ml.base_dataset
        ml.close()
        for child in children:
            child.close.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            ml.base_dataset

    def test_close_attempts_remaining_children_after_error(self):
        children = [make_child(), make_child()]
        children[0].close = Mock(side_effect=OSError("close failed"))
        children[1].close = Mock()
        ml = ConcatenatedMultiLevelDataset(children, [1, 2])
        with self.assertRaisesRegex(OSError, "close failed"):
            ml.close()
        children[1].close.assert_called_once()
        ml.close()

    def test_invalid_level_does_not_close_collection(self):
        ml = ConcatenatedMultiLevelDataset([make_child()], [1])
        self.addCleanup(ml.close)
        for index in [3, -4]:
            with self.assertRaises(IndexError):
                ml.get_dataset(index)
        self.assertEqual(1, ml.base_dataset.sizes["time"])
