# Copyright (c) 2018-2026 by xcube team and contributors
# Permissions are hereby granted under the terms of the MIT License:
# https://opensource.org/licenses/MIT.

import operator
from collections.abc import Sequence
from contextlib import ExitStack, suppress
from typing import Any, Optional

import numpy as np
import pandas as pd
import xarray as xr

from xcube.core.gridmapping import GridMapping

from .abc import MultiLevelDataset
from .lazy import LazyMultiLevelDataset


class ConcatenatedMultiLevelDataset(LazyMultiLevelDataset):
    """Concatenate single-timestep pyramids in chronological order.

    Corresponding levels must have identical grids and variable schemas.
    Levels are constructed lazily, opening metadata for every child, while
    Dask-backed pixel data remain lazy. Native child overviews are preserved.
    Spatial variables acquire a singleton time dimension if necessary;
    non-spatial variables and coordinates without a time dimension must be
    equal across children. Global attributes come from the earliest child.

    This object owns its children after successful construction. Call
    :meth:`close` to release them, including children whose levels have not
    been requested. A failed level construction also closes all children.

    Args:
        ml_datasets: One or more single-timestep multi-level datasets.
        timestamps: Optional time values, one per child in input order.
            These replace source time values. If omitted, each child must
            supply a scalar or singleton coordinate named by *time_dim*.
            Time values must be non-null, unique, and mutually sortable.
        time_dim: Name of the concatenation dimension. Defaults to "time".
        ds_id: Optional dataset identifier.
    """

    def __init__(
        self,
        ml_datasets: Sequence[MultiLevelDataset],
        timestamps: Optional[Sequence[Any]] = None,
        time_dim: str = "time",
        ds_id: Optional[str] = None,
    ):
        children = tuple(ml_datasets)
        if not children:
            raise ValueError("ml_datasets must have at least one element")
        if not all(isinstance(child, MultiLevelDataset) for child in children):
            raise TypeError("ml_datasets must contain MultiLevelDataset instances")
        if not isinstance(time_dim, str) or not time_dim:
            raise ValueError("time_dim must be a non-empty string")
        super().__init__(ds_id=ds_id)
        self._ml_datasets = children
        self._time_dim = time_dim
        self._time_index = None
        self._order = None
        self._closed = False
        if timestamps is not None:
            if len(timestamps) != len(children):
                raise ValueError("timestamps must have one value per child")
            self._set_timestamps(timestamps)

    def _set_timestamps(self, timestamps):
        index = xr.IndexVariable(self._time_dim, timestamps).to_index()
        if np.any(pd.isna(index)):
            raise ValueError("timestamps must not contain missing values")
        if not index.is_unique:
            raise ValueError("timestamps must be unique")
        try:
            order = index.argsort()
        except TypeError as e:
            raise ValueError("timestamps must be mutually sortable") from e
        self._time_index = index
        self._order = order

    def _get_num_levels_lazily(self) -> int:
        counts = [child.num_levels for child in self._ml_datasets]
        if counts[0] < 1 or any(count != counts[0] for count in counts):
            raise ValueError(
                f"children must have the same positive level count: {counts}"
            )
        return counts[0]

    def _get_grid_mapping_lazily(self) -> GridMapping:
        reference = self._ml_datasets[0].grid_mapping
        for child in self._ml_datasets[1:]:
            other = child.grid_mapping
            if (
                other.xy_dim_names != reference.xy_dim_names
                or other.xy_var_names != reference.xy_var_names
                or not reference.is_close(other)
            ):
                raise ValueError("children must have matching spatial grids and CRS")
        return reference

    def get_dataset(self, index: int) -> xr.Dataset:
        with self.lock:
            if self._closed:
                raise RuntimeError("multi-level dataset is closed")
            index = operator.index(index)
            try:
                num_levels = self.num_levels
            except Exception:
                with suppress(Exception):
                    self.close()
                raise
            if index < 0:
                index += num_levels
            if not 0 <= index < num_levels:
                raise IndexError("level index out of range")
            try:
                return super().get_dataset(index)
            except Exception:
                with suppress(Exception):
                    self.close()
                raise

    def _get_dataset_lazily(self, index: int, parameters: dict[str, Any]) -> xr.Dataset:
        grid = self.grid_mapping
        if self._time_index is None:
            timestamps = []
            for child in self._ml_datasets:
                coord = child.get_dataset(0).coords.get(self._time_dim)
                if (
                    coord is None
                    or coord.size != 1
                    or coord.dims not in ((), (self._time_dim,))
                ):
                    raise ValueError("each child must have exactly one timestamp")
                timestamps.append(coord.values.reshape(-1)[0])
            self._set_timestamps(timestamps)

        datasets = []
        for position in self._order:
            child = self._ml_datasets[position]
            ds = child.get_dataset(index)
            if self._time_dim in ds.dims and ds.sizes[self._time_dim] != 1:
                raise ValueError("each child must contain exactly one timestep")
            timestamp = self._time_index[position : position + 1]
            if self._time_dim not in ds.dims:
                ds = ds.drop_vars(self._time_dim, errors="ignore")
            time_attrs = child.get_dataset(0).coords.get(self._time_dim)
            bounds_name = (
                time_attrs.attrs.get("bounds") if time_attrs is not None else None
            )
            ds = ds.assign_coords({self._time_dim: timestamp})
            spatial_bounds = {
                ds[name].attrs.get("bounds")
                for name in grid.xy_var_names
                if name in ds.coords
            }
            for name, var in ds.data_vars.items():
                if (
                    self._time_dim not in var.dims
                    and name not in spatial_bounds
                    and any(dim in var.dims for dim in grid.xy_dim_names)
                ):
                    ds[name] = var.expand_dims({self._time_dim: timestamp})
            if bounds_name in ds and self._time_dim not in ds[bounds_name].dims:
                ds[bounds_name] = ds[bounds_name].expand_dims(
                    {self._time_dim: timestamp}
                )
            if time_attrs is not None:
                ds[self._time_dim].attrs = dict(time_attrs.attrs)
            # Retain one chunk per source timestep, even for in-memory children.
            ds = ds.chunk({self._time_dim: 1})
            if datasets:
                self._validate_schema(datasets[0], ds)
            expected_size = tuple(
                (size + 2**index - 1) // 2**index for size in grid.size
            )
            if tuple(ds.sizes[dim] for dim in grid.xy_dim_names) != expected_size:
                raise ValueError(
                    f"child level {index} has unexpected spatial dimensions"
                )
            datasets.append(ds)

        return xr.concat(
            datasets,
            dim=self._time_dim,
            data_vars="minimal",
            coords="minimal",
            compat="equals",
            join="exact",
            combine_attrs="override",
        )

    @staticmethod
    def _validate_schema(reference: xr.Dataset, other: xr.Dataset):
        if set(reference.variables) != set(other.variables) or set(
            reference.coords
        ) != set(other.coords):
            raise ValueError("children must have matching variables and coordinates")
        for name in reference.variables:
            if (
                reference[name].dims != other[name].dims
                or reference[name].dtype != other[name].dtype
            ):
                raise ValueError(
                    f"children have incompatible schema for variable {name!r}"
                )

    def close(self):
        with self.lock:
            if self._closed:
                return
            self._closed = True
            # ExitStack attempts every close even if one source fails to close.
            with ExitStack() as stack:
                for child in reversed(self._ml_datasets):
                    stack.callback(child.close)
                for ds in self._level_datasets.values():
                    stack.callback(ds.close)
                self._level_datasets.clear()
