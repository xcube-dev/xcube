# Copyright (c) 2018-2026 by xcube team and contributors
# Permissions are hereby granted under the terms of the MIT License:
# https://opensource.org/licenses/MIT.

import numpy as np
import xarray as xr

from xcube.core.mldataset import (
    BaseMultiLevelDataset,
    IdentityMultiLevelDataset,
    MultiLevelDataset,
)


def compute_dataset(ds, period="1W", incl_stdev=False):
    if incl_stdev:
        resample_obj = ds.resample(time=period)
        ds_mean = resample_obj.mean(dim="time")
        ds_std = resample_obj.std(dim="time").rename(
            name_dict={name: f"{name}_stdev" for name in ds.data_vars}
        )
        ds_merged = xr.merge([ds_mean, ds_std])
        ds_merged.attrs.update(ds.attrs)
        return ds_merged
    else:
        return ds.resample(time=period).mean(dim="time")


def compute_variables(ds, factor_chl, factor_tsm):
    chl_tsm_sum = factor_chl * ds.conc_chl + factor_tsm * ds.conc_tsm
    chl_tsm_sum.attrs.update(
        dict(
            units="-",
            long_name="Weighted sum of CHL nd TSM concentrations",
            description="Nonsense variable, for demo purpose only",
        )
    )

    chl_category = _categorize_chl(ds.conc_chl)
    chl_category.attrs.update(
        dict(
            units="-",
            long_name="Categorized CHL",
            description="0: 0<=CHL<3, 1: 3<=CHL<4, 2: CHL>4 mg/m^3",
        )
    )

    return xr.Dataset(dict(chl_tsm_sum=chl_tsm_sum, chl_category=chl_category))


def _categorize_chl(chl):
    return xr.where(
        chl >= 4.0, 2, xr.where(chl >= 3.0, 1, xr.where(chl >= 0.0, 0, np.nan))
    )


class CopyMultiLevelDataset(IdentityMultiLevelDataset):
    """Example for a custom MultiLevelDataset class."""


def create_standalone_dataset(value=5):
    ds = xr.Dataset(
        {"signal": (("lat", "lon"), np.full((4, 8), value))},
        coords={"lat": np.arange(4) + 0.5, "lon": np.arange(8) + 0.5},
    ).chunk({"lat": 2, "lon": 2})
    return BaseMultiLevelDataset(ds, num_levels=2)


def create_invalid_standalone_dataset():
    return xr.Dataset()


def broken_ml_dataset_factory_1():
    """Example for a custom, broken MultiLevelDataset class."""
    return None


def broken_ml_dataset_factory_2(ml_dataset: MultiLevelDataset):
    """Example for a custom, broken MultiLevelDataset class."""
    return xr.Dataset()


def simulate_multidimensional_dataset(ds, variables, depths, factor):
    dim_name = "depth"

    depth_coord = xr.DataArray(depths, dims=(dim_name,), coords={dim_name: depths})
    depth_factors = xr.DataArray(
        [factor**i for i in range(len(depths))],
        dims=(dim_name,),
        coords={dim_name: depths},
    )

    data_vars = {}

    for name in variables:
        data = ds[name]

        if dim_name in data.dims:
            data_vars[name] = data
            continue

        data_expanded = data.expand_dims({dim_name: depths})
        data_scaled = data_expanded * depth_factors

        data_scaled.attrs.update(data.attrs)
        data_vars[name] = data_scaled

    return xr.Dataset(data_vars, coords={dim_name: depth_coord})
