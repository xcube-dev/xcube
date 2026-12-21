from unittest.mock import patch

import pytest
import xarray as xr

from xcube.core.store import new_data_store


@pytest.mark.parametrize("protocol", ["http", "https"])
@pytest.mark.parametrize("full_root", [False, True])
def test_http_store_uses_selected_protocol(protocol, full_root):
    root = "example.org/data"
    if full_root:
        root = f"{protocol}://{root}"
    store = new_data_store(protocol, root=root)
    assert store.protocol == protocol
    url = f"{protocol}://example.org/data/sample.tif"
    with patch.object(store.fs, "exists", return_value=True) as exists:
        assert store.has_data("sample.tif")
    exists.assert_called_once_with(url)
    with patch(
        "xcube.core.store.fs.impl.rasterio.RasterIoAccessor.open_dataset",
        return_value=xr.Dataset(),
    ) as open_dataset:
        store.open_data("sample.tif", opener_id=f"dataset:geotiff:{protocol}")
    assert open_dataset.call_args.args[0] == url
    with patch("xcube.core.store.fs.impl.rasterio.RasterIoAccessor"):
        dataset = store.open_data(
            "sample.tif", opener_id=f"mldataset:geotiff:{protocol}"
        )
        assert dataset._get_file_url() == url


@pytest.mark.parametrize("protocol", ["http", "https"])
def test_http_netcdf_uses_selected_protocol(protocol):
    store = new_data_store(protocol, root="example.org/data")
    with patch("xcube.core.store.fs.impl.dataset.xr.open_dataset") as open_dataset:
        store.open_data("sample.nc")
    assert open_dataset.call_args.args[0] == (
        f"{protocol}://example.org/data/sample.nc#mode=bytes"
    )


@pytest.mark.parametrize("protocol", ["http", "https"])
def test_http_zarr_uses_full_url(protocol):
    store = new_data_store(protocol, root="example.org/data")
    with (
        patch.object(store.fs, "exists", return_value=False) as exists,
        patch.object(store.fs, "get_mapper") as mapper,
        patch("xcube.core.store.fs.impl.dataset.xr.open_zarr") as open_zarr,
    ):
        mapper.return_value = {}
        open_zarr.return_value = xr.Dataset()
        store.open_data("sample.zarr")
    url = f"{protocol}://example.org/data/sample.zarr"
    exists.assert_called_once_with(f"{url}/.zmetadata")
    mapper.assert_called_once_with(url)
