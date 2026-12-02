# Copyright (c) 2018-2026 by xcube team and contributors
# Permissions are hereby granted under the terms of the MIT License:
# https://opensource.org/licenses/MIT.

from collections.abc import Callable, Mapping
from contextlib import ExitStack
from typing import Any, Optional

import fsspec

from .concatenated import ConcatenatedMultiLevelDataset


def open_ml_dataset_from_cogs(
    path: str,
    time_from_path: Callable[[str], Any],
    *,
    pattern: str = "*.tif",
    tile_size: tuple[int, int] = (512, 512),
    fs: Optional[fsspec.AbstractFileSystem] = None,
    fs_kwargs: Optional[Mapping[str, Any]] = None,
    ds_id: Optional[str] = None,
) -> ConcatenatedMultiLevelDataset:
    """Open a snapshot of single-timestep COGs in a folder.

    Files must have the same grid, bands, and power-of-two overview pyramid.
    Pixel data are Dask-backed and read only when requested. Constructing a
    level opens metadata for every file; this is not a deferred file opener.
    Call ``close()`` on the result to release all source datasets.
    Raster bands are exposed in the ``data`` variable, with a ``band``
    dimension for multiband files.

    Args:
        path: Folder path or URL, interpreted relative to *fs* if supplied.
        time_from_path: Extract a timestamp from a filesystem-native path.
            Return mutually sortable values, e.g. ``numpy.datetime64``.
        pattern: Glob pattern relative to the folder. Defaults to "*.tif".
        tile_size: Dask chunk size in x and y, in pixels at each level.
        fs: Optional filesystem; otherwise inferred from *path*.
        fs_kwargs: Options used when inferring the filesystem.
        ds_id: Optional identifier, defaulting to *path*.
    """
    # Import here because filesystem accessors themselves import mldataset.
    from xcube.core.store.fs.impl.rasterio import RasterioMultiLevelDataset

    ds_id = ds_id if ds_id is not None else path
    if fs is None:
        fs, path = fsspec.core.url_to_fs(path, **dict(fs_kwargs or {}))
    files = sorted(p for p in fs.glob(f"{path.rstrip('/')}/{pattern}") if fs.isfile(p))
    if not files:
        raise ValueError(f"no COG files found in {path!r} matching {pattern!r}")
    timestamps = [time_from_path(file_path) for file_path in files]
    with ExitStack() as stack:
        children = []
        for file_path in files:
            child = RasterioMultiLevelDataset(
                fs, None, file_path, tile_size=tile_size, band_as_variable=False
            )
            stack.callback(child.close)
            children.append(child)
        result = ConcatenatedMultiLevelDataset(
            children, timestamps=timestamps, ds_id=ds_id
        )
        stack.pop_all()
        return result
