# Copyright (c) 2018-2026 by xcube team and contributors
# Permissions are hereby granted under the terms of the MIT License:
# https://opensource.org/licenses/MIT.

"""Dataset factory loaded by the COG time series serve configuration."""

from pathlib import Path

import numpy as np

from xcube.core.mldataset import (
    ConcatenatedMultiLevelDataset,
    open_ml_dataset_from_cogs,
)


def create_dataset(
    cog_dir: str, tile_size: tuple[int, int] = (256, 256)
) -> ConcatenatedMultiLevelDataset:
    """Combine monthly COGs using their native overview pyramids.

    The server resolves *cog_dir* relative to the configuration file and
    takes ownership of the returned MLD, closing it on shutdown or reload.
    """
    return open_ml_dataset_from_cogs(
        cog_dir,
        time_from_path=lambda path: np.datetime64(Path(path).stem, "ns"),
        tile_size=tuple(tile_size),
    )
