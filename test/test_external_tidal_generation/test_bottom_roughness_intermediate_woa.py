# Copyright 2026 ACCESS-NRI and contributors.
# SPDX-License-Identifier: Apache-2.0

import gsw
import numpy as np
import xarray as xr

from external_tidal_generation import generate_bottom_roughness_intermediate_woa as woa


def test_woa_buoyancy_frequency():
    coords = {"depth": [0, 100, 1000], "lat": [-45, 30], "lon": [-150, 80]}
    temperature = xr.DataArray(
        np.broadcast_to(np.array([20.0, 10.0, 4.0])[:, None, None], (3, 2, 2)),
        dims=("depth", "lat", "lon"),
        coords=coords,
    )
    salinity = xr.full_like(temperature, 35.0)
    salinity[-1, 0, 0] = np.nan

    result = woa.woa_buoyancy_frequency(salinity, temperature)

    # Compare the vectorised conversion against independent GSW profiles.
    for j, lat in enumerate(coords["lat"]):
        pressure = gsw.p_from_z(-temperature.depth.values, lat)
        for i, lon in enumerate(coords["lon"]):
            sa = gsw.SA_from_SP(salinity[:, j, i].values, pressure, lon, lat)
            ct = gsw.CT_from_t(sa, temperature[:, j, i].values, pressure)
            expected, _ = gsw.Nsquared(sa, ct, pressure, lat)
            np.testing.assert_allclose(result[:, j, i], expected, atol=0, rtol=1e-12)
