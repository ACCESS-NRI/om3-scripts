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


def test_periodic_mean_depth_seam():
    field = np.array([[10.0, 20.0, 30.0, 50.0], [14.0, 24.0, 34.0, 54.0]])
    lon = np.array([-540.0, -180.0, 180.0, 540.0, 0.0])
    lat = np.zeros_like(lon)

    wrapped = woa.bilinear_interp(
        field, -135.0, -45.0, 90.0, lon, lat, periodic_lon=True
    )
    ordinary = woa.bilinear_interp(field, -135.0, -45.0, 90.0, lon, lat)

    np.testing.assert_array_equal(wrapped, [32.0, 32.0, 32.0, 32.0, 27.0])
    np.testing.assert_array_equal(ordinary, [np.nan, np.nan, np.nan, np.nan, 27.0])

    field[0, 0] = np.nan
    wrapped = woa.bilinear_interp(
        field, -135.0, -45.0, 90.0, lon, lat, periodic_lon=True
    )
    np.testing.assert_array_equal(wrapped, [np.nan, np.nan, np.nan, np.nan, 27.0])


def test_synbath_sampling_at_southern_edge():
    lon = np.arange(-179.5, 180.0)
    lat = np.arange(-89.5, -79.5)
    field = -(200.0 + 2.0 * (lat[:, None] + 90.0) + 0.1 * lon[None, :])
    topo = xr.DataArray(field, dims=("lat", "lon"))

    sample_lon, sample_lat, depth = woa.sample_synbath_polar_depth(
        0.0,
        -88.75,
        1.0,
        woa.PolarWeights.build(3, 8),
        1.0,
        1.0,
        topo,
        lon[0] - 360.0,
        lat[0],
        1.0,
        lon.size,
    )
    expected = np.where(
        sample_lat >= lat[0],
        -(200.0 + 2.0 * (sample_lat + 90.0) + 0.1 * sample_lon),
        np.nan,
    )
    np.testing.assert_allclose(depth, expected, atol=1e-12, rtol=0.0)


def test_synbath_sampling_beyond_three_longitude_copies():
    lon = np.arange(-179.5, 180.0)
    lat = np.arange(-10.0, 11.0)
    column = -350.0 + 60.0 * np.sin(np.deg2rad(lon))
    topo = xr.DataArray(np.tile(column, (lat.size, 1)), dims=("lat", "lon"))

    sample_lon, _, depth = woa.sample_synbath_polar_depth(
        0.0,
        0.0,
        1.0,
        woa.PolarWeights.build(3, 12),
        800.0,
        1.0,
        topo,
        lon[0] - 360.0,
        lat[0],
        1.0,
        lon.size,
    )
    assert sample_lon.min() == -800.0 and sample_lon.max() == 800.0
    expected = np.interp(sample_lon.ravel(), lon, column, period=360.0)
    np.testing.assert_allclose(depth.ravel(), expected, atol=1e-12, rtol=0.0)
