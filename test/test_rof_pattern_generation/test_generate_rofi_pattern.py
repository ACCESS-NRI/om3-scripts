# Copyright 2026 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0.

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

sys.path.append(str(Path(__file__).parents[2]))
sys.path.append(str(Path(__file__).parents[2] / "rof_pattern_generation"))

from generate_rofi_pattern import (
    add_coastal_component,
    conservative_regrid,
    move_runoff_on_land,
    open_mesh,
)
from mesh_generation.generate_mesh import BaseGrid


def regular_mesh(res, path, land=()):
    """
    Write a global regular lat/lon ESMF mesh with resolution res degrees to path, with
    the cells centred on the (lon, lat) points in land masked as land, and open it.
    """
    lon_c = np.arange(res / 2, 360, res)
    lat_c = np.arange(-90 + res / 2, 90, res)
    lon, lat = np.meshgrid(lon_c, lat_c)
    lon, lat = lon.ravel(), lat.ravel()

    h = res / 2
    x_corners = np.stack([lon - h, lon + h, lon + h, lon - h], axis=1)
    y_corners = np.stack([lat - h, lat - h, lat + h, lat + h], axis=1)

    mask = np.ones(lon.size, dtype=np.int8)
    for x, y in land:
        mask[(lon == x) & (lat == y)] = 0

    # the provenance README is written to the working directory, so write the mesh from
    # inside its temporary directory
    grid = BaseGrid(lon, lat, x_corners, y_corners, mask=mask, inputs=[])
    cwd = os.getcwd()
    try:
        os.chdir(path.parent)
        grid.create_mesh(output_filename=str(path)).write(path)
    finally:
        os.chdir(cwd)
    return open_mesh(str(path))


@pytest.fixture(scope="module")
def ocn_mesh(tmp_path_factory):
    """2 degree ocean mesh, with the cell centred on 311E, 71N as land"""
    path = tmp_path_factory.mktemp("mesh") / "ocn_mesh.nc"
    mesh = regular_mesh(2.0, path, land=[(311.0, 71.0)])
    mesh.attrs["filename"] = str(path)
    return mesh


@pytest.fixture(scope="module")
def src_mesh(tmp_path_factory):
    """1 degree source mesh"""
    path = tmp_path_factory.mktemp("mesh") / "src_mesh.nc"
    mesh = regular_mesh(1.0, path)
    mesh.attrs["filename"] = str(path)
    return mesh


def cells(mesh, points):
    lon = mesh.centerCoords[:, 0].values
    lat = mesh.centerCoords[:, 1].values
    return [int(np.flatnonzero((lon == x) & (lat == y))[0]) for x, y in points]


@pytest.fixture(scope="module")
def coastal_melt(src_mesh):
    """
    Monthly melt in three cells of src_mesh. Two are in the land cell of ocn_mesh, and
    one of those only melts in some months.
    """
    melt = np.zeros((12, src_mesh.sizes["elementCount"]))
    i_ocean, i_land1, i_land2 = cells(
        src_mesh, [(300.5, 50.5), (310.5, 70.5), (311.5, 71.5)]
    )
    melt[:, i_ocean] = np.arange(1, 13)
    melt[:, i_land1] = 3 * np.arange(1, 13)
    melt[::2, i_land2] = 2.0
    return xr.DataArray(melt, dims=("time", "elementCount"))


def total(mesh, flux):
    return (flux * mesh.area).sum("elementCount")


def test_conservative_regrid(ocn_mesh, src_mesh, coastal_melt):
    regridded = conservative_regrid(src_mesh.filename, ocn_mesh.filename, coastal_melt)

    np.testing.assert_allclose(
        total(ocn_mesh, regridded), total(src_mesh, coastal_melt), rtol=1e-10
    )
    # each 1 degree source cell is a quarter (by area) of one 2 degree cell, ignoring
    # the mask, so the melt goes to the two cells containing the source cells. ESMF uses
    # great circle cell edges, so a tiny amount also goes to the neighbouring cells.
    i_ocean, i_land = cells(ocn_mesh, [(301.0, 51.0), (311.0, 71.0)])
    in_cells = total(
        ocn_mesh.isel(elementCount=[i_ocean, i_land]),
        regridded.isel(elementCount=[i_ocean, i_land]),
    )
    np.testing.assert_allclose(in_cells, total(ocn_mesh, regridded), rtol=1e-2)


def test_move_runoff_on_land(ocn_mesh):
    """Ocean cells are unchanged, land cells move to the nearest ocean cell"""
    rng = np.random.default_rng(0)
    flux = xr.DataArray(
        rng.random((12, ocn_mesh.sizes["elementCount"])), dims=("time", "elementCount")
    )

    moved = move_runoff_on_land(ocn_mesh, flux)

    np.testing.assert_allclose(total(ocn_mesh, moved), total(ocn_mesh, flux))
    land = (ocn_mesh.elementMask == 0).values
    assert float(np.abs(moved[:, land]).sum()) == 0
    # only the land cell, and the ocean cell it moved to, change
    changed = (np.abs(moved - flux) > 1e-12).any("time").values
    assert changed[land].all()
    assert changed[~land].sum() == 1


def test_coastal_melt_on_ocean(ocn_mesh, src_mesh, coastal_melt):
    """Regridding then moving land cells conserves melt, and leaves nothing on land"""
    coastal = move_runoff_on_land(
        ocn_mesh,
        conservative_regrid(src_mesh.filename, ocn_mesh.filename, coastal_melt),
    )

    np.testing.assert_allclose(
        total(ocn_mesh, coastal), total(src_mesh, coastal_melt), rtol=1e-10
    )
    assert float(coastal.where(ocn_mesh.elementMask == 0).sum()) == 0


@pytest.mark.parametrize("fraction", [0.0, 0.5, 1.0])
def test_add_coastal_component(ocn_mesh, src_mesh, coastal_melt, fraction):
    rng = np.random.default_rng(0)
    spread = xr.DataArray(
        rng.random((12, ocn_mesh.sizes["elementCount"])) * np.arange(1, 13)[:, None],
        dims=("time", "elementCount"),
    )
    coastal = conservative_regrid(src_mesh.filename, ocn_mesh.filename, coastal_melt)

    blended = add_coastal_component(ocn_mesh, spread, coastal, fraction)

    monthly = total(ocn_mesh, spread)
    np.testing.assert_allclose(total(ocn_mesh, blended), monthly)
    # the coastal cells get the fraction of each month's total, plus their share of the spread pattern
    coastal_part = total(ocn_mesh, blended - (1 - fraction) * spread)
    np.testing.assert_allclose(coastal_part, fraction * monthly)
    if fraction == 0:
        np.testing.assert_allclose(blended, spread)


def test_add_coastal_component_bad_fraction(ocn_mesh):
    coastal = xr.zeros_like(ocn_mesh.area).expand_dims(time=12)
    with pytest.raises(ValueError):
        add_coastal_component(ocn_mesh, coastal, coastal, 1.5)
