# Copyright 2026 ACCESS-NRI and contributors. See the top-level COPYRIGHT file for details.
# SPDX-License-Identifier: Apache-2.0

# =========================================================================================
# Generate a spreading pattern to spread iceberge runoff fluxes, based on regridding
# the Mankoff 2025 spreading climatology dataset and moving any results on land to the nearest ocean cell.
# A fraction of the Greenland pattern is kept at the coast, to represent icebergs which melt within fjords.
#
# To run:
#   python generate_rofi_pattern.py --mesh-filename=<path-to-ocean-ESMF-mesh>
# --nx=<number-of-cells-in-x> --ny=<number-of-cells-in-y>
# --output-filename=<path-to-output-file> [--gl-coastal-fraction=0.5]
#
# The ocean mesh provides the cell centres, land/sea mask and cell areas, so they are
# consistent with CMEPS.
#
# The run command and full github url of the current version of this script is added to the
# metadata of the generated weights file. This is to uniquely identify the script and inputs used
# to generate the mesh file. To produce weights files for sharing, ensure you are using a version
# of this script which is committed and pushed to github. For mesh files intended for released
# configurations, use the latest version checked in to the main branch of the github repository.
#
# Contact:
#   Anton Steketee <anton.steketee@anu.edu.au>
#
# Dependencies:
#   esmpy, xesmf, xarray and sklearn
# =========================================================================================


import argparse
import os
import sys
from copy import copy
from sklearn.neighbors import BallTree
from scipy.ndimage import uniform_filter
import xesmf as xe
import xarray as xr
import esmpy
import numpy as np

from pathlib import Path

path_root = Path(__file__).parents[1]
sys.path.append(str(path_root))

from regrid_common import mesh_area
from scripts_common import get_provenance_metadata

# in a climatology, with 365 day calendar, whats the day of the middle of each month
DAY_IN_MONTH = [15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258, 288.5, 319, 349.5]

# source data to regrid
AQ_MELT_PATTERN = "/g/data/av17/access-nri/OM3/Mankoff_2025_V11/AQ_iceberg_melt.nc"
GL_MELT_PATTERN = "/g/data/av17/access-nri/OM3/Mankoff_2025_V11/GL_iceberg_melt.nc"

# The JRA data is used for the part of the Greenland pattern kept at the coast
COASTAL_MELT = "/g/data/vk83/configurations/inputs/JRA-55/RYF/v1-6/2026.04.15/RYF.licalvf.1990_1991.nc"
COASTAL_MELT_MESH = "/g/data/vk83/configurations/inputs/access-om3/share/meshes/share/2026.01.21/JRA55do-drof-ESMFmesh.nc"

# attributes to copy from source data
ATTRS = [
    "title",
    "history",
    "original_data_source",
]


def open_mesh(mesh_filename):
    """Open an ESMF mesh file, and add the cell areas (as calculated by ESMF/CMEPS)"""

    mesh = xr.open_dataset(mesh_filename)
    mesh["area"] = ("elementCount", mesh_area(mesh_filename))

    return mesh


def conservative_regrid(src_mesh_filename, dst_mesh_filename, flux):
    """
    Conservatively regrid a flux from the source mesh to the destination mesh, ignoring any masks.
    """

    # meshes are read without their masks
    src_field = esmpy.Field(
        esmpy.Mesh(filename=src_mesh_filename, filetype=esmpy.FileFormat.ESMFMESH),
        meshloc=esmpy.MeshLoc.ELEMENT,
    )
    dst_field = esmpy.Field(
        esmpy.Mesh(filename=dst_mesh_filename, filetype=esmpy.FileFormat.ESMFMESH),
        meshloc=esmpy.MeshLoc.ELEMENT,
    )

    regrid = esmpy.Regrid(
        src_field,
        dst_field,
        regrid_method=esmpy.RegridMethod.CONSERVE,
        norm_type=esmpy.NormType.DSTAREA,
        unmapped_action=esmpy.UnmappedAction.IGNORE,
    )

    out = []
    for month in flux.transpose("time", "elementCount"):
        src_field.data[...] = month.values
        dst_field.data[...] = 0
        regrid(src_field, dst_field)
        out.append(dst_field.data.copy())

    return xr.DataArray(np.stack(out), dims=["time", "elementCount"])


def move_runoff_on_land(ocn_mesh, flux):
    """
    For a flux on the ocean mesh, move any data which is on
    land into the ocean, using a nearest neighbour algorithm
    """

    # source cells are land cells with runoff (in any month), target cells are ocean cells only
    # Haversine distances expect lat first, lon second, so index coordDim backwards
    cells_rad = np.deg2rad(ocn_mesh.centerCoords.isel(coordDim=[1, 0]))
    # find land cells with runoff
    land_runoff_i = ocn_mesh.elementCount.where(
        (ocn_mesh.elementMask == 0) & (flux != 0).any("time"), other=0, drop=True
    )
    ocean_i = ocn_mesh.elementCount.where(ocn_mesh.elementMask == 1, other=0, drop=True)
    source_cells_rad = cells_rad.isel(elementCount=land_runoff_i)
    target_cells_rad = cells_rad.isel(elementCount=ocean_i)

    # create a BallTree (nearest neighbour) and query for all source cells
    mask_tree = BallTree(target_cells_rad, metric="haversine")
    ii = mask_tree.query(source_cells_rad, return_distance=False)
    # ii is index in target_cells, convert to mesh index
    new_index = ocean_i.values[ii[:, 0]]

    # adjustment for fraction of old_area/new_area, use esmf mesh areas for consistency with CMEPS
    area_1d = ocn_mesh.area.values
    area_frac = area_1d[land_runoff_i] / area_1d[new_index]

    # move to nearest neighbour where needed
    weights = flux.transpose("time", "elementCount").values
    weights_adj = copy(weights)
    for k, (i, new_i) in enumerate(zip(land_runoff_i.values, new_index)):
        weights_adj[:, i] = 0
        weights_adj[:, new_i] += weights[:, i] * area_frac[k]

    return xr.DataArray(weights_adj, dims=["time", "elementCount"])


def add_coastal_component(ocn_mesh, spread, coastal, fraction):
    """
    blend a 12 month iceberg melt pattern with a 12 month coastal pattern
    fraction is the fraction of the coastal pattern to keep at the coast, and the rest is spread with the iceberg melt.
    """

    if not 0 <= fraction <= 1:
        raise ValueError(f"coastal fraction must be between 0 and 1, got {fraction}")

    spread_total = (spread * ocn_mesh.area).sum("elementCount")
    coastal_norm = coastal / (coastal * ocn_mesh.area).sum("elementCount")

    return (1 - fraction) * spread + fraction * spread_total * coastal_norm


def regrid_melt_pattern(melt_pattern, ocn_mesh):
    """
    Combine the Mankoff melt pattern for all regions, smooth it, and regrid it onto the
    cell centres of ocn_mesh. Returns the regridded pattern (time, elementCount) and the
    source dataset attributes.
    """

    forcing_src = xr.open_dataset(melt_pattern)
    attrs = forcing_src.attrs

    # combine forcing for all regions
    melt = forcing_src.melt.sum("region").rename(longitude="lon", latitude="lat")

    # apply a spatial smoothing
    melt = xr.apply_ufunc(
        uniform_filter,
        melt,
        kwargs={
            "size": (1, 3, 3),
            "mode": ("nearest", "nearest", "wrap"),
        },  # time, y, x
    ).clip(min=0)

    # Regrid to the mesh cell centres using bilinear interpolation with nearest
    # neighbour extrapolation
    # NOTE: This will not conserve global quantities
    locstream = xr.Dataset(
        coords={
            "lon": ("elementCount", ocn_mesh.centerCoords[:, 0].values),
            "lat": ("elementCount", ocn_mesh.centerCoords[:, 1].values),
        }
    )
    regridder = xe.Regridder(
        melt.to_dataset(),
        locstream,
        method="bilinear",
        extrap_method="nearest_s2d",
        periodic=True,
        locstream_out=True,
    )
    melt_regrid = regridder(melt).drop_vars(["lon", "lat"], errors="ignore")
    melt_regrid = melt_regrid.rename({melt_regrid.dims[-1]: "elementCount"})

    return melt_regrid, attrs


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Interpolate Mankoff 2025 climatology of iceberg spreading onto the cells "
            "of an ocean ESMF mesh. For use in CMEPS."
        )
    )
    parser.add_argument(
        "--mesh-filename",
        type=str,
        required=True,
        help="Path to the ocean ESMF mesh file, with a land/sea elementMask.",
    )
    parser.add_argument(
        "--nx",
        type=int,
        required=True,
        help="Number of cells in the x direction of the ocean grid.",
    )
    parser.add_argument(
        "--ny",
        type=int,
        required=True,
        help="Number of cells in the y direction of the ocean grid.",
    )
    parser.add_argument(
        "--output-filename",
        type=str,
        required=True,
        help="The path to the file to be outputted.",
    )
    parser.add_argument(
        "--gl-coastal-fraction",
        type=float,
        default=0.5,
        help=(
            "Fraction of the Greenland pattern to keep at the coast, at the locations "
            "in the JRA55-do licalvf forcing. The rest is spread with the iceberg melt climatology. "
            "Default 0.5. Set to 0 to spread all of the Greenland pattern."
        ),
    )

    args = parser.parse_args()
    mesh_filename = os.path.abspath(args.mesh_filename)
    output_filename = os.path.abspath(args.output_filename)
    gl_coastal_fraction = args.gl_coastal_fraction

    ocn_mesh = open_mesh(mesh_filename)
    if ocn_mesh.sizes["elementCount"] != args.ny * args.nx:
        raise RuntimeError("ny * nx does not equal number of elements in mesh file")

    # regrid each hemsiphere, and stash some metadata for later
    global_attrs = {}
    melt = {}
    for hemi, melt_pattern in [("aq", AQ_MELT_PATTERN), ("gl", GL_MELT_PATTERN)]:
        melt[hemi], attrs = regrid_melt_pattern(melt_pattern, ocn_mesh)
        for k in ATTRS:
            val = attrs.get(k)
            if val is not None:
                if k in global_attrs:
                    global_attrs[k] += f"\n{val}"
                else:
                    global_attrs[k] = val

        global_attrs["Mankoff_doi"] = attrs["DOI"]

    # keep part of the greenland pattern at the coast
    if gl_coastal_fraction > 0:
        # monthly melt along the mesh elementCount, northern hemisphere only
        melt_mesh = xr.open_dataset(COASTAL_MELT_MESH)
        coastal_melt = (
            xr.open_dataset(COASTAL_MELT).licalvf.groupby("time.month").mean()
        )
        coastal_melt = xr.DataArray(
            coastal_melt.values.reshape(12, -1), dims=("time", "elementCount")
        ).fillna(0)
        coastal_melt = coastal_melt.where(melt_mesh.centerCoords[:, 1] > 0, other=0)

        coastal = conservative_regrid(COASTAL_MELT_MESH, mesh_filename, coastal_melt)
        coastal = move_runoff_on_land(ocn_mesh, coastal)
        melt["gl"] = add_coastal_component(
            ocn_mesh, melt["gl"], coastal, gl_coastal_fraction
        )

    # combine two regridding results, and move any runoff on land cells into the ocean
    pattern = move_runoff_on_land(ocn_mesh, melt["aq"] + melt["gl"])

    weights_da = xr.DataArray(
        pattern.values.reshape(12, args.ny, args.nx), dims=["time", "rof_ny", "rof_nx"]
    )
    weights_ds = weights_da.to_dataset(name="pattern_Forr_rofi")

    # Set calendar
    weights_ds["time"] = DAY_IN_MONTH
    weights_ds.time.attrs = {
        "standard_name": "time",
        "calendar": "proleptic_gregorian",
        "units": "days since 0001-01-01 00:00:00",
    }

    # Info about input data used
    input_files = [AQ_MELT_PATTERN, GL_MELT_PATTERN, mesh_filename]
    if gl_coastal_fraction > 0:
        input_files += [COASTAL_MELT, COASTAL_MELT_MESH]

    global_attrs |= {
        "description": "Mankoff 2025 iceberg spreading climatology remapped onto an ACCESS-OM3 grid",
        "gl_coastal_fraction": gl_coastal_fraction,
    }
    global_attrs |= get_provenance_metadata(
        input_files,
        output_filename=output_filename,
        licence="CC BY 4.0",
    )

    weights_ds.attrs = weights_ds.attrs | global_attrs

    # Save output
    var_encoding = dict(zlib=True, complevel=1, _FillValue=-1.0e36)
    for var in weights_ds.data_vars:
        weights_ds[var].encoding |= var_encoding
    # Coordinates should not have _FillValue
    coord_encoding = dict(_FillValue=None)
    for coord in weights_ds.coords:
        weights_ds[coord].encoding |= coord_encoding

    unlimited_dims = "time" if "time" in weights_ds.dims else None
    weights_ds.to_netcdf(output_filename, unlimited_dims=unlimited_dims)


if __name__ == "__main__":

    main()
