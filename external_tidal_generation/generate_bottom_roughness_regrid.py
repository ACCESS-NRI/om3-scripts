#!/usr/bin/env python3
# Copyright 2026 ACCESS-NRI and contributors.
# SPDX-License-Identifier: Apache-2.0

# =========================================================================================
# Bottom roughness regridding for internal-tide generation (h^2)
#
# This script regrids a precomputed bottom-roughness field (h^2), generated on the
# regular WOA lat-lon grid onto a MOM6 model grid using xesmf.
#
# It is intended to be run after `generate_bottom_roughness_intermediate_woa.py`,
# which computes the WOA-based intermediates.
#
# The regridding step is separated into this standalone script to avoid known issues
# when combining xesmf regridding with MPI-based workflows in the analysis environment.
# https://github.com/ACCESS-NRI/ACCESS-Analysis-Conda/issues/207
#
# Usage:
#   python3 generate_bottom_roughness_regrid.py \
#       --topog_file /path/to/model_topog.nc \
#       --hgrid_file /path/to/hgrid.nc \
#       --woa_intermediate_file /path/to/woa_intermediates.nc \
#       --method conservative_normed \
#       --periodic_regrid \
#       --periodic_lon_laplace \
#       --output_file /path/to/bottom_roughness.nc
#
# Contact:
#    - Minghang Li <Minghang.Li1@anu.edu.au>
#
# Dependencies:
#   - xesmf
#   - xarray
#   - numpy
#   - scipy
#
# Modules:
#   module use /g/data/xp65/public/modules
#   module load conda/analysis3-25.05
#   module load openmpi/4.1.7
#   module load git
# =========================================================================================
import argparse
from pathlib import Path
import sys
import os
import numpy as np
import xarray as xr
import xesmf as xe

import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

path_root = Path(__file__).parents[1]
sys.path.append(str(path_root))
from scripts_common import get_provenance_metadata
from mesh_generation.generate_mesh import mom6_mask_detection


def fill_missing_data_laplace(
    field: np.ndarray, mask: np.ndarray, periodic_lon_laplace: bool = True
) -> np.ndarray:
    """
    Fill NaNs by solving a discrete Laplace problem over the wet domain.
    Missing components with no finite boundary values remain NaN.

    This is adapted from:
    https://github.com/ACCESS-NRI/om3-scripts/blob/53c807d/chlorophyll/chl_climatology_and_fill.py,

    which itself was originally derived from:
    https://github.com/adcroft/interp_and_fill/blob/6d8fc06/Interpolate%20and%20fill%20SeaWIFS.ipynb

    This implementation otherwise assumes a regular lat/lon grid (WOA),
    hence tripolar topology is intentionally not handled here.

    Periodic boundary conditions are supported in longitude only (global configuration).

    For regional configurations, set periodic_lon_laplace=False is not implemented yet.
    """
    nj, ni = field.shape
    work = np.where(mask > 0, field, np.nan)
    missing_mask = np.isnan(field) & (mask > 0)
    if not np.any(missing_mask):
        return work
    missing_j, missing_i = np.where(missing_mask)
    n_missing = missing_j.size
    ind = np.full((nj, ni), -1, dtype=np.int64)
    ind[missing_j, missing_i] = np.arange(n_missing)

    # Sparse matrix
    A = sp.lil_matrix((n_missing, n_missing))
    b = np.zeros(n_missing)
    ld = np.zeros(n_missing)
    touches_data = np.zeros(n_missing, dtype=bool)

    def _process_neighbour(n: int, jn: int, in_: int) -> None:
        """Process neighbour at (jn, in_) for row n."""
        if mask[jn, in_] <= 0:
            return

        ld[n] -= 1
        idx = ind[jn, in_]

        if idx >= 0:
            A[n, idx] += 1
        else:
            boundary_value = work[jn, in_]
            b[n] -= boundary_value
            touches_data[n] |= np.isfinite(boundary_value)

    for n in range(n_missing):
        j = missing_j[n]
        i = missing_i[n]

        if periodic_lon_laplace:
            im1 = (i - 1) % ni  # west
            ip1 = (i + 1) % ni  # east
            _process_neighbour(n, j, im1)
            _process_neighbour(n, j, ip1)
        else:
            # TODO handle non-periodic case if needed
            raise NotImplementedError(
                "Non-periodic longitude is not implemented yet. "
                "Set periodic_lon_laplace=True for global grids."
            )

        if j > 0:
            _process_neighbour(n, j - 1, i)  # south
        if j < nj - 1:
            _process_neighbour(n, j + 1, i)  # north

    # Keep the original stabiliser: anchored components then match the
    # previous solver bitwise. Without it they differ by ~1e-12 relative.
    stabilizer = 1e-14
    A[np.arange(n_missing), np.arange(n_missing)] = ld - stabilizer
    A = A.tocsr()

    # The missing-to-missing entries form the connectivity graph. Only
    # components with known boundary values have a unique solution.
    _, labels = connected_components(A, directed=False)
    supported = np.isin(labels, labels[touches_data])
    if np.any(supported):
        x = spla.spsolve(A[supported][:, supported], b[supported])
        work[missing_j[supported], missing_i[supported]] = x
    return work


def compute_needed_woa_source_cells(
    regridder, mom6_mask, source_shape, *, require_coverage=True
):
    """
    Return a boolean mask on the woa grid (source grid).

    When True -> the source woa cell contributes via regridding weights,
    when False -> the source woa cell does not contribute to any wet MOM6 cell.

    Set require_coverage=False when only the finite, nonzero footprint is needed.
    """
    # W (n_target, n_source) sparse matrix mapping source to target cells
    # target_flat = W source_flat
    W = regridder.weights.data.tocsr()

    wet_target = np.flatnonzero(np.asarray(mom6_mask).ravel() > 0)
    W_wet = W[wet_target].copy()
    if not require_coverage:
        W_wet.data[~np.isfinite(W_wet.data)] = 0.0
    W_wet.eliminate_zeros()

    if require_coverage:
        n_unmapped = np.count_nonzero(np.diff(W_wet.indptr) == 0)
        if n_unmapped:
            raise ValueError(f"{n_unmapped} wet MOM6 cells have no regridding weights.")

        if not np.all(np.isfinite(W_wet.data)):
            raise ValueError("Invalid regridding weights over wet MOM6 cells.")

    needed_mask = np.zeros(np.prod(source_shape), dtype=bool)
    needed_mask[W_wet.indices] = True

    return needed_mask.reshape(source_shape)


def src_1d_corners(coord: xr.DataArray, name: str) -> xr.DataArray:
    c = coord.values
    mid = 0.5 * (c[1:] + c[:-1])
    b = np.empty(c.size + 1)
    b[1:-1] = mid
    b[0] = c[0] - (mid[0] - c[0])
    b[-1] = c[-1] + (c[-1] - mid[-1])

    return xr.DataArray(b, dims=(f"{name}_b",), name=f"{name}_b")


def build_source_ds(
    depth_var: xr.DataArray, lon: xr.DataArray, lat: xr.DataArray
) -> xr.Dataset:
    """
    Build xesmf source dataset from depth_var with lon/lat coords.
    """
    lon_b_1d = src_1d_corners(lon, "lon")
    lat_b_1d = src_1d_corners(lat, "lat")
    lat_b2d, lon_b2d = xr.broadcast(lat_b_1d, lon_b_1d)

    source_ds = xr.Dataset(
        coords={
            "lon": lon,
            "lat": lat,
            "lon_b": (("lat_b", "lon_b"), lon_b2d.values),
            "lat_b": (("lat_b", "lon_b"), lat_b2d.values),
        },
    )
    return source_ds


def build_target_ds(
    mask: xr.DataArray,
    hgrid_x: xr.DataArray,
    hgrid_y: xr.DataArray,
    hgrid_xc: xr.DataArray,
    hgrid_yc: xr.DataArray,
) -> xr.Dataset:
    """
    Build xesmf target dataset from MOM6 hgrid coords and mask.
    """
    target_ds = xr.Dataset(
        data_vars={"mask": (("y", "x"), mask)},
        coords={
            "lon": (("y", "x"), hgrid_x.values),
            "lat": (("y", "x"), hgrid_y.values),
            "lon_b": (("y_b", "x_b"), hgrid_xc.values),
            "lat_b": (("y_b", "x_b"), hgrid_yc.values),
        },
    )
    return target_ds


def regrid_depth_var_to_mom6(
    depth_var: xr.DataArray,
    lambda1: xr.DataArray,
    topog_file: str,
    hgrid_file: str,
    method: str = "conservative_normed",
    periodic_regrid: bool = True,
    periodic_lon_laplace: bool = True,
    omega_rad_s: float | None = None,
) -> xr.Dataset:
    """Regrid WOA depth variance onto MOM6 and apply the tidal latitude limit.

    A known tidal frequency sets the poleward cutoff on MOM6 tracer centres.
    Older intermediates without frequency metadata retain their behaviour.
    """

    source_lon = depth_var["lon"]
    source_lat = depth_var["lat"]

    # Load model topog file then generate ocean mask ranging from [-280, 80]
    topog = xr.open_dataset(topog_file)
    mom6_mask = mom6_mask_detection(topog)

    # model hgrid
    hgrid = xr.open_dataset(hgrid_file)

    # match your slicing exactly
    hgrid_x = hgrid.x[1::2, 1::2]
    hgrid_y = hgrid.y[1::2, 1::2]
    hgrid_xc = hgrid.x[::2, ::2]
    hgrid_yc = hgrid.y[::2, ::2]

    wet = np.asarray(mom6_mask) > 0
    tidal_wet = wet
    if omega_rad_s is not None:
        omega_rad_s = float(omega_rad_s)
        if not np.isfinite(omega_rad_s) or omega_rad_s <= 0:
            raise ValueError("omega_rad_s must be finite and positive.")
        # Use the same sidereal day as in the intermediate generator.
        max_coriolis = 2 * (2 * np.pi / 86164.0905)
        critical_latitude = np.rad2deg(np.arcsin(min(omega_rad_s / max_coriolis, 1.0)))
        tidal_wet = wet & ~(np.abs(hgrid_y.values) > critical_latitude)

    source_ds = build_source_ds(depth_var, lon=source_lon, lat=source_lat)
    target_ds = build_target_ds(mom6_mask, hgrid_x, hgrid_y, hgrid_xc, hgrid_yc)

    regridder_kwargs = dict(
        method=method,
        periodic=periodic_regrid,
    )

    regridder = xe.Regridder(source_ds, target_ds, **regridder_kwargs)

    # Preserve the regridding geometry and only require sources for targets
    # whose h2 will be used. Poleward targets receive a prescribed zero.
    needed_woa_source_cells = compute_needed_woa_source_cells(
        regridder, tidal_wet, depth_var.shape
    )

    # Allow filling in woa or needed cells
    woa_ocean = lambda1.values > 0
    fill_mask = woa_ocean | needed_woa_source_cells
    poleward_wet = wet & ~tidal_wet
    if np.any(poleward_wet):
        # Preserve the fill domain so poleward-only sources can still connect
        # equatorward gaps to their boundary values.
        fill_mask |= compute_needed_woa_source_cells(
            regridder, poleward_wet, depth_var.shape, require_coverage=False
        )

    depth_var_filled_np = fill_missing_data_laplace(
        depth_var.values,
        fill_mask,
        periodic_lon_laplace=periodic_lon_laplace,
    )

    missing_required = needed_woa_source_cells & ~np.isfinite(depth_var_filled_np)
    if np.any(missing_required):
        weights = regridder.weights.data.tocsr()[:, missing_required.ravel()]
        weights.eliminate_zeros()
        affected = tidal_wet.ravel() & (np.diff(weights.indptr) > 0)
        j, i = np.argwhere(missing_required)[0]
        raise ValueError(
            f"{np.count_nonzero(missing_required)} required WOA source cells have no "
            f"finite h2 after Laplace filling ({np.count_nonzero(affected)} wet MOM6 "
            f"targets affected). First missing source "
            f"lon={source_lon.values[i]:.6f}, lat={source_lat.values[j]:.6f}."
        )

    # A stored zero weight can still multiply its source value. Use a
    # finite placeholder where no target with active tides uses the source.
    depth_var_filled = xr.DataArray(
        np.where(needed_woa_source_cells, depth_var_filled_np, 0.0),
        dims=depth_var.dims,
        coords=depth_var.coords,
        attrs=depth_var.attrs,
    )

    target_ds["h2"] = regridder(depth_var_filled)

    # Check targets whose roughness is used.
    h2 = target_ds["h2"].values

    bad_cells = tidal_wet & (~np.isfinite(h2) | (h2 < 0))
    n_bad = np.count_nonzero(bad_cells)

    if n_bad:
        raise ValueError(
            f"Regridding resulted in {n_bad} invalid h2 values " "in wet MOM6 cells."
        )

    target_ds["h2"] = target_ds["h2"].where(tidal_wet, 0.0)
    if omega_rad_s is not None:
        target_ds.attrs.update(
            omega_rad_s=omega_rad_s, critical_latitude_deg=critical_latitude
        )

    # tidy up vars
    target_ds = target_ds.drop_vars(["lon_b", "lat_b", "mask"])

    tmp_attrs = {
        "lon": {
            "long_name": "Longitude",
            "units": "degrees_east",
        },
        "lat": {
            "long_name": "Latitude",
            "units": "degrees_north",
        },
        "h2": {
            "long_name": "Bottom roughness squared (h^2) for internal tide generation",
            "units": "m^2",
            "regrid_method": method,
        },
    }

    for var, attrs in tmp_attrs.items():
        target_ds[var].attrs.update(attrs)

    return target_ds


def main():
    parser = argparse.ArgumentParser(
        description="Regridding the MOM6 input bottom roughness squared (h^2) field from the WOA grid to the target model grid."
    )
    parser.add_argument(
        "--topog_file",
        type=str,
        required=True,
        help="Path to the model bathymetry file.",
    )
    parser.add_argument(
        "--hgrid_file",
        type=str,
        required=True,
        help="Path to the model hgrid file.",
    )
    parser.add_argument(
        "--woa_intermediate_file",
        type=str,
        default=None,
        help="Intermediate output file including lambda1, mean_depth, depth_var on WOA grid.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="conservative_normed",
        choices=[
            "nearest_s2d",
            "nearest_d2s",
            "bilinear",
            "conservative",
            "conservative_normed",
            "patch",
        ],
        help=(
            "Regridding method to use: "
            "Supported xESMF methods include: conservative, conservative_normed, "
            "bilinear, nearest_s2d, nearest_d2s, and patch. "
            "Default is conservative_normed."
        ),
    )
    parser.add_argument(
        "--periodic_regrid",
        action="store_true",
        help=(
            "Whether to use periodic regridding in x direction (longitude)."
            "Only useful for global grids with non-conservative regridding."
            "Will be forced to False for conservative regridding."
        ),
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="bottom_roughness.nc",
        help="Path to the bottom roughness output file.",
    )
    parser.add_argument(
        "--periodic_lon_laplace",
        action="store_true",
        help="Whether to use periodic longitude when smooth-filling nans on the WOA grid with the laplace solver.",
    )
    args = parser.parse_args()

    ds_woa_intermediate = xr.open_dataset(args.woa_intermediate_file)

    # Regridding to model grid
    print("Regridding depth variance to MOM6 grid...")
    regrid_depth_var = regrid_depth_var_to_mom6(
        depth_var=ds_woa_intermediate["depth_var"],
        lambda1=ds_woa_intermediate["lambda1"],
        periodic_lon_laplace=args.periodic_lon_laplace,
        topog_file=args.topog_file,
        hgrid_file=args.hgrid_file,
        method=args.method,
        periodic_regrid=args.periodic_regrid,
        omega_rad_s=ds_woa_intermediate.attrs.get("omega_rad_s"),
    )
    print("Regridding done!")

    # Add provenance metadata and MD5 hashes for input files.
    input_files = [args.hgrid_file, args.topog_file, args.woa_intermediate_file]
    global_attrs = get_provenance_metadata(
        input_files, output_filename=args.output_file, licence="Public Domain"
    )
    regrid_depth_var.attrs.update(global_attrs)

    output_path = Path(args.output_file)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    # ensure tmp does not exist
    if tmp_path.exists():
        tmp_path.unlink()

    regrid_depth_var.to_netcdf(tmp_path)
    tmp_path.replace(output_path)

    print(f"Output written to {output_path}")


if __name__ == "__main__":
    main()
