# Copyright 2026 ACCESS-NRI and contributors.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse
import xarray as xr

from external_tidal_generation import generate_bottom_roughness_regrid as roughness


@pytest.fixture
def one_wet_target(monkeypatch):
    x, y = np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0])
    datasets = {
        "topog.nc": xr.Dataset({"depth": (("ny", "nx"), [[100.0]])}),
        "hgrid.nc": xr.Dataset({"x": (("nyp", "nxp"), x), "y": (("nyp", "nxp"), y)}),
    }
    monkeypatch.setattr(roughness.xr, "open_dataset", datasets.__getitem__)

    # Keep a stored zero so a NaN in an unused source would contaminate the product.
    matrix = sparse.csr_matrix(([1.0, 0.0], ([0, 0], [0, 7])), shape=(1, 8))
    applied = []

    class Regridder:
        weights = SimpleNamespace(data=matrix)

        def __call__(self, source):
            applied.append(source.values.copy())
            return xr.DataArray(
                (matrix @ source.values.ravel()).reshape(1, 1), dims=("y", "x")
            )

    monkeypatch.setattr(
        roughness.xe, "Regridder", lambda *_args, **_kwargs: Regridder()
    )
    field = xr.DataArray(
        np.full((2, 4), np.nan),
        dims=("lat", "lon"),
        coords={"lat": [-45.0, 45.0], "lon": [-135.0, -45.0, 45.0, 135.0]},
    )
    return field, matrix, applied


def test_regrid_rejects_required_unanchored_source(one_wet_target):
    field, matrix, applied = one_wet_target
    matrix.eliminate_zeros()
    with pytest.raises(
        ValueError, match=r"1 required WOA source cell.*1 wet MOM6 target"
    ):
        roughness.regrid_depth_var_to_mom6(
            field, xr.zeros_like(field), "topog.nc", "hgrid.nc"
        )
    assert applied == []


def test_regrid_ignores_unused_nan_with_stored_zero_weight(one_wet_target):
    field, _, applied = one_wet_target
    field.values[0, 0] = 0.0
    result = roughness.regrid_depth_var_to_mom6(
        field, xr.zeros_like(field), "topog.nc", "hgrid.nc"
    )
    assert result.h2.item() == 0.0
    assert applied[0][1, 3] == 0.0
    assert np.isnan(field.values[1, 3])


def test_nonperiodic_longitude_only_rejected_when_fill_needed(one_wet_target):
    field, _, applied = one_wet_target
    with pytest.raises(NotImplementedError, match="Non-periodic longitude"):
        roughness.regrid_depth_var_to_mom6(
            field,
            xr.zeros_like(field),
            "topog.nc",
            "hgrid.nc",
            periodic_lon_laplace=False,
        )
    assert applied == []

    field.values[0, 0] = 2.0
    result = roughness.regrid_depth_var_to_mom6(
        field, xr.zeros_like(field), "topog.nc", "hgrid.nc", periodic_lon_laplace=False
    )
    assert result.h2.item() == 2.0
