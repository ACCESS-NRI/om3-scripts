# Copyright 2026 ACCESS-NRI and contributors.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from sparse import COO
import xarray as xr

from external_tidal_generation import generate_bottom_roughness_regrid as roughness


@pytest.fixture
def regrid_one_wet_cell(monkeypatch):
    x, y = np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0])
    datasets = {
        "topog.nc": xr.Dataset({"depth": (("ny", "nx"), [[100.0]])}),
        "hgrid.nc": xr.Dataset({"x": (("nyp", "nxp"), x), "y": (("nyp", "nxp"), y)}),
    }
    monkeypatch.setattr(roughness.xr, "open_dataset", datasets.__getitem__)

    def regrid(values, method="conservative_normed", wavelength=0.0):
        depth_var = xr.DataArray(
            values,
            dims=("lat", "lon"),
            coords={"lat": [-0.5, 0.5], "lon": [-0.5, 0.5]},
        )
        lambda1 = depth_var.copy(data=np.broadcast_to(wavelength, depth_var.shape))
        return roughness.regrid_depth_var_to_mom6(
            depth_var, lambda1, "topog.nc", "hgrid.nc", method=method
        ).h2.item()

    return regrid


def use_stored_weights(monkeypatch, weights):
    # xESMF stores row and column indices from one in this format.
    weight_file = xr.Dataset(
        {
            "row": ("n_s", [1] * len(weights)),
            "col": ("n_s", list(range(1, len(weights) + 1))),
            "S": ("n_s", weights),
        }
    )
    regridder_class = roughness.xe.Regridder

    def regridder_with_stored_weights(*args, **kwargs):
        regridder = regridder_class(*args, weights=weight_file, **kwargs)
        # xESMF versions may normalize unmapped rows and discard zero entries
        # when constructing the regridder. Supply the exact stored entries so
        # the test always exercises their application by xESMF.
        indices = np.stack([weight_file.row.values - 1, weight_file.col.values - 1])
        regridder.weights.data = COO(
            indices, weight_file.S.values, shape=regridder.weights.shape, prune=False
        )
        return regridder

    monkeypatch.setattr(roughness.xe, "Regridder", regridder_with_stored_weights)


def test_conservative_regrid_includes_valid_zero(regrid_one_wet_cell):
    # Four symmetric source cells cover a single target cell.
    assert regrid_one_wet_cell([[0.0, 100.0], [200.0, 300.0]]) == pytest.approx(150.0)


def test_stored_zero_weight_does_not_propagate_nan(monkeypatch, regrid_one_wet_cell):
    use_stored_weights(monkeypatch, [1.0, 0.0])
    values = np.array([[2.0, np.nan], [np.nan, np.nan]])

    assert regrid_one_wet_cell(values, method="bilinear") == 2.0
    assert np.isnan(values[0, 1])


def test_stored_zero_weight_does_not_expand_laplace_domain(
    monkeypatch, regrid_one_wet_cell
):
    use_stored_weights(monkeypatch, [1.0, 0.0])
    # Only the 30 m² neighbour anchors the missing cell. Including the
    # 90 m² neighbour would change its filled value.
    values = [[np.nan, 90.0], [30.0, np.nan]]
    wavelength = [[0.0, 0.0], [1.0, 0.0]]

    assert regrid_one_wet_cell(values, "bilinear", wavelength) == pytest.approx(30.0)


def test_wet_target_with_only_a_stored_zero_weight_is_unmapped(
    monkeypatch, regrid_one_wet_cell
):
    use_stored_weights(monkeypatch, [0.0])

    with pytest.raises(ValueError, match="1 wet MOM6 cells have no regridding weights"):
        regrid_one_wet_cell([[2.0, 3.0], [4.0, 5.0]], method="bilinear")
