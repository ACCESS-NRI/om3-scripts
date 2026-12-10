# Copyright 2026 ACCESS-NRI and contributors.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse
import xarray as xr

from external_tidal_generation import generate_bottom_roughness_regrid as roughness


def test_laplace_leaves_unanchored_components_missing():
    values = np.full((3, 8), np.nan)
    wet = np.zeros(values.shape, dtype=bool)
    wet[1, [7, 0, 1, 3, 4]] = True
    values[1, 7], values[1, 1] = 0.0, 2.0

    result = roughness.fill_missing_data_laplace(values, wet)

    assert result[1, 0] == pytest.approx(1.0)
    assert result[1, 7] == 0.0
    assert np.isnan(result[1, 3:5]).all()
    assert np.isnan(result[~wet]).all()


def test_laplace_unanchored_component_does_not_change_anchored_values():
    values = np.full((4, 8), np.nan)
    wet = np.zeros(values.shape, dtype=bool)
    wet[1, :4] = True
    values[1, 0], values[1, 3] = 0.3, 5.0
    alone = roughness.fill_missing_data_laplace(values, wet)

    wet[2, 5:7] = True  # separate component with no known value
    both = roughness.fill_missing_data_laplace(values, wet)

    assert np.array_equal(both[1], alone[1], equal_nan=True)
    assert both[1, 1:3] == pytest.approx([0.3 + 4.7 / 3, 0.3 + 9.4 / 3])
    assert np.isnan(both[2, 5:7]).all()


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


@pytest.mark.parametrize(
    ("latitude", "omega", "expected"),
    [
        (74.46, 1.405189e-4, 100.0),
        (74.48, 1.405189e-4, 0.0),
        (-74.46, 1.405189e-4, 100.0),
        (-74.48, 1.405189e-4, 0.0),
        (50.0, 7.292117e-5, 0.0),
        (80.0, None, 100.0),
    ],
)
def test_regrid_limits_roughness_by_tidal_frequency(
    one_wet_target, latitude, omega, expected
):
    field, _, _ = one_wet_target
    roughness.xr.open_dataset("hgrid.nc").y.values[:] += latitude
    field.values[0, 0] = 100.0

    result = roughness.regrid_depth_var_to_mom6(
        field, xr.zeros_like(field), "topog.nc", "hgrid.nc", omega_rad_s=omega
    )

    assert result.h2.item() == expected
    if omega == 1.405189e-4:
        assert result.attrs["critical_latitude_deg"] == pytest.approx(74.47, abs=0.01)
    if omega is None:
        assert "critical_latitude_deg" not in result.attrs


@pytest.mark.parametrize("weight", [1.0, 0.0, np.nan])
def test_regrid_poleward_zero_does_not_require_source_data(one_wet_target, weight):
    field, matrix, _ = one_wet_target
    roughness.xr.open_dataset("hgrid.nc").y.values[:] += 80.0
    matrix.data[0] = weight

    result = roughness.regrid_depth_var_to_mom6(
        field, xr.zeros_like(field), "topog.nc", "hgrid.nc", omega_rad_s=1.405189e-4
    )

    assert result.h2.item() == 0.0


def test_regrid_cutoff_preserves_equatorward_fill_connectivity(monkeypatch):
    x, y = np.meshgrid([-1.0, 0.0, 1.0], [73.5, 74.0, 74.5, 75.0, 75.5])
    datasets = {
        "topog.nc": xr.Dataset({"depth": (("ny", "nx"), [[100.0], [100.0]])}),
        "hgrid.nc": xr.Dataset({"x": (("nyp", "nxp"), x), "y": (("nyp", "nxp"), y)}),
    }
    monkeypatch.setattr(roughness.xr, "open_dataset", datasets.__getitem__)
    matrix = sparse.csr_matrix(([1.0, 1.0], ([0, 1], [1, 2])), shape=(2, 8))

    class Regridder:
        weights = SimpleNamespace(data=matrix)

        def __call__(self, source):
            return xr.DataArray(
                (matrix @ source.values.ravel()).reshape(2, 1), dims=("y", "x")
            )

    monkeypatch.setattr(
        roughness.xe, "Regridder", lambda *_args, **_kwargs: Regridder()
    )
    field = xr.DataArray(
        [[100.0, np.nan, np.nan, 400.0], [np.nan] * 4],
        dims=("lat", "lon"),
        coords={"lat": [-45.0, 45.0], "lon": [-135.0, -45.0, 45.0, 135.0]},
    )
    lambda1 = xr.where(field.notnull(), 100_000.0, 0.0)

    baseline = roughness.regrid_depth_var_to_mom6(
        field, lambda1, "topog.nc", "hgrid.nc"
    )
    cutoff = roughness.regrid_depth_var_to_mom6(
        field, lambda1, "topog.nc", "hgrid.nc", omega_rad_s=1.405189e-4
    )

    np.testing.assert_allclose(baseline.h2.values.ravel(), [200.0, 300.0])
    assert cutoff.h2.values[0, 0] == baseline.h2.values[0, 0]
    assert cutoff.h2.values[1, 0] == 0.0


def test_regrid_keeps_roughness_on_the_critical_latitude(one_wet_target):
    field, _, _ = one_wet_target
    omega = 1.405189e-4
    latitude = np.rad2deg(np.arcsin(omega / (2 * (2 * np.pi / 86164.0905))))
    roughness.xr.open_dataset("hgrid.nc").y.values[:] += latitude
    field.values[0, 0] = 100.0

    result = roughness.regrid_depth_var_to_mom6(
        field, xr.zeros_like(field), "topog.nc", "hgrid.nc", omega_rad_s=omega
    )

    assert result.h2.item() == 100.0
