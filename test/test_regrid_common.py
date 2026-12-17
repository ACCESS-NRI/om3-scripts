# Copyright 2026 ACCESS-NRI and contributors.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from regrid_common import _fill_missing_horiz


def test_laplace_leaves_unanchored_components_missing():
    values = np.full((3, 8), np.nan)
    wet = np.zeros(values.shape, dtype=bool)
    wet[1, [7, 0, 1, 3, 4]] = True
    values[1, 7], values[1, 1] = 0.0, 2.0

    result = _fill_missing_horiz(values, wet, leave_unanchored=True)

    assert result[1, 0] == pytest.approx(1.0)
    assert result[1, 7] == 0.0
    assert np.isnan(result[1, 3:5]).all()
    assert np.isnan(result[~wet]).all()


def test_laplace_unanchored_component_does_not_change_anchored_values():
    values = np.full((4, 8), np.nan)
    wet = np.zeros(values.shape, dtype=bool)
    wet[1, :4] = True
    values[1, 0], values[1, 3] = 0.3, 5.0
    alone = _fill_missing_horiz(values, wet, leave_unanchored=True)

    wet[2, 5:7] = True  # separate component with no known value
    both = _fill_missing_horiz(values, wet, leave_unanchored=True)

    assert np.array_equal(both[1], alone[1], equal_nan=True)
    assert both[1, 1:3] == pytest.approx([0.3 + 4.7 / 3, 0.3 + 9.4 / 3])
    assert np.isnan(both[2, 5:7]).all()


def test_laplace_default_still_solves_unanchored_components():
    values = np.full((2, 4), np.nan)
    wet = np.ones_like(values, dtype=bool)

    assert np.all(_fill_missing_horiz(values, wet) == 0.0)
    assert np.isnan(_fill_missing_horiz(values, wet, leave_unanchored=True)).all()


def test_zero_boundary_anchors_the_whole_component():
    values = np.array([[0.0, np.nan, np.nan, np.nan, 9.0]])
    wet = np.array([[True, True, True, False, False]])

    result = _fill_missing_horiz(values, wet, leave_unanchored=True)

    np.testing.assert_equal(result, [[0.0, 0.0, 0.0, np.nan, np.nan]])


@pytest.mark.parametrize("top_bound, neighbour", [("regular", 5), ("tripole", 6)])
def test_northern_boundary_can_anchor_a_component(top_bound, neighbour):
    values = np.full((2, 8), np.nan)
    wet = np.zeros_like(values, dtype=bool)
    wet[-1, [1, neighbour]] = True
    values[-1, neighbour] = 3.0

    assert np.isnan(_fill_missing_horiz(values, wet, leave_unanchored=True)[-1, 1])
    result = _fill_missing_horiz(values, wet, top_bound, leave_unanchored=True)
    assert result[-1, 1] == pytest.approx(3.0)


def test_laplace_preserves_boundary_sum_order():
    # Adding the two small values first keeps both contributions in float64.
    values = np.array([[0.0, 1e16, 0.0], [1.0, np.nan, 1.0]])
    wet = np.ones_like(values, dtype=bool)

    default = _fill_missing_horiz(values, wet)
    roughness = _fill_missing_horiz(values, wet, leave_unanchored=True)

    assert default[1, 1] == 1e16 / (3 + 1e-14)
    assert roughness[1, 1] == (1e16 + 2) / (3 + 1e-14)


def test_laplace_counts_both_periodic_neighbours_on_two_columns():
    values = np.array([[1.0, 4.0], [np.nan, np.nan]])
    wet = np.ones_like(values, dtype=bool)

    result = _fill_missing_horiz(values, wet, leave_unanchored=leave_unanchored)

    assert result[1] == pytest.approx([2.2, 2.8])
