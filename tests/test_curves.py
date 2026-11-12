import numpy as np

from vessel_reconstruction.domain.vessel_branch_2d import VesselBranch2D
from vessel_reconstruction.geometry.curves import SplineCenterline2D
from vessel_reconstruction.geometry.curves import Line2D


def test_spline_respects_t_values():
    branch = VesselBranch2D(
        branch_id="main",
        centerline=[
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 0.0],
        ],
        t_values=[0.0, 0.1, 0.4, 1.0],
    )

    spline = SplineCenterline2D(branch)

    point = spline.calculate_at_t(0.1)

    np.testing.assert_allclose(
        point.coords,
        [1.0, 0.0],
        atol=1e-10,
    )


def test_empty_t_values_behaviour():
    branch = VesselBranch2D(
        branch_id="main",
        centerline=[
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 0.0],
        ],
    )

    spline = SplineCenterline2D(branch)

    start_point = spline.calculate_at_t(0.0)
    end_point = spline.calculate_at_t(1.0)

    np.testing.assert_allclose(
        start_point.coords,
        branch.centerline[0],
        atol=1e-10,
    )

    np.testing.assert_allclose(
        end_point.coords,
        branch.centerline[-1],
        atol=1e-10,
    )


def test_line_without_intersection():
    branch = VesselBranch2D(
        branch_id="main",
        centerline=[
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, 3.0],
        ],
    )

    spline = SplineCenterline2D(branch)

    line = Line2D(A=1.0, B=0.0, C=-10.0)

    assert spline.find_intersection_points(line) is None


def test_intersection_inside_spline():
    branch = VesselBranch2D(
        branch_id="main",
        centerline=[
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, 3.0],
        ],
    )

    spline = SplineCenterline2D(branch)

    line = Line2D(A=1.0, B=0.0, C=-1.5)

    intersections = spline.find_intersection_points(line)

    assert intersections is not None
    assert len(intersections) == 1

    np.testing.assert_allclose(
        intersections[0].coords,
        [1.5, 1.5],
        atol=1e-10,
    )


def test_intersection_at_spline_endpoints():
    branch = VesselBranch2D(
        branch_id="main",
        centerline=[
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, 3.0],
        ],
    )

    spline = SplineCenterline2D(branch)

    line = Line2D(A=1.0, B=0.0, C=1e-13)

    intersections = spline.find_intersection_points(line)

    assert intersections is not None
    assert len(intersections) >= 1

    np.testing.assert_allclose(
        intersections[0].coords,
        [0.0, 0.0],
        atol=1e-10,
    )


def test_intersection_at_internal_knot():
    branch = VesselBranch2D(
        branch_id="main",
        centerline=[
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
            [3.0, 3.0],
        ],
    )

    spline = SplineCenterline2D(branch)

    # Vertical line u = 1
    line = Line2D(A=1.0, B=0.0, C=-1.0)

    intersections = spline.find_intersection_points(line)

    assert intersections is not None
    assert len(intersections) == 1

    np.testing.assert_allclose(
        intersections[0].coords,
        [1.0, 1.0],
        atol=1e-10,
    )

    np.testing.assert_allclose(
        intersections[0].t,
        1.0 / 3.0,
        atol=1e-10,
    )
