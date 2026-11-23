"""Distances are squared distances to the nearest *segment*, not vertex."""
import numpy as np
import pytest
from vessel_reconstruction.methods.snake_method.projection_dist import evaluate_projection_dist


def test_points_on_segment_including_between_vertices_zero():
    q = np.array([[0.,0.],[2.,0.],[10.,0.]])
    np.testing.assert_allclose(evaluate_projection_dist(q, [[0.,0.],[10.,0.]]), 0., atol=1e-14)


def test_orthogonal_distances_and_squared_units():
    q = [[3.,4.],[5.,-2.]]
    np.testing.assert_allclose(evaluate_projection_dist(q, [[0.,0.],[10.,0.]]), [16.,4.])


def test_closest_endpoint_when_orthogonal_projection_outside():
    q = [[-3.,4.],[13.,4.]]
    np.testing.assert_allclose(evaluate_projection_dist(q, [[0.,0.],[10.,0.]]), [25.,25.])


def test_minimum_over_multiple_segments_and_query_points():
    polyline = [[0.,0.],[4.,0.],[4.,4.]]
    np.testing.assert_allclose(evaluate_projection_dist([[3.,2.],[1.,2.]], polyline), [1.,4.])


def test_zero_length_segment_is_treated_as_vertex():
    d = evaluate_projection_dist([[2.,3.]], [[0.,0.],[0.,0.],[5.,0.]])
    np.testing.assert_allclose(d, [9.])


def test_translation_invariance():
    pts = np.array([[1.,2.],[-1.,4.]])
    line = np.array([[0.,0.],[3.,0.]])
    shift = np.array([150.0,-370.0])
    np.testing.assert_allclose(evaluate_projection_dist(pts, line),
                               evaluate_projection_dist(pts+shift, line+shift), atol=1e-10)


def test_distance_result_has_one_nonnegative_finite_value_per_point():
    d = evaluate_projection_dist(np.array([[1.,0.],[2.,7.],[5.,2.]]), [[0.,0.],[5.,0.]])
    assert d.shape == (3,)
    assert np.isfinite(d).all()
    assert (d >= 0).all()


@pytest.mark.parametrize("points", [[], [1.,2.], np.zeros((0,2)), np.zeros((2,3))])
def test_invalid_query_array_shape(points):
    with pytest.raises(ValueError):
        evaluate_projection_dist(points, np.array([[0.,0.],[1.,0.]]))


@pytest.mark.parametrize("line", [[], [1.,2.], np.zeros((0,2)), np.zeros((1,2)), np.zeros((2,3))])
def test_invalid_polyline_shape(line):
    with pytest.raises(ValueError):
        evaluate_projection_dist([[0.,1.]], line)


@pytest.mark.parametrize("array_name", ["points", "polyline"])
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_input_rejected(array_name, invalid):
    pts = np.array([[0.,1.]])
    line = np.array([[0.,0.],[2.,0.]])
    (pts if array_name == "points" else line)[0,0] = invalid
    with pytest.raises(ValueError):
        evaluate_projection_dist(pts, line)
