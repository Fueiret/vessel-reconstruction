"""Triangulation, camera-to-point correspondence, and arc-length resampling."""
import numpy as np
import pytest

from vessel_reconstruction.methods.snake_method.snake_initializer import SnakeInitializer
from vessel_reconstruction.methods.snake_method.snake_3d import Snake3D


@pytest.mark.parametrize("n", [3, 7, 20, 100])
def test_initialization_returns_requested_count_and_preserves_endpoints(
    scene, correspondences, world_points, n
):
    result = SnakeInitializer(n).initialize(scene, correspondences, tuple(scene.projections))
    assert isinstance(result, Snake3D)
    assert result.points.shape == (n,3)
    np.testing.assert_allclose(result.points[0], world_points[0], atol=1e-7, rtol=0)
    np.testing.assert_allclose(result.points[-1], world_points[-1], atol=1e-7, rtol=0)


@pytest.mark.parametrize("ids", [("p0","p1"), ("p1","p2"), ("p0","p2")])
def test_only_two_out_of_three_cameras_are_sufficient(
    scene, correspondence_factory, world_points, ids
):
    corr = correspondence_factory(scene, ids=ids)
    selected = tuple(p for p in scene.projections if p.projection_id in ids)
    snake = SnakeInitializer(25).initialize(scene, corr, selected)
    np.testing.assert_allclose(snake.points[[0,-1]], world_points[[0,-1]], atol=1e-7)


def test_reversed_correspondence_dict_order_does_not_shuffle_cameras(
    scene, correspondence_factory, world_points
):
    corr = correspondence_factory(scene, ids=["p2", "p0", "p1"])
    snake = SnakeInitializer(20).initialize(scene, corr, tuple(scene.projections))
    np.testing.assert_allclose(snake.points[[0,-1]], world_points[[0,-1]], atol=1e-7)


def test_projection_order_can_be_reversed_when_observations_follow_ids(
    scene, correspondences, world_points
):
    snake = SnakeInitializer(17).initialize(scene, correspondences, tuple(reversed(scene.projections)))
    np.testing.assert_allclose(snake.points[[0,-1]], world_points[[0,-1]], atol=1e-7)


@pytest.mark.parametrize("bad", [0,1,2,-1,1.5,True,"20"])
def test_initializer_rejects_invalid_number_of_snaxels(bad):
    with pytest.raises((TypeError, ValueError)):
        SnakeInitializer(bad)


def test_triangulation_known_point_from_two_and_three_cameras(scene, world_points):
    initializer = SnakeInitializer(10)
    point = world_points[4]
    for projections in (scene.projections[:2], scene.projections):
        cameras = [p.camera for p in projections]
        pixels = [cam.project(point) for cam in cameras]
        calculated = initializer._triangulate_point(pixels, cameras)
        assert calculated is not None
        np.testing.assert_allclose(calculated, point, atol=1e-7)


def test_triangulation_missing_camera_rejected(scene, world_points):
    init = SnakeInitializer(10)
    points_2d = [scene.projections[0].camera.project(world_points[4]),
                 scene.projections[1].camera.project(world_points[4])]
    with pytest.raises(ValueError, match="cameras"):
        init._triangulate_point(points_2d, [scene.projections[0].camera])


@pytest.mark.parametrize("pixels", [np.zeros((1,2)), np.zeros((2,3)), np.zeros((0,2))])
def test_triangulation_malformed_observations_rejected(scene, pixels):
    with pytest.raises(ValueError):
        SnakeInitializer(10)._triangulate_point(pixels, [p.camera for p in scene.projections[:2]])


def test_triangulation_nonfinite_pixel_rejected(scene):
    with pytest.raises(ValueError, match="finite"):
        SnakeInitializer(10)._triangulate_point([[1.,2.],[np.nan,2.]],
                                                  [p.camera for p in scene.projections[:2]])


@pytest.mark.xfail(
    strict=False,
    reason="Known rank-deficient triangulation: solver may return an arbitrary point depending on LAPACK",
)
def test_degenerate_two_identical_cameras_do_not_produce_valid_point(scene):
    cam = scene.projections[0].camera
    point = np.array([2.,1.,150.])
    obs = [cam.project(point),cam.project(point)]
    result = SnakeInitializer(10)._triangulate_point(obs, [cam,cam])
    # A ray does not determine a unique 3D location.
    assert result is None


@pytest.mark.parametrize("bad_points", [np.zeros((0,3)), np.zeros((1,3)),
    np.zeros((2,2)), np.zeros((3,4)), np.array([[0.,0.,0.],[np.nan,0.,0.]])])
def test_resampling_rejects_bad_points(bad_points):
    with pytest.raises(ValueError):
        SnakeInitializer(10).resample_polyline(bad_points, 10)


def test_resampling_rejects_all_identical_points():
    with pytest.raises(ValueError, match="Degenerate"):
        SnakeInitializer(10).resample_polyline(np.repeat([[1.,2.,3.]], 4, axis=0), 10)


@pytest.mark.parametrize("n", [0, 1, -1, 2.3, None, True])
def test_resampling_rejects_invalid_requested_count(n):
    with pytest.raises((TypeError, ValueError)):
        SnakeInitializer(10).resample_polyline([[0.,0.,0.],[1.,0.,0.]], n)


def test_straight_line_resampling_uniform_and_preserves_both_ends():
    source = np.array([[0.,0.,0.], [1.,0.,0.], [4.,0.,0.], [10.,0.,0.]])
    result = SnakeInitializer(11).resample_polyline(source, 11)
    np.testing.assert_allclose(result[:,0], np.linspace(0.,10.,11), atol=1e-12)
    np.testing.assert_allclose(result[:,1:], 0., atol=1e-12)


def test_corner_polyline_resampling_uses_arc_length_not_vertex_counts():
    # Arc length 10: 2 mm along x, then 8 mm along y.
    source = [[0.,0.,0.],[2.,0.,0.],[2.,8.,0.]]
    result = SnakeInitializer(11).resample_polyline(source, 11)
    np.testing.assert_allclose(result[2], [2.,0.,0.], atol=1e-12)
    np.testing.assert_allclose(result[5], [2.,3.,0.], atol=1e-12)
    np.testing.assert_array_equal(result[[0,-1]], np.array([source[0],source[-1]]))


def test_duplicate_consecutive_anchor_does_not_break_resampling():
    data = [[0.,0.,0.],[0.,0.,0.],[3.,0.,0.],[3.,0.,0.],[10.,0.,0.]]
    result = SnakeInitializer(10).resample_polyline(data, 10)
    np.testing.assert_allclose(result[:,0], np.linspace(0,10,10), atol=1e-12)


def test_readonly_source_points_not_modified():
    points = np.array([[0.,0.,0.],[2.,0.,0.],[4.,0.,0.]])
    points.setflags(write=False)
    original = points.copy()
    SnakeInitializer(10).resample_polyline(points, 10)
    np.testing.assert_array_equal(points, original)
