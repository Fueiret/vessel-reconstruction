import numpy as np

from vessel_reconstruction.camera.camera import Camera
from vessel_reconstruction.methods.geometric.triangulation import triangulate_point


def test_two_cameras_reconstruct_known_3d_point():
    K = np.array([[900.0, 0.0, 320.0], [0.0, 900.0, 240.0], [0.0, 0.0, 1.0]])

    cameras = (
        Camera(K=K, R=np.eye(3), t=np.zeros(3)),
        Camera(K=K, R=np.eye(3), t=np.array([-50.0, 0.0, 0.0])),
    )

    ground_truth = np.array([4.0, 2.0, 600.0])
    observed_pixels = np.array([cam.project(ground_truth) for cam in cameras])

    reconstructed = triangulate_point(observed_pixels, cameras)

    assert reconstructed is not None
    np.testing.assert_allclose(reconstructed, ground_truth, atol=1e-6, rtol=0)


def test_one_valid_view_is_not_enough_for_triangulation():
    K = np.eye(3)
    cameras = (
        Camera(K=K, R=np.eye(3), t=np.zeros(3)),
        Camera(K=K, R=np.eye(3), t=np.array([-40.0, 0.0, 0.0])),
    )

    pixels = np.array([[0.1, 0.2], [np.nan, np.nan]])

    assert triangulate_point(pixels, cameras) is None
