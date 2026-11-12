import numpy as np

from vessel_reconstruction.camera.camera import Camera
from vessel_reconstruction.methods.geometric.epipolar import compute_fundamental_tensor


def make_two_cameras():
    K = np.array([[800.0, 0.0, 320.0], [0.0, 820.0, 240.0], [0.0, 0.0, 1.0]])
    camera_1 = Camera(K=K, R=np.eye(3), t=np.zeros(3))
    camera_2 = Camera(K=K, R=np.eye(3), t=np.array([-40.0, 0.0, 0.0]))
    return camera_1, camera_2


def test_fundamental_tensor_shape_and_transpose():
    cameras = make_two_cameras()

    tensor = compute_fundamental_tensor(cameras)

    assert tensor.shape == (2, 2, 3, 3)
    np.testing.assert_allclose(tensor[1, 0], tensor[0, 1].T)
    np.testing.assert_allclose(tensor[0, 0], np.zeros((3, 3)))


def test_epipolar_constraint_for_known_3d_point():
    camera_1, camera_2 = make_two_cameras()
    world_point = np.array([12.0, 7.0, 600.0])
    F = compute_fundamental_tensor((camera_1, camera_2))[0, 1]

    # points in different coordinate system
    p1 = np.append(camera_1.project(world_point), 1.0)
    p2 = np.append(camera_2.project(world_point), 1.0)

    epipole_2 = F @ p1
    distance_px = abs(p2 @ epipole_2) / np.linalg.norm(epipole_2[:2])

    assert distance_px < 1e-7
