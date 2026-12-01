import numpy as np
import pytest

# 300 parameterized full-pipeline combinations; run separately from fast checks.
pytestmark = pytest.mark.slow
from scipy.interpolate import CubicSpline

from vessel_reconstruction.domain.vessel_scene import VesselScene
from vessel_reconstruction.domain.vessel_projection import VesselProjection
from vessel_reconstruction.domain.vessel_geometry_2d import VesselGeometry2D
from vessel_reconstruction.domain.vessel_branch_2d import VesselBranch2D
from vessel_reconstruction.methods.geometric.reconstruction import (
    GeometricReconstruction,
)
from vessel_reconstruction.camera.camera import Camera


def create_n_camras(n: int = 3):
    cameras_list = []

    K = np.array(
        [
            [800.0, 0.0, 320.0],
            [0.0, 820.0, 240.0],
            [0.0, 0.0, 1.0],
        ]
    )

    for i in range(n):
        angle = np.radians(20 * i)
        R = np.array(
            [
                [np.cos(angle), 0, np.sin(angle)],
                [0, 1, 0],
                [-np.sin(angle), 0, np.cos(angle)],
            ]
        )
        t = np.array([0, 0, -750])

        cameras_list.append(Camera(K=K, R=R, t=t))

    return cameras_list


def create_synthetic_scene(
    num_points: int = 100,
    num_cameras: int = 3,
    scene_type: str = "helix",
    seed: int = 42,
) -> tuple[VesselScene, np.ndarray]:
    generated_centerline = None

    if scene_type == "helix":
        generated_centerline = generate_helix(num_points=num_points)
    elif scene_type == "random":
        generated_centerline = generate_random_spline(num_points=num_points, seed=seed)
    elif scene_type == "random-smooth":
        generated_centerline = generate_smooth_vessel(num_points=num_points, seed=seed)
    else:
        raise ValueError("unknown generate scene type")

    cameras_list = create_n_camras(num_cameras)
    projection_list = []

    for i in range(num_cameras):
        cam = cameras_list[i]
        projection = project_to_camera(generated_centerline, cam)
        projection = VesselProjection(
            projection_id=str(i),
            camera=cam,
            vessel_geometry_2d=VesselGeometry2D(
                (VesselBranch2D(branch_id="main", centerline=projection),)
            ),
        )
        projection_list.append(projection)

    scene = VesselScene(
        scene_id="test_scene",
        scene_metadata={},
        projections=projection_list,
    )

    return scene, generated_centerline


def generate_helix(
    num_points: int = 500,
    turns: float = 1.5,
    radius: float = 14.0,
    height: float = 100.0,
) -> np.ndarray:
    y = np.linspace(-height / 2, height / 2, num_points)
    theta = np.linspace(0, turns * 2 * np.pi, num_points)
    x = radius * np.sin(theta)
    z = radius * np.cos(theta)
    return np.vstack((x, y, z)).T


def generate_random_spline(
    num_points: int = 100, scale: float = 100.0, seed: int = 42
) -> np.ndarray:
    rng = np.random.default_rng(seed)

    num_control = 5
    control_points = rng.random((num_control, 3))

    t_control = np.linspace(0.0, 1.0, num_control)
    t_fine = np.linspace(0.0, 1.0, num_points)

    cs_x = CubicSpline(t_control, control_points[:, 0])
    cs_y = CubicSpline(t_control, control_points[:, 1])
    cs_z = CubicSpline(t_control, control_points[:, 2])

    curve = np.vstack((cs_x(t_fine), cs_y(t_fine), cs_z(t_fine))).T

    bbox_min = curve.min(axis=0)
    bbox_max = curve.max(axis=0)
    bbox_center = (bbox_min + bbox_max) / 2.0

    curve_centered = curve - bbox_center

    bbox_size = bbox_max - bbox_min
    max_size = bbox_size.max()

    if max_size > 1e-7:
        curve_final = curve_centered * (scale / max_size)
    else:
        curve_final = curve_centered

    return curve_final


def generate_smooth_vessel(
    num_points: int = 100,
    seed: int = 42,
    length: float = 100.0,
    amplitude: float = 10.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)

    control_t = np.linspace(0.0, 1.0, 5)
    t = np.linspace(0.0, 1.0, num_points)

    x_control = rng.uniform(-amplitude, amplitude, 5)
    z_control = rng.uniform(-amplitude, amplitude, 5)

    x = CubicSpline(control_t, x_control, bc_type="natural")(t)
    y = length * (t - 0.5)
    z = CubicSpline(control_t, z_control, bc_type="natural")(t)

    return np.column_stack((x, y, z))


def project_to_camera(line_3d: np.ndarray, camera: Camera) -> np.ndarray:
    num_points = line_3d.shape[0]
    ones = np.ones((num_points, 1))
    points_3d_homo = np.hstack((line_3d, ones))

    points_2d_homo = (camera.P @ points_3d_homo.T).T

    u = points_2d_homo[:, 0] / points_2d_homo[:, 2]
    v = points_2d_homo[:, 1] / points_2d_homo[:, 2]

    return np.vstack((u, v)).T


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("scene_type", ["helix", "random-smooth"])
@pytest.mark.parametrize("num_points", [30, 50, 80])  # , 100, 200, 300, 500])
@pytest.mark.parametrize("num_cameras", [2, 3, 4, 5, 6])
def test_geometric_reconstruction_greedy(
    scene_type,
    num_points,
    num_cameras,
    seed,
):
    scene, ground_truth = create_synthetic_scene(
        num_points=num_points,
        num_cameras=num_cameras,
        scene_type=scene_type,
        seed=seed,
    )

    method = GeometricReconstruction(
        point_matcher_type="greedy",
        point_filtering_mode=None,
        build_mesh=False,
    )

    result = method.reconstruct(scene)
    assert len(result.geometry.branches) == 1
    assert result.geometry.branches[0].branch_id == "main"

    reconstructed = result.geometry.branches[0].centerline.points

    assert len(reconstructed) == len(ground_truth)

    np.testing.assert_allclose(
        reconstructed,
        ground_truth,
        atol=1e-6,
        rtol=0,
    )


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("scene_type", ["helix", "random-smooth"])
@pytest.mark.parametrize("num_points", [30, 50, 80])  # , 100, 200, 300, 500])
@pytest.mark.parametrize("num_cameras", [2, 3, 4, 5, 6])
def test_geometric_reconstruction_cross_validation(
    scene_type,
    num_points,
    num_cameras,
    seed,
):
    scene, ground_truth = create_synthetic_scene(
        num_points=num_points,
        num_cameras=num_cameras,
        scene_type=scene_type,
        seed=seed,
    )

    method = GeometricReconstruction(
        point_matcher_type="cross-validation",
        point_filtering_mode=None,
        build_mesh=False,
    )

    result = method.reconstruct(scene)
    assert len(result.geometry.branches) == 1
    assert result.geometry.branches[0].branch_id == "main"

    reconstructed = result.geometry.branches[0].centerline.points

    assert len(reconstructed) == len(ground_truth)

    np.testing.assert_allclose(
        reconstructed,
        ground_truth,
        atol=1e-6,
        rtol=0,
    )
