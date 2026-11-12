import numpy as np
import pytest

from vessel_reconstruction.camera.camera import Camera
from vessel_reconstruction.domain.centerline_3d import Centerline3D
from vessel_reconstruction.domain.vessel_branch_2d import VesselBranch2D
from vessel_reconstruction.domain.vessel_geometry_2d import VesselGeometry2D
from vessel_reconstruction.domain.vessel_projection import VesselProjection
from vessel_reconstruction.domain.vessel_scene import VesselScene
from vessel_reconstruction.methods.geometric.cross_section_builder import (
    VesselCrossSectionBuilder,
)


RADIUS_MM = 5.0
CAMERA_DISTANCE_MM = 800.0
FOCAL_LENGTH_PX = 800.0
N_SAMPLES = 9
N_SEGMENTS = 64


def make_straight_cylinder_scene():
    # Cylinder centerline follows world Z. The cameras look along -X and -Y.
    z = np.linspace(-40.0, 40.0, N_SAMPLES)
    points_3d = np.column_stack((np.zeros_like(z), np.zeros_like(z), z))
    centerline = Centerline3D(points=points_3d)

    K = np.array(
        [
            [FOCAL_LENGTH_PX, 0.0, 320.0],
            [0.0, FOCAL_LENGTH_PX, 240.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotation_view_x = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ]
    )
    rotation_view_y = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ]
    )

    projections = []
    for index, rotation in enumerate((rotation_view_x, rotation_view_y)):
        camera = Camera(
            K=K,
            R=rotation,
            t=np.array([0.0, 0.0, CAMERA_DISTANCE_MM]),
        )
        projected_centerline = np.array([camera.project(point) for point in points_3d])

        # Both cameras have constant depth D for centerline and lateral wall points.
        # Consequently each image-space half-width is exactly f * r / D pixels.
        half_width_px = FOCAL_LENGTH_PX * RADIUS_MM / CAMERA_DISTANCE_MM
        half_widths_px = np.full(N_SAMPLES, half_width_px)

        branch = VesselBranch2D(
            branch_id="main",
            centerline=projected_centerline,
            left_distances=half_widths_px,
            right_distances=half_widths_px,
        )
        projections.append(
            VesselProjection(
                projection_id=f"view_{index}",
                camera=camera,
                vessel_geometry_2d=VesselGeometry2D(branches=(branch,)),
            )
        )

    scene = VesselScene(
        scene_id="straight_cylinder",
        scene_metadata={},
        projections=projections,
    )
    return centerline, scene


def test_two_views_reconstruct_wall_measurements(monkeypatch):
    """Checks camera projection -> distances -> 3D wall points independently of NURBS."""
    centerline, scene = make_straight_cylinder_scene()
    builder = VesselCrossSectionBuilder(num_segments=N_SEGMENTS)
    captured_wall_points = []

    def fake_fit(wall_points_2d):
        captured_wall_points.append(wall_points_2d.copy())
        # A unit circle scaled by the measured mean radius; not the NURBS algorithm.
        angles = np.linspace(0.0, 2 * np.pi, N_SEGMENTS, endpoint=False)
        radius = np.linalg.norm(wall_points_2d, axis=1).mean()
        return radius * np.column_stack((np.cos(angles), np.sin(angles)))

    monkeypatch.setattr(builder, "_build_nurbs_contour", fake_fit)
    result = builder.build_cross_sections(centerline, scene, branch_id="main")

    assert len(captured_wall_points) == N_SAMPLES
    assert len(result.sections) == N_SAMPLES

    for index, (wall_points_2d, section) in enumerate(
        zip(captured_wall_points, result.sections)
    ):
        assert wall_points_2d.shape == (4, 2)
        np.testing.assert_allclose(
            np.linalg.norm(wall_points_2d, axis=1),
            RADIUS_MM,
            atol=1e-9,
            rtol=0,
        )
        np.testing.assert_allclose(section.center_point, centerline.points[index])
        assert section.contour_points.shape == (N_SEGMENTS, 3)
        np.testing.assert_allclose(
            section.contour_points[:, 2],
            centerline.points[index, 2],
            atol=1e-9,
            rtol=0,
        )


def test_two_views_reconstruct_cylinder_with_nurbs():
    """Full integration: cameras, projected widths, NURBS, cross sections."""
    pytest.importorskip("geomdl")
    centerline, scene = make_straight_cylinder_scene()
    builder = VesselCrossSectionBuilder(num_segments=N_SEGMENTS, alpha=0.02)

    result = builder.build_cross_sections(centerline, scene, branch_id="main")

    assert len(result.sections) == N_SAMPLES
    np.testing.assert_allclose(
        [section.t_value for section in result.sections],
        np.linspace(0.0, 1.0, N_SAMPLES),
        atol=1e-12,
    )

    for index, section in enumerate(result.sections):
        contour = section.contour_points
        center = centerline.points[index]
        assert contour.shape == (N_SEGMENTS, 3)
        assert np.isfinite(contour).all()
        np.testing.assert_allclose(section.center_point, center, atol=1e-12)
        np.testing.assert_allclose(contour[:, 2], center[2], atol=1e-9)

        radii = np.linalg.norm(contour[:, :2] - center[:2], axis=1)
        np.testing.assert_allclose(
            radii,
            RADIUS_MM,
            atol=0.1,
            rtol=0,
        )
        assert not np.allclose(contour[0], contour[-1])
