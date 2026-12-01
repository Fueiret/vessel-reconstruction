"""Fixtures for Snake Active Contour tests. Synthetic data, no GT in reconstructor."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# The tests can be dropped into a project using a conventional src/ layout.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC = PROJECT_ROOT / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vessel_reconstruction.camera.camera import Camera
from vessel_reconstruction.domain.vessel_branch_2d import VesselBranch2D
from vessel_reconstruction.domain.vessel_geometry_2d import VesselGeometry2D
from vessel_reconstruction.domain.vessel_projection import VesselProjection
from vessel_reconstruction.domain.vessel_scene import VesselScene
from vessel_reconstruction.methods.snake_method.correspondences import SnakeCorrespondences


@pytest.fixture
def world_points():
    # Non-straight branch: same physical points are projected by all cameras.
    x = np.linspace(-8.0, 8.0, 13)
    return np.column_stack((x, 2.0 * np.sin(np.pi * x / 8.0), 140.0 + 1.5 * (x + 8.0)))


@pytest.fixture
def scene_factory(world_points):
    def make_scene(num_cameras=3, secondary_on=None):
        if num_cameras not in (2, 3):
            raise ValueError("Test fixture supports 2 or 3 cameras")
        centers = ((-40.0, 0.0, 0.0), (40.0, 0.0, 0.0), (0.0, 30.0, 0.0))
        secondary_points = world_points + np.array([4.0, 6.0, 0.0])
        projections = []
        for i, center in enumerate(centers[:num_cameras]):
            camera = Camera(
                K=np.array([[110.0, 0.0, 320.0], [0.0, 110.0, 240.0], [0.0, 0.0, 1.0]]),
                R=np.eye(3),
                t=-np.array(center),
            )
            branches = [VesselBranch2D(
                branch_id="main",
                centerline=np.array([camera.project(x) for x in world_points]),
            )]
            if secondary_on is None or f"p{i}" in secondary_on:
                branches.append(VesselBranch2D(
                    branch_id="secondary",
                    centerline=np.array([camera.project(x) for x in secondary_points]),
                ))
            projections.append(VesselProjection(
                projection_id=f"p{i}",
                camera=camera,
                vessel_geometry_2d=VesselGeometry2D(branches=branches),
            ))
        return VesselScene(scene_id="synthetic", scene_metadata={}, projections=projections)
    return make_scene


@pytest.fixture
def scene(scene_factory):
    return scene_factory()


@pytest.fixture
def correspondence_factory():
    def make(scene, branch_id="main", ids=None, indices=(0, 4, 8, 12)):
        ids = list(ids) if ids is not None else [p.projection_id for p in scene.projections]
        data = {}
        for projection_id in ids:
            projection = next(p for p in scene.projections if p.projection_id == projection_id)
            branch = projection.vessel_geometry_2d.get_branch(branch_id)
            if branch is None:
                raise ValueError("Fixture requested an absent branch")
            data[projection_id] = branch.centerline[list(indices)].copy()
        return SnakeCorrespondences(branch_id=branch_id, points_by_projection=data)
    return make


@pytest.fixture
def correspondences(scene, correspondence_factory):
    return correspondence_factory(scene)


@pytest.fixture
def selected_projections(scene):
    return tuple(scene.projections)
