"""Shared deterministic, calibrated synthetic fixtures (mm / pixels)."""
import numpy as np
import pytest
from vessel_reconstruction.camera.camera import Camera
from vessel_reconstruction.domain.vessel_branch_2d import VesselBranch2D
from vessel_reconstruction.domain.vessel_geometry_2d import VesselGeometry2D
from vessel_reconstruction.domain.vessel_projection import VesselProjection
from vessel_reconstruction.domain.vessel_scene import VesselScene

@pytest.fixture
def pinhole():
    return Camera(K=np.array([[800., 0., 320.], [0., 820., 240.], [0., 0., 1.]]),
                  R=np.eye(3), t=np.zeros(3))

@pytest.fixture
def three_cameras(pinhole):
    R=np.array([[np.cos(.12),0.,np.sin(.12)], [0.,1.,0.],[-np.sin(.12),0.,np.cos(.12)]])
    k=pinhole.K.copy()
    return [pinhole,
            Camera(K=k,R=np.eye(3),t=np.array([-55.,0.,0.])),
            Camera(K=k,R=R,t=np.array([0.,-30.,0.]))]

@pytest.fixture
def truth():
    z=np.array([510.,520.,530.,540.,550.,560.])
    x=np.linspace(-25., 25., len(z))
    return np.column_stack((x, 0.3*x+10, z))

@pytest.fixture
def make_scene():
    def factory(points, cameras, *, scene_id='synthetic', widths=None, branch_id='main'):
        projections=[]
        for i, camera in enumerate(cameras):
            pixels=np.array([camera.project(point) for point in points])
            n=len(pixels)
            branch=VesselBranch2D(branch_id=branch_id, centerline=pixels,
                                  t_values=np.linspace(0.,1.,n),
                                  left_distances=(np.full(n,widths) if widths is not None else None),
                                  right_distances=(np.full(n,widths) if widths is not None else None))
            projections.append(VesselProjection(projection_id=f'view_{i}',camera=camera,
                                                vessel_geometry_2d=VesselGeometry2D((branch,))))
        return VesselScene(scene_id=scene_id,scene_metadata={},projections=projections)
    return factory

@pytest.fixture
def multibranch_scene():
    """Four calibrated views; three independent branches with partial visibility.

    All depths are on a 5 mm grid. Branch C is absent from the first view.
    Expected coordinates are generated independently of the reconstruction code.
    """
    from vessel_reconstruction.methods.snake_method.correspondences import (
        SnakeCorrespondences,
    )

    K = np.array([[500., 0., 256.], [0., 500., 256.], [0., 0., 1.]])
    s = np.linspace(0., 1., 15)
    expected = {
        "A": np.column_stack((5 + 8*s, 2 + 5*s, np.full_like(s, 100))),
        "B": np.column_stack((-7 + 3*s, -5 + 6*s, np.full_like(s, 105))),
        "C": np.column_stack((1 + 6*s, 9 - 3*s, np.full_like(s, 110))),
    }
    # Deliberately vary the order of branches within each image.
    visibility = [("B", "A"), ("C", "A"), ("A", "C", "B"), ("C", "A")]
    offsets = [(0, 0, 0), (20, 0, 0), (0, 20, 0), (-15, -10, 0)]
    projections = []
    anchors = {name: {} for name in expected}
    for i, (offset, visible) in enumerate(zip(offsets, visibility)):
        camera = Camera(K, np.eye(3), np.array(offset, dtype=float))
        branches = []
        for name in visible:
            xyz = expected[name] + offset
            uvw = xyz @ K.T
            pixels = uvw[:, :2] / uvw[:, 2:]
            branches.append(VesselBranch2D(name, pixels, t_values=s))
            anchors[name][f"camera_{i}"] = pixels[[0, -1]]
        projections.append(VesselProjection(f"camera_{i}", camera, VesselGeometry2D(branches)))
    scene = VesselScene("multi-synthetic", {"units": "mm"}, projections)
    correspondences = {
        name: SnakeCorrespondences(name, dict(reversed(tuple(obs.items()))))
        for name, obs in anchors.items()
    }
    return scene, expected, correspondences


def pytest_configure(config):
    """Register the existing slow mark without requiring changes to pyproject.toml."""
    config.addinivalue_line("markers", "slow: extended numerical/stress tests")
