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
