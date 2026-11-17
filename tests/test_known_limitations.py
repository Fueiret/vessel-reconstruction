"""Regression expectations for defects/not-yet-implemented contracts.

`xfail(strict=True)` means the defect is visible until fixed. Once fixed, the
unexpected pass causes pytest to fail, prompting deletion of the marker.
"""
import numpy as np
import pytest
from vessel_reconstruction.camera.camera import Camera
from vessel_reconstruction.camera.parameters import CArmParameters
from vessel_reconstruction.methods.depth_labeling_method.discrete_energy import DiscreteEnergy
from vessel_reconstruction.methods.depth_labeling_method.energy_optimizer import EnergyOptimizer
from vessel_reconstruction.methods.depth_labeling_method.depth_labeling_reconstructor import DepthLabelingReconstruction

@pytest.mark.xfail(strict=True,reason='KNOWN BUG: DiscreteEnergy does not validate incompatible shapes at construction')
def test_invalid_energy_shape_should_fail_at_construction():
    with pytest.raises(ValueError):
        DiscreteEnergy(np.zeros((3,4)),np.array([[0,1],[1,2]]),np.array([20.]),1.)

@pytest.mark.xfail(strict=True,reason='KNOWN BUG: EnergyOptimizer accepts a negative iteration count')
def test_negative_optimizer_max_iterations_should_fail():
    with pytest.raises(ValueError): EnergyOptimizer(max_iterations=-1)

@pytest.mark.xfail(strict=True,reason='KNOWN BUG: no positive depth step validation')
def test_negative_depth_step_should_fail():
    with pytest.raises(ValueError):
        DepthLabelingReconstruction(EnergyOptimizer(),min_depth=200.,dz=-1.)

@pytest.mark.xfail(strict=True,reason='KNOWN BUG: CArmParameters does not validate pixel spacing')
def test_c_arm_parameters_negative_pixel_spacing_should_fail():
    with pytest.raises(ValueError):
        CArmParameters(0.,0.,1100.,700.,(-.2,.2),(1024,768))

@pytest.mark.xfail(strict=True,reason='KNOWN BUG: invalid candidates are not excluded; capped cost permits physically impossible labels')
def test_secondary_camera_invalid_candidates_should_be_forbidden(make_scene,truth,pinhole):
    cam2=Camera(K=pinhole.K,R=np.eye(3),t=np.array([0.,0.,-500.]))
    scene=make_scene(truth,[pinhole,cam2])
    rec=DepthLabelingReconstruction(EnergyOptimizer(),min_depth=100.,dz=100.,num_depth_labels=8)
    ref=scene.projections[0]
    pts=ref.vessel_geometry_2d.branches[0].centerline
    costs=rec._build_unary_costs(scene,ref,rec._build_depth_candidates(pts,ref.camera))
    # All depths < 500 mm in second camera are geometrically impossible.
    assert np.isinf(costs[:,0]).all()

@pytest.mark.xfail(strict=True,reason='NOT IMPLEMENTED: CArmCameraBuilder.build still constructs None matrices')
def test_c_arm_builder_creates_real_calibrated_camera():
    from vessel_reconstruction.camera.c_arm import CArmCameraBuilder
    params=CArmParameters(0.,0.,1100.,700.,(.2,.2),(1024,768))
    built=CArmCameraBuilder().build(params)
    assert isinstance(built,Camera)
    assert np.all(np.isfinite(built.P))
