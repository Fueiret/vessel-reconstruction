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
from vessel_reconstruction.methods.depth_labeling_method.reconstruction import DepthLabelingReconstructor

@pytest.mark.xfail(strict=True,reason='KNOWN BUG: DiscreteEnergy does not validate incompatible shapes at construction')
def test_invalid_energy_shape_should_fail_at_construction():
    with pytest.raises(ValueError):
        DiscreteEnergy(np.zeros((3,4)),np.array([[0,1],[1,2]]),np.array([20.]),1.)

@pytest.mark.xfail(strict=True,reason='KNOWN BUG: EnergyOptimizer accepts a negative iteration count')
def test_negative_optimizer_max_iterations_should_fail():
    with pytest.raises(ValueError): EnergyOptimizer(max_iterations=-1)

def test_negative_depth_step_should_fail():
    with pytest.raises(ValueError):
        DepthLabelingReconstructor(EnergyOptimizer(),min_depth=200.,dz=-1.)

@pytest.mark.xfail(strict=True,reason='KNOWN BUG: CArmParameters does not validate pixel spacing')
def test_c_arm_parameters_negative_pixel_spacing_should_fail():
    with pytest.raises(ValueError):
        CArmParameters(0.,0.,1100.,700.,(-.2,.2),(1024,768))

@pytest.mark.xfail(strict=True,reason='KNOWN BUG: invalid candidates are not excluded; capped cost permits physically impossible labels')
def test_secondary_camera_invalid_candidates_should_be_forbidden(make_scene,truth,pinhole):
    cam2=Camera(K=pinhole.K,R=np.eye(3),t=np.array([0.,0.,-500.]))
    scene=make_scene(truth,[pinhole,cam2])
    rec=DepthLabelingReconstructor(EnergyOptimizer(),min_depth=100.,dz=100.,num_depth_labels=8)
    ref=scene.projections[0]
    pts=ref.vessel_geometry_2d.branches[0].centerline
    costs=rec._build_unary_costs(scene,ref,rec._build_depth_candidates(pts,ref.camera))
    # All depths < 500 mm in second camera are geometrically impossible.
    assert np.isinf(costs[:,0]).all()

@pytest.mark.xfail(strict=True,reason='NOT IMPLEMENTED: CArmCameraBuilder does not build a calibrated camera yet')
def test_c_arm_builder_creates_real_calibrated_camera():
    from vessel_reconstruction.camera.c_arm import CArmCameraBuilder
    params=CArmParameters(0.,0.,1100.,700.,(.2,.2),(1024,768))
    built=CArmCameraBuilder().build(params)
    assert isinstance(built,Camera)
    assert np.all(np.isfinite(built.P))


@pytest.mark.xfail(strict=True, reason="KNOWN BUG: a sign-change search misses two roots inside one spline interval")
def test_spline_finds_multiple_roots_with_same_sign_at_knots():
    from vessel_reconstruction.domain.vessel_branch_2d import VesselBranch2D
    from vessel_reconstruction.geometry.curves import Line2D, SplineCenterline2D

    t = np.array([0., .5, 1.])
    # Quadratic represented exactly by CubicSpline: roots .15 and .35.
    points = np.column_stack((t, (t-.15)*(t-.35)))
    spline = SplineCenterline2D(VesselBranch2D("main", points, t_values=t))
    roots = spline.find_intersection_points(Line2D(0., 1., 0.))
    assert roots is not None
    np.testing.assert_allclose([root.t for root in roots], [.15, .35], atol=1e-9)


@pytest.mark.xfail(strict=True, reason="KNOWN BUG: fixed 0.1 matching window rejects the next node of a short branch")
def test_cross_validation_short_branch_recovers_all_points(multibranch_scene):
    from vessel_reconstruction.domain.vessel_scene import VesselScene
    from vessel_reconstruction.domain.vessel_projection import VesselProjection
    from vessel_reconstruction.domain.vessel_geometry_2d import VesselGeometry2D
    from vessel_reconstruction.domain.vessel_branch_2d import VesselBranch2D
    from vessel_reconstruction.methods.geometric.reconstruction import GeometricReconstruction

    scene, truth, _ = multibranch_scene
    source = truth["A"]
    points = source[0] + np.linspace(0., 1., 9)[:, None]*(source[-1]-source[0])
    projections = [VesselProjection(p.projection_id, p.camera,
                     VesselGeometry2D([VesselBranch2D("A", [p.camera.project(x) for x in points])]))
                   for p in scene.projections]
    short_scene = VesselScene("short", {}, projections)
    result = GeometricReconstruction(point_matcher_type="cross-validation").reconstruct_branch(short_scene, "A")
    np.testing.assert_allclose(result.centerline.points, points, atol=1e-8, rtol=0)
