"""Integration/metamorphic tests independent of a specific world coordinate frame."""
import numpy as np
import pytest
from vessel_reconstruction.camera.camera import Camera
from vessel_reconstruction.methods.depth_labeling_method.reconstruction import DepthLabelingReconstructor
from vessel_reconstruction.methods.depth_labeling_method.energy_optimizer import EnergyOptimizer
from vessel_reconstruction.methods.geometric.reconstruction import GeometricReconstruction
from vessel_reconstruction.domain.vessel_scene import VesselScene
from vessel_reconstruction.domain.vessel_branch_2d import VesselBranch2D
from vessel_reconstruction.domain.vessel_geometry_2d import VesselGeometry2D
from vessel_reconstruction.domain.vessel_projection import VesselProjection
from vessel_reconstruction.domain.centerline_3d import Centerline3D
from vessel_reconstruction.domain.reconstructed_branch import ReconstructedBranch

@pytest.mark.parametrize('angle', [0., .17, .43])
def test_rigid_world_change_does_not_change_projections(three_cameras,truth,angle):
    c,s=np.cos(angle),np.sin(angle)
    Q=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    b=np.array([30.,-25.,100.])
    transformed=(Q@truth.T).T+b
    new_cameras=[Camera(K=cam.K,R=cam.R@Q.T,t=cam.t-(cam.R@Q.T)@b) for cam in three_cameras]
    for p,pp in zip(truth,transformed):
        for cam,cam2 in zip(three_cameras,new_cameras):
            np.testing.assert_allclose(cam.project(p),cam2.project(pp),atol=1e-10)

@pytest.mark.parametrize('angle', [0., .25])
def test_depth_labeling_is_equivariant_to_world_rigid_change(three_cameras,truth,make_scene,angle):
    c,s=np.cos(angle),np.sin(angle)
    Q=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    b=np.array([10.,12.,30.])
    rotated=(Q@truth.T).T+b
    cams=[Camera(cam.K,cam.R@Q.T,cam.t-(cam.R@Q.T)@b) for cam in three_cameras]
    scene1=make_scene(truth,three_cameras)
    scene2=make_scene(rotated,cams)
    rec=DepthLabelingReconstructor(EnergyOptimizer(),min_depth=500.,dz=10.,num_depth_labels=9,beta=0.)
    baseline=rec.reconstruct(scene1).geometry.branches[0].centerline.points
    result=rec.reconstruct(scene2).geometry.branches[0].centerline.points
    np.testing.assert_allclose(result,(Q@baseline.T).T+b,atol=1e-8)

@pytest.mark.parametrize('beta', [0.,.25,1.,3.])
def test_reconstruction_has_small_error_for_clean_discrete_3view_scene(beta,three_cameras,truth,make_scene):
    scene=make_scene(truth,three_cameras)
    rec=DepthLabelingReconstructor(EnergyOptimizer(),beta=beta,min_depth=500.,dz=10.,num_depth_labels=9)
    result=rec.reconstruct(scene)
    assert len(result.geometry.branches) == 1
    assert result.geometry.branches[0].branch_id == "main"
    points=result.geometry.branches[0].centerline.points
    assert points.shape==truth.shape
    assert np.all(np.isfinite(points))
    rmse=np.sqrt(np.mean(np.sum((points-truth)**2,axis=1)))
    # Strong TV penalty can intentionally sacrifice exact geometry for equal depth labels.
    assert rmse < (1e-7 if beta<=1. else 12.)
    for camera in three_cameras:
        err=np.mean([np.linalg.norm(camera.project(a)-camera.project(b)) for a,b in zip(points,truth)])
        assert err < (1e-7 if beta<=1. else 20.)

@pytest.mark.parametrize('max_reprojection_error_px', [1.,3.,20.,50.])
def test_unary_cost_cap_is_respected(max_reprojection_error_px,three_cameras,truth,make_scene):
    scene=make_scene(truth,three_cameras)
    rec=DepthLabelingReconstructor(EnergyOptimizer(),max_reprojection_error_px=max_reprojection_error_px,min_depth=200.,dz=100.,num_depth_labels=10)
    ref=scene.projections[0]
    pts=ref.vessel_geometry_2d.branches[0].centerline
    costs=rec._build_unary_costs(scene,ref,rec._build_depth_candidates(pts,ref.camera))
    assert np.all(np.isfinite(costs))
    assert np.min(costs)>=0.
    assert np.max(costs)<=max_reprojection_error_px+1e-10


def test_geometric_pipeline_orchestrates_methods_without_mesh(make_scene,three_cameras,truth,monkeypatch):
    scene=make_scene(truth,three_cameras[:2])
    pipeline=GeometricReconstruction(point_matcher_type='greedy',build_mesh=False)
    matched=np.array([[camera.project(p) for camera in three_cameras[:2]] for p in truth])
    monkeypatch.setattr(pipeline,'find_corresponding_points',lambda sc,branch_id: matched)
    result=pipeline.reconstruct(scene)
    assert len(result.geometry.branches) == 1
    assert result.geometry.branches[0].branch_id == "main"
    assert result.method_id=='geometric'
    np.testing.assert_allclose(result.geometry.branches[0].centerline.points,truth,atol=1e-7)
    assert result.geometry.branches[0].cross_sections is None and result.geometry.branches[0].mesh is None


def test_geometric_tree_rejects_branches_seen_once(make_scene,three_cameras,truth):
    scene=make_scene(truth,three_cameras[:2])
    p0,p1=scene.projections
    b1=p1.vessel_geometry_2d.branches[0]
    other=VesselProjection('different',p1.camera,VesselGeometry2D([VesselBranch2D('wrong',b1.centerline)]))
    scene2=VesselScene('other',{},[p0,other])
    with pytest.raises(ValueError,match='at least two projections'):
        GeometricReconstruction().reconstruct(scene2)


def test_geometric_branch_allows_other_branches_in_view(make_scene,three_cameras,truth):
    scene=make_scene(truth,three_cameras[:2])
    p0,p1=scene.projections
    b0=p0.vessel_geometry_2d.branches[0]
    pnew=VesselProjection('new',p0.camera,VesselGeometry2D([b0,VesselBranch2D('other',b0.centerline+100.)]))
    scene2=VesselScene('multi',{},[pnew,p1])
    method = GeometricReconstruction()
    branch = method.reconstruct_branch(scene2, 'main')
    assert branch.branch_id == 'main'
    np.testing.assert_allclose(branch.centerline.points, truth, atol=1e-7)
    with pytest.raises(ValueError, match='at least two projections'):
        method.reconstruct(scene2)


def test_geometric_filter_mode_none_is_identity():
    pipeline=GeometricReconstruction(point_filtering_mode=None)
    arr=np.ones((5,2,2))
    result=pipeline.filter_centerline_points(arr,None)
    assert result is arr


def test_geometric_triangulated_centerline_requires_two_points(make_scene,three_cameras,truth):
    pipeline=GeometricReconstruction()
    scene=make_scene(truth,three_cameras[:2])
    pixels=np.array([[c.project(truth[0]) for c in three_cameras[:2]]])
    with pytest.raises(ValueError,match='Not enough'):
        pipeline.reconstruct_centerline(pixels,scene)


def test_reconstruction_result_is_independent_of_input_references(make_scene,three_cameras,truth):
    scene=make_scene(truth,three_cameras[:2])
    rec=DepthLabelingReconstructor(EnergyOptimizer(),min_depth=500.,dz=10.,num_depth_labels=9,beta=0.)
    result=rec.reconstruct(scene)
    assert len(result.geometry.branches) == 1
    assert result.geometry.branches[0].branch_id == "main"
    assert result.geometry.branches[0].centerline.points.flags.writeable is False
    assert result.scene_id==scene.scene_id


def test_energy_pipeline_uses_selected_branch_not_all_reference_branches(make_scene,three_cameras,truth):
    scene=make_scene(truth,three_cameras[:2])
    projection=scene.projections[0]
    main=projection.vessel_geometry_2d.branches[0]
    spare=VesselBranch2D('spare',main.centerline+np.array([200.,0.]))
    newref=VesselProjection('new',projection.camera,VesselGeometry2D((main,spare)))
    newscene=VesselScene('multi',{},[newref,scene.projections[1]])
    rec=DepthLabelingReconstructor(EnergyOptimizer(),min_depth=500.,dz=10.,num_depth_labels=9,beta=0.)
    branch=rec.reconstruct_branch(newscene, 'main')
    assert branch.branch_id=='main'
    np.testing.assert_allclose(branch.centerline.points,truth,atol=1e-8)
    with pytest.raises(ValueError, match='at least two projections'):
        rec.reconstruct(newscene)
