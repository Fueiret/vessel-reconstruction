"""Independent energy oracle, local optimizer invariants, reprojection and pipeline."""
import itertools
import numpy as np
import pytest
from vessel_reconstruction.methods.depth_labeling_method.discrete_energy import DiscreteEnergy
from vessel_reconstruction.methods.depth_labeling_method.energy_optimizer import EnergyOptimizer
from vessel_reconstruction.methods.depth_labeling_method.depth_labeling_reconstructor import DepthLabelingReconstruction
from vessel_reconstruction.domain.vessel_branch_2d import VesselBranch2D
from vessel_reconstruction.domain.vessel_geometry_2d import VesselGeometry2D
from vessel_reconstruction.domain.vessel_projection import VesselProjection
from vessel_reconstruction.domain.vessel_scene import VesselScene


def manual_energy(e, labels):
    d=sum(float(e.unary_costs[i, labels[i]]) for i in range(len(labels)))
    s=sum(min(abs(int(labels[p])-int(labels[q])),cap) for (p,q),cap in zip(e.edges,e.edge_caps))
    return d+e.beta*s

@pytest.mark.parametrize('seed',range(12))
def test_energy_equals_independent_loop_oracle(seed):
    rng=np.random.default_rng(seed)
    n=int(rng.integers(2,10)); L=int(rng.integers(2,12))
    U=rng.uniform(0,30,(n,L))
    edges=np.array([(p,q) for p in range(n) for q in range(p+1,n) if rng.random()<.45],int).reshape(-1,2)
    caps=rng.uniform(.1,7.,len(edges))
    e=DiscreteEnergy(U,edges,caps,beta=float(rng.uniform(0,5)))
    for _ in range(4):
        labels=rng.integers(0,L,n)
        np.testing.assert_allclose(e.unary_term(labels),sum(U[i,l] for i,l in enumerate(labels)))
        np.testing.assert_allclose(e.evaluate(labels),manual_energy(e,labels),atol=1e-12)
        np.testing.assert_allclose(e.smoothness_term(labels),sum(min(abs(int(labels[p])-int(labels[q])),cap) for (p,q),cap in zip(edges,caps)))

@pytest.mark.parametrize('beta', [0.,1.,5.,20.])
def test_energy_constant_labels_zero_smoothness(beta):
    rng=np.random.default_rng(12)
    e=DiscreteEnergy(rng.random((5,4)),np.array([[0,1],[0,2],[2,3],[3,4]]),np.full(4,10.),beta)
    labels=np.full(5,2)
    assert e.smoothness_term(labels)==0.
    assert e.evaluate(labels)==pytest.approx(e.unary_term(labels))

@pytest.mark.parametrize('label_a,label_b,cap', [(0,0,4),(0,2,4),(0,12,3),(4,1,2)])
def test_pairwise_is_symmetric_and_truncated(label_a,label_b,cap):
    e=DiscreteEnergy(np.zeros((2,13)),np.array([[0,1]]),np.array([cap]),1.)
    expected=min(abs(label_a-label_b),cap)
    assert e.smoothness_term(np.array([label_a,label_b]))==expected
    assert e.smoothness_term(np.array([label_b,label_a]))==expected

@pytest.mark.parametrize('seed',range(12))
def test_icm_never_increases_energy_and_finishes_at_one_site_minimum(seed):
    rng=np.random.default_rng(seed+101)
    n=int(rng.integers(2,9)); L=int(rng.integers(2,8))
    U=rng.uniform(0,20,(n,L))
    edges=np.array([(i,j) for i in range(n) for j in range(i+1,n) if rng.random()<.35],int).reshape(-1,2)
    e=DiscreteEnergy(U,edges,rng.uniform(.1,7,len(edges)),float(rng.uniform(0,8)))
    result=EnergyOptimizer(max_iterations=100).minimize(e)
    assert result.shape==(n,)
    assert np.issubdtype(result.dtype,np.integer)
    assert np.all((0<=result)&(result<L))
    assert e.evaluate(result)<=e.evaluate(np.argmin(U,axis=1))+1e-8
    for p in range(n):
        for label in range(L):
            trial=result.copy();trial[p]=label
            assert e.evaluate(result)<=e.evaluate(trial)+1e-8
    np.testing.assert_array_equal(result,EnergyOptimizer().minimize(e))

@pytest.mark.parametrize('seed',range(5))
def test_icm_energy_at_least_bruteforce_global_min(seed):
    rng=np.random.default_rng(seed)
    U=rng.uniform(0,5,(4,3))
    e=DiscreteEnergy(U,np.array([[0,1],[1,2],[2,3]]),np.array([2.,2.,2.]),beta=2.)
    global_energy=min(e.evaluate(np.array(labels)) for labels in itertools.product(range(3),repeat=4))
    optimized=EnergyOptimizer().minimize(e)
    assert e.evaluate(optimized)>=global_energy-1e-10
    assert np.isfinite(global_energy)

@pytest.mark.parametrize('seed',range(5))
def test_chain_dynamic_programming_oracle_agrees_with_bruteforce(seed):
    rng=np.random.default_rng(seed)
    U=rng.random((5,3))*5
    caps=rng.uniform(1,3,4)
    beta=1.4
    edges=np.array([[0,1],[1,2],[2,3],[3,4]])
    e=DiscreteEnergy(U,edges,caps,beta)
    brute=min(e.evaluate(np.array(x)) for x in itertools.product(range(3),repeat=5))
    dp=U[0].copy()
    for p in range(1,5):
        transitions=dp[:,None]+beta*np.minimum(np.abs(np.arange(3)[:,None]-np.arange(3)[None,:]),caps[p-1])
        dp=U[p]+np.min(transitions,axis=0)
    np.testing.assert_allclose(dp.min(),brute,atol=1e-12)

@pytest.mark.parametrize('n,L',[(1,1),(1,4),(3,1),(7,4)])
def test_icm_degenerate_graph_and_one_label(n,L):
    e=DiscreteEnergy(np.arange(n*L,dtype=float).reshape(n,L),np.empty((0,2),int),np.array([]),beta=10.)
    np.testing.assert_array_equal(EnergyOptimizer().minimize(e),np.argmin(e.unary_costs,axis=1))

def test_icm_beta_zero_is_unary_argmin():
    rng=np.random.default_rng(10)
    U=rng.random((12,7))
    e=DiscreteEnergy(U,np.column_stack((np.arange(11),np.arange(1,12))),np.ones(11),beta=0.)
    np.testing.assert_array_equal(EnergyOptimizer().minimize(e),np.argmin(U,axis=1))

@pytest.mark.parametrize('label', [0,3,7])
def test_candidate_array_matches_reference_camera_ray(three_cameras,label):
    rec=DepthLabelingReconstruction(EnergyOptimizer(),min_depth=200.,dz=30.,num_depth_labels=9)
    pixels=np.array([[300.,210.],[400.,340.]])
    candidates=rec._build_depth_candidates(pixels,three_cameras[0])
    assert candidates.shape==(2,9,3)
    for p in range(2):
        np.testing.assert_allclose(three_cameras[0].project(candidates[p,label]),pixels[p])
        assert candidates[p,label,2]==pytest.approx(200+30*label)

def test_decode_uses_one_label_per_point():
    rec=DepthLabelingReconstruction(EnergyOptimizer())
    candidates=np.arange(4*5*3).reshape(4,5,3)
    labels=np.array([4,0,3,1])
    np.testing.assert_array_equal(rec._centerline_from_labels(candidates,labels),np.array([candidates[i,l] for i,l in enumerate(labels)]))

def test_neighbor_chain_has_correct_edges_and_caps():
    rec=DepthLabelingReconstruction(EnergyOptimizer(),smoothness_cap_labels=7.)
    edges,caps=rec._build_neighborhood(np.zeros((5,2)))
    np.testing.assert_array_equal(edges,[[0,1],[1,2],[2,3],[3,4]])
    np.testing.assert_array_equal(caps,[7.]*4)
    edges,caps=rec._build_neighborhood(np.zeros((1,2)))
    assert edges.shape==(0,2)
    assert caps.shape==(0,)

def test_unary_costs_zero_on_true_grid_candidate(make_scene,three_cameras,truth):
    scene=make_scene(truth,three_cameras)
    rec=DepthLabelingReconstruction(EnergyOptimizer(),min_depth=500.,dz=10.,num_depth_labels=8)
    reference=scene.projections[0]
    candidate=rec._build_depth_candidates(reference.vessel_geometry_2d.branches[0].centerline,reference.camera)
    costs=rec._build_unary_costs(scene,reference,candidate)
    assert costs.shape==(len(truth),8)
    for i,depth in enumerate(truth[:,2]):
        assert costs[i,round((depth-500)/10)]==pytest.approx(0.,abs=1e-9)
    assert np.all((costs>=0)&(costs<=rec.max_reprojection_error_px))

def test_unary_costs_match_manual_distance_multiple_views(make_scene,three_cameras,truth):
    scene=make_scene(truth,three_cameras)
    rec=DepthLabelingReconstruction(EnergyOptimizer(),min_depth=495.,dz=14.,num_depth_labels=4,max_reprojection_error_px=17.)
    ref=scene.projections[0]
    candidates=rec._build_depth_candidates(ref.vessel_geometry_2d.branches[0].centerline,ref.camera)
    actual=rec._build_unary_costs(scene,ref,candidates)
    expected=np.zeros_like(actual)
    for i in range(len(truth)):
        for l in range(4):
            point=candidates[i,l]
            penalties=[]
            for projection in scene.projections[1:]:
                uv=projection.camera.project(point)
                cl=projection.vessel_geometry_2d.branches[0].centerline
                penalties.append(min(np.min(np.linalg.norm(cl-uv,axis=1)),17.))
            expected[i,l]=np.mean(penalties)
    np.testing.assert_allclose(actual,expected,atol=1e-12)

def test_unary_nearest_of_all_secondary_branches(make_scene,three_cameras,truth):
    scene=make_scene(truth,three_cameras[:2])
    ref=scene.projections[0]; other=scene.projections[1]
    centerline=other.vessel_geometry_2d.branches[0].centerline
    shifted=centerline+np.array([350.,0.])
    new_geo=VesselGeometry2D([VesselBranch2D('wrong',shifted),VesselBranch2D('correct',centerline)])
    adjusted=VesselScene('s',{},[ref,VesselProjection('secondary',other.camera,new_geo)])
    rec=DepthLabelingReconstruction(EnergyOptimizer(),min_depth=500.,dz=10.,num_depth_labels=8)
    cands=rec._build_depth_candidates(ref.vessel_geometry_2d.branches[0].centerline,ref.camera)
    actual=rec._build_unary_costs(adjusted,ref,cands)
    assert actual[0,1]==pytest.approx(0.,abs=1e-8)

def test_reference_selection_and_scene_validation(make_scene,three_cameras,truth):
    scene=make_scene(truth,three_cameras)
    rec=DepthLabelingReconstruction(EnergyOptimizer())
    assert rec._select_reference_image(scene) is scene.projections[0]
    other=DepthLabelingReconstruction(EnergyOptimizer(),reference_projection_id='view_2')
    assert other._select_reference_image(scene) is scene.projections[2]
    assert rec._select_reference_branch(scene.projections[0]).branch_id=='main'
    with pytest.raises(ValueError): DepthLabelingReconstruction(EnergyOptimizer(),reference_projection_id='missing')._select_reference_image(scene)
    with pytest.raises(TypeError): rec._validate_scene(object())
    with pytest.raises(ValueError): rec._validate_scene(VesselScene('one',{},[scene.projections[0]]))

def test_depth_labeling_complete_result_and_identity(make_scene,three_cameras,truth):
    scene=make_scene(truth,three_cameras)
    rec=DepthLabelingReconstruction(EnergyOptimizer(),min_depth=500.,num_depth_labels=8,dz=10.,beta=0.)
    result=rec.reconstruct(scene)
    assert result.scene_id=='synthetic'
    assert result.method_id=='depth_labeling'
    assert result.geometry.branch_id=='main'
    np.testing.assert_allclose(result.geometry.centerline.points,truth,atol=1e-8)
    np.testing.assert_allclose(result.geometry.centerline.t_values,np.linspace(0,1,len(truth)))

def test_reconstruction_reference_id_not_first(make_scene,three_cameras,truth):
    scene=make_scene(truth,three_cameras)
    ref=scene.projections[1]
    z=np.array([(ref.camera.R@p+ref.camera.t)[2] for p in truth])
    assert np.allclose(z,np.arange(510,570,10))
    rec=DepthLabelingReconstruction(EnergyOptimizer(),reference_projection_id='view_1',min_depth=500.,num_depth_labels=8,dz=10.,beta=0.)
    result=rec.reconstruct(scene)
    np.testing.assert_allclose(result.geometry.centerline.points,truth,atol=1e-8)
