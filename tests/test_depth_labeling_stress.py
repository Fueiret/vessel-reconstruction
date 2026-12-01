"""Small deterministic Monte Carlo regression tests with realistic 2D detection noise.

This is NOT a clinical accuracy benchmark. It prevents numerical failures and
large regressions on calibrated synthetic scenes; clinical data are separate.
"""
import numpy as np
import pytest
from vessel_reconstruction.camera.camera import Camera
from vessel_reconstruction.domain.vessel_branch_2d import VesselBranch2D
from vessel_reconstruction.domain.vessel_geometry_2d import VesselGeometry2D
from vessel_reconstruction.domain.vessel_projection import VesselProjection
from vessel_reconstruction.domain.vessel_scene import VesselScene
from vessel_reconstruction.methods.depth_labeling_method.reconstruction import DepthLabelingReconstructor
from vessel_reconstruction.methods.depth_labeling_method.energy_optimizer import EnergyOptimizer


def cameras(n):
    K=np.array([[850.,0.,320.],[0.,850.,240.],[0.,0.,1.]])
    views=[]
    for i in range(n):
        a=(i-(n-1)/2)*.08
        c,s=np.cos(a),np.sin(a)
        R=np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
        C=np.array([(i-(n-1)/2)*35.,0.,0.])
        views.append(Camera(K,R,-R@C))
    return views

def vessel_points(n):
    t=np.linspace(0.,1.,n)
    return np.column_stack((50.*(t-.5),9.*np.sin(1.2*t),520.+15.*t))

def noisy_scene(points,views,seed,noise_px):
    rng=np.random.default_rng(seed)
    projs=[]
    for i,cam in enumerate(views):
        uv=np.array([cam.project(p) for p in points])
        uv=uv+rng.normal(scale=noise_px,size=uv.shape)
        b=VesselBranch2D('main',uv,t_values=np.linspace(0.,1.,len(points)))
        projs.append(VesselProjection(str(i),cam,VesselGeometry2D((b,))))
    return VesselScene('noisy',{},projs)

@pytest.mark.parametrize('views', [2,3,5])
@pytest.mark.parametrize('noise_px', [0., .05, .2, .5])
@pytest.mark.parametrize('seed', [0,1,2])
def test_noisy_synthetic_pipeline_numerically_stable(views,noise_px,seed):
    points=vessel_points(12)
    scene=noisy_scene(points,cameras(views),seed,noise_px)
    rec=DepthLabelingReconstructor(EnergyOptimizer(),min_depth=500.,num_depth_labels=21,dz=3.,beta=.2)
    result=rec.reconstruct(scene)
    assert len(result.geometry.branches) == 1
    assert result.geometry.branches[0].branch_id == "main"
    recovered=result.geometry.branches[0].centerline.points
    assert recovered.shape==points.shape
    assert np.isfinite(recovered).all()
    assert np.linalg.norm(recovered-points,axis=1).mean()<20.
    assert result.geometry.branches[0].centerline.t_values is not None

@pytest.mark.parametrize('n_points,n_labels', [(2,2),(2,16),(30,2),(30,24),(75,48)])
def test_candidate_generation_shapes_scale_with_problem_size(n_points,n_labels):
    pts=np.column_stack((np.linspace(250.,400.,n_points),np.linspace(200.,300.,n_points)))
    cam=cameras(2)[0]
    rec=DepthLabelingReconstructor(EnergyOptimizer(),min_depth=500.,dz=2.,num_depth_labels=n_labels)
    arr=rec._build_depth_candidates(pts,cam)
    assert arr.shape==(n_points,n_labels,3)
    assert arr.dtype==np.float64
    assert np.isfinite(arr).all()
    for i in [0,n_points-1]:
        for l in [0,n_labels-1]:
            np.testing.assert_allclose(cam.project(arr[i,l]),pts[i],atol=1e-8)
