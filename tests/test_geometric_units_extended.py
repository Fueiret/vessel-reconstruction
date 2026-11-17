"""Independent geometry, mesh, triangulation, matching and filter contracts."""
import numpy as np
import pytest
from vessel_reconstruction.geometry.curves import Line2D, CurvePoint2D, SplineCenterline2D
from vessel_reconstruction.domain.vessel_branch_2d import VesselBranch2D
from vessel_reconstruction.domain.centerline_3d import Centerline3D
from vessel_reconstruction.domain.cross_section_3d import CrossSectionsSet, CrossSection3D
from vessel_reconstruction.methods.geometric.mesh import VesselMeshReconstructor
from vessel_reconstruction.methods.geometric.triangulation import triangulate_point
from vessel_reconstruction.methods.geometric.epipolar import compute_fundamental_tensor
from vessel_reconstruction.methods.geometric.filtering import RANSACFilter
from vessel_reconstruction.methods.geometric.point_matcher import GreedyMatcher, CrossValidationMatcher
from vessel_reconstruction.methods.geometric.cross_section_builder import VesselCrossSectionBuilder

@pytest.mark.parametrize('bad', [[0.,0.,0.],[np.nan,0.,0.],[np.inf,0.,0.]])
def test_line_rejects_degenerate_normal(bad):
    with pytest.raises(ValueError): Line2D(*bad)

def test_line_from_points_and_vector():
    a=Line2D.find_from_points([1.,2.],[5.,2.])
    assert np.isclose(a.A**2+a.B**2,1.)
    for p in ([1.,2.],[5.,2.],[20.,2.]):
        assert abs(a.A*p[0]+a.B*p[1]+a.C)<1e-12
    b=Line2D.find_from_point_and_vector([1.,2.],[4.,0.])
    np.testing.assert_allclose(a.get_parameters(),b.get_parameters())

def test_line_from_epipolar_matrix():
    F=np.array([[0,0,0],[0,0,-1],[0,1,0]],float)
    line=Line2D.find_from_epipolar_geometry(F,[10.,20.])
    np.testing.assert_allclose([line.A,line.B],[0.,-1.])
    assert np.isclose(line.A*10+line.B*20+line.C,0.)
    line2=Line2D.find_from_epipolar_geometry(F,CurvePoint2D(np.array([10.,20.]),.5))
    np.testing.assert_allclose(line2.get_parameters(),line.get_parameters())

def test_spline_straight_segment_derivatives_and_intersection():
    branch=VesselBranch2D('straight',[[0.,0.],[1.,1.],[2.,2.],[3.,3.]],t_values=[0.,.25,.5,1.])
    sp=SplineCenterline2D(branch)
    for t in np.linspace(0,1,11):
        point=sp.calculate_at_t(t)
        assert point.coords.shape==(2,)
        assert point.coords[0]==pytest.approx(point.coords[1])
    line=Line2D.find_from_points([1.,-10.],[1.,10.])
    roots=sp.find_intersection_points(line)
    assert roots is not None and len(roots)==1
    np.testing.assert_allclose(roots[0].coords,[1.,1.],atol=1e-9)

def test_spline_closest_t_near_known_point():
    sp=SplineCenterline2D(VesselBranch2D('line',[[0.,0.],[1.,0.],[2.,0.],[3.,0.]]))
    assert sp.find_closest_t(np.array([1.5,1.]),num_samples=101)==pytest.approx(.5)

def rings(n=8, count=3):
    angles=np.linspace(0,2*np.pi,n,endpoint=False)
    return CrossSectionsSet(tuple(CrossSection3D(float(i),np.array([0.,0.,float(i)]),
        np.column_stack((np.cos(angles),np.sin(angles),np.full(n,float(i))))) for i in range(count)))

@pytest.mark.parametrize('n,count',[(3,2),(4,2),(8,3),(16,5)])
def test_mesh_topology_faces_no_out_of_bounds_and_closed_seam(n,count):
    mesh=VesselMeshReconstructor.create_tube_mesh(rings(n,count),close_caps=False)
    assert mesh.vertices.shape==(count*n,3)
    assert mesh.faces.shape==((count-1)*n*2,3)
    assert np.issubdtype(mesh.faces.dtype,np.integer)
    assert mesh.faces.min()>=0 and mesh.faces.max()<len(mesh.vertices)
    assert np.all(np.array([len(set(f))==3 for f in mesh.faces]))
    for ring in range(count-1):
        left=ring*n+n-1
        right=ring*n
        assert any(left in f and right in f for f in mesh.faces)

@pytest.mark.parametrize('n', [3,6,12])
def test_mesh_close_caps_flag_is_currently_ignored(n):
    secs=rings(n,3)
    mesh0=VesselMeshReconstructor.create_tube_mesh(secs,close_caps=False)
    mesh1=VesselMeshReconstructor.create_tube_mesh(secs,close_caps=True)
    np.testing.assert_array_equal(mesh0.faces,mesh1.faces)

@pytest.mark.parametrize('n', [0,1])
def test_mesh_requires_two_rings(n):
    with pytest.raises(ValueError): VesselMeshReconstructor.create_tube_mesh(rings(3,n))

def test_mesh_rejects_different_ring_resolutions():
    a=rings(5,1).sections[0]
    b=rings(8,1).sections[0]
    b=CrossSection3D(1.,b.center_point,b.contour_points)
    with pytest.raises(ValueError): VesselMeshReconstructor.create_tube_mesh(CrossSectionsSet((a,b)))

@pytest.mark.parametrize('noise_px', [0., .001, .1, .5])
def test_multiview_triangulation_has_bounded_residual(three_cameras,truth,noise_px):
    rng=np.random.default_rng(124)
    for point in truth:
        pixels=np.array([cam.project(point) for cam in three_cameras])
        pixels+=rng.normal(scale=noise_px,size=pixels.shape)
        x=triangulate_point(pixels,three_cameras)
        assert x is not None and x.shape==(3,) and np.isfinite(x).all()
        if noise_px==0:
            np.testing.assert_allclose(x,point,atol=1e-7)
        else:
            errors=np.array([np.linalg.norm(cam.project(x)-pixel) for cam,pixel in zip(three_cameras,pixels)])
            assert errors.mean()<4*noise_px

@pytest.mark.parametrize('index_to_omit', [0,1,2])
def test_triangulation_skips_missing_view(three_cameras,truth,index_to_omit):
    p=truth[0]
    pixels=np.array([c.project(p) for c in three_cameras])
    pixels[index_to_omit]=np.nan
    estimate=triangulate_point(pixels,three_cameras)
    np.testing.assert_allclose(estimate,p,atol=1e-6)

def test_triangulation_all_missing_and_bad_shape(three_cameras):
    assert triangulate_point(np.full((3,2),np.nan),three_cameras) is None
    with pytest.raises(ValueError): triangulate_point(np.zeros((2,2)),three_cameras)

@pytest.mark.parametrize('angle', [.1,.3,-.5])
def test_fundamental_constraints_three_views(three_cameras,truth,angle):
    cameras=three_cameras
    F=compute_fundamental_tensor(tuple(cameras))
    assert F.shape==(3,3,3,3)
    for i in range(3):
        np.testing.assert_allclose(F[i,i],np.zeros((3,3)))
        for j in range(i+1,3):
            np.testing.assert_allclose(F[j,i],F[i,j].T)
            for p in truth:
                pi=np.append(cameras[i].project(p),1.)
                pj=np.append(cameras[j].project(p),1.)
                assert abs(pj@F[i,j]@pi)<1e-6

def cp(t):
    return CurvePoint2D(np.array([t,0.]),float(t))

def greedy():
    # Only selection helpers are under test here; no real epipolar matrices needed.
    sp=SplineCenterline2D(VesselBranch2D('main',[[0.,0.],[1.,1.],[2.,2.]]))
    return GreedyMatcher((sp,sp),np.zeros((2,2,3,3)))

def test_greedy_candidate_initial_min_and_forward_monotonic():
    matcher=greedy()
    candidates=[cp(.6),cp(.1),cp(.5)]
    assert matcher._choose_best_candidate(candidates,None).t==.1
    assert matcher._choose_best_candidate(candidates,cp(.3)).t==.5
    assert matcher._choose_best_candidate(candidates,cp(.7)).t==.6

def test_cross_validation_initial_and_fallback_forward_reverse():
    matcher=CrossValidationMatcher(greedy().centerlines,np.zeros((2,2,3,3)))
    candidates=[cp(.2),cp(.6),cp(.9)]
    assert matcher._get_initial_point(candidates,True).t==.2
    assert matcher._get_initial_point(candidates,False).t==.9
    assert matcher._get_fallback_point(candidates,.55,True).t==.6
    assert matcher._get_fallback_point(candidates,.65,False).t==.6
    assert matcher._get_fallback_point(candidates,.0,False) is None

def test_filter_preserves_main_camera_and_input():
    n=17; x=np.arange(n,dtype=float)
    corr=np.zeros((n,2,2))
    corr[:,0,0]=x;corr[:,0,1]=3.*x
    corr[:,1,0]=x+5;corr[:,1,1]=2.*x+10
    before=corr.copy()
    result=RANSACFilter(poly_degree=1,max_trials=20,window_size=8).filter(corr,main_cam_idx=0,threshold_px=3.)
    np.testing.assert_array_equal(result[:,0],before[:,0])
    np.testing.assert_array_equal(corr,before)
    assert result.shape==before.shape

def test_filter_skips_insufficient_valid_samples():
    corr=np.full((5,2,2),np.nan)
    corr[:,0]=np.arange(10,dtype=float).reshape(5,2)
    result=RANSACFilter(poly_degree=3,max_trials=10,window_size=5).filter(corr)
    np.testing.assert_array_equal(result[:,0],corr[:,0])
    assert np.isnan(result[:,1]).all()

@pytest.mark.parametrize('angle', [0., .2, .8])
def test_basis_parallel_transport_preserves_orthogonality(angle):
    b=VesselCrossSectionBuilder(num_segments=8)
    t0=np.array([0.,0.,1.]);t1=np.array([np.sin(angle),0.,np.cos(angle)])
    u0,v0=b._compute_local_basis(t0)
    u1,v1=b._transport_basis(u0,v0,t0,t1)
    np.testing.assert_allclose([np.linalg.norm(u1),np.linalg.norm(v1)],[1.,1.],atol=1e-10)
    assert abs(u1@v1)<1e-10 and abs(u1@t1)<1e-10 and abs(v1@t1)<1e-10

@pytest.mark.parametrize('bad',[np.array([0.,0.,0.]), np.array([np.nan,0.,1.])])
def test_basis_invalid_tangent(bad):
    with pytest.raises(ValueError): VesselCrossSectionBuilder()._compute_local_basis(bad)

@pytest.mark.xfail(strict=True,reason="KNOWN DEFECT: windowed RANSAC does not remove this obvious injected outlier")
def test_filter_rejects_isolated_large_secondary_outlier():
    n=25
    x=np.arange(n,dtype=float)
    corr=np.zeros((n,2,2))
    corr[:,0,0]=x
    corr[:,0,1]=100.+x*.1
    corr[:,1,0]=20.+1.5*x
    corr[:,1,1]=10.+.4*x
    corr[12,1]=[400.,-300.]
    result=RANSACFilter(poly_degree=1,max_trials=50,window_size=16).filter(corr,main_cam_idx=0,threshold_px=5.)
    assert np.isnan(result[12,1]).all()
    np.testing.assert_array_equal(result[:,0],corr[:,0])
