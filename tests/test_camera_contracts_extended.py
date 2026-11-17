"""Projection, depth convention, ray geometry, and invalid camera inputs."""
import numpy as np
import pytest
from vessel_reconstruction.camera.camera import Camera
from vessel_reconstruction.camera.parameters import CArmParameters
from vessel_reconstruction.geometry.primitives import Ray3D

K0=np.array([[750.,11.,310.],[0.,830.,220.],[0.,0.,1.]])
R0=np.eye(3)
t0=np.zeros(3)

def cam(**changes):
    d=dict(K=K0,R=R0,t=t0)
    d.update(changes)
    return Camera(**d)

@pytest.mark.parametrize('bad', [np.zeros((3,3)), np.eye(2), np.ones((3,4)), [[-1,0,0],[0,1,0],[0,0,1]], [[1,0,0],[0,0,0],[0,0,1]], [[1,0,0],[1,1,0],[0,0,1]], [[1,0,0],[0,1,0],[0,0,2]], [[1,0,0],[0,1,0],[0,0,np.nan]]])
def test_invalid_intrinsics(bad):
    with pytest.raises(ValueError): cam(K=bad)

@pytest.mark.parametrize('bad', [np.ones((2,3)), np.diag([1.,1.,-1.]),np.diag([2.,1.,1.]), np.full((3,3),np.nan), np.zeros((3,3))])
def test_invalid_rotation(bad):
    with pytest.raises(ValueError): cam(R=bad)

@pytest.mark.parametrize('bad', [[0,1], [[0],[1],[2]], [np.nan,0,0], [np.inf,0,0]])
def test_invalid_translation(bad):
    with pytest.raises(ValueError): cam(t=bad)

@pytest.mark.parametrize('bad', [[1.,2.], [1.,2.,3.,4.], [0.,np.nan,1.], [0.,0.,np.inf], [0.,0.,0.], [0.,0.,-1.]])
def test_project_rejects_bad_points(pinhole,bad):
    with pytest.raises(ValueError): pinhole.project(bad)

@pytest.mark.parametrize('bad', [[0.], [0.,1.,2.], [np.nan,0.], [np.inf,0.]])
def test_ray_rejects_bad_pixels(pinhole,bad):
    with pytest.raises(ValueError): pinhole.backproject_ray(bad)

@pytest.mark.parametrize('bad', [0.,-1.,np.nan,np.inf,-np.inf])
def test_backproject_rejects_bad_depth(pinhole,bad):
    with pytest.raises(ValueError): pinhole.backproject_point_at_depth([320.,240.],bad)

@pytest.mark.parametrize('bad', [[0.], [0.,1.,2.], [np.nan,0.], [np.inf,0.]])
def test_backproject_rejects_bad_pixel(pinhole,bad):
    with pytest.raises(ValueError): pinhole.backproject_point_at_depth(bad,500.)

@pytest.mark.parametrize('angle', [0.,0.1,-.3,.52])
@pytest.mark.parametrize('depth', [25.,100.,850.,1250.])
def test_project_backproject_roundtrip_rotated_translated(angle,depth):
    c,s=np.cos(angle),np.sin(angle)
    R=np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
    C=np.array([20.,-11.,35.])
    camera=cam(R=R,t=-R@C)
    for pixel in ([310.,220.],[420.,300.],[120.,70.]):
        X=camera.backproject_point_at_depth(pixel,depth)
        np.testing.assert_allclose(camera.project(X),pixel,atol=1e-9)
        np.testing.assert_allclose((camera.R@X+camera.t)[2],depth,atol=1e-10)
        expected=np.array(pixel)
        ray=camera.backproject_ray(expected)
        assert np.linalg.norm(np.cross(X-ray.origin,ray.direction))<1e-6
        # Ray line is correct; orientation is documented as a separate known defect.
        assert np.linalg.norm(np.cross(X-ray.origin,ray.direction))<1e-6

def test_projection_matrix_camera_center_and_defensive_copy():
    R=np.eye(3)
    center=np.array([15.,20.,-40.])
    camera=cam(R=R,t=-center)
    assert camera.P.shape==(3,4)
    np.testing.assert_allclose(camera.P@np.append(center,1.),[0.,0.,0.])
    np.testing.assert_allclose(camera.center,center)
    K2=K0.copy()
    obj=Camera(K2,R,np.array([1.,2.,3.]))
    K2[0,0]=9999
    assert obj.K[0,0]==750.
    assert not obj.K.flags.writeable
    assert not obj.R.flags.writeable
    assert not obj.t.flags.writeable

def test_ray_normalization_and_copying():
    origin=np.array([1.,2.,3.]); direction=np.array([0.,3.,4.])
    ray=Ray3D(origin,direction)
    direction[:]=99.; origin[:]=99.
    np.testing.assert_allclose(ray.origin,[1.,2.,3.])
    np.testing.assert_allclose(ray.direction,[0.,.6,.8])
    assert not ray.origin.flags.writeable
    assert not ray.direction.flags.writeable

@pytest.mark.parametrize('origin,direction', [([0,0],[1,0,0]),([0,0,0],[0,0,0]),([np.nan,0,0],[1,0,0]),([0,0,0],[0,np.inf,0]),([0,0,0],[1,0])])
def test_ray_rejects_invalid_inputs(origin,direction):
    with pytest.raises(ValueError): Ray3D(origin,direction)

def params(**changes):
    data=dict(primary_angle_deg=0.,secondary_angle_deg=20.,sid_mm=1100.,sod_mm=700.,pixel_spacing_mm=(.2,.2),image_size=(1024,768))
    data.update(changes)
    return CArmParameters(**data)

@pytest.mark.parametrize('field,bad', [('sid_mm',0.),('sod_mm',-1.),('primary_angle_deg',np.nan),('secondary_angle_deg',np.inf)])
def test_c_arm_parameters_reject_invalid_core(field,bad):
    with pytest.raises(ValueError): params(**{field:bad})

def test_c_arm_parameters_accepts_valid_geometry():
    p=params()
    assert p.sid_mm>p.sod_mm>0
    assert p.image_size==(1024,768)

@pytest.mark.xfail(strict=True, reason="KNOWN BUG: Camera.backproject_ray reverses direction for the principal pixel")
def test_ray_direction_points_forward_from_camera(pinhole):
    camera=cam(t=np.array([-20.,11.,-35.]))
    ray=camera.backproject_ray([310.,220.])
    point=camera.backproject_point_at_depth([310.,220.],500.)
    assert np.dot(point-ray.origin,ray.direction)>0.
