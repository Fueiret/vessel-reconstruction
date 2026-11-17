"""Boundary, copying, immutability and composition contracts of domain objects."""
import numpy as np
import pytest
from dataclasses import FrozenInstanceError
from vessel_reconstruction.domain.vessel_branch_2d import VesselBranch2D
from vessel_reconstruction.domain.centerline_3d import Centerline3D
from vessel_reconstruction.domain.cross_section_3d import CrossSection3D, CrossSectionsSet
from vessel_reconstruction.domain.reconstructed_branch import ReconstructedBranch
from vessel_reconstruction.domain.reconstruction_result import ReconstructionResult, ReconstructedVesselTree, VesselTopology3D
from vessel_reconstruction.domain.vessel_geometry_2d import VesselGeometry2D
from vessel_reconstruction.domain.vessel_projection import VesselProjection
from vessel_reconstruction.domain.vessel_scene import VesselScene
from vessel_reconstruction.domain.vessel_mesh import VesselMesh

P2 = [[0.,0.], [1.,2.], [3.,4.]]
P3 = [[0.,0.,0.], [1.,2.,3.], [3.,4.,5.]]

def branch(**overrides):
    args=dict(branch_id='main',centerline=P2)
    args.update(overrides)
    return VesselBranch2D(**args)

@pytest.mark.parametrize('bad', ['', ' ', None, 17])
def test_2d_branch_rejects_invalid_id(bad):
    with pytest.raises(ValueError): branch(branch_id=bad)

@pytest.mark.parametrize('bad', [[], [[1.,2.]], [[1.,2.,3.],[4.,5.,6.]], [1.,2.], [[0.,0.],[0.,0.]], [[0.,0.],[np.nan,1.]], [[0.,0.],[np.inf,1.]]])
def test_2d_branch_rejects_invalid_centerline(bad):
    with pytest.raises((ValueError,TypeError)): branch(centerline=bad)

@pytest.mark.parametrize('field', ['left_distances','right_distances'])
@pytest.mark.parametrize('bad', [[1.], [1.,2.], [1.,-1.,2.], [1.,np.inf,2.], [1.,np.nan,2.]])
def test_2d_branch_invalid_wall_widths(field,bad):
    with pytest.raises(ValueError): branch(**{field:bad})

@pytest.mark.parametrize('bad', [[0.,1.], [0.,0.5,0.5], [0.3,0.2,0.1], [0.,np.nan,1.], [0.,np.inf,1.]])
def test_2d_branch_bad_parameterization(bad):
    with pytest.raises(ValueError): branch(t_values=bad)

def test_2d_branch_defensive_copies_and_is_frozen():
    coords=np.array(P2)
    widths=np.array([2., 3., 4.])
    times=np.array([0., .25, 1.])
    obj=branch(centerline=coords,t_values=times,left_distances=widths,right_distances=widths)
    coords[0,0]=99.; widths[0]=99.;times[0]=99.
    assert obj.centerline[0,0]==0
    assert obj.left_distances[0]==2.
    assert obj.t_values[0]==0.
    assert obj.point_count==3
    for data in (obj.centerline,obj.t_values,obj.left_distances,obj.right_distances):
        assert data.flags.writeable is False
    with pytest.raises(FrozenInstanceError): obj.branch_id='x'

@pytest.mark.parametrize('bad', [[], [[0.,0.,0.]], [[0.,0.],[1.,1.]], [[0,0,0],[0,0,0]], [[0,0,0],[np.nan,1,2]], [[0,0,0],[np.inf,1,2]]])
def test_3d_centerline_bad_points(bad):
    with pytest.raises(ValueError): Centerline3D(points=bad)

@pytest.mark.parametrize('bad', [[0.], [0.,0.,1.], [0.,np.nan,1.], [1.,.5,0.]])
def test_3d_centerline_bad_parameters(bad):
    with pytest.raises(ValueError): Centerline3D(points=P3,t_values=bad)

def test_3d_centerline_copied_read_only():
    p=np.array(P3)
    t=np.array([0.,.4,1.])
    result=Centerline3D(points=p,t_values=t)
    p[:]=9;t[:]=9
    np.testing.assert_allclose(result.points,P3)
    np.testing.assert_allclose(result.t_values,[0.,.4,1.])
    assert not result.points.flags.writeable and not result.t_values.flags.writeable

@pytest.mark.parametrize('bad', [[0.,0.], [0.,np.nan,1.], [np.inf,0,0]])
def test_cross_section_bad_center(bad):
    with pytest.raises(ValueError): CrossSection3D(0.,bad,[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])

@pytest.mark.parametrize('bad', [[], [[0.,0.,0.],[1.,1.,1.]], [[0.,0.],[1.,1.],[2.,2.]], [[0.,0.,0.],[1.,1.,1.],[np.nan,0.,0.]]])
def test_cross_section_bad_contour(bad):
    with pytest.raises(ValueError): CrossSection3D(0.,[0.,0.,0.],bad)

@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_cross_section_nonfinite_time(bad):
    with pytest.raises(ValueError): CrossSection3D(bad,[0.,0.,0.],[[0,0,0],[1,0,0],[0,1,0]])

def section(t):
    return CrossSection3D(t,np.array([0.,0.,t]),np.array([[1.,0.,t],[0.,1.,t],[-1.,0.,t]]))

def test_cross_sections_sorted_and_immutable():
    result=CrossSectionsSet([section(0.),section(.5),section(1.)])
    assert isinstance(result.sections,tuple)
    assert len(result.sections)==3
    assert not result.sections[0].center_point.flags.writeable
    assert not result.sections[0].contour_points.flags.writeable

@pytest.mark.parametrize('bad', [[section(.5),section(.1)], [section(.5),section(.5)], [section(0.), None]])
def test_cross_sections_bad_sequence(bad):
    with pytest.raises(ValueError): CrossSectionsSet(bad)

def test_geometry_lookup_and_uniqueness():
    a=branch()
    b=branch(branch_id='side')
    geo=VesselGeometry2D([a,b])
    assert geo.branches==(a,b)
    assert geo.get_branch('side') is b
    assert geo.get_branch('missing') is None
    with pytest.raises(ValueError): VesselGeometry2D([])
    with pytest.raises(ValueError): VesselGeometry2D([a,a])
    with pytest.raises(TypeError): VesselGeometry2D([a,object()])

def test_scene_validation_and_identity(pinhole):
    a=VesselProjection('view',pinhole,VesselGeometry2D((branch(),)))
    scene=VesselScene('s',{},[a])
    assert scene.projections==(a,)
    assert scene.get_projections_count()==1
    with pytest.raises(ValueError): VesselScene('s',{},[])
    with pytest.raises(ValueError): VesselScene(' ',{},[a])
    with pytest.raises(ValueError): VesselScene('s',{},[a,a])
    with pytest.raises(TypeError): VesselScene('s',{},[a,object()])

@pytest.mark.parametrize('what,bad,exc', [
    ('projection_id',' ',ValueError), ('camera',object(),TypeError),
    ('vessel_geometry_2d',object(),TypeError)])
def test_projection_rejects_bad_parts(pinhole,what,bad,exc):
    params=dict(projection_id='a',camera=pinhole,vessel_geometry_2d=VesselGeometry2D((branch(),)))
    params[what]=bad
    with pytest.raises(exc): VesselProjection(**params)

@pytest.mark.parametrize('bad', [' ',''])
def test_reconstructed_branch_rejects_empty_id(bad):
    with pytest.raises(ValueError): ReconstructedBranch(bad,Centerline3D(P3))

@pytest.mark.parametrize('field,bad', [('centerline',object()),('cross_sections',object()),('mesh',object())])
def test_reconstructed_branch_rejects_bad_geometry(field,bad):
    values=dict(branch_id='main',centerline=Centerline3D(P3))
    values[field]=bad
    with pytest.raises(TypeError): ReconstructedBranch(**values)

def test_result_and_tree_composition():
    branch3=ReconstructedBranch('main',Centerline3D(P3))
    tree=ReconstructedVesselTree(branches=[branch3],topology=VesselTopology3D())
    assert tree.branches==(branch3,)
    assert ReconstructionResult('scene','depth_labeling',branch3).geometry is branch3
    assert ReconstructionResult('scene','depth_labeling',tree).geometry is tree
    with pytest.raises(ValueError): ReconstructedVesselTree([],VesselTopology3D())
    with pytest.raises(TypeError): ReconstructionResult('scene','method',object())
    with pytest.raises(ValueError): ReconstructionResult('','method',branch3)
    with pytest.raises(ValueError): ReconstructionResult('scene','',branch3)

def test_mesh_is_currently_a_data_container():
    mesh=VesselMesh(vertices=np.array(P3),faces=np.array([[0,1,2]]))
    assert mesh.vertices.shape==(3,3)
    assert mesh.faces.shape==(1,3)
