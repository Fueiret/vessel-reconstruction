"""Regression tests for the geometry and validation fixes from the pre-commit review."""
import importlib
import pkgutil
import typing

import numpy as np
import pytest
import vessel_reconstruction as vr
from vessel_reconstruction.camera.camera import Camera
from vessel_reconstruction.domain.centerline_3d import Centerline3D
from vessel_reconstruction.domain.reconstructed_branch import ReconstructedBranch
from vessel_reconstruction.domain.reconstruction_result import ReconstructionResult, ReconstructedVesselTree
from vessel_reconstruction.domain.vessel_branch_2d import VesselBranch2D
from vessel_reconstruction.domain.vessel_geometry_2d import VesselGeometry2D
from vessel_reconstruction.domain.vessel_projection import VesselProjection
from vessel_reconstruction.geometry.curves import Line2D, SplineCenterline2D
from vessel_reconstruction.methods.depth_labeling_method.energy_optimizer import EnergyOptimizer
from vessel_reconstruction.methods.depth_labeling_method.reconstruction import DepthLabelingReconstructor
from vessel_reconstruction.methods.snake_method.snake_energy import SnakeEnergy


def test_imports_and_annotations():
    for module in pkgutil.walk_packages(vr.__path__, prefix=vr.__name__ + "."):
        importlib.import_module(module.name)
    assert "point2" in typing.get_type_hints(Line2D.find_from_points)


@pytest.mark.parametrize("z", [-100., 0., 100.])
@pytest.mark.parametrize("angle", [-.4, 0., .3])
def test_ray_direction_independent_of_camera_translation(z, angle):
    K = np.array([[800., 10., 320.], [0., 920., 240.], [0., 0., 1.]])
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    camera = Camera(K, R, np.array([11., -8., z]))
    for pixel in ([320., 240.], [420., 120.]):
        ray = camera.backproject_ray(pixel)
        assert (R @ ray.direction)[2] > 0
        np.testing.assert_allclose(ray.origin, -R.T @ camera.t, atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(ray.direction), 1., atol=1e-12)
        np.testing.assert_allclose(camera.project(ray.origin + 50.*ray.direction), pixel, atol=1e-9, rtol=0)
        x = camera.backproject_point_at_depth(pixel, 100.)
        np.testing.assert_allclose((R @ x + camera.t)[2], 100., atol=1e-10, rtol=0)
        assert (x-ray.origin) @ ray.direction > 0
        np.testing.assert_allclose(np.cross(x-ray.origin, ray.direction), 0., atol=1e-9)


@pytest.mark.parametrize("offset,scale", [(2., 1.), (-7., 2.5), (0., 100.)])
def test_spline_normalization_preserves_nonuniform_parameterization(offset, scale):
    t = np.array([0., .1, .65, 1.])
    points = np.array([[0.,0.], [1.,2.], [3.,3.], [5.,1.]])
    left, right = [1., 2., 1., 3.], [2., 1., 3., 2.]
    raw = offset + scale*t
    branch = VesselBranch2D("A", points, t_values=raw, left_distances=left, right_distances=right)
    actual = SplineCenterline2D(branch)
    expected = SplineCenterline2D(VesselBranch2D("A", points, t_values=t, left_distances=left, right_distances=right))
    np.testing.assert_allclose(actual.t_values, t, atol=1e-12)
    for value in np.linspace(0., 1., 23):
        a, b = actual.calculate_at_t(value), expected.calculate_at_t(value)
        np.testing.assert_allclose(a.coords, b.coords, atol=1e-10)
        assert a.dist_left == pytest.approx(b.dist_left)
        assert a.dist_right == pytest.approx(b.dist_right)
    np.testing.assert_array_equal(branch.t_values, raw)


def test_geometry_accepts_numpy_branch_collection(multibranch_scene):
    scene, _, _ = multibranch_scene
    branches = scene.projections[0].vessel_geometry_2d.branches
    assert VesselGeometry2D(np.array(branches, dtype=object)).branches == branches


@pytest.mark.parametrize("invalid", [None, "", "  ", 12])
def test_projection_id_validation(multibranch_scene, invalid):
    projection = multibranch_scene[0].projections[0]
    with pytest.raises(ValueError):
        VesselProjection(invalid, projection.camera, projection.vessel_geometry_2d)


@pytest.mark.parametrize("invalid", [None, "", "  ", 12])
def test_reconstructed_branch_id_validation(multibranch_scene, invalid):
    with pytest.raises(ValueError):
        ReconstructedBranch(invalid, Centerline3D(multibranch_scene[1]["A"]))


@pytest.mark.parametrize("invalid", [None, "", "  ", 12])
@pytest.mark.parametrize("field", ["scene_id", "method_id"])
def test_reconstruction_result_id_validation(multibranch_scene, invalid, field):
    branch = ReconstructedBranch("A", Centerline3D(multibranch_scene[1]["A"]))
    kwargs = dict(scene_id="scene", method_id="method", geometry=ReconstructedVesselTree([branch], None))
    kwargs[field] = invalid
    with pytest.raises(ValueError):
        ReconstructionResult(**kwargs)


@pytest.mark.parametrize("fault,error", [("none", ValueError), ("empty", ValueError), ("wrong_type", TypeError), ("duplicate", ValueError), ("topology", TypeError)])
def test_reconstructed_tree_validation(multibranch_scene, fault, error):
    branch = ReconstructedBranch("A", Centerline3D(multibranch_scene[1]["A"]))
    branches, topology = [branch], None
    if fault == "none":
        branches = None
    elif fault == "empty":
        branches = []
    elif fault == "wrong_type":
        branches = ["not a branch"]
    elif fault == "duplicate":
        branches = [branch, ReconstructedBranch("A", branch.centerline)]
    else:
        topology = "not topology"
    with pytest.raises(error):
        ReconstructedVesselTree(branches, topology)


@pytest.mark.parametrize("labels,error", [([-1,0], ValueError), ([0,3], ValueError), ([0.,1.], TypeError), ([True,False], TypeError), ([0], ValueError), ([0,1,2], ValueError), ([[0],[1]], ValueError)])
def test_invalid_depth_labels(labels, error):
    method = DepthLabelingReconstructor(EnergyOptimizer())
    with pytest.raises(error):
        method._centerline_from_labels(np.zeros((2,3,3)), labels)


@pytest.mark.parametrize("labels", [[0,2], np.array([2,0],dtype=np.int32), np.array([1,1], dtype=np.uint64)])
def test_valid_depth_labels(labels):
    method = DepthLabelingReconstructor(EnergyOptimizer())
    candidates = np.arange(18).reshape(2,3,3)
    expected = np.array([candidates[i, label] for i, label in enumerate(labels)])
    np.testing.assert_array_equal(method._centerline_from_labels(candidates, labels), expected)


def test_snake_arraylike(multibranch_scene):
    scene, expected, _ = multibranch_scene
    energy = SnakeEnergy(scene, scene.projections, "A")
    points = expected["A"][::7]
    assert energy.evaluate(points.tolist()) == pytest.approx(energy.evaluate(points))


@pytest.mark.parametrize("invalid", [[[1,2,3]], [[1,2],[3,4],[5,6]], [[1,2,3],[1,2,3],[np.nan,2,3]], [1,2,3], [[1,2,3],[1,2,3],[np.inf,2,3]]])
def test_snake_energy_rejects_invalid_coordinates(multibranch_scene, invalid):
    scene, _, _ = multibranch_scene
    energy = SnakeEnergy(scene, scene.projections, "A")
    with pytest.raises(ValueError):
        energy.evaluate(invalid)
