"""Integration contracts of the tree API and independent reconstruction of branches."""
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

from vessel_reconstruction.domain.reconstructed_branch import ReconstructedBranch
from vessel_reconstruction.domain.reconstruction_result import ReconstructionResult, ReconstructedVesselTree
from vessel_reconstruction.domain.vessel_branch_2d import VesselBranch2D
from vessel_reconstruction.domain.vessel_geometry_2d import VesselGeometry2D
from vessel_reconstruction.domain.vessel_projection import VesselProjection
from vessel_reconstruction.domain.vessel_scene import VesselScene
from vessel_reconstruction.methods.depth_labeling_method.energy_optimizer import EnergyOptimizer
from vessel_reconstruction.methods.depth_labeling_method.reconstruction import DepthLabelingReconstructor
from vessel_reconstruction.methods.geometric.reconstruction import GeometricReconstruction
from vessel_reconstruction.methods.snake_method.reconstruction import SnakeReconstruction
import vessel_reconstruction.methods.snake_method.reconstruction as snake_module


def depth_method():
    return DepthLabelingReconstructor(EnergyOptimizer(), min_depth=90., dz=5., num_depth_labels=7)


def assert_tree(result, scene, method_id, expected, atol=1e-8):
    assert isinstance(result, ReconstructionResult)
    assert isinstance(result.geometry, ReconstructedVesselTree)
    assert result.scene_id == scene.scene_id
    assert result.method_id == method_id
    assert result.geometry.topology is None
    assert tuple(b.branch_id for b in result.geometry.branches) == tuple(sorted(expected))
    for branch in result.geometry.branches:
        assert isinstance(branch, ReconstructedBranch)
        assert branch.cross_sections is None and branch.mesh is None
        assert not branch.centerline.points.flags.writeable
        np.testing.assert_allclose(branch.centerline.points, expected[branch.branch_id], atol=atol, rtol=0)


@pytest.mark.parametrize("branch_id,indices", [("A", (0,1,2,3)), ("B", (0,2)), ("C", (1,2,3))])
def test_scene_branch_selection_preserves_camera_order_and_other_branches(multibranch_scene, branch_id, indices):
    scene, _, _ = multibranch_scene
    assert scene.get_branch_ids() == ("A", "B", "C")
    selected = tuple(scene.projections[i] for i in indices)
    assert scene.get_projections_for_branch(branch_id) == selected
    branch_scene = scene.create_branch_scene(branch_id)
    assert branch_scene.projections == selected
    assert branch_scene.scene_metadata == scene.scene_metadata
    for original, actual in zip(selected, branch_scene.projections):
        assert actual is original
        assert actual.vessel_geometry_2d is original.vessel_geometry_2d
    assert scene.get_projections_count() == 4


def test_unknown_scene_branch(multibranch_scene):
    scene, _, _ = multibranch_scene
    assert scene.get_projections_for_branch("missing") == ()
    with pytest.raises(ValueError):
        scene.create_branch_scene("missing")


@pytest.mark.parametrize("matcher", ["greedy", "cross-validation"])
@pytest.mark.parametrize("filter_mode", [None, "RANSAC"])
def test_geometric_multibranch(multibranch_scene, matcher, filter_mode):
    scene, expected, _ = multibranch_scene
    method = GeometricReconstruction(point_matcher_type=matcher, point_filtering_mode=filter_mode)
    result = method.reconstruct(scene)
    assert_tree(result, scene, "geometric", expected)
    for branch in result.geometry.branches:
        separate = method.reconstruct_branch(scene, branch.branch_id)
        np.testing.assert_allclose(separate.centerline.points, branch.centerline.points, atol=1e-8, rtol=0)


@pytest.mark.parametrize("branch_id", ["A", "B", "C"])
def test_geometric_correspondence_camera_order(multibranch_scene, branch_id):
    scene, expected, _ = multibranch_scene
    subset = scene.create_branch_scene(branch_id)
    matches = GeometricReconstruction().find_corresponding_points(subset, branch_id)
    assert matches.shape == (15, subset.get_projections_count(), 2)
    for i, projection in enumerate(subset.projections):
        np.testing.assert_allclose(matches[:, i], projection.vessel_geometry_2d.get_branch(branch_id).centerline, atol=1e-8, rtol=0)


def test_depth_multibranch(multibranch_scene):
    scene, expected, _ = multibranch_scene
    method = depth_method()
    result = method.reconstruct(scene)
    assert_tree(result, scene, "depth_labeling", expected)
    for branch in result.geometry.branches:
        np.testing.assert_allclose(branch.centerline.t_values, np.linspace(0., 1., 15))
        separate = method.reconstruct_branch(scene, branch.branch_id)
        np.testing.assert_allclose(separate.centerline.points, branch.centerline.points, atol=1e-8, rtol=0)


@pytest.mark.parametrize("reference_id", ["camera_1", "camera_2", "camera_3"])
def test_depth_reference_for_branch_not_visible_on_first_camera(multibranch_scene, reference_id):
    scene, expected, _ = multibranch_scene
    result = depth_method().reconstruct_branch(scene, "C", reference_projection_id=reference_id)
    assert result.branch_id == "C"
    np.testing.assert_allclose(result.centerline.points, expected["C"], atol=1e-8, rtol=0)


@pytest.mark.parametrize("reference_id", ["camera_0", "missing", "", 123])
def test_depth_rejects_invalid_reference_for_branch(multibranch_scene, reference_id):
    scene, _, _ = multibranch_scene
    with pytest.raises(ValueError):
        depth_method().reconstruct_branch(scene, "C", reference_projection_id=reference_id)


def test_depth_branch_unary_cost_ignores_other_branches_and_unobserved_cameras(multibranch_scene):
    scene, _, _ = multibranch_scene
    method = depth_method()
    reference = scene.projections[0]
    pts = reference.vessel_geometry_2d.get_branch("B").centerline
    candidates = method._build_depth_candidates(pts, reference.camera)
    actual = method._build_unary_costs(scene, reference, candidates, branch_id="B")
    # Only camera_2 contains B besides the reference. Independent distance oracle.
    projection = scene.projections[2]
    xyz = candidates @ projection.camera.R.T + projection.camera.t
    uvw = xyz @ projection.camera.K.T
    pixels = uvw[..., :2] / uvw[..., 2:]
    observed = projection.vessel_geometry_2d.get_branch("B").centerline
    expected = np.minimum(np.linalg.norm(pixels[..., None, :] - observed, axis=-1).min(axis=-1), method.max_reprojection_error_px)
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("method_factory", [GeometricReconstruction, depth_method])
def test_tree_fails_if_one_branch_has_only_one_view(multibranch_scene, method_factory):
    scene, expected, _ = multibranch_scene
    first = scene.projections[0]
    lone = VesselBranch2D("Z", first.vessel_geometry_2d.get_branch("A").centerline + 100.)
    replacement = VesselProjection(first.projection_id, first.camera, VesselGeometry2D((*first.vessel_geometry_2d.branches, lone)))
    extended = VesselScene(scene.scene_id, scene.scene_metadata, (replacement, *scene.projections[1:]))
    method = method_factory()
    with pytest.raises(ValueError, match="at least two projections"):
        method.reconstruct(extended)
    branch = method.reconstruct_branch(extended, "A")
    np.testing.assert_allclose(branch.centerline.points, expected["A"], atol=1e-8, rtol=0)


@pytest.mark.parametrize("method_factory", [GeometricReconstruction, depth_method])
def test_tree_reconstruction_invariant_to_projection_order(multibranch_scene, method_factory):
    scene, expected, _ = multibranch_scene
    reversed_scene = VesselScene(scene.scene_id, scene.scene_metadata, tuple(reversed(scene.projections)))
    method = method_factory()
    result = method.reconstruct(reversed_scene)
    assert_tree(result, reversed_scene, method.method_id, expected)


def test_snake_multibranch_real_optimizer(multibranch_scene):
    scene, expected, anchors = multibranch_scene
    # The initial straight-line solution is already exact. Nonconvergence
    # status is allowed here, but tested explicitly in the warning contract below.
    method = SnakeReconstruction(num_snaxels=5, maxiter=10)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = method.reconstruct(scene, anchors)
    assert all("did not converge" in str(w.message) for w in caught)
    expected = {key: xyz[0] + np.linspace(0.,1.,5)[:,None]*(xyz[-1]-xyz[0]) for key, xyz in expected.items()}
    assert_tree(result, scene, "snake", expected, atol=1e-5)


@pytest.mark.parametrize("fault,error", [("missing", ValueError), ("wrong_type", TypeError), ("wrong_id", ValueError)])
def test_snake_rejects_incomplete_or_inconsistent_anchor_mapping(multibranch_scene, monkeypatch, fault, error):
    scene, _, anchors = multibranch_scene
    anchors = anchors.copy()
    if fault == "missing":
        del anchors["B"]
    elif fault == "wrong_type":
        anchors["B"] = object()
    else:
        anchors["B"] = anchors["A"]
    def must_not_run(*args, **kwargs):
        pytest.fail("Invalid tree input must be rejected before reconstruction")
    monkeypatch.setattr(SnakeReconstruction, "reconstruct_branch", must_not_run)
    with pytest.raises(error):
        SnakeReconstruction().reconstruct(scene, anchors)


def test_snake_forwards_parameters_and_reports_nonconvergence(multibranch_scene, monkeypatch):
    scene, expected, anchors = multibranch_scene
    captured = {}
    class SpyOptimizer:
        def __init__(self, **kwargs):
            captured["options"] = kwargs
        def minimize(self, initial_snake, energy, maxiter):
            captured["weights"] = energy.alpha, energy.beta, energy.gamma
            captured["views"] = tuple(p.projection_id for p in energy.selected_projections)
            captured["maxiter"] = maxiter
            return SimpleNamespace(points=lambda: initial_snake.points.copy(), success=False,
                                   scipy_result=SimpleNamespace(message="iteration budget"))
    monkeypatch.setattr(snake_module, "LBFGSBSnakeOptimizer", SpyOptimizer)
    method = SnakeReconstruction(alpha=2., beta=3., gamma=4., num_snaxels=7, maxfun=1234,
                                 ftol=1e-8, gtol=1e-9, eps=1e-6, maxls=12, maxiter=7)
    with pytest.warns(RuntimeWarning, match="did not converge.*iteration budget"):
        branch = method.reconstruct_branch(scene, anchors["B"])
    assert captured == {"options": dict(maxfun=1234, ftol=1e-8, gtol=1e-9, eps=1e-6, maxls=12),
                        "weights": (2., 3., 4.), "views": ("camera_0", "camera_2"), "maxiter": 7}
    assert branch.branch_id == "B"
    assert branch.centerline.points.shape == (7, 3)
    np.testing.assert_allclose(branch.centerline.points[[0, -1]], expected["B"][[0, -1]], atol=1e-8)
