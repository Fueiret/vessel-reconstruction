"""Integration contracts: one reconstructor, multiple branches, selected cameras."""
from types import SimpleNamespace
import numpy as np
import pytest

import vessel_reconstruction.methods.snake_method.reconstruction as reconstruction_module
from vessel_reconstruction.domain.reconstructed_branch import ReconstructedBranch
from vessel_reconstruction.domain.reconstruction_result import ReconstructionResult
from vessel_reconstruction.methods.snake_method.correspondences import SnakeCorrespondences
from vessel_reconstruction.methods.snake_method.reconstruction import SnakeReconstruction


def test_only_requested_projections_returned_in_scene_order(scene,correspondence_factory):
    corr=correspondence_factory(scene,ids=["p2","p0"])
    selected=SnakeReconstruction()._prepare_input_data(scene,corr)
    assert [p.projection_id for p in selected] == ["p0","p2"]


def test_all_three_projections_selected_when_all_present(scene,correspondences):
    assert len(SnakeReconstruction()._prepare_input_data(scene,correspondences)) == 3


def test_unknown_projection_id_rejected_before_triangulation(scene):
    corr = SnakeCorrespondences("main", {"p0": np.zeros((2,2)), "missing": np.zeros((2,2))})
    with pytest.raises(ValueError,match="unknown|Unknown"):
        SnakeReconstruction()._prepare_input_data(scene,corr)


def test_branch_missing_on_selected_camera_rejected(scene_factory,correspondence_factory):
    scene = scene_factory(secondary_on={"p0","p2"})
    corr = correspondence_factory(scene,branch_id="secondary",ids=["p0","p2"])
    # same corresponding observations, but ask also for a camera without the branch
    data = dict(corr.points_by_projection)
    data["p1"] = data["p0"].copy()
    bad = SnakeCorrespondences("secondary",data)
    with pytest.raises(ValueError,match="secondary"):
        SnakeReconstruction()._prepare_input_data(scene,bad)


def test_unselected_camera_may_lack_the_branch(scene_factory,correspondence_factory):
    scene = scene_factory(secondary_on={"p0","p2"})
    corr=correspondence_factory(scene,branch_id="secondary",ids=["p0","p2"])
    selected=SnakeReconstruction()._prepare_input_data(scene,corr)
    assert [p.projection_id for p in selected] == ["p0","p2"]


@pytest.mark.parametrize("scene_data,corr_data", [(None,None), ("not a scene",None)])
def test_invalid_scene_argument_rejected(scene_data,corr_data,correspondences):
    with pytest.raises(TypeError):
        SnakeReconstruction()._prepare_input_data(scene_data,correspondences)


def test_invalid_correspondences_argument_rejected(scene):
    with pytest.raises(TypeError):
        SnakeReconstruction()._prepare_input_data(scene,{})


def test_reconstruction_preserves_branch_id_shape_and_camera_selection(
    scene_factory, correspondence_factory, monkeypatch
):
    scene=scene_factory(secondary_on={"p0","p2"})
    captured=[]
    def fake_optimize(self,initial_snake, energy,maxiter=150):
        captured.append((energy.branch_id,
                         tuple(p.projection_id for p in energy.selected_projections),
                         initial_snake.points.copy()))
        return SimpleNamespace(points=lambda: initial_snake.points.copy(),
                               succes=True, scipy_result=SimpleNamespace(success=True))
    monkeypatch.setattr(reconstruction_module.LBFGSBSnakeOptimizer,"minimize",fake_optimize)
    reconstructor=SnakeReconstruction()
    results=[]
    for branch,ids in (("secondary",["p2","p0"]),("main",["p0","p1","p2"])):
        corr=correspondence_factory(scene,branch_id=branch,ids=ids)
        result=reconstructor.reconstruct(scene,corr)
        results.append(result)
        assert isinstance(result,ReconstructionResult)
        assert isinstance(result.geometry,ReconstructedBranch)
        assert result.geometry.branch_id == branch
        assert result.geometry.centerline.points.shape == (100,3)
        assert np.isfinite(result.geometry.centerline.points).all()
    assert captured[0][0:2] == ("secondary",("p0","p2"))
    assert captured[1][0:2] == ("main",("p0","p1","p2"))
    assert results[0].geometry.branch_id != results[1].geometry.branch_id


def test_real_scipy_pipeline_two_out_of_three_cameras(
    scene_factory, correspondence_factory, monkeypatch, world_points
):
    scene=scene_factory(secondary_on={"p0","p2"})
    corr=correspondence_factory(scene,branch_id="secondary",ids=["p0","p2"])
    original = reconstruction_module.LBFGSBSnakeOptimizer
    class SmallBudgetOptimizer(original):
        def minimize(self,initial_snake,energy,maxiter=300):
            return super().minimize(initial_snake,energy,maxiter=1)
    monkeypatch.setattr(reconstruction_module,"LBFGSBSnakeOptimizer",SmallBudgetOptimizer)
    result=SnakeReconstruction().reconstruct(scene,corr)
    assert result.geometry.branch_id == "secondary"
    assert result.geometry.centerline.points.shape == (100,3)
    expected_ends=world_points[[0,-1]] + [4.,6.,0.]
    np.testing.assert_allclose(result.geometry.centerline.points[[0,-1]],expected_ends,atol=1e-6)


@pytest.mark.xfail(strict=True, reason="ReconstructionResult.diagnostic is still not populated")
def test_reconstruction_exposes_optimizer_diagnostics(scene,correspondences,monkeypatch):
    def fake_optimize(self,initial_snake,energy,maxiter=150):
        return SimpleNamespace(points=lambda: initial_snake.points.copy(),succes=False,
                               energies=np.array([1.,.5]),
                               scipy_result=SimpleNamespace(success=False,nit=1,nfev=10,
                                                             fun=.5,message="Reached budget"))
    monkeypatch.setattr(reconstruction_module.LBFGSBSnakeOptimizer,"minimize",fake_optimize)
    result=SnakeReconstruction().reconstruct(scene,correspondences)
    assert result.diagnostic is not None
    assert result.diagnostic.success is False
    assert result.diagnostic.function_evaluations == 10
