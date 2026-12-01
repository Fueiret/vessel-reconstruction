"""Exact regression checks for the existing quadratic snake energy."""
import numpy as np
import pytest

from vessel_reconstruction.methods.snake_method.snake_energy import SnakeEnergy
from vessel_reconstruction.methods.snake_method.projection_dist import evaluate_projection_dist


def energy(scene, selected, **kwargs):
    return SnakeEnergy(scene=scene, selected_projections=tuple(selected), branch_id="main", **kwargs)


def manual_internal(points, alpha, beta):
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    second = np.diff(points, n=2, axis=0)
    return (alpha * np.sum((seg-seg.mean())**2)
            + beta * np.sum(second**2))


def manual_projection(points, projections, branch_id="main"):
    total = 0.0
    for p in projections:
        observed = p.vessel_geometry_2d.get_branch(branch_id).centerline
        projected = np.array([p.camera.project(x) for x in points])
        total += np.mean(evaluate_projection_dist(projected, observed))
    return total


def test_exact_synthetic_centerline_has_zero_external_energy(scene, world_points):
    e = energy(scene, scene.projections, alpha=0., beta=0., gamma=1.)
    assert e.evaluate(world_points) == pytest.approx(0., abs=1e-18)


def test_internal_energy_matches_independent_vectorized_formula(scene, world_points):
    alpha, beta = 0.25, 0.75
    e = energy(scene, scene.projections[:2], alpha=alpha, beta=beta, gamma=0.)
    np.testing.assert_allclose(e.evaluate(world_points), manual_internal(world_points, alpha, beta), rtol=1e-11, atol=1e-12)


def test_total_energy_is_weighted_sum_of_internal_and_external(scene, world_points):
    points = world_points.copy() + np.array([0.25, 0.5, 0.])
    a,b,g = 0.15, 0.28, 1.7
    expected = manual_internal(points, a,b) + g*manual_projection(points, scene.projections[:2])
    e = energy(scene, scene.projections[:2], alpha=a,beta=b,gamma=g)
    np.testing.assert_allclose(e.evaluate(points), expected, rtol=1e-11, atol=1e-11)


def test_unselected_camera_does_not_contribute(scene, world_points):
    points = world_points + [0.5,1.,0.]
    two = energy(scene, (scene.projections[0], scene.projections[2]), alpha=0.,beta=0.,gamma=1.)
    expected = manual_projection(points, (scene.projections[0], scene.projections[2]))
    np.testing.assert_allclose(two.evaluate(points), expected, atol=1e-12)
    three = energy(scene, scene.projections, alpha=0.,beta=0.,gamma=1.)
    assert three.evaluate(points) >= two.evaluate(points)


def test_selected_branch_absent_on_third_unselected_projection_is_allowed(scene_factory, world_points):
    scene = scene_factory(secondary_on={"p0","p2"})
    e = SnakeEnergy(scene=scene, selected_projections=(scene.projections[0],scene.projections[2]),
                    branch_id="secondary", alpha=0.,beta=0.,gamma=1.)
    shifted = world_points + [4.,6.,0.]
    assert e.evaluate(shifted) == pytest.approx(0., abs=1e-18)


def test_branch_missing_on_selected_camera_is_rejected(scene_factory):
    scene = scene_factory(secondary_on={"p0","p2"})
    with pytest.raises(ValueError, match="secondary"):
        SnakeEnergy(scene=scene, selected_projections=(scene.projections[0],scene.projections[1]),
                    branch_id="secondary")


@pytest.mark.parametrize("name,value", [(n,v) for n in ("alpha","beta","gamma")
                                  for v in (-1.,np.nan,np.inf)])
def test_invalid_energy_weights_rejected(scene, name, value):
    with pytest.raises(ValueError):
        energy(scene, scene.projections, **{name:value})


@pytest.mark.parametrize("name,value", [(n,v) for n in ("alpha","beta","gamma")
                                  for v in (True,"high",None)])
def test_non_numeric_weights_rejected(scene, name, value):
    with pytest.raises((TypeError, ValueError)):
        energy(scene, scene.projections, **{name:value})


def test_nonfinite_snaxels_fail_before_returning_energy(scene, world_points):
    p = world_points.copy()
    p[3, 0] = np.nan
    with pytest.raises((ValueError, TypeError)):
        energy(scene, scene.projections).evaluate(p)


@pytest.mark.parametrize("invalid_shape", [(5,2),(3,4),(0,3)])
def test_energy_invalid_snake_shapes_rejected(scene, invalid_shape):
    with pytest.raises((ValueError, TypeError, IndexError)):
        energy(scene, scene.projections).evaluate(np.zeros(invalid_shape))


def test_negative_depth_is_not_mapped_to_constant_penalty(scene, world_points):
    points = world_points.copy()
    points[4,2] = -10.
    with pytest.raises(ValueError):
        energy(scene, scene.projections).evaluate(points)
