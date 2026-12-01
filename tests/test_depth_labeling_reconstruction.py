import numpy as np
import pytest

from vessel_reconstruction.camera.camera import Camera
from vessel_reconstruction.domain.vessel_branch_2d import VesselBranch2D
from vessel_reconstruction.domain.vessel_geometry_2d import VesselGeometry2D
from vessel_reconstruction.domain.vessel_projection import VesselProjection
from vessel_reconstruction.domain.vessel_scene import VesselScene
from vessel_reconstruction.methods.depth_labeling_method.discrete_energy import (
    DiscreteEnergy,
)
from vessel_reconstruction.methods.depth_labeling_method.energy_optimizer import (
    EnergyOptimizer,
)
from vessel_reconstruction.methods.depth_labeling_method.reconstruction import (
    DepthLabelingReconstructor,
)


def camera(tx=0, ty=0, tz=0, angle=0):
    K = np.array([[850.0, 0.0, 320.0], [0.0, 850.0, 240.0], [0.0, 0.0, 1.0]])
    ca, sa = np.cos(angle), np.sin(angle)
    R = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]])
    C = np.array([tx, ty, tz], float)
    return Camera(K=K, R=R, t=-R @ C)


def scene_from_points(points, cameras):
    projs = []
    for i, cam in enumerate(cameras):
        uv = np.array([cam.project(x) for x in points])
        projs.append(
            VesselProjection(
                projection_id=f"view_{i}",
                camera=cam,
                vessel_geometry_2d=VesselGeometry2D(
                    branches=[
                        VesselBranch2D(
                            branch_id="main",
                            centerline=uv,
                            t_values=np.linspace(0, 1, len(uv)),
                        )
                    ]
                ),
            )
        )
    return VesselScene(scene_id="synthetic", scene_metadata={}, projections=projs)


def test_energy_known():
    energy = DiscreteEnergy(
        unary_costs=np.array([[0.0, 3.0, 8.0], [2.0, 0.0, 3.0], [7.0, 2.0, 0.0]]),
        edges=np.array([[0, 1], [1, 2]]),
        edge_caps=np.array([10.0, 10.0]),
        beta=4.0,
    )
    initial = np.argmin(energy.unary_costs, axis=1)
    assert energy.evaluate(initial) == 8.0
    result = EnergyOptimizer().minimize(energy)
    np.testing.assert_array_equal(result, [1, 1, 1])
    assert energy.evaluate(result) == 5.0


def test_energy_random_icm():
    rng = np.random.default_rng(42)
    for _ in range(80):
        n = int(rng.integers(2, 15))
        L = int(rng.integers(2, 10))
        unary = rng.uniform(0, 15, (n, L))
        edges = np.column_stack((np.arange(n - 1), np.arange(1, n)))
        if n > 3:
            edges = np.concatenate((edges, np.array([[0, n - 1]])), axis=0)
        caps = rng.uniform(0.5, 6.0, len(edges))
        beta = float(rng.uniform(0.1, 6.0))
        e = DiscreteEnergy(unary, edges, caps, beta)
        init = np.argmin(unary, axis=1)
        done = EnergyOptimizer().minimize(e)
        assert e.evaluate(done) <= e.evaluate(init) + 1e-8
        base = e.evaluate(done)
        for i in range(n):
            for l in range(L):
                changed = done.copy()
                changed[i] = l
                assert e.evaluate(changed) >= base - 1e-8


def test_camera_roundtrip():
    cam = camera(tx=50, ty=-12, tz=-100, angle=0.24)
    for depth in [100.0, 200.0, 800.0, 1000.0]:
        for pt in [[280, 190], [430, 360], [320, 240]]:
            X = cam.backproject_point_at_depth(pt, depth)
            np.testing.assert_allclose(cam.project(X), pt, atol=1e-9)
            np.testing.assert_allclose((cam.R @ X + cam.t)[2], depth, atol=1e-9)


def test_candidate_and_reconstruction_2_views():
    cams = [camera(), camera(tx=100, angle=-0.18)]
    pts = np.array(
        [[x, 20 + 0.5 * x, 600.0] for x in [-25.0, -15.0, -5.0, 5.0, 15.0, 25.0]]
    )
    scene = scene_from_points(pts, cams)
    rec = DepthLabelingReconstructor(
        EnergyOptimizer(), min_depth=400, num_depth_labels=31, dz=10, beta=1
    )
    result = rec.reconstruct(scene)
    assert len(result.geometry.branches) == 1
    assert result.geometry.branches[0].branch_id == "main"
    actual = result.geometry.branches[0].centerline.points
    print(
        "2views mean max",
        np.linalg.norm(actual - pts, axis=1).mean(),
        np.linalg.norm(actual - pts, axis=1).max(),
    )
    np.testing.assert_allclose(actual, pts, atol=1e-8)


def test_reconstruction_3views_vary_depth():
    cams = [camera(), camera(tx=120, angle=-0.2), camera(tx=-110, ty=10, angle=0.18)]
    labs = np.array([15, 15, 16, 16, 17, 17, 18])
    pts = np.array(
        [
            [x, 5 + 0.5 * x, 500 + 10 * int(l)]
            for x, l in zip([-24.0, -16.0, -8.0, 0.0, 8.0, 16.0, 24.0], labs)
        ]
    )
    scene = scene_from_points(pts, cams)
    rec = DepthLabelingReconstructor(
        EnergyOptimizer(), min_depth=500, num_depth_labels=32, dz=10, beta=1
    )
    result = rec.reconstruct(scene)
    assert len(result.geometry.branches) == 1
    assert result.geometry.branches[0].branch_id == "main"
    actual = result.geometry.branches[0].centerline.points
    print("3views rmse", np.sqrt(np.mean(np.sum((actual - pts) ** 2, axis=1))))
    np.testing.assert_allclose(actual, pts, atol=1e-8)
    np.testing.assert_allclose(
        result.geometry.branches[0].centerline.t_values, np.linspace(0, 1, len(pts))
    )


def test_invalid_secondary_point_is_capped():
    cams = [camera(), camera(tz=500, angle=0)]
    pts = np.array([[-10.0, 0.0, 700.0], [0.0, 2.0, 700.0], [10.0, 4.0, 700.0]])
    scene = scene_from_points(pts, cams)
    rec = DepthLabelingReconstructor(
        EnergyOptimizer(), min_depth=100, num_depth_labels=7, dz=100
    )
    ref = scene.projections[0]
    cands = rec._build_depth_candidates(
        ref.vessel_geometry_2d.branches[0].centerline, ref.camera
    )
    unary = rec._build_unary_costs(scene, ref, cands)
    assert unary.shape == (3, 7)
    assert np.all(unary[:, 0] == rec.max_reprojection_error_px)
    assert np.all(np.isfinite(unary))


def test_beta_argument_is_respected():
    rec = DepthLabelingReconstructor(EnergyOptimizer(), beta=3.5)
    assert rec.beta == 3.5


def test_nonfinite_depth_rejected():
    cam = camera()
    with pytest.raises(ValueError):
        cam.backproject_point_at_depth(np.array([320.0, 240.0]), float("nan"))


def test_missing_no_neighborhood():
    e = DiscreteEnergy(
        unary_costs=np.array([[0.0, 3.0, 2.0]]),
        edges=np.empty((0, 2), dtype=int),
        edge_caps=np.empty(0),
        beta=1.0,
    )
    assert e.evaluate(np.array([0])) == 0.0
    assert EnergyOptimizer().minimize(e).tolist() == [0]
