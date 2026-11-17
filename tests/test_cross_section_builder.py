import numpy as np
import pytest

from vessel_reconstruction.methods.geometric.cross_section_builder import (
    VesselCrossSectionBuilder,
)


@pytest.fixture
def builder():
    return VesselCrossSectionBuilder(num_segments=32)


@pytest.mark.parametrize(
    "tangent",
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 2.0, 3.0],
    ],
)
def test_local_basis_is_orthonormal(builder, tangent):
    tangent = np.asarray(tangent, dtype=float)
    u_axis, v_axis = builder._compute_local_basis(tangent)
    unit_tangent = tangent / np.linalg.norm(tangent)

    assert u_axis.shape == (3,)
    assert v_axis.shape == (3,)
    assert np.all(np.isfinite(u_axis))
    assert np.all(np.isfinite(v_axis))

    basis = np.column_stack((unit_tangent, u_axis, v_axis))
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)


@pytest.mark.parametrize("num_segments", [0, 1, 2, -1])
def test_num_segments_too_small(num_segments):
    with pytest.raises(ValueError, match="num_segments"):
        VesselCrossSectionBuilder(num_segments=num_segments)


@pytest.mark.parametrize("num_segments", [3.5, True, "32"])
def test_num_segments_wrong_type(num_segments):
    with pytest.raises(TypeError, match="num_segments"):
        VesselCrossSectionBuilder(num_segments=num_segments)


@pytest.mark.parametrize("alpha", [-0.1, np.nan, np.inf])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError, match="alpha"):
        VesselCrossSectionBuilder(alpha=alpha)


@pytest.mark.parametrize("tangent", [[0, 0, 0], [np.nan, 0, 1], [np.inf, 0, 1], [1, 2]])
def test_invalid_tangent(tangent):
    builder = VesselCrossSectionBuilder()
    with pytest.raises(ValueError, match="tangent"):
        builder._compute_local_basis(np.asarray(tangent, dtype=float))


def test_invalid_center_point():
    builder = VesselCrossSectionBuilder()
    with pytest.raises(ValueError, match="center_point"):
        builder._build_cross_section([np.nan, 0, 0], np.empty((0, 3)), [0, 1, 0], [1, 0, 0], [0, 0, 1])


def test_invalid_wall_points_shape():
    builder = VesselCrossSectionBuilder()
    with pytest.raises(ValueError, match="wall_points_3d"):
        builder._build_cross_section([0, 0, 0], [[1, 0]], [0, 1, 0], [1, 0, 0], [0, 0, 1])


def test_zero_mean_radius_is_rejected():
    builder = VesselCrossSectionBuilder()
    with pytest.raises(ValueError, match="Mean wall radius"):
        builder._create_initial_control_points(np.zeros((4, 2)))


def test_control_directions_reject_nonfinite_points():
    builder = VesselCrossSectionBuilder()
    with pytest.raises(ValueError, match="ctrl_points"):
        builder._compute_control_directions([[1.0, 0.0], [np.nan, 1.0]])


def test_control_directions_reject_zero_point():
    builder = VesselCrossSectionBuilder()
    with pytest.raises(ValueError, match="non-zero radii"):
        builder._compute_control_directions([[1.0, 0.0], [0.0, 0.0]])


def test_fallback_y_axis_is_finite():
    builder = VesselCrossSectionBuilder(num_segments=32)
    contour = builder._build_cross_section([0, 0, 0], np.empty((0, 3)), [0, 1, 0], [1, 0, 0], [0, 0, 1])
    assert contour.shape == (32, 3)
    assert np.all(np.isfinite(contour))
    np.testing.assert_allclose(np.linalg.norm(contour, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(contour[:, 1], 0.0, atol=1e-12)


def test_fallback_cross_section_geometry():
    builder = VesselCrossSectionBuilder()

    center = np.array([10.0, 20.0, 30.0])
    tangent = np.array([0.0, 0.0, 1.0])

    contour = builder._build_cross_section(
        center_point_3d=center,
        true_points_3d=np.empty((0, 3)),
        tangent=tangent,
        u_axis=builder._compute_local_basis(tangent)[0],
        v_axis=builder._compute_local_basis(tangent)[1],
    )

    assert contour.shape == (32, 3)
    assert np.all(np.isfinite(contour))

    vectors = contour - center
    np.testing.assert_allclose(
        vectors @ tangent,
        np.zeros(32),
        atol=1e-10,
    )

    radius = np.linalg.norm(vectors, axis=1)
    np.testing.assert_allclose(
        radius,
        np.ones(32),
        atol=1e-10,
    )


def test_fallback_cross_section_along_y_axis():
    builder = VesselCrossSectionBuilder(num_segments=32)

    center = np.array([0.0, 0.0, 0.0])
    tangent = np.array([0.0, 1.0, 0.0])

    contour = builder._build_cross_section(
        center_point_3d=center,
        true_points_3d=np.empty((0, 3)),
        tangent=tangent,
        u_axis=builder._compute_local_basis(tangent)[0],
        v_axis=builder._compute_local_basis(tangent)[1],
    )

    assert contour.shape == (32, 3)
    assert np.all(np.isfinite(contour))


def test_nurbs_configuration_consistency():
    builder = VesselCrossSectionBuilder()

    assert len(builder.base_ctrl_points) == builder.N_ctrls

    assert len(builder.weights) == builder.N_ctrls

    assert len(builder.knotvector) == (builder.N_ctrls + builder.degree + 1)


@pytest.mark.parametrize(
    "tangent",
    [
        [0.0, 0.0, 0.0],
        [np.nan, 0.0, 1.0],
        [np.inf, 0.0, 1.0],
        [1.0, 2.0],
    ],
)
def test_local_basis_rejects_invalid_tangent(builder, tangent):
    with pytest.raises(ValueError):
        builder._compute_local_basis(np.asarray(tangent, dtype=float))


@pytest.mark.parametrize("num_segments", [8, 16, 32, 64])
def test_fallback_contour_is_unit_circle(num_segments):
    builder = VesselCrossSectionBuilder(num_segments=num_segments)
    contour = builder._compute_fallback_contour()

    assert contour.shape == (num_segments, 2)
    assert np.all(np.isfinite(contour))
    np.testing.assert_allclose(
        np.linalg.norm(contour, axis=1), np.ones(num_segments), atol=1e-12
    )
    assert not np.allclose(contour[0], contour[-1])


def test_local_to_world_coordinates_round_trip(builder):
    center = np.array([10.0, -3.0, 7.0])
    u_axis, v_axis = builder._compute_local_basis(np.array([1.0, 2.0, 3.0]))
    expected_local = np.array([[2.0, 0.0], [0.0, -4.0], [-1.0, 3.0]])

    wall_points_3d = builder._to_world_coordinates(
        expected_local, center, u_axis, v_axis
    )
    actual_local = builder._to_local_coordinates(center, wall_points_3d, u_axis, v_axis)

    assert wall_points_3d.shape == (3, 3)
    np.testing.assert_allclose(actual_local, expected_local, atol=1e-12)


def test_initial_control_points_scale_with_mean_wall_radius(builder):
    wall_points = np.array([[2.0, 0.0], [0.0, 4.0], [-6.0, 0.0]])
    control_points = builder._create_initial_control_points(wall_points)

    assert control_points.shape == (builder.N_ctrls, 2)
    np.testing.assert_allclose(control_points, builder.base_ctrl_points * 4.0)
    np.testing.assert_allclose(control_points[0], control_points[-1])


def test_nurbs_contour_for_circle():
    pytest.importorskip("geomdl", reason="Optional NURBS dependency")
    builder = VesselCrossSectionBuilder(num_segments=64)

    radius = 5.0

    angles = np.linspace(
        0.0,
        2 * np.pi,
        8,
        endpoint=False,
    )

    wall_points_2d = np.column_stack(
        (
            radius * np.cos(angles),
            radius * np.sin(angles),
        )
    )

    contour = builder._build_nurbs_contour(wall_points_2d)

    assert contour.shape == (64, 2)
    assert np.all(np.isfinite(contour))

    reconstructed_radii = np.linalg.norm(contour, axis=1)

    np.testing.assert_allclose(
        reconstructed_radii,
        radius,
        atol=0.1,
    )


def test_nurbs_optimization_reduces_error_for_ellipse():
    pytest.importorskip("geomdl", reason="Optional NURBS dependency")
    from geomdl import NURBS

    builder = VesselCrossSectionBuilder(
        num_segments=64,
        alpha=0.02,
    )

    angles = np.linspace(
        0.0,
        2 * np.pi,
        16,
        endpoint=False,
    )

    wall_points_2d = np.column_stack(
        (
            8.0 * np.cos(angles),
            4.0 * np.sin(angles),
        )
    )

    # Начальная NURBS
    initial_control_points = builder._create_initial_control_points(wall_points_2d)

    initial_curve = NURBS.Curve()
    initial_curve.degree = builder.degree
    initial_curve.ctrlpts = initial_control_points.tolist()
    initial_curve.weights = builder.weights
    initial_curve.knotvector = builder.knotvector

    u_values = builder._compute_u_points(wall_points_2d)

    initial_points = np.array([initial_curve.evaluate_single(u) for u in u_values])

    error_before = np.linalg.norm(
        wall_points_2d - initial_points,
        axis=1,
    ).mean()

    # Оптимизированный контур
    optimized_contour = builder._build_nurbs_contour(wall_points_2d)

    assert optimized_contour.shape == (64, 2)
    assert np.all(np.isfinite(optimized_contour))

    # Приближённо сравниваем измерения с ближайшими
    # точками дискретизированного контура
    distances = np.linalg.norm(
        wall_points_2d[:, None, :] - optimized_contour[None, :, :],
        axis=2,
    )

    error_after = distances.min(axis=1).mean()

    assert error_after < error_before


def test_nurbs_jacobian_matches_finite_differences():
    pytest.importorskip("geomdl", reason="Optional NURBS dependency")
    from geomdl import NURBS

    builder = VesselCrossSectionBuilder()
    eps = 1e-6

    wall_points_2d = np.array(
        [
            [5.0, 0.0],
            [3.0, 4.0],
            [0.0, 5.0],
            [-4.0, 3.0],
            [-5.0, 0.0],
            [0.0, -5.0],
        ]
    )

    control_points = builder._create_initial_control_points(wall_points_2d)
    directions = builder._compute_control_directions(control_points)

    u_values = builder._compute_u_points(wall_points_2d)
    num_measurements = len(u_values)

    basis_matrix = builder._calculate_nurbs_basis_matrix(u_values)

    closed_basis = basis_matrix[:, :-1].copy()
    closed_basis[:, 0] += basis_matrix[:, -1]

    jacobian_tensor = closed_basis[:, :, None] * directions[:-1][None, :, :]

    jacobian = jacobian_tensor.transpose(0, 2, 1).reshape(
        2 * num_measurements,
        builder.N_ctrls - 1,
    )

    def evaluate_curve(ctrlpts):
        curve = NURBS.Curve()
        curve.degree = builder.degree
        curve.ctrlpts = ctrlpts.tolist()
        curve.weights = builder.weights
        curve.knotvector = builder.knotvector

        return np.array([curve.evaluate_single(u) for u in u_values]).ravel()

    base_values = evaluate_curve(control_points)

    numerical_jacobian = np.zeros_like(jacobian)

    for i in range(builder.N_ctrls - 1):
        perturbed = control_points.copy()

        perturbed[i] += eps * directions[i]

        if i == 0:
            perturbed[-1] += eps * directions[-1]

        perturbed_values = evaluate_curve(perturbed)

        numerical_jacobian[:, i] = (perturbed_values - base_values) / eps

    np.testing.assert_allclose(
        jacobian,
        numerical_jacobian,
        rtol=1e-5,
        atol=1e-6,
    )
