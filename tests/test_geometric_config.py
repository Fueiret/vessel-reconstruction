import pytest

from vessel_reconstruction.methods.geometric.reconstruction import (
    GeometricReconstruction,
)


def test_default_configuration_is_usable_without_mesh():
    # Arrange + Act: пользователь может создать метод без аргументов.
    method = GeometricReconstruction()

    # Assert: пока NURBS не проверен, основной сценарий — 3D-центральная линия.
    assert method.point_matcher_type in ("greedy", "cross-validation")
    assert method.build_mesh is False
    assert method.method_id == "geometric"


def test_invalid_matcher_is_rejected():
    with pytest.raises(ValueError, match="point_matcher_type"):
        GeometricReconstruction(point_matcher_type="not-a-matcher")


def test_invalid_filter_mode_is_rejected():
    with pytest.raises(ValueError, match="point_filtering_mode"):
        GeometricReconstruction(point_filtering_mode="unknown")


def test_explicit_matcher():
    method1 = GeometricReconstruction(
        point_matcher_type="cross-validation", build_mesh=False
    )
    method2 = GeometricReconstruction(point_matcher_type="greedy", build_mesh=False)

    assert method1.point_matcher_type == "cross-validation"
    assert method2.point_matcher_type == "greedy"
