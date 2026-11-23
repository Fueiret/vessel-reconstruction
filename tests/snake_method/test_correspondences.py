"""Data contracts: SnakeCorrespondences owns validated, protected anchors."""
import numpy as np
import pytest
from vessel_reconstruction.methods.snake_method.correspondences import SnakeCorrespondences


def make_corr(points=None):
    pts = np.array([[10., 20.], [30., 40.], [50., 60.]]) if points is None else points
    return SnakeCorrespondences("main", {"p0": pts, "p1": pts.copy()})


def test_valid_correspondences_count_lookup_and_projection_order():
    c = make_corr()
    assert c.num_points == 3
    point = c.get_correspondence(1)
    assert list(point) == ["p0", "p1"]
    np.testing.assert_array_equal(point["p0"], [30., 40.])


@pytest.mark.parametrize("branch_id", ["", "   ", None, 5])
def test_bad_branch_id_rejected(branch_id):
    with pytest.raises((ValueError, TypeError)):
        SnakeCorrespondences(branch_id, {"p0": np.zeros((2,2)), "p1": np.ones((2,2))})


@pytest.mark.parametrize("mapping", [{}, {"p0": [[0.,0.],[1.,1.]]}, [], None])
def test_at_least_two_projections_and_mapping_type(mapping):
    with pytest.raises((TypeError, ValueError)):
        SnakeCorrespondences("main", mapping)


@pytest.mark.parametrize("bad_key", ["", " ", 7, None])
def test_projection_ids_must_be_nonempty_strings(bad_key):
    with pytest.raises((ValueError, TypeError)):
        SnakeCorrespondences("main", {"p0": np.zeros((2,2)), bad_key: np.zeros((2,2))})


def test_whitespace_equivalent_projection_ids_rejected():
    with pytest.raises(ValueError, match="unique"):
        SnakeCorrespondences("main", {"p0": np.zeros((2,2)), " p0 ": np.zeros((2,2))})


@pytest.mark.parametrize("shape", [(3,), (3,3), (3,1), (0,2), (1,2), (2,2,1)])
def test_invalid_observation_shape_rejected(shape):
    with pytest.raises(ValueError):
        make_corr(np.zeros(shape))


def test_inconsistent_anchor_count_rejected_with_projection_id():
    with pytest.raises(ValueError, match="p1"):
        SnakeCorrespondences("main", {"p0": np.zeros((2,2)), "p1": np.zeros((3,2))})


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_coordinates_rejected(bad):
    pts = np.array([[1., 2.], [3., bad]])
    with pytest.raises(ValueError, match="finite"):
        make_corr(pts)


def test_nonnumeric_coordinates_rejected():
    with pytest.raises((ValueError, TypeError)):
        make_corr([["foo", "bar"], ["x", "y"]])


def test_defensive_copies_and_readonly_storage():
    a = np.array([[1.,2.],[3.,4.]])
    mapping = {"p0": a, "p1": a.copy()}
    c = SnakeCorrespondences("main", mapping)
    a[0,0] = 999
    mapping["p1"][0,0] = 999
    assert c.points_by_projection["p0"][0,0] == 1
    assert c.points_by_projection["p1"][0,0] == 1
    with pytest.raises((TypeError, AttributeError)):
        c.points_by_projection["p2"] = np.zeros((2,2))
    with pytest.raises(ValueError):
        c.points_by_projection["p0"][0,0] = 999
    exposed = c.get_correspondence(0)
    exposed["p0"][0] = 777
    assert c.get_correspondence(0)["p0"][0] == 1


@pytest.mark.parametrize("bad_index", [-1, 3, 100])
def test_out_of_range_anchor_index_is_indexerror(bad_index):
    with pytest.raises(IndexError):
        make_corr().get_correspondence(bad_index)


@pytest.mark.parametrize("bad_index", [1.5, "0", None, True, False])
def test_anchor_index_must_be_integer(bad_index):
    with pytest.raises(TypeError):
        make_corr().get_correspondence(bad_index)
