import json

import numpy as np
import pytest

from vessel_reconstruction.infrastructure.io.scene_loader import SceneLoader


@pytest.fixture
def legacy_scene_data():
    K = np.array([[800.0, 0.0, 320.0], [0.0, 810.0, 240.0], [0.0, 0.0, 1.0]])
    R = np.eye(3)
    payload = {"cameras": {"count": 2}, "vessels_2d": {}}

    for index, translation in ((1, [0.0, 0.0, 100.0]), (2, [20.0, 0.0, 110.0])):
        t = np.array(translation)
        P = K @ np.column_stack((R, t))
        key = f"camera_{index}"
        payload["cameras"][key] = {
            "K": K.tolist(),
            "R": R.tolist(),
            "t": t.tolist(),
            "P": P.tolist(),
        }
        payload["vessels_2d"][key] = {
            "points": [
                [10.0 + index, 20.0],
                [11.0 + index, 23.0],
                [15.0 + index, 27.0],
            ],
            "dist_left": [1.0, 2.0, 3.0],
            "dist_right": [4.0, 5.0, 6.0],
        }
    return payload


def save_scene(tmp_path, data, filename="example_scene.json"):
    path = tmp_path / filename
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_load_two_projections_and_preserve_all_geometry(tmp_path, legacy_scene_data):
    scene = SceneLoader().load(save_scene(tmp_path, legacy_scene_data))

    assert scene.scene_id == "example_scene"
    assert scene.scene_metadata == {}
    assert scene.get_projections_count() == 2
    assert [p.projection_id for p in scene.projections] == ["camera_1", "camera_2"]

    for index, projection in enumerate(scene.projections, start=1):
        key = f"camera_{index}"
        source_camera = legacy_scene_data["cameras"][key]
        source_vessel = legacy_scene_data["vessels_2d"][key]

        np.testing.assert_allclose(projection.camera.K, source_camera["K"])
        np.testing.assert_allclose(projection.camera.R, source_camera["R"])
        np.testing.assert_allclose(projection.camera.t, source_camera["t"])
        np.testing.assert_allclose(projection.camera.P, source_camera["P"])

        branch = projection.vessel_geometry_2d.get_branch("main")
        assert branch is not None
        np.testing.assert_allclose(branch.centerline, source_vessel["points"])
        np.testing.assert_allclose(branch.t_values, [0.0, 0.5, 1.0])
        np.testing.assert_allclose(branch.left_distances, source_vessel["dist_left"])
        np.testing.assert_allclose(branch.right_distances, source_vessel["dist_right"])


def test_load_without_optional_projection_matrix(tmp_path, legacy_scene_data):
    del legacy_scene_data["cameras"]["camera_1"]["P"]
    scene = SceneLoader().load(save_scene(tmp_path, legacy_scene_data))
    projection = scene.projections[0]
    expected = projection.camera.K @ np.column_stack(
        (projection.camera.R, projection.camera.t)
    )
    np.testing.assert_allclose(projection.camera.P, expected)


def test_missing_wall_distances_remain_none(tmp_path, legacy_scene_data):
    vessel = legacy_scene_data["vessels_2d"]["camera_1"]
    del vessel["dist_left"]
    del vessel["dist_right"]
    scene = SceneLoader().load(save_scene(tmp_path, legacy_scene_data))
    branch = scene.projections[0].vessel_geometry_2d.get_branch("main")
    assert branch.left_distances is None
    assert branch.right_distances is None


def test_zero_wall_distances_are_preserved_not_treated_as_missing(
    tmp_path, legacy_scene_data
):
    vessel = legacy_scene_data["vessels_2d"]["camera_1"]
    vessel["dist_left"] = [0.0, 0.0, 0.0]
    scene = SceneLoader().load(save_scene(tmp_path, legacy_scene_data))
    branch = scene.projections[0].vessel_geometry_2d.get_branch("main")
    np.testing.assert_array_equal(branch.left_distances, [0.0, 0.0, 0.0])
    assert branch.right_distances is not None


@pytest.mark.parametrize("bad_count", [0, -1, 1.5, "2", None, True])
def test_reject_invalid_camera_count(tmp_path, legacy_scene_data, bad_count):
    legacy_scene_data["cameras"]["count"] = bad_count
    with pytest.raises(ValueError, match=r"cameras\.count"):
        SceneLoader().load(save_scene(tmp_path, legacy_scene_data))


def test_reject_inconsistent_projection_matrix(tmp_path, legacy_scene_data):
    legacy_scene_data["cameras"]["camera_2"]["P"][0][3] += 10.0
    with pytest.raises(ValueError, match="Stored P differs"):
        SceneLoader().load(save_scene(tmp_path, legacy_scene_data))


def test_reject_wrong_projection_matrix_shape(tmp_path, legacy_scene_data):
    legacy_scene_data["cameras"]["camera_1"]["P"] = [[1, 2, 3]]
    with pytest.raises(ValueError, match="P must be"):
        SceneLoader().load(save_scene(tmp_path, legacy_scene_data))


@pytest.mark.parametrize(
    "invalid_points",
    [
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],  # not 2D
        [[1.0, 2.0]],  # too few
        [[1.0, 2.0], [1.0, 2.0]],  # consecutive duplicates
        [[1.0, 2.0], [float("nan"), 3.0]],  # non-finite
    ],
)
def test_reject_invalid_vessel_points(tmp_path, legacy_scene_data, invalid_points):
    legacy_scene_data["vessels_2d"]["camera_1"]["points"] = invalid_points
    with pytest.raises(ValueError):
        SceneLoader().load(save_scene(tmp_path, legacy_scene_data))


@pytest.mark.parametrize(
    "bad_distances",
    [
        [1.0, 2.0],  # wrong length
        [1.0, -2.0, 3.0],  # negative distance
        [1.0, float("nan"), 3.0],  # non-finite
    ],
)
def test_reject_invalid_wall_distances(tmp_path, legacy_scene_data, bad_distances):
    legacy_scene_data["vessels_2d"]["camera_1"]["dist_left"] = bad_distances
    with pytest.raises(ValueError, match="left_distances"):
        SceneLoader().load(save_scene(tmp_path, legacy_scene_data))


def test_reject_invalid_camera_intrinsics(tmp_path, legacy_scene_data):
    legacy_scene_data["cameras"]["camera_1"]["K"][0][0] = -800.0
    with pytest.raises(ValueError, match="Focal lengths"):
        SceneLoader().load(save_scene(tmp_path, legacy_scene_data))


def test_reject_nonobject_root_json(tmp_path):
    with pytest.raises(TypeError, match="Scene JSON must contain an object"):
        SceneLoader().load(save_scene(tmp_path, [1, 2, 3]))


def test_reject_malformed_json(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{"cameras": ', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        SceneLoader().load(path)


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        SceneLoader().load(tmp_path / "no_such_scene.json")
