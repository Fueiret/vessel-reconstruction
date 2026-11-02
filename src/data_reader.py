import json
from typing import List
import numpy as np

from .camera import Camera
from .vessel_scene import VesselScene
from .vessel_centerline import Vessel2DCenterline


class DataReader:
    def __init__(self, file_path : str = "") -> None:
        self.file_path = file_path
        self.projections_count = 0

        with open(self.file_path, 'r', encoding='utf-8') as file:
            self.data = json.load(file)

    def _load_projections_count(self) -> int:
        self.projections_count = self.data["cameras"]["count"]

        return self.projections_count

    def _load_cameras(self) -> List[Camera]:
        projections_count = self._load_projections_count()

        cameras_list = []

        for i in range(self.projections_count):
            instrinct_params = self.data["cameras"][f"camera_{i+1}"]["K"]
            rotation_matrix = self.data["cameras"][f"camera_{i+1}"]["R"]
            transform_vector = self.data["cameras"][f"camera_{i+1}"]["t"]
            projection_matrix = self.data["cameras"][f"camera_{i+1}"]["P"]

            cam = Camera(instrinct_params, rotation_matrix, transform_vector, projection_matrix)

            cameras_list.append(cam)

        return cameras_list

    def _load_centerlines(self) -> List[Vessel2DCenterline]:
        projections_count = self._load_projections_count()

        vessels_list = []

        for i in range(self.projections_count):
            cam_key = f"camera_{i+1}"
            vessel_data = self.data["vessels_2d"][cam_key]

            points = vessel_data["points"]
            points_count = len(points)

            dist_left = vessel_data.get("dist_left", np.zeros(points_count))
            dist_right = vessel_data.get("dist_right", np.zeros(points_count))

            vessel = Vessel2DCenterline(
                points=points,
                num_points=points_count,
                dist_left=dist_left,
                dist_right=dist_right
            )

            vessels_list.append(vessel)

        return vessels_list

    def load_scene(self) -> VesselScene:
        scene = VesselScene()

        cameras_list = self._load_cameras()
        vessels_list = self._load_centerlines()

        for i in range(self._load_projections_count()):
            projection_id = i

            camera = cameras_list[i]
            vessel = vessels_list[i]

            scene.add_projection(projection_id, camera, vessel)

        return scene

    # def load_ground_truth_3d(self):
    # if "vessel_3d" in self.data:
    #     return np.array(self.data["vessel_3d"])
    # else:
    #     raise KeyError("В JSON-файле отсутствует секция 'vessel_3d'")
