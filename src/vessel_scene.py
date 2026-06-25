from typing import List, Dict, Any, Optional

from .camera import Camera
from .vessel_centerline import Vessel2DCenterline


class VesselScene:
    def __init__(self, *args: Any) -> None:
        self._cameras = dict()
        self._projections = dict()

        self.ids = list()

    def add_projection(self, ID: Any, camera: Camera, vessel_proj: Vessel2DCenterline) -> None:
        self.ids.append(ID)
        
        self._cameras[ID] = camera
        self._projections[ID] = vessel_proj

    def get_ids(self) -> List[Any]:
        return self.ids

    def get_scene_data(self) -> Dict[str, Dict[Any, Any]]:
        return {
            "cameras": self._cameras,
            "projections": self._projections
        }

    def get_camera(self, ID: Any) -> Optional[Camera]:
        return self._cameras.get(ID)

    def get_projection(self, ID: Any) -> Optional[Vessel2DCenterline]:
        return self._projections.get(ID)
