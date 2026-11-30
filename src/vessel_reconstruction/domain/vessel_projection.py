from dataclasses import dataclass

from ..camera.camera import Camera
from .vessel_geometry_2d import VesselGeometry2D


# TODO: добавить валидацию данных при необходимости
@dataclass(frozen=True)
class VesselProjection:
    """
    Одна откалиброванная проекция сосуда.

    Attributes:
        projection_id: идентификатор проекции
        camera: модель Camera
        vessel_geometry_2d: ветви на изображении.
    """

    projection_id: str
    camera: Camera
    vessel_geometry_2d: VesselGeometry2D

    def __post_init__(self):
        if self.projection_id.strip() == "" or self.projection_id is None:
            raise ValueError("Projection ID (.projection_id) can't be empty")

        if not isinstance(self.camera, Camera):
            raise TypeError("camera must be Camera object")

        if not isinstance(self.vessel_geometry_2d, VesselGeometry2D):
            raise TypeError("vessel_geometry_2d must be VesselGeometry2D object")
