from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VesselMesh:
    """
    Контейнер для хранения полигональной поверхности сосуда.

    Attributes:
        vertices: координаты вершин в глобальной системе координат, ожидаемая форма (V,3)
        faces: индексы вершин граней, в текущем построителе (F,3), целые, с нуля.
    """

    vertices: np.ndarray
    faces: np.ndarray
