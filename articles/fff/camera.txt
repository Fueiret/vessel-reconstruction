import numpy as np
from typing import Union, Optional, List, Tuple

from .point import Point

class Camera:
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    P: np.ndarray

    def __init__(self, intrinsic: np.ndarray, rotation: np.ndarray,
                 translation: np.ndarray, projection_matrix: np.ndarray) -> None:
        self.K = np.array(intrinsic)
        self.R = np.array(rotation)
        self.t = np.array(translation)
        self.P = np.array(projection_matrix)
        
        self._get_center()

        self.P_pseudo_inv = np.linalg.pinv(self.P)

    def _get_center(self) -> None:
        U, S, Vh = np.linalg.svd(self.P)
        center_homo = Vh[-1, :]
        self.center = center_homo[:3] / center_homo[3]

    def project_point(self, point: Union[np.ndarray, List[float], Tuple[float, float, float], Point]) -> Tuple[float, float]:
        point = point.coords if isinstance(point, Point) else np.array(point)

        point_homo = np.array([point[0], point[1], point[2], 1.0])

        point_projection = self.P @ point_homo

        u = point_projection[0] / point_projection[2]
        v = point_projection[1] / point_projection[2]

        return (u, v)

    def get_ray_to_point(self, point: Union[np.ndarray, List[float], Tuple[float, float], Point]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        point = point.coords if isinstance(point, Point) else np.array(point)
        ray_direction = None
        
        u, v = point[0], point[1]
        point_homo = np.array([u, v, 1.0])

        point_3d = self.P_pseudo_inv @ point_homo

        if abs(point_3d[3]) < 1e-9:
            ray_direction = point_3d[:3]
        else:
            omega = point_3d[3]
            ray_direction = point_3d[:3] / omega - self.center

        norm = np.linalg.norm(ray_direction)
        if norm < 1e-9:
            return None

        ray_direction = ray_direction / norm

        return (self.center, ray_direction)
