import numpy as np
from typing import Union, List, Tuple

from .point import Point


class Line:
    A: float
    B: float
    C: float
    
    def __init__(self, A: float, B: float, C: float):
        norm = np.sqrt(A**2 + B**2)

        if norm < 1e-9:
            raise ValueError
        
        self.A, self.B, self.C = A / norm, B / norm, C / norm

    def get_parameters(self) -> Tuple[float, float, float]:
        return (self.A, self.B, self.C)

    @classmethod
    def find_from_points(cls, point1: Union[np.ndarray, List[float], Tuple[float, float], Point],
                              point2: Union[np.ndarray, List[float], Tuple[float, float], Point]) -> "Line":
        
        point1 = point1.coords if isinstance(point1, Point) else np.array(point1)
        point2 = point2.coords if isinstance(point2, Point) else np.array(point2)

        x1, y1 = point1[0], point1[1]
        x2, y2 = point2[0], point2[1]
        A, B, C = (y1 - y2), (x2 - x1), (x1 * y2 - x2 * y1)

        return cls(A, B, C)

    @classmethod
    def find_from_point_and_vector(cls, point: Union[np.ndarray, List[float], Tuple[float, float], Point],
                                   vector: Union[np.ndarray, Tuple[float, float], List[float]]) -> "Line":
        point = point.coords if isinstance(point, Point) else np.array(point)
        Mx, My = point[0], point[1]
        a, b = vector[0], vector[1]
        A, B, C = -b, a, (Mx * b - My * a)

        return cls(A, B, C)

    @classmethod
    def find_from_epipolar_geometry(cls, F: np.ndarray,
                                    other_view_point: Union[np.ndarray, List[float], Tuple[float, float], Point]) -> "Line":
        # oter_view_point_coords = other_view_point.coords
        pt = other_view_point.coords if isinstance(other_view_point, Point) else np.array(other_view_point)

        point_homo = np.array([pt[0], pt[1], 1.0])

        line_vector = F @ point_homo
        
        return cls(line_vector[0], line_vector[1], line_vector[2])
