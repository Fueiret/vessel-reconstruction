import numpy as np
from scipy.optimize import root_scalar
from scipy.interpolate import CubicSpline
from typing import List, Optional, Tuple, Union, Any

from .line import Line
from .point import Point


class Vessel2DCenterline:
    def __init__(self, points: Union[np.ndarray, List[List[float]]], num_points: int,
                 dist_left: Optional[np.ndarray] = None, dist_right: Optional[np.ndarray] = None) -> None:
        self.points = np.array(points)
        self.num_points = num_points

        self.dist_left = np.array(dist_left) if dist_left is not None else np.zeros(self.num_points)
        self.dist_right = np.array(dist_right) if dist_right is not None else np.zeros(self.num_points)

        self._interpolate_points()

    def _interpolate_points(self) -> None:
        t = np.linspace(0.0, 1.0, self.num_points)

        u, v = self.points[:, 0], self.points[:, 1]

        self.spline_u = CubicSpline(t, u)
        self.spline_v = CubicSpline(t, v)

        self.spline_dist_left = CubicSpline(t, self.dist_left)
        self.spline_dist_right = CubicSpline(t, self.dist_right)

    def calculate_at_t(self, t: float) -> Point:
        u = self.spline_u(t)
        v = self.spline_v(t)

        dl = self.spline_dist_left(t)
        dr = self.spline_dist_right(t)

        return Point(coords=[u, v], t=t, dist_left=float(dl), dist_right=float(dr))

    def _intersect_line(self, A: float, B: float, C: float, t_interval: Union[np.ndarray, List[float], Tuple[float, float]]) -> Optional[Any]:
        # find intersect point(s)
        line_function = lambda x, y: A * x + B * y + C

        def optimization_function(t): # function to find intersection point(s)
            x, y = self.calculate_at_t(t).coords
            return line_function(x, y)

        f_start = optimization_function(t_interval[0])
        f_end = optimization_function(t_interval[1])
        if f_start * f_end > 0:
            return None

        root = root_scalar(optimization_function, bracket=t_interval, method='brentq')

        if root.converged:
            return root

        return None

    def find_intersection_points(self, line: Line) -> Optional[List[Point]]: # Return class Point(u, v, t)
        if isinstance(line, (list, np.ndarray)) and len(line) == 3:
            A, B, C = line

        elif isinstance(line, Line):
            A, B, C = line.get_parameters()

        else:
            raise ValueError

        U = self.points[:, 0]
        V = self.points[:, 1]

        line_vals = A * U + B * V + C
        intervals_sign = line_vals[:-1] * line_vals[1:] <= 0
        validated_t_idx = np.where(intervals_sign)[0]

        if len(validated_t_idx) == 0: return None

        t_points = np.linspace(0, 1, self.num_points)
        roots = list()

        # find intersection in validated intervals
        for t_idx in validated_t_idx:
            t_interval = (t_points[t_idx], t_points[t_idx+1])

            root = self._intersect_line(A, B, C, t_interval)

            if root is not None:
                t_val = round(root.root, 5)

                if not any(abs(r.t - t_val) < 1e-4 for r in roots):
                    coords = self.calculate_at_t(root.root).coords
                    t = root.root
                    intersect_point = Point(coords, t)
                    roots.append(intersect_point)

        if roots:
            roots.sort(key=lambda x: x.t)
            return roots

        return None

    def find_closest_t(self, pixel_point: np.ndarray, num_samples: int = 100) -> float:
        t_steps = np.linspace(0.0, 1.0, num_samples)
        points_2d = np.array([self.calculate_at_t(t).coords for t in t_steps])

        distances = np.linalg.norm(points_2d - pixel_point, axis=1)
        best_idx = np.argmin(distances)

        return float(t_steps[best_idx])


class Vessel3DCenterline:
    def __init__(self, points: Union[np.ndarray, List[List[float]], List[np.ndarray]], num_points: int) -> None:
        self.points = np.array(points)
        self.num_points = num_points

        self._interpolate_points()

    def _interpolate_points(self) -> None:
        t = np.linspace(0.0, 1.0, self.num_points)

        x, y, z = self.points[:, 0], self.points[:, 1], self.points[:, 2]

        self.spline_x = CubicSpline(t, x)
        self.spline_y = CubicSpline(t, y)
        self.spline_z = CubicSpline(t, z)

    def calculate_at_t(self, t: float) -> Point:
        x = self.spline_x(t)
        y = self.spline_y(t)
        z = self.spline_z(t)

        return Point(coords=[x, y, z], t=t)
