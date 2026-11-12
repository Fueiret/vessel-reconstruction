from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.interpolate import CubicSpline
from scipy.optimize import root_scalar

from ..domain.vessel_branch_2d import VesselBranch2D


@dataclass(frozen=True, eq=False)
class CurvePoint2D:
    coords: npt.NDArray[np.float64]
    t: float
    dist_left: float | None = None
    dist_right: float | None = None


@dataclass(frozen=True)
class Line2D:
    A: float
    B: float
    C: float

    def __post_init__(self) -> None:
        norm = np.sqrt(self.A**2 + self.B**2)
        if not np.isfinite(norm) or norm < 1e-9:
            raise ValueError("Degenerate epipolar line")
        object.__setattr__(self, "A", self.A / norm)
        object.__setattr__(self, "B", self.B / norm)
        object.__setattr__(self, "C", self.C / norm)

    def get_parameters(self) -> tuple[float, float, float]:
        return (self.A, self.B, self.C)

    @classmethod
    def find_from_epipolar_geometry(
        cls, F: npt.NDArray[np.float64], point: CurvePoint2D | npt.ArrayLike
    ) -> Line2D:
        coords = point.coords if isinstance(point, CurvePoint2D) else np.asarray(point)
        pixel_h = np.array([coords[0], coords[1], 1.0])
        line = F @ pixel_h
        return cls(float(line[0]), float(line[1]), float(line[2]))

    @classmethod
    def find_from_points(cls, point1: npt.ArrayLike, point2: np.ArrayLike) -> Line2D:

        point1 = np.array(point1)
        point2 = np.array(point2)

        x1, y1 = point1[0], point1[1]
        x2, y2 = point2[0], point2[1]
        A, B, C = (y1 - y2), (x2 - x1), (x1 * y2 - x2 * y1)

        return cls(A, B, C)

    @classmethod
    def find_from_point_and_vector(
        cls, point: npt.ArrayLike, vector: npt.ArrayLike
    ) -> Line2D:
        point = np.array(point)
        Mx, My = point[0], point[1]
        a, b = vector[0], vector[1]
        A, B, C = -b, a, (Mx * b - My * a)

        return cls(A, B, C)


class SplineCenterline2D:
    def __init__(self, branch: VesselBranch2D) -> None:
        self.branch = branch
        self.points = branch.centerline
        self.num_points = branch.point_count

        if self.branch.t_values is None:
            self.t_values = np.linspace(0.0, 1.0, self.num_points)
        else:
            self.t_values = self.branch.t_values

        self.spline_u = CubicSpline(self.t_values, self.points[:, 0])
        self.spline_v = CubicSpline(self.t_values, self.points[:, 1])

        left = (
            branch.left_distances
            if branch.left_distances is not None
            else np.zeros(self.num_points)
        )
        right = (
            branch.right_distances
            if branch.right_distances is not None
            else np.zeros(self.num_points)
        )

        self.spline_dist_left = CubicSpline(self.t_values, left)
        self.spline_dist_right = CubicSpline(self.t_values, right)

    def calculate_at_t(self, t: float) -> CurvePoint2D:
        u = self.spline_u(t)
        v = self.spline_v(t)

        dl = self.spline_dist_left(t)
        dr = self.spline_dist_right(t)

        return CurvePoint2D(
            coords=np.array([u, v], dtype=np.float64),
            t=float(t),
            dist_left=float(dl),
            dist_right=float(dr),
        )

    def _intersect_line(
        self, A: float, B: float, C: float, t_interval: tuple[float, float]
    ):
        def optimization_function(t: float) -> float:
            x, y = self.calculate_at_t(t).coords
            return float(A * x + B * y + C)

        if (
            optimization_function(t_interval[0]) * optimization_function(t_interval[1])
            > 0
        ):
            return None

        root = root_scalar(optimization_function, bracket=t_interval, method="brentq")

        return root if root.converged else None

    def find_intersection_points(
        self,
        line: Line2D,
    ) -> list[CurvePoint2D] | None:

        A, B, C = line.get_parameters()

        U = self.points[:, 0]
        V = self.points[:, 1]

        line_values = A * U + B * V + C
        t_points = self.t_values

        eps = 1e-10
        t_tol = eps * max(1.0, abs(t_points[-1] - t_points[0]))

        roots: list[CurvePoint2D] = []

        def add_root(t: float) -> None:
            if any(abs(point.t - t) <= t_tol for point in roots):
                return

            coords = self.calculate_at_t(t).coords
            roots.append(CurvePoint2D(coords, t))

        # Exact roots at spline knots
        zero_indices = np.flatnonzero(np.abs(line_values) <= eps)
        for idx in zero_indices:
            add_root(float(t_points[idx]))

        # check boundaries
        if abs(line_values[0]) <= eps:
            add_root(float(t_points[0]))

        if abs(line_values[-1]) <= eps:
            add_root(float(t_points[-1]))

        # finding regular intersections

        # AI proposed comparison method, for very small values TODO: check it
        # # left_values = line_values[:-1]
        # # right_values = line_values[1:]
        # # sign_changed = (
        # #     ((left_values < 0) & (right_values > 0))
        # #     | ((left_values > 0) & (right_values < 0))
        # # )
        # # validated_indices = np.flatnonzero(sign_changed)

        validated_indices = np.where(line_values[:-1] * line_values[1:] < 0)[0]

        for t_idx in validated_indices:
            t_interval = (
                float(t_points[t_idx]),
                float(t_points[t_idx + 1]),
            )

            root = self._intersect_line(A, B, C, t_interval)

            if root is not None:
                add_root(float(root.root))

        if not roots:
            return None

        roots.sort(key=lambda point: point.t)

        return roots

    def find_closest_t(
        self, pixel_point: npt.ArrayLike, num_samples: int = 100
    ) -> float:
        t_steps = np.linspace(0.0, 1.0, num_samples)
        points_2d = np.array([self.calculate_at_t(t).coords for t in t_steps])

        distances = np.linalg.norm(points_2d - pixel_point, axis=1)
        best_idx = np.argmin(distances)

        return float(t_steps[best_idx])
