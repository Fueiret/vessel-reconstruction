from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import linalg

from ...camera.camera import Camera
from ...domain.vessel_projection import VesselProjection
from ...domain.vessel_scene import VesselScene
from .correspondences import SnakeCorrespondences
from .snake_3d import Snake3D


@dataclass(frozen=True)
class SnakeInitializer:
    """
    Инициализация активного контура кривой (3d-snake) путем триангуляции соответствующих опорных точек и равномерной передискретизацией по длине дуги.

    Attributes:
        num_snaxels: число точек начальной кривой, целое >=3
    """

    num_snaxels: int

    def __post_init__(self):
        if isinstance(self.num_snaxels, (bool, np.bool_)) or not isinstance(
            self.num_snaxels, (int, np.integer)
        ):
            raise TypeError("num_snaxels must be an integer")

        if self.num_snaxels < 3:
            raise ValueError("num_snaxels must be >= 3 for L-BFGS-B")

        if self.num_snaxels < 2:
            raise ValueError("num_snaxels must be at least 2")

    def initialize(
        self,
        scene: VesselScene,
        correspondences: SnakeCorrespondences,
        selected_projections: tuple[VesselProjection, ...],
    ) -> Snake3D:
        """
        Триангулирует опорные точки в заданном порядке и строит начальную кривую.

        Args:
            scene: входная сцена
            correspondences: заданные соответствия
            selected_projections: выбранные проекции в фиксированном порядке

        Returns:
            Snake3D с num_snaxels точками
        """
        if not isinstance(scene, VesselScene):
            raise TypeError("scene must be VesselScene")

        if not isinstance(correspondences, SnakeCorrespondences):
            raise TypeError("correspondences must be SnakeCorrespondences")

        selectred_ids = [p.projection_id for p in selected_projections]
        if len(selectred_ids) < 2:
            raise ValueError("At least two cameras are required")

        if len(selectred_ids) != len(set(selectred_ids)):
            raise ValueError("Duplicate projection IDs in scene")

        # triangulate corresponding points
        cameras = tuple(projection.camera for projection in selected_projections)

        points_3d: list[np.ndarray] = []

        for i in range(correspondences.num_points):
            observations = correspondences.get_correspondence(i)

            # IMPORTANT: image coordinates and cameras must have identical order.
            matched_pixels = np.stack(
                [observations[p.projection_id] for p in selected_projections], axis=0
            )
            triangulated = self._triangulate_point(matched_pixels, cameras)

            if triangulated is None:
                raise ValueError(
                    f"Triangulation failed for anchor #{i}; projection IDs: {selectred_ids!r}"
                )

            triangulated = np.asarray(triangulated, dtype=np.float64)
            if triangulated.shape != (3,) or not np.all(np.isfinite(triangulated)):
                raise ValueError(
                    f"Triangulation returned an invalid 3D point at anchor #{i}"
                )

            points_3d.append(np.asarray(triangulated, dtype=np.float64))

        snake_points = self.resample_polyline(points_3d, self.num_snaxels)

        return Snake3D(points=snake_points)

    def _triangulate_point(
        self,
        points_2d: npt.ArrayLike,
        cameras: tuple[Camera, ...] | list[Camera],
    ) -> npt.NDArray[np.float64] | None:
        """
        Триангулирует одну опорную точку.

        Args:
            points_2d: (C,2), C>=2, конечные
            cameras: C камер в том же порядке

        Returns:
            Точка (3,) в глобальной системе координат или None
        """
        points = np.asarray(points_2d, dtype=np.float64)

        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            raise ValueError(
                f"points_2d must have shape (K, 2), K >= 2; got {points.shape}"
            )

        if not np.isfinite(points).all():
            raise ValueError("points_2d must contain only finite coordinates")

        if len(cameras) != len(points):
            raise ValueError(f"Expected {len(points)} cameras, got {len(cameras)}")

        for camera_index, camera in enumerate(cameras):
            if not callable(getattr(camera, "backproject_ray", None)):
                raise TypeError(
                    f"Camera #{camera_index} must provide backproject_ray()"
                )

        identity = np.eye(3)
        A = np.zeros((3, 3), dtype=np.float64)
        b = np.zeros(3, dtype=np.float64)
        valid_camera_count = 0

        for point, camera in zip(points, cameras):
            if np.isnan(point).any():
                continue

            if not np.isfinite(point).all():
                continue

            ray = camera.backproject_ray(point)
            if ray is None:
                continue

            origin = ray.origin
            direction = ray.direction

            if not (np.isfinite(origin).all() and np.isfinite(direction).all()):
                continue

            norm = np.linalg.norm(direction)

            if norm < 1e-7:
                continue

            direction = direction / norm

            # Ортогональная проекция на плоскость, перпендикулярную лучу.

            projection = identity - np.outer(direction, direction)
            # Нормальная система минимизации квадратов расстояний до прямых наблюдения.
            A += projection
            b += projection @ origin
            valid_camera_count += 1

        if valid_camera_count < 2:
            return None

        if not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)):
            raise ValueError("Triangulation system contains non-finite values")

        try:
            return linalg.solve(A, b)
        except linalg.LinAlgError:
            return None

    def resample_polyline(
        self,
        points: np.ndarray,
        num_points: int,
    ) -> np.ndarray:
        """
        Позволяет равномерно передискретизировать 3D-полилинию по накопленной длине дуги.

        Args:
            points: конечный (M,3), M>=2
            num_points: число выходных точек >=2

        Returns:
            Массив (num_points,3)

        Notes:
            Передискретизация выполняется по накопленной длине полилинии.
            Начальная и конечная точки сохраняются.
        """
        points = np.asarray(points, dtype=np.float64)

        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
            raise ValueError(
                f"Expected a 3D polyline of shape (M, 3), M >= 2; got {points.shape}"
            )

        if not np.isfinite(points).all():
            raise ValueError("Polyline coordinates must all be finite")

        if isinstance(num_points, (bool, np.bool_)) or not isinstance(
            num_points, (int, np.integer)
        ):
            raise TypeError("num_points must be an integer")

        if num_points < 2:
            raise ValueError("num_points must be >= 2")

        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)

        keep = np.r_[True, lengths > 1e-12]
        points = points[keep]

        if len(points) < 2:
            raise ValueError("Degenerate polyline")

        arc = np.r_[
            0.0,
            np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1)),
        ]

        if not np.all(np.isfinite(arc)) or arc[-1] <= 0:
            raise ValueError("Polyline has an invalid or zero total arc length")

        if np.any(np.diff(arc) <= 0):
            raise ValueError("Polyline arc-length parameters must increase")

        samples = np.linspace(0.0, arc[-1], num_points)

        result = np.column_stack(
            [np.interp(samples, arc, points[:, j]) for j in range(3)]
        )

        result[0] = points[0]
        result[-1] = points[-1]

        if result.shape != (num_points, 3) or not np.all(np.isfinite(result)):
            raise ValueError("Resampling produced invalid snake points")

        if not np.array_equal(result[0], points[0]) or not np.array_equal(
            result[-1], points[-1]
        ):
            raise ValueError("Resampling did not preserve both endpoints")

        return result
