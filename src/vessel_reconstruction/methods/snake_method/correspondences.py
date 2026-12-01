from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


@dataclass(frozen=True)
class SnakeCorrespondences:
    """
    Набор заранее заданных соответствующих опорных точек одной ветви на нескольких изображениях.

    Attributes:
        branch_id: ID ветви
        points_by_projection: отображение projection_id -> конечный массив (M,2), M>=2, одинаковое
            M во всех камерах

    Notes:
        Строка i на каждой проекции соответствует одной анатомической опоре.
        Массивы копируются и защищаются от изменения; отображение проекций
        после создания доступно только для чтения.

    При создании передается dict; после проверки поле хранит MappingProxyType.
    """

    branch_id: str
    points_by_projection: Mapping[str, np.ndarray]

    def __post_init__(self):
        if not isinstance(self.branch_id, str) or not self.branch_id.strip():
            raise ValueError("branch_id must be defined as non empty string")

        if not isinstance(self.points_by_projection, dict):
            raise TypeError("points_by_projection must be dict")

        if len(self.points_by_projection.keys()) < 2:
            raise ValueError("points_by_projection must contain at least 2 projections")

        if any(
            not isinstance(key, str) or not key.strip()
            for key in self.points_by_projection
        ):
            raise ValueError("Projection IDs must be non-empty strings")

        normalized_ids = [key.strip() for key in self.points_by_projection]
        if len(set(normalized_ids)) != len(normalized_ids):
            raise ValueError("Projection IDs must be unique after stripping whitespace")

        points_by_projection = {}

        for projection_id, points in self.points_by_projection.items():
            try:
                np.asarray(points, dtype=np.float64)
            except (ValueError, TypeError) as exc:
                raise TypeError(
                    f"Projection {projection_id!r}: points must contain numeric coordinates"
                ) from exc

            points = np.asarray(points, dtype=np.float64, copy=True)

            if points.ndim != 2 or points.shape[1] != 2:
                raise ValueError(
                    f"Projection {projection_id!r}: "
                    f"expected shape (M, 2), got {points.shape}"
                )

            if points.shape[0] < 2:
                raise ValueError("At least 2 correspondence points required")

            if not np.isfinite(points).all():
                raise ValueError("Correspondence points must be finite")

            points_by_projection[projection_id] = points

        expected_count = next(iter(points_by_projection.values())).shape[0]
        for projection_id, points in points_by_projection.items():
            if points.shape[0] != expected_count:
                raise ValueError(
                    f"Projection {projection_id!r}: expected {expected_count} "
                    f"correspondences, got {points.shape[0]}"
                )

        shapes = {points.shape for points in points_by_projection.values()}
        if len(shapes) != 1:
            raise ValueError(f"All projections must have the same shape. Got {shapes}")

        object.__setattr__(
            self,
            "points_by_projection",
            points_by_projection,
        )

        for points in points_by_projection.values():
            points.setflags(write=False)
        object.__setattr__(
            self, "points_by_projection", MappingProxyType(points_by_projection)
        )

    @property
    def num_points(self) -> int:
        """Возвращает число опорных точек."""
        return len(next(iter(self.points_by_projection.values())))

    def get_correspondence(self, index: int) -> dict[str, np.ndarray]:
        """
        Возвращает наблюдения одной опорной точки во всех камерах.

        Args:
            index: целый индекс в [0,M)

        Returns:
            Словарь projection_id -> копия пикселя (2,)
        """
        if isinstance(index, (bool, np.bool_)) or not isinstance(
            index, (int, np.integer)
        ):
            raise TypeError(f"index must be an integer, got {type(index).__name__}")

        if index < 0 or index >= self.num_points:
            raise IndexError(
                f"index = {index} out of [0, num_points), num_points = {self.num_points}"
            )

        return {
            projection_id: points[index].copy()
            for projection_id, points in self.points_by_projection.items()
        }
