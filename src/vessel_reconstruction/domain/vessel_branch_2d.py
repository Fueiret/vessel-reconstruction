from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, eq=False)
class VesselBranch2D:
    """
    Наблюдаемая двумерная ветвь сосуда на изображении.

    Attributes:
        branch_id: ID ветви
        centerline: упорядоченные координаты центролинии (N,2) в пикселях,
            от начала к концу ветви.
        t_values: строго возрастающие параметры (N,) (необязательно)
        left_distances: расстояния от центральных точек в centerline до левой стенки (N,), пиксели или None
        right_distances: аналогично до правой стенки. Стороны определяются направлением обхода центролинии.

    Notes:
        методы _validate*() проверяют соответствующие поля.
        методы _prepare*() подготавливают соответствующие поля для дальнейшей работы
    """

    branch_id: str

    centerline: npt.ArrayLike
    t_values: npt.ArrayLike | None = None

    left_distances: npt.ArrayLike | None = None
    right_distances: npt.ArrayLike | None = None

    def __post_init__(self):
        self._validate_branch_id()

        centerline = self._prepare_centerline()
        n_points = len(centerline)

        t_values = self._prepare_t_values(n_points)

        left_distances = self._prepare_distances(
            self.left_distances,
            n_points,
            "left_distances",
        )

        right_distances = self._prepare_distances(
            self.right_distances,
            n_points,
            "right_distances",
        )

        object.__setattr__(self, "centerline", centerline)
        object.__setattr__(self, "t_values", t_values)
        object.__setattr__(self, "left_distances", left_distances)
        object.__setattr__(self, "right_distances", right_distances)

    def _validate_branch_id(self) -> None:
        if not isinstance(self.branch_id, str) or not self.branch_id.strip():
            raise ValueError("branch_id must be a non-empty string")

    def _prepare_centerline(self) -> npt.NDArray[np.float64]:
        """
        Проверяет и возвращает независимую неизменяемую копию центролинии (N,2).
        """
        centerline = np.array(
            self.centerline,
            dtype=np.float64,
            copy=True,
        )

        if centerline.ndim != 2 or centerline.shape[1] != 2:
            raise ValueError("centerline must have shape (N, 2)")

        if len(centerline) < 2:
            raise ValueError("centerline must contain at least 2 points")

        if not np.all(np.isfinite(centerline)):
            raise ValueError("centerline must contain only finite values")

        # Consecutive points must be different
        if np.any(np.all(np.diff(centerline, axis=0) == 0, axis=1)):
            raise ValueError("centerline must not contain duplicate consecutive points")

        centerline.setflags(write=False)

        return centerline

    @staticmethod
    def _prepare_distances(
        values: npt.ArrayLike | None,
        n_points: int,
        name: str,
    ) -> npt.NDArray[np.float64] | None:

        """
        Проверяет расстояния до стенки (N,) и возвращает неизменяемую копию или None.
        """
        if values is None:
            return None

        distances = np.array(
            values,
            dtype=np.float64,
            copy=True,
        )

        if distances.shape != (n_points,):
            raise ValueError(f"{name} must have shape ({n_points},)")

        if not np.all(np.isfinite(distances)):
            raise ValueError(f"{name} must contain only finite values")

        if np.any(distances < 0):
            raise ValueError(f"{name} must contain non-negative distances")

        distances.setflags(write=False)

        return distances

    def _prepare_t_values(
        self,
        n_points: int,
    ) -> npt.NDArray[np.float64] | None:

        """
        Проверяет строго возрастающие параметры (N,) и возвращает неизменяемую копию или None.
        """
        if self.t_values is None:
            return None

        t_values = np.array(
            self.t_values,
            dtype=np.float64,
            copy=True,
        )

        if t_values.shape != (n_points,):
            raise ValueError(f"t_values must have shape ({n_points},)")

        if not np.all(np.isfinite(t_values)):
            raise ValueError("t_values must contain only finite values")

        if np.any(np.diff(t_values) <= 0):
            raise ValueError("t_values must be strictly increasing")

        t_values.setflags(write=False)

        return t_values

    @property
    def point_count(self) -> int:
        return len(self.centerline)
