import numpy as np
import numpy.typing as npt

from ...domain.vessel_projection import VesselProjection
from ...domain.vessel_scene import VesselScene
from .projection_dist import evaluate_projection_dist


class SnakeEnergy:
    """
    Энергия активного контура (3d-snake): равномерность сегментов, вторые разности координат и согласованность с проекциями.

    Attributes:
        scene: исходная сцена
        branch_id: ID ветви
        selected_projections: выбранные проекции
        alpha: вес равномерности длин
        beta: вес вторых разностей
        gamma: вес ошибки проекций
    """

    def __init__(
        self,
        scene: VesselScene,
        selected_projections: tuple[VesselProjection, ...],
        branch_id: str,
        alpha: float = 0.1,
        beta: float = 0.1,
        gamma: float = 1.0,
    ):
        if not isinstance(scene, VesselScene):
            raise TypeError("scene must be VesselScene")

        if not isinstance(branch_id, str) or not branch_id.strip():
            raise ValueError("branch_id must be a non-empty string")

        for parameter_name, coefficient in (
            ("alpha", alpha),
            ("beta", beta),
            ("gamma", gamma),
        ):
            if isinstance(coefficient, (bool, np.bool_)) or not isinstance(
                coefficient, (int, float, np.integer, np.floating)
            ):
                raise TypeError(f"{parameter_name} must be a real number")

            if not np.isfinite(coefficient) or coefficient < 0:
                raise ValueError(f"{parameter_name} must be finite and non-negative")

        for projection in selected_projections:
            branch = projection.vessel_geometry_2d.get_branch(branch_id)

            if branch is None:
                raise ValueError(
                    f"Branch {branch_id!r} is missing "
                    f"on projection {projection.projection_id!r}"
                )

            observed = np.asarray(branch.centerline)

            if (
                observed.ndim != 2
                or observed.shape[1] != 2
                or len(observed) < 2
                or not np.isfinite(observed).all()
            ):
                raise ValueError(
                    f"Projection {projection.projection_id!r}: "
                    "invalid observed (M, 2) centerline"
                )

        self.scene = scene
        self.branch_id = branch_id

        self.selected_projections = selected_projections

        self.alpha, self.beta, self.gamma = alpha, beta, gamma

    def evaluate(self, snake_points: npt.ArrayLike):
        """
        Вычисление энергии текущих координат активной кривой.

        Args:
            snake_points: числовой ArrayLike формы (N,3), N>=3

        Returns:
            Конечное значение энергии

        Notes:
            E = alpha * E_uniform + beta * E_smooth + gamma * E_projection.
            E_uniform — сумма квадратов отклонений длин сегментов от среднего;
            E_smooth — сумма квадратов вторых разностей координат.
            E_projection — среднее квадратичное расстояние до наблюдаемой полилинии
            по точкам кривой, суммируемое по камерам.
        """
        snake_points = np.asarray(snake_points, dtype=np.float64)

        if (
            snake_points.ndim != 2
            or snake_points.shape[1] != 3
            or len(snake_points) < 3
            or not np.all(np.isfinite(snake_points))
        ):
            raise ValueError("snake_points must contain finite (N, 3) points, N >= 3")

        num_snaxels = len(snake_points)

        segment_lengths = np.linalg.norm(snake_points[1:] - snake_points[:-1], axis=1)
        average_distance = np.mean(segment_lengths)

        # smooth component
        smooth_component = self.alpha * np.sum(
            [
                np.abs(
                    average_distance
                    - np.linalg.norm(snake_points[i] - snake_points[i - 1])
                )
                ** 2
                for i in range(1, num_snaxels)
            ]
        ) + self.beta * (
            np.sum(
                [
                    np.linalg.norm(
                        snake_points[i - 1] - 2 * snake_points[i] + snake_points[i + 1]
                    )
                    ** 2
                    for i in range(1, num_snaxels - 1)
                ]
            )
        )

        backproject_error = 0.0

        for projection in self.selected_projections:
            branch = projection.vessel_geometry_2d.get_branch(self.branch_id)
            camera = projection.camera
            projected = np.array([camera.project(c) for c in snake_points])

            observed = branch.centerline

            distances2 = evaluate_projection_dist(projected, observed)

            backproject_error += np.mean(distances2)

        backproject_error *= self.gamma

        total_energy = smooth_component + backproject_error

        if not np.isfinite(total_energy):
            raise ValueError("Snake energy is non-finite")

        if total_energy < 0:
            raise ValueError("Snake energy is negative; check model inputs")

        return total_energy
