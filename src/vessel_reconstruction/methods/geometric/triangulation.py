import numpy as np
import numpy.typing as npt
from scipy import linalg

from ...camera.camera import Camera


def triangulate_point(
    points_2d: npt.ArrayLike,
    cameras: tuple[Camera, ...] | list[Camera],
) -> npt.NDArray[np.float64] | None:
    """
    Восстанавливает точку в глобальной системе координат методом наименьших квадратов расстояний до прямых наблюдения.

    Args:
        points_2d: (C,2), отсутствующие наблюдения NaN
        cameras: C камер в том же порядке

    Returns:
        Точка (3,) или None при числе лучей <2 либо в случае сингулярной системы
    """
    points = np.asarray(points_2d, dtype=np.float64)
    if points.shape != (len(cameras), 2):
        raise ValueError("points_2d must have shape (len(cameras), 2)")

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

    try:
        return linalg.solve(A, b)
    except linalg.LinAlgError:
        return None
