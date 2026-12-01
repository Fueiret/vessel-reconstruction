import numpy as np
import numpy.typing as npt


def evaluate_projection_dist(
    points: npt.ArrayLike, polyline: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """
    Вычисляет квадрат кратчайшего расстояния от каждой точки до наблюдаемой полилинии.

    Args:
        points: конечный (N,2), N>=1
        polyline: конечный (M,2), M>=2

    Returns:
        Массив (N,) квадратов расстояний, px^2
    """
    points = np.asarray(points, dtype=float)
    polyline = np.asarray(polyline, dtype=float)

    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 1:
        raise ValueError(f"points must have shape (N, 2), N >= 1; got {points.shape}")

    if polyline.ndim != 2 or polyline.shape[1] != 2 or len(polyline) < 2:
        raise ValueError(
            f"polyline must have shape (M, 2), M >= 2; got {polyline.shape}"
        )

    if not np.all(np.isfinite(points)):
        raise ValueError("points must be finite")

    if not np.all(np.isfinite(polyline)):
        raise ValueError("polyline must be finite")

    a = polyline[:-1]
    b = polyline[1:]

    ab = b - a
    ab2 = np.sum(ab**2, axis=1)

    # (N, M-1, 2)
    ap = points[:, None, :] - a[None, :, :]

    t = np.sum(ap * ab[None, :, :], axis=2)
    # Защита от деления на ноль на вырожденных отрезках.
    t /= np.maximum(ab2[None, :], 1e-12)
    # Ограничиваем параметр, чтобы искать ближайшую точку отрезка, а не прямой.
    t = np.clip(t, 0.0, 1.0)

    nearest = a[None, :, :] + t[..., None] * ab[None, :, :]

    distances2 = np.sum(
        (points[:, None, :] - nearest) ** 2,
        axis=2,
    )

    if distances2.shape != (len(points), len(polyline) - 1):
        raise ValueError("Distance calculation returned an unexpected shape")

    if not np.all(np.isfinite(distances2)) or np.any(distances2 < 0.0):
        raise ValueError("Distance calculation produced invalid squared distances")

    return np.min(distances2, axis=1)
