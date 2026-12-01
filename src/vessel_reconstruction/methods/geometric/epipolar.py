import numpy as np

from ...camera.camera import Camera


def _compute_fundamental_matrix(
    main_camera: Camera, other_camera: Camera
) -> np.ndarray:
    """
    Вычисление фундаментальной матрицы из первой камеры во вторую.

    Args:
        main_camera: исходная камера
        other_camera: целевая камера

    Returns:
        F (3,3), такая что x_other.T @ F @ x_main=0.
    """
    # Эпиполь второй камеры — проекция центра первой камеры.
    e2 = other_camera.P @ np.append(main_camera.center, 1.0)
    e2_x, e2_y, e2_w = e2

    e2_skew_sym = np.array(
        [
            [0.0, -e2_w, e2_y],
            [e2_w, 0.0, -e2_x],
            [-e2_y, e2_x, 0.0],
        ]
    )

    # F = [e2]_x @ P2 @ P1^+
    F = e2_skew_sym @ other_camera.P @ np.linalg.pinv(main_camera.P)

    if not np.all(np.isfinite(F)):
        raise ValueError("Fundamental matrix is non-finite")

    return F


def compute_fundamental_tensor(cameras: tuple[Camera, ...]) -> np.ndarray:
    """
    Вычисляет попарные фундаментальные матрицы камер. Сохраняет результат в тензор размера (C,C,3,3).

    Args:
        cameras: упорядоченный набор камер

    Returns:
        F_tensor (C,C,3,3): F_tensor[i,j] переводит точку изображения i
        в эпиполярную прямую изображения j. Диагональные элементы равны нулю.
    """
    N = len(cameras)
    F_tensor = np.zeros((N, N, 3, 3))

    for i in range(N):
        for j in range(i + 1, N):
            F_ij = _compute_fundamental_matrix(cameras[i], cameras[j])

            F_tensor[i, j] = F_ij
            F_tensor[j, i] = F_ij.T

    return F_tensor
