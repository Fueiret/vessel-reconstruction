from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..geometry.primitives import Ray3D


@dataclass(frozen=True, eq=False)
class Camera:
    """
    Камера, построенная по модели камеры-обскура
    с преобразованием X_cam = R @ X_world + t.

    Attributes:
        K: матрица внутренних параметров (3,3), фокусные расстояния и главная точка в пикселях
        R: матрица вращения
        t: вектор (3,) паралельного переноса центра камеры, в мировых координатах
    """

    K: np.ndarray
    R: np.ndarray
    t: np.ndarray

    def __post_init__(self):
        """
        Проверяет и сохраняет независимые копии матриц внутренних параметров и врацения, а также векторра переноса.
        K, R, t доступны только для чтения.
        """
        K = self._prepare_intrinsics()
        R = self._prepare_rotation()
        t = self._prepare_translation()

        object.__setattr__(self, "K", K)
        object.__setattr__(self, "R", R)
        object.__setattr__(self, "t", t)

    def _prepare_intrinsics(self) -> npt.NDArray[np.float64]:
        """
        Проверка матрицы внутренних параметров камеры.

        Returns:
            Матрица (3, 3) float64, доступная только для чтения
        """
        K = np.array(self.K, dtype=np.float64, copy=True)

        if K.shape != (3, 3):
            raise ValueError("K matrix must have shape (3,3)")

        if not np.all(np.isfinite(K)):
            raise ValueError("K matrix must contain only finite components")

        if not np.allclose(K[2], [0, 0, 1], atol=1e-10, rtol=0):
            raise ValueError("K must have last row [0, 0, 1]")

        if K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError("Focal lengths must be positive")

        if not np.isclose(K[1, 0], 0.0, atol=1e-10, rtol=0):
            raise ValueError("K[1, 0] must be zero")

        if np.linalg.matrix_rank(K) != 3:
            raise ValueError("K must be invertible")

        K.setflags(write=False)

        return K

    def _prepare_rotation(self) -> npt.NDArray[np.float64]:
        """
        Проверка матрицы вращения R.

        Returns:
            Матрицы (3, 3) float64, доступная только для чтения.
        """
        R = np.array(self.R, dtype=np.float64, copy=True)

        if R.shape != (3, 3):
            raise ValueError("R must have shape (3, 3)")

        if not np.all(np.isfinite(R)):
            raise ValueError("R must contain only finite values")

        if not np.allclose(R.T @ R, np.eye(3), atol=1e-8, rtol=0) or not np.allclose(
            R @ R.T, np.eye(3), atol=1e-8, rtol=0
        ):
            raise ValueError("R must be orthogonal")

        if not np.isclose(np.linalg.det(R), 1.0, atol=1e-8, rtol=0):
            raise ValueError("R must have determinant +1")

        R.setflags(write=False)
        return R

    def _prepare_translation(self) -> npt.NDArray[np.float64]:
        """
        Проверка вектора переноса.

        Returns:
            Вектор (3,) float64, доступный только для чтения.
        """
        t = np.array(self.t, dtype=np.float64, copy=True)

        if t.shape != (3,):
            raise ValueError("t must have shape (3,)")

        if not np.all(np.isfinite(t)):
            raise ValueError("t must contain only finite values")

        t.setflags(write=False)
        return t

    @property
    def P(self) -> npt.NDArray[np.float64]:
        """
        Вычисление матрицы проекции P.

        Returns:
            P - проекционная матрица размера (3, 4) float64.
        """
        # P = K * [R | t]
        P = self.K @ np.column_stack((self.R, self.t))
        return P

    @property
    def center(self) -> npt.NDArray[np.float64]:
        """
        Вычисление положения центра камеры в мировых координатах.

        Returns:
            Вектор (точку) (3,) float64.
        """
        # R @ C + t = 0 => C = -R.T @ t.
        # _, _, Vh = np.linalg.svd(self.P)
        # center_homo = Vh[-1, :]
        # center = center_homo[:3] / center_homo[3]
        # return center
        return -self.R.T @ self.t

    def project(self, point: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """
        Проецирует точку из глобальной системы координат в систему координат камеры.

        Args:
            point: точка в глобальной системе координат. (point in R^3).

        Returns:
            Координаты [u, v] в пикселях исходной точки point.
        """
        point = np.array(point, dtype=np.float64)

        if point.shape != (3,):
            raise ValueError("Point must have shape (3,)")

        if not np.all(np.isfinite(point)):
            raise ValueError("point contains infinite coponents")

        # Однородные координаты точки point
        point_homo = np.array([point[0], point[1], point[2], 1.0])

        # Спроецированная точка с координатами [u * z, v * z, z]
        point_projection = self.P @ point_homo

        if point_projection[2] <= 1e-10 or not np.isfinite(point_projection[2]):
            raise ValueError(
                "Point have zero or nwgative depth or incorrect projection"
            )
        u = point_projection[0] / point_projection[2]
        v = point_projection[1] / point_projection[2]

        # Резцльтат проeктивного деления. на z.
        result = np.array([u, v])
        if not np.all(np.isfinite(result)):
            raise ValueError("Projection produced infinite component(s)")

        return result

    def backproject_ray(self, point_2d: npt.ArrayLike) -> Ray3D:
        """
        Строит нормированный луч Ray3D обратного проецирования от центра камеры точки на изображении.

        Args:
            point_2d: координаты пикселя (2,) на изображении.

        Returns:
            Объект класса Ray3D - луч, с началом в центре камеры.
        """
        point = np.asarray(point_2d, dtype=np.float64)
        ray_direction = None

        if point.shape != (2,):
            raise ValueError("point_2d must have shape (2,)")

        if not np.all(np.isfinite(point)):
            raise ValueError("point_2d must contain only finite values")

        u, v = point[0], point[1]
        point_homo = np.array([u, v, 1.0])

        P_pseudo_inv = np.linalg.pinv(self.P)
        point_3d = P_pseudo_inv @ point_homo

        if abs(point_3d[3]) < 1e-9:
            ray_direction = point_3d[:3]
        else:
            omega = point_3d[3]
            ray_direction = point_3d[:3] / omega - self.center

        norm = np.linalg.norm(ray_direction)
        if not np.isfinite(norm) or norm < 1e-9:
            raise ValueError("Cannot construct ray: invalid direction")

        ray_direction = ray_direction / norm

        return Ray3D(origin=self.center, direction=ray_direction)

    def backproject_point_at_depth(
        self, point_2d: npt.ArrayLike, depth_mm: float
    ) -> npt.NDArray[np.float64]:
        """
        Восстанавливает точку в глобальной системе координат по координатам пикселя и глубине (расстоянию до центра камеры).

        Args:
            point_2d: координаты пикселя (2,)
            depth_mm: положительная координата z, в системе координат камеры, задана в мм.

        Returns:
            Координаты точки в глобальной системе координат.
        """
        point = np.asarray(point_2d, dtype=np.float64)

        if not np.all(np.isfinite(point_2d)):
            raise ValueError("point_2d must contain finite components")

        if point.shape != (2,):
            raise ValueError("point_2d must have shape (2,)")

        if not np.isfinite(depth_mm) or depth_mm <= 0:
            raise ValueError("depth_mm must be finite and positive")

        point_homo = np.array([point[0], point[1], 1.0])

        # K_inv позволяет перевести координаты пикселя в нормированные координаты в с.к. камеры
        k_inv = np.linalg.inv(self.K)

        return self.center + depth_mm * self.R.T @ (k_inv @ point_homo)
