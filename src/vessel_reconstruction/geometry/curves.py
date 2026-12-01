from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.interpolate import CubicSpline
from scipy.optimize import root_scalar

from ..domain.vessel_branch_2d import VesselBranch2D


@dataclass(frozen=True, eq=False)
class CurvePoint2D:
    """
    Точка параметрически заданной кривой, позволяет опционально сохранить расстояние до стенок

    Attributes:
        coords: координаты пикселя (u,v), массив (2,)
        t: параметр точки
        dist_left: расстояние до левой стенки в пикселях или None
        dist_right: расстояние до правой стенки в пикселях или None.
    """

    coords: npt.NDArray[np.float64]
    t: float
    dist_left: float | None = None
    dist_right: float | None = None


@dataclass(frozen=True)
class Line2D:
    """
    Прямая A*u+B*v+C=0 с единичным вектором нормали.

    Attributes:
        A: коэффициент u
        B: коэффициент v
        C: свободный член после нормировки.
    """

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
        """
        Строит эпиполярную прямую на целевом изображении.

        Args:
            F: фундаментальная матрица (3,3) перевода из исходной камеры в целевую
            point: точка исходного изображения

        Returns:
            Line2D
        """

        coords = point.coords if isinstance(point, CurvePoint2D) else np.asarray(point)
        pixel_h = np.array([coords[0], coords[1], 1.0])
        line = F @ pixel_h
        return cls(float(line[0]), float(line[1]), float(line[2]))

    @classmethod
    def find_from_points(cls, point1: npt.ArrayLike, point2: npt.ArrayLike) -> Line2D:
        """
        Строит прямую из двух заданных точек.

        Args:
            point1: первая точка размерности (2,)
            point2: вторая точка размерности (2,)

        Returns:
            Line2D
        """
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
        """
        Строит прямую по точке и направляющему вектору

        Args:
            point: точка размерности (2,)
            vector: ненулевой направляющий вектор размерности (2,)

        Returns:
            Line2D
        """
        point = np.array(point)
        Mx, My = point[0], point[1]
        a, b = vector[0], vector[1]
        A, B, C = -b, a, (Mx * b - My * a)

        return cls(A, B, C)


class SplineCenterline2D:
    """
    Кубическая интерполяция центролинии и расстояний до стенок.

    Attributes:
        branch: исходная ветвь
        points: центролиния исходной ветви
        num_points: число точек
        t_values: параметры узлов, нормализованные в [0,1], или равномерная сетка
        spline_u: интерполятор u(t)
        spline_v: интерполятор v(t)
        spline_dist_left: интерполятор расстояний до левой стенки d_left(t)
        spline_dist_right: интерполятор расстояний до правой стенки d_right(t)

    Notes:
        Отсутствующие расстояния до стенок заменяются нулями.
        Нули в этом случае не являются измеренными расстояниями.
    """

    def __init__(self, branch: VesselBranch2D) -> None:
        """Строит четыре кубических сплайна исходя из VesselBranch2D"""
        self.branch = branch
        self.points = branch.centerline
        self.num_points = branch.point_count

        if self.branch.t_values is None:
            self.t_values = np.linspace(0.0, 1.0, self.num_points)
        else:
            t_values = self.branch.t_values

            # normalize an arbitary parameters t to [0, 1]
            self.t_values = (t_values - t_values[0]) / (t_values[-1] - t_values[0])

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
        """
        Вычисляет точку кривой при заданном параметре t.

        Args:
            t: параметр точки на кривой
        Returns:
            CurvePoint2D
        """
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
        """
        Находит корень уравнения пересечения на интервале методом Брента.

        Args:
            A: коэффициент u
            B: коэффициент v
            C: свободный член
            t_interval: границы интервала параметров.

        Returns:
            scipy.RootResults если корень найден иначе None.

        Notes:
            Метод Брента применяется при смене знака или нуле на границе интервала.
        """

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
        """
        Находит точки пересечения сплайна и прямой по узлам и интервалам смены знака.

        Args:
            line: Line2D.

        Returns:
            Список CurvePoint2D по возрастанию t. None если корни не найдены

        Notes:
            Поиск основан на узлах сплайна и интервалах смены знака.
            Касательные пересечения и некоторые кратные пересечения
            внутри одного интервала могут пропускаться.
        """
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
        """
        Приближенно определяет параметр ближайшей точки сплайна
        путем перебора равномерной сетки параметров t.

        Args:
            pixel_point: координаты целевой точки (2,).
            num_samples: количество проверяемых значений t.

        Returns:
            Параметр t ближайшей из проверенных точек.

        Notes:
            Непрерывная минимизация расстояния не выполняется.
        """
        t_steps = np.linspace(0.0, 1.0, num_samples)
        points_2d = np.array([self.calculate_at_t(t).coords for t in t_steps])

        distances = np.linalg.norm(points_2d - pixel_point, axis=1)
        best_idx = np.argmin(distances)

        return float(t_steps[best_idx])
