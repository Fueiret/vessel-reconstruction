import math

import numpy as np

from ...domain.centerline_3d import Centerline3D
from ...domain.cross_section_3d import CrossSection3D, CrossSectionsSet
from ...domain.vessel_scene import VesselScene
from ...geometry.curves import SplineCenterline2D


class VesselCrossSectionBuilder:
    """
    Восстановление поперечных контуров
    по ширинам проекций с транспортируемым базисом и радиальной подгонкой NURBS.

    Attributes:
        num_segments: число точек поперечного сечения
        alpha: множитель для регуляризационной матрицы
        tan225: tan(22.5°)
        cos45: cos(45°)
        w: вес промежуточных контрольных точек cos(22.5°)
        degree: степень 2
        N_ctrls: 17 контрольных точек с совпадающими концами
        knotvector: вектор из 20 узлов
        weights: вектор из 17 рациональных весов
        base_ctrl_points: шаблон единичного круга (17,2).
    """

    def __init__(self, num_segments: int = 32, alpha: float = 0.02):
        if isinstance(num_segments, (bool, np.bool_)) or not isinstance(
            num_segments, (int, np.integer)
        ):
            raise TypeError("num_segments must be an integer")

        if num_segments < 3:
            raise ValueError("num_segments must be >= 3")

        if isinstance(alpha, (bool, np.bool_)) or not isinstance(
            alpha, (int, float, np.number)
        ):
            raise TypeError("alpha must be a real number")

        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and non-negative")

        self.num_segments = num_segments
        self.alpha = alpha

        # Единичная окружность: рациональный квадратичный B-сплайн из восьми дуг по 45°.
        # Первая и последняя контрольные точки совпадают для замыкания.
        self.tan225 = math.tan(math.radians(22.5))
        self.cos45 = math.cos(math.radians(45.0))
        self.w = math.cos(math.radians(22.5))
        self.degree = 2
        self.N_ctrls = 17

        self.knotvector = [
            0.0,
            0.0,
            0.0,
            0.125,
            0.125,
            0.25,
            0.25,
            0.375,
            0.375,
            0.5,
            0.5,
            0.625,
            0.625,
            0.75,
            0.75,
            0.875,
            0.875,
            1.0,
            1.0,
            1.0,
        ]

        self.weights = [
            1.0,
            self.w,
            1.0,
            self.w,
            1.0,
            self.w,
            1.0,
            self.w,
            1.0,
            self.w,
            1.0,
            self.w,
            1.0,
            self.w,
            1.0,
            self.w,
            1.0,
        ]

        self.base_ctrl_points = np.array(
            [
                [1.0, 0.0],
                [1.0, self.tan225],
                [self.cos45, self.cos45],
                [self.tan225, 1.0],
                [0.0, 1.0],
                [-self.tan225, 1.0],
                [-self.cos45, self.cos45],
                [-1.0, self.tan225],
                [-1.0, 0.0],
                [-1.0, -self.tan225],
                [-self.cos45, -self.cos45],
                [-self.tan225, -1.0],
                [0.0, -1.0],
                [self.tan225, -1.0],
                [self.cos45, -self.cos45],
                [1.0, -self.tan225],
                [1.0, 0.0],
            ]
        )

    def build_cross_sections(
        self, centerline_3d: Centerline3D, scene: VesselScene, branch_id: str
    ) -> CrossSectionsSet:
        """
        Строит контур в каждой точке 3D-центролинии из наблюдаемых дистанций до стенок сосуда.

        Args:
            centerline_3d: объект класса Centerline3D
            scene: объект класса VesselScene, исходная сцена
            branch_id: ID ветви

        Returns:
            CrossSectionsSet с одним сечением на точку

        Notes:
            Касательные оцениваются конечными разностями; базис переносится вдоль кривой.
            Стенки восстанавливаются приближенно по осевой глубине и K[0,0].
        """
        if not isinstance(centerline_3d, Centerline3D):
            raise TypeError("centerline_3d must be a Centerline3D")

        if not isinstance(scene, VesselScene):
            raise TypeError("scene must be a VesselScene")

        if not isinstance(branch_id, str):
            raise TypeError("branch_id must be a string")

        if not branch_id.strip():
            raise ValueError("branch_id must be non-empty")

        points_3d = centerline_3d.points
        num_points_3d = len(points_3d)
        tangents = np.gradient(points_3d, axis=0)

        norms = np.linalg.norm(tangents, axis=1, keepdims=True)

        if not np.all(np.isfinite(norms)) or np.any(norms < 1e-12):
            bad_indices = np.flatnonzero((~np.isfinite(norms)) | (norms[:, 0] < 1e-12))
            raise ValueError(
                f"Cannot estimate non-zero tangents at centerline indices {bad_indices.tolist()}"
            )

        # compute (u, v) basis sequence for each point
        tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
        u_sequence, v_sequence = self._compute_basis_sequence(tangents)

        # Build splines once; reusing them does not change the legacy math.
        views = []
        for projection in scene.projections:
            branch = projection.vessel_geometry_2d.get_branch(branch_id)
            if branch is not None:
                views.append((projection.camera, SplineCenterline2D(branch)))

        cross_sections = []
        for p_idx, p_3d in enumerate(points_3d):
            tau = tangents[p_idx]
            true_points_3d_list = []
            for cam, vessel_2d in views:
                pixel_point = np.array(cam.project(p_3d))
                t_actual = vessel_2d.find_closest_t(pixel_point)
                pt_2d = vessel_2d.calculate_at_t(t_actual)
                dl_in_px = pt_2d.dist_left
                dr_in_px = pt_2d.dist_right

                p_cam = cam.R @ p_3d + cam.t.flatten()
                z_depth = p_cam[2]
                focal_length_px = cam.K[0, 0]

                if not np.isfinite(z_depth) or z_depth <= 0:
                    raise ValueError(
                        f"Non-positive camera depth at centerline index {p_idx}: {z_depth}"
                    )

                if not np.isfinite(focal_length_px) or focal_length_px <= 0:
                    raise ValueError(
                        f"Camera focal length must be positive and finite, got {focal_length_px}"
                    )

                for name, distance in (
                    ("dist_left", dl_in_px),
                    ("dist_right", dr_in_px),
                ):
                    if (
                        distance is None
                        or not np.isscalar(distance)
                        or not isinstance(distance, (int, float, np.number))
                    ):
                        raise ValueError(
                            f"{name} must be a finite non-negative distance, got {distance!r}"
                        )
                    if not np.isfinite(distance) or distance < 0:
                        raise ValueError(
                            f"{name} must be a finite non-negative distance, got {distance!r}"
                        )

                # Приближенный перевод пиксельных расстояний в мировые единицы.
                scale_factor = z_depth / focal_length_px

                if not np.isfinite(scale_factor) or scale_factor <= 0:
                    raise ValueError(
                        f"Invalid image-to-world scale at centerline index {p_idx}"
                    )

                dl_in_mm = dl_in_px * scale_factor
                dr_in_mm = dr_in_px * scale_factor

                view_dir = p_3d - cam.center
                # Направление к стенке перпендикулярно касательной и направлению наблюдения.
                side_vec = np.cross(tau, view_dir)
                side_vec_norm = np.linalg.norm(side_vec)

                if not np.isfinite(side_vec_norm) or side_vec_norm < 1e-9:
                    raise ValueError(
                        f"Cannot determine wall direction at centerline index {p_idx}: "
                        "view direction is parallel to vessel tangent or is invalid"
                    )

                side_vec /= side_vec_norm

                left_wall_3d = p_3d + side_vec * dl_in_mm
                right_wall_3d = p_3d - side_vec * dr_in_mm

                true_points_3d_list.append(left_wall_3d)
                true_points_3d_list.append(right_wall_3d)

            u_axis, v_axis = u_sequence[p_idx], v_sequence[p_idx]

            if true_points_3d_list:
                true_points_3d = np.array(true_points_3d_list)
                contour_3d = self._build_cross_section(
                    p_3d, true_points_3d, tau, u_axis, v_axis
                )
            else:
                contour_3d = self._build_cross_section(
                    p_3d, np.array([]), tau, u_axis, v_axis
                )

            t_val = float(p_idx / (num_points_3d - 1))
            cross_sections.append(
                CrossSection3D(
                    t_value=t_val, center_point=p_3d, contour_points=contour_3d
                )
            )

        return CrossSectionsSet(sections=tuple(cross_sections))

    @staticmethod
    def _checked_points(
        values, name: str, width: int, min_count: int = 0
    ) -> np.ndarray:
        """
        Проверяет массив координат.

        Args:
            values: входные данные
            name: имя для ошибки
            width: число компонент точки
            min_count: минимум строк.

        Returns:
            np.ndarray[float64] (N,width).
        """
        try:
            array = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain numeric coordinates") from exc

        if array.ndim != 2 or array.shape[1] != width:
            raise ValueError(f"{name} must have shape (N, {width}), got {array.shape}")

        if len(array) < min_count:
            raise ValueError(f"{name} must contain at least {min_count} points")

        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must contain only finite coordinates")

        return array

    @staticmethod
    def _checked_vector(values, name: str, width: int) -> np.ndarray:
        """
        Проверяет форму и конечность вектора.

        Args:
            values: входные данные
            name: имя
            width: число компонент.

        Returns:
            np.ndarray[float64] (width,).
        """
        try:
            vector = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain numeric coordinates") from exc

        if vector.shape != (width,):
            raise ValueError(f"{name} must have shape ({width},), got {vector.shape}")

        if not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must contain only finite coordinates")

        return vector

    def _build_cross_section(
        self, center_point_3d, true_points_3d, tangent, u_axis, v_axis
    ):
        """
            Строит одно сечение по стенкам в локальной плоскости.

            Args:
                center_point_3d: центр (точка на центролинии)
                true_points_3d: (M,3) или пустой массив
                tangent: касательная (сейчас не используется)
                u_axis: первая ось
                v_axis: вторая ось

            Returns:
                Массив (num_segments,3).

            Notes:
                При отсутствии точек стенок используется единичная окружность.
        Ошибки построения NURBS не перехватываются.
        """
        center_point_3d = np.asarray(center_point_3d, dtype=np.float64)

        # Compatibility with legacy callers that pass np.array([]) for fallback.
        if np.asarray(true_points_3d).size == 0:
            wall_points_3d = np.empty((0, 3), dtype=float)
        else:
            wall_points_3d = self._checked_points(true_points_3d, "wall_points_3d", 3)

        if len(wall_points_3d) == 0:
            contour_points_2d = self._compute_fallback_contour()

        else:
            wall_points_2d = self._to_local_coordinates(
                center_point_3d,
                wall_points_3d,
                u_axis,
                v_axis,
            )

            contour_points_2d = self._build_nurbs_contour(wall_points_2d)

        contour_points_2d = self._checked_points(
            contour_points_2d, "contour_points_2d", 2, min_count=3
        )
        if len(contour_points_2d) != self.num_segments:
            raise ValueError(
                f"Contour must have {self.num_segments} points, got {len(contour_points_2d)}; "
                "check NURBS sampling"
            )

        world_contour = self._to_world_coordinates(
            contour_points_2d, center_point_3d, u_axis, v_axis
        )
        if not np.all(np.isfinite(world_contour)):
            raise ValueError("Computed contour contains non-finite coordinates")

        return world_contour

    def _compute_basis_sequence(self, tangents) -> tuple[np.ndarray, np.ndarray]:
        """
        Строит согласованные поперечные базисы последовательным переносом
        начального базиса вдоль центролинии.
        Args:
            tangents: непустой массив (N,3) нормированных касательных

        Returns:
            Два массива (N,3): u_sequence, v_sequence
        """
        num_points = len(tangents)
        u_sequence = np.zeros((num_points, 3))
        v_sequence = np.zeros((num_points, 3))

        u_sequence[0], v_sequence[0] = self._compute_local_basis(tangents[0])

        for i in range(1, num_points):
            u_sequence[i], v_sequence[i] = self._transport_basis(
                u_prev=u_sequence[i - 1],
                v_prev=v_sequence[i - 1],
                tau_prev=tangents[i - 1],
                tau_curr=tangents[i],
            )

        return (u_sequence, v_sequence)

    def _compute_local_basis(self, tangent):
        """
        Строит ортонормированный базис плоскости, перпендикулярной касательной.
        (используется только для построения базиса в начальной точке, далее исходя из этого базиса будет строится последовательность базисов).

        Args:
            tangent: ненулевая касательная (3,)

        Returns:
            u_axis, v_axis - два единичных вектора (3,)
        """
        eps = 1e-12
        tangent = np.asarray(tangent, dtype=np.float64)

        tangent = self._checked_vector(tangent, "tangent", 3)

        norm = np.linalg.norm(tangent)
        if not np.all(np.isfinite(tangent)) or norm < eps:
            raise ValueError("tangent must be non-zero")

        tangent /= norm

        # Выбираем ось, наименее сонаправленную с касательной,
        # чтобы избежать вырожденного векторного произведения.
        axes = np.eye(3)
        support_vector = axes[np.argmin(np.abs(axes @ tangent))]

        u_axis = np.cross(support_vector, tangent)

        u_norm = np.linalg.norm(u_axis)

        if not np.isfinite(u_norm) or u_norm < eps:
            raise ValueError("Can not construct normal vector")

        u_axis /= u_norm
        v_axis = np.cross(tangent, u_axis)

        return u_axis, v_axis

    def _transport_basis(self, u_prev, v_prev, tau_prev, tau_curr):
        """
        Переносит поперечный базис минимально возможным поворотом между касательными.

        Args:
            u_prev: предыдущая первая ось
            v_prev: предыдущая вторая ось
            tau_prev: предыдущая единичная касательная
            tau_curr: текущая единичная касательная

        Returns:
            u_next, v_next - перенесённый базис

        Notes:
            Используется формула Родрига. Противоположные касательные
            не задают однозначный минимальный поворот.
        """
        eps = 1e-12
        rotation_axis = np.cross(tau_prev, tau_curr)
        rotation_axis_norm = np.linalg.norm(rotation_axis)

        # Для единичных касательных sin(theta) = ||tau_prev x tau_curr||,
        # cos(theta) = tau_prev @ tau_curr.
        rotation_sin = np.linalg.norm(rotation_axis)
        rotation_cos = np.clip(
            tau_prev @ tau_curr, -1.0, 1.0
        )  # Ограничение из-за погрешностей округления.

        if rotation_sin < eps:
            if rotation_cos < eps:
                raise ValueError("Cannot transport basis between opposite tangents")

            u_next = u_prev.copy()
        else:
            rotation_axis /= rotation_axis_norm

            k_x, k_y, k_z = rotation_axis

            # cross vector product matrix
            # векторное произведение можно представить как умножение на эту матрицу
            K = np.array([[0, -k_z, k_y], [k_z, 0, -k_x], [-k_y, k_x, 0]])

            # Минимальный поворот по формуле Родрига.
            rotation_matrix = (
                np.eye(3) + rotation_sin * K + (1 - rotation_cos) * (K @ K)
            )

            u_next = rotation_matrix @ u_prev

        u_norm = np.linalg.norm(u_next)

        if not np.isfinite(u_norm) or u_norm < eps:
            raise ValueError("Cannot normalize basis")

        u_next /= u_norm
        v_next = np.cross(tau_curr, u_next)

        return u_next, v_next

    def _compute_fallback_contour(self):
        """
        Создает единичную окружность в локальной плоскости.
        Используется когда не получилось построить NURBS контур.

        Returns:
            Массив (num_segments,2)

        Notes:
            Радиус равен единице в мировых единицах; это не оценка анатомического радиуса.
        """
        t = np.linspace(0, 2 * np.pi, self.num_segments + 1)[:-1]
        # fallback contour (circle with radius=1)
        fallback_contour = np.stack([np.cos(t), np.sin(t)], axis=1)

        return fallback_contour

    def _to_local_coordinates(self, center_3d, wall_points_3d, u_axis, v_axis):
        """
        Переводит мировые точки стенки в координаты поперечной плоскости.

        Args:
            center_3d: центр (3,)
            wall_points_3d: (M,3)
            u_axis: ось (3,)
            v_axis: ось (3,)

        Returns:
            Массив (M,2)
        """
        center_3d = self._checked_vector(center_3d, "center_3d", 3)
        wall_points_3d = self._checked_points(wall_points_3d, "wall_points_3d", 3)

        u_axis = self._checked_vector(u_axis, "u_axis", 3)
        v_axis = self._checked_vector(v_axis, "v_axis", 3)

        offset_3d = wall_points_3d - center_3d
        local_points = np.column_stack((offset_3d @ u_axis, offset_3d @ v_axis))

        if not np.all(np.isfinite(local_points)):
            raise ValueError("Local coordinates contain non-finite values")

        return local_points

    def _create_initial_control_points(self, wall_points_2d):
        """
        Масштабирует круговой шаблон по среднему расстоянию стенок до центра.

        Args:
            wall_points_2d: непустой (M,2)

        Returns:
            Начальные контрольные точки (17,2)
        """
        wall_points_2d = self._checked_points(
            wall_points_2d, "wall_points_2d", 2, min_count=1
        )

        mean_radius = float(np.mean(np.linalg.norm(wall_points_2d, axis=1)))
        if not np.isfinite(mean_radius) or mean_radius < 1e-12:
            raise ValueError("Mean wall radius must be finite and positive")

        initial_ctrl_points = self.base_ctrl_points.copy() * mean_radius

        return initial_ctrl_points

    def _build_nurbs_contour(self, wall_points_2d):
        """
        Подгоняет замкнутый NURBS радиальными смещениями контрольных точек.

        Args:
            wall_points_2d: наблюдаемые локальные стенки (M,2)

        Returns:
            Локальные точки дискретизированной кривой (S,2), ожидается S=num_segments

        Notes:
            Контрольные точки смещаются радиально; замыкание учитывается в линейной системе.
            Регуляризация Тихонова добавляет alpha^2 * ||delta||^2 к квадрату невязки.
        """
        wall_points_2d = self._checked_points(
            wall_points_2d, "wall_points_2d", 2, min_count=1
        )
        try:
            from geomdl import NURBS
        except ImportError as exc:
            raise RuntimeError(
                "Building NURBS cross-sections requires geomdl: pip install geomdl"
            ) from exc

        initial_ctrl_points = self._create_initial_control_points(wall_points_2d)

        init_curve = NURBS.Curve()
        init_curve.degree = self.degree
        init_curve.ctrlpts = initial_ctrl_points.tolist()
        init_curve.weights = self.weights
        init_curve.knotvector = self.knotvector
        init_curve.delta = 1 / self.N_ctrls

        u_values = self._compute_u_points(wall_points_2d)
        M = len(u_values)  # number of measurements

        # COMPUTE LEFT HAND SIDE SYSTEM MATRIX
        # basis functions matrix
        R_matrix = self._calculate_nurbs_basis_matrix(u_values)

        # N_ctrls - 1, т.к. Q16 жестко связана с Q0
        J_matrix = np.zeros((2 * M, self.N_ctrls - 1))

        # Объединяем вклады совпадающих первой и последней контрольных точек.
        R_closed = R_matrix[:, :-1].copy()
        R_closed[:, 0] += R_matrix[:, -1]

        # directions of points on vessel wall (v_i)

        directions_2d = self._compute_control_directions(initial_ctrl_points)
        independent_directions = directions_2d[:-1]

        J_tensor = R_closed[:, :, np.newaxis] * independent_directions[np.newaxis, :, :]

        J_matrix = J_tensor.transpose(0, 2, 1).reshape(2 * M, self.N_ctrls - 1)
        # Регуляризация Тихонова ограничивает радиальные смещения.
        # В расширенной системе вес квадрата нормы смещений равен alpha**2.
        regularization_matrix = self.alpha * np.eye(self.N_ctrls - 1)
        system_matrix = np.vstack([J_matrix, regularization_matrix])

        # RIGHT-HAND SIDE part computation
        b_vector = np.zeros(2 * M)

        # same points on initial curve as points from real points on wall
        initial_curve_points = np.array(
            [init_curve.evaluate_single(u) for u in u_values]
        )
        # расхождение между точками на сосуде и точками на начальной nurbs кртвой
        residuals = wall_points_2d - initial_curve_points
        b_vector = residuals.flatten()
        right_hand_side = np.append(b_vector, np.zeros(self.N_ctrls - 1))

        # SOLVING SYSTEM
        displacements, _, _, _ = np.linalg.lstsq(
            system_matrix, right_hand_side, rcond=None
        )
        displacements = np.append(displacements, displacements[0])

        # 4. Вычисляем новые координаты контрольных точек по лучам
        optimized_ctrl_points = (
            initial_ctrl_points + displacements[:, np.newaxis] * directions_2d
        )

        optimized_curve = NURBS.Curve()
        optimized_curve.degree = self.degree
        optimized_curve.ctrlpts = optimized_ctrl_points
        optimized_curve.weights = self.weights
        optimized_curve.knotvector = self.knotvector
        optimized_curve.delta = 1 / self.num_segments

        optimized_contour_points_2d = np.asarray(optimized_curve.evalpts)

        return optimized_contour_points_2d[:, :2]

    def _to_world_coordinates(self, contour_2d, center_point, u_axis, v_axis):
        """
        Вычисляет мировые координаты точек контура из локальной плоскости.

        Args:
            contour_2d: (M,2)
            center_point: центр (3,)
            u_axis: ось
            v_axis: ось

        Returns:
            Массив (M,3)
        """
        contour_2d = self._checked_points(contour_2d, "contour_2d", 2)
        center_point = self._checked_vector(center_point, "center_point", 3)

        u_axis = self._checked_vector(u_axis, "u_axis", 3)
        v_axis = self._checked_vector(v_axis, "v_axis", 3)

        world_contour = (
            center_point
            + contour_2d[:, 0, np.newaxis] * u_axis
            + contour_2d[:, 1, np.newaxis] * v_axis
        )

        if not np.all(np.isfinite(world_contour)):
            raise ValueError("World contour contains non-finite coordinates")

        return world_contour

    def _calculate_nurbs_basis_matrix(self, u_points: np.ndarray) -> np.ndarray:
        """
        Вычисляет рациональные базисные функции NURBS для заданных параметров.

        Args:
            u_points: непустой (M,) в [0,1]

        Returns:
            R_matrix (M,17): строки соответствуют параметрам, столбцы — контрольным точкам.
        """
        try:
            from geomdl import helpers
        except ImportError as exc:
            raise RuntimeError(
                "NURBS basis evaluation requires geomdl: pip install geomdl"
            ) from exc

        u_points = self._checked_vector_of_parameters(u_points)
        M = len(u_points)

        R_matrix = np.zeros((M, self.N_ctrls))

        for k, u in enumerate(u_points):
            # Защита от выхода за правую границу параметрического пространства
            if u >= 1.0:
                u = 1.0 - 1e-15

            # 1. Находим активный интервал узлов (span)
            span = helpers.find_span_linear(
                self.degree, self.knotvector, self.N_ctrls, u
            )

            # 2. Вычисляем ненулевые значения базисных функций B-сплайна (их p + 1 штук)
            N = helpers.basis_function(self.degree, self.knotvector, span, u)

            # 3. Считаем знаменатель для рациональной формулы NURBS (взвешенная сумма)
            denominator = 0.0
            for j in range(self.degree + 1):
                idx = span - self.degree + j
                denominator += N[j] * self.weights[idx]

            if not np.isfinite(denominator) or denominator <= 0:
                raise ValueError(f"Invalid NURBS basis denominator at parameter {u}")

            # 4. Записываем нормализованные значения NURBS в строку матрицы
            for j in range(self.degree + 1):
                idx = span - self.degree + j
                # Формула: R_{k, i} = (N_i * w_i) / Sum(N_j * w_j)
                R_matrix[k, idx] = (N[j] * self.weights[idx]) / denominator

        return R_matrix

    def _compute_u_points(self, true_points):
        """
        Приближённо сопоставляет точкам параметры NURBS по полярному углу.

        Args:
            true_points: непустой (M,2) массив локальных точек

        Returns:
            Массив (M,) в [0,1)
        """
        true_points = self._checked_points(
            true_points, "wall_points_2d", 2, min_count=1
        )

        angles = np.arctan2(true_points[:, 1], true_points[:, 0])
        angles = np.where(angles < 0, angles + 2 * np.pi, angles)

        u_points = angles / (2 * np.pi)
        u_points = np.clip(
            u_points, 0.0, 1.0 - 1e-6
        )  # Не включаем повторную конечную точку замкнутой кривой.

        return u_points

    @staticmethod
    def _checked_vector_of_parameters(values) -> np.ndarray:
        """
        Проверяет одномерный массив параметров NURBS.

        Args:
            values: исходные параметры

        Returns:
            Непустой конечный (M,) в [0,1]
        """
        try:
            parameters = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("u_values must contain numeric parameters") from exc

        if parameters.ndim != 1 or len(parameters) == 0:
            raise ValueError("u_values must be a non-empty 1D array")

        if not np.all(np.isfinite(parameters)) or np.any(
            (parameters < 0) | (parameters > 1)
        ):
            raise ValueError("u_values must contain finite parameters in [0, 1]")

        return parameters

    def _compute_control_directions(self, ctrl_points):
        """
        Вычисляет направления радиального смещения контрольных точек.

        Args:
            ctrl_points: непустой (M,2)

        Returns:
            Единичные векторы направления (M,2)
        """
        ctrl_points = self._checked_points(ctrl_points, "ctrl_points", 2, min_count=1)
        norms = np.linalg.norm(ctrl_points, axis=1, keepdims=True)

        if not np.all(np.isfinite(norms)) or np.any(norms < 1e-8):
            raise ValueError("Control points must have finite, non-zero radii")

        ctrl_directions = ctrl_points / norms

        return ctrl_directions
