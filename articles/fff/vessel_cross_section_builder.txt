import math
import numpy as np
from numpy import linalg
from typing import List
from geomdl import NURBS, helpers, evaluators
from .vessel_centerline import Vessel3DCenterline
from .vessel_scene import VesselScene

class VesselCrossSectionBuilder:
    def __init__(self, num_segments: int = 32, alpha: float = 0.02):
        self.num_segments = num_segments
        self.alpha = alpha

        self.tan225 = math.tan(math.radians(22.5))
        self.cos45 = math.cos(math.radians(45.0))
        self.w = math.cos(math.radians(22.5))
        self.degree = 2
        self.N_ctrls = 17

        self.knotvector = [
            0.0, 0.0, 0.0, 0.125, 0.125, 0.25, 0.25, 0.375, 0.375,
            0.5, 0.5, 0.625, 0.625, 0.75, 0.75, 0.875, 0.875, 1.0, 1.0, 1.0
        ]

        self.weights = [
            1.0, self.w, 1.0, self.w, 1.0, self.w, 1.0, self.w,
            1.0, self.w, 1.0, self.w, 1.0, self.w, 1.0, self.w, 1.0
        ]

        self.base_ctrl_points = np.array([
            [1.0, 0.0, 0.0], [1.0, self.tan225, 0.0], [self.cos45, self.cos45, 0.0],
            [self.tan225, 1.0, 0.0], [0.0, 1.0, 0.0], [-self.tan225, 1.0, 0.0],
            [-self.cos45, self.cos45, 0.0], [-1.0, self.tan225, 0.0], [-1.0, 0.0, 0.0],
            [-1.0, -self.tan225, 0.0], [-self.cos45, -self.cos45, 0.0], [-self.tan225, -1.0, 0.0],
            [0.0, -1.0, 0.0], [self.tan225, -1.0, 0.0], [self.cos45, -self.cos45, 0.0],
            [1.0, -self.tan225, 0.0], [1.0, 0.0, 0.0]
        ])

    def build_cross_sections(self, centerline_3d: Vessel3DCenterline, scene: VesselScene):
        points_3d = centerline_3d.points
        num_points_3d = centerline_3d.num_points

        tangents = np.gradient(points_3d, axis=0)
        tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)

        cross_sections = []
        camera_ids = scene.get_ids()
        num_cameras = len(camera_ids)

        for p_idx, p_3d in enumerate(points_3d):
            tau = tangents[p_idx]
            true_points_3d_list = list()

            for cam_id in camera_ids:
                cam = scene.get_camera(cam_id)
                vessel_2d = scene.get_projection(cam_id)

                if cam is None or vessel_2d is None: continue

                pixel_point = np.array(cam.project_point(p_3d))

                t_actual = vessel_2d.find_closest_t(pixel_point)

                pt_2d = vessel_2d.calculate_at_t(t_actual)
                dl_in_px = pt_2d.dist_left
                dr_in_px = pt_2d.dist_right

                p_cam = cam.R @ p_3d + cam.t.flatten()
                z_depth = p_cam[2]
                focal_length_px = cam.K[0, 0]

                scale_factor = z_depth / focal_length_px
                dl_in_mm = dl_in_px * scale_factor
                dr_in_mm = dr_in_px * scale_factor

                view_dir = p_3d - cam.center
                side_vec = np.cross(tau, view_dir)
                side_vec_norm = np.linalg.norm(side_vec)

                if side_vec_norm < 1e-9:
                    continue
                side_vec /= side_vec_norm

                left_wall_3d = p_3d + side_vec * dl_in_mm
                right_wall_3d = p_3d - side_vec * dr_in_mm

                true_points_3d_list.append(left_wall_3d)
                true_points_3d_list.append(right_wall_3d)

            if true_points_3d_list:
                true_points_3d = np.array(true_points_3d_list)
                contour_3d = self._build_cross_section(p_3d, true_points_3d, tau)
                cross_sections.append(contour_3d)
            else:
                contour_3d = self._build_cross_section(p_3d, np.array([]), tau)
                cross_sections.append(contour_3d)

        return cross_sections

    def _build_cross_section(self, p_3d, true_points_3d, tangent):
        if true_points_3d.shape[0] == 0:
            t = np.linspace(0, 2 * np.pi, self.num_segments + 1)[:-1]
            eval_points_2d = np.stack([np.cos(t), np.sin(t)], axis=1)
            ref_vec = np.array([0, 1, 0]) if abs(tangent[0]) < 0.9 else np.array([1, 0, 0])
            u_axis = np.cross(tangent, ref_vec); u_axis /= np.linalg.norm(u_axis)
            v_axis = np.cross(tangent, u_axis)
            return p_3d + eval_points_2d[:, 0, np.newaxis] * u_axis + eval_points_2d[:, 1, np.newaxis] * v_axis
        # 1. Перевод true_points (3D) в локальную 2D систему сечения (плоскость)
        # Создаем базис (u_axis, v_axis) перпендикулярно касательной
        ref_vec = np.array([0, 1, 0]) if abs(tangent[0]) < 0.9 else np.array([1, 0, 0])
        u_axis = np.cross(tangent, ref_vec)
        u_axis /= np.linalg.norm(u_axis)
        v_axis = np.cross(tangent, u_axis)

        # Центрируем и проецируем точки на плоскость
        vectors = true_points_3d - p_3d
        local_true_2d = np.stack([vectors @ u_axis, vectors @ v_axis], axis=1)

        radii = np.linalg.norm(local_true_2d, axis=1)
        mean_radius = np.mean(radii) if len(radii) > 0 else 1.0

        scaled_ctrl_points = self.base_ctrl_points.copy()
        scaled_ctrl_points[:, :2] *= mean_radius

        init_curve = NURBS.Curve()
        init_curve.degree = self.degree
        init_curve.ctrlpts = scaled_ctrl_points.tolist()
        init_curve.weights = self.weights
        init_curve.knotvector = self.knotvector
        init_curve.delta = 0.01
        init_contour_points = np.array(init_curve.evalpts)


        u_points = self._compute_u_points(local_true_2d) # [0, 0.0833, 0.16666, 0.25, 0.5, 0.58333, 0.6666, 0.75] # TODO: calculate vector by true_points vector
        # print(u_points)
        M = len(u_points)

        R_matrix = self._calculate_nurbs_basis_matrix(u_points) # basis functions matrix

        J_matrix = np.zeros((2 * M, self.N_ctrls - 1)) # N_ctrls - 1, т.к. Q16 жестко связана с Q0
        b_vector = np.zeros(2 * M)

        P_k_0 = np.array([init_curve.evaluate_single(u) for u in u_points])
        dP = local_true_2d - P_k_0[:, :2]
        b_vector = dP[:, :2].flatten()

        R_closed = R_matrix[:, :-1].copy()
        R_closed[:, 0] += R_matrix[:, -1]

        # TODO: separate to function
        ctrl_directions = self._compute_control_directions(scaled_ctrl_points) # directions of points on vessel wall (v_i)
        v = ctrl_directions[:-1, :2]

        J_tensor = R_closed[:, :, np.newaxis] * v[np.newaxis, :, :]

        J_matrix = J_tensor.transpose(0, 2, 1).reshape(2 * M, self.N_ctrls - 1)
        J_matrix = np.vstack([J_matrix, self.alpha * np.eye(self.N_ctrls - 1)])

        b_vector = np.append(b_vector, np.zeros(self.N_ctrls - 1))

        dR, _, _, _ = np.linalg.lstsq(J_matrix, b_vector, rcond=None)
        dR = np.append(dR, dR[0])

        # 4. Вычисляем новые координаты контрольных точек по лучам

        ctrl_points_2d = scaled_ctrl_points[:, :2]
        ctrl_directions_2d = ctrl_directions[:, :2]

        optimized_2d_ctrl_points = ctrl_points_2d + dR[:, np.newaxis] * ctrl_directions_2d

        optimized_curve = NURBS.Curve()
        optimized_curve.degree = self.degree
        optimized_curve.ctrlpts = np.hstack([optimized_2d_ctrl_points, np.zeros((self.N_ctrls, 1))]).tolist()
        optimized_curve.weights = self.weights
        optimized_curve.knotvector = self.knotvector
        optimized_curve.delta = 0.01 #  / self.num_segments

        optimized_contour_points = np.array(optimized_curve.evalpts)


        # # Cross section vizualization
        # import matplotlib.pyplot as plt
        # plt.plot(init_contour_points[:, 0], init_contour_points[:, 1], color="blue", linestyle="-.", linewidth=0.5)
        # plt.plot(scaled_ctrl_points[:, 0], scaled_ctrl_points[:, 1], color="blue", marker="x", linestyle=" ")
        # plt.plot(local_true_2d[:, 0], local_true_2d[:, 1], color="green", marker="s", linestyle=" ")
        #
        # plt.plot(optimized_2d_ctrl_points[:, 0], optimized_2d_ctrl_points[:, 1], color="green", marker="x", linestyle=" ")
        # plt.plot(optimized_contour_points[:, 0], optimized_contour_points[:, 1], color="green", linestyle="--")
        # plt.axis("equal")
        # plt.show()

        pts_2d = optimized_contour_points[:, :2]

        return (p_3d +
                pts_2d[:, 0, np.newaxis] * u_axis +
                pts_2d[:, 1, np.newaxis] * v_axis)
        # return (p_3d + optimized_contour_points[:, 0, np.newaxis] * u_axis +
        #                optimized_contour_points[:, 1, np.newaxis] * v_axis)

    def _calculate_nurbs_basis_matrix(self, u_points: np.ndarray) -> np.ndarray:
        M = len(u_points)

        R_matrix = np.zeros((M, self.N_ctrls))

        for k, u in enumerate(u_points):
            # Защита от выхода за правую границу параметрического пространства
            if u >= 1.0:
                u = 1.0 - 1e-15

            # 1. Находим активный интервал узлов (span)
            span = helpers.find_span_linear(self.degree, self.knotvector, self.N_ctrls, u)

            # 2. Вычисляем ненулевые значения базисных функций B-сплайна (их p + 1 штук)
            N = helpers.basis_function(self.degree, self.knotvector, span, u)

            # 3. Считаем знаменатель для рациональной формулы NURBS (взвешенная сумма)
            denominator = 0.0
            for j in range(self.degree + 1):
                idx = span - self.degree + j
                denominator += N[j] * self.weights[idx]

            # 4. Записываем нормализованные значения NURBS в строку матрицы
            for j in range(self.degree + 1):
                idx = span - self.degree + j
                # Формула: R_{k, i} = (N_i * w_i) / Sum(N_j * w_j)
                R_matrix[k, idx] = (N[j] * self.weights[idx]) / denominator

        return R_matrix

    def _compute_u_points(self, true_points):
        angles = np.arctan2(true_points[:, 1], true_points[:, 0])
        angles = np.where(angles < 0, angles + 2 * np.pi, angles)
        # print(angles * 180 / np.pi)
        u_points = angles / (2 * np.pi)
        u_points = np.clip(u_points, 0.0, 1.0 - 1e-6) # Сразу защитит от сюрпризов float в будущем
        # u_points = np.sort(u_points)

        return u_points

    def _compute_control_directions(self, ctrl_points):
        ctrl_directions = np.zeros_like(ctrl_points) # directions of points on vessel wall (v_i)
        for i in range(self.N_ctrls):
            norm = np.linalg.norm(ctrl_points[i])
            if norm > 0:
                ctrl_directions[i] = ctrl_points[i] / norm
        return ctrl_directions

    # def get_true_points_for_section(self, p_3d, centerline_3d, scene):
    #     true_points = []
    #
    #     # 1. Находим касательную (вектор направления) в этой точке для ориентации сечения
    #     # В идеале берется через производную сплайна центральной линии
    #     tangent = centerline_3d.get_tangent_at_point(p_3d) 
    #
    #     for cam_id in scene.get_ids():
    #         cam = scene.get_camera(cam_id)
    #         vessel_2d = scene.get_projection(cam_id)
    #
    #         # 2. Проецируем 3D центр на камеру, чтобы понять, какой t нам нужен
    #         u_px, v_px = cam.project_point(p_3d)
    #
    #         # 3. Ищем ближайший t на 2D сплайне сосуда
    #         # (вам может потребоваться дописать этот метод в Vessel2DCenterline)
    #         t_actual = vessel_2d.find_closest_t(np.array([u_px, v_px]))
    #
    #         # 4. Получаем данные из 2D (dist_left, dist_right)
    #         pt_2d = vessel_2d.calculate_at_t(t_actual)
    #         dl = pt_2d.dist_left
    #         dr = pt_2d.dist_right
    #
    #         # 5. ВАЖНО: Перевод из пикселей в мм (масштабирование)
    #         # Scale = Z / f, где f = cam.K[0,0]
    #         p_cam = cam.R @ p_3d + cam.t.flatten()
    #         scale = p_cam[2] / cam.K[0, 0]
    #
    #         dl_mm, dr_mm = dl * scale, dr * scale
    #
    #         # 6. Вычисляем векторы влево/вправо в 3D
    #         # Вектор "влево" перпендикулярен направлению на камеру и касательной сосуда
    #         view_dir = p_3d - cam.center # cam.center можно получить через SVD матрицы P
    #         side_vec = np.cross(tangent, view_dir)
    #         side_vec /= np.linalg.norm(side_vec)
    #
    #         # Добавляем точки стенки
    #         true_points.append(p_3d + side_vec * dl_mm)
    #         true_points.append(p_3d - side_vec * dr_mm)
    #
    #     return np.array(true_points)

