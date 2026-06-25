from abc import ABC, abstractmethod
import numpy as np
from typing import List, Optional, Union, Dict, Any

from .point import Point
from .line import Line
from .vessel_scene import VesselScene
from .vessel_centerline import Vessel2DCenterline


import matplotlib.pyplot as plt
def debug_matching_step(main_point: Point, 
                        epipolar_line_forward: Line, 
                        candidates: List[Point], 
                        chosen_candidate: Optional[Point],
                        main_projection_points: np.ndarray,
                        other_projection_points: np.ndarray,
                        F_back: np.ndarray,  # Матрица для обратной проекции (from other to main)
                        step_idx: int) -> None:
    """
    Визуализирует прямой и обратный шаг эпиполярного сопоставления.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Границы для отрисовки линий
    x_min_1, x_max_1 = np.min(main_projection_points[:, 0]) - 30, np.max(main_projection_points[:, 0]) + 30
    x_min_2, x_max_2 = np.min(other_projection_points[:, 0]) - 30, np.max(other_projection_points[:, 0]) + 30
    x_vals_1 = np.linspace(x_min_1, x_max_1, 200)
    x_vals_2 = np.linspace(x_min_2, x_max_2, 200)

    # =========================================================================
    # ЛЕВАЯ ПАНЕЛЬ: Главная камера (Прямая точка + ОБРАТНЫЕ эпиполярные линии)
    # =========================================================================
    ax1.plot(main_projection_points[:, 0], main_projection_points[:, 1], color='gray', alpha=0.4, label='Сплайн сосуда (Кам 1)')
    ax1.scatter(main_point.coords[0], main_point.coords[1], color='red', s=120, zorder=6, label='Исходная точка (Main)')
    
    # Отрисовка обратных эпиполярных линий от каждого кандидата
    if candidates:
        for idx, cand in enumerate(candidates):
            # Строим эпиполярную линию на первой камере от точки на второй камере
            line_back = Line.find_from_epipolar_geometry(F_back, cand)
            A, B, C = line_back.get_parameters()
            
            if abs(B) > 1e-6:
                y_vals = (-A * x_vals_1 - C) / B
                # Подсветим обратную линию выбранного кандидата зеленым, остальных — пунктиром
                if chosen_candidate and cand == chosen_candidate:
                    ax1.plot(x_vals_1, y_vals, '-', color='green', linewidth=1.5, zorder=4, label='Обратная линия матча')
                else:
                    ax1.plot(x_vals_1, y_vals, ':', color='orange', alpha=0.7, zorder=3)

    ax1.set_title(f"Камера 1 (Главная) — Шаг {step_idx}")
    ax1.set_xlim(x_min_1, x_max_1)
    ax1.set_ylim(np.min(main_projection_points[:, 1]) - 30, np.max(main_projection_points[:, 1]) + 30)
    ax1.invert_yaxis()
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(loc='upper right')

    # =========================================================================
    # ПРАВАЯ ПАНЕЛЬ: Целевая камера (ПРЯМАЯ линия + кандидаты)
    # =========================================================================
    ax2.plot(other_projection_points[:, 0], other_projection_points[:, 1], color='gray', alpha=0.4, label='Сплайн сосуда (Кам 2)')
    
    # Рисуем прямую эпиполярную линию
    A, B, C = epipolar_line_forward.get_parameters()
    if abs(B) > 1e-6:
        y_vals = (-A * x_vals_2 - C) / B
        ax2.plot(x_vals_2, y_vals, '--', color='blue', linewidth=1.5, label='Прямая эпиполярная линия')
    
    # Рисуем найденных кандидатов пересечения
    if candidates:
        cand_coords = np.array([c.coords for c in candidates])
        ax2.scatter(cand_coords[:, 0], cand_coords[:, 1], color='orange', s=60, zorder=4, label='Кандидаты')
        for idx, c in enumerate(candidates):
            ax2.text(c.coords[0] + 3, c.coords[1] - 3, f"t={c.t:.3f}", color='darkorange', fontsize=9, fontweight='bold')
            
    # Выделяем точку, которую в итоге забрал алгоритм
    if chosen_candidate is not None:
        ax2.scatter(chosen_candidate.coords[0], chosen_candidate.coords[1], 
                    color='green', s=150, marker='X', zorder=5, label='Выбранный матч')
        
    ax2.set_title(f"Камера 2 (Целевая)")
    ax2.set_xlim(x_min_2, x_max_2)
    ax2.set_ylim(np.min(other_projection_points[:, 1]) - 30, np.max(other_projection_points[:, 1]) + 30)
    ax2.invert_yaxis()
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(loc='upper right')
    
    plt.tight_layout()
    plt.show()


class BasePointMatcher(ABC):
    scene: VesselScene
    F_tensor:  np.ndarray
    id_to_idx: Dict[Any, int]
    scene_ids: list

    def __init__(self, scene: VesselScene, F_tensor: np.ndarray, id_to_idx: dict):
        self.scene = scene
        self.F_tensor = F_tensor
        self.id_to_idx = id_to_idx
        self.scene_ids = list(self.scene.get_ids())
        
    @abstractmethod
    def find_corresponding_points(self) -> np.ndarray:
        pass

class GreedyMatcher(BasePointMatcher):
    def _find_matching_points_condidats(self, main_point: Point, Fund_matrix: np.ndarray, centerline: Vessel2DCenterline) -> Optional[List[Point]]:
        epipolar_line = Line.find_from_epipolar_geometry(Fund_matrix, main_point)

        intersection_points = centerline.find_intersection_points(epipolar_line)

        if intersection_points is not None:
            return intersection_points

        return None

    def _choose_best_candidate(self, candidates: Union[List[Point], np.ndarray, List[np.ndarray], List[List[float]]],
                               last_valid_candidate: Optional[Point], t_start: float = 0.0, t_end: float = 1.0) -> Optional[Point]:
        EPS = 1e-6
        best_candidate = None

        # print("Candidates:", candidates)

        if last_valid_candidate is None:
            return min(candidates, key=lambda cand_point: cand_point.t)

        last_t = last_valid_candidate.t

        if t_end > t_start:
            forward_candidates = [cand for cand in candidates if cand.t > last_t + EPS]
        else:
            forward_candidates = [cand for cand in candidates if cand.t < last_t - EPS]

        if forward_candidates:
            best_candidate = min(forward_candidates, key=lambda cand_point: cand_point.t)
        else: # Error while condidates finding. They are behind at current validationg point
            best_candidate = min(candidates, key=lambda cand: np.linalg.norm(
                np.array(cand.coords) - np.array(last_valid_candidate.coords)
            ))
            # print("Error while condidates finding. They are behind last validated point")
            # raise ValueError("Error while condidates finding. They are behind last validated point")

        # print("best_candidate: ", best_candidate)
        
        return best_candidate
        
    def find_corresponding_points(self) -> np.ndarray:
        # TODO: add choosing optimal main camera/projection in the future
        main_cam_id = self.scene_ids[0]
        main_cam_idx = self.id_to_idx[main_cam_id]
        # main_camera = self.scene.get_camera(main_cam_id)
        
        main_projection_points = self.scene.get_projection(main_cam_id)
        
        num_points = len(main_projection_points.points) # * 2 # Select twice as many points for greater accuracy
        num_cameras = len(self.scene_ids)
        
        correspondences_points = np.zeros((num_points, num_cameras, 2))
        
        remaining_ids = self.scene_ids.copy()
        remaining_ids.remove(main_cam_id)

        other_centerlines = {}
        
        for current_id in remaining_ids:
            vessel_centerline = self.scene.get_projection(current_id)
            other_centerlines[current_id] = vessel_centerline
            # other_camera = self.scene.get_camera(current_id)
            # fundamental_matrices[current_id] = self._compute_Fundamental_matrix(main_camera, other_camera) # compute in other function

        
        last_valid_points = {cam_id: None for cam_id in remaining_ids}

        main_t_steps = np.linspace(0.0, 1.0, num_points) # TODO: add start and end t point

        # # DEBUG INFO^
        # ordered_camera_ids = [main_id] + remaining_ids
        # for i, cam_id in enumerate(ordered_camera_ids):
        #     print(f"Столбец {i} в массиве геометрии сопоставлен с {cam_id}")
    
        for point_idx, main_t_point in enumerate(main_t_steps):
            main_point = main_projection_points.calculate_at_t(main_t_point)
            correspondences_points[point_idx, main_cam_idx] = main_point.coords # Change to camera index for more flexebility

            for cam_idx, current_id in enumerate(remaining_ids, start=1):
                curr_cam_idx = self.id_to_idx[current_id]
                F = self.F_tensor[main_cam_idx, curr_cam_idx] # fundamental_matrices.get(current_id)
                
                centerline = other_centerlines[current_id]

                candidate_points = self._find_matching_points_condidats(main_point, F, centerline)

                if candidate_points is not None:
                    best_candidate = self._choose_best_candidate(
                        candidate_points,
                        last_valid_points[current_id],
                        t_start=0.0,
                        t_end=1.0
                    )
                    

                    # correspondences_points[point_idx, curr_cam_idx] = best_candidate.coords
                    # last_valid_points[current_id] = best_candidate

                    if best_candidate is not None:
                        # print(type(best_candidate))
                        # print(best_candidate.coords)
                        correspondences_points[point_idx, curr_cam_idx] = best_candidate.coords
                        last_valid_points[current_id] = best_candidate
                    else:
                        correspondences_points[point_idx, curr_cam_idx] = np.array([np.nan, np.nan])
                else:
                    correspondences_points[point_idx, curr_cam_idx] = np.array([np.nan, np.nan])

        return correspondences_points


class CrossValidationMatcher(BasePointMatcher):
    EPS = 3.0
    EPS_T = 0.01

    def _find_matching_points_condidats(self, main_point: Point, Fund_matrix: np.ndarray, centerline: Vessel2DCenterline) -> Optional[List[Point]]:
        epipolar_line = Line.find_from_epipolar_geometry(Fund_matrix, main_point)
        intersection_points = centerline.find_intersection_points(epipolar_line)
        if intersection_points is not None:
            return intersection_points
        return None

    def _choose_best_candidates(self, main_cam_idx: int, main_point: Point, all_candidates: Dict[int, List[Point]],
                                other_centerlines: Dict[int, Vessel2DCenterline], last_valid_points: Dict[int, Optional[Point]],
                                t_start: float = 0.0, t_end: float = 1.0) -> Dict[int, Optional[Point]]:
        FORWARD = t_end > t_start

        best_cond_points = {}

        # перебираем все побочные камеры
        for curr_cam_idx, candidates in all_candidates.items():
            if not candidates:
                best_cond_points[curr_cam_idx] = None
                continue

            # история curr камеры
            last_valid_candidate = last_valid_points.get(curr_cam_idx)

            # если ее нет, берем начальную точку
            if last_valid_candidate is None or last_valid_candidate.t is None:
                # TODO: separate it to function _get_initial_point
                best_cond_points[curr_cam_idx] = self._get_initial_point(candidates, FORWARD)

                continue

            last_t = last_valid_candidate.t
            max_dist = float('inf')
            best_candidate = None

            # перебираем кандидатов 
            for candidate_point in candidates:
                if candidate_point.t is None: continue

                # Filtering point by t window, to choose not a realy far point
                if abs(candidate_point.t - last_t) > 0.1:
                    continue

                # Проецируем кандидатов на main плоскость
                F_back = self.F_tensor[curr_cam_idx, main_cam_idx]
                epipolar_line_back = Line.find_from_epipolar_geometry(F_back, candidate_point)

                intersection_points = other_centerlines[main_cam_idx].find_intersection_points(epipolar_line_back)

                if intersection_points is None or len(intersection_points) == 0:
                    continue

                # Если далеко - нам такое не нужно (хотя я вообще не уверен, что это когда-то сработает)
                main_dist = min(np.linalg.norm(main_point.coords - p.coords) for p in intersection_points)
                if main_dist > self.EPS:
                    continue

                total_score = self._evaluate_candidate_score(
                    curr_cam_idx=curr_cam_idx,
                    candidate_point=candidate_point,
                    main_dist=main_dist,
                    last_valid_points=last_valid_points,
                    other_centerlines=other_centerlines,
                    last_t=last_t,
                    FORWARD=FORWARD
                )

                # Выбор глобального минимума на камере по total_score
                if total_score < max_dist:
                    best_candidate = candidate_point
                    max_dist = total_score

                # # TODO: separate to function _evaluate_best_camera_candidate
                # # Проверяем с другими камерами, которые уже прошли (то есть у них есть точка, проверенная с main камерой)
                # # Берем их из переданного last_valid_points (прошлый шаг)
                # # best_candidate = self._evaluate_best_camera_candidate(...)
                # best_candidate = self._evaluate_best_camera_candidate(
                #     curr_cam_idx=curr_cam_idx,
                #     main_cam_idx=main_cam_idx,
                #     main_point=main_point,
                #     candidate=candidate,
                #     candidates=candidates,
                #     other_centerlines=other_centerlines,
                #     last_valid_points=last_valid_points,
                #     last_t=last_t,
                #     FORWARD=FORWARD
                # )

            # Если что-то пошло по пенсне
            # TODO: separate this to function _fallback()
            if best_candidate is None and last_t is not None:
                best_candidate = self._get_fallback_point(candidates, last_t, FORWARD)

            best_cond_points[curr_cam_idx] = best_candidate

        return best_cond_points

    def _get_initial_point(self, candidates: List[Point], FORWARD: bool = True):
        if FORWARD:
            return min(candidates, key=lambda cand_point: cand_point.t if cand_point.t is not None else 0.0)
        else:
            return max(candidates, key=lambda cand_point: cand_point.t if cand_point.t is not None else 1.0)

    def _evaluate_candidate_score(self, curr_cam_idx: int, candidate_point: Point, main_dist: float,
                                  last_valid_points: Dict[int, Optional[Point]], 
                                  other_centerlines: Dict[int, Vessel2DCenterline], 
                                  last_t: float, FORWARD: bool) -> float:
        cross_heometry_err = 0.0
        valid_cross_cameras = 0

        for other_cam_idx, valid_point in last_valid_points.items():
            if other_cam_idx == curr_cam_idx or valid_point is None:
                continue

            # Проецируем нашу точку на другие и смотрим расстояние до эпиполярных линий
            F_cross = self.F_tensor[curr_cam_idx, other_cam_idx]
            cross_epipolar_line = Line.find_from_epipolar_geometry(F_cross, candidate_point)
            cross_intersect_points = other_centerlines[other_cam_idx].find_intersection_points(cross_epipolar_line)

            if cross_intersect_points is None or len(cross_intersect_points) == 0: 
                continue

            cross_dist = min(np.linalg.norm(valid_point.coords - p.coords) for p in cross_intersect_points)
            cross_heometry_err += cross_dist
            valid_cross_cameras += 1
        
        average_cross_err = (cross_heometry_err / valid_cross_cameras) if valid_cross_cameras > 0 else 0.0

        # Расчет штрафа за шаг по параметру t
        delta_t = (candidate_point.t - last_t) if FORWARD else (last_t - candidate_point.t)

        if delta_t < 1e-4:
            penalty = abs(delta_t) * 2000.0
        else:
            penalty = max(0.0, delta_t - self.EPS_T) * 150.0
        
        return main_dist + average_cross_err + penalty

    # def _evaluate_best_camera_candidate(self, curr_cam_idx: int, main_cam_idx: int, main_point: Point, candidate: Point,
    #                                     candidates: List[Point], other_centerlines: Dict[int, Vessel2DCenterline],
    #                                     last_valid_points: Dict[int, Optional[Point]], last_t: float, FORWARD: bool) -> Optional[Point]:
    #     best_candidate = None
    #
    #     max_dist = float("inf")
    #     cross_heometry_err = 0.0
    #     valid_cross_cameras = 0
    #
    #     for other_cam_idx, valid_point in last_valid_points.items():
    #         # НЕ проверяем текущую и главную
    #         if other_cam_idx == curr_cam_idx or valid_point is None:
    #             continue
    #
    #         # Проверяем текущую точку с точками на предыдущих камерах
    #         # Проецируем нашу точку на другие и смотрим, насколько большим будет рассояние да эпиполяч
    #         F_cross = self.F_tensor[curr_cam_idx, other_cam_idx]
    #         cross_epipolar_line = Line.find_from_epipolar_geometry(F_cross, candidate_point)
    #
    #         # Берем сплайн для other_cam
    #         cross_intersect_points = other_centerlines[other_cam_idx].find_intersection_points(cross_epipolar_line)
    #
    #         if cross_intersect_points is None or len(cross_intersect_points) == 0: 
    #             continue
    #
    #         cross_dist = min(np.linalg.norm(valid_point.coords - p.coords) for p in cross_intersect_points)
    #
    #         cross_heometry_err += cross_dist
    #         valid_cross_cameras += 1
    #
    #     average_cross_err = (cross_heometry_err / valid_cross_cameras) if valid_cross_cameras > 0 else 0.0
    #
    #     penalty = 0.0
    #
    #     if FORWARD: delta_t = candidate_point.t - last_t
    #     else: delta_t = last_t - candidate_point.t
    #
    #     if delta_t < 1e-4:
    #         penalty = abs(delta_t) * 2000.0
    #     else:
    #         penalty = max(0.0, delta_t - EPS_T) * 150.0
    #
    #     total_score = main_dist + average_cross_err + penalty
    #
    #     if total_score < max_dist:
    #         best_candidate = candidate_point
    #         max_dist = total_score
    #
    #     return best_candidate


    def _get_fallback_point(self, candidates: List[Point], last_t: float, FORWARD: bool = True):
        best_candidate = None

        if FORWARD:
            local_forward = [c for c in candidates if c.t is not None and last_t - 1e-4 <= c.t <= last_t + 0.1]
        else:
            local_forward = [c for c in candidates if c.t is not None and last_t - 0.1 <= c.t <= last_t + 1e-4]

        if local_forward:
            if FORWARD: best_candidate = min(local_forward, key=lambda c: c.t)
            else: best_candidate = max(local_forward, key=lambda c: c.t)

        return best_candidate

    def find_corresponding_points(self, t_start: float = 0.0, t_end: float = 1.0) -> np.ndarray:
        main_cam_id = self.scene_ids[0]
        main_cam_idx = self.id_to_idx[main_cam_id]

        main_projection_points = self.scene.get_projection(main_cam_id)

        num_points = len(main_projection_points.points) 
        num_cameras = len(self.scene_ids)

        correspondences_points = np.zeros((num_points, num_cameras, 2))

        remaining_ids = self.scene_ids.copy()
        remaining_ids.remove(main_cam_id)

        last_valid_points = {self.id_to_idx[cid]: None for cid in remaining_ids} 
        other_centerlines = {self.id_to_idx[cid]: self.scene.get_projection(cid) for cid in self.scene_ids}

        main_t_steps = np.linspace(0.0, 1.0, num_points)

        for point_idx, main_t_point in enumerate(main_t_steps):
            main_point = main_projection_points.calculate_at_t(main_t_point)
            correspondences_points[point_idx, main_cam_idx] = main_point.coords 

            all_candidates = dict()

            for current_id in remaining_ids:
                curr_cam_idx = self.id_to_idx[current_id]
                F = self.F_tensor[main_cam_idx, curr_cam_idx]
                centerline = other_centerlines[curr_cam_idx]

                condidate_points = self._find_matching_points_condidats(main_point, F, centerline)
                all_candidates[curr_cam_idx] = condidate_points if condidate_points is not None else []

            chosen_points_dict = self._choose_best_candidates(
                main_cam_idx=main_cam_idx,
                main_point=main_point,
                all_candidates=all_candidates,
                other_centerlines=other_centerlines,
                last_valid_points=last_valid_points
            )

            for curr_cam_idx in all_candidates.keys():
                best_candidate = chosen_points_dict[curr_cam_idx]

                if best_candidate is None:
                    correspondences_points[point_idx, curr_cam_idx] = np.array([np.nan, np.nan])
                else:
                    correspondences_points[point_idx, curr_cam_idx] = best_candidate.coords
                    last_valid_points[curr_cam_idx] = best_candidate 

        return correspondences_points
