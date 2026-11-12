import numpy as np
from abc import ABC, abstractmethod
from ...geometry.curves import CurvePoint2D, Line2D, SplineCenterline2D


class BasePointMatcher(ABC):
    F_tensor: np.ndarray
    scene_ids: list

    def __init__(
        self, centerlines: tuple[SplineCenterline2D, ...], F_tensor: np.ndarray
    ):
        self.centerlines = centerlines
        self.F_tensor = F_tensor
        self.num_cameras = len(centerlines)

        if self.num_cameras < 2:
            raise ValueError("Too few cameras, there should be >= 2")

    @abstractmethod
    def find_corresponding_points(
        self, t_start: float = 0.0, t_end: float = 1.0
    ) -> np.ndarray: ...

    def _find_matching_points_condidats(
        self, main_point: CurvePoint2D, F: np.ndarray, centerline: SplineCenterline2D
    ) -> list[CurvePoint2D] | None:
        epipolar_line = Line2D.find_from_epipolar_geometry(F, main_point)
        intersection_points = centerline.find_intersection_points(epipolar_line)

        return intersection_points


class GreedyMatcher(BasePointMatcher):
    def _choose_best_candidate(
        self,
        candidates: list[CurvePoint2D],
        last_valid_candidate: CurvePoint2D | None,
        t_start: float = 0.0,
        t_end: float = 1.0,
    ) -> CurvePoint2D | None:
        EPS = 1e-6
        best_candidate = None

        if last_valid_candidate is None:
            return min(candidates, key=lambda cand_point: cand_point.t)

        last_t = last_valid_candidate.t

        if t_end > t_start:
            forward_candidates = [cand for cand in candidates if cand.t > last_t + EPS]
        else:
            forward_candidates = [cand for cand in candidates if cand.t < last_t - EPS]

        if forward_candidates:
            best_candidate = min(
                forward_candidates, key=lambda cand_point: cand_point.t
            )
        else:
            best_candidate = min(
                candidates,
                key=lambda cand: np.linalg.norm(
                    np.array(cand.coords) - np.array(last_valid_candidate.coords)
                ),
            )

        return best_candidate

    def find_corresponding_points(self) -> np.ndarray:
        main_cam_idx = 0
        main_projection_points = self.centerlines[main_cam_idx]

        num_points = len(main_projection_points.points)

        correspondences_points = np.zeros((num_points, self.num_cameras, 2))

        remaining_cam_indices = range(1, self.num_cameras)

        last_valid_points = {idx: None for idx in remaining_cam_indices}

        main_t_steps = np.linspace(0.0, 1.0, num_points)

        for point_idx, main_t_point in enumerate(main_t_steps):
            main_point = main_projection_points.calculate_at_t(main_t_point)
            correspondences_points[point_idx, main_cam_idx] = main_point.coords

            for idx in remaining_cam_indices:
                F = self.F_tensor[0, idx]
                centerline = self.centerlines[idx]
                candidates = self._find_matching_points_condidats(
                    main_point, F, centerline
                )
                # for test
                if point_idx == 78:
                    print(f"\nCamera {idx}, point {point_idx}")
                    print("Main point:", main_point.coords)

                    if candidates is None:
                        print("Candidates: NONE")
                    else:
                        print("Number of candidates:", len(candidates))
                        print("Candidate t:", [p.t for p in candidates])
                        print(
                            "Previous t:",
                            (
                                last_valid_points[idx].t
                                if last_valid_points[idx] is not None
                                else None
                            ),
                        )
                # end test

                if candidates is None:
                    correspondences_points[point_idx, idx] = np.array([np.nan, np.nan])
                    continue

                best_candidate = self._choose_best_candidate(
                    candidates,
                    last_valid_points[idx],
                    t_start=0.0,
                    t_end=1.0,
                )

                if best_candidate is None:
                    correspondences_points[point_idx, idx] = np.array([np.nan, np.nan])
                else:
                    correspondences_points[point_idx, idx] = best_candidate.coords
                    last_valid_points[idx] = best_candidate

        return correspondences_points


class CrossValidationMatcher(BasePointMatcher):
    EPS = 3.0
    EPS_T = 0.01

    def _choose_best_candidates(
        self,
        main_cam_idx: int,
        main_point: CurvePoint2D,
        all_candidates: dict[int, list[CurvePoint2D]],
        other_centerlines: dict[int, SplineCenterline2D],
        last_valid_points: dict[int, CurvePoint2D | None],
        t_start: float = 0.0,
        t_end: float = 1.0,
    ) -> dict[int, CurvePoint2D | None]:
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
                best_cond_points[curr_cam_idx] = self._get_initial_point(
                    candidates, FORWARD
                )

                continue

            last_t = last_valid_candidate.t
            max_dist = float("inf")
            best_candidate = None

            # перебираем кандидатов
            for candidate_point in candidates:
                if candidate_point.t is None:
                    continue

                # Filtering point by t window, to choose not a realy far point
                if abs(candidate_point.t - last_t) > 0.1:
                    continue

                # Проецируем кандидатов на main плоскость
                F_back = self.F_tensor[curr_cam_idx, main_cam_idx]
                epipolar_line_back = Line2D.find_from_epipolar_geometry(
                    F_back, candidate_point
                )

                intersection_points = other_centerlines[
                    main_cam_idx
                ].find_intersection_points(epipolar_line_back)

                if intersection_points is None or len(intersection_points) == 0:
                    continue

                # Если далеко - нам такое не нужно (хотя я вообще не уверен, что это когда-то сработает)
                main_dist = min(
                    np.linalg.norm(main_point.coords - p.coords)
                    for p in intersection_points
                )
                if main_dist > self.EPS:
                    continue

                total_score = self._evaluate_candidate_score(
                    curr_cam_idx=curr_cam_idx,
                    candidate_point=candidate_point,
                    main_dist=main_dist,
                    last_valid_points=last_valid_points,
                    other_centerlines=other_centerlines,
                    last_t=last_t,
                    FORWARD=FORWARD,
                )

                # Выбор глобального минимума на камере по total_score
                if total_score < max_dist:
                    best_candidate = candidate_point
                    max_dist = total_score

            # Если что-то пошло по пенсне
            # TODO: separate this to function _fallback()
            if best_candidate is None and last_t is not None:
                best_candidate = self._get_fallback_point(candidates, last_t, FORWARD)

            best_cond_points[curr_cam_idx] = best_candidate

        return best_cond_points

    def _get_initial_point(self, candidates: list[CurvePoint2D], FORWARD: bool = True):
        if FORWARD:
            return min(
                candidates,
                key=lambda cand_point: (
                    cand_point.t if cand_point.t is not None else 0.0
                ),
            )
        return max(
            candidates,
            key=lambda cand_point: cand_point.t if cand_point.t is not None else 1.0,
        )

    def _evaluate_candidate_score(
        self,
        curr_cam_idx: int,
        candidate_point: CurvePoint2D,
        main_dist: float,
        last_valid_points: dict[int, CurvePoint2D | None],
        other_centerlines: dict[int, SplineCenterline2D],
        last_t: float,
        FORWARD: bool,
    ) -> float:
        cross_heometry_err = 0.0
        valid_cross_cameras = 0

        for other_cam_idx, valid_point in last_valid_points.items():
            if other_cam_idx == curr_cam_idx or valid_point is None:
                continue

            # Проецируем нашу точку на другие и смотрим расстояние до эпиполярных линий
            F_cross = self.F_tensor[curr_cam_idx, other_cam_idx]
            cross_epipolar_line = Line2D.find_from_epipolar_geometry(
                F_cross, candidate_point
            )
            cross_intersect_points = other_centerlines[
                other_cam_idx
            ].find_intersection_points(cross_epipolar_line)

            if cross_intersect_points is None or len(cross_intersect_points) == 0:
                continue

            cross_dist = min(
                np.linalg.norm(valid_point.coords - p.coords)
                for p in cross_intersect_points
            )
            cross_heometry_err += cross_dist
            valid_cross_cameras += 1

        average_cross_err = (
            (cross_heometry_err / valid_cross_cameras)
            if valid_cross_cameras > 0
            else 0.0
        )

        # Расчет штрафа за шаг по параметру t
        delta_t = (
            (candidate_point.t - last_t) if FORWARD else (last_t - candidate_point.t)
        )

        if delta_t < 1e-4:
            penalty = abs(delta_t) * 2000.0
        else:
            penalty = max(0.0, delta_t - self.EPS_T) * 150.0

        return main_dist + average_cross_err + penalty

    def _get_fallback_point(
        self, candidates: list[CurvePoint2D], last_t: float, FORWARD: bool = True
    ):
        best_candidate = None

        if FORWARD:
            local_forward = [
                c
                for c in candidates
                if c.t is not None and last_t - 1e-4 <= c.t <= last_t + 0.1
            ]
        else:
            local_forward = [
                c
                for c in candidates
                if c.t is not None and last_t - 0.1 <= c.t <= last_t + 1e-4
            ]

        if local_forward:
            if FORWARD:
                best_candidate = min(local_forward, key=lambda c: c.t)
            else:
                best_candidate = max(local_forward, key=lambda c: c.t)

        return best_candidate

    def find_corresponding_points(
        self, t_start: float = 0.0, t_end: float = 1.0
    ) -> np.ndarray:
        main_cam_idx = 0

        main_projection_points = self.centerlines[main_cam_idx]

        num_points = len(main_projection_points.points)
        num_cameras = self.num_cameras

        corr_points = np.zeros((num_points, num_cameras, 2))

        remaining = range(1, self.num_cameras)

        last_valid_points = {idx: None for idx in remaining}
        other_centerlines = {idx: line for idx, line in enumerate(self.centerlines)}

        main_t_steps = np.linspace(0.0, 1.0, num_points)

        for point_idx, main_t_point in enumerate(main_t_steps):
            main_point = main_projection_points.calculate_at_t(main_t_point)
            corr_points[point_idx, main_cam_idx] = main_point.coords

            all_candidates = dict()

            for idx in remaining:
                F = self.F_tensor[main_cam_idx, idx]
                centerline = other_centerlines[idx]
                condidate_points = self._find_matching_points_condidats(
                    main_point, F, centerline
                )
                all_candidates[idx] = (
                    condidate_points if condidate_points is not None else []
                )

            chosen_points_dict = self._choose_best_candidates(
                main_cam_idx=main_cam_idx,
                main_point=main_point,
                all_candidates=all_candidates,
                other_centerlines=other_centerlines,
                last_valid_points=last_valid_points,
                t_start=t_start,
                t_end=t_end,
            )

            for idx in all_candidates:
                best_candidate = chosen_points_dict[idx]

                if best_candidate is None:
                    corr_points[point_idx, idx] = np.array([np.nan, np.nan])
                else:
                    corr_points[point_idx, idx] = best_candidate.coords
                    last_valid_points[idx] = best_candidate

        return corr_points
