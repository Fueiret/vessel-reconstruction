import numpy as np
import scipy.linalg as la
from scipy.linalg import solve
from typing import List, Optional, Dict, Any
import pyvista as pv

from .point import Point
from .line import Line
from .camera import Camera
from .vessel_scene import VesselScene
from .vessel_centerline import Vessel2DCenterline, Vessel3DCenterline
from .point_matcher import BasePointMatcher, GreedyMatcher, CrossValidationMatcher
from .correspondence_filter import RANSACFilter
from .vessel_cross_section_builder import VesselCrossSectionBuilder
from .vessel_mesh_reconstructor import VesselMeshReconstructor


# to compute correspondences points at both ends
def _run_matching_worker(matcher_instance, t_start: float, t_end: float) -> np.ndarray:
    return matcher_instance.find_corresponding_points(t_start=t_start, t_end=t_end)


class VesselReconstructionEngine:
    N: int
    scene: VesselScene
    scene_ids: List[Any]
    cameras_list: List[Camera]
    id_to_idx: Dict[Any, int]
    F_tensor: np.ndarray
    point_matcher_type: Optional[str]
    matcher: BasePointMatcher

    def __init__(self, scene: VesselScene, point_matcher_type: Optional[str] = None) -> None:
        self.scene = scene

        self.scene_ids = list(self.scene.get_ids())
        self.N = len(self.scene_ids)
        self.id_to_idx = {cam_id: idx for idx, cam_id in enumerate(self.scene_ids)}

        self.cameras_list = [self.scene.get_camera(cam_id) for cam_id in self.scene_ids]

        self.F_tensor = self._compute_fundamental_tensor()

        if point_matcher_type == "greedy":
            self.matcher = GreedyMatcher(self.scene, self.F_tensor, self.id_to_idx)
        elif point_matcher_type == "cross-validation":
            self.matcher = CrossValidationMatcher(self.scene, self.F_tensor, self.id_to_idx)
        else:
            print("Unknown Point Matcher, using Greedy algorithm")
            self.matcher = GreedyMatcher(self.scene, self.F_tensor, self.id_to_idx)

        self.alpha = 0.2
        # num_segments = 
        # self.cross_section_builder = VesselCrossSectionBuilder(num_segments=num_segments, alpha=alpha)
        self.mesh_reconstructor = VesselMeshReconstructor()

        # TODO: add choose filtering method like as matcher

    def reconstruct(self) -> None:
        # Step 1.0:
        # find mathes points between projections
        correspondences_points = self.find_corresponding_points()

        # Step 1.1:
        # Filtering correspondences points
        # by specific algorithm (int he start using Ransac)
        correspondences_points = self.filter_centerline_points(correspondences_points, filtering_method=None)

        # Step 2:
        # Reconstruction Vessel 3D centerline
        # from corresponded points
        vessel_3d_centerline = self.reconstruct_centerline(correspondences_points)

        # Step 3:
        # Buklding 3d-mesh of the vessel
        vessel_mesh = self.generate_mesh(vessel_3d_centerline)

        return vessel_3d_centerline, vessel_mesh

    def _compute_fundamental_matrix(self, main_camera: Camera, other_camera: Camera) -> np.ndarray:
        e2 = other_camera.project_point(main_camera.center)
        e2_x, e2_y, e2_w = e2[0], e2[1], 1.0

        P1_pseudo_inv, P2 = main_camera.P_pseudo_inv, other_camera.P

        e2_skew_sym_matr = np.array([
            [  0.0,  -e2_w,   e2_y],
            [ e2_w,    0.0,  -e2_x],
            [-e2_y,   e2_x,    0.0]
        ])

        fundamental_matrix = e2_skew_sym_matr @ P2 @ P1_pseudo_inv

        return fundamental_matrix

    def _compute_fundamental_tensor(self) -> np.ndarray:
        F_tensor = np.zeros((self.N, self.N, 3, 3))

        for i in range(self.N):
            for j in range(i + 1, self.N):
                F_ij = self._compute_fundamental_matrix(self.cameras_list[i], self.cameras_list[j])

                F_tensor[i, j] = F_ij
                F_tensor[j, i] = F_ij.T

        return F_tensor

    def find_corresponding_points(self) -> np.ndarray:
        from concurrent.futures import ProcessPoolExecutor

        tasks = [
            (self.matcher, 0.0, 0.5),
            (self.matcher, 1.0, 0.5)
        ]

        with ProcessPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(_run_matching_worker, *task) for task in tasks]

            first_vessel_half = futures[0].result()
            second_vessel_half = futures[1].result()

        corr_points = np.concatenate((first_vessel_half, second_vessel_half[::-1, :, :]), axis=0)

        return corr_points # self.matcher.find_corresponding_points()

    def _triangulate_3d_point(self, curr_points: np.ndarray, cameras_list: List[Camera]) -> Optional[np.ndarray]:
        N = len(cameras_list)
        projection_to_line_operators = list()

        I = np.eye(3)
        A = np.zeros((3, 3))
        b = np.zeros(3)

        valid_cameras_count = 0

        for idx, cam in enumerate(cameras_list):
            pt = curr_points[idx]
            if np.isnan(pt).any(): continue

            c_i, v_i = cameras_list[idx].get_ray_to_point(pt)
            if not (np.isfinite(c_i).all() and np.isfinite(v_i).all()): continue

            v_norm = np.linalg.norm(v_i)
            if v_norm < 1e-7: continue
            v_i = v_i / v_norm

            H_i = I - np.outer(v_i, v_i)

            A += H_i
            b += H_i @ c_i

            valid_cameras_count += 1

        if valid_cameras_count < 2: return None

        try:
            point_3d = solve(A, b)
            return point_3d
        except la.LinAlgError:
            return None

    def filter_centerline_points(self, correspondences: np.ndarray, main_cam_idx: int = 0, filtering_method: Optional[str] = "RANSAC") -> np.ndarray:
        if filtering_method is None:
            print("Not using filter algorithm")
            return correspondences

        if filtering_method == "RANSAC":
            vessel_filter = RANSACFilter(poly_degree=3, max_trials=200)
            return vessel_filter.filter(
                    correspondences=correspondences,
                    main_cam_idx=main_cam_idx,
                    threshold_px=4.0
                )
        else:
            print("Unknown filtering method")
            raise ValueError(f"Unknown filtering method: {filtering_method}")

    def reconstruct_centerline(self, corr_points_list: np.ndarray) -> Vessel3DCenterline:
        vessel_3d_centerpoint = []

        cameras_list = list(self.scene.get_camera(cam_id) for cam_id in self.scene_ids)

        for corr_points in corr_points_list:
            point_3d = self._triangulate_3d_point(corr_points, cameras_list) # change for more projections

            if point_3d is not None:
                vessel_3d_centerpoint.append(point_3d)

        return Vessel3DCenterline(vessel_3d_centerpoint, len(vessel_3d_centerpoint))

    def reconstruct_mesh(self, centerline_3d: Vessel3DCenterline, close_caps: bool = False) -> pv.PolyData:
        cross_section_builder = VesselCrossSectionBuilder(num_segments=32, alpha=self.alpha)
        cross_sections = cross_section_builder.build_cross_sections(centerline_3d, self.scene)

        mesh = self.mesh_reconstructor.create_tube_mesh(cross_sections, close_caps=close_caps)

        return mesh
