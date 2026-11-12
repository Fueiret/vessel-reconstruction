import numpy as np
import numpy.typing as npt

from ...domain.vessel_scene import VesselScene
from ...domain.reconstruction_result import ReconstructionResult
from ...domain.reconstructed_branch import ReconstructedBranch
from ...domain.reconstructed_branch import Centerline3D

from ...geometry.curves import SplineCenterline2D

from .filtering import RANSACFilter
from .triangulation import triangulate_point
from .epipolar import compute_fundamental_tensor
from .point_matcher import GreedyMatcher, CrossValidationMatcher
from .mesh import VesselMeshReconstructor
from .cross_section_builder import VesselCrossSectionBuilder


class GeometricReconstruction:
    method_id: str = "geometric"

    def __init__(
        self,
        point_matcher_type: str | None = "greedy",
        point_filtering_mode: str | None = None,
        build_mesh: bool = False,
        num_segments: int = 32,
        close_caps: bool = True,
        alpha: float = 0.2,
    ):
        if point_matcher_type not in ("greedy", "cross-validation"):
            raise ValueError(
                "point_matcher_type must be 'greedy' or 'cross-validation'"
            )

        if point_filtering_mode not in ("RANSAC", None):
            raise ValueError("point_filtering_mode must be 'RANSAC' or None")

        self.point_filtering_mode = point_filtering_mode
        self.point_matcher_type = point_matcher_type
        self.build_mesh = build_mesh
        self.num_segments = num_segments
        self.close_caps = close_caps
        self.alpha = alpha

    @staticmethod
    def _validate_scene(scene: VesselScene):
        if not isinstance(scene, VesselScene):
            raise TypeError("scene must be VesselScene")

        if scene.get_projections_count() < 2:
            raise ValueError(
                "There is not enough projections in scene, Requires at least 2 projections"
            )

    # def _select_branch_id(self, scene: VesselScene):
    #     return scene.projections[0].vessel_geometry_2d.vessel_branch_2d.branch_id
    def _select_branch_id(self, scene: VesselScene) -> str:
        branch_ids = []

        for projection in scene.projections:
            branches = projection.vessel_geometry_2d.branches

            if len(branches) != 1:
                raise ValueError(
                    "Single-branch reconstruction requires "
                    "exactly one branch per projection"
                )

            branch_ids.append(branches[0].branch_id)

        if len(set(branch_ids)) != 1:
            raise ValueError("Branch IDs must match across projections")

        return branch_ids[0]

    def find_corresponding_points(self, scene: VesselScene, branch_id: str):
        cameras = tuple(projection.camera for projection in scene.projections)

        centerlines = tuple(
            SplineCenterline2D(projection.vessel_geometry_2d.get_branch(branch_id))
            for projection in scene.projections
        )

        F_tensor = compute_fundamental_tensor(cameras)

        if self.point_matcher_type == "greedy":
            matcher = GreedyMatcher(centerlines, F_tensor)
        elif self.point_matcher_type == "cross-validation":
            matcher = CrossValidationMatcher(centerlines, F_tensor)

        return matcher.find_corresponding_points()

    def filter_centerline_points(self, corr_points, scene: VesselScene):
        if self.point_filtering_mode is None:
            return corr_points

        return RANSACFilter(poly_degree=3, max_trials=200).filter(
            correspondences=corr_points, main_cam_idx=0, threshold_px=4.0
        )

    def reconstruct_centerline(self, corr_points, scene: VesselScene) -> Centerline3D:
        cameras = tuple(projection.camera for projection in scene.projections)

        points = []

        for matched_pixels in corr_points:
            point_3d = triangulate_point(matched_pixels, cameras)

            if point_3d is not None:
                points.append(point_3d)

        if len(points) < 2:
            raise ValueError("Not enough trianhulated points to create Centerline3D")

        return Centerline3D(points=np.asarray(points))

    def reconstruct(self, scene: VesselScene) -> ReconstructionResult:
        self._validate_scene(scene)

        selected_branch_id = self._select_branch_id(scene)

        correspondences = self.find_corresponding_points(scene, selected_branch_id)

        correspondences = self.filter_centerline_points(correspondences, scene)

        centerline_3d = self.reconstruct_centerline(correspondences, scene)

        mesh = None
        cross_sections = None

        if self.build_mesh:
            builder = VesselCrossSectionBuilder(
                num_segments=self.num_segments, alpha=self.alpha
            )
            cross_sections = builder.build_cross_sections(
                centerline_3d, scene, selected_branch_id
            )
            mesh = VesselMeshReconstructor.create_tube_mesh(
                cross_sections, close_caps=self.close_caps
            )

        branch = ReconstructedBranch(
            branch_id=selected_branch_id,
            centerline=centerline_3d,
            cross_sections=cross_sections,
            mesh=mesh,
        )

        result = ReconstructionResult(
            scene_id=scene.scene_id, method_id=self.method_id, geometry=branch
        )

        return result
