import numpy as np

from ...domain.vessel_scene import VesselScene
from ...domain.reconstruction_result import ReconstructionResult
from ...domain.reconstructed_branch import ReconstructedBranch
from ...domain.centerline_3d import Centerline3D

from .snake_3d import Snake3D
from .optimizer import LBFGSBSnakeOptimizer
from .snake_energy import SnakeEnergy
from .correspondences import SnakeCorrespondences

from .snake_initializer import SnakeInitializer


class SnakeReconstruction:
    method_id = "snake"

    def __init__(
        self,
    ): ...

    def _prepare_input_data(
        self, scene: VesselScene, correspondences: SnakeCorrespondences
    ):
        # def _validate_input_data(scene: VesselScene, correspondences: SnakeCorrespondences):
        if not isinstance(scene, VesselScene):
            raise TypeError("scene must be VesselScene")

        if scene.get_projections_count() < 2:
            raise ValueError(
                "There is not enough projections in scene, Requires at least 2 projections"
            )

        if not isinstance(correspondences, SnakeCorrespondences):
            raise TypeError("correspondences must be SnakeCorrespondences")

        # Added validation: detect ambiguous scene IDs and missing observations.
        scene_ids = [p.projection_id for p in scene.projections]
        if len(set(scene_ids)) != len(scene_ids):
            raise ValueError("VesselScene contains duplicate projection IDs")

        requested_projection_ids = set(correspondences.points_by_projection)
        if len(requested_projection_ids) < 2:
            raise ValueError("At least two selected projections are required")

        # TODO: make function to select avalible projections
        # selected_projections = self._get_avaliable_projections(scene, correspondences)
        selected_projections = tuple(
            projection
            for projection in scene.projections
            if projection.projection_id in requested_projection_ids
        )

        selected_ids = set(
            projection.projection_id for projection in selected_projections
        )

        missing_ids = requested_projection_ids - selected_ids

        if missing_ids:
            raise ValueError(f"founded unknown projections IDs: {sorted(missing_ids)}")

        if len(selected_projections) < 2:
            raise ValueError("At least two selected projections are required")

        # Validate only the selected projections; other branches may be absent.
        for projection in selected_projections:
            branch = projection.vessel_geometry_2d.get_branch(correspondences.branch_id)

            if branch is None:
                raise ValueError(
                    f"Branch {correspondences.branch_id!r} is missing "
                    f"on projection {projection.projection_id!r}"
                )

        return selected_projections

    # def _get_avaliable_projections(self, scene: VesselScene, correspondences: SnakeCorrespondences):

    def reconstruct(
        self, scene: VesselScene, correspondences: SnakeCorrespondences
    ) -> ReconstructionResult:
        # self._validate_input_data(scene, correspondences)
        selected_projections = self._prepare_input_data(scene, correspondences)

        branch_id = correspondences.branch_id

        initializer = SnakeInitializer(num_snaxels=100)
        initial_snake = initializer.initialize(
            scene, correspondences, selected_projections
        )

        energy = SnakeEnergy(
            scene=scene,
            branch_id=branch_id,
            selected_projections=selected_projections,
        )
        optimizer = LBFGSBSnakeOptimizer(
            maxfun=50000,
            ftol=1e-6,
            gtol=1e-7,
            eps=1e-7,
            maxls=30,
        )

        optimization_result = optimizer.minimize(initial_snake, energy, maxiter=300)

        # Added validation: never wrap a non-finite optimized curve as valid.
        if optimization_result is None or not callable(
            getattr(optimization_result, "points", None)
        ):
            raise TypeError("Optimizer must return a result with points()")

        optimized_poins = optimization_result.points()

        if (
            optimized_poins.ndim != 2
            or optimized_poins.shape[1] != 3
            or len(optimized_poins) < 3
            or not np.all(np.isfinite(optimized_poins))
        ):
            raise ValueError("Optimizer returned an invalid (N, 3) centerline")

        reconstructed_branch = ReconstructedBranch(
            branch_id=branch_id,
            centerline=Centerline3D(points=optimized_poins),
            cross_sections=None,
            # VesselMesh=None,
        )

        result = ReconstructionResult(
            scene_id=scene.scene_id,
            method_id=self.method_id,
            geometry=reconstructed_branch,
        )

        return result

    # TODO: передвинуть этот костыльный метод внутрь ноутбука для проверки алкоритма
    # # ДАлее скорее всего эти соответсвия точкек надо передавать извне в метод reconstruct
    # def _set_corr_points(
    #     self, scene: VesselScene, branch_id: str
    # ) -> SnakeCorrespondences:
    #
    #     points_by_projection = {
    #         projection.projection_id: np.array(
    #             [
    #                 projection.vessel_geometry_2d.get_branch(branch_id).centerline[0],
    #                 projection.vessel_geometry_2d.get_branch(branch_id).centerline[20],
    #                 projection.vessel_geometry_2d.get_branch(branch_id).centerline[40],
    #                 projection.vessel_geometry_2d.get_branch(branch_id).centerline[60],
    #                 projection.vessel_geometry_2d.get_branch(branch_id).centerline[80],
    #                 projection.vessel_geometry_2d.get_branch(branch_id).centerline[-1],
    #             ]
    #         )
    #         for projection in scene.projections
    #     }
    #
    #     correspondences = SnakeCorrespondences(
    #         branch_id=branch_id,
    #         points_by_projection=points_by_projection,
    #     )
    #
    #     return correspondences
