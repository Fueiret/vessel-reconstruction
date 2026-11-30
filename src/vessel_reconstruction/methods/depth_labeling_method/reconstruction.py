import numpy as np

from ...camera.camera import Camera
from ...domain.centerline_3d import Centerline3D
from ...domain.reconstructed_branch import ReconstructedBranch
from ...domain.reconstruction_result import ReconstructionResult
from ...domain.vessel_branch_2d import VesselBranch2D
from ...domain.vessel_projection import VesselProjection
from ...domain.vessel_scene import VesselScene
from .discrete_energy import DiscreteEnergy


class DepthLabelingReconstructor:
    """
    Реализация алгоритма восстановление одной центролинии путем выбора дискретной глубины для каждого пикселя опорной проекции.

    Attributes:
        optimizer: объект с minimize(DiscreteEnergy)
        reference_projection_id: ID опорной камеры или None
        method_id: "depth_labeling"
        beta: вес сглаживания
        min_depth: начальная осевая глубина, мм
        num_depth_labels: количество меток L
        dz: шаг глубины в мм
        max_reprojection_error_px: предел штрафа репроекции в пикселях
        smoothness_cap_labels: предел разности меток на ребре
    """

    def __init__(
        self,
        optimizer,
        # reference_projection_id: str | None = None,
        *,
        beta: float = 1.0,
        min_depth: float = 100.0,
        num_depth_labels: int = 64,
        dz: float = 12.8,
        max_reprojection_error_px: float = 20.0,
        smoothness_cap_labels: float = 50.0,
    ):
        self.optimizer = optimizer
        # self.reference_projection_id = reference_projection_id
        self.method_id = "depth_labeling"

        self.beta = beta

        self.min_depth = min_depth
        self.num_depth_labels = num_depth_labels
        self.dz = dz

        self.max_reprojection_error_px = max_reprojection_error_px
        self.smoothness_cap_labels = smoothness_cap_labels

    def reconstruct(
        self,
        scene: VesselScene,
        reference_projection_id: str | None,
        reference_branch_id: str | None,
    ):
        """
        Полный конвейер восстановления центролинии.

        Args:
            scene: сцена с минимум двумя проекциями.

        Returns:
            ReconstructionResult (без сечений и 3D-мeша)
        """
        self._validate_scene(scene)

        # select reference image and image
        reference_image = self._select_reference_image(scene, reference_projection_id)
        reference_branch = self._select_reference_branch(
            reference_image, reference_branch_id
        )

        # get points from selected reference image
        reference_points = self._get_points(reference_branch)

        candidates_3d = self._build_depth_candidates(
            reference_points, reference_image.camera
        )

        # define the energy function
        edges, edge_caps = self._build_neighborhood(reference_points)

        unary_costs = self._build_unary_costs(scene, reference_image, candidates_3d)

        energy = DiscreteEnergy(
            unary_costs=unary_costs,
            edges=edges,
            edge_caps=edge_caps,
            beta=self.beta,
        )

        # optimize energy
        optimized_depth_labels = self.optimizer.minimize(energy)

        centerline_3d = self._centerline_from_labels(
            candidates_3d, optimized_depth_labels
        )

        reconstructed_branch = ReconstructedBranch(
            branch_id=reference_branch.branch_id,
            centerline=Centerline3D(
                points=centerline_3d, t_values=reference_branch.t_values
            ),
        )

        return ReconstructionResult(
            scene_id=scene.scene_id,
            method_id=self.method_id,
            geometry=reconstructed_branch,
        )

    def _validate_scene(self, scene: VesselScene):
        if not isinstance(scene, VesselScene):
            raise TypeError("scene must be VesselScene")

        if scene.get_projections_count() < 2:
            raise ValueError(
                "There is not enough projections in scene, Requires at least 2 projections"
            )

    def _select_reference_image(
        self, scene: VesselScene, reference_projection_id: str | None
    ) -> VesselProjection:
        """
        Выбирает опорную проекцию по ID или первую.
        TODO: Сделать выбор опорной проекции более осмысленным.
        Args:
            scene: входная сцена.
        Returns:
            VesselProjection.
        """
        # select sprcified image, if its set explicitly
        # set first image otherwise
        if reference_projection_id is None:
            return scene.projections[0]

        for projection in scene.projections:
            if projection.projection_id == reference_projection_id:
                return projection

        raise ValueError(
            f"Projection with projection_id = {reference_projection_id} is not found"
        )

    def _select_reference_branch(
        self, image: VesselProjection, reference_branch_id: str | None
    ) -> VesselBranch2D:
        """
        Выбрать первую ветвь опорного изображения.
        Args:
            image: опорная проекция.
        Returns:
            VesselBranch2D.
        """
        # select sprcified image, if its set explicitly
        # set first image otherwise
        if reference_branch_id is None:
            return image.vessel_geometry_2d.branches[0]

        for branch in image.vessel_geometry_2d.branches:
            if branch.branch_id == reference_branch_id:
                return branch

        raise ValueError(f"Branch with branch_id = {reference_branch_id} is not found")

    def _get_points(self, branch: VesselBranch2D) -> np.ndarray:
        """
        Возвращает наблюдаемые точки опорной ветви.
        Args:
            branch: выбранная ветвь
        Returns:
            Массив пикселей (N,2)
        """
        return branch.centerline

    def _build_depth_candidates(self, points: np.ndarray, camera: Camera) -> np.ndarray:
        """
        Строит всех возможных кандидатов в глобальной системе координат для всех возможных точек и меток.
        Args:
            points: пиксели центролинии (N,2)
            camera: опорная Camera
        Returns:
            Массив (N,L,3)
        """
        n_points = len(points)
        n_labels = self.num_depth_labels

        candidates = np.zeros((n_points, n_labels, 3), dtype=np.float64)

        for point_idx, point in enumerate(points):
            for depth_label in range(n_labels):
                depth_in_mm = self.min_depth + depth_label * self.dz

                backproject_point = camera.backproject_point_at_depth(
                    point, depth_in_mm
                )

                candidates[point_idx, depth_label] = backproject_point

        return candidates

    def _centerline_from_labels(self, candidates, depth_labels) -> np.ndarray:
        """
        Выбирает точки из кандидатов по выбранным глубинам опорных пикселей из depth_labels.
        Таким образом возвращает координаты точек кривой в 3D.
        Args:
            candidates: (N,L,3)
            depth_labels: целые индексы (N,), ожидается [0,L)
        Returns:
            Массив (N,3)
        """
        return candidates[np.arange(len(depth_labels)), depth_labels]

    def _build_neighborhood(self, points):
        """
        Строит цепочку соседних точек центролинии.
        Args:
            points: последовательность N опорных точек.
        Returns:
            neighbors (N-1,2) и neighbors_caps (N-1,).
        """
        n_points = len(points)

        neighbors = np.column_stack(
            (
                np.arange(0, n_points - 1),
                np.arange(1, n_points),
            )
        )

        neighbors_caps = np.full(
            len(neighbors), self.smoothness_cap_labels, dtype=np.float64
        )

        return neighbors, neighbors_caps

    def _build_unary_costs(
        self,
        scene: VesselScene,
        reference_image: VesselProjection,
        candidates_3d: np.ndarray,
    ) -> np.ndarray:
        """
        Вычисляет стоимости кандидатов по другим проекциям.
        Args:
            scene: входная сцена
            reference_image: исключаемая опорная проекция
            candidates_3d: (N,L,3).
        Returns:
            Матрица (N,L) средних ограниченных расстояний в пикселях.
        """
        # TODO: separate to functions project_condidates and distance_to_centerline
        n_points, n_labels, _ = candidates_3d.shape

        unary_costs = np.zeros(
            (n_points, n_labels),
            dtype=np.float64,
        )

        other_projections = [
            projection
            for projection in scene.projections
            if projection.projection_id != reference_image.projection_id
        ]

        for projection in other_projections:
            centerline_points = np.concatenate(
                [
                    branch.centerline
                    for branch in projection.vessel_geometry_2d.branches
                ],
                axis=0,
            )

            for point_idx in range(n_points):
                for label_idx in range(n_labels):
                    candidate_3d = candidates_3d[point_idx, label_idx]

                    camera = projection.camera

                    depth_camera = (camera.R @ candidate_3d + camera.t)[2]

                    if depth_camera <= 1e-10:
                        unary_costs[point_idx, label_idx] += (
                            self.max_reprojection_error_px
                        )
                        continue

                    projected_point = camera.project(candidate_3d)

                    distances = np.linalg.norm(
                        centerline_points - projected_point,
                        axis=1,
                    )

                    distance_px = np.min(distances)

                    unary_costs[point_idx, label_idx] += min(
                        distance_px,
                        self.max_reprojection_error_px,
                    )

        unary_costs /= len(other_projections)

        return unary_costs


# from scipy.spatial import cKDTree
#
#
# def _build_unary_costs(
#     self,
#     scene: VesselScene,
#     reference_image: VesselProjection,
#     candidates_3d: np.ndarray,
# ) -> np.ndarray:
#     n_points, n_labels, _ = candidates_3d.shape
#
#     unary_costs = np.zeros(
#         (n_points, n_labels),
#         dtype=np.float64,
#     )
#
#     other_projections = [
#         projection
#         for projection in scene.projections
#         if projection.projection_id != reference_image.projection_id
#     ]
#
#     candidates_flat = candidates_3d.reshape(-1, 3)
#
#     for projection in other_projections:
#         centerline_points = np.concatenate(
#             [
#                 branch.centerline
#                 for branch in projection.vessel_geometry_2d.branches
#             ],
#             axis=0,
#         )
#
#         centerline_tree = cKDTree(centerline_points)
#
#         projected_points = np.array([
#             projection.camera.project(point)
#             for point in candidates_flat
#         ])
#
#         distances_px, _ = centerline_tree.query(
#             projected_points
#         )
#
#         capped_distances = np.minimum(
#             distances_px,
#             self.max_reprojection_error_px,
#         )
#
#         unary_costs += capped_distances.reshape(
#             n_points, n_labels
#         )
#
#     return unary_costs / len(other_projections)
