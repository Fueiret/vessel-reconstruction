import numpy as np

from ...camera.camera import Camera
from ...domain.centerline_3d import Centerline3D
from ...domain.reconstructed_branch import ReconstructedBranch
from ...domain.reconstruction_result import (
    ReconstructionResult,
    ReconstructedVesselTree,
)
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

        self._validate_parameters()

    def _validate_parameters(self) -> None:
        """
        Проверяет параметры реконструктора и наличие метода minimize() у оптимизатора.
        """
        if not callable(getattr(self.optimizer, "minimize", None)):
            raise TypeError("optimizer must implement minimize()")

        if not np.isfinite(self.beta) or self.beta < 0:
            raise ValueError("beta must be finite and non-negative")

        if not np.isfinite(self.min_depth) or self.min_depth <= 0:
            raise ValueError("min_depth must be finite and positive")

        if (
            isinstance(self.num_depth_labels, (bool, np.bool_))
            or not isinstance(self.num_depth_labels, (int, np.integer))
            or self.num_depth_labels < 2
        ):
            raise ValueError("num_depth_labels must be an integer >= 2")

        if not np.isfinite(self.dz) or self.dz <= 0:
            raise ValueError("dz must be finite and positive")

        if not np.isfinite(self.max_reprojection_error_px) or (
            self.max_reprojection_error_px <= 0
        ):
            raise ValueError("max_reprojection_error_px must be finite and positive")

        if not np.isfinite(self.smoothness_cap_labels) or (
            self.smoothness_cap_labels < 0
        ):
            raise ValueError("smoothness_cap_labels must be finite and non-negative")

    def reconstruct(self, scene: VesselScene) -> ReconstructionResult:
        """
        Полный конвейер восстановления центролинии.

        Args:
            scene: сцена с минимум двумя проекциями.

        Returns:
            ReconstructionResult (без сечений и 3D-мeша)

        Notes:
            Если одну из ветвей восстановить невозможно, реконструкция прерывается.
            Топология дерева не восстанавливается.
        """
        self._validate_scene(scene)

        branch_ids = scene.get_branch_ids()

        reconstructed_branches = tuple(
            self.reconstruct_branch(scene, branch_id) for branch_id in branch_ids
        )

        result = ReconstructionResult(
            scene_id=scene.scene_id,
            method_id=self.method_id,
            geometry=ReconstructedVesselTree(
                branches=reconstructed_branches,
                topology=None,
            ),
        )

        return result

    def reconstruct_branch(
        self,
        scene: VesselScene,
        branch_id: str,
        *,
        reference_projection_id: str | None = None,
    ) -> ReconstructedBranch:
        """
        Полный конвейер восстановления центролинии заданной ветви.

        Args:
            scene: сцена с минимум двумя проекциями.
            branch_id: ID восстанавливаемой ветви.
            reference_projection_id: ID опорной проекции или None.
                Если None, используется значение из конструктора.
                Если оно также None, выбирается первая доступная проекция ветви.

        Returns:
            ReconstructionResult (без сечений и 3D-мeша)
        """
        self._validate_scene(scene)

        branch_scene = scene.create_branch_scene(branch_id)
        self._validate_scene(branch_scene)

        # Validate reference_projection_id
        if reference_projection_id is not None and (
            not isinstance(reference_projection_id, str)
            or not reference_projection_id.strip()
        ):
            raise ValueError(
                "reference_projection_id must be a non-empty string or None"
            )

        # select reference image and image
        reference_image = self._select_reference_image(
            branch_scene, reference_projection_id
        )
        branch = reference_image.vessel_geometry_2d.get_branch(branch_id)

        if branch is None:
            raise ValueError(f"Branch {branch_id!r} is missing on reference projection")

        # get points from selected reference image
        reference_points = branch.centerline

        candidates_3d = self._build_depth_candidates(
            reference_points, reference_image.camera
        )

        # define the energy function
        edges, edge_caps = self._build_neighborhood(reference_points)

        unary_costs = self._build_unary_costs(
            branch_scene, reference_image, candidates_3d, branch_id=branch_id
        )

        # optimize energy
        energy = DiscreteEnergy(
            unary_costs=unary_costs,
            edges=edges,
            edge_caps=edge_caps,
            beta=self.beta,
        )

        optimized_depth_labels = self.optimizer.minimize(energy)

        centerline_3d = self._centerline_from_labels(
            candidates_3d, optimized_depth_labels
        )

        reconstructed_branch = ReconstructedBranch(
            branch_id=branch_id,
            centerline=Centerline3D(points=centerline_3d, t_values=branch.t_values),
        )

        return reconstructed_branch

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
        # Select specified image if it is set explicitly, otherwise the first one.
        if reference_projection_id is None:
            return scene.projections[0]

        for projection in scene.projections:
            if projection.projection_id == reference_projection_id:
                return projection

        raise ValueError(
            f"Projection with projection_id = {reference_projection_id} is not found"
        )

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
        *,
        branch_id: str | None = None,
    ) -> np.ndarray:
        """
        Вычисляет стоимости кандидатов по другим проекциям.
        Args:
            scene: входная сцена
            reference_image: исключаемая опорная проекция
            candidates_3d: (N,L,3).
            branch_id: ID ветви. Если None, учитываются все центролинии.
                Проекции без указанной ветви не учитываются.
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

        used_projections = 0

        for projection in other_projections:
            if branch_id is None:
                centerline_points = np.concatenate(
                    [
                        branch.centerline
                        for branch in projection.vessel_geometry_2d.branches
                    ],
                    axis=0,
                )
            else:
                branch = projection.vessel_geometry_2d.get_branch(branch_id)

                if branch is None:
                    continue

                centerline_points = branch.centerline

            used_projections += 1
            camera = projection.camera

            for point_idx in range(n_points):
                for label_idx in range(n_labels):
                    candidate_3d = candidates_3d[point_idx, label_idx]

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

        if used_projections == 0:
            raise ValueError("No additional observations for unary costs")

        unary_costs /= used_projections

        return unary_costs
