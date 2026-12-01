import warnings

import numpy as np

from ...domain.centerline_3d import Centerline3D
from ...domain.reconstructed_branch import ReconstructedBranch
from ...domain.reconstruction_result import (
    ReconstructionResult,
    ReconstructedVesselTree,
)
from ...domain.vessel_projection import VesselProjection
from ...domain.vessel_scene import VesselScene
from .correspondences import SnakeCorrespondences
from .optimizer import LBFGSBSnakeOptimizer
from .snake_energy import SnakeEnergy
from .snake_initializer import SnakeInitializer


class SnakeReconstruction:
    """
    Конвейер независимого восстановления центролиний (3D-snake) по опорным соответствиям.

    Attributes:
        method_id: snake.
        alpha: вес равномерности длин сегментов.
        beta: вес гладкости кривой.
        gamma: вес ошибки репроекции.
        num_snaxels: число точек активной кривой.
        maxfun: лимит вычислений энергии.
        ftol: допуск относительного изменения энергии.
        gtol: допуск нормы проецированного градиента.
        eps: шаг численного дифференцирования.
        maxls: максимум шагов линейного поиска на итерацию.
        maxiter: максимум итераций оптимизатора.
    """

    method_id = "snake"

    def __init__(
        self,
        alpha: float = 0.1,
        beta: float = 0.1,
        gamma: float = 1.0,
        num_snaxels: int = 100,
        maxfun: int = 50_000,
        ftol: float = 1e-6,
        gtol: float = 1e-7,
        eps: float = 1e-7,
        maxls: int = 30,
        maxiter: int = 300,
    ):
        self.alpha, self.beta, self.gamma = alpha, beta, gamma

        self.num_snaxels = num_snaxels
        self.maxfun = maxfun
        self.ftol = ftol
        self.gtol = gtol
        self.eps = eps
        self.maxls = maxls
        self.maxiter = maxiter

    def _prepare_input_data(
        self, scene: VesselScene, correspondences: SnakeCorrespondences
    ) -> tuple[VesselProjection, ...]:
        """
        Проверяет сцену и выбирает проекции, для которых есть соответствия.

        Args:
            scene: входная сцена
            correspondences: опорные точки по ID камер

        Returns:
            Кортеж выбранных VesselProjection в порядке сцены
        """
        if not isinstance(scene, VesselScene):
            raise TypeError("scene must be VesselScene")

        if scene.get_projections_count() < 2:
            raise ValueError(
                "Scene must contain at least two projections"
            )

        if not isinstance(correspondences, SnakeCorrespondences):
            raise TypeError("correspondences must be SnakeCorrespondences")

        scene_ids = [p.projection_id for p in scene.projections]
        if len(set(scene_ids)) != len(scene_ids):
            raise ValueError("VesselScene contains duplicate projection IDs")

        requested_projection_ids = set(correspondences.points_by_projection)
        if len(requested_projection_ids) < 2:
            raise ValueError("At least two selected projections are required")

        selected_projections = tuple(
            projection
            for projection in scene.projections
            if projection.projection_id in requested_projection_ids
        )

        selected_ids = {projection.projection_id for projection in selected_projections}

        missing_ids = requested_projection_ids - selected_ids

        if missing_ids:
            raise ValueError(f"Unknown projection IDs: {sorted(missing_ids)}")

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

    def _validate_scene(self, scene: VesselScene):
        """
        Проверяет тип сцены и наличие минимум двух проекций.
        """
        if not isinstance(scene, VesselScene):
            raise TypeError("scene must be VesselScene")

        if scene.get_projections_count() < 2:
            raise ValueError(
                "Scene must contain at least two projections"
            )

    def _validate_correspondences(
        self,
        branch_ids: tuple[str, ...],
        correspondences_by_branch: dict[str, SnakeCorrespondences],
    ):
        """
        Проверяет наличие опор для каждой ветви и совпадение ключей словаря с ID ветвей.
        """
        for branch_id in branch_ids:
            correspondences = correspondences_by_branch.get(branch_id)

            if correspondences is None:
                raise ValueError(f"No correspondences for branch {branch_id!r}")

            if not isinstance(correspondences, SnakeCorrespondences):
                raise TypeError("Expected SnakeCorrespondences")

            if correspondences.branch_id != branch_id:
                raise ValueError("Branch IDs do not match")

    def reconstruct(
        self,
        scene: VesselScene,
        correspondences_by_branch: dict[str, SnakeCorrespondences],
    ) -> ReconstructionResult:
        """
        Выполняет последовательную реконструкцию всех ветвей
        сосудистого дерева по заданным опорным соответствиям.

        Args:
            scene: входная сцена VesselScene
            correspondences_by_branch: опорные соответствия
                для каждой ветви по ее ID

        Returns:
            ReconstructionResult с восстановленными ветвями
            без сечений и mesh

        Notes:
            Ветви восстанавливаются независимо; топология не восстанавливается.
            При исключении для одной ветви реконструкция прерывается.
        """
        self._validate_scene(scene)

        branch_ids = scene.get_branch_ids()

        self._validate_correspondences(branch_ids, correspondences_by_branch)

        reconstructed_branches = tuple(
            self.reconstruct_branch(
                scene,
                correspondences_by_branch[branch_id],
            )
            for branch_id in branch_ids
        )

        return ReconstructionResult(
            scene_id=scene.scene_id,
            method_id=self.method_id,
            geometry=ReconstructedVesselTree(
                branches=reconstructed_branches,
                topology=None,
            ),
        )

    def reconstruct_branch(
        self, scene: VesselScene, correspondences: SnakeCorrespondences
    ) -> ReconstructedBranch:
        """
        Инициализирует активную кривую заданной ветви, минимизирует энергию
        и возвращает восстановленную центролинию.

        Args:
            scene: входная сцена VesselScene.
            correspondences: заранее заданные опоры одной ветви.

        Returns:
            ReconstructedBranch без сечений и mesh.

        Notes:
            Начальная и конечная точки активной кривой фиксированы.
            При несходимости генерируется RuntimeWarning; полученная
            геометрия возвращается, если проходит валидацию.
        """
        selected_projections = self._prepare_input_data(scene, correspondences)

        branch_id = correspondences.branch_id

        initializer = SnakeInitializer(num_snaxels=self.num_snaxels)
        initial_snake = initializer.initialize(
            scene, correspondences, selected_projections
        )

        energy = SnakeEnergy(
            scene=scene,
            branch_id=branch_id,
            selected_projections=selected_projections,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
        )
        optimizer = LBFGSBSnakeOptimizer(
            maxfun=self.maxfun,
            ftol=self.ftol,
            gtol=self.gtol,
            eps=self.eps,
            maxls=self.maxls,
        )

        optimization_result = optimizer.minimize(
            initial_snake, energy, maxiter=self.maxiter
        )

        if optimization_result is None or not callable(
            getattr(optimization_result, "points", None)
        ):
            raise TypeError("Optimizer must return a result with points()")

        if not optimization_result.success:
            warnings.warn(
                f"Snake optimization for branch {branch_id!r} "
                f"did not converge: "
                f"{optimization_result.scipy_result.message}",
                RuntimeWarning,
                stacklevel=2,
            )

        optimized_points = optimization_result.points()

        if (
            optimized_points.ndim != 2
            or optimized_points.shape[1] != 3
            or len(optimized_points) < 3
            or not np.all(np.isfinite(optimized_points))
        ):
            raise ValueError("Optimizer returned an invalid (N, 3) centerline")

        reconstructed_branch = ReconstructedBranch(
            branch_id=branch_id,
            centerline=Centerline3D(points=optimized_points),
            cross_sections=None,
        )

        return reconstructed_branch
