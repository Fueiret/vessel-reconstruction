from dataclasses import dataclass

import numpy.typing as npt

from .vessel_projection import VesselProjection


@dataclass(frozen=True)
class VesselScene:
    """
    Входная сцена с откалиброванными проекциями.

    Attributes:
        scene_id: ID сцены
        scene_metadata: метаданные сцены, хранятся как dict
        projections: непустой набор объектов VesselProjection с уникальными ID,
            далее преобразуется в tuple.
    """

    scene_id: str
    scene_metadata: dict
    projections: (
        list[VesselProjection]
        | tuple[VesselProjection, ...]
        | npt.NDArray[VesselProjection]
    )

    def __post_init__(self):
        if not isinstance(self.scene_id, str) or not self.scene_id.strip():
            raise ValueError("scene_id must be a non-empty string")

        projections = tuple(self.projections)

        if not projections:
            raise ValueError("Scene must contain projections")

        if not all(
            isinstance(projection, VesselProjection) for projection in projections
        ):
            raise TypeError("projections must have VesselProjection type")

        if len({projection.projection_id for projection in projections}) != len(
            projections
        ):
            raise ValueError("Projections id must be unique")

        object.__setattr__(self, "projections", projections)

    def get_projections_count(self):
        return len(self.projections)

    def get_branch_ids(self) -> tuple[str, ...]:
        """
        Возвращает отсортированные уникальные ID всех ветвей,
        наблюдаемых хотя бы на одной проекции.

        Returns:
            Кортеж идентификаторов ветвей.
        """
        return tuple(
            sorted(
                {
                    branch.branch_id
                    for projection in self.projections
                    for branch in projection.vessel_geometry_2d.branches
                }
            )
        )

    def get_projections_for_branch(
        self, branch_id: str
    ) -> tuple[VesselProjection, ...]:
        """
        Выбирает проекции, содержащие заданную ветвь.

        Args:
            branch_id: ID искомой ветви.

        Returns:
            Кортеж проекций в порядке исходной сцены.
            Пустой кортеж, если ветвь не наблюдается.
        """
        return tuple(
            projection
            for projection in self.projections
            if projection.vessel_geometry_2d.get_branch(branch_id) is not None
        )

    def create_branch_scene(self, branch_id: str) -> "VesselScene":
        """
        Создает сцену из проекций, содержащих заданную ветвь.

        Args:
            branch_id: ID выбранной ветви.

        Returns:
            VesselScene с выбранными проекциями.

        Raises:
            ValueError: ветвь отсутствует на всех проекциях.

        Notes:
            Остальные ветви внутри проекций сохраняются.
            Порядок проекций не меняется.
        """
        available_projections = self.get_projections_for_branch(branch_id)

        return VesselScene(
            scene_id=f"{branch_id} scene",
            scene_metadata=self.scene_metadata,
            projections=available_projections,
        )
