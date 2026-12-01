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
        # Check scne id
        if not isinstance(self.scene_id, str) or not self.scene_id.strip():
            raise ValueError("scene_id must be a non-empty string")

        # check projections
        projections = tuple(self.projections)

        if not projections:
            raise ValueError("Scene ust contain projections")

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
        return tuple(
            projection
            for projection in self.projections
            if projection.vessel_geometry_2d.get_branch(branch_id) is not None
        )

    def create_branch_scene(self, branch_id: str) -> "VesselScene":
        available_projections = self.get_projections_for_branch(branch_id)

        return VesselScene(
            scene_id=f"{branch_id} scene",
            scene_metadata=self.scene_metadata,
            projections=available_projections,
        )
