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
