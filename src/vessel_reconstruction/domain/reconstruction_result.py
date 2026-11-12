import numpy as np
import numpy.typing as npt
from dataclasses import dataclass
from .reconstructed_branch import ReconstructedBranch


class ReconstructionDiagnostic:
    pass


class VesselTopology3D:
    pass


@dataclass(frozen=True)
class ReconstructedVesselTree:
    branches: (
        tuple[ReconstructedBranch, ...]
        | list[ReconstructedBranch]
        | npt.NDArray[ReconstructedBranch]
    )

    topology: VesselTopology3D

    def __post_init__(self):
        branches = tuple(self.branches)

        if not branches:
            raise ValueError("branches list is empty or Nan")

        object.__setattr__(self, "branches", branches)


@dataclass(frozen=True)
class ReconstructionResult:
    scene_id: str
    method_id: str
    geometry: ReconstructedBranch | ReconstructedVesselTree
    diagnostic: ReconstructionDiagnostic | None = None

    def __post_init__(self):
        if self.scene_id.strip() == "" or self.scene_id is None:
            raise ValueError("Scene ID (.scene_id) can't be empty")

        if self.method_id.strip() == "" or self.method_id is None:
            raise ValueError("Scene ID (.method_id) can't be empty")

        if not isinstance(
            self.geometry, (ReconstructedBranch, ReconstructedVesselTree)
        ):
            raise TypeError(
                "geometry must be ReconstructedBranch or ReconstructedVesselTree"
            )
