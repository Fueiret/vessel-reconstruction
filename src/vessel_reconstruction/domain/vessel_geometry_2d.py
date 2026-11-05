import numpy as np
import numpy.typing as npt
from dataclasses import dataclass
from .vessel_branch_2d import VesselBranch2D


# TODO: добавить валидацию данных при необходимости
@dataclass(frozen=True)
class VesselGeometry2D:
    branches: (
        list[VesselBranch2D] | tuple[VesselBranch2D, ...] | npt.NDArray[VesselBranch2D]
    )

    def __post_init__(self):
        if self.branches is None or len(self.branches) == 0:
            raise ValueError("Branches list can be empty or Nan")

        branches = tuple(self.branches)

        if not all(isinstance(b, VesselBranch2D) for b in branches):
            raise TypeError("All branches must be VesselBranch2D")

        if len({branch.branch_id for branch in branches}) != len(branches):
            raise ValueError("branch ID values must be unique")
        object.__setattr__(self, "branches", branches)

    def get_branch(self, branch_id: str) -> VesselBranch2D | None:
        for branch in self.branches:
            if branch.branch_id == branch_id:
                return branch

        return None
