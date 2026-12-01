from dataclasses import dataclass

import numpy.typing as npt

from .vessel_branch_2d import VesselBranch2D


# TODO: добавить валидацию данных при необходимости
@dataclass(frozen=True)
class VesselGeometry2D:
    """
    Контейнер, хранящий наблюдаемые ветви на одном изображении.

    Attributes:
        branches: непустая коллекция VesselBranch2D с уникальными branch_id.
    """

    branches: (
        list[VesselBranch2D] | tuple[VesselBranch2D, ...] | npt.NDArray[VesselBranch2D]
    )

    def __post_init__(self):
        if self.branches is None:
            raise ValueError("branches must not be None")

        branches = tuple(self.branches)

        if not branches:
            raise ValueError("branches must not be empty")

        if not all(isinstance(b, VesselBranch2D) for b in branches):
            raise TypeError("All branches must be VesselBranch2D")

        if len({branch.branch_id for branch in branches}) != len(branches):
            raise ValueError("branch ID values must be unique")
        object.__setattr__(self, "branches", branches)

    def get_branch(self, branch_id: str) -> VesselBranch2D | None:
        """
        Позволяет найти ветвь по точному идентификатору.

        Args:
            branch_id: ID ветви.
        Returns:
            VesselBranch2D  если найдено, None иначе
        """
        for branch in self.branches:
            if branch.branch_id == branch_id:
                return branch

        return None
