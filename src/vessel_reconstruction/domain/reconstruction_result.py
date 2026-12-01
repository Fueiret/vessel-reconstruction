from dataclasses import dataclass

import numpy.typing as npt

from .reconstructed_branch import ReconstructedBranch


class ReconstructionDiagnostic:
    """
    Зарезервированный тип диагностических данных реконструкции;
    пока не содержит полей.
    """


class VesselTopology3D:
    """
    Зарезервированный тип топологии сосудистого дерева;
    связи ветвей ещё не реализованы.
    """


@dataclass(frozen=True)
class ReconstructedVesselTree:
    """
    Контейнер для хранения независимо восстановленных ветвей.

    Attributes:
        branches: непустая последовательность ReconstructedBranch.
        topology: топология сосудистого дерева или None.

    Notes:
        Наличие нескольких ветвей не гарантирует их связность.
        Топология дерева пока не восстанавливается.
    """

    branches: (
        tuple[ReconstructedBranch, ...]
        | list[ReconstructedBranch]
        | npt.NDArray[ReconstructedBranch]
    )

    topology: VesselTopology3D | None

    def __post_init__(self):
        branches = tuple(self.branches)

        if not branches:
            raise ValueError("branches list is empty or Nan")

        object.__setattr__(self, "branches", branches)


@dataclass(frozen=True)
class ReconstructionResult:
    """
    Общий контейнер для хранения результата метода реконструкции.

    Attributes:
        scene_id: ID исходной сцены
        method_id: ID алгоритма
        geometry: ветвь или дерево
        diagnostic: необязательные диагностические данные.
            В текущей реализации зарезервированное поле.
    """

    scene_id: str
    method_id: str
    geometry: ReconstructedBranch | ReconstructedVesselTree
    diagnostic: ReconstructionDiagnostic | None = None

    def __post_init__(self):
        if self.scene_id is None or self.scene_id.strip() == "":
            raise ValueError("Scene ID (.scene_id) can't be empty")

        if self.method_id.strip() == "" or self.method_id is None:
            raise ValueError("Scene ID (.method_id) can't be empty")

        if not isinstance(
            self.geometry, (ReconstructedBranch, ReconstructedVesselTree)
        ):
            raise TypeError(
                "geometry must be ReconstructedBranch or ReconstructedVesselTree"
            )
