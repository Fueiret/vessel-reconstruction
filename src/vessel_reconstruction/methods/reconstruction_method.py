from typing import Protocol

from ..domain.reconstruction_result import ReconstructionResult
from ..domain.vessel_scene import VesselScene


class ReconstructionMethod(Protocol):
    """
    Структурный протокол метода реконструкции;
    задаёт общий интерфейс для сцены без дополнительных входов.

    Notes:
        Протокол не охватывает методы с обязательными дополнительными входами,
        например Snake с заданными опорными соответствиями.
    """

    def reconstruct(self, scene: VesselScene) -> ReconstructionResult:
        """
        Метод восстановления геометрии по сцене (контракт).

        Args:
            scene: объект класса VesselScene, входная сцена

        Returns:
            ReconstructionResult
        """
