from typing import Protocol

from ..domain.reconstruction_result import ReconstructionResult
from ..domain.vessel_scene import VesselScene


class ReconstructionMethod(Protocol):
    """
    Структурный протокол метода реконструкции;
    задаёт общий интерфейс для сцены без дополнительных входов.
    """

    def reconstruct(self, scene: VesselScene) -> ReconstructionResult:
        """
        Метод восстановления геометрии по сцене (контракт).

        Args:
            scene: объект класса VesselScene, входная сцена

        Returns:
            ReconstructionResult
        """
