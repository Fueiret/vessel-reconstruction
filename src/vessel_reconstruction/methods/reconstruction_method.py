from typing import Protocol

from ..domain.reconstruction_result import ReconstructionResult
from ..domain.vessel_scene import VesselScene


class ReconstructionMethod(Protocol):
    def reconstruct(self, scene: VesselScene) -> ReconstructionResult: ...
