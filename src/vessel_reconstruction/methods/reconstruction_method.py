from typing import Protocol

from ..domain.vessel_scene import VesselScene
from ..domain.reconstruction_result import ReconstructionResult


class ReconstructionMethod(Protocol):
    def reconstruct(self, scene: VesselScene) -> ReconstructionResult: ...
