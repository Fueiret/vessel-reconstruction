import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class VesselMesh:
    vertices: np.ndarray
    faces: np.ndarray
