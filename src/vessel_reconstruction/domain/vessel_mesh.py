from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VesselMesh:
    vertices: np.ndarray
    faces: np.ndarray
