import numpy as np
from typing import Optional, Union


class Point:
    coords: np.ndarray
    t: Optional[float]

    def __init__(self, coords: Union[list, tuple, np.ndarray], t: Optional[float] = None):
        self.coords, self.t = np.array(coords), t
