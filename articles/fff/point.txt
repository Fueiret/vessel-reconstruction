import numpy as np
from typing import Optional, Union


class Point:
    coords: np.ndarray
    t: Optional[float]

    dist_left: Optional[float]
    dist_right: Optional[float]

    def __init__(self, coords: Union[list, tuple, np.ndarray], t: Optional[float] = None,
                 dist_left: Optional[float] = None, dist_right: Optional[float] = None):
        self.coords, self.t = np.array(coords), t

        self.dist_left = dist_left
        self.dist_right = dist_right
