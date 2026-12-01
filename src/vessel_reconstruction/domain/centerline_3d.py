from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class Centerline3D:
    """
    Центролиния в мировой системе координат.

    Attributes:
        points: упорядоченный массив конечных координат (N,3), N>=2.
            Совпадающие соседние точки не допускаются.
        t_values: необязательные конечные строго возрастающие параметры (N,).
            Параметры необязательно принадлежат интервалу [0,1].
    """

    points: npt.NDArray[np.float64]
    t_values: npt.NDArray[np.float64] | None = None

    def __post_init__(self):
        points = np.array(self.points, dtype=np.float64, copy=True)

        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Incorrect points array shape. It must have shape (N, 3)")

        if len(points) < 2:
            raise ValueError("line must have 2 points at least")

        if not np.all(np.isfinite(points)):
            raise ValueError("points must contain only finite components")

        if np.any(np.all(np.diff(points, axis=0) == 0, axis=1)):
            raise ValueError("Centerline points must be distinct")

        points.setflags(write=False)
        object.__setattr__(self, "points", points)

        if self.t_values is not None:
            t = np.array(self.t_values, dtype=np.float64, copy=True)

            if t.shape != (len(points),):
                raise ValueError("t_values array must have shape (N,)")

            if not np.all(np.isfinite(t)):
                raise ValueError("t_values array must contain only finite components")

            if not np.all(np.diff(t) > 0):
                raise ValueError("t_values must contain increasing values sequence")

            t.setflags(write=False)
            object.__setattr__(self, "t_values", t)
