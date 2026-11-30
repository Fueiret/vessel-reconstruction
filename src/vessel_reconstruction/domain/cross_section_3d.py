import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class CrossSection3D:
    """
    Контур одного поперечного сечения сосуда, заданный в мировых координатах.

    Attributes:
        t_value: конечный параметр положения сечения вдоль ветви
        center_point: центр (3,). Точка на центролинии
        contour_points: упорядоченные вершины контура (M,3), M>=3.
                        Замкнутость и то что все точки лежат на одной плоскости не проверяются.
    """

    t_value: float
    center_point: npt.NDArray[np.float64]
    contour_points: npt.NDArray[np.float64]

    def __post_init__(self):
        # Check center point
        center_point = np.array(self.center_point, dtype=np.float64, copy=True)

        if center_point.shape != (3,):
            raise ValueError("Center point must contain 3 components")

        if not np.all(np.isfinite(center_point)):
            raise ValueError("Center point components must be finite")

        center_point.setflags(write=False)
        object.__setattr__(self, "center_point", center_point)

        # Check contour points
        contour_points = np.array(self.contour_points, dtype=np.float64, copy=True)

        if contour_points.ndim != 2 or contour_points.shape[1] != 3:
            raise ValueError(
                "Contour points array (contour_points) must contain 3d points. contour_points.shape = (M, 3)"
            )

        if contour_points.shape[0] < 3:
            raise ValueError("Contour must contain 3 points at least")

        if not np.all(np.isfinite(contour_points)):
            raise ValueError("Points must contain only finite components")

        # Check t value
        if math.isinf(self.t_value) or not np.isfinite(self.t_value):
            raise ValueError("t value ust be finite")

        contour_points.setflags(write=False)
        object.__setattr__(self, "contour_points", contour_points)


@dataclass(frozen=True)
class CrossSectionsSet:
    """
    Упорядоченная последовательность поперечных сечений CrossSection3D.

    Attributes:
        sections: коллекция CrossSection3D,которая позже преобразуется в tuple
        параметры t строго возрастают, пустая коллекция допустима.
    """

    sections: (
        tuple[CrossSection3D, ...] | list[CrossSection3D] | npt.NDArray[CrossSection3D]
    )

    def __post_init__(self):
        """
        Проверка типа каждого сечения и порядка парметров t.
        """
        sections = tuple(self.sections)

        if not all(isinstance(section, CrossSection3D) for section in sections):
            raise ValueError("All sections must be instance CrossSection3D")

        # # нужно ли проверять уникальность центров?
        # if len(np.unique((section.center_point for section in sections))) != len(
        #     sections
        # ):
        #     raise ValueError(
        #         "Sections array (sactions) contains repeating sections [CrossSection3D] (t value (.t_value) or center point (.center_point)"
        #     )

        t_values = np.array([section.t_value for section in sections], dtype=np.float64)

        if not np.all(np.isfinite(t_values)):
            raise ValueError("Section t_values must be finite")

        if np.any(np.diff(t_values) <= 0):
            raise ValueError("Sections must have strictly increasing t_values")

        object.__setattr__(self, "sections", sections)
