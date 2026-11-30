from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class Ray3D:
    """
    Луч, заданный началом и единичным направляющим вектором в глобальной системе координат.

    Attributes:
        origin: координаты начала луча (3,)
        direction: ненулевой вектор (3,), нормируется.
    """

    origin: np.ndarray
    direction: np.ndarray

    def __post_init__(self):
        # Check origin point
        origin = np.array(self.origin, dtype=np.float64, copy=True)
        if origin.shape != (3,):
            raise ValueError(
                "Uncorrect origin point shape. Origin must have shape = (3,)"
            )

        if not np.all(np.isfinite(origin)):
            raise ValueError("Origin must contain finite values")

        # Validate direction
        direction = np.array(self.direction, dtype=np.float64, copy=True)

        if direction.shape != (3,):
            raise ValueError("Direction must have shape (3,)")

        if not np.all(np.isfinite(direction)):
            raise ValueError("Direction must contain finite values")

        # Normalize direction
        norm = np.linalg.norm(direction)

        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Direction must have a finite, non-zero norm")

        direction /= norm

        # Make arrays read-only
        origin.setflags(write=False)
        direction.setflags(write=False)

        # Assign validated arrays
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "direction", direction)
