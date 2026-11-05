import numpy as np
import math
from dataclasses import dataclass


# TODO: ОПРЕДЕЛИТЬ ОТДЕЛЬНО ПОЗЖЕ
# DEFINE LATER

# LEFT_BOUNDARY = 0.0
# RIGHT_BOUNDARY = 1.0


@dataclass(frozen=True)
class CArmParameters:
    primary_angle_deg: float
    secondary_angle_deg: float

    sid_mm: float
    sod_mm: float

    pixel_spacing_mm: tuple[float, float]
    image_size: tuple[int, int]

    principal_point_px: tuple[float, float] | None = None

    def __post_init__(self):
        if self.sid_mm <= 0.0 or self.sod_mm <= 0.0:
            raise ValueError("SID or SOD parameters are incorrect")

        # Check angles
        if math.isinf(self.primary_angle_deg) or not np.isfinite(
            self.primary_angle_deg
        ):
            raise ValueError("Primary angle must be finite")

        if math.isinf(self.secondary_angle_deg) or not np.isfinite(
            self.secondary_angle_deg
        ):
            raise ValueError("Secondary angle must be finite")

        # if (
        #     self.primary_angle_deg < LEFT_BOUNDARY
        #     or self.primary_angle_deg > RIGHT_BOUNDARY
        # ):
        #     raise ValueError("Primary angle is incorrect")
        #
        # if (
        #     self.secondary_angle_deg < LEFT_BOUNDARY
        #     or self.secondary_angle_deg > RIGHT_BOUNDARY
        # ):
        #     raise ValueError("Secondary angle is incorrect")
