import math
from dataclasses import dataclass

import numpy as np

# TODO: ОПРЕДЕЛИТЬ ОТДЕЛЬНО ПОЗЖЕ
# DEFINE LATER

# LEFT_BOUNDARY = 0.0
# RIGHT_BOUNDARY = 1.0


@dataclass(frozen=True)
class CArmParameters:
    """
    Физические параметры C-arm для упрощения построения объекта класса Camera.

    Attributes:
        primary_angle_deg: первичный угол в градусах
        secondary_angle_deg: вторичный угол в градусах

        sid_mm: расстояние от источника до детекора в мм
        sod_mm: расстояние от источника до объекта в мм

        pixel_spacing_mm: шаг пикселя в мм по двум осям
        image_size: размер изображения в пикселях

        principal_point_px: опциональная главная точка с координатами [u, v] в пикселях.
            Порядок компонент шага и размер пока не определен
    """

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

        if math.isinf(self.primary_angle_deg) or not np.isfinite(
            self.primary_angle_deg
        ):
            raise ValueError("Primary angle must be finite")

        if math.isinf(self.secondary_angle_deg) or not np.isfinite(
            self.secondary_angle_deg
        ):
            raise ValueError("Secondary angle must be finite")

        # TODO: определить  допустимый диапозон углов, проверять конечность SID и SOD и проверять шаг пикселя в мм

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
