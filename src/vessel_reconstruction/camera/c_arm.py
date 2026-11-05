from .camera import Camera
from .parameters import CArmParameters


class CArmCameraBuilder:
    def build(self, params: CArmParameters) -> Camera:
        K = R = t = None  # TODO: определить вычисления матриц из параметров

        return Camera(K=K, R=R, t=t)
