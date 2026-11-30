from .camera import Camera
from .parameters import CArmParameters


class CArmCameraBuilder:
    """
    Класс CArmCameraBuilder строит камеру из физических параметров,
    таких как углы наклона установки, SID, SOD, мм/пиксель, размер изображения.
    Пока вычисление K, R, t не реализовано. Заглушка.
    """

    def build(self, params: CArmParameters) -> Camera:
        """
        Преобразовывает параметры установки в модель камеры (НЕ РЕАЛИЗОВАНО | ЗАГЛУШКА).
        Args:
            params: CArmParameters - параметры C-arm.
        Returns:
            Объект класса Camera;
            На данный момент метод вызовет ошибку
        """

        K = R = t = None  # TODO: определить вычисления матриц из параметров

        return Camera(K=K, R=R, t=t)
