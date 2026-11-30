from ...domain.centerline_3d import Centerline3D


class Snake3D(Centerline3D):
    """
    Специализация Centerline3D для активного контура (3D-snake);
    На данный момент дополнительных полей и поведения нет.

    Attributes:
        points: унаследованный (N,3)
        t_values: унаследованный необязательный параметр. Минимум 3 точки требуется оптимизатором, не самим классом
    """
