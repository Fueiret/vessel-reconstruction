import numpy as np

from ...domain.cross_section_3d import CrossSectionsSet
from ...domain.vessel_mesh import VesselMesh


class VesselMeshReconstructor:
    """Построитель боковой треугольной поверхности по согласованным контурам."""

    @staticmethod
    def create_tube_mesh(
        cross_sections: CrossSectionsSet, close_caps: bool = False
    ) -> VesselMesh:
        """
        Соединить соседние кольца треугольниками.

        Args:
            cross_sections: минимум два кольца одинаковой формы
            close_caps: зарезервированный флаг, сейчас не влияет на результат.

        Returns:
            VesselMesh с (R*M,3) вершинами и (2*(R-1)*M,3) гранями.

        Notes:
            Соседние кольца должны иметь согласованный порядок вершин.
            Поверхность открыта на концах: close_caps пока не реализован.
        """
        rings = [section.contour_points for section in cross_sections.sections]
        if len(rings) < 2:
            raise ValueError("To build mesh you need 2 cross-sections.")
        num_segments = rings[0].shape[0]
        if any(ring.shape != (num_segments, 3) for ring in rings):
            raise ValueError(
                "All contour rings must contain the same number of 3D points"
            )

        all_vertices = np.vstack(rings)
        faces = []
        for r in range(len(rings) - 1):
            for p in range(num_segments):
                p1 = r * num_segments + p
                p2 = r * num_segments + (p + 1) % num_segments
                p3 = (r + 1) * num_segments + (p + 1) % num_segments
                p4 = (r + 1) * num_segments + p
                faces.append([p1, p2, p3])
                faces.append([p1, p3, p4])

        # The legacy implementation had commented-out end caps, so `close_caps`
        # intentionally does not create any: behavior is preserved.
        return VesselMesh(
            vertices=all_vertices, faces=np.asarray(faces, dtype=np.int64)
        )
