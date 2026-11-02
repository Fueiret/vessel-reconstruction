import numpy as np
from typing import List
import pyvista as pv

class VesselMeshReconstructor:
    def __init__(self) -> None:
        pass

    @staticmethod
    def create_tube_mesh(cross_sections: List[np.ndarray], close_caps: bool = True) -> pv.PolyData:
        num_rings = len(cross_sections)
        if num_rings < 2:
            raise ValueError("To build mesh you need 2 cross-sections.")

        num_segments = cross_sections[0].shape[0]

        all_vertices = np.vstack(cross_sections)

        faces = []

        for r in range(num_rings - 1):
            for p in range(num_segments):
                p1 = r * num_segments + p
                p2 = r * num_segments + (p + 1) % num_segments
                p3 = (r + 1) * num_segments + (p + 1) % num_segments
                p4 = (r + 1) * num_segments + p

                faces.append([3, p1, p2, p3])
                faces.append([3, p1, p3, p4])

        # 3. Закрытие торцов (крышек) сосуда, если это необходимо
        # if close_caps:
        #     front_cap = [num_segments] + list(range(num_segments - 1, -1, -1))
        #     faces.append(front_cap)
        #
        #     last_ring_start = (num_rings - 1) * num_segments
        #     back_cap = [num_segments] + list(range(last_ring_start, last_ring_start + num_segments))
        #     faces.append(back_cap)

        flat_faces = np.hstack(faces)

        mesh = pv.PolyData(all_vertices, flat_faces)
        return mesh
