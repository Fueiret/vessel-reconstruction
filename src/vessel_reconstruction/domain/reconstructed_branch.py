from dataclasses import dataclass

from .centerline_3d import Centerline3D
from .cross_section_3d import CrossSectionsSet
from .vessel_mesh import VesselMesh


@dataclass(frozen=True)
class ReconstructedBranch:
    """
    Результат реконструкции одной ветви. Сечения и поверхность необязательны.

    Attributes:
        branch_id: ID ветви
        centerline: объект класса Centerline3D
        cross_sections: набор сечений или None
        mesh: поверхность ветви сосуда или None.
    """

    branch_id: str
    centerline: Centerline3D
    cross_sections: CrossSectionsSet | None = None
    mesh: VesselMesh | None = None

    def __post_init__(self):
        if not isinstance(self.branch_id, str) or not self.branch_id.strip():
            raise ValueError("branch_id must be a non-empty string")

        if not isinstance(self.centerline, Centerline3D):
            raise TypeError("centerline must be Centerline3D object")

        if not (
            self.cross_sections is None
            or isinstance(self.cross_sections, CrossSectionsSet)
        ):
            raise TypeError("cross_sections must be CrossSectionsSet object")

        if not (self.mesh is None or isinstance(self.mesh, VesselMesh)):
            raise TypeError("mesh must be VesselMesh object")
