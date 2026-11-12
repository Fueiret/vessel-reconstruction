from dataclasses import dataclass
import numpy as np

from .cross_section_3d import CrossSectionsSet
from .centerline_3d import Centerline3D
from .vessel_mesh import VesselMesh


@dataclass(frozen=True)
class ReconstructedBranch:
    branch_id: str
    centerline: Centerline3D
    cross_sections: CrossSectionsSet | None = None
    mesh: VesselMesh | None = None

    def __post_init__(self):
        if self.branch_id.strip() == "" or self.branch_id is None:
            raise ValueError("Branch ID (.branch_id) can't be empty")

        if not isinstance(self.centerline, Centerline3D):
            raise TypeError("centerline must be Centerline3D object")

        if not (
            self.cross_sections is None
            or isinstance(self.cross_sections, CrossSectionsSet)
        ):
            raise TypeError("cross_sections must be CrossSectionsSet object")

        if not (self.mesh is None or isinstance(self.mesh, VesselMesh)):
            raise TypeError("mesh must be VesselMesh object")
