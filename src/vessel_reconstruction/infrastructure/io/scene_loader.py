import json
from pathlib import Path
from typing import Any

import numpy as np

from ...camera.camera import Camera
from ...domain.vessel_branch_2d import VesselBranch2D
from ...domain.vessel_geometry_2d import VesselGeometry2D
from ...domain.vessel_projection import VesselProjection
from ...domain.vessel_scene import VesselScene


class SceneLoader:
    """
    Загрузчик старого JSON-формата в доменную модель сцены;
    создаёт одну ветвь main на камеру.

    Notes:
        JSON содержит cameras.count, cameras.camera_1 ... camera_N с K, R, t
        и необязательной P; vessels_2d.camera_1 ... camera_N содержат points
        и необязательные dist_left, dist_right. Несколько ветвей на камеру
        в этом формате пока не поддерживаются.
    """

    def load(self, path: str | Path) -> VesselScene:
        """
        Прочитать JSON и построить сцену.

        Args:
            path: путь к файлу.

        Returns:
            VesselScene с ID из имени файла без расширения.
        """
        path = Path(path)
        data = self._read_json(path)

        projections = self._build_projections(data)

        return VesselScene(
            scene_id=path.stem,
            scene_metadata={},
            projections=projections,
        )

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise TypeError("Scene JSON must contain an object")

        return data

    def _build_projections(
        self,
        data: dict[str, Any],
    ) -> tuple[VesselProjection, ...]:
        """
        Строит проекции из записей камер и наблюдений старого JSON-формата.
        Каждой проекции соответствует одна ветвь main.
        """
        cameras_data = data["cameras"]
        vessels_data = data["vessels_2d"]

        count = cameras_data["count"]

        if type(count) is not int or count < 1:
            raise ValueError("cameras.count must be a positive integer")

        projections = []

        for i in range(1, count + 1):
            projection_id = f"camera_{i}"

            camera = self._build_camera(cameras_data[projection_id])

            branch = self._build_branch(
                vessels_data[projection_id],
                branch_id="main",
            )

            geometry = VesselGeometry2D(branches=(branch,))

            projection = VesselProjection(
                projection_id=projection_id,
                camera=camera,
                vessel_geometry_2d=geometry,
            )

            projections.append(projection)

        return tuple(projections)

    @staticmethod
    def _build_camera(data: dict[str, Any]) -> Camera:
        """
        Создает Camera из матриц K, R и вектора t; при наличии P проверяет согласованность.
        """
        camera = Camera(
            K=np.asarray(data["K"], dtype=np.float64),
            R=np.asarray(data["R"], dtype=np.float64),
            t=np.asarray(data["t"], dtype=np.float64),
        )

        # Legacy JSON also stores P.
        # Check consistency instead of storing P twice.
        if "P" in data:
            P = np.asarray(data["P"], dtype=np.float64)

            if P.shape != (3, 4) or not np.all(np.isfinite(P)):
                raise ValueError("P must be a finite (3, 4) matrix")

            if not np.allclose(P, camera.P, rtol=1e-6, atol=1e-8):
                raise ValueError("Stored P differs from K @ [R | t]")

        return camera

    @staticmethod
    def _build_branch(
        data: dict[str, Any],
        branch_id: str,
    ) -> VesselBranch2D:
        """
        Создает ветвь из points и необязательных dist_left, dist_right.
        Параметры t задаются равномерной сеткой [0,1].
        """
        points = np.asarray(
            data["points"],
            dtype=np.float64,
        )

        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points must have shape (N, 2)")

        # Preserve legacy index-based parameterization.
        t_values = np.linspace(0.0, 1.0, len(points))

        return VesselBranch2D(
            branch_id=branch_id,
            centerline=points,
            t_values=t_values,
            left_distances=data.get("dist_left"),
            right_distances=data.get("dist_right"),
        )
