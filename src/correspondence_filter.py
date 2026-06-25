from abc import ABC, abstractmethod
import numpy as np

class BaseCorrespondenceFilter(ABC):
    @abstractmethod
    def filter(self, correspondences: np.ndarray, main_cam_idx: int = 0, threshold_px: float = 3.0) -> np.ndarray:
        pass


class RANSACFilter(BaseCorrespondenceFilter):
    def __init__(self, poly_degree: int = 3, max_trials: int = 200):
        self.filtered_data = None
        self.poly_degree = poly_degree
        self.max_trials = max_trials

    def filter(self, correspondences: np.ndarray, main_cam_idx: int = 0, threshold_px: float = 1.5) -> np.ndarray:
        self.filtered_data = correspondences.copy()
        self.num_points, self.num_cameras, _ = self.filtered_data.shape

        t_steps = np.arange(num_points).reshape(-1, 1)

        for cam_idx in range(num_cameras):
            if cam_idx == main_cam_idx: continue

            for axis in [0, 1]:
                y_coords = correspondences[:, cam_idx, axis]

                valid_mask = ~np.isnan(y_coords)
                if np.sum(valid_mask) < (self.poly_degree + 2):
                    continue

                t_valid = t_steps[valid_mask]
                y_valid = y_coords[valid_mask]

                base_model = make_pipeline(PolynomialFeatures(degree=self.poly_degree), Ridge(alpha=1.0))
                ransac = RANSACRegressor(
                    estimator=base_model,
                    max_trials=self.max_trials,
                    residual_threshold=self.threshold_px,
                    random_state=42
                )

                try:
                    ransac.fit(t_valid, y_valid)
                    inliers_mask = ransac.inlier_mask_

                    actual_indices = np.where(valid_mask)[0]
                    outlier_indices = actual_indices[~inliers_mask]


                    filtered_data[outlier_indices, cam_idx, :] = np.nan
                except ValueError:
                    continue

        return filtered_data
