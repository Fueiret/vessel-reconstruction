from abc import ABC, abstractmethod
import numpy as np
from sklearn.linear_model import RANSACRegressor, Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

class BaseCorrespondenceFilter(ABC):
    @abstractmethod
    def filter(self, correspondences: np.ndarray, main_cam_idx: int = 0, threshold_px: float = 3.0) -> np.ndarray:
        pass


class RANSACFilter(BaseCorrespondenceFilter):
    def __init__(self, poly_degree: int = 3, max_trials: int = 200, window_size: int = 40):
        self.filtered_data = None
        self.poly_degree = poly_degree
        self.max_trials = max_trials
        self.window_size = window_size

    def filter(self, correspondences: np.ndarray, main_cam_idx: int = 0, threshold_px: float = 2.0) -> np.ndarray:
        self.filtered_data = correspondences.copy()
        num_points, num_cameras, _ = self.filtered_data.shape
        
        half_w = self.window_size // 2

        for cam_idx in range(num_cameras):
            if cam_idx == main_cam_idx: 
                continue

            for axis in [0, 1]:
                y_coords = correspondences[:, cam_idx, axis]
                
                # Собираем маску выбросов для текущей камеры и оси
                outliers_mask = np.zeros(num_points, dtype=bool)

                for i in range(num_points):
                    if np.isnan(y_coords[i]):
                        continue

                    # Вырезаем локальное окно вокруг текущей точки i
                    start = max(0, i - half_w)
                    end = min(num_points, i + half_w + 1)
                    
                    window_y = y_coords[start:end]
                    window_t = np.arange(start, end).reshape(-1, 1)
                    
                    valid_in_window = ~np.isnan(window_y)
                    if np.sum(valid_in_window) < (self.poly_degree + 2):
                        continue
                        
                    t_valid = window_t[valid_in_window]
                    y_valid = window_y[valid_in_window]

                    # Локальная модель
                    base_model = make_pipeline(PolynomialFeatures(degree=self.poly_degree), Ridge(alpha=0.5))
                    ransac = RANSACRegressor(
                        estimator=base_model,
                        max_trials=self.max_trials,
                        residual_threshold=threshold_px,
                        random_state=42
                    )

                    try:
                        ransac.fit(t_valid, y_valid)
                        
                        # Проверяем, является ли именно НАША текущая точка i инлайером
                        # Для этого смотрим на её предсказанное значение
                        pred_y = ransac.predict([[i]])[0]
                        if abs(y_coords[i] - pred_y) > threshold_px:
                            outliers_mask[i] = True
                    except ValueError:
                        continue

                # Затираем только те точки, которые стабильно признаны выбросами в своем окне
                self.filtered_data[outliers_mask, cam_idx, :] = np.nan

        return self.filtered_data

    # def filter(self, correspondences: np.ndarray, main_cam_idx: int = 0, threshold_px: float = 1.5) -> np.ndarray:
    #     self.filtered_data = correspondences.copy()
    #     self.num_points, self.num_cameras, _ = self.filtered_data.shape
    #
    #     t_steps = np.arange(self.num_points).reshape(-1, 1)
    #
    #     for cam_idx in range(self.num_cameras):
    #         if cam_idx == main_cam_idx: continue
    #
    #         for axis in [0, 1]:
    #             y_coords = correspondences[:, cam_idx, axis]
    #
    #             valid_mask = ~np.isnan(y_coords)
    #             if np.sum(valid_mask) < (self.poly_degree + 2):
    #                 continue
    #
    #             t_valid = t_steps[valid_mask]
    #             y_valid = y_coords[valid_mask]
    #
    #             base_model = make_pipeline(PolynomialFeatures(degree=self.poly_degree), Ridge(alpha=1.0))
    #             ransac = RANSACRegressor(
    #                 estimator=base_model,
    #                 max_trials=self.max_trials,
    #                 residual_threshold=threshold_px,
    #                 random_state=42
    #             )
    #
    #             try:
    #                 ransac.fit(t_valid, y_valid)
    #                 inliers_mask = ransac.inlier_mask_
    #
    #                 actual_indices = np.where(valid_mask)[0]
    #                 outlier_indices = actual_indices[~inliers_mask]
    #
    #
    #                 self.filtered_data[outlier_indices, cam_idx, :] = np.nan
    #             except ValueError:
    #                 continue
    #
    #     return self.filtered_data
