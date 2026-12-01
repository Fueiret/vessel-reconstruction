
import numpy as np

from .discrete_energy import DiscreteEnergy


class EnergyOptimizer:
    """
    Локальный оптимизатор: последовательное улучшение одной метки при фиксированных соседях.

    Attributes:
        max_iterations: максимальное число полных проходов по всем узлам

    Notes:
        ICM выполняет локальное улучшение и не гарантирует глобальный минимум.
    """

    def __init__(self, max_iterations: int = 100):
        self.max_iterations = max_iterations

    def minimize(self, energy: DiscreteEnergy) -> np.ndarray:
        """
        Минимизирует дискретную энергию методом ICM.
        Args:
            energy: DiscreteEnergy
        Returns:
            Массив целочисленных точек (меток) (N,)
        """
        n_points, n_labels = energy.unary_costs.shape

        # Initial labels: minimum unary cost for each point
        labels = np.argmin(energy.unary_costs, axis=1)

        # Build adjacency information
        neighbors = [[] for _ in range(n_points)]

        for edge_idx, (p, q) in enumerate(energy.edges):
            cap = energy.edge_caps[edge_idx]

            neighbors[p].append((q, cap))
            neighbors[q].append((p, cap))

        # ICM optimization
        for _ in range(self.max_iterations):
            changed = False

            for point_idx in range(n_points):
                old_label = int(labels[point_idx])

                # Unary costs for all possible labels
                local_costs = energy.unary_costs[point_idx].copy()

                # Add pairwise costs with fixed neighbors
                for neighbor_idx, cap in neighbors[point_idx]:
                    neighbor_label = labels[neighbor_idx]

                    label_differences = np.abs(np.arange(n_labels) - neighbor_label)

                    local_costs += energy.beta * np.minimum(label_differences, cap)

                best_label = int(np.argmin(local_costs))

                # Accept only a strict energy improvement
                if local_costs[best_label] < local_costs[old_label] - 1e-12:
                    labels[point_idx] = best_label
                    changed = True

            if not changed:
                break

        return labels
