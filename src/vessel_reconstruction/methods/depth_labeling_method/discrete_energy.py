from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DiscreteEnergy:
    unary_costs: np.ndarray  # (N, L)
    edges: np.ndarray  # (E, 2)
    edge_caps: np.ndarray  # (E,)
    beta: float

    def unary_term(self, labels: np.ndarray) -> float:
        n_points = self.unary_costs.shape[0]

        return float(self.unary_costs[np.arange(n_points), labels].sum())

    def smoothness_term(self, labels: np.ndarray) -> float:
        if len(self.edges) == 0:
            return 0.0

        p = self.edges[:, 0]
        q = self.edges[:, 1]

        differences = np.abs(labels[p] - labels[q])

        return float(np.minimum(differences, self.edge_caps).sum())

    def evaluate(self, labels: np.ndarray) -> float:
        return self.unary_term(labels) + self.beta * self.smoothness_term(labels)
