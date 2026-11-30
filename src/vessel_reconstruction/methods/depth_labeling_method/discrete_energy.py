from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DiscreteEnergy:
    """
    Дискретный функционал суммы унарных стоимостей и ограниченных попарных разностей меток.

    Attributes:
        unary_costs: (N,L)
        edges: (E,2) целых индексов
        edge_caps: (E,) порогов в метках
        beta: вес попарного члена. Собственной валидации нет
    """

    unary_costs: np.ndarray  # (N, L)
    edges: np.ndarray  # (E, 2)
    edge_caps: np.ndarray  # (E,)
    beta: float

    def unary_term(self, labels: np.ndarray) -> float:
        """
        Суммирует стоимости выбранных меток.
        Args:
            labels: массив (N,) целых индексов
        Returns:
            Сумму, слогаемое в энергетическом функционале, отвечающее за соответствие проекциям
        """
        n_points = self.unary_costs.shape[0]

        return float(self.unary_costs[np.arange(n_points), labels].sum())

    def smoothness_term(self, labels: np.ndarray) -> float:
        """
        Вычисляет невзвешенный ограниченный штраф по рёбрам.
        Args:
            labels: массив (N,) индексов
        Returns:
            Сумма min(abs(l_p-l_q),cap)
        """
        if len(self.edges) == 0:
            return 0.0

        p = self.edges[:, 0]
        q = self.edges[:, 1]

        differences = np.abs(labels[p] - labels[q])

        return float(np.minimum(differences, self.edge_caps).sum())

    def evaluate(self, labels: np.ndarray) -> float:
        """
        Вычислет полную энергию разметки
        Args:
            labels: массив (N,) индексов
        Returns:
            unary_term + beta*smoothness_term
        """
        return self.unary_term(labels) + self.beta * self.smoothness_term(labels)
