import time

import numpy as np
from scipy.optimize import OptimizeResult, minimize

from .snake_3d import Snake3D
from .snake_energy import SnakeEnergy


class LBFGSBSnakeOptimizer:
    """
    Непрерывная оптимизация внутренних snaxels методом scipy L-BFGS-B с фиксированными концами.

    Attributes:
        maxfun: лимит вызовов функции
        ftol: допуск относительного изменения функционала
        gtol: допуск нормы проецированного градиента
        eps: шаг численного дифференцирования
        maxls: максимум шагов линейного поиска на итерацию
    """

    def __init__(
        self,
        maxfun: int = 50000,
        ftol: float = 1e-6,
        gtol: float = 1e-7,
        eps: float = 1e-7,
        maxls: int = 30,
    ):
        for parameter_name, parameter in (("maxfun", maxfun), ("maxls", maxls)):
            if isinstance(parameter, (bool, np.bool_)) or not isinstance(
                parameter, (int, np.integer)
            ):
                raise TypeError(f"{parameter_name} must be an integer")

            if parameter <= 0:
                raise ValueError(f"{parameter_name} must be > 0")

        for parameter_name, parameter in (("ftol", ftol), ("gtol", gtol), ("eps", eps)):
            if isinstance(parameter, (bool, np.bool_)) or not isinstance(
                parameter, (int, float, np.integer, np.floating)
            ):
                raise TypeError(f"{parameter_name} must be a real number")

            if not np.isfinite(parameter):
                raise ValueError(f"{parameter_name} must be finite")

            if parameter_name == "eps" and parameter <= 0:
                raise ValueError("eps must be > 0")

            if parameter_name != "eps" and parameter < 0:
                raise ValueError(f"{parameter_name} must be non-negative")

        self.maxfun = maxfun
        self.ftol = ftol
        self.gtol = gtol
        self.eps = eps
        self.maxls = maxls

    def minimize(
        self,
        initial_snake: Snake3D,
        energy: SnakeEnergy,
        maxiter: int = 150,
    ):
        """
        Минимизирует только внутренние точки, не меняя первую и последнюю.

        Args:
            initial_snake: Snake3D с >=3 точками
            energy: объект с evaluate(points)
            maxiter: максимальное количество итераций L-BFGS-B оптимизатора

        Returns:
            SnakeOptimizationResult с кривой, энергиями, статусом и SciPy-результатом
        """
        if not isinstance(initial_snake, Snake3D):
            raise TypeError("initial_snake must be Snake3D")

        if not callable(getattr(energy, "evaluate", None)):
            raise TypeError("energy must provide evaluate(points)")

        if isinstance(maxiter, (bool, np.bool_)) or not isinstance(
            maxiter, (int, np.integer)
        ):
            raise TypeError("maxiter must be an integer")

        if maxiter <= 0:
            raise ValueError("maxiter must be > 0")

        initial_snake = np.asarray(initial_snake.points, dtype=float)

        if (
            initial_snake.ndim != 2
            or initial_snake.shape[1] != 3
            or len(initial_snake) < 3
            or not np.isfinite(initial_snake).all()
        ):
            raise ValueError("initial_snake must contain finite (N, 3) points, N >= 3")

        initial_energy = energy.evaluate(initial_snake)
        if not np.isscalar(initial_energy) or not np.isfinite(initial_energy):
            raise ValueError("Initial snake energy must be a finite scalar")

        num_snaxels = len(initial_snake)
        working_snake = initial_snake.copy()

        def objective(flattened_interior):
            # Восстановить координаты внутренних точек из вектора переменных
            # вычислить энергию.
            # flattened_interior: плоский массив длины 3*(N-2).
            working_snake[1:-1] = flattened_interior.reshape(num_snaxels - 2, 3)
            return energy.evaluate(working_snake)

        energies = [objective(initial_snake[1:-1].reshape(-1))]

        start_time = time.perf_counter()

        stats = {
            "nfev": 0,
            "nit": 0,
            "last_energy": None,
        }

        def callback(intermediate_result):
            stats["nit"] += 1
            elapsed = time.perf_counter() - start_time

            print(
                f"[ITER {stats['nit']:4d}] "
                f"E={intermediate_result.fun:.8f} | "
                f"nfev={stats['nfev']} | "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

            energies.append(float(intermediate_result.fun))

        result = minimize(
            objective,
            x0=initial_snake[1:-1].reshape(-1).copy(),
            method="L-BFGS-B",
            callback=callback,
            options={
                "maxiter": maxiter,
                "maxfun": self.maxfun,
                "ftol": self.ftol,
                "gtol": self.gtol,
                "eps": self.eps,
                "maxls": self.maxls,
            },
        )

        # result check
        if (
            np.asarray(result.x).shape != ((num_snaxels - 2) * 3,)
            or not np.isfinite(result.x).all()
        ):
            raise ValueError("SciPy returned invalid interior snaxel coordinates")

        if not np.isscalar(result.fun) or not np.isfinite(result.fun):
            raise ValueError("SciPy returned a non-finite final energy")

        optimized_snake_points = initial_snake.copy()
        optimized_snake_points[1:-1] = result.x.reshape(num_snaxels - 2, 3)

        if not np.isclose(energies[-1], result.fun):
            energies.append(float(result.fun))

        print("\nOptimization finished")
        print("Success:", result.success)
        print("Message:", result.message)
        print("Iterations:", result.nit)
        print("Function evaluations:", result.nfev)
        print("Final energy:", result.fun)

        optimized_snake = Snake3D(points=optimized_snake_points)

        return SnakeOptimizationResult(
            optimized_snake=optimized_snake,
            energies=np.asarray(energies),
            success=result.success,
            scipy_result=result,
        )


class SnakeOptimizationResult:
    """
    Контейнер для хранения результата оптимизации активного контура (3D-snake)

    Attributes:
        optimized_snake: Snake3D или None
        energies: история энергии (начальное значение, итерации и, при необходимости, итог),
            не все вычисления целевой функции
        success: флаг сходимости
        scipy_result: результат scipy оптимизации, объект scipy.OptimizeResult
    """

    def __init__(
        self,
        optimized_snake: Snake3D | None,
        energies: np.ndarray,
        success: bool,
        scipy_result,
    ):
        if optimized_snake is not None and not isinstance(optimized_snake, Snake3D):
            raise TypeError("optimized_snake must be Snake3D or None")

        energies_array = np.asarray(energies)

        if energies_array.ndim != 1 or not np.isfinite(energies_array).all():
            raise ValueError("energies must be a finite 1D sequence")

        if not isinstance(success, (bool, np.bool_)):
            raise TypeError("success must be a boolean")

        if scipy_result is None:
            raise ValueError("scipy_result must be provided")

        self.optimized_snake = optimized_snake
        self.energies = energies
        self.success = success
        self.scipy_result = scipy_result

    def points(self) -> np.ndarray:
        """Возвращает координаты оптимизированной кривой (N,3)."""
        return self.optimized_snake.points

    def result(self) -> OptimizeResult:
        """Возвращает результат SciPy."""
        return self.scipy_result
