import numpy as np
from scipy.optimize import minimize

from ...domain.vessel_scene import VesselScene
from .snake_energy import SnakeEnergy
from .snake_3d import Snake3D


class LBFGSBSnakeOptimizer:
    def __init__(
        self,
        maxfun: int = 50000,
        ftol: float = 1e-6,
        gtol: float = 1e-7,
        eps: float = 1e-7,
        maxls: int = 30,
    ):
        # Added validation of the existing numerical configuration.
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
        maxiter: float = 150,
    ):
        # Added validation before the numerical solver touches the input.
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

        # Added validation: a 3D snake must have interior optimization variables.
        if (
            initial_snake.ndim != 2
            or initial_snake.shape[1] != 3
            or len(initial_snake) < 3
            or not np.isfinite(initial_snake).all()
        ):
            raise ValueError("initial_snake must contain finite (N, 3) points, N >= 3")

        # Validate the initial model *outside* the user's original objective()
        # so its catch-all ValueError penalty cannot hide invalid initialization.
        initial_energy = energy.evaluate(initial_snake)
        if not np.isscalar(initial_energy) or not np.isfinite(initial_energy):
            raise ValueError("Initial snake energy must be a finite scalar")

        num_snaxels = len(initial_snake)
        working_snake = initial_snake.copy()

        def objective(flattened_interior):
            working_snake[1:-1] = flattened_interior.reshape(num_snaxels - 2, 3)
            return energy.evaluate(working_snake)

        energies = [objective(initial_snake[1:-1].reshape(-1))]

        import time

        start_time = time.perf_counter()
        iteration = 0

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

        # Added result checks; non-convergence itself remains a result status.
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

        return SnakeOptimizaitonResult(
            optimized_snake=optimized_snake,
            energies=np.asarray(energies),
            succes=result.success,
            scipy_result=result,
        )


class SnakeOptimizaitonResult:
    def __init__(
        self,
        optimized_snake: Snake3D | None,
        energies: np.ndarray,
        succes: bool,
        scipy_result,
    ):
        # Added validation: preserve diagnostics without changing field names.
        if optimized_snake is not None and not isinstance(optimized_snake, Snake3D):
            raise TypeError("optimized_snake must be Snake3D or None")

        energies_array = np.asarray(energies)

        if energies_array.ndim != 1 or not np.isfinite(energies_array).all():
            raise ValueError("energies must be a finite 1D sequence")

        if not isinstance(succes, (bool, np.bool_)):
            raise TypeError("succes must be a boolean")

        if scipy_result is None:
            raise ValueError("scipy_result must be provided")

        self.optimized_snake = optimized_snake
        self.energies = energies
        self.succes = succes
        self.scipy_result = scipy_result

    def points(self) -> np.ndarray:
        return self.optimized_snake.points

    def result(self) -> np.ndarray:
        return self.scipy_result
