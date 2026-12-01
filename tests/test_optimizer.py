"""LBFGS-B contracts, finite differences, fixed endpoints and diagnostics."""
from types import SimpleNamespace
import numpy as np
import pytest

import vessel_reconstruction.methods.snake_method.optimizer as optimizer_module
from vessel_reconstruction.methods.snake_method.optimizer import LBFGSBSnakeOptimizer
from vessel_reconstruction.methods.snake_method.snake_3d import Snake3D


@pytest.fixture
def initial_snake():
    return Snake3D(points=np.array([
        [0.,0.,4.], [1.,1.,4.], [2.,-1.,4.], [3.,0.,4.]
    ]))


class QuadraticEnergy:
    """A known smooth minimum; completely independent of cameras/scenes."""
    def evaluate(self, points):
        target = np.array([[1.,0.,4.], [2.,0.,4.]])
        return float(np.sum((points[1:-1]-target)**2))


@pytest.mark.parametrize("name,value", [
    ("maxfun",0), ("maxls",0), ("maxfun",-1), ("eps",0), ("eps",-1),
    ("ftol",-1), ("gtol",-1), ("gtol",np.nan), ("eps",np.inf),
])
def test_optimizer_invalid_parameters_rejected(name,value):
    with pytest.raises(ValueError):
        LBFGSBSnakeOptimizer(**{name:value})


@pytest.mark.parametrize("name,value", [
    ("maxfun",3.1), ("maxfun",True), ("maxls","2"), ("eps","small"),
    ("ftol",None), ("gtol",False),
])
def test_optimizer_parameter_types_rejected(name,value):
    with pytest.raises(TypeError):
        LBFGSBSnakeOptimizer(**{name:value})


@pytest.mark.parametrize("maxiter", [0,-1,1.2,True,None])
def test_invalid_max_iterations_rejected(initial_snake,maxiter):
    with pytest.raises((ValueError,TypeError)):
        LBFGSBSnakeOptimizer().minimize(initial_snake, QuadraticEnergy(), maxiter=maxiter)


def test_rejects_non_snake_input_and_missing_energy(initial_snake):
    optimizer = LBFGSBSnakeOptimizer()
    with pytest.raises(TypeError):
        optimizer.minimize(np.array(initial_snake.points), QuadraticEnergy())
    with pytest.raises(TypeError):
        optimizer.minimize(initial_snake, object())


def test_converges_on_known_quadratic_minimum_preserving_endpoints_and_input(initial_snake):
    initial_copy = initial_snake.points.copy()
    result = LBFGSBSnakeOptimizer(maxfun=1000, ftol=1e-12, gtol=1e-8, eps=1e-8).minimize(
        initial_snake, QuadraticEnergy(), maxiter=80
    )
    assert result.success
    assert result.scipy_result.success
    assert result.scipy_result.nfev > 0
    assert result.energies.ndim == 1
    assert np.isfinite(result.energies).all()
    assert result.energies[-1] < result.energies[0]
    np.testing.assert_allclose(result.points()[1:-1,:2], [[1.,0.],[2.,0.]], atol=1e-4)
    np.testing.assert_array_equal(result.points()[[0,-1]], initial_copy[[0,-1]])
    np.testing.assert_array_equal(initial_snake.points, initial_copy)


def test_numerical_failure_of_energy_is_not_silenced(initial_snake):
    class FailingEnergy:
        def evaluate(self, points):
            raise ValueError("Deliberate model error")
    with pytest.raises(ValueError, match="Deliberate model error"):
        LBFGSBSnakeOptimizer().minimize(initial_snake, FailingEnergy())


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_nonfinite_initial_energy_rejected(initial_snake,bad_value):
    class NonfiniteEnergy:
        def evaluate(self, points):
            return bad_value
    with pytest.raises(ValueError, match="Initial snake energy"):
        LBFGSBSnakeOptimizer().minimize(initial_snake, NonfiniteEnergy())


def test_scipy_nonconvergence_is_returned_as_status_not_exception(initial_snake,monkeypatch):
    def fake_minimize(objective,x0,**kwargs):
        return SimpleNamespace(x=x0.copy(),fun=objective(x0),success=False,
                               message="STOP: EVALUATION LIMIT",nit=0,nfev=7)
    monkeypatch.setattr(optimizer_module, "minimize", fake_minimize)
    result = LBFGSBSnakeOptimizer().minimize(initial_snake,QuadraticEnergy(),maxiter=1)
    assert result.success is False
    assert result.scipy_result.nfev == 7
    assert "LIMIT" in result.scipy_result.message
    np.testing.assert_array_equal(result.points()[[0,-1]], initial_snake.points[[0,-1]])


@pytest.mark.parametrize("bad_x", ["wrong-shape", "nonfinite"])
def test_invalid_scipy_coordinates_are_rejected(initial_snake,monkeypatch,bad_x):
    def fake_minimize(objective,x0,**kwargs):
        x = x0[:-1] if bad_x == "wrong-shape" else np.full_like(x0, np.nan)
        return SimpleNamespace(x=x,fun=1.,success=False,message="error",nit=0,nfev=1)
    monkeypatch.setattr(optimizer_module,"minimize",fake_minimize)
    with pytest.raises(ValueError, match="SciPy returned invalid"):
        LBFGSBSnakeOptimizer().minimize(initial_snake,QuadraticEnergy())


def test_invalid_scipy_final_energy_is_rejected(initial_snake,monkeypatch):
    def fake_minimize(objective,x0,**kwargs):
        return SimpleNamespace(x=x0.copy(),fun=np.inf,success=False,
                               message="error",nit=0,nfev=1)
    monkeypatch.setattr(optimizer_module,"minimize",fake_minimize)
    with pytest.raises(ValueError, match="non-finite final energy"):
        LBFGSBSnakeOptimizer().minimize(initial_snake,QuadraticEnergy())


def test_energy_history_records_initial_and_final_values(initial_snake,monkeypatch):
    def fake_minimize(objective,x0,**kwargs):
        initial = objective(x0)
        kwargs["callback"](SimpleNamespace(fun=initial/2))
        return SimpleNamespace(x=x0.copy(),fun=initial/4,success=False,
                               message="limit",nit=1,nfev=10)
    monkeypatch.setattr(optimizer_module,"minimize",fake_minimize)
    result = LBFGSBSnakeOptimizer().minimize(initial_snake,QuadraticEnergy())
    np.testing.assert_allclose(result.energies, [2.,1.,.5])


def test_callback_reports_nonzero_evaluations(initial_snake, capfd, monkeypatch):
    # A deterministic solver double exercises the real objective and callback.
    # It avoids depending on whether SciPy chooses to call back on a particular run.
    def fake_minimize(objective, x0, **kwargs):
        for count in (2, 3):
            for _ in range(count):
                value = objective(x0)
            kwargs["callback"](SimpleNamespace(fun=value))
        return SimpleNamespace(x=x0.copy(), fun=value, success=True,
                               message="ok", nit=2, nfev=5)

    monkeypatch.setattr(optimizer_module, "minimize", fake_minimize)
    result = LBFGSBSnakeOptimizer().minimize(initial_snake, QuadraticEnergy())
    import re
    counters = [int(n) for n in re.findall(r"nfev=(\d+)", capfd.readouterr().out)]
    assert len(counters) == 2
    assert counters[0] >= 2
    assert counters[1] - counters[0] == 3
    assert result.scipy_result.nfev == 5


def test_result_stores_validated_energy_array(initial_snake):
    from vessel_reconstruction.methods.snake_method.optimizer import SnakeOptimizationResult
    from scipy.optimize import OptimizeResult

    result = SnakeOptimizationResult(initial_snake, [2., 1.], True,
                                     OptimizeResult(success=True))
    assert isinstance(result.energies, np.ndarray)
    np.testing.assert_array_equal(result.energies, [2., 1.])
    assert isinstance(result.result(), OptimizeResult)
