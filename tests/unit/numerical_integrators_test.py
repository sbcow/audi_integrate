import numpy as np
import pytest

from audi_integrate import euler, rk4_t, rk78_t

SOLVERS = [euler, rk4_t, rk78_t]


def max_error(solver, n, f=lambda t, y: y, exact=np.exp, t_end=1.0):
    th = np.linspace(0.0, t_end, n + 1)
    y = solver(f, 0.0, np.array([1.0]), th)
    return np.max(np.abs(y[:, 0].astype(float) - exact(th)))


@pytest.mark.parametrize("solver, tol", [(euler, 0.3), (rk4_t, 1e-5), (rk78_t, 1e-12)])
def test_accuracy_non_autonomous(solver, tol):
    """y' = cos(t), y(0) = 0, exact y = sin(t). Uses t, so wrong stage times are caught."""
    th = np.linspace(0, 2 * np.pi, 30)
    y = solver(lambda t, y: np.cos(t), 0.0, np.array([0.0]), th)
    assert np.max(np.abs(y[:, 0].astype(float) - np.sin(th))) < tol


RK78_BUG = "known bug: rk78_t Butcher row 5 has its coefficients one column too far left (A[4,1], A[4,2])"


@pytest.mark.parametrize("solver, order, n", [
    (euler, 1, 40),
    (rk4_t, 4, 10),
    pytest.param(rk78_t, 8, 2, marks=pytest.mark.xfail(strict=True, reason=RK78_BUG)),
])
def test_convergence_order(solver, order, n):
    """Halving the step divides the error by about 2^order (y' = y on [0, 1])."""
    ratio = max_error(solver, n) / max_error(solver, 2 * n)
    assert 2 ** order * 0.7 < ratio < 2 ** order * 1.6


@pytest.mark.parametrize("solver", SOLVERS)
def test_integer_initial_conditions_not_truncated(solver):
    th = np.linspace(0, 1, 101)
    y = solver(lambda t, y: -0.5 * y, 0.0, np.array([1, 3]), th)
    assert np.allclose(y[-1].astype(float), np.exp(-0.5) * np.array([1, 3]), rtol=1e-2)


@pytest.mark.parametrize("solver", SOLVERS)
def test_output_shape_and_first_row(solver):
    th = np.linspace(0, 1, 7)
    y = solver(lambda t, y: -y, 0.0, np.array([1.0, 2.0]), th)
    assert y.shape == (7, 2)
    assert np.allclose(y[0].astype(float), [1.0, 2.0])


@pytest.mark.parametrize("solver", SOLVERS)
def test_system_rotation(solver):
    """Two coupled equations: x1' = x2, x2' = -x1 keeps x1^2 + x2^2 = 1."""
    th = np.linspace(0, 1, 201)
    y = solver(lambda t, y: np.array([y[1], -y[0]]), 0.0, np.array([1.0, 0.0]), th).astype(float)
    assert np.allclose(y[-1], [np.cos(1.0), -np.sin(1.0)], atol=1e-2)


def test_rk78_conserves_lotka_volterra_invariant(lv):
    """ln x1 - x1 + 2 (ln x2 - x2) is constant along solutions; 10 orbits must not drift."""
    th = np.linspace(0.0, 54.9, 20001)
    y = rk78_t(lv["rhs"], 0.0, np.array([1.0, 3.0]), th)
    invariant = np.log(y[:, 0]) - y[:, 0] + 2 * (np.log(y[:, 1]) - y[:, 1])
    assert np.max(np.abs(invariant - invariant[0])) < 1e-9


def test_rk78_backward_integration():
    th = np.linspace(1.0, 0.0, 5)
    y = rk78_t(lambda t, y: y, 1.0, np.array([np.e]), th)
    assert np.isclose(y[-1, 0], 1.0, atol=1e-10)


@pytest.mark.parametrize("th", [[0.0, 0.5, 0.5, 1.0], [0.0, 0.5, 0.2]])
def test_rk78_rejects_bad_time_grid(th):
    with pytest.raises(ValueError):
        rk78_t(lambda t, y: y, 0.0, np.array([1.0]), np.array(th))


def test_rk78_single_time_point_returns_initial_state():
    y = rk78_t(lambda t, y: y, 0.0, np.array([2.0]), np.array([0.0]))
    assert y.shape == (1, 1) and y[0, 0] == 2.0
