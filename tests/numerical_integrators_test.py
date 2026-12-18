import numpy as np
import pytest

from audi_integrate import euler, rk4_t, rk78_t

TH = np.linspace(0, 2 * np.pi, 30)


@pytest.mark.parametrize("solver, tol", [(euler, 0.3), (rk4_t, 1e-5), (rk78_t, 1e-12)])
def test_accuracy_non_autonomous(solver, tol):
    """y' = cos(t), y(0) = 0, exact y = sin(t). Uses t, so wrong stage times are caught."""
    y = solver(lambda t, y: np.cos(t), 0.0, np.array([0.0]), TH)
    assert np.max(np.abs(y[:, 0].astype(float) - np.sin(TH))) < tol


@pytest.mark.parametrize("solver", [euler, rk4_t, rk78_t])
def test_integer_initial_conditions_not_truncated(solver):
    th = np.linspace(0, 1, 101)
    y = solver(lambda t, y: -0.5 * y, 0.0, np.array([1, 3]), th)
    assert np.allclose(y[-1].astype(float), np.exp(-0.5) * np.array([1, 3]), rtol=1e-2)
