import numpy as np
import pytest
import sympy as sp
from scipy.integrate import solve_ivp

from audi_integrate import sample_on_square_boundary

IC = [1, 3]
DOMAIN_SIZE = 0.05


@pytest.fixture(scope="session")
def lv():
    """Lotka-Volterra system: symbolic equations plus a numeric right-hand side."""
    t = sp.Symbol("t")
    x1 = sp.Function("x1")(t)
    x2 = sp.Function("x2")(t)
    f = [2 * x1 * (1 - x2), -x2 * (1 - x1)]
    eqs = [sp.lambdify((x1, x2), eq, modules="numpy") for eq in f]
    rhs = lambda time, y: np.array([eq(y[0], y[1]) for eq in eqs])
    return {"t": t, "x_vec": [x1, x2], "f": f, "rhs": rhs}


def mc_endpoints(rhs, t_end, n=100, seed=2):
    """True solutions at t_end for n initial conditions on the boundary of the initial box.
    The boundary of the box maps to the boundary of its image, so it is the hardest place to enclose.
    All samples go through one solve_ivp call."""
    starts = sample_on_square_boundary(IC, DOMAIN_SIZE, n_samples_mc=n, rng=np.random.default_rng(seed))
    m = starts.shape[1]
    sol = solve_ivp(
        lambda time, y: rhs(time, y.reshape(2, m)).ravel(),
        (0.0, t_end), starts.ravel(), rtol=1e-12, atol=1e-12,
    )
    return sol.y[:, -1].reshape(2, m)


def assert_encloses(tms, points):
    """Every true endpoint lies inside its Taylor model's enclosure."""
    for tm, values in zip(tms, points):
        outside = [v for v in values if not tm.is_elem(v)]
        assert not outside, f"{len(outside)} of {len(values)} points outside the enclosure"
