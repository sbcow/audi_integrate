"""Shared test systems and checks. Imported by tests in tests/unit and tests/perf."""

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from audi_integrate import sample_on_square_boundary

# Lotka-Volterra set-up used across the repository's scripts
IC = [1, 3]
DOMAIN_SIZE = 0.05


def symbols(*names):
    t = sp.Symbol("t")
    return t, [sp.Function(n)(t) for n in names]


def lotka_volterra():
    """x1' = 2 x1 (1 - x2), x2' = -x2 (1 - x1): symbolic equations plus a numeric right-hand side."""
    t, (x1, x2) = symbols("x1", "x2")
    f = [2 * x1 * (1 - x2), -x2 * (1 - x1)]
    eqs = [sp.lambdify((x1, x2), eq, modules="numpy") for eq in f]
    rhs = lambda time, y: np.array([eq(y[0], y[1]) for eq in eqs])
    return {"t": t, "x_vec": [x1, x2], "f": f, "rhs": rhs}


def rotation():
    """x1' = x2, x2' = -x1. Linear, so the exact solution is known for every starting point."""
    t, (x1, x2) = symbols("x1", "x2")
    rhs = lambda time, y: np.array([y[1], -y[0]])
    exact = lambda p, T: np.array(
        [p[0] * np.cos(T) + p[1] * np.sin(T), -p[0] * np.sin(T) + p[1] * np.cos(T)]
    )
    return {"t": t, "x_vec": [x1, x2], "f": [x2, -x1], "rhs": rhs, "exact": exact}


def mc_endpoints(rhs, t_end, n=100, seed=2, ic=IC, ds=DOMAIN_SIZE):
    """True solutions at t_end for n starting points on the boundary of the initial box.
    The boundary of the box maps to the boundary of its image, so it is the hardest place to enclose.
    All samples go through one solve_ivp call."""
    starts = sample_on_square_boundary(ic, ds, n_samples_mc=n, rng=np.random.default_rng(seed))
    m = starts.shape[1]
    sol = solve_ivp(
        lambda time, y: rhs(time, y.reshape(2, m)).ravel(),
        (0.0, t_end), starts.ravel(), rtol=1e-12, atol=1e-12,
    )
    return sol.y[:, -1].reshape(2, m)


def assert_encloses(tms, points):
    """Every true endpoint lies inside the range (bounds + remainder) of its Taylor model."""
    for tm, values in zip(tms, points):
        outside = [v for v in values if not tm.is_elem(v)]
        assert not outside, f"{len(outside)} of {len(values)} points outside the enclosure"


def tm_value_bounds(tm, point):
    """Interval [p(x0) + rem.lower, p(x0) + rem.upper] of a Taylor model at the starting point x0.
    point maps variable name -> starting value; variables the model does not use are ignored."""
    v = tm.tpol.evaluate({"d" + s: point[s] - tm.exp_point[s] for s in tm.tpol.symbol_set})
    return v + tm.rem_bound.lower, v + tm.rem_bound.upper


def assert_pointwise_encloses(tms, names, ic, ds, exact, n=200, seed=0, tol=1e-13):
    """For random starting points x0 in the initial box, the exact solution exact(x0) lies inside each
    Taylor model evaluated at x0. Much stricter than assert_encloses, which only checks the whole range."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        p = np.asarray(ic, float) + rng.uniform(-ds / 2, ds / 2, len(ic))
        point = dict(zip(names, p))
        for i, (tm, e) in enumerate(zip(tms, exact(p))):
            lo, hi = tm_value_bounds(tm, point)
            assert lo - tol <= e <= hi + tol, f"component {i}: {e} not in [{lo}, {hi}] for x0 = {p}"
