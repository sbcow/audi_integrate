"""Long accuracy and enclosure runs on the Lotka-Volterra system (minutes each).
Run with: pytest -m perf"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from audi_integrate import (
    propagate_tm_validated,
    propagate_tm_validated_picard,
    propagate_tm_validated_vss,
    sample_domain,
)
from helpers import DOMAIN_SIZE, IC, assert_encloses, mc_endpoints

pytestmark = pytest.mark.perf

T_ORDERS = [2, 6, 10]
TH = list(np.linspace(0.0, 0.5, 11))


def interior_endpoints(rhs, t_end, n=1000, seed=3):
    starts = sample_domain(IC, DOMAIN_SIZE, n, rng=np.random.default_rng(seed))
    m = starts.shape[1]
    sol = solve_ivp(lambda t, y: rhs(t, y.reshape(2, m)).ravel(), (0.0, t_end), starts.ravel(), rtol=1e-12, atol=1e-12)
    return sol.y[:, -1].reshape(2, m)


@pytest.fixture(scope="module")
def high_order(lv):
    """About 5 minutes: t_order 10 dominates."""
    return {
        o: propagate_tm_validated(lv["f"], lv["x_vec"], lv["t"], IC, o, 4, TH, DOMAIN_SIZE) for o in T_ORDERS
    }


def test_centre_converges_with_time_order(lv, high_order):
    exact = solve_ivp(lv["rhs"], (TH[0], TH[-1]), IC, t_eval=TH, rtol=1e-13, atol=1e-13).y.T
    errors = [
        np.linalg.norm([[tm.tpol.constant_cf for tm in row] for row in high_order[o]] - exact, axis=1)
        for o in T_ORDERS
    ]
    for lower, higher in zip(errors, errors[1:]):
        assert (higher <= lower).all()
    assert (errors[-1] < 1e-10).all()


@pytest.mark.parametrize("t_order", T_ORDERS)
def test_high_order_encloses_1000_boundary_and_interior_samples(lv, high_order, t_order):
    final = high_order[t_order][-1]
    assert_encloses(final, mc_endpoints(lv["rhs"], TH[-1], n=1000))
    assert_encloses(final, interior_endpoints(lv["rhs"], TH[-1]))


def test_remainder_shrinks_with_time_order(high_order):
    width = {o: max(tm.rem_bound.upper - tm.rem_bound.lower for tm in high_order[o][-1]) for o in T_ORDERS}
    assert width[10] <= width[6] <= width[2]


def test_fixed_step_one_time_unit(lv):
    """20 steps of 0.05 at t_order 6: about 25 s."""
    th = list(np.linspace(0.0, 1.0, 21))
    tm_d = propagate_tm_validated(lv["f"], lv["x_vec"], lv["t"], IC, 6, 4, th, DOMAIN_SIZE)
    assert_encloses(tm_d[-1], mc_endpoints(lv["rhs"], th[-1], n=1000))
    assert_encloses(tm_d[-1], interior_endpoints(lv["rhs"], th[-1]))


def test_picard_repository_settings(lv):
    """The settings of scripts/lv_picard.py: order 8, 10 steps of 0.01, 20 iterations (about 30 s)."""
    th = list(np.linspace(0.0, 0.1, 11))
    tm_d = propagate_tm_validated_picard(lv["rhs"], lv["x_vec"], lv["t"], IC, 8, th, DOMAIN_SIZE, n_it=20)
    assert_encloses(tm_d[-1], mc_endpoints(lv["rhs"], th[-1], n=1000))
    assert_encloses(tm_d[-1], interior_endpoints(lv["rhs"], th[-1]))


@pytest.mark.parametrize("eps, tf", [(1e-8, 1.0), (1e-3, 2.0)])
def test_vss_longer_runs(lv, eps, tf):
    """Tight tolerance over one time unit (about 2 min) and a loose one over two (about 10 s)."""
    tm_d, th = propagate_tm_validated_vss(
        lv["f"], lv["x_vec"], lv["t"], IC, 4, 4, DOMAIN_SIZE, t0=0.0, tf=tf, eps_abs=eps, eps_rel=eps
    )
    assert th[-1] == tf
    assert_encloses(tm_d[-1], mc_endpoints(lv["rhs"], tf, n=1000))
    assert_encloses(tm_d[-1], interior_endpoints(lv["rhs"], tf))
