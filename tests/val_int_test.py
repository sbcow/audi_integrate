import numpy as np
import pytest
from scipy.integrate import solve_ivp

from audi_integrate import propagate_tm_validated
from conftest import IC, DOMAIN_SIZE, mc_endpoints, assert_encloses

T_ORDERS = [2, 4, 6]
TH = list(np.linspace(0.0, 0.5, 11))


@pytest.fixture(scope="module")
def results(lv):
    """Taylor-model history per time order, computed once for all tests in this file."""
    return {
        t_order: propagate_tm_validated(lv["f"], lv["x_vec"], lv["t"], IC, t_order, 4, TH, DOMAIN_SIZE)
        for t_order in T_ORDERS
    }


def test_center_point(lv, results):
    """The centre of the Taylor models follows the true trajectory, more closely for higher time orders."""
    exact = solve_ivp(lv["rhs"], (TH[0], TH[-1]), IC, t_eval=TH, rtol=1e-13, atol=1e-13).y.T
    errors = [
        np.linalg.norm([[tm.tpol.constant_cf for tm in row] for row in results[o]] - exact, axis=1)
        for o in T_ORDERS
    ]
    for lower, higher in zip(errors, errors[1:]):
        assert (higher <= lower).all()
    assert (errors[-1] < 1e-6).all()


@pytest.mark.parametrize("t_order", T_ORDERS)
def test_monte_carlo_inclusion(lv, results, t_order):
    assert_encloses(results[t_order][-1], mc_endpoints(lv["rhs"], TH[-1]))


def test_variable_order_does_not_matter(lv):
    """Listing the variables as [x2, x1] gives the same answer as [x1, x2]."""
    x1, x2 = lv["x_vec"]
    th = TH[:3]
    a = propagate_tm_validated(lv["f"], [x1, x2], lv["t"], IC, 4, 4, th, DOMAIN_SIZE)
    b = propagate_tm_validated(lv["f"][::-1], [x2, x1], lv["t"], IC[::-1], 4, 4, th, DOMAIN_SIZE)
    centre = lambda row: [tm.tpol.constant_cf for tm in row]
    assert np.allclose(centre(a[-1]), centre(b[-1])[::-1])
