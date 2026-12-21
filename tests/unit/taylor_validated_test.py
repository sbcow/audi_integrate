"""Validated Taylor integration: one step (propagate_validated_step) and fixed-step runs
(propagate_tm_validated). Enclosures are checked pointwise against exact solutions."""

import numpy as np
import pytest
from pyaudi import int_d
from scipy.integrate import solve_ivp

from audi_integrate import generate_time_derivatives_recursive, propagate_tm_validated, propagate_validated_step
from audi_integrate.val_int import _initial_tms
from helpers import (
    DOMAIN_SIZE,
    IC,
    assert_encloses,
    assert_pointwise_encloses,
    mc_endpoints,
    symbols,
)

H = 0.1


def decay(t_order):
    """x' = -x: exact x0 * exp(-t)."""
    t, (x,) = symbols("x")
    _, lam = generate_time_derivatives_recursive([-x], [x], t, t_order + 1)
    return [x], lam


# --- one step --------------------------------------------------------------------------------


@pytest.mark.parametrize("ho", [True, False])
@pytest.mark.parametrize("x0", [1.0, -1.0])  # negative states used to deflate the first guess
def test_step_encloses_exact_solution(ho, x0):
    x_vec, lam = decay(4)
    tms = _initial_tms(x_vec, [x0], 4, 0.2, int_d(0.0, 0.0))
    out = propagate_validated_step(tms, 0.0, H, lam, ho=ho, t_order=4)
    assert_pointwise_encloses(out, ["x"], [x0], 0.2, lambda p: p * np.exp(-H))


def test_step_returns_enclosure_over_the_whole_step():
    x_vec, lam = decay(4)
    tms = _initial_tms(x_vec, [1.0], 4, 0.2, int_d(0.0, 0.0))
    out, (B,) = propagate_validated_step(tms, 0.0, H, lam, t_order=4, return_enclosure=True)
    assert len(out) == 1
    for x0 in (0.9, 1.1):
        for s in np.linspace(0, H, 11):
            assert B.lower <= x0 * np.exp(-s) <= B.upper


def test_step_does_not_change_its_input():
    x_vec, lam = decay(4)
    tms = _initial_tms(x_vec, [1.0], 4, 0.2, int_d(0.0, 0.0))
    before = (tms[0].tpol.constant_cf, tms[0].rem_bound.lower, tms[0].rem_bound.upper)
    propagate_validated_step(tms, 0.0, H, lam, t_order=4)
    assert (tms[0].tpol.constant_cf, tms[0].rem_bound.lower, tms[0].rem_bound.upper) == before


def test_step_with_interval_input():
    """Plain intervals instead of Taylor models: the result is an interval enclosing every solution."""
    _, lam = decay(3)
    (out,) = propagate_validated_step(np.array([int_d(0.9, 1.1)]), 0.0, H, lam, t_order=3)
    assert out.lower <= 0.9 * np.exp(-H) and 1.1 * np.exp(-H) <= out.upper


def test_step_needs_t_order_for_intervals():
    _, lam = decay(3)
    with pytest.raises(RuntimeError, match="t_order is not specified"):
        propagate_validated_step(np.array([int_d(0.9, 1.1)]), 0.0, H, lam)


def test_step_t_order_defaults_to_taylor_model_order():
    x_vec, lam = decay(3)
    tms = _initial_tms(x_vec, [1.0], 3, 0.2, int_d(0.0, 0.0))
    a = propagate_validated_step(tms, 0.0, H, lam)
    b = propagate_validated_step(tms, 0.0, H, lam, t_order=3)
    assert a[0].tpol.constant_cf == b[0].tpol.constant_cf


def test_step_rejects_mixed_orders():
    t, (x1, x2) = symbols("x1", "x2")
    _, lam = generate_time_derivatives_recursive([x2, -x1], [x1, x2], t, 4)
    tms = np.array([_initial_tms([x1], [1.0], 2, 0.1, int_d(0, 0))[0], _initial_tms([x2], [0.0], 3, 0.1, int_d(0, 0))[0]])
    with pytest.raises(RuntimeError, match="order of the Taylor models is not equal"):
        propagate_validated_step(tms, 0.0, H, lam)


@pytest.mark.xfail(strict=True, reason="known bug: a box that grows to inf passes the subset check (inf <= inf)")
def test_step_fails_past_blow_up():
    """x' = x^2 from x0 = 1 blows up at t = 1, so a step of 2 has no enclosure."""
    t, (x,) = symbols("x")
    _, lam = generate_time_derivatives_recursive([x**2], [x], t, 4)
    tms = _initial_tms([x], [1.0], 3, 0.1, int_d(0, 0))
    with pytest.raises(RuntimeError, match="No inclusion could be found"):
        propagate_validated_step(tms, 0.0, 2.0, lam, t_order=3)


# --- fixed-step propagation --------------------------------------------------------------------


@pytest.mark.parametrize("t_order", [2, 4, 6])
@pytest.mark.parametrize("ho", [True, False])
def test_propagation_encloses_exact_rotation(rot, t_order, ho):
    th = [0.0, 0.1, 0.2]
    tm_d = propagate_tm_validated(rot["f"], rot["x_vec"], rot["t"], [1.0, 0.0], t_order, 4, th, 0.1, ho=ho)
    assert tm_d.shape == (3, 2)
    assert_pointwise_encloses(tm_d[-1], ["x1", "x2"], [1.0, 0.0], 0.1, lambda p: rot["exact"](p, 0.2))


@pytest.mark.parametrize("ho", [True, False])
def test_propagation_encloses_exact_rotation_over_many_steps(rot, ho):
    """From the second step on the state carries a remainder; x2' = -x1 negates it."""
    ic, th = [1.0, 0.5], list(np.linspace(0.0, 0.5, 6))
    tm_d = propagate_tm_validated(rot["f"], rot["x_vec"], rot["t"], ic, 4, 4, th, 0.1, ho=ho)
    for j in range(1, len(th)):
        assert_pointwise_encloses(tm_d[j], ["x1", "x2"], ic, 0.1, lambda p: rot["exact"](p, th[j]))


def test_propagation_encloses_exact_sin_over_many_steps():
    """x' = sin(x), exact x = 2 atan(tan(x0/2) e^t). Uses sin of a Taylor model with a remainder."""
    import sympy as sp

    t, (x,) = symbols("x")
    th = list(np.linspace(0.0, 0.5, 6))
    tm_d = propagate_tm_validated([sp.sin(x)], [x], t, [0.0], 4, 4, th, 0.05)
    for j in range(1, len(th)):
        assert_pointwise_encloses(
            tm_d[j], ["x"], [0.0], 0.05, lambda p: [2 * np.arctan(np.tan(p[0] / 2) * np.exp(th[j]))]
        )


def test_propagation_encloses_lotka_volterra_pointwise(lv):
    """Lotka-Volterra has no closed form, so compare with a high-precision numerical solution for
    every starting point. (Its boxes have enough slack that the old pyaudi negation bug did not break
    them; the rotation and sin tests are the ones that catch that bug.)"""
    th = list(np.linspace(0.0, 0.2, 5))
    tm_d = propagate_tm_validated(lv["f"], lv["x_vec"], lv["t"], IC, 4, 4, th, DOMAIN_SIZE)

    def exact(p):
        sol = solve_ivp(lv["rhs"], (0.0, th[-1]), p, rtol=1e-13, atol=1e-14)
        return sol.y[:, -1]

    assert_pointwise_encloses(tm_d[-1], ["x1", "x2"], IC, DOMAIN_SIZE, exact, n=50, tol=1e-11)


def test_propagation_first_row_is_initial_box(rot):
    tm_d = propagate_tm_validated(rot["f"], rot["x_vec"], rot["t"], [1.0, 0.0], 3, 3, [0.0, 0.1], 0.1)
    assert [tm.tpol.constant_cf for tm in tm_d[0]] == [1.0, 0.0]
    assert tm_d[0, 0].domain["x1"].upper == pytest.approx(1.05)


def test_propagation_lotka_volterra_monte_carlo(lv):
    th = list(np.linspace(0.0, 0.2, 5))
    tm_d = propagate_tm_validated(lv["f"], lv["x_vec"], lv["t"], IC, 4, 4, th, DOMAIN_SIZE)
    assert_encloses(tm_d[-1], mc_endpoints(lv["rhs"], th[-1]))


def test_propagation_higher_time_order_is_more_accurate(lv):
    th = list(np.linspace(0.0, 0.2, 5))
    centre = {
        o: np.array([tm.tpol.constant_cf for tm in propagate_tm_validated(lv["f"], lv["x_vec"], lv["t"], IC, o, 4, th, DOMAIN_SIZE)[-1]])
        for o in (2, 4)
    }
    exact = mc_endpoints(lv["rhs"], th[-1], n=4, ds=0.0)[:, 0]
    assert np.linalg.norm(centre[4] - exact) < np.linalg.norm(centre[2] - exact) < 1e-2


def test_propagation_variable_order_does_not_matter(lv):
    """Listing the variables as [x2, x1] gives the same answer as [x1, x2]."""
    x1, x2 = lv["x_vec"]
    th = [0.0, 0.05, 0.1]
    a = propagate_tm_validated(lv["f"], [x1, x2], lv["t"], IC, 4, 4, th, DOMAIN_SIZE)
    b = propagate_tm_validated(lv["f"][::-1], [x2, x1], lv["t"], IC[::-1], 4, 4, th, DOMAIN_SIZE)
    centre = lambda row: [tm.tpol.constant_cf for tm in row]
    assert np.allclose(centre(a[-1]), centre(b[-1])[::-1])


def test_propagation_stops_when_remainder_is_meaningless():
    """x' = x^2 from x0 = 1 approaches blow-up at t = 1; the run must stop with an error, not
    return a box that carries no information."""
    t, (x,) = symbols("x")
    th = list(np.linspace(0.0, 0.95, 20))
    with pytest.raises(RuntimeError):
        propagate_tm_validated([x**2], [x], t, [1.0], 3, 3, th, 0.1)
