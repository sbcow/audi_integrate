"""Picard-operator validated integration: the Picard iteration itself, one validated step, and runs."""

import math

import numpy as np
import pytest
from pyaudi import gdual_double as gdual, int_d, taylor_model

from audi_integrate import picard, propagate_tm_validated_picard, propagate_validated_step_picard
from audi_integrate.val_int import _initial_tms
from helpers import DOMAIN_SIZE, IC, assert_encloses, assert_pointwise_encloses, mc_endpoints, symbols

H = 0.1


def time_tm(h):
    return taylor_model(gdual(0.0, "t", 1), int_d(0.0, 0.0), {"t": 0.0}, {"t": int_d(0.0, h)})


def test_picard_iterates_are_exponential_partial_sums():
    """x' = x: n Picard iterations from x0 give x0 * sum_{k<=n} t^k / k!."""
    t, (x,) = symbols("x")
    tms = _initial_tms([x], [1.0], 6, 0.2, int_d(0.0, 0.0))
    for n in (1, 2, 3):
        (g,) = picard(lambda time, y: np.array([y[0]]), tms, time_tm(H), n)
        for dx, s in [(0.0, 0.05), (0.1, 0.1), (-0.1, 0.02)]:
            partial = sum(s**k / math.factorial(k) for k in range(n + 1))
            assert g.tpol.evaluate({"dx": dx, "dt": s}) == pytest.approx((1.0 + dx) * partial, rel=1e-12)


@pytest.mark.xfail(strict=True, raises=TypeError, reason="known bug: a gdual int_var is turned into its name, which taylor_model.integrate rejects")
def test_picard_accepts_gdual_variable():
    t, (x,) = symbols("x")
    tms = _initial_tms([x], [1.0], 4, 0.2, int_d(0.0, 0.0))
    (a,) = picard(lambda time, y: np.array([y[0]]), tms, time_tm(H), 2)
    (b,) = picard(lambda time, y: np.array([y[0]]), tms, gdual(0.0, "t", 1), 2)
    assert a.tpol.evaluate({"dx": 0.1, "dt": 0.05}) == pytest.approx(b.tpol.evaluate({"dx": 0.1, "dt": 0.05}))


def test_picard_rejects_zero_iterations():
    with pytest.raises(RuntimeError, match="n_it cannot be 0"):
        picard(lambda time, y: y, [], time_tm(H), 0)


@pytest.mark.parametrize("x0", [1.0, -1.0])
def test_validated_step_encloses_exact_solution(x0):
    t, (x,) = symbols("x")
    tms = _initial_tms([x], [x0], 4, 0.2, int_d(0.0, 0.0))
    out = propagate_validated_step_picard(lambda time, y: np.array([-y[0]]), tms, t, 0.0, H)
    assert "t" not in out[0].tpol.symbol_set  # time is substituted at the end of the step
    assert_pointwise_encloses(out, ["x"], [x0], 0.2, lambda p: p * np.exp(-H))


def test_validated_step_fails_past_blow_up():
    t, (x,) = symbols("x")
    tms = _initial_tms([x], [1.0], 3, 0.1, int_d(0.0, 0.0))
    with pytest.raises(RuntimeError, match="No inclusion found"):
        propagate_validated_step_picard(lambda time, y: np.array([y[0] ** 2]), tms, t, 0.0, 2.0)


def test_propagation_encloses_exact_rotation(rot):
    th = [0.0, 0.05, 0.1]
    tm_d = propagate_tm_validated_picard(rot["rhs"], rot["x_vec"], rot["t"], [1.0, 0.0], 5, th, 0.1)
    assert tm_d.shape == (3, 2)
    assert_pointwise_encloses(tm_d[-1], ["x1", "x2"], [1.0, 0.0], 0.1, lambda p: rot["exact"](p, 0.1))


def test_propagation_encloses_exact_rotation_over_many_steps(rot):
    ic, th = [1.0, 0.5], list(np.linspace(0.0, 0.25, 6))
    tm_d = propagate_tm_validated_picard(rot["rhs"], rot["x_vec"], rot["t"], ic, 5, th, 0.1)
    for j in range(1, len(th)):
        assert_pointwise_encloses(tm_d[j], ["x1", "x2"], ic, 0.1, lambda p: rot["exact"](p, th[j]))


@pytest.mark.parametrize("x0", [0.0, 0.5])
def test_propagation_encloses_exact_sin_over_many_steps(x0):
    """x' = sin(x), exact x = 2 atan(tan(x0/2) e^t): sin of a Taylor model that carries a remainder."""
    t, (x,) = symbols("x")
    th = list(np.linspace(0.0, 0.2, 5))
    tm_d = propagate_tm_validated_picard(lambda time, y: np.array([y[0].sin()]), [x], t, [x0], 5, th, 0.05)
    for j in range(1, len(th)):
        assert_pointwise_encloses(
            tm_d[j], ["x"], [x0], 0.05, lambda p: [2 * np.arctan(np.tan(p[0] / 2) * np.exp(th[j]))]
        )


def test_propagation_encloses_exact_exp_over_many_steps():
    """x' = exp(-x), exact x = log(exp(x0) + t): exp and negation of Taylor models with a remainder."""
    t, (x,) = symbols("x")
    th = list(np.linspace(0.0, 0.2, 5))
    tm_d = propagate_tm_validated_picard(lambda time, y: np.array([(-y[0]).exp()]), [x], t, [0.3], 5, th, 0.05)
    for j in range(1, len(th)):
        assert_pointwise_encloses(tm_d[j], ["x"], [0.3], 0.05, lambda p: [np.log(np.exp(p[0]) + th[j])])


def test_propagation_lotka_volterra_monte_carlo(lv):
    th = list(np.linspace(0.0, 0.05, 6))
    tm_d = propagate_tm_validated_picard(lv["rhs"], lv["x_vec"], lv["t"], IC, 4, th, DOMAIN_SIZE, n_it=20)
    assert tm_d.shape == (len(th), 2)
    assert_encloses(tm_d[-1], mc_endpoints(lv["rhs"], th[-1]))
