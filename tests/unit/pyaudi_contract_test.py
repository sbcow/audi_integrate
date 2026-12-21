"""What audi_integrate relies on from pyaudi: every Taylor-model (TM) and interval operation must
return a valid enclosure. A failure here invalidates the "validated" results of the whole package,
so these are checked directly. Negation, scalar - tm, scalar / tm and the elementary functions
needed the remainder fixes on audi's feature/tm_valid_int branch (Dec 2026)."""

import numpy as np
import pytest
from pyaudi import gdual_double as gdual, int_d, taylor_model


R = 0.025  # half-width of the domain


def X(x0=0.3, order=4, rem=(0.0, 0.0)):
    return taylor_model(gdual(x0, "x", order), int_d(*rem), {"x": x0}, {"x": int_d(x0 - R, x0 + R)})


def worst_margin(tm, f, x0=0.3, rem=(0.0, 0.0)):
    """Smallest distance of the true f(x0 + d + q) to the TM's bounds, over the domain d and the
    input remainder q. Negative means the TM is not an enclosure."""
    w = np.inf
    for d in np.linspace(-R, R, 101):
        v = tm.tpol.evaluate({"dx": d})
        for q in (rem[0], 0.0, rem[1]):
            e = f(x0 + d + q)
            w = min(w, e - (v + tm.rem_bound.lower), (v + tm.rem_bound.upper) - e)
    return w


REM = (-1e-6, 2e-6)

OPERATIONS = {
    "sum": (lambda t: t + t * 0.5 + 1.0, lambda v: 1.5 * v + 1.0),
    "scalar times": (lambda t: -2.0 * t, lambda v: -2.0 * v),
    "tm minus tm": (lambda t: t - 0.5 * t, lambda v: 0.5 * v),
    "tm minus scalar": (lambda t: t - 1.0, lambda v: v - 1.0),
    "scalar minus tm": (lambda t: 1.0 - t, lambda v: 1.0 - v),
    "product": (lambda t: t * t * t, lambda v: v**3),
    "power": (lambda t: t**5, lambda v: v**5),
    "scalar over tm": (lambda t: 1.0 / (t + 1.0), lambda v: 1.0 / (v + 1.0)),
}


@pytest.mark.parametrize("name", OPERATIONS)
def test_arithmetic_without_input_remainder(name):
    op, f = OPERATIONS[name]
    assert worst_margin(op(X()), f) >= -1e-15


@pytest.mark.parametrize("name", OPERATIONS)
def test_arithmetic_with_input_remainder(name):
    op, f = OPERATIONS[name]
    assert worst_margin(op(X(rem=REM)), f, rem=REM) >= -1e-15


def test_truncation_goes_into_the_remainder():
    """Order-1 TM of x*x: the dropped dx^2 term must show up in the remainder."""
    tm = X(order=1) * X(order=1)
    assert tm.rem_bound.upper >= R**2 - 1e-15
    assert worst_margin(tm, lambda v: v * v) >= -1e-15


@pytest.mark.parametrize("fn", ["sin", "cos", "exp"])
def test_elementary_functions_without_input_remainder(fn):
    assert worst_margin(getattr(X(), fn)(), getattr(np, fn)) >= -1e-15


def test_unary_minus_negates_the_remainder():
    neg = -X(rem=(1.0, 2.0))
    assert (neg.rem_bound.lower, neg.rem_bound.upper) == (-2.0, -1.0)


@pytest.mark.parametrize("fn", ["sin", "cos", "exp"])
def test_elementary_functions_keep_the_input_remainder(fn):
    assert worst_margin(getattr(X(rem=REM), fn)(), getattr(np, fn), rem=REM) >= -1e-15


@pytest.mark.parametrize("lo, hi", [(-0.1, 0.1), (0.4, 0.6), (-0.3, -0.1)])
def test_interval_functions_are_rigorous(lo, hi):
    xs = np.linspace(lo, hi, 1001)
    iv = int_d(lo, hi)
    for f, image in [(np.sin, np.sin(np.array([iv], dtype=object))[0]),
                     (np.cos, np.cos(np.array([iv], dtype=object))[0]),
                     (np.square, iv**2), (lambda v: v * v, iv * iv), (np.negative, -iv)]:
        v = f(xs)
        assert image.lower <= v.min() + 1e-15 and v.max() <= image.upper + 1e-15


def test_get_bounds_encloses_the_polynomial():
    tm = X(order=4).sin() * X(order=4)
    b = tm.get_bounds()
    vals = [tm.tpol.evaluate({"dx": d}) for d in np.linspace(-R, R, 201)]
    assert b.lower <= min(vals) and max(vals) <= b.upper
