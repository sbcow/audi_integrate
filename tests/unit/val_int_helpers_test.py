"""Small helpers in val_int.py: Taylor-model set-up, derivative lookup and step-size control."""

import numpy as np
import pytest
from pyaudi import gdual_double as gdual, int_d, taylor_model

from audi_integrate import generate_time_derivatives_recursive, get_interval_full
from audi_integrate.val_int import (
    _enclosure_of_difference,
    _initial_tms,
    _var_names,
    enforce_ss,
    get_nth_deriv,
    initial_step_size,
    last_n_at_most,
    propose_step_size,
    remainder_meaningless,
    state_magnitude,
    tot_tol,
)
import sympy as sp

from helpers import symbols, tm_value_bounds


def tm_1d(name="x", x0=0.0, ds=1.0, order=2, rem=(0.0, 0.0)):
    return taylor_model(
        gdual(x0, name, order), int_d(*rem), {name: x0}, {name: int_d(x0 - ds / 2, x0 + ds / 2)}
    )


# --- set-up --------------------------------------------------------------------------------


def test_initial_tms():
    t, x_vec = symbols("a", "b")
    tms = _initial_tms(x_vec, [1.0, -2.0], 3, 0.2, int_d(-1e-3, 1e-3))
    assert len(tms) == 2
    for tm, name, x0 in zip(tms, ["a", "b"], [1.0, -2.0]):
        assert tm.tpol.symbol_set == [name]
        assert tm.exp_point == {name: x0}
        assert tm.domain[name].lower == pytest.approx(x0 - 0.1)
        assert tm.domain[name].upper == pytest.approx(x0 + 0.1)
        assert tm.order == 3
        assert (tm.rem_bound.lower, tm.rem_bound.upper) == (-1e-3, 1e-3)
        assert tm.tpol.constant_cf == x0


def test_var_names_follow_definition_order_not_alphabet():
    t, (x2, x1) = symbols("x2", "x1")
    derivatives, _ = generate_time_derivatives_recursive([x1, -x2], [x2, x1], t, 2)
    assert _var_names(derivatives) == ["x2", "x1"]


def test_get_nth_deriv_returns_in_requested_order():
    t, (x1, x2) = symbols("x1", "x2")
    _, lam = generate_time_derivatives_recursive([x2, -x1], [x1, x2], t, 2)
    assert list(get_nth_deriv(1, ["x1", "x2"], lam, 3.0, 4.0)) == [4.0, -3.0]
    assert list(get_nth_deriv(1, ["x2", "x1"], lam, 3.0, 4.0)) == [-3.0, 4.0]
    assert list(get_nth_deriv(2, ["x1", "x2"], lam, 3.0, 4.0)) == [-3.0, -4.0]


def test_get_interval_full():
    assert get_interval_full([int_d(0, 1), int_d(-2, 3)]) == "[0.0, 1.0]\n[-2.0, 3.0]"


def test_enclosure_of_difference_uses_only_the_image_remainder():
    """(image - poly) keeps the image's remainder; the trial remainder on poly is not subtracted."""
    poly = tm_1d(rem=(5.0, 5.0))
    image = poly + 0.5
    image.rem_bound = int_d(-0.1, 0.1)
    (d,) = _enclosure_of_difference([image], [poly])
    assert (d.lower, d.upper) == pytest.approx((0.4, 0.6))


# --- step-size control ---------------------------------------------------------------------


def test_tot_tol():
    assert np.allclose(tot_tol(np.array([1.0, -10.0]), 1e-3, 1e-2), [0.011, 0.101])


def test_enforce_ss_clamps():
    assert enforce_ss(1e-9, 1e-6, 1.0) == 1e-6
    assert enforce_ss(5.0, 1e-6, 1.0) == 1.0
    assert enforce_ss(0.1, 1e-6, 1.0) == 0.1


def test_initial_step_size_formula_and_smallest_component():
    E0, k = np.array([1e-6, 1e-6]), 4
    nth = np.array([1.0, 100.0])
    expected = (1e-6 / ((k + 1) * 100.0)) ** (1 / k)
    assert initial_step_size(nth, E0, k) == pytest.approx(expected)


def test_initial_step_size_zero_derivative_is_infinite():
    """At an equilibrium the formula gives inf; the caller must clamp it with enforce_ss."""
    assert initial_step_size(np.array([0.0]), np.array([1e-12]), 5) == np.inf


def test_propose_step_size_formulas():
    """Eqs. (4.11) and (4.12) of Nedialkov, Jackson, Pryce (2001)."""
    E, h, err, k = np.array([1e-6]), 0.1, np.array([1e-8]), 5
    assert propose_step_size(E, h, err, k, accepted=False) == pytest.approx(h * (h * 1e-6 / 1e-8) ** 0.25)
    assert propose_step_size(E, h, err, k, accepted=True) == pytest.approx(
        0.9 * h * (0.5 * h * 1e-6 / 1e-8) ** 0.25
    )


def test_propose_step_size_direction_and_zero_error():
    E, h, k = np.array([1e-6]), 0.1, 5
    assert propose_step_size(E, h, np.array([1e-12]), k, accepted=True) > h  # small error: grow
    assert propose_step_size(E, h, np.array([1e-3]), k, accepted=False) < h  # large error: shrink
    assert propose_step_size(E, h, np.array([0.0]), k, accepted=True) == np.inf


def test_last_n_at_most():
    assert last_n_at_most([5, 1, 1, 1], 3, 1)
    assert not last_n_at_most([1, 1, 2], 3, 1)
    assert not last_n_at_most([1, 1], 3, 1)  # too short
    assert last_n_at_most([1 + 1e-12] * 3, 3, 1)  # rounding noise tolerated


def test_state_magnitude():
    tms = [tm_1d(x0=2.0, ds=1.0, order=1), tm_1d(name="y", x0=-3.0, ds=2.0, order=1)]
    assert np.allclose(state_magnitude(tms), [2.5, 4.0])


def test_remainder_meaningless():
    tms = [tm_1d(rem=(-0.5, 0.2)), tm_1d(name="y", rem=(-30.0, 0.0))]
    bad, rem, limit = remainder_meaningless(tms, np.array([1.0, 1.0]), abs_floor=0.0)
    assert bad and np.allclose(rem, [0.5, 30.0]) and np.allclose(limit, [10.0, 10.0])
    assert not remainder_meaningless(tms, np.array([1.0, 3.0]), abs_floor=0.0)[0]


def test_variable_step_with_a_derivative_that_is_identically_zero():
    """t as a state (t' = 1) has t'' = 0, which sympy returns as the number 0: the step-size control
    must still work (it used to fail reading the width of that number)."""
    from audi_integrate import propagate_tm_validated_vss

    t, (x, s) = symbols("x", "s")
    tm_d, th = propagate_tm_validated_vss([sp.cos(s), sp.Integer(1)], [x, s], t, [0.0, 0.0], 4, 3, 0.01, t0=0.0, tf=0.5)
    assert th[-1] == 0.5
    lo, hi = tm_value_bounds(tm_d[-1][0], {"x": 0.0, "s": 0.0})
    assert lo <= np.sin(0.5) <= hi
