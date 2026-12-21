import pytest
import sympy as sp

from audi_integrate import generate_time_derivatives_recursive
from helpers import symbols


def test_time_derivatives_of_sin():
    """x' = sin(x): x'' = sin(x)cos(x), x''' = sin(x)cos(2x)."""
    t, (x,) = symbols("x")
    derivatives, lambdified = generate_time_derivatives_recursive([sp.sin(x)], [x], t, 3)

    assert sp.simplify(derivatives[2, "x"] - sp.sin(x) * sp.cos(x)) == 0
    assert sp.simplify(derivatives[3, "x"] - sp.sin(x) * sp.cos(2 * x)) == 0
    assert abs(lambdified[2, "x"](0.7) - sp.sin(0.7) * sp.cos(0.7)) < 1e-14


def test_single_expression_is_accepted():
    t, (x,) = symbols("x")
    derivatives, _ = generate_time_derivatives_recursive(-x, [x], t, 2)
    assert derivatives[2, "x"] == x


def test_orders_zero_and_one():
    t, (x1, x2) = symbols("x1", "x2")
    f = [x2, -x1]
    derivatives, lambdified = generate_time_derivatives_recursive(f, [x1, x2], t, 1)
    assert derivatives[0, "x1"] == x1 and derivatives[1, "x1"] == x2
    assert lambdified[0, "x2"](3.0, 4.0) == 4.0  # identity
    assert lambdified[1, "x2"](3.0, 4.0) == -3.0


def test_coupled_second_derivative():
    """Lotka-Volterra: x1'' follows from the chain rule through both equations."""
    t, (x1, x2) = symbols("x1", "x2")
    f1, f2 = 2 * x1 * (1 - x2), -x2 * (1 - x1)
    derivatives, lambdified = generate_time_derivatives_recursive([f1, f2], [x1, x2], t, 2)

    expected = 2 * f1 * (1 - x2) - 2 * x1 * f2
    assert sp.simplify(derivatives[2, "x1"] - expected) == 0
    assert abs(lambdified[2, "x1"](1.0, 3.0) - float(expected.subs({x1: 1.0, x2: 3.0}))) < 1e-12


def test_keys_cover_every_order_and_variable():
    t, (x1, x2) = symbols("x1", "x2")
    derivatives, lambdified = generate_time_derivatives_recursive([x2, -x1], [x1, x2], t, 4)
    expected = {(o, v) for o in range(5) for v in ("x1", "x2")}
    assert set(derivatives) == expected == set(lambdified)


def test_equation_count_must_match_variables():
    t, (x1, x2) = symbols("x1", "x2")
    with pytest.raises(AssertionError):
        generate_time_derivatives_recursive([x2], [x1, x2], t, 2)
