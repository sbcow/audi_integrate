import sympy as sp

from audi_integrate import generate_time_derivatives_recursive


def test_time_derivatives_of_sin():
    """x' = sin(x): x'' = sin(x)cos(x), x''' = sin(x)cos(2x)."""
    t = sp.Symbol("t")
    x = sp.Function("x")(t)
    derivatives, lambdified = generate_time_derivatives_recursive([sp.sin(x)], [x], t, 3)

    assert sp.simplify(derivatives[2, "x"] - sp.sin(x) * sp.cos(x)) == 0
    assert sp.simplify(derivatives[3, "x"] - sp.sin(x) * sp.cos(2 * x)) == 0
    assert abs(lambdified[2, "x"](0.7) - sp.sin(0.7) * sp.cos(0.7)) < 1e-14
