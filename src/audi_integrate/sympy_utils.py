import sympy as sp
import numpy as np

def generate_time_derivatives_recursive(f, variables, t, max_order):
    """
    Generate symbolically all time derivatives up to arbitrary order recursively. This does NOT do automatic differentiation, or create an abstract syntax tree.
    """
    # Ensure f is a list of SymPy expressions
    if isinstance(f, sp.Expr):
        f = [f]

    # Number of equations must match the number of variables
    assert len(f) == len(variables)

    # Initialize derivatives dictionary
    # derivatives = np.empty((len(variables), max_order+1), dtype=object)
    # lambdified_derivatives = np.empty((len(variables), max_order+1), dtype=object)
    derivatives = {}
    lambdified_derivatives = {}

    # Fill in 0th and 1st order derivatives
    for it, var in enumerate(variables):
        derivatives[0, var.name] = var
        lambdified_derivatives[0, var.name] = sp.lambdify(
            tuple(variables),  # Inputs: x(t), y(t)
            var,   # Output: derivative expression
            modules='numpy'    # Use NumPy for numerical evaluation
        )
        derivatives[1, var.name] = f[it]
        lambdified_derivatives[1, var.name] = sp.lambdify(
            tuple(variables),  # Inputs: x(t), y(t)
            f[it],   # Output: derivative expression
            modules='numpy'    # Use NumPy for numerical evaluation
        )

    # Compute higher-order derivatives
    for order in range(2, max_order + 1):
        for it, var in enumerate(variables):
            # Get the previous derivative
            prev_derivative = derivatives[order - 1, var.name]
            # Compute the next derivative
            next_derivative = sp.diff(prev_derivative, t)
            # Substitute all previously computed derivatives
            for prev_order in range(1, order):
                for jt, v in enumerate(variables):
                    # Replace Derivative(v, t, prev_order) with its explicit form
                    next_derivative = next_derivative.subs(
                        sp.Derivative(v, t, prev_order), derivatives[prev_order, v.name]
                    )
            derivatives[order, var.name] = next_derivative
            lambdified_derivatives[order, var.name] = sp.lambdify(
                tuple(variables),  # Inputs: x(t), y(t)
                next_derivative,   # Output: derivative expression
                modules='numpy'    # Use NumPy for numerical evaluation
            )

    return derivatives, lambdified_derivatives


def get_lambdified_expr(f, variables: tuple):
    """
    Takes a system of equations symbolically and retrieves the lambdified expression.
    """

    if not isinstance(f, list):
        f = [f]
    return sp.lambdify(
        variables, f, modules="numpy"  # Inputs: x(t), y(t)  # Use NumPy for numerical evaluation
    )
