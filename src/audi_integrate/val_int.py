import sympy as sp
from pyaudi import gdual_double as gdual
from pyaudi import taylor_model, int_d
import math
import numpy as np


def integrate(f: list, var):
    """
    Function to integrate a system of equations with Taylor models
    """
    if not all([isinstance(it, taylor_model) for it in f]):
        raise RuntimeError
    for eq in f:
        eq.integrate(var)

    return f


def picard(f, init_cond: list, var: str, n_it: int):
    """
    Function to perform picard iteration on a system of equations

    @param f A Lambda expression taking all the vars and outputting all the outputs
    """

    x0 = init_cond
    g_x = x0
    for it in range(n_it):
        g_xp1 = x0 + integrate(f(g_x), var)
        g_x = g_xp1


def propagate_taylor(x10, x20, t_i, t_ip1, derivatives, t_order):
    """
    This function only does Taylor propagation without remainder, for validation purposes, with Taylor model objects.
    """
    # Get nth derivative
    nth_deriv = lambda o, var, x1, x2: derivatives[var, o](x1, x2)

    ss = t_ip1 - t_i  # Get step size

    x1 = x10
    x2 = x20
    for o in range(1, t_order + 1):
        x1 += 1 / math.factorial(o) * nth_deriv(o, 0, x10, x20) * ss**o
        x2 += 1 / math.factorial(o) * nth_deriv(o, 1, x10, x20) * ss**o

    return x1, x2


def propagate_taylor_gdual(gd_x10, gd_x20, t_i, t_ip1, derivatives):
    """
    This function only does Taylor propagation without remainder, for validation purposes, with gdual objects.
    """
    # Get nth derivative
    nth_deriv = lambda o, var, gd_x1, gd_x2: derivatives[var, o](gd_x1, gd_x2)

    ss = t_ip1 - t_i  # Get step size
    order = gd_x10.order  # Get order of Taylor poly
    assert gd_x10.order == gd_x20.order

    gd_x1 = gd_x10
    gd_x2 = gd_x20
    for o in range(1, order + 1):
        gd_x1 += 1 / math.factorial(o) * nth_deriv(o, 0, gd_x10, gd_x20) * ss**o
        gd_x2 += 1 / math.factorial(o) * nth_deriv(o, 1, gd_x10, gd_x20) * ss**o

    return gd_x1, gd_x2


def check_is_subset(set1: list, set2: list):
    """
    This function checks if an orthogonal sequence of intervals is a subseteq of another orthogonal
    sequence of intervals

    @params
    set1 : list[int_d]
    set2 : list[int_d]

    @returns
    bool
    """
    assert len(set1) == len(set2)

    return all([int1.is_subset(int2) for (int1, int2) in zip(set1, set2)])


def propagate_tm_validated(T_x10, T_x20, t_i, t_ip1, derivatives, eps=0.01, n_it=5,
                           t_order=None):
    """
    Function that propagates a 2-dimensional system of ODEs from an initial time step to the next
    time step.
    """
    # If time order not specified, then make equal to order of Taylor model
    if t_order is None:
        t_order = T_x10.order

    # Get nth derivative
    nth_deriv = lambda o, var, T_x1, T_x2: derivatives[var, o](T_x1, T_x2)

    # Define step size
    ss = t_ip1 - t_i  # Get step size
    T_x1 = T_x10
    T_x2 = T_x20

    # Loop over orders, adding Taylor terms
    for o in range(1, t_order + 1):
        T_x1 += 1 / math.factorial(o) * nth_deriv(o, 0, T_x10, T_x20) * ss**o
        T_x2 += 1 / math.factorial(o) * nth_deriv(o, 1, T_x10, T_x20) * ss**o

    ### Process of inflating remainder guess B_j+1 = B(X_k) + [0, h] * f(B_j) and B_j+1 \subseteq B_j ###

    # Define initial guess for inclusion bound B(x(t))
    T_x10_bounds = T_x10.get_bounds() + T_x10.rem_bound
    T_x20_bounds = T_x20.get_bounds() + T_x20.rem_bound
    B_0_x1 = T_x10_bounds + int_d(0, ss) * nth_deriv(1, 0, T_x10_bounds, T_x20_bounds)
    B_0_x2 = T_x20_bounds + int_d(0, ss) * nth_deriv(1, 1, T_x10_bounds, T_x20_bounds)

    # Inflate slightly
    inflated_bound = lambda eps_var: int_d((1 - eps) * eps_var.lower, (1 + eps) * eps_var.upper)

    B_0_x1 = inflated_bound(B_0_x1)
    B_0_x2 = inflated_bound(B_0_x2)

    B_j_x1 = B_0_x1
    B_j_x2 = B_0_x2

    for it in range(n_it):
        # Get B_j+1
        # TODO Check if changing this to include remainder bound fixes problem (I don't think so,
        # but it was a bug)
        B_jp1_x1 = T_x10_bounds + int_d(0, ss) * nth_deriv(1, 0, B_j_x1, B_j_x2)
        B_jp1_x2 = T_x20_bounds + int_d(0, ss) * nth_deriv(1, 1, B_j_x1, B_j_x2)

        # Inclusion check
        check1 = B_jp1_x1.is_subset(B_j_x1)
        check2 = B_jp1_x2.is_subset(B_j_x2)
        if check1 and check2:
            B_x1 = B_j_x1
            B_x2 = B_j_x2
            break

        if it == n_it - 1:
            raise RuntimeError(
                f"No inclusion could be found after {n_it} iterations. Try a smaller time step, or a higher order (or more iterations)"
            )

        B_j_x1 = B_jp1_x1
        B_j_x2 = B_jp1_x2

    # Get k+1th term for remainder bound
    remainder_time_component_x1 = (
        1 / math.factorial(t_order + 1) * nth_deriv(t_order + 1, 0, B_x1, B_x2) * ss ** (t_order + 1)
    )
    remainder_time_component_x2 = (
        1 / math.factorial(t_order + 1) * nth_deriv(t_order + 1, 1, B_x1, B_x2) * ss ** (t_order + 1)
    )

    # Add k+1th time rem bound to existing bound
    T_x1.rem_bound += remainder_time_component_x1
    T_x2.rem_bound += remainder_time_component_x2

    return T_x1, T_x2


def propagate_validated(x10, x20, t_i, t_ip1, derivatives, eps=0.01, n_it=5, order=2):
    """
    Function that propagates a 2-dimensional system of ODEs from an initial time step to the next
    time step.
    """
    # Get nth derivative
    nth_deriv = lambda o, var, obj1, obj2: derivatives[(var, o)](obj1, obj2)

    # Define step size
    ss = t_ip1 - t_i  # Get step size

    # For now we assert that the orders of both Taylor models are the same, else it would have been
    # less clear which order comes out (in this case when TMs are multiplied the higher order
    # prevails
    if isinstance(x10, taylor_model) or isinstance(x20, taylor_model):
        order = x10.order  # Get order of Taylor poly
        assert x10.order == x20.order
    # Set constant of Taylor series expansion over time
    x1 = x10
    x2 = x20

    # Loop over orders, adding Taylor terms
    for o in range(1, order + 1):
        x1 += 1 / math.factorial(o) * nth_deriv(o, 0, x10, x20) * ss**o
        x2 += 1 / math.factorial(o) * nth_deriv(o, 1, x10, x20) * ss**o

    ### Process of inflating remainder guess B_j+1 = B(X_k) + [0, h] * f(B_j) and B_j+1 \subseteq B_j ###

    # Define initial guess for inclusion bound B(x(t))
    # If x10, x20 are intervals, rather than Taylor models, than they are themselves the range of
    # that variable
    x10_bounds = x10 if not isinstance(x10, taylor_model) else x10.get_bounds() + x10.rem_bound
    x20_bounds = x20 if not isinstance(x20, taylor_model) else x20.get_bounds() + x20.rem_bound
    B_0_x1 = x10_bounds + int_d(0, ss) * nth_deriv(1, 0, x10_bounds, x20_bounds)
    B_0_x2 = x20_bounds + int_d(0, ss) * nth_deriv(1, 1, x10_bounds, x20_bounds)

    # Inflate slightly
    inflated_bound = lambda eps_var: int_d((1 - eps) * eps_var.lower, (1 + eps) * eps_var.upper)
    B_0_x1 = inflated_bound(B_0_x1)
    B_0_x2 = inflated_bound(B_0_x2)

    # Set iterator for enclosure bounds
    B_j_x1 = B_0_x1
    B_j_x2 = B_0_x2

    # Iterate with Picard-Lindelof operator to obtain enclosure
    for it in range(n_it):
        # Get B_j+1
        B_jp1_x1 = x10_bounds + int_d(0, ss) * nth_deriv(1, 0, B_j_x1, B_j_x2)
        B_jp1_x2 = x20_bounds + int_d(0, ss) * nth_deriv(1, 1, B_j_x1, B_j_x2)

        # Inclusion check
        check1 = B_jp1_x1.is_subset(B_j_x1)
        check2 = B_jp1_x2.is_subset(B_j_x2)
        if check1 and check2:
            B_x1 = B_j_x1
            B_x2 = B_j_x2
            break

        # Check number of iterations
        if it == n_it - 1:
            raise RuntimeError(
                f"No inclusion could be found after {n_it} iterations. Try a smaller time step, or a higher order (or more iterations)"
            )

        B_j_x1 = B_jp1_x1
        B_j_x2 = B_jp1_x2

    # Fill in enclosure bound for B(x(t)) in k+1th term to get time component.
    remainder_time_component_x1 = (
        1 / math.factorial(order + 1) * nth_deriv(order + 1, 0, B_x1, B_x2) * ss ** (order + 1)
    )
    remainder_time_component_x2 = (
        1 / math.factorial(order + 1) * nth_deriv(order + 1, 1, B_x1, B_x2) * ss ** (order + 1)
    )

    # Add k+1th time rem bound to existing bound
    if isinstance(x1, taylor_model):
        x1.rem_bound += remainder_time_component_x1
        x2.rem_bound += remainder_time_component_x2
    else:
        x1 += remainder_time_component_x1  # We just add the remainder bound uncertainty to the interval
        x2 += remainder_time_component_x2

    return x1, x2


# def propagate_tm_validated_adaptive(
#     T_x10, T_x20, t_i, t_ip1, derivatives, eps=0.01, n_it=5
# ):
#     """
#     Function that propagates a 2-dimensional system of ODEs from an initial time step to the next
#     time step, and computes an estimate for the next time step.
#     """
#     # Get nth derivative
#     nth_deriv = lambda o, var, T_x1, T_x2: derivatives[(var, o)](T_x1, T_x2)
#
#     ss = t_ip1 - t_i  # Get step size
#     order = T_x10.order  # Get order of Taylor poly
#     assert T_x10.order == T_x20.order
#     T_x1 = T_x10
#     T_x2 = T_x20
#     for o in range(1, order + 1):
#         T_x1 += 1 / math.factorial(o) * nth_deriv(o, 0, T_x10, T_x20) * ss**o
#         T_x2 += 1 / math.factorial(o) * nth_deriv(o, 1, T_x10, T_x20) * ss**o
#
#     # Process of inflating remainder guess B_j+1 = B(X_k) + [0, h] * f(B_j) and B_j+1 \subseteq B_j
#     B_0_x1 = (T_x10.get_bounds() + T_x10.rem_bound) + int_d(0, ss) * nth_deriv(
#         1, 0, (T_x10.get_bounds() + T_x10.rem_bound), (T_x20.get_bounds() + T_x20.rem_bound)
#     )
#     B_0_x2 = (T_x20.get_bounds() + T_x20.rem_bound) + int_d(0, ss) * nth_deriv(
#         1, 1, (T_x10.get_bounds() + T_x10.rem_bound), (T_x20.get_bounds() + T_x20.rem_bound)
#     )
#
#     # Inflate slightly
#     inflated_bound = lambda eps_var: int_d((1 - eps) * eps_var.lower, (1 + eps) * eps_var.upper)
#
#     B_0_x1 = inflated_bound(B_0_x1)
#     B_0_x2 = inflated_bound(B_0_x2)
#
#     B_j_x1 = B_0_x1
#     B_j_x2 = B_0_x2
#
#     for it in range(n_it):
#         # Get B_j+1
#         B_jp1_x1 = T_x10.get_bounds() + int_d(0, ss) * nth_deriv(1, 0, B_j_x1, B_j_x2)
#         B_jp1_x2 = T_x20.get_bounds() + int_d(0, ss) * nth_deriv(1, 1, B_j_x1, B_j_x2)
#
#         # Inclusion check
#         check1 = B_jp1_x1.is_subset(B_j_x1)
#         check2 = B_jp1_x2.is_subset(B_j_x2)
#         if check1 and check2:
#             B_x1 = B_j_x1
#             B_x2 = B_j_x2
#             break
#
#         if it == n_it-1 and not check1 and not check2:
#             raise RuntimeError(
#                 f"No inclusion could be found after {n_it} iterations. Try a smaller time step, or a higher order (or more iterations)"
#             )
#
#         B_j_x1 = B_jp1_x1
#         B_j_x2 = B_jp1_x2
#
#     # Get k+1th term for remainder bound
#     remainder_time_component_x1 = (
#         1 / math.factorial(order + 1) * nth_deriv(order + 1, 0, B_x1, B_x2) * ss ** (order + 1)
#     )
#     remainder_time_component_x2 = (
#         1 / math.factorial(order + 1) * nth_deriv(order + 1, 1, B_x1, B_x2) * ss ** (order + 1)
#     )
#
#     # Add k+1th time rem bound to existing bound
#     T_x1.rem_bound += remainder_time_component_x1
#     T_x2.rem_bound += remainder_time_component_x2
#
#     return T_x1, T_x2
