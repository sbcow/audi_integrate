import sympy as sp
from pyaudi import gdual_double as gdual
from pyaudi import taylor_model, int_d
import math

def integrate(f : list, var):
    """
    Function to integrate a system of equations with Taylor models
    """
    if not all([isinstance(it, taylor_model) for it in f]):
        raise RuntimeError
    for eq in f:
        eq.integrate(var)

    return f


def picard(f, init_cond : list, var : str, n_it : int):
    """
    Function to perform picard iteration on a system of equations

    @param f A Lambda expression taking all the vars and outputting all the outputs
    """

    x0 = init_cond
    g_x = x0
    for it in range(n_it):
        g_xp1 = x0 + integrate(f(g_x), var)
        g_x = g_xp1

# def get_nth_derivative(o, var, T_x1, T_x2, derivatives):
#     """
#     This function works for specifically formatted derivative dictionary with keys of form
#     (variable, order).
#     """
#     return derivatives[(var, o)](T_x1, T_x2)

def propagate_tm_validated_old(T_x10, T_x20, t_i, t_ip1, derivatives):
    r"""
    This function has the mistake that it assumes that since \xi \in [t_k, t_{k+1}, then f(\xi) would be just f(x), and not f(x(\xi)). This results in something horribly wrong.
    """

    # Get nth derivative
    nth_deriv = lambda o, var, T_x1, T_x2: derivatives[(var, o)](T_x1, T_x2)

    ss = t_ip1 - t_i  # Get step size
    order = T_x10.order # Get order of Taylor poly
    assert T_x10.order == T_x20.order
    # TODO: There are two choices here:
    # 1. We perform the arithmetic with TMs, and then add the time component to the final TM.
    # 2. We perform the arithmetic with Taylor polynomials only, saving the remainder bound of the
    # state, and then add the time related component to the originally saved remainder bound of the
    # TM in the previous step
    # I think 1. is better, because during the creation of the expansion you might be multiplying
    # objects which may result in truncation, which would be inaccurate unless you use Taylor models
    T_x1 = T_x10
    T_x2 = T_x20
    for o in range(1, order):
        T_x1 += 1 / math.factorial(o) * nth_deriv(o, 0, T_x1, T_x2) * ss**o
        T_x2 += 1 / math.factorial(o) * nth_deriv(o, 1, T_x1, T_x2) * ss**o

    # For my understanding; you would fill in xi here, but the nth derivative of the function only
    # has x or y, not t, and so you would never substitute that in, rather only the initial TM
    # domain
    # xi_x = t_i + ss * int_d(0, 1) # Equivalent to xi, but formulated with int_d(0, 1)

    # Get k+1th term for remainder bound
    nth_der_tm_x1 = get_nth_derivative(order + 1, x1, T_x10, T_x20)
    bounds_nth_der_tm_x1 = int_d_to_pyint(nth_der_tm_x1.get_bounds()) + int_d_to_pyint(
        nth_der_tm_x1.rem_bound
    )
    nth_der_tm_x2 = get_nth_derivative(order + 1, x2, T_x10, T_x20)
    bounds_nth_der_tm_x2 = int_d_to_pyint(nth_der_tm_x2.get_bounds()) + int_d_to_pyint(
        nth_der_tm_x2.rem_bound
    )
    remainder_time_component_x1 = (
        1 / math.factorial(order + 1) * bounds_nth_der_tm_x1 * ss ** (order + 1)
    )
    remainder_time_component_x2 = (
        1 / math.factorial(order + 1) * bounds_nth_der_tm_x2 * ss ** (order + 1)
    )

    # Add k+1th time rem bound to existing bound
    T_x1.rem_bound = pyint_to_int_d(int_d_to_pyint(T_x1.rem_bound) + remainder_time_component_x1)
    T_x2.rem_bound = pyint_to_int_d(int_d_to_pyint(T_x1.rem_bound) + remainder_time_component_x2)

    return T_x1, T_x2

def propagate_taylor(T_x10, T_x20, t_i, t_ip1, derivatives):
    """
    This function only does Taylor propagation without remainder, for validation purposes, with Taylor model objects.
    """
    # Get nth derivative
    nth_deriv = lambda o, var, T_x1, T_x2: derivatives[var, o](T_x1, T_x2)

    ss = t_ip1 - t_i  # Get step size
    order = T_x10.order # Get order of Taylor poly
    assert T_x10.order == T_x20.order

    T_x1 = T_x10
    T_x2 = T_x20
    for o in range(1, order):
        T_x1 += 1 / math.factorial(o) * nth_deriv(o, 0, T_x1, T_x2) * ss**o
        T_x2 += 1 / math.factorial(o) * nth_deriv(o, 1, T_x1, T_x2) * ss**o

    return T_x1, T_x2

def propagate_taylor_gdual(gd_x10, gd_x20, t_i, t_ip1, derivatives):
    """
    This function only does Taylor propagation without remainder, for validation purposes, with gdual objects.
    """
    # Get nth derivative
    nth_deriv = lambda o, var, gd_x1, gd_x2: derivatives[var, o](gd_x1, gd_x2)

    ss = t_ip1 - t_i  # Get step size
    order = gd_x10.order # Get order of Taylor poly
    assert gd_x10.order == gd_x20.order

    gd_x1 = gd_x10
    gd_x2 = gd_x20
    for o in range(1, order):
        gd_x1 += 1 / math.factorial(o) * nth_deriv(o, 0, gd_x10, gd_x20) * ss**o
        gd_x2 += 1 / math.factorial(o) * nth_deriv(o, 1, gd_x10, gd_x20) * ss**o

    return gd_x1, gd_x2

# def check_is_subset(set1 : list, set2 : list):
#     """
#     This function checks if an orthogonal sequence of intervals is a subseteq of another orthogonal
#     sequence of intervals
#
#     @params
#     set1 : list[iv.mpf]
#     set2 : list[iv.mpf]
#
#     @returns
#     bool
#     """
#     assert len(set1) == len(set2)
#     
#     return [int_1].all(

def propagate_tm_validated_new(T_x10, T_x20, t_i, t_ip1, derivatives):
    # Get nth derivative
    nth_deriv = lambda o, var, T_x1, T_x2: derivatives[(var, o)](T_x1, T_x2)

    ss = t_ip1 - t_i  # Get step size
    order = T_x10.order # Get order of Taylor poly
    assert T_x10.order == T_x20.order
    T_x1 = T_x10
    T_x2 = T_x20
    for o in range(1, order):
        T_x1 += 1 / math.factorial(o) * nth_deriv(o, 0, T_x1, T_x2) * ss**o
        T_x2 += 1 / math.factorial(o) * nth_deriv(o, 1, T_x1, T_x2) * ss**o

    # Process of inflating remainder guess B_j+1 = B(X_k) + [0, h] * f(B_j) and B_j+1 \subseteq B_j

    # Get k+1th term for remainder bound
    nth_der_tm_x1 = get_nth_derivative(order + 1, x1, T_x10, T_x20)
    bounds_nth_der_tm_x1 = int_d_to_pyint(nth_der_tm_x1.get_bounds()) + int_d_to_pyint(
        nth_der_tm_x1.rem_bound
    )
    nth_der_tm_x2 = get_nth_derivative(order + 1, x2, T_x10, T_x20)
    bounds_nth_der_tm_x2 = int_d_to_pyint(nth_der_tm_x2.get_bounds()) + int_d_to_pyint(
        nth_der_tm_x2.rem_bound
    )
    remainder_time_component_x1 = (
        1 / math.factorial(order + 1) * bounds_nth_der_tm_x1 * ss ** (order + 1)
    )
    remainder_time_component_x2 = (
        1 / math.factorial(order + 1) * bounds_nth_der_tm_x2 * ss ** (order + 1)
    )

    # Add k+1th time rem bound to existing bound
    T_x1.rem_bound = pyint_to_int_d(int_d_to_pyint(T_x1.rem_bound) + remainder_time_component_x1)
    T_x2.rem_bound = pyint_to_int_d(int_d_to_pyint(T_x1.rem_bound) + remainder_time_component_x2)

    return T_x1, T_x2
