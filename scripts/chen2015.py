from pyaudi import gdual_double as gdual
from pyaudi import exp, log, cbrt
from pyaudi import taylor_model, int_d
import numpy as np
import copy
import math
from mpmath import iv
import matplotlib.pyplot as plt

from general_derivative import *
from plotting_functions import *

import sympy as sp
from sympy_test import generate_time_derivatives_recursive

#################################################
## Generate nth order derivatives for function ##
#################################################

t = sp.Symbol("t")
x = sp.Function("x")(t)
y = sp.Function("y")(t)

dxdt = 1 + y
dydt = -(x**2)

f = [dxdt, dydt]
order = 4
derivatives, lambdified_derivatives = generate_time_derivatives_recursive(f, [x, y], t, order)

################################
## Do Taylor integration step ##
################################


def int_d_to_pyint(i):
    return iv.mpf([i.lower, i.upper])


def pyint_to_int_d(i):
    return int_d(i.a, i.b)


step_size = 0.02
t_initial = 0
t_final = 20 * step_size

exp_point_x = {"x": 0}
exp_point_y = {"y": 0}
rem_bound = int_d(0.0, 0.0)
domain_x = {"x": int_d(-1.0, 1.0)}
domain_y = {"y": int_d(-0.5, 0.5)}

gd_x = gdual(exp_point_x["x"], "x", order)  # Centered at 0.0, called "x1", to order 5
gd_y = gdual(exp_point_y["y"], "y", order)  # Centered at 0.0, called "x1", to order 5
T_x = taylor_model(gd_x, rem_bound, exp_point_x, domain_x)
T_y = taylor_model(gd_y, rem_bound, exp_point_y, domain_y)


def get_nth_derivative(o, var, T_x, T_y, derivatives=lambdified_derivatives):
    return derivatives[(var, o)](T_x, T_y)


def propagate_tm_validated(T_x0, T_y0, t_i, t_ip1):

    ss = t_ip1 - t_i  # Get step size
    order = T_x0.order - 2  # Get order of Taylor poly, -1 for 0th index, -1 for k+1th entry
    assert T_x0.order == T_y0.order
    # TODO: THere are two choices here:
    # 1. We perform the arithmetic with TMs, and then add the time component to the final TM.
    # 2. We perform the arithmetic with Taylor polynomials only, saving the remainder bound of the
    # state, and then add the time related component to the originally saved remainder bound of the
    # TM in the previous step
    # I think 1. is better, because during the creation of the expansion you might be multiplying
    # objects which may result in truncation, which would be inaccurate unless you use Taylor models
    T_x = T_x0
    T_y = T_y0
    for o in range(1, order):
        T_x += 1 / math.factorial(o) * get_nth_derivative(o, x, T_x, T_y) * ss**o
        T_y += 1 / math.factorial(o) * get_nth_derivative(o, y, T_x, T_y) * ss**o

    # For my understanding; you would fill in xi here, but the nth derivative of the function only
    # has x or y, not t, and so you would never substitute that in, rather only the initial TM
    # domain
    # xi_x = t_i + ss * int_d(0, 1) # Equivalent to xi, but formulated with int_d(0, 1)

    # Get k+1th term for remainder bound
    nth_der_tm_x = get_nth_derivative(order + 1, x, T_x0, T_y0)
    bounds_nth_der_tm_x = int_d_to_pyint(nth_der_tm_x.get_bounds()) + int_d_to_pyint(
        nth_der_tm_x.rem_bound
    )
    nth_der_tm_y = get_nth_derivative(order + 1, y, T_x0, T_y0)
    bounds_nth_der_tm_y = int_d_to_pyint(nth_der_tm_y.get_bounds()) + int_d_to_pyint(
        nth_der_tm_y.rem_bound
    )
    remainder_time_component_x = (
        1 / math.factorial(order + 1) * bounds_nth_der_tm_x * ss ** (order + 1)
    )
    remainder_time_component_y = (
        1 / math.factorial(order + 1) * bounds_nth_der_tm_y * ss ** (order + 1)
    )

    # Add k+1th time rem bound to existing bound
    T_x.rem_bound = pyint_to_int_d(int_d_to_pyint(T_x.rem_bound) + remainder_time_component_x)
    T_y.rem_bound = pyint_to_int_d(int_d_to_pyint(T_x.rem_bound) + remainder_time_component_y)

    return T_x, T_y


# Now we loop over time and perform the Taylor integration
time_history = np.linspace(t_initial, t_final, int((t_final - t_initial) / step_size) + 1)
tm_d = {}
tm_d[time_history[0]] = (T_x, T_y)
for it in range(len(time_history) - 1):
    t_i = time_history[it]
    t_ip1 = time_history[it + 1]
    T_xp1, T_yp1 = propagate_tm_validated(T_x, T_y, t_i, t_ip1)
    tm_d[time_history[it + 1]] = (T_xp1, T_yp1)

    T_x = T_xp1
    T_y = T_yp1

plot = True
if plot:
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    for it in range(len(time_history) - 1):
        tm_x, tm_y = tm_d[time_history[it]]
        plot_n_to_2_solution_enclosure(tm_x, tm_y, ax=ax)
    plt.show()
