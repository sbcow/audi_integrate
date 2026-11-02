'''
This example was taken from Berz (1998). It is not reproducible, because they don't mention initial
uncertainties, so it's without Taylor model initial conditions?

Next, Makino (1998) example.
'''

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

def int_d_to_pyint(i):
    return iv.mpf([i.lower, i.upper])

def pyint_to_int_d(i):
    return int_d(i.a, i.b)

order = 10
step_size = np.pi / 36
t_initial = 0
t_final = 2 * np.pi

exp_point_x = {"x": 1}
exp_point_y = {"y": 0}
rem_bound = int_d(0.0, 0.0)
domain_x = {"x": int_d(0.95, 1.05)}
domain_y = {"y": int_d(-0.05, 0.05)}

x = gdual(exp_point_x["x"], "x", order)  # Centered at 0.0, called "x1", to order 5
y = gdual(exp_point_y["y"], "y", order)  # Centered at 0.0, called "x1", to order 5
T_x = taylor_model(x, rem_bound, exp_point_x, domain_x)
T_y = taylor_model(y, rem_bound, exp_point_y, domain_y)

# System of ODEs
# dxdt = -y
# dydt = x

# Tree of elementary functions
u1 = x
u2 = y
u3 = -u2
dxdt = u3
dydt = u1

# du1dt_n = dxdt_n
# du2dt_n = dydt_n
# du3dt_n = nth_deriv_subtraction(0, du2dt_n)
# dxdt_np1 = du3dt_n
# dydt_np1 = du1dt_n

# # Define order 0 derivatives - TODO: These have to be symbolic, not defined to be initial conditions
# dxdt_n = T_x
# dydt_n = T_y
#
# # Define array to save derivatives in
# derivatives_db = {}
#
# # Loop over orders (to order+1 because we need it for remainder term)
# for o in range(order+1):
#     du1dt_n = dxdt_n
#     du2dt_n = dydt_n
#     du3dt_n = nth_deriv_subtraction(0, du2dt_n)
#     dxdt_np1 = du3dt_n
#     dydt_np1 = du1dt_n
#
#     # Collect derivatives in deriv_dict
#     derivatives_db[f"dxdt_{o}"] = dxdt_n
#     derivatives_db[f"dydt_{o}"] = dydt_n
#
#     # Set order n+1 > n
#     dxdt_n = deepcopy(dxdt_np1)
#     dydt_n = deepcopy(dydt_np1)


def get_nth_derivative(order, variable, x_val, y_val):
    if order == 1 and variable == "x":
        return -y_val
    elif order == 2 and variable == "x":
        return -x_val
    elif order == 3 and variable == "x":
        return y_val
    elif order == 4 and variable == "x":
        return x_val
    elif order == 5 and variable == "x":
        return -y_val
    elif order == 6 and variable == "x":
        return -x_val
    elif order == 7 and variable == "x":
        return y_val
    elif order == 8 and variable == "x":
        return x_val
    elif order == 9 and variable == "x":
        return -y_val
    elif order == 10 and variable == "x":
        return -x_val
    elif order == 1 and variable == "y":
        return x_val
    elif order == 2 and variable == "y":
        return -y_val
    elif order == 3 and variable == "y":
        return -x_val
    elif order == 4 and variable == "y":
        return y_val
    elif order == 5 and variable == "y":
        return x_val
    elif order == 6 and variable == "y":
        return -y_val
    elif order == 7 and variable == "y":
        return -x_val
    elif order == 8 and variable == "y":
        return y_val
    elif order == 9 and variable == "y":
        return x_val
    elif order == 10 and variable == "y":
        return -y_val
    else:
        raise RuntimeError


def propagate_tm_validated(x, y, t_i, t_ip1):

    ss = t_ip1 - t_i  # Get step size
    order = x.order - 2  # Get order of Taylor poly, -1 for 0th index, -1 for k+1th entry
    assert x.order == y.order
    # TODO: THere are two choices here:
    # 1. We perform the arithmetic with TMs, and then add the time component to the final TM.
    # 2. We perform the arithmetic with Taylor polynomials only, saving the remainder bound of the
    # state, and then add the time related component to the originally saved remainder bound of the
    # TM in the previous step
    # I think 1. is better, because during the creation of the expansion you might be multiplying
    # objects which may result in truncation, which would be inaccurate unless you use Taylor models
    T_x = x
    T_y = y
    for o in range(1, order):
        T_x += 1 / math.factorial(o) * get_nth_derivative(o, "x", x, y) * ss**o
        T_y += 1 / math.factorial(o) * get_nth_derivative(o, "y", x, y) * ss**o

    # For my understanding; you would fill in xi here, but the nth derivative of the function only
    # has x or y, not t, and so you would never substitute that in, rather only the initial TM
    # domain
    # xi_x = t_i + ss * int_d(0, 1) # Equivalent to xi, but formulated with int_d(0, 1)

    # Get k+1th term for remainder bound
    nth_der_tm_x = get_nth_derivative(order + 1, "x", x, y)
    bounds_nth_der_tm_x = int_d_to_pyint(nth_der_tm_x.get_bounds()) + int_d_to_pyint(
        nth_der_tm_x.rem_bound
    )
    nth_der_tm_y = get_nth_derivative(order + 1, "y", x, y)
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
time_history = np.linspace(t_initial, t_final, int((t_final - t_initial)/step_size)+1)
tm_d = {}
tm_d[time_history[0]] = (T_x, T_y)
for it in range(len(time_history)-1):
    t_i = time_history[it]
    t_ip1 = time_history[it + 1]
    T_xp1, T_yp1 = propagate_tm_validated(T_x, T_y, t_i, t_ip1)
    tm_d[time_history[it+1]] = (T_xp1, T_yp1)

    T_x = T_xp1
    T_y = T_yp1

plot = False
if plot:
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    for it in range(len(time_history)-1):
        tm_x, tm_y = tm_d[time_history[it]]
        plot_n_to_2_solution_enclosure(tm_x, tm_y, ax=ax)
    plt.show()
