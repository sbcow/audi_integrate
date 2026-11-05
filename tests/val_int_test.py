from pyaudi import gdual_double as gdual
from pyaudi import exp, log, cbrt
from pyaudi import taylor_model, int_d
import numpy as np
import copy
import math
from mpmath import iv
import matplotlib.pyplot as plt
import matplotlib.colors as col
import seaborn as sns
from scipy.integrate import solve_ivp

import sympy as sp
from audi_integrate import *

##################################
## For propagating nominal traj ##
##################################


def eom_volterra(t, y):
    return np.array([2 * y[0] * (1 - y[1]), -1 * y[1] * (1 - y[0])])


# The initial conditions
ic = [1, 3]
initial_time = 0.0
final_time = 5.488138468035
domain_size = 0.05

#################################################
## Generate nth order derivatives for function ##
#################################################

t = sp.Symbol("t")
x1 = sp.Function("x1")(t)
x2 = sp.Function("x2")(t)

dx1dt = 2 * x1 * (1 - x2)
dx2dt = -x2 * (1 - x1)

f = [dx1dt, dx2dt]
time_orders = [2, 4, 10, 18]
state_histories = {}
for t_order in time_orders:
    _, lambdified_derivatives = generate_time_derivatives_recursive(
        f, [x1, x2], t, t_order + 1
    )  # order+1 so we can take the Lagrange remainder

    ################################
    ## Do Taylor integration step ##
    ################################

    step_size = 0.01
    t_initial = 0
    # t_final = 5.45
    t_final = 0.25

    # Get precise numerical solution
    y_num_viz = solve_ivp(
        eom_volterra, (t_initial, t_final), ic, method="RK45", rtol=1e-13, atol=1e-13
    )

    # time_history = np.linspace(t_initial, t_final, int((t_final - t_initial) / step_size) + 1)
    time_history = np.linspace(y_num_viz.t[0], y_num_viz.t[-1], 4)

    # We call the numerical integrator, this time it will compute on Taylor models
    # y = rk78_t(eom_volterra, initial_time, ic, time_history)

    # Do Taylor propagation
    f_x1 = ic[0]
    f_x2 = ic[1]
    state_history = np.zeros((len(time_history), 2))
    state_history[0, :] = np.array([f_x1, f_x2])
    for it in range(len(time_history) - 1):
        t_i = time_history[it]
        t_ip1 = time_history[it + 1]
        f_x1p1, f_x2p1 = propagate_taylor(f_x1, f_x2, t_i, t_ip1, lambdified_derivatives, t_order)
        state_history[it + 1, :] = np.array([f_x1p1, f_x2p1])

        f_x1 = f_x1p1
        f_x2 = f_x2p1

    state_histories[t_order] = state_history

n = len(time_orders)
palette = sns.color_palette("Blues", n_colors=n)

plot = True
if plot:
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.plot(y_num_viz.y[0, :], y_num_viz.y[1, :], label="rk45_1e-13", c="k")
    for it, t_order in enumerate(time_orders):
        ax.plot(
            state_histories[t_order][:, 0],
            state_histories[t_order][:, 1],
            label="taylor propagation",
            c=palette[it],
        )
    ax.legend()
    plt.show()
