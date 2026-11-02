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
order = 5
_, lambdified_derivatives = generate_time_derivatives_recursive(f, [x1, x2], t, order+1) # order+1 so we can take the Lagrange remainder

################################
## Do Taylor integration step ##
################################

def int_d_to_pyint(i):
    return iv.mpf([i.lower, i.upper])


def pyint_to_int_d(i):
    return int_d(i.a, i.b)

step_size = 0.01
t_initial = 0
# t_final = 5.45
t_final = 0.25

# Get precise numerical solution
y_num_viz = solve_ivp(
    eom_volterra, (t_initial, t_final), ic, method="RK45", rtol=1e-13, atol=1e-13
)


exp_point_x1 = {"x1": ic[0]}
exp_point_x2 = {"x2": ic[1]}
rem_bound = int_d(0.0, 0.0)
domain_x1 = {"x1": int_d(ic[0] - domain_size / 2, ic[0] + domain_size / 2)}
domain_x2 = {"x2": int_d(ic[1] - domain_size / 2, ic[1] + domain_size / 2)}

gd_x1 = gdual(exp_point_x1["x1"], "x1", order)
gd_x2 = gdual(exp_point_x2["x2"], "x2", order)

time_history = np.linspace(t_initial, t_final, int((t_final - t_initial) / step_size) + 1)

# We call the numerical integrator, this time it will compute on Taylor models
y_tm = rk78_t(eom_volterra, initial_time, [gd_x1, gd_x2], time_history)


# Now we loop over time and perform the Taylor integration
tm_d = {}
tm_d[time_history[0]] = (gd_x1, gd_x2)
for it in range(len(time_history) - 1):
    t_i = time_history[it]
    t_ip1 = time_history[it + 1]
    gd_x1p1, gd_x2p1 = propagate_taylor_gdual(gd_x1, gd_x2, t_i, t_ip1, lambdified_derivatives)
    tm_d[time_history[it + 1]] = (gd_x1p1, gd_x2p1)

    gd_x1 = gd_x1p1
    gd_x2 = gd_x2p1

plot = False
if plot:
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.plot(y_num_viz.t, y_num_viz.y[1,:], label='ho', c='k')
    ax.plot(time_history, [y_tm[i, 1].constant_cf for i in range(26)], label='euler', c='b')
    # ax.plot(time_history, [y_tm_2[i, 1].constant_cf for i in range(26)], label='rk4_t', c='r')
    # ax.plot(time_history, [y_tm_3[i, 1].constant_cf for i in range(26)], label='rk78_t', c='y')
    ax.legend()
    plt.show()
# plot = True
# if plot:
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 10))
#     for it in range(len(time_history) - 1):
#         tm_x1, tm_x2 = tm_d[time_history[it]]
#         plot_n_to_2_solution_enclosure(tm_x1, tm_x2, ax=ax1, plot_remainder_bound=False)
#         plot_n_to_2_solution_enclosure(y_tm[it][0], y_tm[it][1], ax=ax2, color='r', plot_remainder_bound=False)
#     ax1.plot(y_num_viz.y[0], y_num_viz.y[1], c="k")
#     ax2.plot(y_num_viz.y[0], y_num_viz.y[1], c="k")
#     plt.show()

    # indices_to_evaluate = [233, 394, 458, 471, 485, 495, 506, 545]
    #
    # fig = plt.figure(figsize=(8, 16))
    #
    # domain_per_index = {
    #     233: ([0.1, 0.14], [0.42, 0.44]),
    #     394: ([1.2, 1.5], [0.17, 0.2]),
    #     458: ([3.2, 3.6], [0.3, 0.5]),
    #     471: ([3.75, 4.05], [0.45, 0.75]),
    #     485: ([4.14, 4.28], [0.7, 1.1]),
    #     495: ([3.9, 4.4], [1, 1.5]),
    #     506: ([3.2, 4.2], [1.4, 2]),
    #     545: ([0.9, 1.5], [2.94, 3.04]),
    # }
    #
    # colors = sns.color_palette("Blues", as_cmap=True)
    # rgb_color = col.rgb2hex(colors(400))
    # # rem_bounds = []
    #
    # y_num = rk4_t(eom_volterra, initial_time, ic, time_history)
    #
    # tm_d_list = list(tm_d.values())
    # for it, index in enumerate(indices_to_evaluate):
    #     ax = fig.add_subplot(4, 2, it + 1)
    #     ax.set_title(f"{index}")
    #
    #     for it2, y_step in enumerate(tm_d_list):
    #
    #         if it2 == index:
    #             x1_tm = y_step[0]
    #             x2_tm = y_step[1]
    #             # rem_bounds.append((x1_tm.rem_bound, x2_tm.rem_bound))
    #
    #             ax = plot_n_to_2_solution_enclosure(
    #                 x1_tm, x2_tm, ax=ax, color=rgb_color, resolution=1000
    #             )
    #
    #     ax.plot(y_num_viz.y[0], y_num_viz.y[1], c="k")
    #
    #     xlim = domain_per_index[index][0]
    #     ylim = domain_per_index[index][1]
    #     custom_limit = None
    #     buffer = 0.1
    #     if custom_limit is not None:
    #         xlim = [y_num[custom_limit, 0] - buffer, y_num[custom_limit, 0] + buffer]
    #         ylim = [y_num[custom_limit, 1] - buffer, y_num[custom_limit, 1] + buffer]
    #
    #     ax.set_xlim(xlim)
    #     ax.set_ylim(ylim)
    # plt.show()
