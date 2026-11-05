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

y_num_viz = solve_ivp(
    eom_volterra, (initial_time, final_time), ic, method="RK45", rtol=1e-13, atol=1e-13
)

#################################################
## Generate nth order derivatives for function ##
#################################################

t = sp.Symbol("t")
x1 = sp.Function("x1")(t)
x2 = sp.Function("x2")(t)

dx1dt = 2 * x1 * (1 - x2)
dx2dt = -x2 * (1 - x1)

f = [dx1dt, dx2dt]
order = 2
_, lambdified_derivatives = generate_time_derivatives_recursive(
    f, [x1, x2], t, order + 1
)  # order+1 so we can take the Lagrange remainder

################################
## Do Taylor integration step ##
################################

step_size = 0.01
t_initial = 0
t_final = 0.10  # one revolution being 5.45

exp_point_x1 = {"x1": ic[0]}
exp_point_x2 = {"x2": ic[1]}
rem_bound = int_d(0.0, 0.0)
domain_x1 = {"x1": int_d(ic[0] - domain_size / 2, ic[0] + domain_size / 2)}
domain_x2 = {"x2": int_d(ic[1] - domain_size / 2, ic[1] + domain_size / 2)}

gd_x1 = gdual(exp_point_x1["x1"], "x1", order)
gd_x2 = gdual(exp_point_x2["x2"], "x2", order)
T_x1 = taylor_model(gd_x1, rem_bound, exp_point_x1, domain_x1)
T_x2 = taylor_model(gd_x2, rem_bound, exp_point_x2, domain_x2)

# time_history = np.linspace(t_initial, t_final, int((t_final - t_initial) / step_size) + 1)
n_steps = 30
y_num_viz_t = np.argwhere(y_num_viz.t > t_final)[0][0]
time_history = [y_num_viz.t[y_num_viz_t // (n_steps-1) * i] for i in range(n_steps-1)]
time_history = np.array(time_history)

# We call the numerical integrator, this time it will compute on Taylor models
y_tm = rk4_t(eom_volterra, initial_time, [T_x1, T_x2], time_history)

# Now we loop over time and perform the Taylor integration
tm_d = {}
tm_d[time_history[0]] = (T_x1, T_x2)
for it in range(len(time_history) - 1):
    t_i = time_history[it]
    t_ip1 = time_history[it + 1]
    T_x1p1, T_x2p1 = propagate_tm_validated_step(
        T_x1, T_x2, t_i, t_ip1, lambdified_derivatives, n_it=5, eps=0.01
    )
    tm_d[time_history[it + 1]] = (T_x1p1, T_x2p1)

    T_x1 = T_x1p1
    T_x2 = T_x2p1

plot = True

n_indices = 3
th_indices = [(len(time_history) // (n_indices-1)) * i for i in range(n_indices-1)]
# th_indices.append(y_num_viz_t)
# th_indices.append(-1)

if plot:
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    # for it in range(len(time_history) - 1):
    for it in th_indices:
        tm_x1, tm_x2 = tm_d[time_history[it]]
        plot_n_to_2_solution_enclosure(tm_x1, tm_x2, ax=ax, plot_remainder_bound=True, color="b")
        plot_n_to_2_solution_enclosure(
            y_tm[it][0], y_tm[it][1], ax=ax, color="y", plot_remainder_bound=True
        )
    ax.plot(y_num_viz.y[0], y_num_viz.y[1], c="k")
    # ax2.plot(y_num_viz.y[0], y_num_viz.y[1], c="k")


monte_carlo = True
if monte_carlo:

    if not plot:
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))

    # Monte Carlo
    n_samples_mc = int(1e3)

    seed2 = 2
    rng2 = np.random.Generator(np.random.MT19937(seed2))
    ic_mc = copy.deepcopy(ic)

    ic_mc = sample_on_square_boundary(ic_mc, domain_size, n_samples_mc=n_samples_mc, rng=rng2)

    mc_x1 = np.zeros((n_samples_mc, len(th_indices)))
    mc_x2 = np.zeros((n_samples_mc, len(th_indices)))
    for j in range(n_samples_mc):
        print(f"It {j+1}/{n_samples_mc}", end="\r", flush=True)
        current_ic = list(ic_mc[:, j])
        # y_num = solve_ivp(
        #     eom_volterra, (initial_time, final_time), current_ic, method="RK45", rtol=1e-13, atol=1e-13
        # )
        y_num = rk4_t(eom_volterra, initial_time, current_ic, time_history)

        # mc_x1[j, :] = y_num.y[0, th_indices]
        # mc_x2[j, :] = y_num.y[1, th_indices]
        mc_x1[j, :] = y_num[th_indices, 0]
        mc_x2[j, :] = y_num[th_indices, 1]
    ax.scatter(mc_x1, mc_x2, c="r", s=1.0)

if plot or monte_carlo:
    plt.show()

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
