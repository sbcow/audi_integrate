from pyaudi import gdual_double as gdual
from pyaudi import exp, log, cbrt
from pyaudi import taylor_model, int_d
import numpy as np
import copy
import math
from mpmath import iv
import matplotlib.pyplot as plt
import matplotlib.colors as col
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.integrate import solve_ivp

import sympy as sp
from audi_integrate import *

################################
## Define system of equations ##
################################

variable_names = ["x1", "x2"]
t = sp.Symbol("t")
x1 = sp.Function(variable_names[0])(t)
x2 = sp.Function(variable_names[1])(t)

dx1dt = 2 * x1 * (1 - x2)
dx2dt = -x2 * (1 - x1)

f = [dx1dt, dx2dt]
eom_volterra_eq = [sp.lambdify((t, x1, x2), eq, modules="numpy") for eq in f]
eom_volterra = lambda t, y: np.array(
    [eom_volterra_eq[0](t, y[0], y[1]), eom_volterra_eq[1](t, y[0], y[1])]
)

# Set initial conditions and times
ic = [1, 3]
domain_size = 0.05
t_initial = 0.0
# t_final = 5.488138468035 # 1 revolution
t_final = 3.00
step_size = 0.02
n_steps = int(t_final // step_size)

##################################
## For propagating nominal traj ##
##################################

# The initial conditions
y_num_viz = solve_ivp(eom_volterra, (t_initial, t_final), ic, method="RK45", rtol=1e-13, atol=1e-13)

# To create a quasi-fixed time step time history that retrieves solve_ivp time steps as close to a np.linspace(t0, tf, n_steps)
# as possible
timestep_indices = [0]
timestep_indices.extend(
    [np.argwhere(y_num_viz.t >= i)[0][0] for i in np.linspace(t_initial, t_final, n_steps)]
)
time_history_val = [y_num_viz.t[i] for i in timestep_indices]

# What time orders and Taylor model to analyze
t_order_range = [8]
order_range = [2]
tm_d = {}

################################
## Do Taylor integration step ##
################################

for order in order_range:
    for t_order in t_order_range:
        tm_d[order, t_order] = propagate_tm_validated(f, [x1, x2], t, ic, t_order, order, time_history_val,
                                           domain_size)


n = len(t_order_range)
palette = sns.color_palette("Blues", n_colors=n)

# n_indices = 3
# th_indices = [(len(time_history) // (n_indices-1)) * i for i in range(n_indices-1)]
th_indices = [-1]

plot = True
if plot:
    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 10))
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    # for it in range(len(time_history) - 1):
    for it in th_indices:
        # plot_n_to_2_solution_enclosure(y_tm[it][0], y_tm[it][1], ax=ax2, color='r', plot_remainder_bound=False)
        for it2, order in enumerate(order_range):
            for it3, t_order in enumerate(t_order_range):
                tm_x1, tm_x2 = tm_d[order, t_order][it]
                plot_n_to_2_solution_enclosure(
                    tm_x1, tm_x2, ax=ax, color=palette[it3], plot_remainder_bound=True
                )
                # plot_n_to_2_solution_enclosure(
                #     y_tm[it][0], y_tm[it][1], ax=ax, color="y", plot_remainder_bound=True
                # )
        ax.plot(y_num_viz.y[0], y_num_viz.y[1], c="k")

    legend_elements = [
        mpatches.Patch(facecolor=palette[i], label=f"Order {t_order_range[i]}") for i in range(n)
    ]
    ax.legend(handles=legend_elements, title="Blue Hues")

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
        y_num = solve_ivp(
            eom_volterra,
            (t_initial, time_history_val[-1]),
            current_ic,
            method="RK45",
            rtol=1e-13,
            atol=1e-13,
        )
        # y_num = rk4_t(eom_volterra, t_initial, current_ic, time_history)

        mc_x1[j, :] = y_num.y[0, th_indices]
        mc_x2[j, :] = y_num.y[1, th_indices]
        # mc_x1[j, :] = y_num[th_indices, 0]
        # mc_x2[j, :] = y_num[th_indices, 1]
    ax.scatter(mc_x1, mc_x2, c="r", s=1.0)

if plot or monte_carlo:
    plt.show()
