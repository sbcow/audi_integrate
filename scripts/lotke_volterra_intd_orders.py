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
# order = 18

ic_int = [
    int_d(ic[0] - domain_size / 2, ic[0] + domain_size / 2),
    int_d(ic[1] - domain_size / 2, ic[1] + domain_size / 2),
]

################################
## Do Taylor integration step ##
################################

step_size = 0.01
t_initial = 0
t_final = 0.02  # one revolution being 5.45

time_history = np.linspace(t_initial, t_final, int((t_final - t_initial) / step_size) + 1)

# We call the numerical integrator, this time it will compute on Taylor models
y_tm = rk4_t(eom_volterra, initial_time, [ic_int[0], ic_int[1]], time_history)

orders_list = [2, 3, 4]
order_results = {}
for order in orders_list:
    intd_x1 = ic_int[0]
    intd_x2 = ic_int[1]

    _, lambdified_derivatives = generate_time_derivatives_recursive(
        f, [x1, x2], t, order + 1
    )  # order+1 so we can take the Lagrange remainder

# Now we loop over time and perform the Taylor integration
    intd_d = {}
    intd_d[time_history[0]] = (intd_x1, intd_x2)
    for it in range(len(time_history) - 1):
        t_i = time_history[it]
        t_ip1 = time_history[it + 1]
        intd_x1p1, intd_x2p1 = propagate_validated_step(
            intd_x1, intd_x2, t_i, t_ip1, lambdified_derivatives, n_it=5, eps=0.01, order=order
        )
        intd_d[time_history[it + 1]] = (intd_x1p1, intd_x2p1)

        intd_x1 = intd_x1p1
        intd_x2 = intd_x2p1

    order_results[order] = intd_d

n_indices = 5
th_indices = [(len(time_history) // (n_indices-1)) * i for i in range(n_indices-1)]
th_indices.append(-1)

plot = True
if plot:
    n = len(orders_list)
    palette = sns.color_palette("Blues", n_colors=n)
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    for it_o, order in enumerate(orders_list):
        for it in th_indices:
            intd_x1, intd_x2 = order_results[order][time_history[it]]
            plot_2d_interval(intd_x1, intd_x2, ax=ax, resolution=100, color=palette[it_o], lw=1, linestyle='--')
    ax.plot(y_num_viz.y[0], y_num_viz.y[1], c="k")


monte_carlo = True
if monte_carlo:

    if not plot:
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))

    # Monte Carlo
    n_samples_mc = int(1e3)

    seed2 = 2
    rng2 = np.random.Generator(np.random.MT19937(seed2))
    ic_mc = copy.deepcopy(ic)

    ic_mc = sample_domain(ic_mc, domain_size, n_samples_mc=n_samples_mc, rng=rng2)

    mc_x1 = np.zeros((n_samples_mc, len(th_indices)))
    mc_x2 = np.zeros((n_samples_mc, len(th_indices)))
    for j in range(n_samples_mc):
        print(f"It {j+1}/{n_samples_mc}", end="\r", flush=True)
        current_ic = list(ic_mc[:, j])
        # y_num = solve_ivp(
        #     eom_volterra, (t_initial, t_final), current_ic, method="RK45", rtol=1e-13, atol=1e-13
        # )
        y_tm = rk78_t(eom_volterra, initial_time, current_ic, time_history)

        mc_x1[j, :] = y_tm[th_indices, 0]
        mc_x2[j, :] = y_tm[th_indices, 1]
    ax.scatter(ic_mc[0, :], ic_mc[1, :], c="r", s=1.0)
    ax.scatter(mc_x1[:, :], mc_x2[:, :], c="r", s=1.0)

if plot or monte_carlo:
    plt.show()
