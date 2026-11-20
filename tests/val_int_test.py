# Generic imports
import numpy as np
import copy
import math
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.integrate import solve_ivp
import sympy as sp
import pytest

# Specific imports
from pyaudi import gdual_double as gdual, taylor_model, int_d
from audi_integrate import *

##################################
## For propagating nominal traj ##
##################################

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
eom_volterra = lambda time, sv: np.array(
    [eom_volterra_eq[0](time, sv[0], sv[1]), eom_volterra_eq[1](time, sv[0], sv[1])]
)

# Set initial conditions and times
ic = [1, 3]
domain_size = 0.05
t_initial = 0.0
# t_final = 5.488138468035 # 1 revolution
t_final = 0.5
step_size = 0.05
n_steps = int(t_final // step_size)

##################################
## For propagating nominal traj ##
##################################

# The initial conditions
y_num_viz = solve_ivp(
    eom_volterra, (t_initial, t_final), ic, method="RK45", rtol=1e-13, atol=1e-13
)

# To create a quasi-fixed time step time history that retrieves solve_ivp time steps as close to a np.linspace(t0, tf, n_steps)
# as possible
timestep_indices = [0]
timestep_indices.extend(
    [
        np.argwhere(y_num_viz.t >= i)[0][0]
        for i in np.linspace(t_initial, t_final, n_steps)
    ]
)
time_history_val = [y_num_viz.t[i] for i in timestep_indices]

# What time orders and Taylor model to analyze
t_order_range = [2, 6, 10]
order_range = [4]
tm_d = {}

################################
## Do Taylor integration step ##
################################

for order in order_range:
    for t_order in t_order_range:
        tm_d[order, t_order] = propagate_tm_validated(
            f, [x1, x2], t, ic, t_order, order, time_history_val, domain_size
        )

# Just tests if we can get accurate
def test_center_point():
    tol = 1e-10 # Random more or less
    delta = np.zeros((len(time_history_val), len(t_order_range)))
    for ord_it, t_order in enumerate(t_order_range):
        tms = tm_d[4, t_order]  # tms : (timesteps x nvars)

        for it, i in enumerate(timestep_indices):
            t = y_num_viz.t[i]
            y = y_num_viz.y[:, i]
            nom_point = np.array([tm_co.tpol.constant_cf for tm_co in tms[it, :]])
            delta[it, ord_it] = np.linalg.norm(nom_point - y)
            # [assertAlmostEqual(nom_point[p], y[p], delta=1e-12)

        # Check that each subsequent order is more accurate than previous
        if ord_it > 0:
            assert (delta[:, ord_it - 1] >= delta[:, ord_it]).all() == True

    # Check that highest order has strict tolerance
    assert (delta[:, -1] < tol).all() == True

# def test_numerical_comparison(self):
#
#     exp_point_x1 = {"x1": ic[0]}
#     exp_point_x2 = {"x2": ic[1]}
#     rem_bound = int_d(0.0, 0.0)
#     domain_x1 = {"x1": int_d(ic[0] - domain_size / 2, ic[0] + domain_size / 2)}
#     domain_x2 = {"x2": int_d(ic[1] - domain_size / 2, ic[1] + domain_size / 2)}
#
#     gd_x1 = gdual(exp_point_x1["x1"], "x1", order)
#     gd_x2 = gdual(exp_point_x2["x2"], "x2", order)
#     T_x1 = taylor_model(gd_x1, rem_bound, exp_point_x1, domain_x1)
#     T_x2 = taylor_model(gd_x2, rem_bound, exp_point_x2, domain_x2)
#
#     y_tm = rk78_t(eom_volterra, initial_time, [x1, x2], time_history_val)
#
#

def test_monte_carlo_inclusion():

    # Monte Carlo
    n_samples_mc = int(1e3)

    seed2 = 2
    rng2 = np.random.Generator(np.random.MT19937(seed2))
    ic_mc = copy.deepcopy(ic)

    ic_mc = sample_on_square_boundary(ic_mc, domain_size, n_samples_mc=n_samples_mc, rng=rng2)

    tms = tm_d[4, t_order_range[-1]]  # (timesteps x nvars)
    mc_coords = np.zeros((n_samples_mc, len(ic)))
    for j in range(n_samples_mc):
        # print(f"It {j+1}/{n_samples_mc}", end="\r", flush=True)
        current_ic = list(ic_mc[:, j])
        y_num = solve_ivp(
            eom_volterra,
            (t_initial, time_history_val[-1]),
            current_ic,
            method="RK45",
            rtol=1e-13,
            atol=1e-13,
        )

        final_x1 = y_num.y[0, -1]
        final_x2 = y_num.y[1, -1]

        # Check for each order
        assert tm_d[4, t_order_range[0]][-1, 0].is_elem(final_x1) == True
        assert tm_d[4, t_order_range[0]][-1, 1].is_elem(final_x2) == True

        assert tm_d[4, t_order_range[1]][-1, 0].is_elem(final_x1) == True
        assert tm_d[4, t_order_range[1]][-1, 1].is_elem(final_x2) == True

        assert tm_d[4, t_order_range[2]][-1, 0].is_elem(final_x1) == True
        assert tm_d[4, t_order_range[2]][-1, 1].is_elem(final_x2) == True


if __name__ == "__main__":
    # unittest.main()
    test_center_point()
    test_monte_carlo_inclusion()
