import sympy as sp
from pyaudi import gdual_double as gdual
from pyaudi import taylor_model, int_d
import math
import numpy as np
import copy

from .sympy_utils import generate_time_derivatives_recursive


def integrate(f: list, var):
    """
    Function to integrate a system of equations with Taylor models
    """
    if not all([isinstance(it, taylor_model) for it in f]):
        raise RuntimeError
    for eq in f:
        eq.integrate(var)

    return f


def picard(f, pcd_func: np.ndarray, int_var: gdual | taylor_model, n_it: int, x0=None):
    """
    ONLY WORKS FOR AUTONOMOUS SYSTEMS, where t does not need to be given.
    Function to perform picard iteration on a system of equations

    @param f A Lambda expression taking all the vars and outputting all the outputs
    """

    if n_it < 1:
        raise RuntimeError("n_it cannot be 0, or negative.")

    if isinstance(int_var, gdual):
        int_var = int_var.symbol_set[0]

    # Don't pass x0 if no Picard iterations have been done so the 'pcd_func' are the initial
    # conditions'. Else, you have to pass explicitly the initial conditions.
    if x0 is None:
        x0 = pcd_func
        g_x = x0
    g_x = pcd_func
    for it in range(n_it):
        f_g_x = f(0, g_x)  # 0 is t, but t is not in expression so no matter
        g_xp1 = x0 + np.array([eq.integrate(int_var) for eq in f_g_x])
        g_x = g_xp1
    return g_xp1


def _enclosure_of_difference(image, poly):
    """Bounds of (image - poly). The remainder is taken from `image` only,
    so any remainder carried by `poly` (the trial I_j) is not subtracted."""
    out = []
    for a, m in zip(image, poly):
        rem_a = a.rem_bound  # remainder of A(M + I_j), captured before subtracting
        d = a - m  # polynomial part is exact
        d.rem_bound = rem_a  # overwrite the (rem_a - rem_m) that subtraction produced
        out.append(d.get_bounds() + d.rem_bound)
    return np.array(out)


def get_interval_full(arr_int):
    return "\n".join(f"[{interval.lower}, {interval.upper}]" for interval in arr_int)


#
# def print_interval_pretty(arr_int):
#     print(*arr_int, sep="\n")
#


def propagate_validated_step_picard(f, tms, t_var, t0, tp1, n_it=5, n_refine=10, log=0):
    t_exp_point = {t_var.name: 0}
    t_domain = {t_var.name: int_d(0, tp1 - t0)}
    t_gd = gdual(t_exp_point[t_var.name], t_var.name, 1) + t0
    t_T = taylor_model(t_gd, int_d(0.0, 0.0), t_exp_point, t_domain)

    # Polynomial candidate M: Picard iterate with the remainder dropped
    M = picard(f, tms, t_T, tms[0].order + 1)
    for tm in M:
        tm.rem_bound = int_d(0.0, 0.0)

    # I_0 = A(M) - M  (eq. 3.9)
    B_0 = _enclosure_of_difference(picard(f, M, t_T, 1, x0=tms), M)
    if log == 2:
        print(f"""
Initial enclosure guess:
{get_interval_full(B_0)}

Starting enclosure inflation.
        """)

    for it in range(n_it):
        B_j = 2**it * B_0  # eq. 3.10

        for bd, tm in zip(B_j, M):  # candidate set M + I_j
            tm.rem_bound = bd

        R = _enclosure_of_difference(picard(f, M, t_T, 1, x0=tms), M)  # A(M+I_j) - M

        if all(r.is_subset(i) for r, i in zip(R, B_j)):  # eq. 3.11
            if log == 2:
                print(f"""
Enclosure found:
{get_interval_full(R)} 
is in
{get_interval_full(B_j)}

{it} iterations were used to find the enclosure.
                """)
            break
        if it == n_it - 1:
            raise RuntimeError(
                f"No inclusion found after {n_it} iterations. Try a smaller step or higher order."
            )

    if log == 2:
        print("Starting refinement step \n")

    # Refinement step
    # Eq. (3.12): M + I_k = A(M + I_{k-1}). The accepted residual R is already I_2.
    I = R
    w = sum(i.upper - i.lower for i in I)
    for _ in range(n_refine):
        for bd, tm in zip(I, M):
            tm.rem_bound = bd
        I_new = _enclosure_of_difference(picard(f, M, t_T, 1, x0=tms), M)
        w_new = sum(i.upper - i.lower for i in I_new)
        if w_new > 0.99 * w:  # decrease below 1%: keep the previous I and stop
            if log == 2:
                print(f"""
Refinement step changes less than 1%.
Old enclosure:
{get_interval_full(R)}
New enclosure:
{get_interval_full(I_new)}
                """)
            break
        I, w = I_new, w_new
    for bd, tm in zip(I, M):
        tm.rem_bound = bd

    # M already carries rem_bound = B_j
    return np.array([tm.subs(t_var.name, tp1 - t0) for tm in M])


def propagate_tm_validated_picard(
    f,
    x_vec: list,
    t: sp.Symbol,
    ic: list,
    order: int,
    th,
    ds,
    rem_bound=int_d(0.0, 0.0),
    n_it=5,
    log=0,
):
    """
    This function propagates Taylor models over a time history using Picard integration.
    Ts is Taylor models. Tsp1 is Taylor models '+1' for next iteration


    Parameters
    ----------
    f : list of lambda expressions
        The system of equations
    x_vec : list of sp.Function's (functions of t)
        The list of variables used in the equations
    t : sp.Symbol
        Time variable
    ic : list of floats
        The initial conditions for the IVP
    t_order : int
        The time order
    order : int
        The order of the Taylor models
    th : array_like 1D
        The time history to be propagated
    ds : int_d
        The domain size of the Taylor models
    ho : bool
        Determines whether or not to use higher order enclosure method
    rem_bound : int_d
        The remainder bound of the Taylor models

    Returns
    -------
    tm_d_list : array_like
        An mxn array with the Taylor models with m time steps and n variables
    """
    # Create Taylor model objects using order
    exp_points = [{var.name: ic[it]} for (it, var) in enumerate(x_vec)]
    domains = [
        {var.name: int_d(ic[it] - ds / 2, ic[it] + ds / 2)} for (it, var) in enumerate(x_vec)
    ]
    gds = [gdual(exp_points[it][var.name], var.name, order) for (it, var) in enumerate(x_vec)]
    Ts = np.array(
        [taylor_model(gds[it], rem_bound, exp_points[it], domains[it]) for it in range(len(x_vec))]
    )
    if log == 2:
        print(f"""The initial Taylor models: 
{Ts}
                """)

    # Now we loop over time and perform the Taylor integration
    tm_d = np.empty((len(th), len(x_vec)), dtype=object)
    tm_d[0, :] = Ts
    for it in range(0, len(th) - 1):
        Tsp1 = propagate_validated_step_picard(f, Ts, t, th[it], th[it + 1], n_it=n_it, log=log)
        tm_d[it + 1, :] = Tsp1
        if log in (1, 2):
            print(f"""Step {it} from {th[it]} to {th[it + 1]} was propagated successful.
            """)

        Ts = Tsp1

    return tm_d


def propagate_taylor(xs0, variables, t_i, t_ip1, derivatives, t_order):
    """
    This function only does Taylor propagation without remainder, for validation purposes, with Taylor model objects.
    """

    ss = t_ip1 - t_i  # Get step size

    xs = xs0
    for o in range(1, t_order + 1):
        xs += 1 / math.factorial(o) * get_nth_deriv(o, sorted(variables), derivatives, *xs0) * ss**o

    return xs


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


# def propagate_tm_validated_step(
#     T_x10, T_x20, t_i, t_ip1, derivatives, eps=0.01, n_it=5, t_order=None
# ):
#     """
#     Function that propagates a 2-dimensional system of ODEs from an initial time step to the next
#     time step.
#     """
#     # If time order not specified, then make equal to order of Taylor model
#     if t_order is None:
#         t_order = T_x10.order
#
#     # Get nth derivative
#     nth_deriv = lambda o, var, T_x1, T_x2: derivatives[o, var](T_x1, T_x2)
#
#     # Define step size
#     ss = t_ip1 - t_i  # Get step size
#     T_x1 = T_x10
#     T_x2 = T_x20
#
#     # Loop over orders, adding Taylor terms
#     for o in range(1, t_order + 1):
#         T_x1 += 1 / math.factorial(o) * nth_deriv(o, 0, T_x10, T_x20) * ss**o
#         T_x2 += 1 / math.factorial(o) * nth_deriv(o, 1, T_x10, T_x20) * ss**o
#
#     ### Process of inflating remainder guess B_j+1 = B(X_k) + [0, h] * f(B_j) and B_j+1 \subseteq B_j ###
#
#     # Define initial guess for inclusion bound B(x(t))
#     T_x10_bounds = T_x10.get_bounds() + T_x10.rem_bound
#     T_x20_bounds = T_x20.get_bounds() + T_x20.rem_bound
#     B_0_x1 = T_x10_bounds + int_d(0, ss) * nth_deriv(1, 0, T_x10_bounds, T_x20_bounds)
#     B_0_x2 = T_x20_bounds + int_d(0, ss) * nth_deriv(1, 1, T_x10_bounds, T_x20_bounds)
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
#         # TODO Check if changing this to include remainder bound fixes problem (I don't think so,
#         # but it was a bug)
#         B_jp1_x1 = T_x10_bounds + int_d(0, ss) * nth_deriv(1, 0, B_j_x1, B_j_x2)
#         B_jp1_x2 = T_x20_bounds + int_d(0, ss) * nth_deriv(1, 1, B_j_x1, B_j_x2)
#
#         # Inclusion check
#         check1 = B_jp1_x1.is_subset(B_j_x1)
#         check2 = B_jp1_x2.is_subset(B_j_x2)
#         if check1 and check2:
#             B_x1 = B_j_x1
#             B_x2 = B_j_x2
#             break
#
#         if it == n_it - 1:
#             raise RuntimeError(
#                 f"No inclusion could be found after {n_it} iterations. Try a smaller time step, or a higher order (or more iterations)"
#             )
#
#         B_j_x1 = B_jp1_x1
#         B_j_x2 = B_jp1_x2
#
#     # Get k+1th term for remainder bound
#     remainder_time_component_x1 = (
#         1
#         / math.factorial(t_order + 1)
#         * nth_deriv(t_order + 1, 0, B_x1, B_x2)
#         * ss ** (t_order + 1)
#     )
#     remainder_time_component_x2 = (
#         1
#         / math.factorial(t_order + 1)
#         * nth_deriv(t_order + 1, 1, B_x1, B_x2)
#         * ss ** (t_order + 1)
#     )
#
#     # Add k+1th time rem bound to existing bound
#     T_x1.rem_bound += remainder_time_component_x1
#     T_x2.rem_bound += remainder_time_component_x2
#
#     return T_x1, T_x2
#


def get_nth_deriv(o, variables, derivatives, *objs):
    if isinstance(variables, str):
        var = [var]
    return np.array([derivatives[o, v](*objs) for v in variables])


def propagate_validated_step(
    xs0, t_i, t_ip1, derivatives, ho=True, eps=0.01, n_it=5, t_order=None, log=0
):
    """
    Function that propagates a 2-dimensional system of ODEs from an initial time step to the next
    time step.

    Parameters
    ----------
    xs0 : np.ndarray[taylor_model]
        An array of Taylor models at t_i
    t_i : float
        The current timestep
    t_ip1 : float
        The next timestep
    derivatives : np.ndarray[lambda function]
        A mxn array with time derivatives up to m orders and for n variables
    ho : bool
        Determines whether or not to use the higher order enclosure method
    eps : float
        The inflation of the initial enclosure bound guess
    n_it : int
        The number of Picard iterations to find a valid enclosure
    t_order : int
        The order of temporal Taylor expansion of the solution
    """

    # Define step size
    ss = t_ip1 - t_i  # Get step size

    # For now we assert that the orders of both Taylor models are the same, else it would have been
    # less clear which order comes out (in this case when TMs are multiplied the higher order
    # prevails
    if all(isinstance(x, taylor_model) for x in xs0):
        if not all(xs0[0].order == x.order for x in xs0[1:]):
            raise RuntimeError(
                f"The order of the Taylor models is not equal. Review: {[x.order for x in xs0]}."
            )
        if t_order is None:
            t_order = xs0[0].order  # Get order of Taylor poly

    # If time order not specified, then make equal to order of Taylor model
    elif t_order is None:
        raise RuntimeError(
            "t_order is not specified, but the input xs0 are not Taylor models and so t_order cannot be set automatically"
        )

    # Set constant of Taylor series expansion over time
    xs = xs0

    # Loop over orders, adding Taylor terms
    variables = set().union(*(xs0_it.tpol.symbol_set for xs0_it in xs0))
    for o in range(1, t_order + 1):
        # 'sorted' here generally should work if 'x1', 'x2', or 'x', 'y'
        xs = (
            xs
            + 1 / math.factorial(o) * get_nth_deriv(o, sorted(variables), derivatives, *xs0) * ss**o
        )

    if log == 2:
        txt = "high order" if ho else "low order"
        print(f"""
        The time-expansion:
        {xs}

        Starting enclosure inflation (with {txt} Picard iteration).
        """)

    ### Process of inflating remainder guess B_j+1 = B(X_k) + [0, h] * f(B_j) and B_j+1 \subseteq B_j ###

    # Define initial guess for inclusion bound B(x(t))
    xs_bounds = np.array(
        [
            (
                xs0_it
                if not isinstance(xs0_it, taylor_model)
                else xs0_it.get_bounds() + xs0_it.rem_bound
            )
            for xs0_it in xs0
        ]
    )  # If x10, x20 are intervals, rather than Taylor models, than they are themselves the range of that variable
    B_0_xs = xs_bounds + int_d(0, ss) * get_nth_deriv(1, sorted(variables), derivatives, *xs_bounds)
    if log == 2:
        print(f"""
        Initial enclosure guess:
        {get_interval_full(B_0_xs)}
        """)

    # Inflate slightly
    if log == 2:
        print("Slightly inflate bound.\n")
    inflated_bound = lambda eps_var: int_d((1 - eps) * eps_var.lower, (1 + eps) * eps_var.upper)
    B_0_xs = np.array([inflated_bound(B_0_xs_it) for B_0_xs_it in B_0_xs])

    # Set iterator for enclosure bounds
    B_j_xs = B_0_xs

    # Iterate with Picard-Lindelof operator to obtain enclosure

    for it in range(n_it):

        # Get B_j+1
        if ho:
            B_jp1_xs = xs_bounds
            for i in range(1, t_order):
                B_jp1_xs += int_d(0, ss) ** i * get_nth_deriv(
                    i, sorted(variables), derivatives, *xs_bounds
                )
            B_jp1_xs += int_d(0, ss) ** (t_order + 1) * get_nth_deriv(
                t_order + 1, sorted(variables), derivatives, *B_j_xs
            )
        else:
            B_jp1_xs = xs_bounds + int_d(0, ss) * get_nth_deriv(
                1, sorted(variables), derivatives, *B_j_xs
            )

        # Inclusion check
        if all([B_jp1_xs[it].is_subset(B_j_xs[it]) for it in range(len(B_j_xs))]):
            if log == 2:
                print(f"""
Enclosure found:
{get_interval_full(B_jp1_xs)} 
is in
{get_interval_full(B_j_xs)}

{it} iterations were used to find the enclosure.
                """)
            B_xs = B_j_xs
            break

        # Check number of iterations
        if it == n_it - 1:
            raise RuntimeError(
                f"No inclusion could be found after {n_it} iterations. Try a smaller time step, or a higher order (or more iterations)"
            )

        B_j_xs = B_jp1_xs

    if log == 2:
        print("Filling enclosure bound into k+1th term for time component.\n")
    # Fill in enclosure bound for B(x(t)) in k+1th term to get time component.
    remainder_time_component_xs = (
        1
        / math.factorial(t_order + 1)
        * get_nth_deriv(t_order + 1, sorted(variables), derivatives, *B_xs)
        * ss ** (t_order + 1)
    )

    # Add k+1th time rem bound to existing bound
    if all(isinstance(x, taylor_model) for x in xs):
        for x_it, remainder in zip(xs, remainder_time_component_xs):
            x_it.rem_bound += remainder
    else:
        xs += remainder_time_component_xs  # We just add the remainder bound uncertainty to the interval

    return xs


def propagate_tm_validated(
    f,
    x_vec: list,
    t,
    ic: list,
    t_order: int,
    order: int,
    th,
    ds,
    ho=True,
    rem_bound=int_d(0.0, 0.0),
    log=0,
):
    """
    This function propagates Taylor models over a time history using validated Taylor integration.
    Ts is Taylor models. Tsp1 is Taylor models '+1' for next iteration


    Parameters
    ----------
    f : list of lambda expressions
        The system of equations
    x_vec : list of sp.Function's (functions of t)
        The list of variables used in the equations
    t : sp.Symbol
        Time variable
    ic : list of floats
        The initial conditions for the IVP
    t_order : int
        The time order
    order : int
        The order of the Taylor models
    th : array_like 1D
        The time history to be propagated
    ds : int_d
        The domain size of the Taylor models
    ho : bool
        Determines whether or not to use higher order enclosure method
    rem_bound : int_d
        The remainder bound of the Taylor models

    Returns
    -------
    tm_d_list : array_like
        An mxn array with the Taylor models with m time steps and n variables
    """
    # Generate nth order derivatives symbolically
    derivatives, lambdified_derivatives = generate_time_derivatives_recursive(
        f, x_vec, t, t_order + 1
    )  # order+1 so we can take the Lagrange remainder

    if log == 2:
        print(f"""All derivatives:
    {derivatives}
        """)

    # Create Taylor model objects using order
    exp_points = [{var.name: ic[it]} for (it, var) in enumerate(x_vec)]
    domains = [
        {var.name: int_d(ic[it] - ds / 2, ic[it] + ds / 2)} for (it, var) in enumerate(x_vec)
    ]
    gds = [gdual(exp_points[it][var.name], var.name, order) for (it, var) in enumerate(x_vec)]
    Ts = np.array(
        [taylor_model(gds[it], rem_bound, exp_points[it], domains[it]) for it in range(len(x_vec))]
    )

    if log == 2:
        print(f""" The initial Taylor models:
                {Ts}
                """)
    # Now we loop over time and perform the Taylor integration
    tm_d = np.empty((len(th), len(x_vec)), dtype=object)
    tm_d[0, :] = Ts
    for it in range(0, len(th) - 1):
        Tsp1 = propagate_validated_step(
            Ts, th[it], th[it + 1], lambdified_derivatives, t_order=t_order, ho=ho, log=log
        )
        # Check if the remainder bound is one order of magnitude larger than the initial conditions
        # (assuming it's all non-dimensional/reasonable
        if any(
            [np.abs(tm.rem_bound.lower) > 10 * np.min(np.abs(ic)) for ic, tm in zip(ic, Tsp1)]
            + [np.abs(tm.rem_bound.upper) > 10 * np.min(np.abs(ic)) for ic, tm in zip(ic, Tsp1)]
        ):
            raise RuntimeError(
                f"The remainder bound is so large that the propagation has become meaningless."
            )

        tm_d[it + 1, :] = Tsp1
        if log in (1, 2):
            print(f""" Step {it} from {th[it]} to {th[it + 1]} was propagated successful.
            """)

        Ts = Tsp1

    return tm_d


def tot_tol(state, eps_abs, eps_rel):
    """
    Per-component tolerance E0 = eps_abs + eps_rel * |state|.

    Parameters
    ----------
    state : array_like
        Initial conditions
    eps_abs : float
        Absolute tolerance
    eps_rel : float
        Relative tolerance

    Returns
    -------
    E0 : np.ndarray
        One tolerance per component
    """
    return eps_abs + eps_rel * np.abs(state)


def enforce_ss(dt, dt_min, dt_max):
    """
    Raise the step size to dt_min if it is smaller, reduce if ss is larger than dt_max

    Parameters
    ----------
    dt : float
        Proposed step size
    dt_min : float
        Smallest allowed step size
    dt_max : float
        Largest allowed step size (based on tf-t0 i.e. a single step).

    Returns
    -------
    float
    """
    dt = dt_min if dt < dt_min else dt
    dt = dt_max if dt > dt_max else dt
    return dt


def initial_step_size(nth_deriv, E0, k):
    """
    k = t_order + 1
    h0 = (E0 / |(k+1) f^[k+1](y0)|)^(1/k), smallest over components.

    nth_deriv : Taylor coefficient f^[k+1](y0) per component
    E0        : per-component tolerance
    k         : exponent of the remainder term
    """
    with np.errstate(divide="ignore"):
        h_comp = (E0 / np.abs((k + 1) * nth_deriv)) ** (1.0 / k)
    return float(np.min(h_comp))


def propose_step_size(E, h, err, k, accepted):
    """
    Eqs. (4.11) / (4.12) of Nedialkov, Jackson, Pryce (2001), smallest over components.

    accepted=False : h * (h*E/err)^(1/(k-1))
    accepted=True  : 0.9 * h * (0.5*h*E/err)^(1/(k-1))

    E   : per-component tolerance for the step being retried / the next step
    h   : step size of the trial
    err : per-component local excess of the trial, h^k * w(f^[k])
    k   : exponent of the remainder term (t_order + 1)
    """
    safety, target = (0.9, 0.5) if accepted else (1.0, 1.0)
    with np.errstate(divide="ignore"):
        h_comp = safety * h * (target * h * E / np.asarray(err)) ** (1.0 / (k - 1))
    return float(np.min(h_comp))


def last_n_at_most(lst, n, value):
    return len(lst) >= n and all(x <= value * (1 + 1e-9) for x in lst[-n:])


def last_n_all_equal(lst, n, value):
    return len(lst) >= n and all(x == value for x in lst[-n:])


def propagate_tm_validated_vss(
    f,
    x_vec: list,
    t,
    ic: list,
    t_order: int,
    order: int,
    ds,
    t0,
    tf,
    dt_min=1e-6,
    eps_abs=1e-12,
    eps_rel=1e-8,
    ho=True,
    rem_bound=int_d(0.0, 0.0),
    log=0,
):
    """
    This function propagates Taylor models over a time history using validated Taylor integration.
    Ts is Taylor models. Tsp1 is Taylor models '+1' for next iteration


    Parameters
    ----------
    f : list of lambda expressions
        The system of equations
    x_vec : list of sp.Function's (functions of t)
        The list of variables used in the equations
    t : sp.Symbol
        Time variable
    ic : list of floats
        The initial conditions for the IVP
    t_order : int
        The time order
    order : int
        The order of the Taylor models
    th : array_like 1D
        The time history to be propagated
    ds : int_d
        The domain size of the Taylor models
    ho : bool
        Determines whether or not to use higher order enclosure method
    rem_bound : int_d
        The remainder bound of the Taylor models

    Returns
    -------
    tm_d_list : array_like
        An mxn array with the Taylor models with m time steps and n variables
    """

    # Generate nth order derivatives symbolically
    derivatives, lambdified_derivatives = generate_time_derivatives_recursive(
        f, x_vec, t, t_order + 2
    )  # order+1 so we can take the Lagrange remainder

    if log == 2:
        print(f"""All derivatives:
    {derivatives}
        """)

    # Create Taylor model objects using order
    exp_points = [{var.name: ic[it]} for (it, var) in enumerate(x_vec)]
    domains = [
        {var.name: int_d(ic[it] - ds / 2, ic[it] + ds / 2)} for (it, var) in enumerate(x_vec)
    ]
    gds = [gdual(exp_points[it][var.name], var.name, order) for (it, var) in enumerate(x_vec)]
    Ts = np.array(
        [taylor_model(gds[it], rem_bound, exp_points[it], domains[it]) for it in range(len(x_vec))]
    )
    variables = set().union(*(xs0_it.tpol.symbol_set for xs0_it in Ts))

    if log == 2:
        print(f""" The initial Taylor models:
                {Ts}
                """)
    k = t_order + 1
    max_shrink = 0.9  # a rejection always shrinks by at least this (not in the paper)

    # Initial tolerance and step size
    E0 = tot_tol(np.array(ic), eps_abs, eps_rel)
    Ej = E0  # tolerance for the step about to be tried
    nth = get_nth_deriv(
        k + 1, sorted(variables), lambdified_derivatives, *ic
    )  # needs derivatives to order k+1
    dt = enforce_ss(initial_step_size(nth, E0, k), dt_min, tf - t0)

    t_j = t0
    tm_d = [Ts]
    th = [t0]
    ssh = []
    it = 0

    while t_j < tf:
        # Trial step; absorb a sliver at the end instead of taking a tiny last step
        t_jp1 = tf if tf - t_j - dt < dt_min else t_j + dt
        dt = t_jp1 - t_j

        Tsp1 = propagate_validated_step(
            Ts, t_j, t_jp1, lambdified_derivatives, t_order=t_order, ho=ho, log=log
        )

        # Enclosure over the step: hull of start and end bounds (heuristic; only drives step size)
        B_start = [d.get_bounds() + d.rem_bound for d in Ts]
        B_end = [d.get_bounds() + d.rem_bound for d in Tsp1]
        B = [int_d(min(a.lower, b.lower), max(a.upper, b.upper)) for a, b in zip(B_start, B_end)]

        # Local excess of the trial, per component: dt^k * w(f^[k](B))
        B_df = get_nth_deriv(k, sorted(variables), lambdified_derivatives, *B)
        w_df = np.array([iv.upper - iv.lower for iv in B_df])  # / factorial(k) if y^(k) is returned
        err = dt**k * w_df

        # Rejected: same state, smaller step, Eq. (4.11) with the tolerance of this step
        if np.any(err > dt * Ej):
            if dt <= dt_min:
                raise RuntimeError(
                    f"Tolerance not reachable at t = {t_j}: dt is at dt_min = {dt_min}."
                )
            new_dt = min(propose_step_size(Ej, dt, err, k, accepted=False), max_shrink * dt)
            if log in (1, 2):
                print(
                    f"""Step {it} from {t_j} to {t_jp1} (dt = {dt}) rejected. Retrying with dt = {new_dt}.
            """
                )
            dt = enforce_ss(new_dt, dt_min, tf - t_j)
            continue

        # Accepted: sanity check on the remainder (only for accepted steps)
        scale = np.max(np.abs(ic))
        if any(max(abs(tm.rem_bound.lower), abs(tm.rem_bound.upper)) > 10 * scale for tm in Tsp1):
            raise RuntimeError(
                "The remainder bound is so large that the propagation has become meaningless."
            )

        tm_d.append(Tsp1)
        th.append(t_jp1)
        ssh.append(dt)
        if log in (1, 2):
            print(f"""Step {it} from {t_j} to {t_jp1} (dt = {dt}) was propagated successfully.
            """)
        Ts = Tsp1
        t_j = t_jp1
        it += 1

        if t_j >= tf:
            break
        if last_n_at_most(ssh, 100, dt_min):
            raise RuntimeError("The step size has been at the minimum for 100 steps")

        # Next step: tolerance from the size of this step's enclosure, step size from Eq. (4.12)
        mag = np.array([max(abs(iv.lower), abs(iv.upper)) for iv in B])
        Ej = tot_tol(mag, eps_abs, eps_rel)
        dt = enforce_ss(propose_step_size(Ej, dt, err, k, accepted=True), dt_min, tf - t_j)

    return tm_d, th


def propagate_tm_validated_adaptive(
    f,
    x_vec: list,
    t,
    ic: list,
    t_order: int,
    order: int,
    th,
    ds,
    ho=True,
    rem_bound=int_d(0.0, 0.0),
    log=0,
    tol=1e-10,
    h0=None,
    h_min=None,
    safety=0.9,
    fac_min=0.2,
    fac_max=2.0,
):
    """
    Propagates Taylor models over a time history using validated Taylor integration
    with automatic step-size control.

    th lists the times at which Taylor models are returned, as in propagate_tm_validated.
    Between consecutive entries of th, as many internal steps are taken as needed.
    A trial step is accepted when the magnitude of its remainder bound is at most tol.

    Parameters
    ----------
    f : list of lambda expressions
        The system of equations
    x_vec : list of sp.Function's (functions of t)
        The list of variables used in the equations
    t : sp.Symbol
        Time variable
    ic : list of floats
        The initial conditions for the IVP
    t_order : int
        The time order
    order : int
        The order of the Taylor models
    th : array_like 1D
        Output times at which Taylor models are returned
    ds : float
        The domain size of the Taylor models
    ho : bool
        Determines whether or not to use higher order enclosure method
    rem_bound : int_d
        The remainder bound of the Taylor models
    tol : float
        Absolute bound on the magnitude of the remainder of each accepted step
    h0 : float
        First trial step. Default: the first output interval
    h_min : float
        Smallest step allowed. Default: 1e-12 * max(1, |th[-1]|)
    safety, fac_min, fac_max : float
        After a trial, h is multiplied by clip(safety * (tol/err)**(1/(t_order+1)),
        fac_min, fac_max). An accepted step is never reduced.

    Returns
    -------
    tm_d : array_like
        An (len(th) x n) array with the Taylor models at the output times
    steps : list of (t, h, err, accepted)
        One entry per trial step, for inspection
    """
    if h_min is None:
        h_min = 1e-12 * max(1.0, abs(th[-1]))

    # Generate nth order derivatives symbolically
    derivatives, lambdified_derivatives = generate_time_derivatives_recursive(
        f, x_vec, t, t_order + 1
    )  # order+1 so we can take the Lagrange remainder

    if log == 2:
        print(f"""All derivatives:
    {derivatives}
        """)

    # Create Taylor model objects using order
    exp_points = [{var.name: ic[it]} for (it, var) in enumerate(x_vec)]
    domains = [
        {var.name: int_d(ic[it] - ds / 2, ic[it] + ds / 2)} for (it, var) in enumerate(x_vec)
    ]
    gds = [gdual(exp_points[it][var.name], var.name, order) for (it, var) in enumerate(x_vec)]
    Ts = np.array(
        [taylor_model(gds[it], rem_bound, exp_points[it], domains[it]) for it in range(len(x_vec))]
    )

    if log == 2:
        print(f""" The initial Taylor models:
                {Ts}
                """)

    # Loop over output times; take adaptive internal steps between them
    tm_d = np.empty((len(th), len(x_vec)), dtype=object)
    tm_d[0, :] = Ts
    steps = []
    h = h0 if h0 is not None else th[1] - th[0]
    p = 1.0 / (t_order + 1)  # remainder scales like h**(t_order+1)

    for it in range(0, len(th) - 1):
        t_cur = th[it]
        t_end = th[it + 1]
        prev_err = None  # remainder of the last rejected trial in this interval

        while t_cur < t_end:
            # Clip the trial step to the output time and avoid a sliver at the end
            remaining = t_end - t_cur
            h = min(h, remaining)
            if remaining - h < h_min:
                h = remaining
            t_next = t_end if h == remaining else t_cur + h

            Tsp1 = propagate_validated_step(
                Ts, t_cur, t_next, lambdified_derivatives, t_order=t_order, ho=ho, log=log
            )
            err = max(max(np.abs(tm.rem_bound.lower), np.abs(tm.rem_bound.upper)) for tm in Tsp1)
            factor = safety * (tol / err) ** p if err > 0 else fac_max
            steps.append((t_cur, h, float(err), err <= tol))

            if err <= tol:
                # Same sanity check as propagate_tm_validated, applied to accepted steps
                if any(
                    [
                        np.abs(tm.rem_bound.lower) > 10 * np.min(np.abs(ic))
                        for ic, tm in zip(ic, Tsp1)
                    ]
                    + [
                        np.abs(tm.rem_bound.upper) > 10 * np.min(np.abs(ic))
                        for ic, tm in zip(ic, Tsp1)
                    ]
                ):
                    raise RuntimeError(
                        f"The remainder bound is so large that the propagation has become meaningless."
                    )

                if log in (1, 2):
                    print(f""" Step accepted at t = {t_cur:.6g}, h = {h:.3g}, err = {err:.3g}
            """)
                Ts = Tsp1
                t_cur = t_next
                prev_err = None
                h = h * min(fac_max, max(1.0, factor))
            else:
                if h <= h_min:
                    raise RuntimeError(
                        f"Step size reached h_min = {h_min:.3g} at t = {t_cur:.6g} "
                        f"with remainder {err:.3g} > tol = {tol:.3g}."
                    )
                # A rejection that barely shrinks the remainder means it has an h-independent
                # part (rounding or initial-set width), so further shrinking will not help.
                if prev_err is not None and err > 0.9 * prev_err:
                    raise RuntimeError(
                        f"The remainder barely decreases with the step size at t = {t_cur:.6g} "
                        f"({prev_err:.3g} -> {err:.3g}). It has an h-independent part, "
                        f"so tol = {tol:.3g} cannot be reached."
                    )
                prev_err = err
                if log in (1, 2):
                    print(f""" Step rejected at t = {t_cur:.6g}, h = {h:.3g}, err = {err:.3g}
            """)
                h = max(h_min, h * max(fac_min, factor))

        tm_d[it + 1, :] = Ts
        if log in (1, 2):
            print(
                f""" Output interval {it} from {th[it]} to {th[it + 1]} was propagated successfully.
            """
            )

    return tm_d, steps
