from pyaudi import taylor_model, int_d, generate_combinations
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def plot_taylor_model_1d(
    tm: taylor_model,
    ax=None,
    n_of_points=100,
    buffer=0.1,
    color="b",
):
    """
    Plot a 1-D Taylor model.

    Args:
        tm (taylor_model): Taylor model object.
        ax (matplotlib.axes.Axes): The axes to plot on.
        n_of_points (int): The number of points to plot.
        buffer (float): The buffer to use for the plot.
        color (str): The color of the plot.

    Returns:
        matplotlib.axes.Axes: The axes with the plotted Taylor polynomial.
    """

    # Get plotting points
    var, dom = next(iter(tm.domain.items()))
    plotting_points = np.linspace(dom.lower, dom.upper, n_of_points)

    # Evaluate shifted polynomial
    shifted_func_values = np.zeros_like(plotting_points)
    for i, pt in enumerate(plotting_points):
        shifted_func_values[i] = tm.tpol.evaluate({"d" + var: (pt - tm.exp_point[var])})

    # Get upper and lower bound values
    lower_bound_func_values = shifted_func_values + tm.rem_bound.lower
    upper_bound_func_values = shifted_func_values + tm.rem_bound.upper

    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111)
    ax.plot(plotting_points, lower_bound_func_values, c="k", linewidth=0.5)
    ax.plot(plotting_points, upper_bound_func_values, c="k", linewidth=0.5)
    ax.fill_between(plotting_points, lower_bound_func_values, upper_bound_func_values, color=color)

    ax.set_xlim([dom.lower - buffer, dom.upper + buffer])

    return ax


def plot_taylor_model_2d(
    tm: taylor_model,
    ax=None,
    n_of_points=100,
    buffer=0.1,
    color="b",
    plot_type="surface",
):
    """
    Plot a 2-D Taylor model.

    Args:
        tm (taylor_model): Taylor model object.
        ax (matplotlib.axes.Axes): The axes to plot on.
        n_of_points (int): The number of points to plot.
        buffer (float): The buffer to use for the plot.
        color (str): The color of the plot.
        plot_type (str): The type of plot. Options are "surface", "contour", or "wireframe".

    Returns:
        matplotlib.axes.Axes: The axes with the plotted Taylor polynomial.
    """

    # Get plotting points
    plotting_points = {}
    for var, dom in tm.domain.items():
        plotting_points[var] = np.linspace(dom.lower, dom.upper, n_of_points)

    # Evaluate shifted polynomial
    domain_iter = iter(tm.domain.items())
    sym1, domain_1 = next(domain_iter)
    sym2, domain_2 = next(domain_iter)
    X, Y = np.meshgrid(
        np.linspace(domain_1.lower, domain_1.upper, n_of_points),
        np.linspace(domain_2.lower, domain_2.upper, n_of_points),
    )

    shifted_func_values = np.array(
        [
            [
                tm.tpol.evaluate(
                    {
                        "d" + sym1: (x - tm.exp_point[sym1]),
                        "d" + sym2: (y - tm.exp_point[sym2]),
                    }
                )
                for x, y in zip(row_x, row_y)
            ]
            for row_x, row_y in zip(X, Y)
        ]
    )

    # Get upper and lower bound values
    lower_bound_func_values = shifted_func_values + tm.rem_bound.lower
    upper_bound_func_values = shifted_func_values + tm.rem_bound.upper

    if ax is None:
        fig = plt.figure(figsize=(7.5, 5))
        ax = fig.add_subplot(111)
    if plot_type == "surface":
        ax.plot_surface(X, Y, lower_bound_func_values, alpha=0.4, color=color)
        ax.plot_surface(X, Y, upper_bound_func_values, alpha=0.4, color=color)
    elif plot_type == "contour":
        ax.contourf(X, Y, lower_bound_func_values, levels=n_of_points, cmap="gray", alpha=0.5)
        ax.contourf(X, Y, upper_bound_func_values, levels=n_of_points, cmap="gray", alpha=0.5)
    elif plot_type == "wireframe":
        ax.plot_wireframe(X, Y, lower_bound_func_values, color="k", alpha=1.0)
        ax.plot_wireframe(X, Y, upper_bound_func_values, color="k", alpha=1.0)

    ax.set_xlim([domain_1.lower - buffer, domain_1.upper + buffer])
    ax.set_ylim([domain_2.lower - buffer, domain_2.upper + buffer])
    ax.set_zlim(
        [
            min(lower_bound_func_values.flatten()) - buffer,
            max(upper_bound_func_values.flatten()) + buffer,
        ]
    )

    return ax


def plot_func(ax, func, domain: dict[str, int_d], plot_type="surface", n_of_points=100):
    """
    Plot a function in 1D or 2D. This function is to visualize the actual function that is being approximated by the Taylor model.

    Args:
        ax: The axes to plot on.
        func: The function to plot.
        domain: The domain of the function.
        plot_type: The type of plot (surface, contour, wireframe).
        n_of_points: The number of points to use for plotting.

    Returns:
        The updated axes with the plotted function.
    """
    if isinstance(domain, dict) and len(domain) == 1:
        return plot_func_1d(ax, func, domain)
    elif isinstance(domain, dict) and len(domain) == 2:
        return plot_func_2d(ax, func, domain, plot_type=plot_type, n_of_points=n_of_points)
    else:
        raise RuntimeError("Plotting an n-dimensional surface is not implemented.")


def plot_func_1d(ax, func, domain: dict[str, int_d]):
    """
    Plot a function in 1D.

    Args:
        ax: The axes to plot on.
        func: The function to plot.
        domain: The domain of the function.

    Returns:
        The updated axes with the plotted function.
    """
    domain = next(iter(domain.values()))
    x_vals = np.linspace(domain.lower, domain.upper, 100)
    y_vals = [func(i) for i in x_vals]
    ax.plot(x_vals, y_vals, c="k")
    return ax


def plot_func_2d(ax, func, domain: dict[int_d], plot_type="surface", n_of_points=100):
    """
    Plot a function in 2D.

    Args:
        ax: The axes to plot on.
        func: The function to plot.
        domain: The domain of the function.
        plot_type: The type of plot (surface, contour, wireframe).
        n_of_points: The number of points to use for plotting.

    Returns:
        The updated axes with the plotted function.
    """
    x_vals = np.linspace(float(domain["x"].lower), float(domain["x"].upper), n_of_points)
    y_vals = np.linspace(float(domain["y"].lower), float(domain["y"].upper), n_of_points)
    X, Y = np.meshgrid(x_vals, y_vals)
    Z = np.array([[func(x, y) for x, y in zip(row_x, row_y)] for row_x, row_y in zip(X, Y)])

    if plot_type == "surface":
        ax.plot_surface(X, Y, Z, color="k", alpha=1.0)
    elif plot_type == "contour":
        ax.contourf(X, Y, Z, levels=n_of_points, cmap="gray", alpha=0.5)
    elif plot_type == "wireframe":
        ax.plot_wireframe(X, Y, Z, color="k", alpha=1.0)

    return ax


def add_to_legend(ax, color, label, is_patch=True, loc="best"):
    """
    Add a label to the legend of a plot.

    Args:
        ax: The axes to plot on.
        color: The color of the label.
        label: The label to add.
        is_patch: Whether the label is a patch or not.
        loc: The location of the legend.

    Returns:
        The updated axes with the added label in the legend.
    """
    # Get existing legend
    legend = ax.get_legend()
    if legend is not None:
        existing_handles, existing_labels = legend.legend_handles, [
            t.get_text() for t in legend.texts
        ]
    else:
        existing_handles, existing_labels = [], []

    # Add new legend entry
    if label not in existing_labels:  # Avoid duplicates
        if is_patch:
            existing_handles.append(Patch(color=color, label=label))
        else:
            existing_handles.append(Line2D([0], [0], color=color, label=label, lw=1))
        existing_labels.append(label)

    # Update legend
    ax.legend(handles=existing_handles, loc=loc)

    return ax


##############################
### For enclosure plotting ###
##############################


def get_enclosure_line_coords_ndim(
    tm,
    symb,
    symb_dict,
    resolution=100,
):
    """
    Get the coordinates of the enclosure line for a given variable index. I.e. all variables except
    for one are constant at minimum or maximum, and the independent variable is samples along its
    domain. Then a line is created from this

    Args:
        tm (taylor_model): The Taylor model.
        symb (str): The variable.
        symb_dict (dict): Dict containing variables assigned an '1' or '0'
        depending on whether to take upper or lower bound.
        resolution (int): The number of points to use for plotting.

    Returns:
        np.ndarray: The coordinates of the enclosure line.
    """

    # Get domain values of constant variables
    const_symb_values = {}
    for const_symb, ind in symb_dict.items():
        if ind == 1:
            const_symb_values[const_symb] = tm.domain[const_symb].upper
        elif ind == 0:
            const_symb_values[const_symb] = tm.domain[const_symb].lower
        else:
            raise RuntimeError(f"Invalid entry of {ind}. Only 0 and 1 allowed.")

    # Assign dict of const values to use for evaluation
    evaluate_dict = {
        "d" + temp_symb: (const_symb_values[temp_symb] - tm.exp_point[temp_symb])
        for temp_symb in symb_dict
    }

    # Create list of coordinates of variable and evaluate polynomial
    var_symb_d = tm.domain[symb]
    var_symb_vals = np.linspace(
        var_symb_d.lower - tm.exp_point[symb],
        var_symb_d.upper - tm.exp_point[symb],
        resolution,
    )
    evaluate_dict["d" + symb] = var_symb_vals

    return np.array([tm.tpol.evaluate({**evaluate_dict, "d" + symb: v}) for v in var_symb_vals])


def get_solution_enclosure_ndim(
    tm: taylor_model,
    resolution=100,
):
    """
    Get the solution enclosure between two Taylor models in n dimensions.
    Can have n variables as long as it can be mapped to two coordinates in the end

    Args:
        tm (taylor_model): The first Taylor model.
        resolution (int): The number of points to use for plotting.

    Returns:
        tuple: A tuple containing the center point and the list of coordinates.
    """

    cp1 = tm.tpol.evaluate(
        {"d" + tm.tpol.symbol_set[i]: 0.0 for i in range(tm.ndim)}
    )  # Deviation formulation is formulated around x = 0.0

    hypercube_points = generate_combinations([1 for _ in range(tm.ndim - 1)], cap_sum_indices=False)

    coords_list = []
    # Loop over all variables as the 'independent' variable'
    for symb in tm.tpol.symbol_set:
        other_symbs = [s for s in tm.tpol.symbol_set if s != symb]

        # Loop over combinations of fixing lower/upper bounds of other variables
        for hyper_point in hypercube_points:
            other_symb_dict = dict(zip(other_symbs, hyper_point))

            # Retrieve coordinates of specific hypercube enclosure line
            symb_vals = get_enclosure_line_coords_ndim(
                tm,
                symb,
                other_symb_dict,
                resolution=resolution,
            )
            coords_list.append(symb_vals)

    return cp1, coords_list


def plot_n_to_2_solution_enclosure(
    tm1,
    tm2,
    ax=None,
    resolution=100,
    color="k",
    show_center_point=False,
    plot_remainder_bound=True,
    verbose=False,
    add_patch=True
):
    """
    Plot the solution enclosure between two Taylor models in 2D.

    Args:
        tm1 (taylor_model): The first Taylor model.
        tm2 (taylor_model): The second Taylor model.
        ax: The axes to plot on.
        resolution (int): The number of points to use for plotting.
        color (str): The color of the plot.
        show_center_point (bool): Whether to show the center point.
        plot_remainder_bound (bool): Whether to plot the remainder bound.
        verbose (bool): Whether to print verbose output.

    Returns:
        ax: The updated axes with the plotted solution enclosure.
    """

    # Expand symbol set so taylor models include same set
    symbs1 = set(tm1.tpol.symbol_set)
    symbs2 = set(tm2.tpol.symbol_set)
    not_in_1 = symbs2 - symbs1
    not_in_2 = symbs1 - symbs2

    new_domains = {var: tm2.domain[var] for var in not_in_1}
    new_exp_points = {var: tm2.exp_point[var] for var in not_in_1}
    tm1.extend_symbol_set([var for var in not_in_1], new_exp_points, new_domains)

    new_domains = {var: tm1.domain[var] for var in not_in_2}
    new_exp_points = {var: tm1.exp_point[var] for var in not_in_2}
    tm2.extend_symbol_set([var for var in not_in_2], new_exp_points, new_domains)

    # Get coordinate lists for all combinations of hypercubes
    cp1, coords_list1 = get_solution_enclosure_ndim(tm1, resolution=resolution)
    cp2, coords_list2 = get_solution_enclosure_ndim(tm2, resolution=resolution)

    assert len(coords_list2) == len(coords_list1)

    # Remainder sizes are the same for every curve, so check them once
    dx1 = tm1.rem_bound.upper - tm1.rem_bound.lower
    dx2 = tm2.rem_bound.upper - tm2.rem_bound.lower
    draw_rem = plot_remainder_bound
    if draw_rem and dx1 == 0 and dx2 == 0:
        draw_rem = False
        if verbose:
            print("Remainder bound is 0")
    if draw_rem and (np.isinf(dx1) or np.isinf(dx2)):
        draw_rem = False
        if verbose:
            print("Remainder bound is infinity.")

    # Rectangle corners relative to a point on the curve, same order as before
    lo1, lo2 = tm1.rem_bound.lower, tm2.rem_bound.lower
    up1, up2 = tm1.rem_bound.upper, tm2.rem_bound.upper
    rect = np.array([(lo1, lo2), (up1, lo2), (up1, up2), (lo1, up2)])

    rem_segments = []
    # Loop through all the points
    for ls1, ls2 in zip(coords_list1, coords_list2):

        # Plot solution enclosure
        ax.plot(ls1, ls2, c=color, linewidth=0.5)

        if draw_rem:
            curve = np.column_stack([ls1, ls2])  # (N, 2)
            points = curve[:, None, :] + rect    # (N, 4, 2): corners at every point

            # Dashed segments joining consecutive corners, one set per corner
            rem_segments += [np.stack([p[:-1], p[1:]], axis=1) for p in points.transpose(1, 0, 2)]

            # Rectangles at the two ends of the curve
            for x1, x2 in (curve[0], curve[-1]):
                ax.add_patch(Rectangle(
                    (x1 + lo1, x2 + lo2), dx1, dx2,
                    edgecolor=color, facecolor="none", alpha=1,
                    linestyle="--", linewidth=0.5,
                ))

    if rem_segments:
        # One artist for all dashed segments instead of one Line2D per segment
        ax.add_collection(LineCollection(
            np.concatenate(rem_segments), colors=color, linewidths=0.5, linestyles="--",
        ))

    if show_center_point:
        ax.scatter(cp1, cp2, color=color)

    if add_patch:
        # Edges come as (x1 varies at x2 low, at x2 high, x2 varies at x1 low, at x1 high), each
        # running low to high; walk them as one closed loop so the polygon does not cross itself
        order = [(0, 1), (3, 1), (1, -1), (2, -1)] if len(coords_list1) == 4 else [(i, 1) for i in range(len(coords_list1))]
        x1 = np.concatenate([coords_list1[i][::s] for i, s in order])
        x2 = np.concatenate([coords_list2[i][::s] for i, s in order])
        ax.fill(x1, x2, color=color, alpha=0.2)

    return ax

def plot_n_to_3_solution_enclosure(
    tm1,
    tm2,
    tm3,
    ax=None,
    resolution=100,
    color="k",
    show_center_point=False,
    plot_remainder_bound=True,
    verbose=False,
):
    """
    Plot the solution enclosure between two Taylor models in 3D.

    Args:
        tm1 (taylor_model): The first Taylor model.
        tm2 (taylor_model): The second Taylor model.
        ax: The axes to plot on.
        resolution (int): The number of points to use for plotting.
        color (str): The color of the plot.
        show_center_point (bool): Whether to show the center point.
        plot_remainder_bound (bool): Whether to plot the remainder bound.
        verbose (bool): Whether to print verbose output.

    Returns:
        ax: The updated axes with the plotted solution enclosure.
    """

    # Expand symbol set so taylor models include same set
    symbs1 = set(tm1.tpol.symbol_set)
    symbs2 = set(tm2.tpol.symbol_set)
    symbs3 = set(tm3.tpol.symbol_set)
    not_in_1 = (symbs2 | symbs3) - symbs1
    not_in_2 = (symbs1 | symbs3) - symbs2
    not_in_3 = (symbs1 | symbs2) - symbs3

    tm_23_domain = tm2.domain | tm3.domain
    new_domains = {var: tm_23_domain[var] for var in not_in_1}
    tm_23_exp_point = tm2.exp_point | tm3.exp_point
    new_exp_points = {var: tm_23_exp_point[var] for var in not_in_1}
    tm1.extend_symbol_set([var for var in not_in_1], new_exp_points, new_domains)

    tm_13_domain = tm1.domain | tm3.domain
    new_domains = {var: tm_13_domain[var] for var in not_in_2}
    tm_13_exp_point = tm1.exp_point | tm3.exp_point
    new_exp_points = {var: tm_13_exp_point[var] for var in not_in_2}
    tm2.extend_symbol_set([var for var in not_in_2], new_exp_points, new_domains)

    tm_21_domain = tm2.domain | tm1.domain
    new_domains = {var: tm_21_domain[var] for var in not_in_3}
    tm_21_exp_point = tm2.exp_point | tm1.exp_point
    new_exp_points = {var: tm_21_exp_point[var] for var in not_in_3}
    tm3.extend_symbol_set([var for var in not_in_3], new_exp_points, new_domains)

    # Get coordinate lists for all combinations of hypercubes
    cp1, coords_list1 = get_solution_enclosure_ndim(tm1, resolution=resolution)
    cp2, coords_list2 = get_solution_enclosure_ndim(tm2, resolution=resolution)
    cp3, coords_list3 = get_solution_enclosure_ndim(tm3, resolution=resolution)

    assert len(coords_list2) == len(coords_list1)
    assert len(coords_list3) == len(coords_list1)

    # Remainder sizes are the same for every curve, so check them once
    dx1 = tm1.rem_bound.upper - tm1.rem_bound.lower
    dx2 = tm2.rem_bound.upper - tm2.rem_bound.lower
    dx3 = tm3.rem_bound.upper - tm3.rem_bound.lower
    draw_rem = plot_remainder_bound
    if draw_rem and dx1 == 0 and dx2 == 0 and dx3 == 0:
        draw_rem = False
        if verbose:
            print("Remainder bound is 0")
    if draw_rem and (np.isinf(dx1) or np.isinf(dx2) or np.isinf(dx3)):
        draw_rem = False
        if verbose:
            print("Remainder bound is infinity.")

    # Cube geometry, same vertex and face order as before
    lower = np.array([tm1.rem_bound.lower, tm2.rem_bound.lower, tm3.rem_bound.lower])
    cube = np.array([dx1, dx2, dx3]) * np.array([
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    ])  # (8, 3) corner offsets of one box
    faces = np.array([
        (0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
        (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
    ])
    edges = np.array([
        (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
        (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7),
    ])
    e0, e1 = edges.T

    all_faces = []
    for ls1, ls2, ls3 in zip(coords_list1, coords_list2, coords_list3):

        # Plot solution enclosure
        ax.plot(ls1, ls2, ls3, color=color, linewidth=0.5)

        if draw_rem:
            curve = np.column_stack([ls1, ls2, ls3])     # (N, 3)
            boxes = curve[:, None, :] + lower + cube     # (N, 8, 3)

            # Faces of every box on the curve: (N*6, 4, 3)
            all_faces.append(boxes[:, faces].reshape(-1, 4, 3))

            # Quads joining each box to the next: ((N-1)*12, 4, 3)
            a, b = boxes[:-1], boxes[1:]
            all_faces.append(
                np.stack([a[:, e0], a[:, e1], b[:, e1], b[:, e0]], axis=2).reshape(-1, 4, 3)
            )

    if all_faces:
        # One collection for the whole plot instead of one per curve
        ax.add_collection3d(Poly3DCollection(
            np.concatenate(all_faces),
            facecolors="cyan", edgecolors="k", linewidths=0.0005, alpha=0.005,
        ))

    if show_center_point:
        ax.scatter(cp1, cp2, cp3, color=color)

    return ax


def sample_domain(p, domain_size, n_samples_mc, margin=0.0, rng=None):
    """
    Samples points on a given domain.
    Args:
        p (tuple): The center point of the square (px, py).
        domain_size (float): The size of the domain.
        n_samples_mc (int): The number of samples to generate.
        margin (float): The margin from the edge of the domain.
        rng (np.random.Generator): Optional random number generator.

    Returns:
        np.ndarray: An array of shape (2, n_samples_mc) containing the sampled points.
    """
    # Specify random number generator
    if rng is None:
        rng = np.random.default_rng()

    px, py = p
    half = domain_size / 2 - margin  # Pull in slightly from the actual edge

    x_min, x_max = px - half, px + half
    y_min, y_max = py - half, py + half


    samples = []
    xs = rng.uniform(x_min, x_max, n_samples_mc)
    ys = rng.uniform(y_min, y_max, n_samples_mc)
    samples.extend(zip(xs, ys))

    return np.array(samples).T  # Shape: (2, n_samples_mc)

def sample_on_square_boundary(p, domain_size, n_samples_mc, margin=0.0, rng=None):
    """
    Samples points on the square boundary of a given domain. This function is used during Monte Carlo simulations to sample points more effectively.

    Args:
        p (tuple): The center point of the square (px, py).
        domain_size (float): The size of the domain.
        n_samples_mc (int): The number of samples to generate.
        margin (float): The margin from the edge of the domain.
        rng (np.random.Generator): Optional random number generator.

    Returns:
        np.ndarray: An array of shape (2, n_samples_mc) containing the sampled points.
    """
    # Specify random number generator
    if rng is None:
        rng = np.random.default_rng()

    px, py = p
    half = domain_size / 2 - margin  # Pull in slightly from the actual edge

    x_min, x_max = px - half, px + half
    y_min, y_max = py - half, py + half

    n_side = n_samples_mc // 4

    samples = []
    # Bottom side: y = y_min
    xs = rng.uniform(x_min, x_max, n_side)
    samples.extend(zip(xs, [y_min] * n_side))

    # Top side: y = y_max
    xs = rng.uniform(x_min, x_max, n_side)
    samples.extend(zip(xs, [y_max] * n_side))

    # Left side: x = x_min
    ys = rng.uniform(y_min, y_max, n_side)
    samples.extend(zip([x_min] * n_side, ys))

    # Right side: x = x_max
    ys = rng.uniform(y_min, y_max, n_side)
    samples.extend(zip([x_max] * n_side, ys))

    return np.array(samples).T  # Shape: (2, n_samples_mc)

def plot_2d_interval(intd_x1, intd_x2, ax=None, resolution=100, **kwargs):
    """
    Function that plots 2D intervals, to be used to plot2D intervals as a 'square'
    """

    intd_x1_vals = np.linspace(
        intd_x1.lower,
        intd_x1.upper,
        resolution,
    )
    intd_x2_vals = np.linspace(
        intd_x2.lower,
        intd_x2.upper,
        resolution,
    )

    coords = np.zeros((4 * resolution, 2))
    coords[0:100, :] = np.array([[intd_x1_vals[it], intd_x2.lower] for it in range(resolution)])
    coords[100:200, :] = np.array([[intd_x1.upper, intd_x2_vals[it]] for it in range(resolution)])
    coords[200:300, :] = np.array([[intd_x1_vals[-it-1], intd_x2.upper] for it in range(resolution)])
    coords[300:400, :] = np.array([[intd_x1.lower, intd_x2_vals[-it-1]] for it in range(resolution)])

    ax.plot(coords[:, 0], coords[:, 1], **kwargs)

    return ax



# --- Automatic domain splitting -------------------------------------------------------------------

# Sequential blues, light to dark, for the number of splits (steps 250..700 of the reference ramp;
# the lightest still has 2:1 contrast on white). More splits than steps reuse the darkest.
SPLIT_COLOURS = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]


def split_colour(splits):
    """Colour for a subdomain that was split this many times."""
    return SPLIT_COLOURS[min(splits, len(SPLIT_COLOURS) - 1)]


def add_split_legend(ax, splits, **legend_kwargs):
    """Legend with one patch per number of splits that occurs."""
    handles = [Patch(facecolor=split_colour(n), label=f"{n} split{'s' * (n != 1)}") for n in sorted(set(splits))]
    return ax.legend(handles=handles, **legend_kwargs)


def plot_ads_partition(subdomains, x="x1", y="x2", ax=None, legend=True):
    """
    The initial-condition box of every final subdomain, shaded by how often it was split.

    Parameters
    ----------
    subdomains : list of Subdomain
        Output of propagate_tm_validated_ads (all of them; only the final ones are drawn)
    x, y : str
        The two initial-condition variables on the axes
    """
    if ax is None:
        ax = plt.figure().add_subplot()
    final = [s for s in subdomains if not s.was_split]
    for s in final:
        dx, dy = s.domain[x], s.domain[y]
        ax.add_patch(Rectangle(
            (dx.lower, dy.lower), dx.upper - dx.lower, dy.upper - dy.lower,
            facecolor=split_colour(s.splits), edgecolor="white", linewidth=1,
        ))
    ax.set_xlim(min(s.domain[x].lower for s in final), max(s.domain[x].upper for s in final))
    ax.set_ylim(min(s.domain[y].lower for s in final), max(s.domain[y].upper for s in final))
    ax.set_xlabel(f"{x}(t0)")
    ax.set_ylabel(f"{y}(t0)")
    if legend:
        add_split_legend(ax, [s.splits for s in final], loc="upper right", fontsize="small")
    return ax


def plot_ads_enclosures(subdomains, ax=None, resolution=30, plot_remainder_bound=True, legend=True):
    """
    The final-time enclosure of every final subdomain (polynomial range and remainder bound) for a
    system of two state components, shaded by how often the subdomain was split.
    """
    if ax is None:
        ax = plt.figure().add_subplot()
    final = [s for s in subdomains if not s.was_split]
    for s in final:
        tm1, tm2 = (taylor_model(tm) for tm in s.tms[-1])  # copies: the plot extends symbol sets
        plot_n_to_2_solution_enclosure(
            tm1, tm2, ax=ax, color=split_colour(s.splits), resolution=resolution,
            plot_remainder_bound=plot_remainder_bound,
        )
    if legend:
        add_split_legend(ax, [s.splits for s in final], loc="best", fontsize="small")
    return ax
