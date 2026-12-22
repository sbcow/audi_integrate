"""plotting_functions.py: samplers, enclosure geometry, and smoke tests of every plot (Agg backend)."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pyaudi import int_d

from audi_integrate import (
    plot_2d_interval,
    plot_n_to_2_solution_enclosure,
    sample_domain,
    sample_on_square_boundary,
)
from audi_integrate.plotting_functions import (
    add_to_legend,
    get_enclosure_line_coords_ndim,
    get_solution_enclosure_ndim,
    plot_func,
    plot_n_to_3_solution_enclosure,
    plot_taylor_model_1d,
    plot_taylor_model_2d,
)
from audi_integrate.val_int import _initial_tms
from helpers import symbols


def box_tms(names, ic, ds=0.1, order=2):
    _, x_vec = symbols(*names)
    return _initial_tms(x_vec, ic, order, ds, int_d(0.0, 0.0))


def mixed_pair(rem=(0.0, 0.0)):
    """Two Taylor models over (a, b): a + 2b and a*b, around (1, 0) on a box of width 0.1."""
    a, b = box_tms(["a", "b"], [1.0, 0.0])
    tm1, tm2 = a + 2 * b, a * b
    tm1.rem_bound = int_d(*rem)
    tm2.rem_bound = int_d(*rem)
    return tm1, tm2


def axes3d():
    return plt.figure().add_subplot(projection="3d")


# --- samplers ----------------------------------------------------------------------------------


def test_sample_domain_shape_bounds_and_seed():
    pts = sample_domain((1.0, 3.0), 0.1, 50, rng=np.random.default_rng(1))
    assert pts.shape == (2, 50)
    assert np.all(np.abs(pts - np.array([[1.0], [3.0]])) <= 0.05)
    assert np.array_equal(pts, sample_domain((1.0, 3.0), 0.1, 50, rng=np.random.default_rng(1)))


def test_sample_domain_margin_pulls_points_inwards():
    pts = sample_domain((0.0, 0.0), 1.0, 200, margin=0.2, rng=np.random.default_rng(0))
    assert np.all(np.abs(pts) <= 0.3)


def test_sample_on_square_boundary_points_are_on_the_boundary():
    pts = sample_on_square_boundary((1.0, 3.0), 0.1, 40, rng=np.random.default_rng(0))
    assert pts.shape == (2, 40)
    dx, dy = np.abs(pts[0] - 1.0), np.abs(pts[1] - 3.0)
    on_edge = np.isclose(dx, 0.05) | np.isclose(dy, 0.05)
    assert on_edge.all() and np.all(dx <= 0.05 + 1e-12) and np.all(dy <= 0.05 + 1e-12)
    assert [np.isclose(pts[1], 2.95).sum(), np.isclose(pts[1], 3.05).sum()] == [10, 10]


@pytest.mark.xfail(strict=True, reason="known bug: returns 4 * (n // 4) samples")
def test_sample_on_square_boundary_returns_n_samples():
    assert sample_on_square_boundary((0.0, 0.0), 1.0, 10).shape == (2, 10)


# --- enclosure geometry ------------------------------------------------------------------------


def test_enclosure_line_follows_the_polynomial():
    tm1, _ = mixed_pair()  # a + 2b
    line = get_enclosure_line_coords_ndim(tm1, "a", {"b": 0}, resolution=5)
    assert np.allclose(line, np.linspace(0.95, 1.05, 5) + 2 * -0.05)
    line = get_enclosure_line_coords_ndim(tm1, "a", {"b": 1}, resolution=5)
    assert np.allclose(line, np.linspace(0.95, 1.05, 5) + 2 * 0.05)


def test_enclosure_line_rejects_bad_corner_flag():
    tm1, _ = mixed_pair()
    with pytest.raises(RuntimeError, match="Only 0 and 1 allowed"):
        get_enclosure_line_coords_ndim(tm1, "a", {"b": 2})


@pytest.mark.parametrize("ndim", [2, 3])
def test_solution_enclosure_has_one_line_per_box_edge(ndim):
    tms = box_tms(["a", "b", "c"][:ndim], [1.0, 2.0, 3.0][:ndim])
    tm = sum(tms[1:], tms[0])
    centre, lines = get_solution_enclosure_ndim(tm, resolution=7)
    assert centre == pytest.approx(6.0 if ndim == 3 else 3.0)
    assert len(lines) == ndim * 2 ** (ndim - 1)  # edges of an ndim-cube
    assert all(len(line) == 7 for line in lines)


# --- enclosure plots ---------------------------------------------------------------------------


def test_plot_n_to_2_draws_edges_patch_and_remainder():
    tm1, tm2 = mixed_pair(rem=(-1e-3, 1e-3))
    ax = plt.figure().add_subplot()
    plot_n_to_2_solution_enclosure(tm1, tm2, ax=ax, resolution=10, show_center_point=True)
    assert len(ax.lines) == 4  # four edges of the image of the box
    assert any(isinstance(c, LineCollection) for c in ax.collections)  # dashed remainder segments
    assert len(ax.patches) == 4 * 2 + 1  # remainder boxes at both ends of every edge, plus the fill


def test_plot_n_to_2_patch_is_the_box_not_a_crossed_polygon():
    """The fill walks the four edges as one loop: for an identity map its area is the box area."""
    tm1, tm2 = box_tms(["x", "y"], [1.0, 2.0], ds=0.1)
    ax = plt.figure().add_subplot()
    plot_n_to_2_solution_enclosure(tm1, tm2, ax=ax, resolution=10, plot_remainder_bound=False)
    x, y = ax.patches[-1].get_xy().T
    area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    assert area == pytest.approx(0.1 * 0.1)


def test_plot_n_to_2_skips_zero_remainder():
    tm1, tm2 = mixed_pair()
    ax = plt.figure().add_subplot()
    plot_n_to_2_solution_enclosure(tm1, tm2, ax=ax, resolution=10, add_patch=False)
    assert len(ax.lines) == 4 and not ax.collections and not ax.patches


def test_plot_n_to_2_extends_models_with_different_variables():
    a, b = box_tms(["a", "b"], [1.0, 0.0])
    ax = plt.figure().add_subplot()
    plot_n_to_2_solution_enclosure(a, b, ax=ax, resolution=10)
    assert len(ax.lines) == 4


@pytest.mark.xfail(strict=True, reason="known bug: plotting extends the caller's Taylor models in place")
def test_plot_n_to_2_leaves_inputs_unchanged():
    a, b = box_tms(["a", "b"], [1.0, 0.0])
    plot_n_to_2_solution_enclosure(a, b, ax=plt.figure().add_subplot(), resolution=10)
    assert a.tpol.symbol_set == ["a"]


def test_plot_n_to_3_draws_edges_and_remainder_boxes():
    a, b, c = box_tms(["a", "b", "c"], [1.0, 2.0, 3.0])
    tms = [a + b, b * c, a - c]
    for tm in tms:
        tm.rem_bound = int_d(-1e-3, 1e-3)
    ax = axes3d()
    plot_n_to_3_solution_enclosure(*tms, ax=ax, resolution=5, show_center_point=True)
    assert len(ax.lines) == 12  # edges of a cube
    assert any(isinstance(c, Poly3DCollection) for c in ax.collections)


# --- Taylor model and function plots -----------------------------------------------------------


def test_plot_taylor_model_1d():
    (x,) = box_tms(["x"], [1.0], ds=0.4)
    tm = x * x
    tm.rem_bound = int_d(-0.01, 0.01)
    ax = plot_taylor_model_1d(tm, n_of_points=20, buffer=0.1)
    assert len(ax.lines) == 2
    assert ax.get_xlim() == pytest.approx((0.7, 1.3))
    lower, upper = (line.get_ydata() for line in ax.lines)
    assert np.allclose(upper - lower, 0.02)


@pytest.mark.parametrize("plot_type", ["surface", "contour", "wireframe"])
def test_plot_taylor_model_2d(plot_type):
    tm1, _ = mixed_pair(rem=(-0.01, 0.01))
    ax = plot_taylor_model_2d(tm1, ax=axes3d(), n_of_points=5, plot_type=plot_type, buffer=0.1)
    first, second = (tm1.domain[v] for v in tm1.domain)
    assert ax.get_xlim() == pytest.approx((first.lower - 0.1, first.upper + 0.1))
    assert ax.get_ylim() == pytest.approx((second.lower - 0.1, second.upper + 0.1))
    assert ax.collections


@pytest.mark.xfail(strict=True, reason="known bug: ax=None creates 2-D axes, which cannot draw a surface")
def test_plot_taylor_model_2d_without_axes():
    tm1, _ = mixed_pair()
    plot_taylor_model_2d(tm1, n_of_points=5)


def test_plot_func_1d_and_2d():
    ax = plt.figure().add_subplot()
    plot_func(ax, np.sin, {"x": int_d(0.0, 1.0)})
    assert np.allclose(ax.lines[0].get_ydata(), np.sin(np.linspace(0, 1, 100)))
    ax3 = plot_func(axes3d(), lambda x, y: x * y, {"x": int_d(0, 1), "y": int_d(0, 1)}, n_of_points=5)
    assert ax3.collections


def test_plot_func_rejects_higher_dimensions():
    with pytest.raises(RuntimeError, match="not implemented"):
        plot_func(None, None, {"x": int_d(0, 1), "y": int_d(0, 1), "z": int_d(0, 1)})


@pytest.mark.xfail(strict=True, reason="known bug: the 2-D plot only accepts variables named x and y")
def test_plot_func_2d_with_other_variable_names():
    plot_func(axes3d(), lambda a, b: a * b, {"a": int_d(0, 1), "b": int_d(0, 1)}, n_of_points=5)


def test_add_to_legend_avoids_duplicates():
    ax = plt.figure().add_subplot()
    add_to_legend(ax, "r", "first")
    add_to_legend(ax, "r", "first")
    add_to_legend(ax, "b", "second", is_patch=False)
    assert [t.get_text() for t in ax.get_legend().texts] == ["first", "second"]


# --- intervals ---------------------------------------------------------------------------------


def test_plot_2d_interval_draws_closed_rectangle():
    ax = plot_2d_interval(int_d(0, 1), int_d(2, 4), ax=plt.figure().add_subplot(), c="k")
    x, y = ax.lines[0].get_data()
    assert len(x) == 400
    assert (x.min(), x.max(), y.min(), y.max()) == (0, 1, 2, 4)
    assert (x[0], y[0]) == (x[-1], y[-1])


@pytest.mark.xfail(strict=True, reason="known bug: slices are hard-coded for resolution=100")
def test_plot_2d_interval_other_resolution():
    plot_2d_interval(int_d(0, 1), int_d(2, 4), ax=plt.figure().add_subplot(), resolution=10)


@pytest.mark.xfail(strict=True, reason="known bug: ax=None is accepted but not handled")
def test_plot_2d_interval_without_axes():
    plot_2d_interval(int_d(0, 1), int_d(2, 4))


# --- automatic domain splitting -------------------------------------------------------------------


@pytest.fixture(scope="module")
def split_run():
    """x1' = -x1^2, x2' = x1 x2 on a wide box: splits after the first step."""
    from audi_integrate import propagate_tm_validated_ads

    t, (x1, x2) = symbols("x1", "x2")
    return propagate_tm_validated_ads(
        [-x1**2, x1 * x2], [x1, x2], t, [1.0, 1.0], 4, 3, 0.5, 1e-5, max_splits=2, th=[0.0, 0.1, 0.2]
    )


def test_plot_ads_partition_draws_one_rectangle_per_final_subdomain(split_run):
    from audi_integrate import final_subdomains, plot_ads_partition
    from audi_integrate.plotting_functions import split_colour

    final = final_subdomains(split_run)
    ax = plot_ads_partition(split_run)
    rects = [p for p in ax.patches if isinstance(p, Rectangle)]
    assert len(rects) == len(final) > 1
    assert sum(r.get_width() * r.get_height() for r in rects) == pytest.approx(0.25)
    assert {r.get_facecolor()[:3] for r in rects} == {to_rgb(split_colour(s.splits)) for s in final}
    assert ax.get_xlim() == (0.75, 1.25) and ax.get_legend() is not None


def test_plot_ads_enclosures_draws_every_final_subdomain_and_leaves_inputs_alone(split_run):
    from audi_integrate import final_subdomains, plot_ads_enclosures

    final = final_subdomains(split_run)
    before = [sorted(tm.domain) for s in final for tm in s.tms[-1]]
    ax = plot_ads_enclosures(split_run, resolution=5)
    assert len([p for p in ax.patches if isinstance(p, Polygon)]) == len(final)  # one filled enclosure each
    assert [sorted(tm.domain) for s in final for tm in s.tms[-1]] == before


def test_split_colour_saturates():
    from audi_integrate.plotting_functions import SPLIT_COLOURS, split_colour

    assert split_colour(0) == SPLIT_COLOURS[0] and split_colour(99) == SPLIT_COLOURS[-1]
