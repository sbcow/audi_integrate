"""Variable-step validated Taylor integration (propagate_tm_validated_vss): short runs."""

import numpy as np
import pytest
import sympy as sp

from audi_integrate import propagate_tm_validated_vss
from helpers import DOMAIN_SIZE, IC, assert_encloses, assert_pointwise_encloses, mc_endpoints, symbols


def test_time_grid_and_shape(rot):
    tm_d, th = propagate_tm_validated_vss(
        rot["f"], rot["x_vec"], rot["t"], [1.0, 0.0], 4, 4, 0.1, t0=0.0, tf=0.5, eps_abs=1e-8, eps_rel=1e-8
    )
    assert th[0] == 0.0 and th[-1] == 0.5
    assert np.all(np.diff(th) > 0)
    assert len(tm_d) == len(th) and all(len(row) == 2 for row in tm_d)


def test_encloses_exact_rotation(rot):
    tf = 0.5
    tm_d, th = propagate_tm_validated_vss(
        rot["f"], rot["x_vec"], rot["t"], [1.0, 0.0], 4, 4, 0.1, t0=0.0, tf=tf, eps_abs=1e-8, eps_rel=1e-8
    )
    assert_pointwise_encloses(tm_d[-1], ["x1", "x2"], [1.0, 0.0], 0.1, lambda p: rot["exact"](p, tf))


def test_tighter_tolerance_takes_more_steps(rot):
    steps = []
    for eps in (1e-4, 1e-10):
        _, th = propagate_tm_validated_vss(
            rot["f"], rot["x_vec"], rot["t"], [1.0, 0.0], 4, 4, 0.1, t0=0.0, tf=0.5, eps_abs=eps, eps_rel=eps
        )
        steps.append(len(th))
    assert steps[0] < steps[1]


@pytest.mark.parametrize("eps", [1e-3, 1e-1])
def test_loose_tolerance_finishes_and_encloses(lv, eps):
    """Loose tolerances used to swing between dt_min and big steps, or abort when no enclosure was found."""
    tf = 0.5
    tm_d, th = propagate_tm_validated_vss(
        lv["f"], lv["x_vec"], lv["t"], IC, 4, 4, DOMAIN_SIZE, t0=0.0, tf=tf, eps_abs=eps, eps_rel=eps
    )
    assert th[-1] == tf and len(th) < 200
    assert_encloses(tm_d[-1], mc_endpoints(lv["rhs"], tf))


def test_start_at_equilibrium():
    """x' = sin(x) from x = 0: every derivative is 0 at the start, so the first step proposal is inf."""
    t, (x,) = symbols("x")
    tm_d, th = propagate_tm_validated_vss([sp.sin(x)], [x], t, [0.0], 4, 4, 0.05, t0=0.0, tf=0.5)
    assert th[-1] == 0.5 and len(th) > 2


def test_start_at_equilibrium_encloses_exact_solution():
    t, (x,) = symbols("x")
    tm_d, th = propagate_tm_validated_vss([sp.sin(x)], [x], t, [0.0], 4, 4, 0.05, t0=0.0, tf=0.5)
    assert_pointwise_encloses(
        tm_d[-1], ["x"], [0.0], 0.05, lambda p: [2 * np.arctan(np.tan(p[0] / 2) * np.exp(0.5))]
    )


def test_unreachable_tolerance_raises(rot):
    with pytest.raises(RuntimeError):
        propagate_tm_validated_vss(
            rot["f"], rot["x_vec"], rot["t"], [1.0, 0.0], 2, 2, 0.1, t0=0.0, tf=1.0,
            dt_min=0.2, eps_abs=1e-30, eps_rel=0.0,
        )
