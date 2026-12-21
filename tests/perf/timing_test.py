"""Time budgets for the expensive operations, so a slowdown shows up as a failing test.
Budgets are about 4x the time measured on the development machine (Dec 2026); raise them on a
slower machine with AUDI_PERF_FACTOR=2 (or more). Run with: pytest -m perf"""

import os
import time

import numpy as np
import pytest
from pyaudi import int_d

from audi_integrate import generate_time_derivatives_recursive, propagate_validated_step, rk78_t
from audi_integrate.val_int import _initial_tms
from helpers import DOMAIN_SIZE, IC

pytestmark = pytest.mark.perf
FACTOR = float(os.environ.get("AUDI_PERF_FACTOR", "1"))


def seconds(fn):
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def test_symbolic_derivatives_order_12(lv):
    """Measured 3.7 s."""
    s = seconds(lambda: generate_time_derivatives_recursive(lv["f"], lv["x_vec"], lv["t"], 12))
    assert s < 15 * FACTOR, f"{s:.1f} s"


def test_one_validated_step_time_order_6(lv):
    """Measured 0.3 s alone, 0.8 s with other tests running."""
    _, lam = generate_time_derivatives_recursive(lv["f"], lv["x_vec"], lv["t"], 8)
    tms = _initial_tms(lv["x_vec"], IC, 4, DOMAIN_SIZE, int_d(0, 0))
    s = seconds(lambda: propagate_validated_step(tms, 0.0, 0.05, lam, t_order=6))
    assert s < 2.5 * FACTOR, f"{s:.2f} s"


def test_rk78_twenty_thousand_steps(lv):
    """Measured 0.7 s."""
    th = np.linspace(0.0, 54.9, 20001)
    s = seconds(lambda: rk78_t(lv["rhs"], 0.0, np.array([1.0, 3.0]), th))
    assert s < 3 * FACTOR, f"{s:.2f} s"
