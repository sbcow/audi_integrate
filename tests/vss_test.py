import numpy as np
import pytest

from audi_integrate import propagate_tm_validated_vss
from audi_integrate.val_int import enforce_ss, initial_step_size, propose_step_size
from conftest import IC, DOMAIN_SIZE, mc_endpoints, assert_encloses


def test_enforce_ss_clamps():
    assert enforce_ss(1e-9, 1e-6, 1.0) == 1e-6
    assert enforce_ss(5.0, 1e-6, 1.0) == 1.0
    assert enforce_ss(0.1, 1e-6, 1.0) == 0.1


def test_propose_step_size_direction():
    E, h, k = np.array([1e-6]), 0.1, 5
    assert propose_step_size(E, h, err=np.array([1e-12]), k=k, accepted=True) > h  # small error: grow
    assert propose_step_size(E, h, err=np.array([1e-3]), k=k, accepted=False) < h  # large error: shrink


def test_initial_step_size_zero_derivative_is_infinite():
    """At an equilibrium the formula gives inf; the caller must clamp it with enforce_ss."""
    assert initial_step_size(np.array([0.0]), np.array([1e-12]), 5) == np.inf


@pytest.mark.parametrize("eps", [1e-3, 1e-1])
def test_vss_finishes_and_encloses(lv, eps):
    """Loose tolerances used to swing between dt_min and big steps, or abort when no enclosure was found."""
    tf = 1.0
    tm_d, th = propagate_tm_validated_vss(
        lv["f"], lv["x_vec"], lv["t"], IC, 4, 4, DOMAIN_SIZE, t0=0.0, tf=tf, eps_abs=eps, eps_rel=eps
    )
    assert th[0] == 0.0 and th[-1] == tf
    assert len(th) < 300
    assert_encloses(tm_d[-1], mc_endpoints(lv["rhs"], tf))
