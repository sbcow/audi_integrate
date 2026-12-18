import numpy as np

from audi_integrate import propagate_tm_validated_picard
from conftest import IC, DOMAIN_SIZE, mc_endpoints, assert_encloses


def test_picard_monte_carlo_inclusion(lv):
    th = list(np.linspace(0.0, 0.05, 6))
    tm_d = propagate_tm_validated_picard(
        lv["rhs"], lv["x_vec"], lv["t"], IC, 4, th, DOMAIN_SIZE, n_it=20
    )
    assert tm_d.shape == (len(th), 2)
    assert_encloses(tm_d[-1], mc_endpoints(lv["rhs"], th[-1]))
