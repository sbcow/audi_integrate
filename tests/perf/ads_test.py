"""Automatic domain splitting on Lotka-Volterra with a wide initial box (width 0.2), where the
truncation of the Taylor models drives the remainder late in the orbit (a few minutes)."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from audi_integrate import final_subdomains, propagate_tm_validated_ads
from audi_integrate.ads import truncation_estimate
from helpers import IC, tm_value_bounds

pytestmark = pytest.mark.perf

DS, TF, EPS, MAX_SPLITS = 0.2, 4.2, 1e-5, 2
WIDTH = lambda iv: iv.upper - iv.lower


@pytest.fixture(scope="module")
def runs(lv):
    args = (lv["f"], lv["x_vec"], lv["t"], IC, 6, 4, DS, EPS)
    plain = propagate_tm_validated_ads(*args, max_splits=0, t0=0.0, tf=TF)
    split = propagate_tm_validated_ads(*args, max_splits=MAX_SPLITS, t0=0.0, tf=TF)
    return plain, split


def test_splits_happen_and_cover_the_box(runs):
    _, split = runs
    final = final_subdomains(split)
    assert len(final) > 2 and all(s.th[-1] == TF for s in final)
    assert sum(WIDTH(s.domain["x1"]) * WIDTH(s.domain["x2"]) for s in final) == pytest.approx(DS**2)


def test_every_subdomain_encloses_exact_solutions(runs, lv):
    _, split = runs
    rng = np.random.default_rng(0)
    for s in final_subdomains(split):
        d1, d2 = s.domain["x1"], s.domain["x2"]
        p0 = np.array([rng.uniform(d1.lower, d1.upper, 30), rng.uniform(d2.lower, d2.upper, 30)])
        flat = lambda t, y: lv["rhs"](t, y.reshape(2, -1)).ravel()
        end = solve_ivp(flat, (0.0, TF), p0.ravel(), rtol=1e-12, atol=1e-12).y[:, -1].reshape(2, -1)
        for x0, xe in zip(p0.T, end.T):
            for tm, e in zip(s.tms[-1], xe):
                lo, hi = tm_value_bounds(tm, {"x1": x0[0], "x2": x0[1]})
                assert lo - 1e-12 <= e <= hi + 1e-12


def test_splitting_lowers_truncation_and_remainder(runs):
    plain, split = runs
    final = final_subdomains(split)
    est = lambda tms: max(truncation_estimate(tm) for tm in tms)
    rem = lambda tms: max(WIDTH(tm.rem_bound) for tm in tms)
    assert max(est(s.tms[-1]) for s in final) < est(plain[0].tms[-1]) / 10
    assert max(rem(s.tms[-1]) for s in final) < rem(plain[0].tms[-1])
