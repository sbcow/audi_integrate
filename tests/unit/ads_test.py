"""Automatic domain splitting (src/audi_integrate/ads.py): truncation estimate, splitting, and the
propagation driver on a nonlinear system with a known exact solution."""

import numpy as np
import pytest
from pyaudi import gdual_double as gdual
from pyaudi import int_d, taylor_model
from scipy.special import binom

from audi_integrate import propagate_tm_validated, propagate_tm_validated_vss
from audi_integrate.ads import (
    exponential_fit_estimate,
    final_subdomains,
    needs_split,
    normalised_coefficients,
    propagate_tm_validated_ads,
    split_direction,
    split_tms,
    truncation_estimate,
)
from helpers import symbols, tm_value_bounds


def tm_var(name, centre, half_width, order):
    """The identity Taylor model of one variable on [centre - half_width, centre + half_width]."""
    return taylor_model(
        gdual(centre, name, order), int_d(0.0, 0.0), {name: centre},
        {name: int_d(centre - half_width, centre + half_width)},
    )


# x1' = -x1^2, x2' = x1 x2: nonlinear, with exact solution x1 = a / (1 + a t), x2 = b (1 + a t)
def nonlinear():
    t, (x1, x2) = symbols("x1", "x2")
    exact = lambda p, T: [p[0] / (1 + p[0] * T), p[1] * (1 + p[0] * T)]
    return t, [x1, x2], [-x1**2, x1 * x2], exact


IC, DS = [1.0, 1.0], 0.5
TH = list(np.linspace(0.0, 1.0, 11))
WIDTH = lambda iv: iv.upper - iv.lower


def assert_subdomain_encloses(tms, domain, exact, T, n=60, seed=0, tol=1e-12):
    """Pointwise check on a rectangular subdomain: exact(x0) in p(x0) + remainder for random x0."""
    rng = np.random.default_rng(seed)
    names = sorted(domain)
    for _ in range(n):
        p = [rng.uniform(domain[v].lower, domain[v].upper) for v in names]
        for i, (tm, e) in enumerate(zip(tms, exact(p, T))):
            lo, hi = tm_value_bounds(tm, dict(zip(names, p)))
            assert lo - tol <= e <= hi + tol, f"component {i}: {e} not in [{lo}, {hi}] at x0 = {p}, t = {T}"


@pytest.fixture(scope="module")
def ads_fixed():
    t, x_vec, f, exact = nonlinear()
    subs = propagate_tm_validated_ads(f, x_vec, t, IC, 4, 3, DS, 1e-5, max_splits=4, th=TH)
    return subs, exact


# --- truncation estimate --------------------------------------------------------------------------


def test_exponential_fit_recovers_an_exact_exponential():
    sizes = 3.0 * np.exp(-0.7 * np.arange(6))
    assert exponential_fit_estimate(sizes) == pytest.approx(3.0 * np.exp(-0.7 * 6))


def test_exponential_fit_skips_zero_orders_and_needs_two_points():
    sizes = 2.0 * 0.5 ** np.arange(7)
    sizes[[1, 3, 5]] = 0.0  # an even function: odd orders vanish, the fit uses the others
    assert exponential_fit_estimate(sizes) == pytest.approx(2.0 * 0.5**7)
    assert exponential_fit_estimate([1.0, 0.0, 0.0]) == 0.0
    assert exponential_fit_estimate([0.0, 0.0]) == 0.0


def test_estimate_reproduces_the_paper_example():
    """Fig. 4 of Wittig et al. (2015): sqrt(1 + x/2) to order 9 on [-1, 1]; the fit predicts the
    size of the 10th-order term (|binom(1/2, 10)| / 2^10 = 9.1e-6) to within a small factor."""
    x = tm_var("x", 0.0, 1.0, 9)
    estimate = truncation_estimate((1 + x / 2).sqrt())
    exact = abs(binom(0.5, 10)) / 2**10
    assert exact / 3 < estimate < exact * 3


def test_coefficients_are_normalised_to_the_unit_box():
    """x^2 on [2.9, 3.1] around 3: (3 + d)^2 = 9 + 6 d + d^2 with d = 0.1 u, u in [-1, 1]."""
    x = tm_var("x", 3.0, 0.1, 4)
    c = normalised_coefficients(x * x)
    assert c[(0,)] == pytest.approx(9.0) and c[(1,)] == pytest.approx(0.6) and c[(2,)] == pytest.approx(0.01)
    assert set(c) == {(0,), (1,), (2,)}  # zero coefficients are left out


def test_split_direction_is_the_variable_with_the_largest_truncation_error():
    x, y = tm_var("x", 0.0, 1.0, 6), tm_var("y", 0.0, 1.0, 6)
    tms = [(x / 10 + y).exp(), (x / 5).exp()]  # terms of degree m decay like 1/m! in y, 0.1^m/m! in x
    assert truncation_estimate(tms[0], "y") > 100 * truncation_estimate(tms[0], "x")
    assert split_direction(tms) == "y"
    assert truncation_estimate(x, "y") == 0.0  # x does not depend on y


def test_needs_split_compares_with_the_tolerance():
    tm = (tm_var("x", 0.0, 1.0, 6) / 2).exp()
    e = truncation_estimate(tm)
    assert needs_split([tm], e / 2) and not needs_split([tm], e * 2)


# --- splitting ------------------------------------------------------------------------------------


def test_split_halves_reproduce_the_polynomial_exactly():
    x, y = tm_var("x", 1.0, 0.25, 4), tm_var("y", 3.0, 0.25, 4)
    tms = [x * y.exp(), (x - y) ** 3]
    tms[0].rem_bound = int_d(-1e-6, 2e-6)
    lower, upper = split_tms(tms, "x")

    assert lower[0].domain["x"].lower == 0.75 and lower[0].domain["x"].upper == 1.0
    assert upper[0].domain["x"].lower == 1.0 and upper[0].domain["x"].upper == 1.25
    assert lower[0].exp_point["x"] == 0.875 and upper[0].exp_point["x"] == 1.125
    assert lower[0].domain["y"].upper == 3.25 and lower[0].exp_point["y"] == 3.0  # other variable untouched
    assert (lower[0].rem_bound.lower, lower[0].rem_bound.upper) == (-1e-6, 2e-6)

    rng = np.random.default_rng(0)
    for half, (a, b) in ((lower, (0.75, 1.0)), (upper, (1.0, 1.25))):
        for _ in range(20):
            px, py = rng.uniform(a, b), rng.uniform(2.75, 3.25)
            for new, old in zip(half, tms):
                assert tm_value_bounds(new, {"x": px, "y": py})[0] == pytest.approx(
                    tm_value_bounds(old, {"x": px, "y": py})[0], rel=1e-13
                )


def test_split_shrinks_order_n_terms_by_2_to_the_n():
    x = tm_var("x", 0.0, 1.0, 5)
    lower, _ = split_tms([x**5], "x")
    assert normalised_coefficients(lower[0])[(5,)] == pytest.approx(1 / 2**5)


def test_split_keeps_components_that_do_not_depend_on_the_variable():
    x, y = tm_var("x", 0.0, 1.0, 3), tm_var("y", 0.0, 1.0, 3)
    lower, upper = split_tms([x, y], "x")
    assert "x" not in upper[1].domain and upper[1].domain["y"].upper == 1.0
    assert lower[0].domain["x"].upper == 0.0


# --- hooks in the propagators ---------------------------------------------------------------------


def test_fixed_step_stop_and_restart_match_one_run():
    t, x_vec, f, _ = nonlinear()
    full = propagate_tm_validated(f, x_vec, t, IC, 4, 3, TH, DS)
    calls = []
    stop = lambda tms: calls.append(1) or len(calls) == 3
    first = propagate_tm_validated(f, x_vec, t, IC, 4, 3, TH, DS, stop=stop)
    assert len(first) == 4  # th[0] plus the three steps before stop returned True

    rest = propagate_tm_validated(f, x_vec, t, IC, 4, 3, TH[3:], DS, tms0=first[-1])
    for a, b in zip(rest[-1], full[-1]):
        assert a.tpol.constant_cf == pytest.approx(b.tpol.constant_cf, rel=1e-14)
        assert WIDTH(a.rem_bound) == pytest.approx(WIDTH(b.rem_bound), rel=1e-12)


def test_stop_is_not_asked_at_the_final_time():
    t, x_vec, f, _ = nonlinear()
    out = propagate_tm_validated(f, x_vec, t, IC, 4, 3, TH[:3], DS, stop=lambda tms: False)
    assert len(out) == 3
    out = propagate_tm_validated(f, x_vec, t, IC, 4, 3, TH[:2], DS, stop=lambda tms: True)
    assert len(out) == 2  # one step, and that is the end: nothing to stop


def test_variable_step_stop_and_restart():
    t, x_vec, f, exact = nonlinear()
    tm_d, th = propagate_tm_validated_vss(f, x_vec, t, IC, 4, 3, DS, t0=0.0, tf=0.5, stop=lambda tms: True)
    assert len(th) == 2 and 0.0 < th[1] < 0.5  # stopped after the first accepted step
    rest, th2 = propagate_tm_validated_vss(f, x_vec, t, IC, 4, 3, DS, t0=th[1], tf=0.5, tms0=tm_d[-1])
    assert th2[0] == th[1] and th2[-1] == 0.5
    box = {"x1": int_d(0.75, 1.25), "x2": int_d(0.75, 1.25)}
    assert_subdomain_encloses(rest[-1], box, exact, 0.5)


# --- the driver -----------------------------------------------------------------------------------


def test_final_subdomains_partition_the_initial_box(ads_fixed):
    subs, _ = ads_fixed
    final = final_subdomains(subs)
    assert len(final) > 1 and all(s.th[-1] == TH[-1] for s in final)
    area = sum(WIDTH(s.domain["x1"]) * WIDTH(s.domain["x2"]) for s in final)
    assert area == pytest.approx(DS**2)
    # no overlaps: every sampled point lies in exactly one subdomain
    rng = np.random.default_rng(1)
    for p in rng.uniform(0.75, 1.25, (200, 2)):
        inside = [s for s in final if all(s.domain[v].lower <= c <= s.domain[v].upper for v, c in zip(("x1", "x2"), p))]
        assert len(inside) == 1


def test_every_subdomain_encloses_the_exact_solution(ads_fixed):
    subs, exact = ads_fixed
    for s in subs:
        for tms, T in zip(s.tms, s.th):
            assert_subdomain_encloses(tms, s.domain, exact, T, n=15)


def test_splits_follow_the_tolerance_and_the_limit(ads_fixed):
    subs, _ = ads_fixed
    assert max(s.splits for s in subs) <= 4
    for s in subs:
        # below the tolerance at every step but the last, which may trigger the split
        assert not any(needs_split(tms, 1e-5) for tms in s.tms[1:-1]) or s.splits == 4
        if s.was_split:
            assert needs_split(s.tms[-1], 1e-5) and s.splits < 4
    children = [s for s in subs if s.splits > 0]
    assert len(children) == 2 * sum(s.was_split for s in subs)


def test_no_splits_is_the_plain_propagation():
    t, x_vec, f, _ = nonlinear()
    subs = propagate_tm_validated_ads(f, x_vec, t, IC, 4, 3, DS, 1e-12, max_splits=0, th=TH)
    plain = propagate_tm_validated(f, x_vec, t, IC, 4, 3, TH, DS)
    assert len(subs) == 1 and subs[0].th == TH and not subs[0].was_split
    assert [WIDTH(tm.rem_bound) for tm in subs[0].tms[-1]] == [WIDTH(tm.rem_bound) for tm in plain[-1]]


def test_splitting_lowers_the_truncation_estimate_at_the_end(ads_fixed):
    t, x_vec, f, _ = nonlinear()
    plain = propagate_tm_validated(f, x_vec, t, IC, 4, 3, TH, DS)
    subs, _ = ads_fixed
    worst_split = max(truncation_estimate(tm) for s in final_subdomains(subs) for tm in s.tms[-1])
    assert worst_split < max(truncation_estimate(tm) for tm in plain[-1]) / 10


def test_variable_step_driver(ads_fixed):
    t, x_vec, f, exact = nonlinear()
    subs = propagate_tm_validated_ads(f, x_vec, t, IC, 4, 3, DS, 1e-5, max_splits=2, t0=0.0, tf=0.6)
    final = final_subdomains(subs)
    assert len(final) > 1 and all(s.th[-1] == 0.6 for s in final)
    for s in final:
        assert_subdomain_encloses(s.tms[-1], s.domain, exact, 0.6, n=20)


def test_driver_needs_either_a_grid_or_start_and_end():
    t, x_vec, f, _ = nonlinear()
    with pytest.raises(ValueError, match="either th"):
        propagate_tm_validated_ads(f, x_vec, t, IC, 4, 3, DS, 1e-5, th=TH, t0=0.0, tf=1.0)
    with pytest.raises(ValueError, match="either th"):
        propagate_tm_validated_ads(f, x_vec, t, IC, 4, 3, DS, 1e-5, t0=0.0)

