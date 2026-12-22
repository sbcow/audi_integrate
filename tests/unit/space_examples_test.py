"""The space examples: stepping helpers in space_utils and the three models, against scipy solutions."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import space_cr3bp_wsb as wsb
import space_kepler_nn as kepler
import space_rendezvous as rdv
import space_utils as su
from helpers import tm_value_bounds


def assert_encloses_flow(tms, names, centre, widths, truth, n=20, tol=1e-9):
    """truth(starting parameters) lies in every Taylor model evaluated at those parameters."""
    rng = np.random.default_rng(0)
    for _ in range(n):
        p = np.asarray(centre) + np.asarray(widths) * rng.choice([-0.5, 0.5, rng.uniform(-0.5, 0.5)], len(centre))
        for tm, value in zip(tms, truth(p)):
            lo, hi = tm_value_bounds(tm, dict(zip(names, p)))
            assert lo - tol <= value <= hi + tol


def solve(f, y0, tf):
    return solve_ivp(f, (0, tf), y0, method="DOP853", rtol=1e-12, atol=1e-12).y[:, -1]


@pytest.mark.parametrize("controlled", [False, True])
def test_two_body(controlled):
    f = kepler.controlled(kepler.train()) if controlled else kepler.two_body
    states, tubes = su.propagate(f, kepler.initial_set(0.1, 4), 0.5, 1e-6)
    t, X = states[-1]
    assert t == pytest.approx(0.5) and len(tubes) == len(states) - 1
    assert max(su.width(x.rem_bound) for x in X) < 1e-5
    assert_encloses_flow(X, ["x", "y"], kepler.IC[:2], 0.1 * kepler.WIDTHS,
                         lambda p: solve(f, [*p, *kepler.IC[2:]], 0.5))


def test_network_imitates_teacher():
    layers = kepler.train()
    orbit = solve_ivp(lambda t, y: kepler.two_body(t, y) + [0, 0, *kepler.teacher(y)], (0, kepler.PERIOD), kepler.IC, rtol=1e-9, max_step=0.1).y
    error = kepler.network([(W, b[:, None]) for W, b in layers], orbit) - kepler.teacher(orbit)
    assert np.sqrt(np.mean(error**2)) < 0.05 * np.sqrt(np.mean(kepler.teacher(orbit) ** 2))


def test_cr3bp():
    X0 = wsb.initial_set(0.1, 2e-4, 2e-3, 4)
    X = su.propagate(wsb.cr3bp, X0, 0.1, 1e-5, h=0.01)[0][-1][1]
    assert max(su.width(x.rem_bound) for x in X) < 1e-4
    assert_encloses_flow(X, ["r", "angle"], [0.1, wsb.SEGMENT], [2e-4, 2e-3],
                         lambda p: solve(wsb.cr3bp, wsb.departure(*p), 0.1))


def test_departure_is_a_periapsis():
    s = wsb.departure(0.05, 0.3, ecc=0.5)
    assert s[0] * s[2] + s[1] * s[3] == pytest.approx(0, abs=1e-12)
    assert wsb.kepler_energy(s) == pytest.approx(-wsb.MU * (1 - 0.5) / (2 * 0.05))


def test_to_section():
    """x' = v, v' = -0.1 v: the exact arrival time at x = 2 differs for every starting point."""
    names, centre, widths = ["x", "v"], [0.0, 1.0], [0.2, 0.2]
    X = su.box(names, centre, widths, 5)
    end, elapsed, _ = su.to_section(lambda t, y: np.array([y[1], -0.1 * y[1]]), X, np.array([1.0, 0.0]), 2.0, 1e-4)
    assert_encloses_flow([*end, elapsed], names, centre, widths, lambda p: [
        2.0, p[1] - 0.1 * (2 - p[0]), -10 * np.log(1 - 0.1 * (2 - p[0]) / p[1])])


def test_stiff_part_contracts_remainders():
    """y' = -20 y + 1: with lam the remainder shrinks; exact solution is known."""
    X = su.box(["y"], [1.0], [0.1], 4)
    X[0].rem_bound = su.int_d(-1e-3, 1e-3)
    states, _ = su.propagate(lambda t, y: 0 * y + 1.0, X, 0.5, 1e-4, h=0.01, lam=np.array([-20.0]))
    end = states[-1][1]
    assert su.width(end[0].rem_bound) < 1e-4
    assert_encloses_flow(end, ["y"], [1.0], [0.1], lambda p: [0.05 + (p[0] - 0.05) * np.exp(-10.0)])


@pytest.mark.parametrize("K", [rdv.K1, rdv.K2])
def test_modal_form_is_the_same_dynamics(K):
    lam, V, f = rdv.modal(K)
    s = np.array([-90.0, -30.0, 2.0, 0.5])
    z = np.linalg.solve(V, s)
    assert V @ (lam * z + f(0, z)) == pytest.approx(rdv.dynamics(K)(0, s), abs=1e-7)


def test_rendezvous_approach():
    X0 = su.box(["x", "y", "vx", "vy"], rdv.IC, rdv.WIDTHS, 2)
    lam, V, f = rdv.modal(rdv.K1)
    states, tubes = su.propagate(f, np.linalg.inv(V) @ X0, 1.0, 1e-3, lam=lam)
    assert_encloses_flow(V @ states[-1][1], ["x", "y", "vx", "vy"], rdv.IC, rdv.WIDTHS,
                         lambda p: solve(rdv.dynamics(rdv.K1), p, 1.0), n=10, tol=1e-7)
    # the tube covers the times between grid points
    t0, tube = tubes[len(tubes) // 2]
    middle = solve(rdv.dynamics(rdv.K1), rdv.IC, t0 + (states[len(tubes) // 2 + 1][0] - t0) / 2)
    assert all(su.bounds(tm).contains(v) for tm, v in zip(V @ tube, middle))


def test_failure_keeps_the_states_so_far():
    with pytest.raises(RuntimeError, match="stopped at t") as e:
        su.propagate(lambda t, y: y * y, su.box(["y"], [1.0], [0.01], 4), 2.0, 1e-6)  # blows up at t = 1
    assert 0.5 < e.value.states[-1][0] < 1.01


def test_clock_gives_every_trajectory_its_own_time():
    """y' = -20 y + 1 for a time that is itself a variable in [0, 0.2]."""
    wait = su.taylor_model(su.gdual(0.0, "wait", 6), su.int_d(0, 0), {"wait": 0.0}, {"wait": su.int_d(0, 0.2)})
    X = su.box(["y"], [1.0], [0.1], 6)
    end = su.propagate(lambda t, y: 0 * y + 1.0, X, 1.0, 1e-3, lam=np.array([-20.0]), clock=wait)[0][-1][1]
    for start in (0.95, 1.0, 1.05):
        for time in (0.0, 0.07, 0.2):
            lo, hi = tm_value_bounds(end[0], {"y": start, "wait": time})
            assert lo - 1e-9 <= 0.05 + (start - 0.05) * np.exp(-20 * time) <= hi + 1e-9


@pytest.mark.parametrize("r, stable", [(0.20, True), (0.233, True), (0.26, False)])
def test_wsb_classification_of_the_defaults(r, stable):
    """Plain integration agrees with what the script proves, and with the boundary it quotes."""
    y = solve_ivp(wsb.cr3bp, (0, wsb.T_MAX), wsb.departure(r, wsb.SEGMENT), rtol=1e-10, atol=1e-11, max_step=0.01).y
    turned = np.abs(np.unwrap(np.arctan2(y[1], y[0])) - wsb.SEGMENT) >= 2 * np.pi
    end = np.argmax(turned) if turned.any() else -1
    far = np.any(np.hypot(y[0], y[1])[:end] > wsb.CRITICAL_DISTANCE)
    assert stable == (turned.any() and not far and wsb.kepler_energy(y)[end] < 0)
