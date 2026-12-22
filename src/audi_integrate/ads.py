"""
Automatic domain splitting (ADS) for validated Taylor-model propagation.

Follows Wittig, Di Lizia, Armellin, Makino, Bernelli-Zazzera and Berz (2015), "Propagation of large
uncertainty sets in orbital dynamics by automatic domain splitting", Celest. Mech. Dyn. Astr. 122,
239-261, Section 3. After every integration step the size of the order n+1 terms of each Taylor
model is estimated from an exponential fit of the sizes of the orders it does have. When the
estimate exceeds the splitting tolerance, the initial-condition domain is halved along the variable
that contributes most, both halves are re-expanded around their own centres, and each half carries
on from that time. Re-expansion only shifts the polynomial, so it is exact: the two halves are the
same Taylor model, just expanded around a different point. Halving the domain shrinks the order-k
terms by 2^k, so the truncation remainder that later steps add shrinks with it.

See docs/ads.md for the method, the choices made where the paper is silent, and the deviations.
"""

from dataclasses import dataclass
from math import prod

import numpy as np
from pyaudi import gdual_double as gdual
from pyaudi import int_d, taylor_model

from .val_int import propagate_tm_validated, propagate_tm_validated_vss


@dataclass
class Subdomain:
    """One piece of the initial-condition domain and its Taylor models over time.

    tms[j][i] is the Taylor model of state component i at time th[j]. A subdomain created by a
    split starts at the split time; was_split marks a subdomain that ends there because it was
    split in two (otherwise it reaches the final time).
    """

    tms: list
    th: list
    splits: int  # number of splits between the initial domain and this one
    was_split: bool = False

    @property
    def domain(self):
        """The initial-condition box this subdomain covers, {variable: int_d}."""
        return {v: iv for tm in self.tms[-1] for v, iv in tm.domain.items()}


def _exponents(k, n):
    """All exponent tuples of k variables with total degree at most n."""
    if k == 0:
        yield ()
        return
    for a in range(n + 1):
        for rest in _exponents(k - 1, n - a):
            yield (a, *rest)


def normalised_coefficients(tm):
    """Coefficients of tm's polynomial with every variable rescaled to [-1, 1] over its domain.

    The paper works on the domain [-1, 1]^k; pyaudi Taylor models use deviations from an expansion
    point in physical units, so each coefficient is multiplied by r_j^alpha_j, with r_j the largest
    distance from the expansion point to the domain's edge in variable j.
    Returns {exponent tuple (in tm.tpol.symbol_set order): coefficient}, zero coefficients left out.
    """
    names = tm.tpol.symbol_set
    radius = [max(tm.exp_point[v] - tm.domain[v].lower, tm.domain[v].upper - tm.exp_point[v]) for v in names]
    out = {}
    for alpha in _exponents(len(names), tm.tpol.order):
        c = tm.tpol.find_cf(list(alpha))
        if c != 0.0:
            out[alpha] = c * prod(r**a for r, a in zip(radius, alpha))
    return out


def exponential_fit_estimate(sizes):
    """Estimate of S_{n+1} from S_0..S_n (paper, Sec. 3): least-squares fit of A exp(B i) to the
    non-zero S_i, evaluated at i = n + 1. The fit is linear in log S_i.

    With fewer than two non-zero sizes there is nothing to fit and the estimate is 0.
    """
    sizes = np.asarray(sizes, dtype=float)
    i = np.flatnonzero(sizes > 0)
    if len(i) < 2:
        return 0.0
    B, log_A = np.polyfit(i, np.log(sizes[i]), 1)
    return float(np.exp(log_A + B * len(sizes)))


def truncation_estimate(tm, var=None):
    """Estimated size of the order n+1 terms of tm's polynomial on the normalised domain.

    var=None: S_i is the sum of |a_alpha| over all terms of total order i (paper, Sec. 3).
    var='x1': S_m is the sum of |a_alpha| over the terms of degree m in x1, i.e. the size of
    q_{x1,m} in P = sum_m x1^m q_{x1,m}; the estimate is then the truncation error in direction x1.
    """
    coeffs = normalised_coefficients(tm)
    if var is not None and var not in tm.tpol.symbol_set:
        return 0.0
    j = None if var is None else tm.tpol.symbol_set.index(var)
    sizes = np.zeros(tm.tpol.order + 1)
    for alpha, c in coeffs.items():
        sizes[sum(alpha) if j is None else alpha[j]] += abs(c)
    return exponential_fit_estimate(sizes)


def needs_split(tms, eps):
    """True if the estimated truncation error of any state component exceeds eps."""
    return any(truncation_estimate(tm) > eps for tm in tms)


def split_direction(tms):
    """The initial-condition variable with the largest estimated truncation error, over all
    components (the paper treats one polynomial; for a state vector we take the maximum)."""
    names = sorted({v for tm in tms for v in tm.tpol.symbol_set})
    return max(names, key=lambda v: max(truncation_estimate(tm, v) for tm in tms))


def split_tms(tms, var):
    """Split Taylor models along var into the lower and upper half of var's domain.

    Each half is re-expanded around its own centre c: P_new(d) = P(d + c - e), with e the old
    expansion point. Same degree, so exact; the remainder still bounds the error on each half.
    A component whose polynomial does not depend on var is the same on both halves.
    """
    halves = ([], [])
    for tm in tms:
        if var not in tm.domain:
            halves[0].append(taylor_model(tm))
            halves[1].append(taylor_model(tm))
            continue
        lo, hi, e = tm.domain[var].lower, tm.domain[var].upper, tm.exp_point[var]
        mid = (lo + hi) / 2
        for half, (a, b) in zip(halves, ((lo, mid), (mid, hi))):
            c = (a + b) / 2
            shifted = tm.tpol.subs("d" + var, gdual(c - e, var, tm.tpol.order))
            half.append(
                taylor_model(
                    shifted, tm.rem_bound, {**tm.exp_point, var: c}, {**tm.domain, var: int_d(a, b)}
                )
            )
    return halves


def propagate_tm_validated_ads(
    f,
    x_vec,
    t,
    ic,
    t_order,
    order,
    ds,
    eps_split,
    max_splits=6,
    th=None,
    t0=None,
    tf=None,
    log=0,
    **step_kwargs,
):
    """
    Validated Taylor propagation with automatic domain splitting.

    Give either th, a fixed time grid (propagate_tm_validated), or t0 and tf for variable steps
    (propagate_tm_validated_vss). step_kwargs go to that propagator (ho, eps_abs, eps_rel, dt_min).

    Parameters
    ----------
    f, x_vec, t, ic, t_order, order, ds :
        As for propagate_tm_validated
    eps_split : float
        Splitting tolerance: split when the estimated truncation error of a component, on its
        domain normalised to [-1, 1], exceeds this. Same units as the state.
    max_splits : int
        A subdomain that has been split this many times is not split again; it carries on with its
        growing truncation error (still a valid enclosure). The paper used 12 for Apophis.

    Returns
    -------
    list of Subdomain
        In creation order, the first being the initial domain. The subdomains with
        was_split=False partition the initial domain and all reach the final time.
    """
    if (th is None) == (t0 is None or tf is None):
        raise ValueError("give either th (fixed steps) or t0 and tf (variable steps)")
    th = None if th is None else np.asarray(th, dtype=float)
    t_end = th[-1] if th is not None else tf

    done = []
    todo = [(None, th[0] if th is not None else t0, 0)]  # (Taylor models or None for ic/ds, start time, splits)
    while todo:
        tms0, t_start, splits = todo.pop(0)
        stop = (lambda tms: needs_split(tms, eps_split)) if splits < max_splits else None
        if th is not None:
            grid = th[np.searchsorted(th, t_start):]
            tm_d = propagate_tm_validated(
                f, x_vec, t, ic, t_order, order, grid, ds, log=log, tms0=tms0, stop=stop, **step_kwargs
            )
            times = list(grid[: len(tm_d)])
            tm_d = [list(row) for row in tm_d]
        else:
            tm_d, times = propagate_tm_validated_vss(
                f, x_vec, t, ic, t_order, order, ds, t0=t_start, tf=tf, log=log, tms0=tms0, stop=stop,
                **step_kwargs,
            )
        piece = Subdomain(tms=tm_d, th=list(times), splits=splits)
        done.append(piece)

        if times[-1] < t_end:  # stopped early: split and continue both halves from here
            piece.was_split = True
            var = split_direction(tm_d[-1])
            lower, upper = split_tms(tm_d[-1], var)
            if log in (1, 2):
                print(f"t = {times[-1]:.6g}: split {piece.domain} along {var} (split {splits + 1})")
            todo += [(lower, times[-1], splits + 1), (upper, times[-1], splits + 1)]
    return done


def final_subdomains(subdomains):
    """The subdomains that reach the final time: together they cover the initial domain."""
    return [s for s in subdomains if not s.was_split]

