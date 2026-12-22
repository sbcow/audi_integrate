"""
Lotka-Volterra with and without automatic domain splitting (Wittig et al. 2015).

Runs the same validated propagation twice, once with splitting switched off (max_splits = 0) and
once with it on, checks that the exact solutions of random starting points lie inside the
enclosure of their own subdomain, prints a comparison and plots:
  (a) how the initial box was split, (b) the final enclosures with exact solutions,
  (c) the remainder width and (d) the truncation estimate over time, per subdomain.

    python scripts/lv_ads.py                                   # one orbit, variable step (~15 min)
    python scripts/lv_ads.py --tf 4.5 --eps 1e-9 --max-splits 3 --output ads.png --show
    python scripts/lv_ads.py --stepsize 0.05                   # fixed step instead
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp

from audi_integrate import (
    final_subdomains,
    plot_ads_enclosures,
    plot_ads_partition,
    plot_n_to_2_solution_enclosure,
    propagate_tm_validated_ads,
    sample_domain,
)
from audi_integrate.ads import truncation_estimate
from audi_integrate.plotting_functions import split_colour

GREY, ORANGE, INK, MUTED, GRID = "#666666", "#f47230", "#191919", "#666666", "#e7e7e7"
IC = [1.0, 3.0]
NAMES = ("x1", "x2")


def lotka_volterra():
    t = sp.Symbol("t")
    x1, x2 = (sp.Function(n)(t) for n in NAMES)
    f = [2 * x1 * (1 - x2), -x2 * (1 - x1)]
    rhs = lambda _, y: np.array([2 * y[0] * (1 - y[1]), -y[1] * (1 - y[0])])
    return t, [x1, x2], f, rhs


def propagate(args, max_splits):
    t, x_vec, f, _ = lotka_volterra()
    if args.stepsize:
        n = int(np.ceil(args.tf / args.stepsize - 1e-9))
        times = dict(th=np.minimum(args.stepsize * np.arange(n + 1), args.tf))
    else:
        times = dict(t0=0.0, tf=args.tf)
    start = time.perf_counter()
    subs = propagate_tm_validated_ads(
        f, x_vec, t, IC, args.torder, args.order, args.domainsize, args.eps, max_splits=max_splits,
        log=args.log, **times,
    )
    return subs, time.perf_counter() - start


def rem_width(tms):
    return max(tm.rem_bound.upper - tm.rem_bound.lower for tm in tms)


def worst_estimate(tms):
    return max(truncation_estimate(tm) for tm in tms)


def exact_endpoints(args, t_end, n, seed=0):
    """Random starting points in the initial box and their exact (high-precision) states at t_end."""
    _, _, _, rhs = lotka_volterra()
    p0 = sample_domain(IC, args.domainsize, n, rng=np.random.default_rng(seed))
    flat = lambda t_, y: rhs(t_, y.reshape(2, -1)).ravel()  # all samples in one solve_ivp call
    end = solve_ivp(flat, (0.0, t_end), p0.ravel(), rtol=1e-12, atol=1e-12).y[:, -1].reshape(2, -1)
    return p0, end


def count_enclosed(subdomains, p0, end):
    """How many exact endpoints lie in p(x0) + remainder of the subdomain that contains x0."""
    final = final_subdomains(subdomains)
    inside = 0
    for x0, xe in zip(p0.T, end.T):
        s = next(s for s in final if all(s.domain[v].lower <= c <= s.domain[v].upper for v, c in zip(NAMES, x0)))
        ok = True
        for tm, e in zip(s.tms[-1], xe):
            v = tm.tpol.evaluate({"d" + n: c - tm.exp_point[n] for n, c in zip(NAMES, x0) if n in tm.tpol.symbol_set})
            ok &= v + tm.rem_bound.lower <= e <= v + tm.rem_bound.upper
        inside += ok
    return inside


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK, loc="left")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_comparison(plain, split, args, end):
    final = final_subdomains(split)
    fig, ((ax_part, ax_enc), (ax_rem, ax_est)) = plt.subplots(2, 2, figsize=(13, 10), layout="constrained")
    method = f"step {args.stepsize}" if args.stepsize else "variable step"
    fig.suptitle(
        f"Lotka-Volterra, order {args.order}, time order {args.torder}, {method}, domain {args.domainsize}, "
        f"splitting tolerance {args.eps:g}, at most {args.max_splits} splits",
        color=INK,
    )

    plot_ads_partition(split, ax=ax_part)
    style(ax_part, f"(a) Initial box split into {len(final)} subdomains", "x1(0)", "x2(0)")

    plot_n_to_2_solution_enclosure(*plain[0].tms[-1], ax=ax_enc, color=GREY, resolution=60, add_patch=False)
    plot_ads_enclosures(split, ax=ax_enc, legend=False)
    ax_enc.scatter(*end, s=4, color=ORANGE, zorder=3)
    ax_enc.legend(handles=[
        Line2D([], [], color=GREY, linewidth=1, label="no splitting"),
        Line2D([], [], color=split_colour(1), linewidth=6, alpha=0.5, label="with splitting"),
        Line2D([], [], color=ORANGE, marker="o", linestyle="", markersize=3, label="exact solutions"),
    ], frameon=False, loc="best")
    style(ax_enc, f"(b) Enclosures at t = {args.tf:g}", "x1", "x2")

    # (c), (d): one line per subdomain, coloured by its number of splits; no splitting in grey
    for ax, value in ((ax_rem, rem_width), (ax_est, worst_estimate)):
        # t = 0 left out: the initial box is the identity map, which the method never checks
        ax.plot(plain[0].th[1:], [value(tms) for tms in plain[0].tms[1:]], color=GREY, linewidth=2.5)
        for s in split:
            start = 1 if s.splits == 0 else 0
            ax.plot(s.th[start:], [value(tms) for tms in s.tms[start:]], color=split_colour(s.splits), linewidth=1)
        ax.set_yscale("log")
    ax_est.axhline(args.eps, color=INK, linestyle=":", linewidth=1)
    ax_est.annotate("splitting tolerance", (1, args.eps), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                    textcoords="offset points", ha="right", color=INK)
    handles = [Line2D([], [], color=GREY, linewidth=2.5, label="no splitting"),
               Line2D([], [], color=split_colour(2), linewidth=1, label="with splitting, one line per subdomain")]
    for ax in (ax_rem, ax_est):
        ax.legend(handles=handles, frameon=False, loc="upper left")
    style(ax_rem, "(c) Remainder width (largest component)", "t", "remainder width")
    style(ax_est, "(d) Estimated truncation error (largest component)", "t", "estimate of order n+1 terms")
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--order", type=int, default=4, help="Taylor-model order (default 4)")
    p.add_argument("--torder", type=int, default=6, help="time order (default 6)")
    p.add_argument("--domainsize", type=float, default=0.05, help="width of the initial box (default 0.05)")
    p.add_argument("--tf", type=float, default=5.49, help="final time (default 5.49, one orbit)")
    p.add_argument("--stepsize", type=float, help="fixed step size; omit for variable steps")
    p.add_argument("--eps", type=float, default=1e-8, help="splitting tolerance (default 1e-8)")
    p.add_argument("--max-splits", type=int, default=3, help="most splits per subdomain (default 3)")
    p.add_argument("--samples", type=int, default=500, help="random starting points for the exact check")
    p.add_argument("--output", default="lv_ads.png", help="figure file (default lv_ads.png)")
    p.add_argument("--show", action="store_true", help="also open the figure in a window")
    p.add_argument("--log", type=int, default=0, choices=(0, 1, 2), help="progress output")
    args = p.parse_args(argv)

    plain, t_plain = propagate(args, max_splits=0)
    split, t_split = propagate(args, max_splits=args.max_splits)
    p0, end = exact_endpoints(args, args.tf, args.samples)

    rows = []
    for label, subs, seconds in (("no splitting", plain, t_plain), ("with splitting", split, t_split)):
        final = final_subdomains(subs)
        rows.append((label, len(final), seconds, max(rem_width(s.tms[-1]) for s in final),
                     max(worst_estimate(s.tms[-1]) for s in final), count_enclosed(subs, p0, end)))
    print(f"{'':16}{'subdomains':>11}{'time [s]':>10}{'remainder':>11}{'estimate':>10}{'exact inside':>14}")
    for label, n, seconds, rem, est, inside in rows:
        print(f"{label:16}{n:>11}{seconds:>10.1f}{rem:>11.2e}{est:>10.1e}{f'{inside}/{args.samples}':>14}")

    fig = plot_comparison(plain, split, args, end)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"wrote {args.output}")
    if args.show:
        plt.show()
    return rows, fig


if __name__ == "__main__":
    main()
