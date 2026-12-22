"""
Plot one lv_single.py run: the enclosures along the orbit, the final enclosure against exact
solutions, the remainder-bound width per step and the step size over time.

    python scripts/lv_plot_single.py out/task_1/            # writes out/task_1/lv_single.png
    python scripts/lv_plot_single.py out/task_1/ --show     # and opens a window
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from pyaudi import load
from scipy.integrate import solve_ivp

from audi_integrate import plot_n_to_2_solution_enclosure, sample_on_square_boundary

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
NAMES = ("x1", "x2")


def load_run(run_dir):
    """config.json and the Taylor-model history of one run; tms[step][variable]."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    if not config.get("success"):
        raise SystemExit(f"{run_dir}: the propagation failed, nothing to plot")
    files = sorted(run_dir.glob("picard_tm_*.json"))
    if len(files) != 1:
        raise SystemExit(f"{run_dir}: expected one picard_tm_*.json, found {len(files)}")
    tms, th = load(str(files[0])), np.asarray(config["time_history"], float)
    if len(tms) != len(th):
        raise SystemExit(f"{files[0].name}: {len(tms)} steps but config.json has {len(th)} times")
    return config, tms, th


def rhs(config):
    """Numeric right-hand side f(t, y) from the equations stored in config.json; y may be (2, n)."""
    t = sp.Symbol("t")
    x = [sp.Function(n)(t) for n in NAMES]
    eqs = [sp.lambdify(x, sp.sympify(e, locals={"t": t}), "numpy") for e in config["equations"]]
    return lambda _, y: np.array([eq(*y) * np.ones_like(y[0]) for eq in eqs])


def exact_from_boundary(f, config, t_end, n=400, seed=0):
    """Endpoints at t_end of exact solutions started on the boundary of the initial box."""
    p0 = sample_on_square_boundary(
        list(config["initial_conditions"]), config["domain_size"], n, rng=np.random.default_rng(seed)
    )
    flat = lambda t, y: f(t, y.reshape(2, -1)).ravel()  # all samples in one solve_ivp call
    sol = solve_ivp(flat, (config["t_initial"], t_end), p0.ravel(), rtol=1e-12, atol=1e-12)
    return sol.y[:, -1].reshape(2, -1)


def title(config, tms):
    method = "Picard" if "n_picard_it" in config else "Taylor"
    parts = [method, f"order {config['order']}"]
    if "t_order" in config:
        parts.append(f"time order {config['t_order']}")
    if "n_picard_it" in config:
        parts.append(f"{config['n_picard_it']} iterations")
    parts += [f"step {config['step_size']}", f"domain {config['domain_size']}"]
    if config.get("elapsed_time") is not None:
        parts.append(f"{config['elapsed_time']:.1f} s")
    return ", ".join(parts)


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_run(config, tms, th):
    f = rhs(config)
    fig, ((ax_orbit, ax_final), (ax_rem, ax_step)) = plt.subplots(
        2, 2, figsize=(12, 10), layout="constrained"
    )
    fig.suptitle(title(config, tms), color=INK)

    # Enclosures along the orbit, over the nominal trajectory
    t0, t_end = config["t_initial"], th[-1]
    nominal = solve_ivp(f, (t0, t_end), config["initial_conditions"], rtol=1e-12, atol=1e-12, dense_output=True)
    path = nominal.sol(np.linspace(t0, t_end, 1000))
    ax_orbit.plot(*path, color=MUTED, linewidth=1, label="nominal trajectory")
    for tm1, tm2 in tms[1:]:
        plot_n_to_2_solution_enclosure(tm1, tm2, ax=ax_orbit, color=BLUE, resolution=20, plot_remainder_bound=False)
    ax_orbit.fill([], [], color=BLUE, alpha=0.2, label="Taylor-model enclosure per step")
    ax_orbit.legend(frameon=False, labelcolor=INK)
    ax_orbit.set_title("Enclosures along the orbit", color=INK, loc="left")
    style(ax_orbit, "x1", "x2")

    # Final enclosure with its remainder bound, against exact solutions from the initial box
    plot_n_to_2_solution_enclosure(*tms[-1], ax=ax_final, color=BLUE, resolution=100)
    ends = exact_from_boundary(f, config, t_end)
    ax_final.scatter(*ends, s=6, color=ORANGE, zorder=3, label="exact solutions from box boundary")
    ax_final.fill([], [], color=BLUE, alpha=0.2, label="Taylor polynomial range")
    ax_final.plot([], [], color=BLUE, linestyle="--", linewidth=0.5, label="with remainder bound")
    ax_final.legend(frameon=False, labelcolor=INK, loc="best")
    rem = max(tm.rem_bound.upper - tm.rem_bound.lower for tm in tms[-1])
    ax_final.set_title(f"Final enclosure at t = {t_end:.4g} (remainder width {rem:.1e})", color=INK, loc="left")
    style(ax_final, "x1", "x2")

    # Remainder-bound width per step; step 0 has no remainder
    widths = np.array([[tm.rem_bound.upper - tm.rem_bound.lower for tm in step] for step in tms[1:]])
    for i, (name, color) in enumerate(zip(NAMES, (BLUE, ORANGE))):
        ax_rem.plot(th[1:], widths[:, i], color=color, linewidth=2, marker="o", markersize=3, label=name)
        ax_rem.annotate(name, (th[-1], widths[-1, i]), xytext=(6, 0), textcoords="offset points",
                        va="center", color=INK)
    ax_rem.set_yscale("log")
    ax_rem.legend(frameon=False, labelcolor=INK)
    ax_rem.set_title("Remainder-bound width per step", color=INK, loc="left")
    style(ax_rem, "t", "remainder width")

    # Step size over time: each step drawn over the interval it covers
    ax_step.stairs(np.diff(th), th, color=BLUE, linewidth=2, baseline=None)
    ax_step.set_ylim(0, 1.1 * np.diff(th).max())
    ax_step.set_title(f"Step size ({len(th) - 1} steps)", color=INK, loc="left")
    style(ax_step, "t", "step size")
    ax_step.sharex(ax_rem)
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", help="output folder of one lv_single.py run")
    p.add_argument("--show", action="store_true", help="also open the figure in a window")
    args = p.parse_args(argv)
    fig = plot_run(*load_run(args.run_dir))
    out = Path(args.run_dir) / "lv_single.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    if args.show:
        plt.show()
    return fig


if __name__ == "__main__":
    main()
