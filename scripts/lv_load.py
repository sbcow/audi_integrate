"""Statistics and per-parameter plots for one job: which parameters give successful and tight Taylor models.

Shared loading and table helpers live in plot_utils.py. This file prints the summaries and draws remainder
width and run time against each parameter. The 3D views are in lv_3d.py.

Run with:  python lv_load.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

from plot_utils import (
    META,
    best_index,
    build_table,
    default_output_dir,
    grid_shape,
    job_id_of,
    load_widths,
    unique_labels,
)

IGNORE_PARAMS = {
    "time_history"
}  # duplicates step_size here, so it is left out of the summaries and plots


##################
## Statistics   ##
##################


def summarise(df):
    """Prints counts, load errors and success rates per parameter value. Returns the varying parameters."""
    params = [
        c for c in df.columns if c not in (META | IGNORE_PARAMS) and df[c].astype(str).nunique() > 1
    ]
    has_time = df.elapsed_s.notna().any()

    print(f"{df.success.sum()} of {len(df)} tasks produced Taylor models")
    print(df.state.value_counts().to_string())
    print(f"{(~df.has_config).sum()} tasks have no config.json")
    bad = df[df.error.notna()]
    if len(bad):
        print(f"\n{len(bad)} files failed to load:")
        print(bad[["task", "error"]].to_string(index=False))

    for p in params:
        agg = dict(n=("task", "size"), success_rate=("success", "mean"), min_width=("width", "min"))
        if has_time:
            agg["median_s"] = ("elapsed_s", "median")
        print(f"\n{df.groupby(p, dropna=False).agg(**agg)}")

    print("\nTightest successful bounds:")
    print(
        df[df.success]
        .nsmallest(5, "width")[["task", *params, "width", "elapsed_s"]]
        .to_string(index=False)
    )
    return params


###########################
## Plotting helpers      ##
###########################


def _gap(ticks):
    """Spacing between neighbouring ticks. Sets the jitter, the padding and the counting window."""
    return float(np.min(np.diff(ticks))) if len(ticks) > 1 else 1.0


def _axis_spec(series):
    """Returns (x, ticks, labels) for one parameter.

    x is a numeric position per task (NaN if the parameter is missing). Numeric parameters with eight or
    fewer distinct values use those values as ticks. Other numeric parameters get about five evenly spaced
    ticks. Text parameters, such as lists, get one position per distinct value.
    """
    from matplotlib.ticker import MaxNLocator

    present = series.notna().to_numpy()
    num = pd.to_numeric(series, errors="coerce")
    if present.any() and num[present].notna().all():
        x = num.to_numpy(float)
        vals = np.unique(x[present])
        if len(vals) <= 8:
            return x, vals, [f"{v:g}" for v in vals]
        ticks = MaxNLocator(5).tick_values(vals.min(), vals.max())
        return x, ticks, [f"{t:g}" for t in ticks]

    codes, uniques = pd.factorize(series)
    x = np.where(codes >= 0, codes, np.nan).astype(float)
    labels = unique_labels([str(u) for u in uniques])
    return x, np.arange(len(uniques)), [labels[str(u)] for u in uniques]


def _count_labels(labels, ticks, x, present, good):
    """Tick labels with a second line, successes/tasks, counting the tasks that belong to each tick."""
    half = _gap(ticks) / 2
    out = []
    for lab, t in zip(labels, ticks):
        near = np.abs(x - t) < half
        out.append(f"{lab}\n{int((good & near).sum())}/{int((present & near).sum())}")
    return out


def _place_x(ax, x, ticks, labels, rng):
    """Sets the x ticks and limits of one panel, and returns jittered x positions.

    Ticks are set explicitly, so matplotlib never generates its own. The jitter stops tasks that share
    a value from sitting on top of each other.
    """
    from matplotlib.ticker import NullLocator

    gap = _gap(ticks)
    xj = x + rng.uniform(-0.15, 0.15, len(x)) * gap
    ax.set_xticks(ticks, labels=labels)
    ax.xaxis.set_minor_locator(NullLocator())
    pad = 0.6 * gap
    ax.set_xlim(np.nanmin(np.r_[xj, ticks]) - pad, np.nanmax(np.r_[xj, ticks]) + pad)
    return xj


def _panels(n):
    """Creates the panel grid with a shared y axis, and removes the cells that are not needed."""
    import matplotlib.pyplot as plt

    nrows, ncols = grid_shape(n)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5 * ncols, 4.5 * nrows),
        sharey=True,
        constrained_layout=True,
        squeeze=False,
    )
    for ax in axes.flat[n:]:
        fig.delaxes(ax)
    return fig, axes


def _rate(good, present):
    return f"{good.sum() / max(present.sum(), 1):.0%}"


def _hgrid(ax):
    """Horizontal lines at each decade, with fainter lines between them, drawn behind the data."""
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", which="major", color="0.7", linewidth=0.9)
    ax.grid(True, axis="y", which="minor", color="0.88", linewidth=0.5, linestyle=":")


def _check_ticks(fig, limit=12):
    """Reports any panel with an unusually large number of x ticks, the usual source of stray labels."""
    for i, ax in enumerate(fig.axes):
        n = len(ax.get_xticks())
        if n > limit:
            print(f"Panel {i} has {n} x ticks")


#########################
## Plots                ##
#########################


def plot_widths(df, params):
    """Remainder width at the final step, against each parameter.

    Successful tasks are blue dots, failed tasks are red crosses along the bottom, and the tightest
    success is a black star. Tick labels show the value and successes/tasks at that value.
    """
    from matplotlib.lines import Line2D

    if not params:
        print("No parameter varies across tasks; nothing to plot")
        return

    ok = df.success.to_numpy(bool)
    width = pd.to_numeric(df.width, errors="coerce").to_numpy(float)
    positive = width[ok & (width > 0)]
    floor = positive.min() / 10 if positive.size else 1e-12  # zero widths are drawn just above this
    fail_y = floor / 10  # failed tasks are drawn here
    best = best_index(ok, width)
    rng = np.random.default_rng(0)

    fig, axes = _panels(len(params))
    for ax, p in zip(axes.flat, params):
        present = df[p].notna().to_numpy()
        good = present & ok
        bad = present & ~ok
        x, ticks, labels = _axis_spec(df[p])
        xj = _place_x(ax, x, ticks, _count_labels(labels, ticks, x, present, good), rng)

        ax.scatter(xj[good], np.maximum(width[good], floor), s=22, color="C0", zorder=3)
        ax.scatter(xj[bad], np.full(bad.sum(), fail_y), marker="x", s=30, color="C3", zorder=3)
        if best is not None and present[best]:
            ax.scatter(
                [xj[best]], [max(width[best], floor)], marker="*", s=220, color="k", zorder=4
            )

        ax.set_yscale("log")
        _hgrid(ax)
        ax.set_ylim(bottom=fail_y / 3)
        ax.set_title(f"{p}: {_rate(good, present)} success", fontsize=11)

    for ax in axes[:, 0]:
        ax.set_ylabel("remainder width (final step)")
    handles = [
        Line2D([], [], marker="o", ls="", color="C0", label="success"),
        Line2D([], [], marker="x", ls="", color="C3", label="failed (no Taylor model)"),
        Line2D([], [], marker="*", ls="", color="k", ms=12, label="tightest success"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Remainder width against each parameter")
    _check_ticks(fig)


def plot_times(df, params):
    """Run time against each parameter, with the same markers as plot_widths.

    Tasks with no recorded run time are drawn at the bottom of each panel.
    """
    from matplotlib.lines import Line2D

    if not params:
        return
    t = pd.to_numeric(df.elapsed_s, errors="coerce").to_numpy(float)
    if np.isnan(t).all():
        print(
            "No run times recorded (no sacct and no elapsed_time in config.json); skipping the timing plot"
        )
        return

    floor = np.nanmin(t) / 3  # tasks with no recorded time are drawn here
    y = np.where(np.isnan(t), floor, t)
    ok = df.success.to_numpy(bool)
    width = pd.to_numeric(df.width, errors="coerce").to_numpy(float)
    best = best_index(ok, width)
    rng = np.random.default_rng(0)

    fig, axes = _panels(len(params))
    for ax, p in zip(axes.flat, params):
        present = df[p].notna().to_numpy()
        good = present & ok
        bad = present & ~ok
        x, ticks, labels = _axis_spec(df[p])
        xj = _place_x(ax, x, ticks, _count_labels(labels, ticks, x, present, good), rng)

        ax.scatter(xj[good], y[good], marker="o", s=22, color="C0", zorder=3)
        ax.scatter(xj[bad], y[bad], marker="x", s=30, color="C3", zorder=3)
        if best is not None and present[best]:
            ax.scatter([xj[best]], [y[best]], marker="*", s=220, color="k", zorder=4)

        ax.set_yscale("log")
        _hgrid(ax)
        ax.set_ylim(bottom=floor / 3)
        ax.set_title(f"{p}: {_rate(good, present)} success", fontsize=11)

    for ax in axes[:, 0]:
        ax.set_ylabel("run time (s)")
    handles = [
        Line2D([], [], marker="o", ls="", color="C0", label="success"),
        Line2D([], [], marker="x", ls="", color="C3", label="failed"),
        Line2D([], [], marker="*", ls="", color="k", ms=12, label="tightest success"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(
        "Run time against each parameter (tasks with no recorded time are drawn at the bottom)"
    )
    _check_ticks(fig)


def plot_enclosures(tasks, task_names, th_indices=None):
    """Plots the enclosures of chosen tasks, one panel per task. Only those files are loaded, with pyaudi.

    th_indices picks steps by position (negatives count from the end). None plots every step.
    """
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    from audi_integrate import plot_n_to_2_solution_enclosure
    from pyaudi import load

    fig, axes = plt.subplots(
        1, len(task_names), figsize=(8 * len(task_names), 8), constrained_layout=True, squeeze=False
    )
    for ax, name in zip(axes[0], task_names):
        history = load(tasks[name]["tm_file"])
        steps = list(range(len(history)))
        if th_indices is not None:
            steps = [steps[i] for i in th_indices]
        colours = colormaps["Blues"](np.linspace(0.35, 1.0, len(steps)))
        for colour, k in zip(colours, steps):
            tm_x1, tm_x2 = history[k]
            plot_n_to_2_solution_enclosure(
                tm_x1, tm_x2, ax=ax, color=colour, plot_remainder_bound=True
            )
        ax.set(title=name, xlabel="x1", ylabel="x2")


###########
## Main  ##
###########

# The guard matters for worker processes: they import this file, and the guard stops them running the analysis.
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    OUTPUT_DIR = default_output_dir() / "job_15421"
    JOB_ID = job_id_of(OUTPUT_DIR)

    tasks = load_widths(OUTPUT_DIR)
    df = build_table(OUTPUT_DIR, tasks, JOB_ID)
    params = summarise(df)

    plot_widths(df, params)
    plot_times(df, params)
    # plot_enclosures(tasks, ["task_1"], th_indices=[0, -1])  # loads only the named tasks
    plt.show()
