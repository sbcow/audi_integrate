"""Remainder width and run time against domain_size, step_size and order, for one n_picard_it value.

VIEW chooses how the same tasks are drawn:

  "grid"  one panel per domain_size, with step_size across and order up. Each cell is written out with its
          remainder width and run time, so parameters are read from the axis labels and cell text, with no
          rotation needed. Failed cells are hatched, cells with no config.json are dotted outlines, and the
          tightest success has a heavy border.
  "3d"    the same tasks in 3D. Each successful point carries its parameters as a text label.

Run with:  python lv_3d.py
"""

import numpy as np
import pandas as pd

from plot_utils import best_index, build_table, default_output_dir, grid_shape, job_id_of, load_widths

N_PICARD = 5        # n_picard_it value to show: 5, 10, 20, 50, or None for all of them
PARAM_FILE = None   # parameter file, one run per line; gives parameters to tasks with no config.json
VIEW = "grid"       # "grid" or "3d"
CMAP = "viridis_r"  # tightest bounds are the brightest colour
AXES = ["step_size", "order", "domain_size"]


##############
## Selection ##
##############


def select(df):
    """Rows with the chosen n_picard_it and a value on every axis.

    Returns (sub, levels, unplaced). levels holds the sorted values of each axis from the whole table,
    so positions are the same whatever is selected.
    """
    num = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce") for c in AXES + ["n_picard_it"]})
    unplaced = df.loc[num[AXES].isna().any(axis=1), "task"].tolist()

    keep = num[AXES].notna().all(axis=1)
    if N_PICARD is not None:
        keep &= (num["n_picard_it"] - N_PICARD).abs() < 1e-9  # NaN compares False, so unknown values drop out

    sub = df[keep].reset_index(drop=True)
    sub[AXES] = num.loc[keep, AXES].reset_index(drop=True)
    for c in ["width", "elapsed_s"]:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    levels = {c: np.sort(num[c].dropna().unique()) for c in AXES}
    return sub, levels, unplaced


def grid_positions(sub, levels):
    """Index of each task along each axis, so every task sits on one shared grid."""
    return [np.searchsorted(levels[c], sub[c].to_numpy(float)) for c in AXES]


def report(sub):
    """Counts for the shown tasks, and the tightest successful bounds."""
    ok = sub.success.astype(bool)
    cfg = sub.has_config.astype(bool)
    print(f"Shown: {ok.sum()} successful, {(cfg & ~ok).sum()} failed, {(~cfg & ~ok).sum()} not run")
    cols = ["task", *AXES, "width", "elapsed_s"]
    print("Tightest successful bounds:")
    print(sub[ok].nsmallest(5, "width")[cols].to_string(index=False))


def picard_check(df):
    """Compares widths of successful tasks that differ only in n_picard_it. A ratio of 1 means identical bounds."""
    ok = df[df.success.astype(bool)].copy()
    ok["width"] = pd.to_numeric(ok.width, errors="coerce")
    ok["n"] = pd.to_numeric(ok.n_picard_it, errors="coerce")
    ratios = [g.width.max() / g.width.min()
              for _, g in ok.groupby(AXES) if g.n.nunique() > 1 and g.width.min() > 0]
    if not ratios:
        print("picard check: no (domain, step, order) group has successes at two n_picard_it values")
        return
    print(f"picard check: {len(ratios)} groups have successes at more than one n_picard_it; "
          f"width ratio max/min runs from {min(ratios):.6g} to {max(ratios):.6g}")


###############
## Encodings ##
###############


def colour_scale(width, ok):
    """Colour values and a log norm. Zero widths are drawn just below the smallest positive width."""
    from matplotlib import colors

    positive = width[ok & (width > 0)]
    if positive.size == 0:
        return width, colors.LogNorm(vmin=1e-12, vmax=1.0)
    floor = positive.min() / 10
    return np.where(width == 0, floor, width), colors.LogNorm(vmin=floor, vmax=positive.max())


def marker_sizes(time, lo=40.0, hi=320.0):
    """Marker area from run time on a log scale. Tasks with no recorded time get the smallest size."""
    t = np.asarray(time, float)
    out = np.full(t.shape, lo)
    known = np.isfinite(t) & (t > 0)
    if known.any():
        lt = np.log10(t[known])
        span = lt.max() - lt.min()
        out[known] = lo + (hi - lo) * ((lt - lt.min()) / span if span > 0 else 0.5)
    return out


def _fmt_time(t):
    return "no time" if not np.isfinite(t) else f"{t:,.0f} s"


def _text_colour(rgba):
    """Black or white, whichever reads better on the cell colour."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "black"


##############
## Grid view ##
##############


def plot_grid(sub, levels):
    import matplotlib.pyplot as plt
    from matplotlib import cm, colormaps
    from matplotlib.patches import Patch, Rectangle

    ok = sub.success.to_numpy(bool)
    width = sub.width.to_numpy(float)
    time = sub.elapsed_s.to_numpy(float)
    xi, yi, zi = grid_positions(sub, levels)
    cvals, norm = colour_scale(width, ok)
    cmap = colormaps[CMAP]
    best = best_index(ok, width)

    domains = levels[AXES[2]]
    nx, ny = len(levels[AXES[0]]), len(levels[AXES[1]])
    nrows, ncols = grid_shape(len(domains), ncols=2)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 5.2 * nrows),
                             squeeze=False, constrained_layout=True)
    flat = axes.ravel()
    for ax in flat[len(domains):]:
        fig.delaxes(ax)

    # Tasks sharing a (domain, step, order) cell. Normally one each; more only if n_picard_it is None.
    cells = {}
    for r in range(len(sub)):
        cells.setdefault((zi[r], xi[r], yi[r]), []).append(r)

    for p, (ax, dom) in enumerate(zip(flat, domains)):
        in_panel = zi == p
        n_ok, n_all = int((in_panel & ok).sum()), int(in_panel.sum())
        ax.set_title(f"{AXES[2]} = {dom:g}\n{n_ok} of {n_all} successful", fontsize=11)
        ax.set_xlim(-0.5, nx - 0.5)
        ax.set_ylim(-0.5, ny - 0.5)
        ax.set_xticks(range(nx), labels=[f"{v:g}" for v in levels[AXES[0]]])
        ax.set_yticks(range(ny), labels=[f"{v:g}" for v in levels[AXES[1]]])
        ax.set_xlabel(AXES[0])
        ax.set_ylabel(AXES[1])
        ax.tick_params(length=0)

        for i in range(nx):
            for j in range(ny):
                box = dict(xy=(i - 0.5, j - 0.5), width=1, height=1)
                rows = cells.get((p, i, j), [])
                if not rows:
                    ax.add_patch(Rectangle(**box, fill=False, linestyle=":", edgecolor="0.7"))
                    ax.text(i, j, "no run", ha="center", va="center", fontsize=9, color="0.55")
                    continue

                # Representative task: the tightest success, or the first task if none succeeded
                succ = [r for r in rows if ok[r]]
                r = min(succ, key=lambda k: width[k] if np.isfinite(width[k]) else np.inf) if succ else rows[0]
                more = f" (+{len(rows) - 1})" if len(rows) > 1 else ""

                if ok[r]:
                    rgba = cmap(norm(cvals[r]))
                    ax.add_patch(Rectangle(**box, facecolor=rgba, edgecolor="k", linewidth=0.8))
                    text = f"{width[r]:.1e}\n{_fmt_time(time[r])}{more}"
                    colour, bbox = _text_colour(rgba), None
                else:
                    ax.add_patch(Rectangle(**box, facecolor="0.93", edgecolor="0.55",
                                           hatch="///", linewidth=0.8))
                    text = f"failed\n{_fmt_time(time[r])}{more}"
                    colour = "C3"
                    bbox = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9)

                if r == best:
                    ax.add_patch(Rectangle(**box, fill=False, edgecolor="k", linewidth=3))
                    text = "★ " + text
                ax.text(i, j, text, ha="center", va="center", fontsize=9, color=colour, bbox=bbox)

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=flat[:len(domains)].tolist(), shrink=0.8, label="remainder width (final step)")

    handles = [
        Patch(facecolor=cmap(0.5), edgecolor="k", label="success (colour and text: width, run time)"),
        Patch(facecolor="0.93", edgecolor="0.55", hatch="///", label="failed (no Taylor model)"),
        Patch(fill=False, edgecolor="0.7", linestyle=":", label="no run (no config.json)"),
        Patch(fill=False, edgecolor="k", linewidth=3, label="tightest success"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    what = f"n_picard_it = {N_PICARD}" if N_PICARD is not None else "all n_picard_it values"
    fig.suptitle(f"Remainder width and run time by step_size and order, one panel per domain_size ({what})")


############
## 3D view ##
############


def plot_3d(sub, levels):
    import matplotlib.pyplot as plt
    from matplotlib import cm, colormaps
    from matplotlib.lines import Line2D

    ok = sub.success.to_numpy(bool)
    has_cfg = sub.has_config.to_numpy(bool)
    failed = has_cfg & ~ok
    not_run = ~has_cfg & ~ok
    width = sub.width.to_numpy(float)
    time = sub.elapsed_s.to_numpy(float)
    xi, yi, zi = grid_positions(sub, levels)
    cvals, norm = colour_scale(width, ok)
    sizes = marker_sizes(time)
    cmap = colormaps[CMAP]
    best = best_index(ok, width)

    fig = plt.figure(figsize=(11, 9))
    fig.subplots_adjust(left=0.02, right=0.9, bottom=0.12, top=0.93)
    ax = fig.add_subplot(111, projection="3d")

    if ok.any():
        ax.scatter(xi[ok], yi[ok], zi[ok], c=cvals[ok], cmap=cmap, norm=norm,
                   s=sizes[ok], depthshade=False, edgecolors="k", linewidths=0.4)
    ax.scatter(xi[failed], yi[failed], zi[failed], marker="x", c="k", s=50, depthshade=False)
    ax.scatter(xi[not_run], yi[not_run], zi[not_run], marker="+", c="0.45", s=70, depthshade=False)
    if best is not None:
        ax.scatter([xi[best]], [yi[best]], [zi[best]], marker="*", c="k", s=320, depthshade=False)

    # Parameters of each successful point, as text beside it
    st = sub[AXES[0]].to_numpy(float)
    od = sub[AXES[1]].to_numpy(float)
    dm = sub[AXES[2]].to_numpy(float)
    for r in np.flatnonzero(ok):
        ax.text(xi[r], yi[r], zi[r], f"  {st[r]:g}, {od[r]:g}, {dm[r]:g}", fontsize=7)

    setters = [(ax.set_xticks, ax.set_xlim, ax.set_xlabel),
               (ax.set_yticks, ax.set_ylim, ax.set_ylabel),
               (ax.set_zticks, ax.set_zlim, ax.set_zlabel)]
    for col, (ticks, lim, label) in zip(AXES, setters):
        n = len(levels[col])
        ticks(np.arange(n), labels=[f"{v:g}" for v in levels[col]])
        lim(-0.5, n - 0.5)
        label(col)
    ax.view_init(elev=20, azim=-60)

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.1, label="remainder width (final step)")

    handles = [
        Line2D([], [], marker="o", ls="", color="C0", mec="k", label="success"),
        Line2D([], [], marker="x", ls="", color="k", label="failed (no Taylor model)"),
        Line2D([], [], marker="+", ls="", color="0.45", label="not run (no config.json)"),
        Line2D([], [], marker="*", ls="", color="k", ms=12, label="tightest success"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    fig.text(0.02, 0.03, f"labels: {AXES[0]}, {AXES[1]}, {AXES[2]}", fontsize=9)

    known = np.isfinite(time) & (time > 0)
    if known.any():
        picks = np.quantile(time[known], [0.0, 0.5, 1.0])
        size_handles = [Line2D([], [], marker="o", ls="", color="0.6", ms=np.sqrt(s), label=f"{t:,.0f} s")
                        for t, s in zip(picks, marker_sizes(picks))]
        fig.legend(handles=size_handles, title="run time (marker size)", loc="upper right", frameon=False)

    what = f"n_picard_it = {N_PICARD}" if N_PICARD is not None else "all n_picard_it values"
    fig.suptitle(f"Remainder width and run time against domain_size, step_size and order ({what})")


###########
## Main  ##
###########

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    if VIEW not in ("grid", "3d"):
        raise ValueError(f"VIEW must be 'grid' or '3d', not {VIEW!r}")

    OUTPUT_DIR = default_output_dir()
    tasks = load_widths(OUTPUT_DIR)
    df = build_table(OUTPUT_DIR, tasks, job_id_of(OUTPUT_DIR), param_file=PARAM_FILE)

    picard_check(df)
    sub, levels, unplaced = select(df)
    if unplaced:
        print(f"{len(unplaced)} tasks have no usable parameters and are not shown: {', '.join(unplaced)}")
    if sub.empty:
        print("No tasks match the selection")
    else:
        report(sub)
        (plot_grid if VIEW == "grid" else plot_3d)(sub, levels)
        plt.show()
