"""Shared helpers for the job statistics scripts (lv_load.py and lv_3d.py).

Loading, table building, label shortening and the grid helpers live here because both scripts use them.
Nothing here imports matplotlib or pyaudi at module level, so worker processes start quickly.
"""

import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

N_WORKERS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
TIME_KEYS = ("elapsed_time",)  # config.json keys holding the run time in seconds
META = {"task", "success", "has_config", "state", "elapsed_s", "width", "error"}  # bookkeeping, not parameters


#############
## Paths   ##
#############


def default_output_dir():
    from audi_integrate import PROJECT_ROOT  # imported here: audi_integrate pulls in pyaudi and matplotlib

    return Path(PROJECT_ROOT) / "hpc/modus_output/job_14900"


def job_id_of(output_dir):
    """Slurm job ID from a folder name such as job_14900, or None if the name has none."""
    m = re.search(r"job_(\d+)", Path(output_dir).name)
    return m.group(1) if m else None


def task_index(path):
    """Numeric index of a task folder, so task_2 sorts before task_10."""
    return int(path.name.split("_", 1)[1])


def task_dirs(output_dir):
    return sorted(Path(output_dir).glob("task_*"), key=task_index)


#############
## Loading ##
#############


def _read_final_width(tm_file):
    """Runs in a worker. Reads the final step's largest remainder width straight from the JSON."""
    pid = os.getpid()
    try:
        with open(tm_file) as fh:
            steps = json.load(fh)
        bounds = [tm["remainder_bound"] for tm in steps[-1]]
        return {"width": max(hi - lo for lo, hi in bounds), "error": None, "pid": pid}
    except Exception as exc:  # one bad file should not stop the others
        return {"width": np.nan, "error": f"{type(exc).__name__}: {exc}", "pid": pid}


def load_widths(output_dir, n_workers=N_WORKERS):
    """Final-step remainder width of every task, read in parallel.

    Files are submitted largest first, so the slowest one does not start last and run alone.
    Returns {task_name: {"tm_file": str, "width": float, "error": str or None}}.
    """
    files = {}
    for task_dir in task_dirs(output_dir):
        f = next(task_dir.glob("picard_tm_*"), None)
        if f is not None:
            files[task_dir.name] = f
    names = sorted(files, key=lambda n: files[n].stat().st_size, reverse=True)

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_read_final_width, [str(files[n]) for n in names]))
    n_pids = len({r["pid"] for r in results})
    print(f"Read {len(names)} files in {time.perf_counter() - t0:.1f} s: "
          f"{n_workers} workers requested, {n_pids} processes did work")

    return {n: {"tm_file": str(files[n]), "width": r["width"], "error": r["error"]}
            for n, r in zip(names, results)}


def split_config(config_file):
    """Returns (parameters, run_time) from config.json. Lists and dicts are kept as JSON text so they can be grouped."""
    if not config_file.exists():
        return {}, np.nan
    flat = pd.json_normalize(json.loads(config_file.read_text())).iloc[0].to_dict()
    run_time = next((flat.pop(k) for k in TIME_KEYS if k in flat), np.nan)
    params = {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in flat.items()}
    return params, run_time

def params_from_line(line):
    """Parses one parameter-file line such as '--step-size 0.01 --order 16' into {step_size: 0.01, order: 16.0}.

    Each flag becomes a config key: --step-size -> step_size. Values that are not numbers stay as text.
    Every flag is assumed to take a value.
    """
    tokens = line.split()
    out = {}
    for flag, value in zip(tokens[::2], tokens[1::2]):
        if not flag.startswith("--"):
            raise ValueError(f"expected a --flag, found {flag!r}")
        key = flag[2:].replace("-", "_")
        try:
            out[key] = float(value)
        except ValueError:
            out[key] = value
    return out


def slurm_stats(job_id):
    """Returns {task_index: (state, elapsed_s)} from sacct, or {} when Slurm is not available."""
    if job_id is None or shutil.which("sacct") is None:
        return {}
    out = subprocess.run(
        ["sacct", "-j", job_id, "-n", "-P", "--format=JobID,State,ElapsedRaw"],
        capture_output=True, text=True, check=True,
    ).stdout
    stats = {}
    for line in out.splitlines():
        jid, state, secs = line.split("|")
        m = re.fullmatch(r"\d+_(\d+)", jid)  # array task rows only
        if m:
            stats[int(m.group(1))] = (state.split()[0], int(secs))  # "CANCELLED by 1" -> "CANCELLED"
    return stats


#############
## Labels  ##
#############


def _summary(text):
    """Short label for a JSON list or dict, such as a time grid. Very short lists are shown in full."""
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        return str(text)  # plain text, not JSON
    if isinstance(obj, list):
        if len(obj) <= 3:
            return json.dumps(obj)
        if all(isinstance(v, (int, float)) for v in obj):
            return f"{obj[0]:g} to {obj[-1]:g} (n={len(obj)})"
        return f"list of {len(obj)}"
    if isinstance(obj, dict):
        return f"dict of {len(obj)}"
    return str(obj)


def unique_labels(texts):
    """Maps each distinct text to a short label. Labels that would coincide get a #n suffix."""
    labels, seen = {}, {}
    for t in texts:
        s = _summary(t)
        seen[s] = seen.get(s, 0) + 1
        labels[t] = s if seen[s] == 1 else f"{s} #{seen[s]}"
    return labels


def shorten_lists(df):
    """Replaces JSON list and dict text in every parameter column with short labels."""
    for col in df.columns:
        if col in META:
            continue
        texts = sorted({v for v in df[col].dropna() if isinstance(v, str) and v[:1] in ("[", "{")})
        if texts:
            labels = unique_labels(texts)
            df[col] = df[col].map(lambda v: labels.get(v, v) if isinstance(v, str) else v)
    return df


###########
## Table ##
###########


def build_table(output_dir, tasks, job_id, param_file=None):
    """One row per task folder, including failed and unfinished ones.

    Parameters come from config.json. A task with no config.json takes its parameters from line N of
    param_file, when given, because task_N was run from line N of the parameter file.
    """
    stats = slurm_stats(job_id)
    param_lines = Path(param_file).read_text().splitlines() if param_file else []
    rows = []
    for task_dir in task_dirs(output_dir):
        name = task_dir.name
        n = task_index(task_dir)
        info = tasks.get(name)
        ok = info is not None and info["error"] is None
        config_file = task_dir / "config.json"
        params, run_time = split_config(config_file)
        if not params and 0 < n <= len(param_lines):
            try:
                params = params_from_line(param_lines[n - 1])
            except ValueError as exc:
                print(f"{name}: could not read line {n} of {param_file}: {exc}")
        if stats:
            state, elapsed = stats.get(n, ("UNKNOWN", np.nan))
        else:  # no Slurm: state from the output files, time from config.json
            state = "SUCCESS" if ok else ("LOAD_ERROR" if info else "NO_OUTPUT")
            elapsed = run_time
        rows.append({
            **params,  # first, so the bookkeeping columns below win any name clash
            "task": name,
            "success": ok,
            "has_config": config_file.exists(),
            "state": state,
            "elapsed_s": elapsed,
            "width": info["width"] if ok else np.nan,
            "error": info["error"] if info else None,
        })
    return shorten_lists(pd.DataFrame(rows))

###################
## Shared helpers ##
###################


def grid_shape(n, ncols=3):
    """Rows and columns for n panels, at most ncols wide."""
    ncols = min(ncols, n)
    return -(-n // ncols), ncols


def best_index(mask, values):
    """Position of the smallest finite value among the tasks in mask, or None if there is none."""
    idx = np.flatnonzero(mask & np.isfinite(values))
    return int(idx[np.argmin(values[idx])]) if idx.size else None
