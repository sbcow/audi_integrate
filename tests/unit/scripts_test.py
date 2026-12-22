"""Logic in scripts/: the job-statistics helpers (plot_utils, lv_load, lv_3d) and the lv_single CLI."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import lv_3d
import lv_load
import plot_utils as pu

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"


def make_job(root, tasks):
    """Fake HPC output: task_N folders with an optional config.json and Taylor-model file."""
    for n, spec in tasks.items():
        d = root / f"task_{n}"
        d.mkdir(parents=True)
        if "config" in spec:
            (d / "config.json").write_text(json.dumps(spec["config"]))
        if "tm" in spec:
            (d / "picard_tm_o4.json").write_text(spec["tm"])
    return root


GOOD_TM = json.dumps([[{"remainder_bound": [0, 0]}], [{"remainder_bound": [-1, 1]}, {"remainder_bound": [0, 3]}]])


# --- plot_utils ----------------------------------------------------------------------------------


def test_job_id_and_task_index():
    assert pu.job_id_of("/x/job_14900") == "14900"
    assert pu.job_id_of("/x/output") is None
    assert pu.task_index(Path("task_12")) == 12


def test_task_dirs_sort_numerically(tmp_path):
    make_job(tmp_path, {10: {}, 2: {}, 1: {}})
    assert [p.name for p in pu.task_dirs(tmp_path)] == ["task_1", "task_2", "task_10"]


def test_params_from_line():
    assert pu.params_from_line("--step-size 0.01 --order 16 --method picard") == {
        "step_size": 0.01, "order": 16.0, "method": "picard",
    }
    with pytest.raises(ValueError, match="expected a --flag"):
        pu.params_from_line("order 16")


def test_split_config(tmp_path):
    f = tmp_path / "config.json"
    assert pu.split_config(f)[0] == {} and np.isnan(pu.split_config(f)[1])
    f.write_text(json.dumps({"order": 4, "elapsed_time": 12.5, "time_history": [0, 1]}))
    params, run_time = pu.split_config(f)
    assert run_time == 12.5
    assert params == {"order": 4, "time_history": "[0, 1]"}


def test_read_final_width(tmp_path):
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(GOOD_TM)
    bad.write_text("{not json")
    assert pu._read_final_width(str(good))["width"] == 3
    r = pu._read_final_width(str(bad))
    assert np.isnan(r["width"]) and r["error"].startswith("JSONDecodeError")


def test_load_widths_and_build_table(tmp_path):
    make_job(tmp_path, {
        1: {"config": {"order": 4, "step_size": 0.1, "elapsed_time": 3.0, "success": True}, "tm": GOOD_TM},
        2: {"config": {"order": 8, "step_size": 0.1, "success": False}},
        3: {"tm": "{broken"},
    })
    params = tmp_path / "params.txt"
    params.write_text("--order 1\n--order 2\n--order 16 --step-size 0.5\n")
    tasks = pu.load_widths(tmp_path, n_workers=1)
    assert set(tasks) == {"task_1", "task_3"} and tasks["task_1"]["width"] == 3

    df = pu.build_table(tmp_path, tasks, job_id=None, param_file=params).set_index("task")
    assert df.loc["task_1", "state"] == "SUCCESS" and df.loc["task_1", "elapsed_s"] == 3.0
    assert df.loc["task_2", "state"] == "NO_OUTPUT" and not df.loc["task_2", "success"]
    assert df.loc["task_3", "state"] == "LOAD_ERROR" and df.loc["task_3", "order"] == 16.0  # from params.txt


def test_slurm_stats_without_job_id():
    assert pu.slurm_stats(None) == {}


def test_summary_and_unique_labels():
    assert pu._summary("[1, 2]") == "[1, 2]"
    assert pu._summary(json.dumps([0.0, 0.5, 1.0, 1.5])) == "0 to 1.5 (n=4)"
    assert pu._summary(json.dumps(["a"] * 5)) == "list of 5"
    assert pu._summary('{"a": 1}') == "dict of 1"
    assert pu._summary("plain") == "plain"
    a, b = json.dumps([0, 1, 2, 3]), json.dumps([0, 0.5, 2, 3])
    assert pu.unique_labels([a, b]) == {a: "0 to 3 (n=4)", b: "0 to 3 (n=4) #2"}


def test_shorten_lists_leaves_meta_columns():
    df = pd.DataFrame({"th": [json.dumps([0, 1, 2, 3])], "task": ["[keep]"]})
    out = pu.shorten_lists(df)
    assert out.th[0] == "0 to 3 (n=4)" and out.task[0] == "[keep]"


def test_grid_shape_and_best_index():
    assert pu.grid_shape(1) == (1, 1) and pu.grid_shape(7) == (3, 3) and pu.grid_shape(6) == (2, 3)
    values = np.array([3.0, np.nan, 1.0, 0.5])
    assert pu.best_index(np.array([True, True, True, False]), values) == 2
    assert pu.best_index(np.array([False, True, False, False]), values) is None


# --- lv_load -------------------------------------------------------------------------------------


def test_axis_spec_numeric_and_text():
    x, ticks, labels = lv_load._axis_spec(pd.Series([0.1, 0.2, None, 0.1]))
    assert list(ticks) == [0.1, 0.2] and labels == ["0.1", "0.2"] and np.isnan(x[2])
    x, ticks, labels = lv_load._axis_spec(pd.Series(np.linspace(0, 1, 20)))
    assert 3 <= len(ticks) <= 7
    x, ticks, labels = lv_load._axis_spec(pd.Series(["b", "a", "b"]))
    assert list(x) == [0, 1, 0] and labels == ["b", "a"]


def test_count_labels_gap_and_rate():
    x = np.array([1.0, 1.0, 2.0])
    out = lv_load._count_labels(["1", "2"], np.array([1.0, 2.0]), x, np.ones(3, bool), np.array([True, False, True]))
    assert out == ["1\n1/2", "2\n1/1"]
    assert lv_load._gap([5.0]) == 1.0 and lv_load._gap([1.0, 3.0, 4.0]) == 1.0
    assert lv_load._rate(np.array([True, False]), np.array([True, True])) == "50%"


def test_summarise_returns_varying_parameters(capsys):
    df = pd.DataFrame({
        "task": ["task_1", "task_2"], "order": [4, 8], "step_size": [0.1, 0.1],
        "success": [True, False], "has_config": [True, True], "state": ["SUCCESS", "NO_OUTPUT"],
        "elapsed_s": [1.0, np.nan], "width": [0.5, np.nan], "error": [None, None],
    })
    assert lv_load.summarise(df) == ["order"]
    assert "1 of 2 tasks produced Taylor models" in capsys.readouterr().out


# --- lv_3d ---------------------------------------------------------------------------------------


def test_select_keeps_rows_with_chosen_picard_iterations(monkeypatch):
    monkeypatch.setattr(lv_3d, "N_PICARD", 5)
    df = pd.DataFrame({
        "task": ["t1", "t2", "t3"], "step_size": [0.1, 0.1, None], "order": [4, 8, 4],
        "domain_size": [0.05, 0.05, 0.05], "n_picard_it": [5, 10, 5],
        "width": [1.0, 2.0, 3.0], "elapsed_s": [1, 2, 3],
    })
    sub, levels, unplaced = lv_3d.select(df)
    assert list(sub.task) == ["t1"] and unplaced == ["t3"]
    assert list(levels["order"]) == [4, 8]
    assert [list(p) for p in lv_3d.grid_positions(sub, levels)] == [[0], [0], [0]]


def test_lv_3d_encodings():
    values, norm = lv_3d.colour_scale(np.array([0.0, 1e-3, 1e-1]), np.array([True, True, True]))
    assert values[0] == pytest.approx(1e-4) and norm.vmin == pytest.approx(1e-4) and norm.vmax == 0.1
    sizes = lv_3d.marker_sizes([1.0, 100.0, np.nan])
    assert list(sizes) == [40.0, 320.0, 40.0]
    assert lv_3d._fmt_time(np.nan) == "no time" and lv_3d._fmt_time(1234.4) == "1,234 s"
    assert lv_3d._text_colour((0, 0, 0)) == "white" and lv_3d._text_colour((1, 1, 1)) == "black"


# --- lv_single command line ----------------------------------------------------------------------


@pytest.mark.parametrize("args, message", [
    (["--method", "taylor", "--order", "4", "--domainsize", "0.05"], "needs --torder"),
    (["--method", "picard", "--order", "4", "--domainsize", "0.05", "--stepsize", "0.1"], "needs --nit"),
    (["--method", "euler", "--order", "4", "--domainsize", "0.05"], "invalid choice"),
])
def test_lv_single_argument_checks(args, message):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, str(SCRIPTS / "lv_single.py"), *args], capture_output=True, text=True, env=env)
    assert r.returncode == 2 and message in r.stderr


# --- lv_plot_single: plots of one run -------------------------------------------------------------


@pytest.fixture(scope="module")
def lv_run(tmp_path_factory, lv):
    """A short fixed-step Taylor run saved the way lv_single.py saves it."""
    from pyaudi import save

    from audi_integrate import propagate_tm_validated, write_config_to_json

    out = tmp_path_factory.mktemp("run")
    th = [0.0, 0.05, 0.1]
    tms = propagate_tm_validated(lv["f"], lv["x_vec"], lv["t"], [1, 3], 4, 3, th, 0.05)
    write_config_to_json(f"{out}/", "config.json", lv["f"], 0.05, 3, 0.05, [1, 3], 0.0, 0.1, th, True, 1.5, t_order=4)
    save(tms, str(out / "picard_tm_o3_ss0.05_ds0.05.json"))
    return out, tms, th


def test_lv_plot_single_draws_run(lv_run):
    import lv_plot_single

    out, tms, th = lv_run
    fig = lv_plot_single.main([str(out)])
    assert (out / "lv_single.png").stat().st_size > 0
    ax_orbit, ax_final, ax_rem, ax_step = fig.axes
    assert "Taylor, order 3, time order 4, step 0.05" in fig._suptitle.get_text()

    x1_line = ax_rem.get_lines()[0]  # remainder widths of x1, steps 1 and 2
    assert list(x1_line.get_xdata()) == th[1:]
    assert list(x1_line.get_ydata()) == [tms[j][0].rem_bound.upper - tms[j][0].rem_bound.lower for j in (1, 2)]
    steps = ax_step.patches[0].get_data()
    assert list(steps.edges) == th and np.allclose(steps.values, [0.05, 0.05])
    assert len(ax_final.collections) >= 2  # exact endpoints and remainder outline
    assert ax_orbit.get_lines()  # nominal trajectory


def test_lv_plot_single_rejects_failed_or_mismatched_runs(tmp_path, lv_run):
    import lv_plot_single

    (tmp_path / "config.json").write_text(json.dumps({"success": False}))
    with pytest.raises(SystemExit, match="propagation failed"):
        lv_plot_single.load_run(tmp_path)

    out, _, _ = lv_run
    config = json.loads((out / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**config, "time_history": [0.0, 0.1]}))
    (tmp_path / "picard_tm_x.json").write_text((out / "picard_tm_o3_ss0.05_ds0.05.json").read_text())
    with pytest.raises(SystemExit, match="3 steps but config.json has 2 times"):
        lv_plot_single.load_run(tmp_path)


# --- lv_ads: splitting showcase -------------------------------------------------------------------


def test_lv_ads_compares_runs_and_checks_exact_solutions(tmp_path):
    import lv_ads

    out = tmp_path / "ads.png"
    rows, fig = lv_ads.main([
        "--order", "3", "--torder", "4", "--stepsize", "0.05", "--tf", "0.1", "--domainsize", "0.05",
        "--eps", "1e-12", "--max-splits", "1", "--samples", "40", "--output", str(out),
    ])
    (plain_label, plain_n, *_, plain_inside), (split_label, split_n, *_, split_inside) = rows
    assert (plain_label, plain_n) == ("no splitting", 1) and (split_label, split_n) == ("with splitting", 2)
    assert plain_inside == split_inside == 40  # every exact solution inside its subdomain's enclosure
    assert out.stat().st_size > 0
    assert "2 subdomains" in fig.axes[0].get_title(loc="left")
