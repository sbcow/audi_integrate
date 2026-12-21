"""scripts/lv_single.py on a full Lotka-Volterra orbit, with the typical HPC settings (about 5 min),
then read back the way the analysis scripts read it. Run with: pytest -m perf"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pyaudi import load

import plot_utils
from helpers import assert_encloses, mc_endpoints

pytestmark = pytest.mark.perf
ROOT = Path(__file__).resolve().parents[2]


def test_lv_single_full_orbit(lv, tmp_path):
    out = tmp_path / "task_1"
    args = ["--method", "taylor", "--torder", "6", "--order", "4", "--stepsize", "0.05",
            "--domainsize", "0.05", "--output_dir", f"{out}/"]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    subprocess.run([sys.executable, str(ROOT / "scripts" / "lv_single.py"), *args], check=True, env=env)

    config = json.loads((out / "config.json").read_text())
    assert config["success"] is True and config["t_order"] == 6

    tasks = plot_utils.load_widths(tmp_path, n_workers=1)
    assert tasks["task_1"]["error"] is None and 0 < tasks["task_1"]["width"] < 1

    history = load(tasks["task_1"]["tm_file"])
    assert len(history) == len(config["time_history"])
    assert_encloses(history[-1], mc_endpoints(lv["rhs"], config["time_history"][-1], n=1000))
