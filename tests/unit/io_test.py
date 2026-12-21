import json

import numpy as np
import pytest
import sympy as sp

from audi_integrate import write_config_to_json


def write(tmp_path, **kw):
    x = sp.Symbol("x")
    args = dict(
        output_dir=str(tmp_path) + "/",
        output_file="config.json",
        eqs=[2 * x, -x],
        step_size=0.05,
        order=4,
        domain_size=np.float64(0.05),
        ic=np.array([1, 3]),
        t_initial=0.0,
        t_final=1.0,
        time_history_val=np.linspace(0, 1, 3),
        success=True,
        elapsed_time=1.5,
    )
    args.update(kw)
    write_config_to_json(**args)
    out = tmp_path / "config.json"
    return json.loads(out.read_text()) if out.exists() else None


def test_writes_all_fields_as_plain_json(tmp_path):
    data = write(tmp_path)
    assert data == {
        "equations": ["2*x", "-x"],
        "step_size": 0.05,
        "order": 4,
        "domain_size": 0.05,
        "initial_conditions": [1, 3],
        "t_initial": 0.0,
        "t_final": 1.0,
        "time_history": [0.0, 0.5, 1.0],
        "elapsed_time": 1.5,
        "success": True,
    }


def test_optional_fields_only_when_given(tmp_path):
    data = write(tmp_path, t_order=6, n_it=20)
    assert data["t_order"] == 6 and data["n_picard_it"] == 20


def test_nested_numpy_values(tmp_path):
    data = write(tmp_path, ic={"a": np.array([1.0]), "b": (np.int64(2), [np.float32(0.5)])})
    assert data["initial_conditions"] == {"a": [1.0], "b": [2, [0.5]]}


def test_creates_missing_folder(tmp_path):
    out = tmp_path / "new" / "deeper"
    write(tmp_path, output_dir=str(out) + "/")
    assert (out / "config.json").exists()


def test_log_prints_the_config(tmp_path, capsys):
    write(tmp_path, log=1)
    assert '"step_size": 0.05' in capsys.readouterr().out


@pytest.mark.xfail(strict=True, reason="known bug: output_dir + output_file needs a trailing slash")
def test_folder_without_trailing_slash(tmp_path):
    out = tmp_path / "run"
    write(tmp_path, output_dir=str(out))
    assert (out / "config.json").exists()
