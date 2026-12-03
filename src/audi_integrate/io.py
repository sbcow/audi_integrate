import json
import numpy as np
from pathlib import Path
from pyaudi import gdual_double as gdual, taylor_model


def write_config_to_json(
    output_dir,
    output_file,
    eqs,
    step_size,
    order,
    domain_size,
    ic,
    t_initial,
    t_final,
    time_history_val,
    n_it,
    success,
    elapsed_time,
):
    def to_jsonable(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {key: to_jsonable(val) for key, val in value.items()}
        if isinstance(value, (list, tuple)):
            return [to_jsonable(val) for val in value]
        return value

    data = {
        "equations": [str(eq) for eq in eqs],
        "step_size": step_size,
        "order": order,
        "domain_size": to_jsonable(domain_size),
        "initial_conditions": to_jsonable(ic),
        "t_initial": t_initial,
        "t_final": t_final,
        "time_history": to_jsonable(time_history_val),
        "n_picard_it": n_it,
        "elapsed_time": elapsed_time,
        "success" : success,
    }

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(output_dir + output_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def save(obj, filepath):
    """
    Only works for gdual and taylor_model. This is a wrapper for the save files in audi.
    """

    if not isinstance(obj, gdual) and not isinstance(obj, taylor_model):
        raise RuntimeError(f"{obj} is not of type gdual or taylor_model")

    if Path(filepath).exists():
        raise RuntimeError(f"The file '{filepath}' already exists")

    pyaudi.save(obj, filepath)

def load_gdual(filepath):
    if Path(filepath).exists():
        raise RuntimeError(f"The file '{filepath}' already exists")

    return gdual.load_gdual(filepath)

def load_taylor_model(filepath):
    if Path(filepath).exists():
        raise RuntimeError(f"The file '{filepath}' already exists")

    return taylor_model.load_taylor_model(filepath)
