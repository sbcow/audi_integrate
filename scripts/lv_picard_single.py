# Generic imports
import numpy as np
import argparse
import sympy as sp
from pathlib import Path
import time

# Specific imports
from pyaudi import gdual_double as gdual, taylor_model, int_d, save
import audi_integrate as audi_int


def main():
    """
    To run the 26th row of a parameter file: 
    ```
    python lv_picard_single.py $(sed -n '26p' ../hpc/params.txt)
    ```
    """

    ## Parameters
    p = argparse.ArgumentParser()
    p.add_argument("--order", type=int, required=True)
    p.add_argument("--stepsize", type=float, required=True)
    p.add_argument("--domainsize", type=float, required=True)
    args = p.parse_args()

    # Convert params
    order = args.order
    step_size = args.stepsize
    domain_size = args.domainsize
    output_dir = audi_int.PROJECT_ROOT + "/output/"

    # Define equations
    variable_names = ["x1", "x2"]
    t = sp.Symbol("t")
    x1 = sp.Function(variable_names[0])(t)
    x2 = sp.Function(variable_names[1])(t)

    dx1dt = 2 * x1 * (1 - x2)
    dx2dt = -x2 * (1 - x1)

    f = [dx1dt, dx2dt]
    eom_volterra_eq = [sp.lambdify((t, x1, x2), eq, modules="numpy") for eq in f]
    eom_volterra = lambda t, y: np.array(
        [eom_volterra_eq[0](t, y[0], y[1]), eom_volterra_eq[1](t, y[0], y[1])]
    )

    # Set initial conditions and times
    ic = [1, 3]
    t_initial = 0.0
    # t_final = 5.488138468035 # 1 revolution
    t_final = 5.49  # 1 revolution
    n_it = 20

    time_history_val = np.arange(t_initial, t_final, step_size)

    # Run propagation
    try:
        start_time = time.perf_counter()
        tm_d = audi_int.propagate_tm_validated_picard(
            eom_volterra, [x1, x2], t, ic, order, time_history_val, domain_size, n_it=n_it
        )
        elapsed_time = time.perf_counter() - start_time
        success = True
    except:
        success = False

    # Save generic file on the propagation
    config_output_file = "config.json"
    audi_int.write_config_to_json(
        output_dir,
        config_output_file,
        f,
        step_size,
        order,
        domain_size,
        ic,
        t_initial,
        t_final,
        time_history_val,
        n_it,
        success,
        elapsed_time
    )

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_file = f"picard_tm_o{order}_ss{step_size}_ds{domain_size}"
    for it, tm in enumerate(tm_d):
        pyaudi.save(tm, output_dir + output_file)


if __name__ == "__main__":
    main()
