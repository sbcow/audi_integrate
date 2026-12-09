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
    python lv_picard_single.py $(sed -n '26p' ../hpc/params.txt) --log 2
    ```
    """

    ## Parameters
    p = argparse.ArgumentParser()
    p.add_argument("--order", type=int, required=True)
    p.add_argument("--torder", type=int, required=True)
    p.add_argument("--stepsize", type=float, required=True)
    p.add_argument("--domainsize", type=float, required=True)
    p.add_argument(
        "--log",
        nargs="?",
        const=1,
        default=0,
        type=int,
        choices=(0, 1, 2),
        help="Logging level: 0=none, 1=basic, 2=verbose",
    )
    def_output_dir = audi_int.PROJECT_ROOT + "/output/test1"
    p.add_argument("--output_dir", default=def_output_dir, type=str, required=False)
    args = p.parse_args()

    # Convert params
    order = args.order
    t_order = args.torder
    step_size = args.stepsize
    domain_size = args.domainsize
    log = args.log
    output_dir = args.output_dir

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

    time_history_val = np.arange(t_initial, t_final, step_size)

    # Run propagation
    try:
        start_time = time.perf_counter()
        tm_d = audi_int.propagate_tm_validated(
            f, [x1, x2], t, ic, t_order, order, time_history_val, domain_size, log=log
        )
        elapsed_time = time.perf_counter() - start_time
        success = True
    except RuntimeError:
        elapsed_time = None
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
        success,
        elapsed_time,
        log=log,
        t_order=t_order,
    )

    if success:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        output_file = f"picard_tm_o{order}_ss{step_size}_ds{domain_size}.json"
        for it, tm in enumerate(tm_d):
            save(tm, output_dir + output_file)


if __name__ == "__main__":
    main()
