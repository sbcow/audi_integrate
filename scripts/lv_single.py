# Generic imports
import numpy as np
import argparse
import sympy as sp
from pathlib import Path
import time

# Specific imports
from pyaudi import save
import audi_integrate as audi_int


def main():
    """
    One validated propagation of the Lotka-Volterra system. Replaces lv_taylor_single.py,
    lv_taylor_single_vss.py and lv_picard_single.py; output file names are unchanged.

    Taylor, fixed step:     --method taylor --torder 6 --stepsize 0.05 --order 4 --domainsize 0.05
    Taylor, variable step:  --method taylor --torder 6 --order 4 --domainsize 0.05  (no --stepsize)
    Picard, fixed step:     --method picard --nit 20 --stepsize 0.01 --order 4 --domainsize 0.05

    To run the 26th row of a parameter file:
    ```
    python lv_single.py --method taylor $(sed -n '26p' ../hpc/params.txt) --log 2
    ```
    """

    ## Parameters
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=("taylor", "picard"), required=True)
    p.add_argument("--order", type=int, required=True)
    p.add_argument("--torder", type=int, help="time order (taylor only)")
    p.add_argument("--nit", type=int, help="Picard iterations (picard only)")
    p.add_argument("--stepsize", type=float, help="fixed step size; omit for variable step (taylor only)")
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
    def_output_dir = audi_int.PROJECT_ROOT + "/output/test1/"
    p.add_argument("--output_dir", default=def_output_dir, type=str, required=False)
    args = p.parse_args()
    if args.method == "taylor" and args.torder is None:
        p.error("--method taylor needs --torder")
    if args.method == "picard" and (args.nit is None or args.stepsize is None):
        p.error("--method picard needs --nit and --stepsize")

    order, t_order, n_it = args.order, args.torder, args.nit
    domain_size, log, output_dir = args.domainsize, args.log, args.output_dir
    vss = args.method == "taylor" and args.stepsize is None
    step_size = "variable" if vss else args.stepsize

    # Define equations
    t = sp.Symbol("t")
    x1 = sp.Function("x1")(t)
    x2 = sp.Function("x2")(t)
    f = [2 * x1 * (1 - x2), -x2 * (1 - x1)]

    # Set initial conditions and times
    ic = [1, 3]
    t_initial = 0.0
    t_final = 5.49  # 1 revolution
    # Fixed grid ends exactly at t_final (last step may be shorter), so runs with different step
    # sizes are compared at the same time
    n_steps = 0 if vss else int(np.ceil((t_final - t_initial) / step_size - 1e-9))
    th = [] if vss else np.minimum(t_initial + step_size * np.arange(n_steps + 1), t_final)

    # Run propagation
    try:
        start_time = time.perf_counter()
        if vss:
            tm_d, th = audi_int.propagate_tm_validated_vss(
                f, [x1, x2], t, ic, t_order, order, domain_size, t0=t_initial, tf=t_final, log=log
            )
        elif args.method == "taylor":
            tm_d = audi_int.propagate_tm_validated(
                f, [x1, x2], t, ic, t_order, order, th, domain_size, log=log
            )
        else:
            eqs = [sp.lambdify((x1, x2), eq, modules="numpy") for eq in f]
            eom = lambda t, y: np.array([eq(y[0], y[1]) for eq in eqs])
            tm_d = audi_int.propagate_tm_validated_picard(
                eom, [x1, x2], t, ic, order, th, domain_size, n_it=n_it, log=log
            )
        elapsed_time = time.perf_counter() - start_time
        success = True
    except RuntimeError:
        elapsed_time = None
        success = False

    # Save generic file on the propagation
    audi_int.write_config_to_json(
        output_dir,
        "config.json",
        f,
        step_size,
        order,
        domain_size,
        ic,
        t_initial,
        t_final,
        th,
        success,
        elapsed_time,
        log=log,
        t_order=t_order,
        n_it=n_it,
    )

    if success:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        if args.method == "picard":
            output_file = f"picard_tm_o{order}_ss{step_size}_ds{domain_size}_nit{n_it}.json"
        elif vss:
            output_file = f"picard_tm_o{order}_to{t_order}_ss{step_size}_ds{domain_size}.json"
        else:
            output_file = f"picard_tm_o{order}_ss{step_size}_ds{domain_size}.json"
        save(tm_d, str(Path(output_dir) / output_file))


if __name__ == "__main__":
    main()
