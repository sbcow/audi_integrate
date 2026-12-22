# audi_integrate

Validated (verified) integration of ordinary differential equations with Taylor models from
[pyaudi](https://github.com/darioizzo/audi). Instead of one numerical trajectory, it propagates a
whole box of initial conditions and returns, at each step, Taylor models whose polynomial plus
remainder are guaranteed to contain the true solution for every starting point in the box.

Three methods are available:

| Function | Method | Step size |
|---|---|---|
| `propagate_tm_validated` | Taylor series in time, a priori enclosure by Picard-Lindelöf iteration (low- or high-order, `ho=`) | fixed time grid |
| `propagate_tm_validated_vss` | the same, with step-size control after Nedialkov, Jackson and Pryce (2001) | variable |
| `propagate_tm_validated_picard` | Picard-operator iteration with enclosure inflation and refinement (Berz, Makino) | fixed time grid |
| `propagate_tm_validated_ads` | either Taylor method, splitting the initial box when the Taylor models stop converging (Wittig et al. 2015) | fixed or variable |

`rk78_t`, `rk4_t` and `euler` are plain (non-validated) fixed-step integrators for comparison.

## Requirements

**pyaudi with the Taylor-model remainder fixes.** Validated results need every Taylor-model
operation to bound its remainder correctly. Earlier pyaudi builds get the sign of the remainder
wrong for `-tm` and `scalar - tm`, and can drop the input remainder in `sin`, `cos`, `exp` and
`scalar / tm`. Build pyaudi from the `feature/tm_valid_int` branch of
[sbcow/audi](https://github.com/sbcow/audi) (commit `8d1da1f` or later) until the fixes are
released. The fixed build still reports version 1.10.4, so the version number cannot tell them
apart: run `pytest tests/unit/pyaudi_contract_test.py` after installing pyaudi, which checks
exactly these operations.

Other packages (conda-forge): `python`, `numpy`, `sympy`, `scipy`, `matplotlib`, `pandas`, `pytest`.

## Installation

```bash
conda env create -f /path/to/audi/audi_devel.yml -n audi_valint   # audi's build dependencies
conda activate audi_valint
conda install -c conda-forge sympy scipy pandas pytest

# 1. audi (C++ headers) and 2. pyaudi, both installed into the conda environment
git clone -b feature/tm_valid_int https://github.com/sbcow/audi.git && cd audi
cmake -S . -B build -DAUDI_BUILD_AUDI=yes -DAUDI_BUILD_PYAUDI=no -DAUDI_BUILD_TESTS=no \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX
cmake --build build --target install
cmake -S . -B build_pyaudi -DAUDI_BUILD_AUDI=no -DAUDI_BUILD_PYAUDI=yes \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX -DCMAKE_PREFIX_PATH=$CONDA_PREFIX
cmake --build build_pyaudi --target install
cd ..

# 3. this package, without letting pip touch the dependencies
pip install -e . --no-deps
```

Use `CMAKE_BUILD_TYPE=Release` for real runs: a Debug build of pyaudi is much slower.

`pyproject.toml` deliberately lists no dependencies. A source-built pyaudi has no pip metadata,
so pip would see it as missing and install the outdated PyPI package over it.

## Usage

```python
import numpy as np
import sympy as sp
import audi_integrate as ai

t = sp.Symbol("t")
x1, x2 = sp.Function("x1")(t), sp.Function("x2")(t)
f = [2 * x1 * (1 - x2), -x2 * (1 - x1)]          # Lotka-Volterra

# Fixed step: Taylor models of order 4, time order 6, box of width 0.05 around (1, 3)
th = np.linspace(0.0, 0.5, 11)
tms = ai.propagate_tm_validated(f, [x1, x2], t, [1, 3], 6, 4, th, 0.05)
final_x1, final_x2 = tms[-1]
print(final_x1.get_bounds() + final_x1.rem_bound)  # guaranteed range of x1(0.5)

# Variable step from t0 to tf
tms_v, th_v = ai.propagate_tm_validated_vss(f, [x1, x2], t, [1, 3], 6, 4, 0.05, t0=0.0, tf=0.5)
```

The Picard method takes a numeric right-hand side `f(t, y)` that works on arrays of Taylor
models, instead of sympy expressions. Results can be stored with `pyaudi.save(tms, "file.json")`
and read back with `pyaudi.load`.

Current limits:
- autonomous systems only (no explicit `t` in the equations; add `t` as a state with `t' = 1`),
- forward in time only,
- one domain size `ds` for all variables.

## Automatic domain splitting

`propagate_tm_validated_ads` estimates, after every step, the size of the Taylor-model terms just
above the model's order (an exponential fit to the sizes of the orders it has). When that estimate
exceeds `eps_split`, it halves the initial box along the variable that contributes most, re-expands
both halves exactly, and continues each one separately. This limits the remainder that order
truncation adds as the flow distorts the box. It does not limit the time-truncation or
carried-remainder growth. See [docs/ads.md](docs/ads.md) for the method, the choices where the paper
is silent, and how to pick the tolerance.

## Scripts

`scripts/` holds the Lotka-Volterra experiments and their analysis:

| Script | Purpose |
|---|---|
| `lv_single.py` | one run, for HPC parameter sweeps: `--method taylor\|picard`, no `--stepsize` means variable step |
| `lv_load.py`, `lv_3d.py`, `plot_utils.py` | read a sweep's output folders (and Slurm statistics) and plot widths and run times |
| `lv_plot_single.py` | plot one `lv_single.py` run: enclosures, remainder width and step size |
| `lv_ads.py` | Lotka-Volterra with and without automatic domain splitting, checked against exact solutions |
| `lv_taylor.py`, `lv_picard.py`, `sin_vss.py` | interactive examples |

```bash
python scripts/lv_single.py --method taylor --torder 6 --order 4 --stepsize 0.05 --domainsize 0.05 --output_dir out/task_1/
```

## Tests

```bash
pytest            # unit tests, about 15 s
pytest -m perf    # long accuracy, end-to-end and timing tests, about 15 min
pytest -m ""      # both
```

- `tests/unit/` checks the logic of every module, and checks enclosures pointwise against exact
  or high-precision solutions.
- `tests/perf/` runs long propagations, a full `lv_single.py` orbit, and time budgets. On a slower
  machine, scale the budgets with `AUDI_PERF_FACTOR=2 pytest -m perf`.
- Tests marked `xfail` document known bugs that are not fixed yet; each mark gives the reason.
  They are strict, so a fixed bug shows up as a failure until its mark is removed.

## Layout

```
src/audi_integrate/
    val_int.py               validated integrators (Taylor, variable step, Picard)
    sympy_utils.py           symbolic time derivatives
    numerical_integrators.py rk78_t, rk4_t, euler
    plotting_functions.py    enclosure plots and Monte Carlo samplers
    io.py                    run configuration as JSON
    ads.py                   automatic domain splitting
docs/ads.md                  automatic domain splitting: method, choices, usage
scripts/                     experiments and analysis (see above)
tests/unit/, tests/perf/     test suites (see above)
```
