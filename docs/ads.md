# Automatic domain splitting

`audi_integrate.ads` adds automatic domain splitting (ADS) to the validated Taylor integrators,
following

> A. Wittig, P. Di Lizia, R. Armellin, K. Makino, F. Bernelli-Zazzera, M. Berz (2015).
> Propagation of large uncertainty sets in orbital dynamics by automatic domain splitting.
> *Celestial Mechanics and Dynamical Astronomy* 122, 239–261. doi:10.1007/s10569-015-9618-3

## What it addresses

Each validated step adds to the remainder of the Taylor models in three ways:

1. **Time truncation**: the Lagrange term of the time series, `dt^k/k! f^[k](B)`. The step-size
   control keeps this below the tolerance.
2. **Order truncation**: every Taylor-model product drops the terms above the order of the model
   (the spatial variables) into the remainder. These terms grow as the flow distorts the initial
   box, and nothing in the integrator limits them.
3. **Carried remainder**: the remainder from earlier steps, propagated through the step with
   interval arithmetic.

ADS targets part 2. A Taylor expansion of order n over a box of radius r has a truncation error of
order r^(n+1), so halving the box along one variable reduces that variable's order-n terms by 2^n.
ADS splits the initial box only when and where the polynomial needs it, rather than starting from a
fine grid of boxes.

It does not reduce part 3. The growth of the carried remainder per unit time does not depend on the
box size, and a split cannot undo remainder that has already accumulated. It does not reduce
part 1 either.

## The method as implemented

After every accepted integration step (never at the initial time, and not after the final step):

1. **Normalise.** The paper works on the domain [-1, 1]^k. pyaudi Taylor models use deviations from
   an expansion point in physical units, so each coefficient a_α is multiplied by Π r_j^α_j, with
   r_j the distance from the expansion point to the domain's edge in variable j
   (`normalised_coefficients`).
2. **Estimate the truncation error** (paper, Sec. 3). Compute the size of each order,
   S_i = Σ_{|α| = i} |a_α| for i = 0..n. Fit A·exp(B·i) to the non-zero S_i by least squares on
   log S_i, and evaluate the fit at i = n + 1 (`exponential_fit_estimate`, `truncation_estimate`).
   With fewer than two non-zero orders there is nothing to fit, and the estimate is 0.
3. **Decide.** Split if the estimate of any state component exceeds the splitting tolerance
   `eps_split` (`needs_split`).
4. **Choose the direction** (paper, Sec. 3). For each variable x_j, write P = Σ_m x_j^m q_{j,m}, size
   each q_{j,m} by the sum of its absolute coefficients, and fit and extrapolate to m = n + 1 in
   the same way. Split along the variable with the largest estimate over all components
   (`split_direction`).
5. **Split.** Halve the domain of that variable and re-expand every component around the centre c
   of each half: P_new(d) = P(d + c − e), where e is the old expansion point (`split_tms`).
   The polynomial keeps its degree, so this is exact. The remainder is kept unchanged on both
   halves: it bounds the error on the whole box, so it bounds it on each half.
6. **Continue.** Both halves carry on from the split time and can be split again, up to
   `max_splits` times counted from the initial box.

`propagate_tm_validated_ads` drives this with fixed steps (`th=`, through
`propagate_tm_validated`) or variable steps (`t0=`, `tf=`, through `propagate_tm_validated_vss`).
With variable steps, each subdomain starts its own step-size control at its split time. The result
is a list of `Subdomain`s, each holding its Taylor models over time, its number of splits, and
whether it was split. Together, the subdomains that were not split (`final_subdomains`) partition
the initial box, and all of them reach the final time.

## Choices and deviations

- **Several state components.** The paper describes the criterion for one polynomial. Here a split
  happens if *any* component exceeds the tolerance, and the direction is the variable with the
  largest estimate over all components.
- **Reaching the limit.** In the paper, a set that would need a 13th split stops integrating and is
  stored as "incomplete". Here a subdomain at `max_splits` carries on unsplit. Its Taylor model is
  still a valid enclosure, just a wider one, so the final subdomains always cover the whole initial
  box.
- **Validated setting.** The paper uses non-validated differential algebra. Here the remainder is
  carried along and every subdomain is a rigorous enclosure, apart from floating-point rounding,
  which this package does not track anywhere.
- **Fit in log space.** The paper says "least squares fit" of A·exp(B·i) without naming the space.
  The fit here is linear in log S_i.

## Caveats

- **Order 0 is part of the fit, as in the paper.** That makes the estimate depend on the state's
  offset. A map with only orders 0 and 1 (the identity, or a linear flow) gets the two-point
  estimate S_0·(S_1/S_0)^(n+1) instead of 0. On a Lotka-Volterra orbit (order 4, box width 0.05)
  the estimate with and without order 0 differs by less than 2× after the first step, and both
  track the measured order-truncation remainder (correlation 0.95 in log). For nearly linear
  systems on boxes that are wide compared with the state, expect early splits.
- **Cost.** Every split doubles the work from that time on. Splits late in a run are cheap; early
  splits multiply the whole run.
- **Choosing `eps_split`.** As in the paper, it plays the role of a one-step tolerance and has to be
  chosen per problem. `scripts/lv_ads.py` shows the estimate over time next to the tolerance, which
  helps to pick it.

## Results on Lotka-Volterra

The settings are order 4, time order 6, variable steps, and one orbit (t = 5.49) from (1, 3). The
remainder is the largest remainder width over all final subdomains and both components.

| box width | splitting | subdomains | final remainder | first split |
|---|---|---|---|---|
| 0.05 | none | 1 | 1.02e-3 | – |
| 0.05 | eps 1e-8, at most 3 | 8 | 5.9e-4 (1.7× smaller) | t = 3.52 |
| 0.05 | eps 1e-9, at most 4 | 16 | 5.5e-4 (1.9× smaller) | t = 1.36 |
| 0.2 | none | 1 | 1.34 (wider than the box itself) | – |
| 0.2 | eps 1e-5, at most 4 | 8 | 0.335 (4× smaller) | t = 3.49 |

Every exact solution checked (`scripts/lv_ads.py`, `tests/perf/ads_test.py`) lies inside the
enclosure of its own subdomain.

The gain is real but limited on this system, because most of the final remainder is not order
truncation. Tracing one step at a time for the 0.05 box showed this:

- **Order truncation** creates about 3e-5 of new remainder over the orbit, against about 1.5e-8
  from time truncation.
- **Carried remainder** dominates: it grows about a million-fold over the orbit, because interval
  arithmetic turns contracting directions into growing ones.
- **Where the final remainder comes from:** about half was created early by time truncation and
  half by order truncation. Both were then amplified.

ADS removes order truncation *after* the first split, so it cannot touch what accumulated before.
Splitting earlier hardly helps, as the 1e-9 row shows: twice as many subdomains for 7% less
remainder.

**Cost.** The cost grows with the number of subdomains times the part of the orbit each one covers.
The late part of the orbit is also where the steps are smallest and slowest. On a shared machine,
`scripts/lv_ads.py` with its defaults took 108 s without splitting and 1471 s with it. Followed
alone, one chain of subdomains took about 40 s, which suggests roughly 3 minutes on an idle machine.
Measure on your own machine before planning sweeps.

## Usage

```python
import numpy as np, sympy as sp
from audi_integrate import propagate_tm_validated_ads, final_subdomains, plot_ads_partition, plot_ads_enclosures

t = sp.Symbol("t")
x1, x2 = sp.Function("x1")(t), sp.Function("x2")(t)
f = [2 * x1 * (1 - x2), -x2 * (1 - x1)]

subs = propagate_tm_validated_ads(f, [x1, x2], t, [1, 3], 6, 4, 0.05, eps_split=1e-8, max_splits=3,
                                  t0=0.0, tf=5.49)          # or th=np.linspace(...) for fixed steps
for s in final_subdomains(subs):
    print(s.domain, s.splits, [tm.rem_bound for tm in s.tms[-1]])

plot_ads_partition(subs)     # the initial box, split and shaded by the number of splits
plot_ads_enclosures(subs)    # the final enclosure of every subdomain
```

`scripts/lv_ads.py` runs Lotka-Volterra with and without splitting, checks random starting points
against their exact solutions, and plots the split box, the final enclosures, and the remainder
width and truncation estimate over time:

```bash
python scripts/lv_ads.py --tf 2 --eps 1e-10 --max-splits 2 --output ads.png   # about 2 minutes
python scripts/lv_ads.py                                                     # one orbit, eps 1e-8, 3 splits
```

## Tests

- `tests/unit/ads_test.py` covers:
  - the fit, including the paper's Fig. 4 example √(1 + x/2), whose 10th-order term it predicts
    to within 3×,
  - normalisation and the choice of direction,
  - exactness of the split,
  - the stop and restart hooks in both propagators,
  - the driver on x1′ = −x1², x2′ = x1·x2. That system has an exact solution, so every subdomain
    is checked pointwise at every step. The tests also check that the final subdomains partition
    the box, and that splits happen exactly when the tolerance and the limit say.
- `tests/unit/plotting_test.py` checks the two plots.
- `tests/unit/scripts_test.py` runs the showcase script on a short case.
