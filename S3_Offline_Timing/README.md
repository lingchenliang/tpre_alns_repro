# S3. Independent offline data-preparation timing

This supplement records the elapsed time required to generate a new set of 20,000 route–scenario records on a reference implementation. The comparison matches the original study's sample count and base-instance size classes. The selected routes and resulting samples are newly generated.

## Workload and scope

The 60 new synthetic base instances comprise 20 each of 25, 50 and 100 customers, with five, eight and twelve candidate charging stations, respectively. For each instance the profiling script constructs six or seven distinct, forward-feasible routes with station visits using deterministic seeded insertion. It pairs each of the 400 routes with 50 independent, pregenerated station-state scenarios. The settings are low occupation/low damage, high occupation/high damage, and extreme disruption, rotated so each setting contributes 16 or 17 scenarios per instance. The 50 scenarios are shared across routes from that instance.

The public reference function `build_route_scenario_sample` constructs the nominal and perturbed feature matrices, runs the nominal and scenario simulations and computes the cost-increment, infeasibility and station-vulnerability labels. All 20,000 records are materialized in memory. The stopwatch measures (1) base-instance and scenario generation, (2) construction of the independent feasible route pool, and (3) route–scenario feature and label construction. Total preparation includes these stages and minimal loop bookkeeping. Importing dependencies, training the neural evaluator, writing output files and hashing the records are outside the timer.

The historical training route pool was selected from two 500-iteration preliminary ALNS runs per base instance. The public repository does not contain the original route trajectories or their sampling logs. The profiling script uses a new nominal-insertion route pool. Its routes average 8.00 stops and 1.45 station visits, compared with the original reported averages of 11.7 stops and 1.8 station visits. Accordingly the new timing does not include the historical ALNS trace-harvesting or stratified-selection time. Table T of S1 Appendix separately reports 201.5 seconds for fitting the original twin-branch evaluator.

## Reproduction

The three measurements used separate single-process invocations on a Windows 10 Pro 22H2 workstation (Intel Core i7-13790F), with CPython 3.12.14 and NumPy 2.3.5. OMP, MKL and OpenBLAS thread limits were set to one. Each invocation generated identical records from fixed seeds. The record digest covers the nominal features, perturbed features, station mask, station vulnerability, cost increment, infeasibility indicator and simulated cost for every pair. Different hardware, library versions and concurrent host activity can affect wall-clock duration.

The archive includes the required subset of the public reference implementation at commit `d91e0b04ce9807cc62fda1231e2f28e1a5394a7a`, its MIT license, and the profiling script. After installing NumPy 2.3.5, run the commands below from the extracted archive root. A working Python 3.12 environment with NumPy can run the measurement offline.

```text
python -m pip install numpy==2.3.5
python rerun.py run1
python rerun.py run2
python rerun.py run3
```

The three complete records are under `raw/`, each containing the base-instance seed specification through the script, route lists, per-instance sample counts, environment information, measured times and sample digest. The medians and ranges are in `timing_summary.json`. The checksum manifest covers all other files in the archive.

## Measured wall-clock time

| Stage | Median (s) | Range over three runs (s) |
|---|---:|---:|
| Instances and scenarios | 2.62 | 2.60–2.64 |
| New route pool | 3.50 | 3.45–3.52 |
| Feature extraction and simulation labels | 38.57 | 38.06–39.08 |
| Total preparation | 44.64 | 44.17–45.24 |
