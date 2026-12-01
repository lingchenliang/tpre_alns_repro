# S2. Matched comparison of predicted substitution scores and simulated backup assignments

This independent computational experiment tests the backup-station ranking mechanism in Section 3.4. It uses newly generated training and evaluation instances, a newly fitted twin-branch network, and simulated outcomes from the published reference implementation. The experiment has its own checkpoint and seed sets.

## Reproduce the experiment

Extract the complete archive. The run used CPython 3.12.14, NumPy 2.3.5 and CPU PyTorch 2.7.0 on Windows. The included subset of the public reference code is unmodified from commit `d91e0b04ce9807cc62fda1231e2f28e1a5394a7a` at https://github.com/lingchenliang/tpre_alns_repro. The reference license is included. In a Python virtual environment, install the pinned dependencies and run the following commands at the archive root. Upstream PyTorch provides CPU wheels at https://download.pytorch.org/whl/cpu.

```text
python -m pip install numpy==2.3.5
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python rerun.py --mode score --out reproduced
python rerun.py --mode summarize --out reproduced
```

The score mode uses the included fitted checkpoint. To retrain using the published training procedure on 25-customer instances, run the following commands.

```text
python rerun.py --mode train --out retrained
python rerun.py --mode score --out rescored --checkpoint retrained/twin_branch_evaluator.pt
python rerun.py --mode summarize --out rescored
```

To recompute the table from the supplied candidate outcomes only, run `python rerun.py --mode summarize --out reported`. The precomputed reports are in `reported/`. Different software builds or CPU libraries may introduce minor floating-point differences in a new fit.

## Experiment design

The training procedure used twelve new 25-customer, five-station instances (seeds 1000000 through 1000011), 400 route–scenario records per instance and the public route generator. Each instance used 17 scenarios in each of three disruption settings for training-sample generation. The reference routine split by base instance using seed 2025, fitted both normalizers to the training partition and selected the checkpoint by validation loss (35-epoch cap, patience 10, batch size 128, learning rate 0.001). Split membership and counts, loss history, prediction metrics and frozen weights are in `training/`.

The separate evaluation used 30 newly generated instances (seeds 7100000 through 7100029). Each dispatch came from the reference solver's deterministic initial-solution routine. All planned charging stops with at least two unused alternative stations that passed nominal forward propagation at that same position entered the comparison. Stops were evaluated regardless of their vulnerability rank or estimated probability of zero available capacity, making this a conditional comparison of candidates at a given stop. The archive records the two trigger criteria as separate diagnostics. Instances where initial planning failed and stops with fewer than two eligible alternatives are accounted for in `plan_audit.json`.

For each eligible stop, each alternative replaced the primary **only in the model input**. The reported score is the contribution of the affected route to the fleet score. The other routes contribute the same constant for every candidate at that stop. A direct call to the full reference scorer verifies a fixed candidate-pair score difference in each represented instance. The score averages the published composite (predicted cost increment + 100 × predicted failure probability + 25 × summed predicted station vulnerability) over 30 independently generated scoring scenarios. It is a ranking measure. It is not calibrated in CU.

For simulated outcomes, the dispatched route, primary station, planned charges, rests and all other backup records remained fixed. Only the target station's assigned backup varied. The default was the reference planner's nearest forward-feasible alternative by added route distance. Each candidate was tested against the same 500 evaluation scenarios for its instance. Score and evaluation seeds were disjoint. Both sets were split equally between the high-occupation/high-damage and extreme settings. For zero-based instance i, the two scoring seeds were 8100000 + 100i and 8100001 + 100i. The two evaluation seeds were 9100000 + 100i and 9100001 + 100i. A candidate assignment was counted as activated only when the trace recorded an assigned-backup switch to that candidate at the target stop.

The simulator received a copy of the certified executable plan with that one stored assignment updated. It preserved the simulator's existing wait, local-repair and infeasibility rules. Fleet scenario cost and infeasibility combined the modified route and unmodified routes on the same scenario. Every default candidate's complete cost vector was checked against the native full-fleet simulation. Mean total cost includes the fixed plan cost. The 90% CVaR uses the fleet scenario-dependent cost (including the published detour-time weighting and infeasibility penalty). Fleet failure means any route failed. All scopes and weights match across candidates. Reported differences use selected minus default, so a negative difference favors the selected assignment.

Within-stop candidate pairs are concordant when the lower score also has the lower simulated outcome. Outcome ties are counted separately (absolute tolerance 0.000001 CU for monetary outcomes or 0.000001 percentage points for the failure rate). Outcomes are not pooled across stops to calculate concordance. For the paired selection comparison, the predicted minimum is selected at each stop, breaking exact ties by station ID. The summary includes both stop means and equally weighted base-instance means. Counts of candidate pairs, scenario evaluations and activations contain repeated observations on shared instances and scenarios.

## Files

* `reported/scenario_outcomes.csv.gz` contains one row per instance, stop, candidate and scenario, including realized fleet scenario cost, fleet failure, target activation, local repair and attribution of failure to the target. Scenario indices 0–249 are high-occupation/high-damage; indices 250–499 are extreme.
* `reported/candidates.csv` contains the candidate-level model score, cost and risk summaries, activation counts, and target-trigger diagnostics (nominal zero-capacity share and highest vulnerability). `assigned_n` counts successful assigned-backup switches at the target stop.
* `reported/stop_comparisons.csv` and `reported/summary.json` give stop and aggregate comparisons.
* `reported/plan_audit.json` lists all generated instances, including their deterministic plans where feasible, the planned stop inventory, and the number of eligible stops and alternatives.
* `reported/baseline_checks.csv` reports agreement with the public default simulator and scorer. `training/` contains the independent training artifacts. The experiment scripts and referenced code are included for rerunning both stages.
* `SHA256SUMS.txt` lists the digest of each other archive entry.

## Secondary analysis of triggered target positions

The primary sample contained no eligible stop meeting both station-level trigger conditions. A separate stress check uses the same 30 new base instances, frozen plans and checkpoint, with an occupation probability of 0.95, hidden-damage probability of 0.10, and 35–75 min queue delays. Each base instance uses 30 scoring scenarios (seed 11100000 + 100i) and 500 independent evaluation scenarios (seed 12100000 + 100i). Only the highest-vulnerability stop is tested, and only when its nominal zero-capacity share exceeds 0.50 and it has at least two eligible alternatives. The additional rolling high-risk screening gate for ALNS candidates is outside this test. This conditional stress setting is not an estimate of operational frequency.

The public targeted-repair operator evaluates each alternative after deterministic restoration of its substituted plan. The candidate set can include substitutions requiring additional station insertions for the counterfactual score. The actual plan always retains its initial primary station and route. Each assigned alternative and the initial stored backup record (which may be empty) is simulated using the reference full-fleet evaluator. Unlike the primary analysis's directly feasible substitutions, this secondary check uses the operator's own candidate enumeration and selection. Candidate scores in this secondary table are full-fleet scores. They are used only for within-position rankings.

To rerun this check with the supplied checkpoint and primary sample inventory, use `python rerun.py --mode stress --out stress_reproduced`. The files in `stress/` supply position eligibility, each candidate's simulated metrics and default baseline, fleet scenario losses, and the aggregate conditional comparisons. These secondary results are reported separately from the primary comparisons.

## Observed comparisons

In the primary comparison (11 instances, 12 stops, 29 candidate assignments), both mean total cost and 90% CVaR had 10 concordant pairs, eight discordant pairs and five tied pairs. All 23 pairs tied on fleet failure frequency. The selected candidate differed from the default at six stops. Averaged within base instance and then across instances, the selected-minus-default differences were +0.73 CU in mean cost, +1.12 CU in CVaR and 0 percentage points in failure frequency.

In the separate trigger-conditioned stress comparison (14 instances, 14 stops, 47 candidate assignments), the 59 pairs comprised 14 concordant, four discordant and 41 tied pairs for mean cost; five concordant, four discordant and 50 tied pairs for CVaR; and one concordant, one discordant and 57 tied pairs for failure frequency. Mean selected-minus-default differences were −0.024 CU in mean cost, −0.335 CU in CVaR and 0 percentage points in failure frequency. Together the results indicate limited agreement, especially for tail risk, and frequent ties under backup-only adjustment.
