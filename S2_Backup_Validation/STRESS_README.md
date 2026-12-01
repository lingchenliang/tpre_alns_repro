# Trigger-conditioned stress analysis

This secondary experiment uses the same 30 independent synthetic instances and initial fleets as the main candidate comparison. It runs if the main comparison contains fewer than five eligible stops that are both the most vulnerable station on the full plan and unavailable in more than half of the scoring scenarios. The separately trained evaluator and the tested public reference commit are shared between the two analyses.

The station occupation probability is 0.95, the conditional hidden-damage probability is 0.10, and occupied-state waiting times are sampled uniformly between 35 and 75 minutes using the public generator. For zero-based instance index i, 30 scoring scenarios use seed 11100000 + 100i, and 500 independent reporting scenarios use seed 12100000 + 100i. Every candidate within an instance is tested against the same reporting scenarios.

Within each fixed initial plan, the analysis selects its highest predicted-vulnerability primary (ties use the route and position indices), applies the greater-than-0.50 zero-capacity requirement at nominal arrival, and retains positions with at least two alternatives admissible under the released targeted-repair operator. That operator permits deterministic restoration of a replacement route. The main comparison restricted replacement paths to those feasible without further route restoration. In the stress analysis the stored default backup can be empty.

The published targeted-repair procedure scores replacement routes. For each alternative, the actual primary route and nominal plan are held fixed, and only the stored backup at the selected position changes. The complete fleet simulator evaluates each edited plan. The comparator retains the original stored backup (including an empty record). The experiment isolates the position trigger and does not run the rolling high-risk ALNS screening gate.

The candidate CSV gives the predicted score, selected station, mean fleet total cost, scenario-cost CVaR at 0.90, failed-fleet-scenario percentage and the corresponding baseline metrics. The loss file provides the fleet scenario costs behind the means and tail measures. Lower predicted and observed values indicate a favorable ordering. The reported concordance numerator counts within-position candidate pairs; ties in score or measured performance are reported separately. Selected-minus-default means weight each represented instance equally.

Use the same environment and repository version as the main experiment. Make the reference package's src directory and the directory containing validate_backups.py available on PYTHONPATH. With the main run output and checkpoint, invoke:

```
python stress_validation.py --primary reported --checkpoint training/twin_branch_evaluator.pt --out stress
```
