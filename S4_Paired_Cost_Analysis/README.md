# Paired total-cost comparisons for medium and large instances

## Author-reported paired tests

The authors report the following unadjusted results from two-sided exact Wilcoxon signed-rank tests comparing TPRE-ALNS with full-recourse risk-aware ALNS. Each comparison uses ten paired base-instance mean total costs, with stochastic runs averaged within each instance.

| Instance size | Exact p | p rounded to four decimal places |
|---|---:|---:|
| Medium | 1/512 = 0.001953125 | 0.0020 |
| Large | 1/256 = 0.00390625 | 0.0039 |

`author_reported_tests.csv` records these author-confirmed results. The ten original cost pairs per size are unavailable in this archive, so these point values have not been independently recomputed from the paired observations.

## Independent check using Table O

Table O in S1 Appendix gives the mean and sample SD of the ten paired cost differences for each size. The calculation below assumes equal weighting of instances and rounding of the mean and sample SD to the nearest 0.1 CU. Under a symmetric null, the signed-rank test assigns independent, equiprobable signs conditional on the absolute differences. The Table O summaries bound the possible p-values for each size.

| Size | Mean difference, TPRE minus full (CU) | Sample SD (CU) | R lower bound with rounding | Minimum number with lower TPRE cost | Conservative unadjusted p upper bound |
|---|---:|---:|---:|---:|---:|
| Medium | −132.9 | 58.4 | 8.5163 | 9 of 10 | 0.00390625 |
| Large | −376.8 | 149.6 | 8.7566 | 9 of 10 | 0.00390625 |

## Why these are bounds

Let d denote a full-recourse instance mean minus its matched TPRE-ALNS mean. Positive d favors TPRE-ALNS. For n = 10, define R = (sum d)² / sum(d²). If m is the sample mean and s is the sample SD, then R = (10m)² / (10m² + 9s²). The lower bound for R uses the displayed magnitude of m minus 0.05 CU and the displayed s plus 0.05 CU. R exceeds 8 for both comparisons, including these conservative rounding endpoints.

If any two differences summed to zero or less, the remaining eight would have a positive sum at least as large as the full sum. By the Cauchy–Schwarz inequality, the square of that sum is at most eight times the sum of their squares, which in turn is at most eight times the sum of all ten squares. This would require R ≤ 8. Therefore **the sum of every pair is strictly positive**. There can be at most one zero or one adverse difference, and an adverse difference must have a strictly smaller absolute value than each of the other nine.

With zero differences omitted and ties in absolute magnitude assigned average ranks, the exact two-sided sign-flip test therefore has three possibilities:

1. Ten favorable differences give p = 2/1024 = 0.001953125.
2. Nine favorable differences and one zero leave nine nonzero differences, giving p = 2/512 = 0.00390625.
3. Nine favorable differences and one adverse difference give minority rank sum 1. Only an empty minority set or the unique rank-1 item is as extreme in either tail, giving p = 4/1024 = 0.00390625.

Ties among larger favorable differences do not alter those tail counts. The Table O summaries alone do not distinguish these outcomes. Within each size the unadjusted exact p is restricted to **{0.001953125, 0.00390625}**. Both author-reported p-values lie within this set. The matched-pairs rank-biserial correlation, oriented as TPRE minus full, is correspondingly either −1 or −53/55. If adjustment is limited to this family of two size comparisons, a conservative upper bound for each adjusted p is 0.0078125 (Bonferroni, or the common worst-case bound for Holm). This family excludes other study endpoints, algorithms, scales and protocols.

## Run with Python

Only the Python standard library is required. The `bounds` command reads the two actual summary rows and returns conditional bounds. The `self-check` command uses isolated mathematical sign patterns to check the test implementation.

```text
python paired_costs.py bounds
python paired_costs.py self-check
```

`blank_instance_pairs.csv` provides ten empty slots for each scale. Make a copy called `actual_instance_pairs.csv`. Enter the actual base-instance identifier and both methods' mean total costs on that same instance, using the full recorded precision. Each mean should use the same run-aggregation procedure as the study. The slot number is a template row number and does not assert a particular base-instance identifier. The template contains no observations and cannot produce a p-value.

```text
python paired_costs.py paired actual_instance_pairs.csv
```

The paired command computes the differences as TPRE minus full. From the supplied records it calculates the observed positive and negative rank sums, exact unadjusted p, two-test Holm adjustment and rank-biserial correlation. Decimal inputs are compared exactly for zero and tie handling. It also checks whether the reconstructed mean and sample SD agree with the rounding interval of Table O. A disagreement means the new observed test uses different inputs or disagrees with the archived summary; it must be reconciled before the two are presented together.

`conditional_bounds.json` contains the independent summary-based bounds. The table of author-reported tests is stored separately in `author_reported_tests.csv`.
