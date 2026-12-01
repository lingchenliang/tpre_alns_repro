
import argparse
import csv
import json
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "table_o_cost_summaries.csv"
SCALES = ("Medium", "Large")


def number(text):
    try:
        x = Decimal(str(text).strip())
    except InvalidOperation as e:
        raise ValueError(f"Invalid decimal quantity {text!r}") from e
    if not x.is_finite():
        raise ValueError("Use only finite decimal values.")
    return Fraction(x)


def as_p(x):
    return {"fraction": str(x), "decimal": float(x)}


def exact_signed_rank(differences):
    """Two sided, zero differences omitted, tied absolute differences given midranks."""
    counts = Counter(abs(x) for x in differences if x)
    positive = sum(x > 0 for x in differences)
    negative = sum(x < 0 for x in differences)
    base = {"n_pairs": len(differences), "zero": len(differences)-positive-negative,
            "tpre_lower": negative, "tpre_higher": positive}
    if not counts:
        return dict(base, status="all_differences_zero", exact_two_sided_p=None,
                    w_positive=0, w_negative=0, rank_biserial=None)
    ranks2 = {}
    seen = 0
    for size, copies in sorted(counts.items()):
        ranks2[size] = 2 * seen + copies + 1
        seen += copies
    weights = [ranks2[abs(x)] for x in differences if x]
    total = sum(weights)
    observed = sum(ranks2[abs(x)] for x in differences if x > 0)
    # Enumerate the sign-flip distribution by integer subset sums. All 2^m
    # sign allocations are equiprobable conditional on the observed magnitudes.
    ways = Counter({0: 1})
    for w in weights:
        step = Counter(ways)
        for subtotal, n in ways.items():
            step[subtotal + w] += n
        ways = step
    denominator = 1 << len(weights)
    assert sum(ways.values()) == denominator
    tail = sum(count for value, count in ways.items()
               if abs(2*value-total) >= abs(2*observed-total))
    return dict(base, status="computed_from_instance_pairs", w_positive=observed/2,
                w_negative=(total-observed)/2, rank_biserial=float(Fraction(2*observed-total,total)),
                exact_two_sided_p=as_p(Fraction(tail,denominator)))


def rounded_summaries(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    if len(records)!=2 or {row["scale"] for row in records}!=set(SCALES):
        raise ValueError("Supply exactly one Table O cost-summary row for each size.")
    return {row["scale"]:row for row in records}


def moment_bound(row):
    n = int(row["n"])
    if n!=10:
        raise ValueError("This audit is specified for 10 paired base instances.")
    mean = number(row["tpre_minus_full_mean_cu"])
    sd = number(row["sample_sd_cu"])
    half = number(row["reporting_increment_cu"])/2
    if -mean <= half or sd < 0 or half <= 0:
        raise ValueError("Expected a negative cost contrast and a positive reporting increment.")
    low = -mean-half
    high_sd = sd+half
    lower = (n*low)**2 / (n*low**2 + (n-1)*high_sd**2)
    if lower <= n-2:
        raise ValueError("Moment condition is insufficient for this two-value p bound.")
    return {"n_pairs":n,"summary_mean_tpre_minus_full_cu":float(mean),"summary_sample_sd_cu":float(sd),
            "rounding_robust_R_lower":float(lower),"required_R_exceeds":n-2,
            "minimum_number_of_instances_favoring_tpre":n-1,
            "admissible_unadjusted_p":[as_p(Fraction(1,512)),as_p(Fraction(1,256))],
            "conservative_raw_p_upper":as_p(Fraction(1,256)),
            "admissible_rank_biserial_tpre_minus_full":[-1,float(Fraction(-53,55))]}


def holm(values):
    if any(v is None for v in values.values()):
        return None
    adjusted = {}
    prev = Fraction(0)
    for i,(label,p) in enumerate(sorted(values.items(),key=lambda x:x[1])):
        prev = max(prev, min(Fraction(1), (len(values)-i)*p))
        adjusted[label] = as_p(prev)
    return adjusted


def paired(path,summaries):
    with path.open(newline="",encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if len(rows)!=20:
        raise ValueError("Supply exactly ten paired instance means for each of the two sizes.")
    groups = {scale:{} for scale in SCALES}
    slots = {scale:set() for scale in SCALES}
    for nr,row in enumerate(rows,2):
        scale = row["scale"].strip()
        if scale not in groups:
            raise ValueError(f"Row {nr}: unrecognized size {scale!r}.")
        slot = row["slot"].strip()
        if slot not in {str(i) for i in range(1,11)} or slot in slots[scale]:
            raise ValueError(f"Row {nr}: expected a unique slot from 1 through 10 per size.")
        slots[scale].add(slot)
        instance=row["base_instance_id"].strip()
        if not instance or instance in groups[scale]:
            raise ValueError(f"Row {nr}: enter the actual unique base-instance identifier.")
        try:
            delta=number(row["mean_cost_tpre_cu"])-number(row["mean_cost_full_cu"])
        except ValueError as e:
            raise ValueError(f"Row {nr}: supply both actual mean costs.") from e
        groups[scale][instance]=delta
    if any(len(group)!=10 for group in groups.values()):
        raise ValueError("Expected ten distinct base-instance identifiers per size.")
    reports={}
    probabilities={}
    for scale in SCALES:
        vals=list(groups[scale].values())
        m=sum(vals)/10
        var=sum((v-m)**2 for v in vals)/9
        ref=summaries[scale]
        orig_mean,orig_sd=number(ref["tpre_minus_full_mean_cu"]),number(ref["sample_sd_cu"])
        half=number(ref["reporting_increment_cu"])/2
        compatible = abs(m-orig_mean)<=half and max(Fraction(0),orig_sd-half)**2<=var<=(orig_sd+half)**2
        result=exact_signed_rank(vals)
        raw=result["exact_two_sided_p"]
        probabilities[scale]=Fraction(raw["fraction"]) if raw is not None else None
        reports[scale]=dict(result,mean_difference_cu=float(m),sample_sd_cu=float(var)**0.5,
                            compatible_with_published_rounded_mean_and_sd=compatible)
    return {"differences":"TPRE minus full-recourse ALNS","observed_tests":reports,
            "holm_adjusted_p_for_these_two_comparisons":holm(probabilities)}


def self_check():
    # Artificial sign patterns for code verification only. They are never
    # offered as data from the benchmark or written to the instance template.
    unit = [Fraction(1)]*10
    for vals,expected in [(unit,Fraction(1,512)),([0]+unit[1:],Fraction(1,256)),
                          ([-1]+[2]*9,Fraction(1,256)),([1,-1,2,-2],Fraction(1)),
                          ([0,0],None)]:
        p=exact_signed_rank(vals)["exact_two_sided_p"]
        assert (Fraction(p["fraction"]) if p else None)==expected
    assert all(moment_bound(r)["minimum_number_of_instances_favoring_tpre"]==9
               for r in rounded_summaries(SUMMARY).values())
    return {"self_check":"passed","checks":"known sign patterns, absolute ties, zeros and both reported summary rows"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("bounds",help="Compute conditional bounds from the two reported Table O cost summaries")
    p=sub.add_parser("paired",help="Compute exact tests from actual, supplied instance-level costs")
    p.add_argument("csv_file",type=Path)
    sub.add_parser("self-check",help="Check the algorithm on isolated mathematical test cases")
    args=parser.parse_args()
    try:
        rows=rounded_summaries(SUMMARY)
        if args.command=="bounds":
            results={"status":"conditional_on_reported_means_and_sample_sds",
                     "rows":{scale:moment_bound(rows[scale]) for scale in SCALES},
                     "family_of_two_conservative_adjusted_p_upper":as_p(Fraction(1,128))}
        elif args.command=="paired":
            results=paired(args.csv_file,rows)
        else:
            results=self_check()
    except (ValueError,KeyError) as e:
        parser.exit(2,f"Input error: {e}\n")
    print(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
