from collections import Counter, defaultdict
import csv
import itertools
import json
import math
from pathlib import Path
import sys
import numpy as np


def sign(x, tol=1e-6):
    return 0 if abs(x)<=tol else int(math.copysign(1.0,x))


def report(out):
    with (out/"candidates.csv").open(encoding="utf8",newline="") as stream:
        candidates=list(csv.DictReader(stream))
    groups=defaultdict(list)
    for row in candidates:
        groups[(int(row["instance"]),int(row["route"]),int(row["stop"]))].append(row)
    fields=["mean_total_cost","cvar90","failure_pct"]
    stops=[]
    for key,choices in groups.items():
        default=next(c for c in choices if int(c["is_default"]))
        minimum=min(float(c["score"]) for c in choices)
        selected=min([c for c in choices if abs(float(c["score"])-minimum)<1e-12],key=lambda c:int(c["candidate"]))
        row={"instance":key[0],"route":key[1],"stop":key[2],"candidate_count":len(choices),
             "default_candidate":int(default["candidate"]),"selected_candidate":int(selected["candidate"]),
             "assigned_n_selected":int(selected["assigned_n"]),"assigned_n_default":int(default["assigned_n"]),
             "changed":int(selected["candidate"]!=default["candidate"]),
             "zero_capacity_share":float(default["nominal_zero_capacity_share"]),
             "highest_vulnerability":int(default["highest_vulnerability"]),"passes_trigger":int(default["passes_trigger"])}
        for field in fields:
            counts=Counter()
            for a,b in itertools.combinations(choices,2):
                predicted=sign(float(a["score"])-float(b["score"]))
                realized=sign(float(a[field])-float(b[field]))
                counts["realized_tie" if realized==0 else "score_tie" if predicted==0 else
                       "concordant" if predicted==realized else "discordant"]+=1
            for label in ["concordant","discordant","realized_tie","score_tie"]:
                row[field+"_"+label]=counts[label]
            delta=float(selected[field])-float(default[field])
            row[field+"_selected_minus_default"]=delta
            row[field+"_selected_is_best"]=int(float(selected[field])-min(float(c[field]) for c in choices)<=1e-6)
        stops.append(row)
    with (out/"stop_comparisons.csv").open("w",newline="",encoding="utf8") as file:
        w=csv.DictWriter(file,fieldnames=list(stops[0]));w.writeheader();w.writerows(stops)
    audit=json.loads((out/"plan_audit.json").read_text(encoding="utf8"))
    idx=sorted({s["instance"] for s in stops})
    summary={"attempted_instances":len(audit),"infeasible_initial_plans":sum("infeasible_initial_plan" in r for r in audit),
        "planned_station_stops":sum(r.get("planned_station_stops",0) for r in audit),"represented_instances":len(idx),
        "eligible_stops":len(stops),"candidate_assignments":len(candidates),
        "candidate_scenario_rollouts":sum(int(r["evaluation_scenarios"]) for r in candidates),
        "assigned_activations":sum(int(r["assigned_n"]) for r in candidates),
        "candidates_ever_activated":sum(int(r["assigned_n"])>0 for r in candidates),
        "selected_different_from_default":sum(r["changed"] for r in stops),
        "nominal_failure_share_over_half":sum(r["zero_capacity_share"]>0.5 for r in stops),
        "highest_vulnerability":sum(r["highest_vulnerability"] for r in stops),
        "both_trigger_criteria":sum(r["passes_trigger"] for r in stops)}
    for field in fields:
        name=field+"_selected_minus_default"
        totals={k:sum(s[field+"_"+k] for s in stops) for k in ["concordant","discordant","realized_tie","score_tie"]}
        totals.update({"selected_better_than_default":sum(sign(s[name])<0 for s in stops),
            "selected_same_as_default":sum(sign(s[name])==0 for s in stops),
            "selected_worse_than_default":sum(sign(s[name])>0 for s in stops),
            "selected_at_min_including_ties":sum(s[field+"_selected_is_best"] for s in stops),
            "mean_selected_minus_default_over_instances":float(np.mean([np.mean([s[name] for s in stops if s["instance"]==i]) for i in idx])),
            "mean_selected_minus_default_over_stops":float(np.mean([s[name] for s in stops]))})
        summary[field]=totals
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    report(Path(sys.argv[1]))
