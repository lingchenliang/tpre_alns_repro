
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from numpy._core.multiarray import scalar as numpy_scalar
from tpre_alns.alns import TPREALNS
from tpre_alns.entities import Solution
from tpre_alns.evaluation import InfeasiblePlanError, _simulate_planned_route, evaluate_solution, weighted_cvar
from tpre_alns.evaluator import TwinBranchRiskEvaluator
from tpre_alns.instance import generate_synthetic_instance
from tpre_alns.planning import certify_and_restore_solution, propagate_nominal_route
from tpre_alns.scenarios import generate_scenarios


def scenarios(instance, per_setting, seed):
    result = []
    for k, setting in enumerate(["high_occ_high_damage", "extreme"]):
        result.extend(generate_scenarios(instance, per_setting, setting=setting, seed=seed+k))
    return result


def counterfactual_score(model, instance, route, position, alternative, scoring_scenarios):
    # The full score sums route scores. All other routes are identical across
    # candidates at this stop; omitting their common additive constant preserves
    # all within-stop differences. The full production-scorer check below verifies this.
    replacement = list(route)
    replacement[position] = alternative
    plan = Solution(routes=[replacement])
    station_positions = [p for p, node in enumerate(replacement) if instance.is_station(node)]
    values = []
    for scenario in scoring_scenarios:
        cost, failure, vulnerability = model._predict_route_scenario(instance, plan, 0, scenario)
        values.append(cost + 100.0 * failure + 25.0 * sum(float(vulnerability[p]) for p in station_positions))
    return float(np.mean(values))


def candidates(instance, route, r, pos):
    used = {n for n in route if instance.is_station(n)}
    eligible = []
    for alt in instance.station_ids:
        if alt in used:
            continue
        replacement = list(route)
        replacement[pos] = alt
        if propagate_nominal_route(instance, replacement, r).feasible:
            eligible.append(alt)
    return eligible


def diagnostic_scores(model, ins, config, scoring):
    # Model inputs on a route do not use any other route. Use only routes with
    # station stops, preserving the reference station_diagnostics calculation.
    vulnerability, failure_share = {}, {}
    for r,route in enumerate(config.solution.routes):
        positions = [p for p,n in enumerate(route) if ins.is_station(n)]
        if not positions:
            continue
        single = Solution(routes=[list(route)])
        pred = np.array([model._predict_route_scenario(ins,single,0,s)[2] for s in scoring])
        stops = {t.position:t for t in config.route_plans[r].stops}
        for p in positions:
            interval = ins.time_to_interval(stops[p].physical_arrival)
            vulnerability[(r,p)] = float(np.mean(pred[:,p].astype(float)))
            failure_share[(r,p)] = float(np.mean([s.available_capacity[route[p]][interval]==0 for s in scoring]))
    highest = max(vulnerability,key=lambda k:(vulnerability[k],-k[0],-k[1]))
    return highest,vulnerability,failure_share


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # The reference checkpoint serializes two physical scales as np.float64.
    with torch.serialization.safe_globals([numpy_scalar, np.dtype, type(np.dtype("float64"))]):
        model = TwinBranchRiskEvaluator.load(args.checkpoint, device="cpu")
    records, controls, audits = [], [], []
    rank_check_done = False
    with gzip.open(out / "scenario_outcomes.csv.gz", "wt", newline="", encoding="utf8") as raw:
        sw = csv.writer(raw)
        sw.writerow(["instance","route","stop","primary","candidate","scenario","setting","fleet_scenario_cost","fleet_failed","assigned_backup_activated","local_repair_activated","failure_attributed_to_target"])
        for i in range(args.instances):
            ins = generate_synthetic_instance(25, 5, seed=7_100_000+i, name=f"backup_test_{i:02d}")
            scoring = scenarios(ins, 15, 8_100_000 + 100*i)
            reporting = scenarios(ins, 250, 9_100_000 + 100*i)
            try:
                solution = TPREALNS(ins, scoring, seed=10_100_000+i).initial_solution()
            except InfeasiblePlanError as e:
                audits.append({"instance":i,"instance_seed":7_100_000+i,"infeasible_initial_plan":str(e),
                               "eligible_stops":0,"eligible_candidates":0})
                print(i,"infeasible initial plan",flush=True)
                continue
            config = certify_and_restore_solution(ins, solution)
            assert config.feasible
            sol = config.solution
            groups = []
            for (r,pos), nearest in sol.backups.items():
                options = candidates(ins, sol.routes[r], r, pos)
                if len(options) >= 2:
                    assert nearest in options
                    groups.append((r,pos,options,nearest))
            audits.append({"instance":i,"instance_seed":7_100_000+i,"routes":len(sol.routes),
                           "planned_station_stops":len(sol.backups),"eligible_stops":len(groups),
                           "eligible_candidates":sum(len(g[2]) for g in groups),"default_plan":sol.to_dict()})
            if not groups:
                print(i,"no eligible stop",flush=True)
                continue
            native = evaluate_solution(ins, sol, reporting)
            default_costs, default_failed = [], []
            for r in range(len(sol.routes)):
                sims = [_simulate_planned_route(ins, sol, r, scenario, use_backups=True, rest_sync=True)
                        for scenario in reporting]
                default_costs.append(np.array([s.scenario_cost for s in sims]))
                default_failed.append(np.array([int(s.infeasible) for s in sims]))
            original_cost = np.sum(default_costs, axis=0)
            original_failures = np.sum(default_failed, axis=0)
            assert np.allclose(original_cost, native.scenario_costs, rtol=0, atol=1e-7)
            assert abs(np.mean(original_failures>0)*100 - native.infeasible_ratio)<1e-7
            controls.append({"instance":i,"max_cost_discrepancy":float(np.max(np.abs(original_cost-native.scenario_costs))),
                             "native_baseline_total":native.total_cost, "native_baseline_cvar":native.cvar_scenario_cost,
                             "native_baseline_failure_pct":native.infeasible_ratio})
            highest,vulnerability,share = diagnostic_scores(model,ins,config,scoring)
            checked_instance=False
            for r,pos,options,nearest in groups:
                primary = sol.routes[r][pos]
                scores = {alt:counterfactual_score(model,ins,sol.routes[r],pos,alt,scoring) for alt in options}
                if not checked_instance:
                    a,b = options[:2]
                    full_a=model.score_backup_candidate(ins,sol,(r,pos),a,scoring)
                    full_b=model.score_backup_candidate(ins,sol,(r,pos),b,scoring)
                    discrepancy=abs((full_a-full_b)-(scores[a]-scores[b]))
                    assert discrepancy<1e-4,discrepancy
                    controls[-1]["counterfactual_difference_check"]=discrepancy
                    rank_check_done = True
                    checked_instance = True
                for alt in options:
                    edited = sol.copy()
                    edited.backups[(r,pos)] = alt
                    assert edited.routes == sol.routes and edited.planned_rests == sol.planned_rests and edited.planned_charges == sol.planned_charges
                    assert {k:v for k,v in edited.backups.items() if k!=(r,pos)} == {k:v for k,v in sol.backups.items() if k!=(r,pos)}
                    costs, failures, assigned, repairs, terminal = [], [], [], [], []
                    for j,scenario in enumerate(reporting):
                        sim = _simulate_planned_route(ins,edited,r,scenario,use_backups=True,rest_sync=True)
                        cost = float(original_cost[j]-default_costs[r][j]+sim.scenario_cost)
                        failed = int(original_failures[j]-default_failed[r][j]+int(sim.infeasible)>0)
                        hits = [t for t in sim.trace if t.position==pos and t.planned_node==primary]
                        activate = int(any(t.action=="assigned_backup" and t.realized_node==alt for t in hits))
                        repair = int(any(t.action=="local_repair" for t in hits))
                        unresolved = int(sim.failure_trigger==(r,pos) and sim.infeasible)
                        costs.append(cost); failures.append(failed); assigned.append(activate)
                        repairs.append(repair); terminal.append(unresolved)
                        sw.writerow([i,r,pos,primary,alt,j,("high_occ_high_damage" if j<250 else "extreme"),
                                     format(cost,".15g"),failed,activate,repair,unresolved])
                    if alt == nearest:
                        assert np.allclose(costs,native.scenario_costs,rtol=0,atol=1e-7)
                    records.append({"instance":i,"route":r,"stop":pos,"primary":primary,"candidate":alt,"default":nearest,
                        "is_default":int(alt==nearest),"score":scores[alt],"score_minus_default":scores[alt]-scores[nearest],
                        "station_vulnerability":vulnerability[(r,pos)],"nominal_zero_capacity_share":share[(r,pos)],
                        "highest_vulnerability":int(highest==(r,pos)),"passes_trigger":int(highest==(r,pos) and share[(r,pos)]>0.50),
                        "planning_cost":native.planning_cost,"mean_total_cost":native.planning_cost+float(np.mean(costs)),
                        "cvar90":weighted_cvar(costs,alpha=0.90),"failure_pct":100*float(np.mean(failures)),
                        "assigned_n":sum(assigned),"local_repair_n":sum(repairs),"attributed_failure_n":sum(terminal),
                        "evaluation_scenarios":len(reporting)})
            print(i,len(groups),"eligible stops;",len(records),"candidates total",flush=True)
    assert rank_check_done and records
    for name,rows in [("candidates",records),("baseline_checks",controls)]:
        with (out / (name+".csv")).open("w",newline="",encoding="utf8") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader(); writer.writerows(rows)
    (out/"plan_audit.json").write_text(json.dumps(audits,indent=2),encoding="utf8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--instances",type=int,default=30)
    run(parser.parse_args())
