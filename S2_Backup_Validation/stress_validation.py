import argparse
import csv
import gzip
import itertools
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from numpy._core.multiarray import scalar
from tpre_alns.alns import TPREALNS
from tpre_alns.entities import Solution
from tpre_alns.evaluation import evaluate_solution
from tpre_alns.evaluator import TwinBranchRiskEvaluator
from tpre_alns.instance import generate_synthetic_instance
from tpre_alns.planning import PlanningResult, certify_and_restore_solution
from tpre_alns.scenarios import UNCERTAINTY_SETTINGS, generate_scenarios
from validate_backups import diagnostic_scores


def sign(x):
    return 0 if abs(x) <= 1e-6 else (1 if x>0 else -1)


def main(args):
    torch.set_num_threads(1)
    source=Path(args.primary)
    summary=json.loads((source/'summary.json').read_text())
    if summary['both_trigger_criteria'] >= 5:
        print('Primary coverage sufficient; prespecified stopping rule applies.')
        return
    settings=dict(UNCERTAINTY_SETTINGS['extreme'], occupation_probability=.95)
    with torch.serialization.safe_globals([scalar,np.dtype,type(np.dtype('float64'))]):
        model=TwinBranchRiskEvaluator.load(args.checkpoint,device='cpu')
    out=Path(args.out)
    out.mkdir(exist_ok=True,parents=True)
    plans=json.loads((source/'plan_audit.json').read_text())
    assert len(plans)==30
    observed=[]
    positions=[]
    raw=[]
    for row in plans:
        i=row['instance']
        if 'default_plan' not in row or row['planned_station_stops']==0: continue
        ins=generate_synthetic_instance(25,5,seed=row['instance_seed'],name=f'backup_test_{i:02d}')
        old=Solution.from_dict(row['default_plan'])
        planning=certify_and_restore_solution(ins,old)
        assert planning.feasible and old.backups==planning.solution.backups
        score_seed=11_100_000+100*i
        test_seed=12_100_000+100*i
        scoring=generate_scenarios(ins,30,setting='stress095',seed=score_seed,custom_setting=settings)
        highest,vulnerability,shares=diagnostic_scores(model,ins,planning,scoring)
        r,p=highest
        share=shares[highest]
        audit={'instance':i,'route':r,'stop':p,'primary':old.routes[r][p],'zero_capacity_share':share,'options':0}
        positions.append(audit)
        if share <= .5: continue
        # Evaluate the same candidate set and repaired solutions as targeted_repair.
        feasible=[]
        for alt in ins.station_ids:
            if alt in old.routes[r]: continue
            fixed=old.copy()
            fixed.routes[r][p]=alt
            fixed.backups={}
            fixed.planned_charges={}
            fixed.planned_rests={}
            if certify_and_restore_solution(ins,fixed).feasible:
                feasible.append(alt)
        audit['options']=len(feasible)
        if len(feasible)<2: continue
        # Reuse the actual public targeted-repair algorithm; cache its own scores
        # so all alternatives can be compared without re-evaluating them.
        scores={}
        class RecordScores:
            def station_diagnostics(self, instance, plan, scenarios):
                # Station-level route diagnostics are additive; calculated above.
                return vulnerability,shares
            def score_backup_candidate(self, instance, plan, key, alternative, scenarios):
                assert key==highest
                score=model.score_backup_candidate(instance,plan,key,alternative,scenarios)
                scores[alternative]=score
                return score
        runner=TPREALNS(ins,scoring,risk_evaluator=RecordScores())
        selected, selected_score=runner.targeted_repair(old)
        assert set(feasible)==set(scores)
        chosen=selected.backups[highest]
        assert chosen==min(scores,key=lambda j:(scores[j],j)) and scores[chosen]==selected_score
        reporting=generate_scenarios(ins,500,setting='stress095',seed=test_seed,custom_setting=settings)
        baseline=evaluate_solution(ins,old,reporting,planning=planning)
        for alt in feasible:
            plan=old.copy()
            plan.backups[highest]=alt
            metric=evaluate_solution(ins,plan,reporting,planning=PlanningResult(plan,True,planning.route_plans))
            observed.append(dict(audit,candidate=alt,default=old.backups[highest],chosen=chosen,
                score=scores[alt],mean_total_cost=metric.total_cost,cvar90=metric.cvar_scenario_cost,
                failure_pct=metric.infeasible_ratio,planning_cost=metric.planning_cost,
                baseline_mean_total_cost=baseline.total_cost,baseline_cvar90=baseline.cvar_scenario_cost,
                baseline_failure_pct=baseline.infeasible_ratio))
            raw.extend((i,r,p,alt,j,loss) for j,loss in enumerate(metric.scenario_costs))
        print('Stress instance',i,'candidate count',len(feasible),flush=True)
    for name,records in [('stress_audit',positions),('stress_candidates',observed)]:
        if records:
            with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    with gzip.open(out/'stress_losses.csv.gz','wt',encoding='utf8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['instance','route','stop','candidate','scenario','fleet_scenario_cost']);writer.writerows(raw)
    n=sum(x['options']>=2 for x in positions)
    report=dict(instances_screened=len(plans),instances_with_stations=len(positions),triggered_with_2plus_options=n,
        candidates=len(observed),scoring_scenarios=30,test_scenarios=500,settings=settings,
        chosen_differs_from_default=sum(c['candidate']==c['chosen'] and c['chosen']!=c['default'] for c in observed))
    for field in ['mean_total_cost','cvar90','failure_pct']:
        count=Counter()
        delta=[]
        for _,block in itertools.groupby(observed,key=lambda a:a['instance']):
            rows=list(block)
            selected=next(a for a in rows if a['candidate']==a['chosen'])
            delta.append(selected[field]-selected['baseline_'+field])
            for a,b in itertools.combinations(rows,2):
                pred,real=sign(a['score']-b['score']),sign(a[field]-b[field])
                count['realized_tie' if not real else 'pred_tie' if not pred else 'concordant' if pred==real else 'discordant']+=1
        report[field]=dict(count,selected_minus_default_mean=mean(delta) if delta else None)
    (out/'stress_summary.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('primary','checkpoint','out'): p.add_argument('--'+key,required=True)
    main(p.parse_args())
