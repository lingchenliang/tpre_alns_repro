
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
from tpre_alns.features import PhysicalScales, build_route_scenario_sample
from tpre_alns.instance import generate_synthetic_instance
from tpre_alns.planning import propagate_nominal_route
from tpre_alns.scenarios import generate_scenarios


def make_routes(ins, rng, n):
    """Generate distinct nominally feasible route sequences containing station visits."""
    routes=[]
    customers=np.asarray(ins.customer_ids)
    for attempt in range(20000):
        if len(routes)==n:
            break
        first,second=sorted(map(int,rng.choice(customers,2,replace=False)),
                            key=lambda j:ins.customers_by_id[j].tw_start)
        sta=int(rng.choice(ins.station_ids))
        route=[0,first,sta,second,ins.terminal_id]
        if not propagate_nominal_route(ins,route,0).feasible:
            continue
        desired_length=int(rng.integers(5,16))
        for cust in rng.permutation(customers):
            cust=int(cust)
            if cust in route or len(route)>=desired_length:
                continue
            for p in rng.permutation(np.arange(1,len(route))):
                trial=route[:p]+[cust]+route[p:]
                if propagate_nominal_route(ins,trial,0).feasible:
                    route=trial
                    break
        if len(routes)%2:
            for s in rng.permutation(ins.station_ids):
                if int(s) in route:
                    continue
                for p in rng.permutation(np.arange(1,len(route))):
                    trial=route[:p]+[int(s)]+route[p:]
                    if propagate_nominal_route(ins,trial,0).feasible:
                        route=trial
                        break
                if int(s) in route:
                    break
        if route not in routes:
            routes.append(route)
    if len(routes)!=n:
        raise RuntimeError(f"Insufficient unique routes for {ins.name}")
    return routes


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    scales=PhysicalScales(dmax=100*np.sqrt(2),tmax=100*np.sqrt(2)/0.65,lmax_route=22)
    start=time.perf_counter()
    per_base=[]
    route_seconds=0.0
    input_seconds=0.0
    label_seconds=0.0
    all_samples=[]
    for i in range(60):
        before=time.perf_counter()
        size,stations=[(25,5),(50,8),(100,12)][i%3]
        ins=generate_synthetic_instance(size,stations,seed=20000000+i,name=f"timing_{i:02}")
        scenarios=[]
        for s,setting in enumerate(["low_occ_low_damage","high_occ_high_damage","extreme"]):
            scenarios.extend(generate_scenarios(ins,16 if s==i%3 else 17,setting=setting,seed=21000000+100*i+s))
        input_seconds+=time.perf_counter()-before
        before=time.perf_counter()
        n=6 if i%3==(i//3)%3 else 7
        routes=make_routes(ins,np.random.default_rng(22000000+i),n)
        route_seconds+=time.perf_counter()-before
        before=time.perf_counter()
        samples=[build_route_scenario_sample(ins,route,sc,physical_scales=scales,base_instance_id=ins.name)
                 for route in routes for sc in scenarios]
        label_seconds+=time.perf_counter()-before
        all_samples.extend(samples)
        per_base.append(dict(instance=ins.name,customers=size,stations=stations,routes=routes,
                             lengths=[len(r) for r in routes],
                             station_counts=[sum(ins.is_station(x) for x in r) for r in routes],
                             samples=len(samples)))
        print(i,n,len(samples),round(time.perf_counter()-start,2),flush=True)
    total=time.perf_counter()-start
    assert len(all_samples)==20000 and sum(len(r["routes"]) for r in per_base)==400
    digest=hashlib.sha256()
    for sample in all_samples:
        for arr in [sample.nominal_features,sample.perturbed_features,sample.station_mask,
                    sample.station_vulnerability,np.array([sample.cost_increment,sample.infeasible,sample.realized_cost])]:
            digest.update(np.ascontiguousarray(arr).tobytes())
    result=dict(method="new independent equal-count reference workload",python=sys.version,
                numpy=np.__version__,platform=platform.platform(),cpu=platform.processor(),
                threads={key:os.environ.get(key) for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]},
                base_instances=60,unique_routes=400,samples=len(all_samples),
                realized_route_length_mean=float(np.mean([n for r in per_base for n in r["lengths"]])),
                realized_station_count_mean=float(np.mean([n for r in per_base for n in r["station_counts"]])),
                realized_failed_samples=sum(s.infeasible for s in all_samples),
                measured_seconds=dict(input_generation=input_seconds,feasible_route_construction=route_seconds,
                                      feature_and_label_construction=label_seconds,total_preparation=total),
                features_and_labels_sha256=digest.hexdigest(),per_base=per_base)
    (out/"dataset_timing.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print({k:v for k,v in result.items() if k!="per_base"},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args().out)
