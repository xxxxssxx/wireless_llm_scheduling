"""Check published values, anonymity, portability and simulation reproducibility."""
import argparse
import ast
import hashlib
import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from wireless_prefill.analysis import audit_result, summarize_result
from wireless_prefill.channel import analytic_channel, make_workload
from wireless_prefill.experiments import assets, scenario, simulate, smoke_tasks, tasks
from wireless_prefill.model import PROJECT
from wireless_prefill.paper import select, summarize_runs


def identity(row):
    return tuple(row[k] for k in ('phase','case','rho','method','map_name','rms_db','error_seed','seed'))


def source_checks():
    forbidden=[re.compile(r'[A-Za-z]:[\\/]'),re.compile(r'/(?:home|Users|mnt)/'),
               re.compile(r'\bGPU-[0-9a-fA-F]{8}-'),
               re.compile(r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b')]
    extensions={'.py','.json','.csv','.md','.txt','.toml','.yml','.yaml'}
    for path in PROJECT.rglob('*'):
        if any(part in ('outputs','results','__pycache__','.git','.venv') for part in path.relative_to(PROJECT).parts):continue
        if path.is_file() and path.suffix in extensions:
            text=path.read_text(encoding='utf-8')
            if path.suffix=='.py':ast.parse(text,filename=str(path))
            for pattern in forbidden:
                assert not pattern.search(text), f'Local identifier in {path.relative_to(PROJECT)}'
    print('Source syntax and local-identifier scan passed.')


def reference_checks():
    rows=json.loads((PROJECT/'reference/runs.json').read_text(encoding='utf-8'))
    assert Counter(r['phase'] for r in rows)=={'motivation':40,'main':250,'ablation':20,'transfer':60,'ckm':60}
    assert {identity(r) for r in rows}=={identity(r) for r in tasks()}
    stats=summarize_runs(rows)
    expected={'fifo_reserved_rule':[51.29,36.47,31.07,24.68],
              'fifo_ready_rule':[64.95,51.28,44.91,37.73],
              'rr_rule':[86.33,78.99,73.78,67.69],
              'live_edf_rule':[90.86,85.31,80.71,74.68],
              'joint_rule':[95.40,93.90,93.00,90.83]}
    for method,values in expected.items():
        for rho,value in zip((.65,.70,.72,.75),values):
            assert round(100*select(stats,'main',method,rho=rho)['slo_ratio']['mean'],2)==value
    for case,service,queue,q95 in [('homogeneous',49.03,1.46,4.),('spatial_iid',48.72,3.16,13.5),
                                   ('cluster2',48.72,9.16,39.4),('cluster8',48.72,32.14,124.8)]:
        row=select(stats,'motivation','fixed_power_timeout',case,.75)
        assert round(1000*row['cohort_required_service_mean_s']['mean'],2)==service
        assert round(row['cloud_queue_mean']['mean'],2)==queue
        assert round(row['cloud_queue_p95']['mean'],1)==q95
    assert round(100*select(stats,'ablation','joint_blind_rule')['slo_ratio']['mean'],2)==81.26
    transfer_values={'shadow_a':[77.63,81.08,93.84], 'shadow_b':[86.54,88.03,95.48],
                     'blockage12':[99.38,99.21,99.41], 'blockage24':[0.,54.21,65.53]}
    for name,values in transfer_values.items():
        for method,value in zip(('rr_rule','live_edf_rule','joint_rule'),values):
            assert round(100*select(stats,'transfer',method,map_name=name)['slo_ratio']['mean'],2)==value
    assert round(100*select(stats,'ckm','joint_rule',rms_db=6)['slo_ratio']['mean'],2)==89.93
    params=scenario(.75);a=assets()
    assert math.isclose(params.reference_capacity,params.n_gpu*max(b/a.tau[b] for b in a.tau),rel_tol=1e-12)
    theory=analytic_channel(params,a)
    assert math.isclose(theory['mean_service_s'],.0490375605,rel_tol=1e-8)
    cohort=[]
    for case in ('spatial_iid','cluster2','cluster8'):
        requests,draw,marks=make_workload(scenario(.75,2.,8.),900,a,case)
        cohort.append(([r.t_arr for r in requests],sorted((r['mark_id'],r['mu'],r['required_rounds']) for r in marks)))
    assert cohort[0]==cohort[1]==cohort[2]
    print('430 reference records, all Table IV/V/VI values and matched workloads verified.')
    return rows


def simulation_checks(full=False):
    references={identity(r):r for r in json.loads((PROJECT/'reference/runs.json').read_text(encoding='utf-8'))}
    candidates=smoke_tasks()
    if full:
        candidates=[t for t in candidates if
                    (t['phase']=='motivation' and t['case'] in ('spatial_iid','cluster2')) or
                    (t['phase']=='main' and t['method'] in ('joint_rule','live_edf_rule')) or
                    t['phase']=='ablation' or
                    (t['phase']=='transfer' and t['map_name']=='blockage24') or
                    (t['phase']=='ckm' and t['rms_db']==6)]
    for task in candidates:
        result,marks,a,draw=simulate(task,60. if full else 2.,300. if full else 8.)
        audit_result(result,marks,draw)
        values=summarize_result(result,marks,a)
        if full:
            ref=references[identity(task)]
            for key in ('slo_ratio','utility','n_arrivals','n_served','ul_energy_mean_j',
                        'pf_energy_mean_j','ttft_p99_s','cloud_queue_mean','cloud_queue_p95'):
                assert math.isclose(values[key],ref[key],rel_tol=1e-10,abs_tol=1e-9), (identity(task),key,values[key],ref[key])
        print(f'Passed {task["phase"]}: {task["method"]}, {task["case"]}, {task["map_name"]}, error {task["rms_db"]}',flush=True)
    print(f'{len(candidates)} '+('full-duration archived-run comparisons' if full else 'short simulation invariant checks')+' passed.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--full',action='store_true',help='Compare seven full-duration simulations with the archived records')
    args=parser.parse_args()
    source_checks();reference_checks()
    if args.smoke or args.full:simulation_checks(args.full)


if __name__=='__main__':main()
