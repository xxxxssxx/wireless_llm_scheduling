"""Published workloads with fixed, independently selected policy settings."""
import csv
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .analysis import audit_result, summarize_result, timeline
from .channel import SyntheticAssets, make_workload
from .control import ControlSpec, ObservedRule, RuleController, TimeoutPolicy
from .interleaved_harq import InterleavedSimulator
from .io import clean, write_json, write_logs
from .model import PROJECT, PolicySpec, Scenario
from .simulator import Simulator

MAIN_METHODS = ('fifo_reserved_rule', 'fifo_ready_rule', 'rr_rule', 'live_edf_rule', 'joint_rule')
DISCIPLINES = {'fifo_ready_rule':'fifo_ready', 'rr_rule':'round_robin',
               'live_edf_rule':'live_edf', 'joint_rule':'joint', 'joint_blind_rule':'joint_blind'}
PHASES = ('motivation', 'main', 'ablation', 'transfer', 'ckm')


@dataclass(frozen=True)
class SearchSpec:
    name: str
    q: float = .9
    batch: int = 8
    wait_s: float = .1
    guard: bool = True


def load_policies(path=None):
    return json.loads(Path(path or PROJECT/'configs/policies.json').read_text(encoding='utf-8'))


@lru_cache(maxsize=8)
def assets(name='base'):
    return SyntheticAssets(PROJECT/'data/scenes'/name)


@lru_cache(maxsize=16)
def estimated_map(name, rms_db, seed):
    a = assets(name)
    valid = a.maps['valid']
    error = gaussian_filter(np.random.default_rng(seed).standard_normal(valid.shape), sigma=6., mode='reflect')
    error = (error-error[valid].mean())/error[valid].std()*rms_db
    return 10**((a.maps['gain_db']+error)/10)


def scenario(rho, warmup=60., measure=300.):
    params = json.loads((PROJECT/'configs/system.json').read_text(encoding='utf-8'))
    return Scenario(**{**params, 'rho':rho, 'warmup_s':warmup, 'measure_s':measure})


def tasks(suite='all', policies=None):
    policies = policies or load_policies()
    result = []
    def add(phase, method, rho, case, seed, map_name='base', rms_db=0., error_seed=0):
        result.append(dict(phase=phase, method=method, rho=rho, case=case, seed=seed,
                           map_name=map_name, rms_db=rms_db, error_seed=error_seed,
                           policy=policies[method]))
    for case, seed in itertools.product(('homogeneous','spatial_iid','cluster2','cluster8'), range(900,910)):
        add('motivation','fixed_power_timeout',.75,case,seed)
    conditions = [('cluster2',rho) for rho in (.65,.70,.72,.75)]+[('cluster8',.65)]
    for method,(case,rho),seed in itertools.product(MAIN_METHODS,conditions,range(4100,4110)):
        add('main',method,rho,case,seed)
    for rho,seed in itertools.product((.70,.72),range(4100,4110)):
        add('ablation','joint_blind_rule',rho,'cluster2',seed)
    for name,method,seed in itertools.product(('shadow_a','shadow_b','blockage12','blockage24'),
                                             ('rr_rule','live_edf_rule','joint_rule'),range(4300,4305)):
        add('transfer',method,.72,'cluster2',seed,name)
    for rms,error_seed,method,seed in itertools.product((3.,6.),(4400,4401),
                                                       ('rr_rule','live_edf_rule','joint_rule'),range(4300,4305)):
        add('ckm',method,.72,'cluster2',seed,'base',rms,error_seed)
    return [t for t in result if suite=='all' or t['phase']==suite]


def task_id(task):
    payload = json.dumps(task, sort_keys=True, separators=(',',':'))
    return task['phase']+'_'+hashlib.sha256(payload.encode()).hexdigest()[:16]


@lru_cache(maxsize=1)
def implementation_hash():
    digest = hashlib.sha256()
    for path in sorted((PROJECT/'wireless_prefill').glob('*.py')):
        digest.update(path.name.encode()); digest.update(path.read_bytes())
    for path in sorted((PROJECT/'data').rglob('*')):
        if path.is_file():
            digest.update(path.relative_to(PROJECT).as_posix().encode()); digest.update(path.read_bytes())
    digest.update((PROJECT/'configs/system.json').read_bytes())
    return digest.hexdigest()


def simulate(task, warmup=60., measure=300.):
    a = assets(task['map_name'])
    s = scenario(task['rho'], warmup, measure)
    requests, draw, marks = make_workload(s, task['seed'], a, task['case'])
    if task['method']=='fixed_power_timeout':
        spec = PolicySpec(**task['policy'])
        policy = TimeoutPolicy(s,spec,a)
        cls, kwargs = Simulator, {}
    else:
        spec = SearchSpec(**task['policy'])
        gain = estimated_map(task['map_name'],task['rms_db'],task['error_seed']) if task['rms_db'] else None
        policy = ObservedRule(s,spec,a,gain)
        if task['method']=='fifo_reserved_rule':
            cls, kwargs = Simulator, {}
        else:
            cls, kwargs = InterleavedSimulator, dict(discipline=DISCIPLINES[task['method']],mean_gain=gain)
    result = cls(s,spec,task['seed'],a,requests=requests,gain_draw=draw,policy=policy,record=True,**kwargs).run()
    return result, marks, a, draw


def run_one(job):
    task, output, warmup, measure, logs, audit = job
    directory = Path(output)/'runs'/task_id(task)
    signature = dict(task=task,warmup_s=warmup,measure_s=measure,
                     implementation=implementation_hash(),logs=logs,audit=audit)
    complete = directory/'complete.json'
    if complete.exists() and json.loads(complete.read_text(encoding='utf-8'))==signature:
        return json.loads((directory/'metrics.json').read_text(encoding='utf-8'))
    result, marks, a, draw = simulate(task,warmup,measure)
    row = {**summarize_result(result,marks,a),**task,'warmup_s':warmup,'measure_s':measure}
    directory.mkdir(parents=True,exist_ok=True)
    if audit:
        write_json(directory/'audit.json',audit_result(result,marks,draw))
    if logs:
        write_logs(directory,result,marks)
    if task['phase']=='motivation' and task['seed']==900 and task['case'] in ('spatial_iid','cluster2'):
        trace = [dict(case=task['case'],seed=task['seed'],rho=task['rho'],**r) for r in timeline(result)]
        write_json(directory/'timeline.json',trace)
    write_json(directory/'metrics.json',row)
    write_json(directory/'complete.json',signature)
    return clean(row)


def execute(selected, output, workers=1, warmup=60., measure=300., logs=False, audit=False):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    jobs = [(task,str(output),warmup,measure,logs,audit) for task in selected]
    rows = []
    if workers==1:
        iterator = map(run_one,jobs)
        for i,row in enumerate(iterator,1):
            rows.append(row)
            if i%10==0 or i==len(jobs): print(f'{i}/{len(jobs)} runs complete',flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i,row in enumerate(pool.map(run_one,jobs),1):
                rows.append(row)
                if i%10==0 or i==len(jobs): print(f'{i}/{len(jobs)} runs complete',flush=True)
    # Include earlier completed suites with the same duration and implementation.
    combined=[];trace=[]
    for directory in sorted((output/'runs').glob('*')):
        if not (directory/'complete.json').exists(): continue
        sig=json.loads((directory/'complete.json').read_text(encoding='utf-8'))
        if sig['implementation']!=implementation_hash() or sig['warmup_s']!=warmup or sig['measure_s']!=measure:continue
        combined.append(json.loads((directory/'metrics.json').read_text(encoding='utf-8')))
        if (directory/'timeline.json').exists():trace.extend(json.loads((directory/'timeline.json').read_text(encoding='utf-8')))
    write_json(output/'runs.json',combined)
    if trace:
        with (output/'timeline_seed900.csv').open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(trace[0]));writer.writeheader();writer.writerows(trace)
    return rows


def smoke_tasks():
    selected=[]
    for task in tasks():
        if task['phase']=='motivation' and task['seed']==900:selected.append(task)
        elif task['phase']=='main' and task['rho']==.72 and task['seed']==4100:selected.append(task)
        elif task['phase']=='ablation' and task['rho']==.72 and task['seed']==4100:selected.append(task)
        elif task['phase']=='transfer' and task['method']=='joint_rule' and task['seed']==4300:selected.append(task)
        elif task['phase']=='ckm' and task['method']=='joint_rule' and task['seed']==4300 and task['error_seed']==4400:selected.append(task)
    return selected
