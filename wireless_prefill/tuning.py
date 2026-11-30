"""The paper's parameter grid and independent validation selection."""
import itertools
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .experiments import MAIN_METHODS, SearchSpec, execute, load_policies
from .io import write_json
from .model import PROJECT


def tune(output, workers=1):
    output=Path(output)
    design=json.loads((PROJECT/'configs/tuning.json').read_text(encoding='utf-8'))
    grid=design['grid']
    def task(spec,rho,seed):
        return dict(phase='tuning',method=spec.name,rho=rho,case='cluster2',seed=seed,
                    map_name='base',rms_db=0.,error_seed=0,policy=asdict(spec))
    specs=[SearchSpec(name,q,b,w/1000,guard)
           for name,q,b,guard in itertools.product(MAIN_METHODS,grid['q'],grid['batch'],grid['guard'])
           for w in ([0] if b==1 else grid['wait_ms'])]
    rows=execute([task(p,.70,design['grid_seed']) for p in specs],output/'grid',workers,
                 design['grid_warmup_s'],design['grid_measure_s'])
    survivors={}
    for name in MAIN_METHODS:
        group=[r for r in rows if r['method']==name]
        choices={SearchSpec(name)}
        for objective in ('slo_ratio','utility'):
            choices.update(SearchSpec(**r['policy']) for r in sorted(group,key=lambda r:r[objective],reverse=True)[:4])
        survivors[name]=sorted(choices,key=lambda p:(p.q,p.batch,p.wait_s,p.guard))
    write_json(output/'survivors.json',{n:[asdict(p) for p in ps] for n,ps in survivors.items()})
    validation=[task(p,rho,seed) for rho,seed in itertools.product(design['validation_loads'],design['validation_seeds'])
                for ps in survivors.values() for p in ps]
    rows=execute(validation,output/'validation',workers,
                 design['validation_warmup_s'],design['validation_measure_s'])
    selections={}
    policies=load_policies()
    for name,candidates in survivors.items():
        scores=[]
        for candidate in candidates:
            group=[r for r in rows if r['policy']==asdict(candidate)]
            scores.append(dict(policy=asdict(candidate),
                               slo_ratio=float(np.mean([r['slo_ratio'] for r in group])),
                               utility=float(np.mean([r['utility'] for r in group]))))
        selections[name]=max(scores,key=lambda r:r['slo_ratio'])
        policies[name]=selections[name]['policy']
    policies['joint_blind_rule']={**policies['joint_rule'],'name':'joint_blind_rule'}
    write_json(output/'selection.json',selections)
    write_json(output/'policies.json',policies)
    print(f'Selected policies written to {output / "policies.json"}',flush=True)
