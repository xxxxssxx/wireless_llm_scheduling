"""Run the experiments behind the paper's figures and tables."""
import argparse
import os
from pathlib import Path

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(name,'1')

from wireless_prefill.experiments import PHASES, execute, load_policies, smoke_tasks, tasks
from wireless_prefill.model import PROJECT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('list','run','smoke','tune'))
    parser.add_argument('--suite',choices=('all',*PHASES),default='all')
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--policies',type=Path)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--load',type=float)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--logs',action='store_true',help='Write compressed request, batch and event logs')
    parser.add_argument('--audit',action='store_true',help='Reconstruct per-round and queue invariants')
    args=parser.parse_args()
    if args.workers<1 or (args.limit is not None and args.limit<1):parser.error('Workers and limit must be positive')
    if args.command=='tune':
        from wireless_prefill.tuning import tune
        tune(args.output or PROJECT/'outputs/tuning',args.workers)
        return
    if args.command=='smoke':
        execute(smoke_tasks(),args.output or PROJECT/'outputs/smoke',args.workers,2.,8.,args.logs,True)
        return
    selected=tasks(args.suite,load_policies(args.policies))
    if args.seed is not None:selected=[t for t in selected if t['seed']==args.seed]
    if args.load is not None:selected=[t for t in selected if t['rho']==args.load]
    if args.limit is not None:selected=selected[:args.limit]
    if not selected:parser.error('No runs match the supplied filters')
    if args.command=='list':
        for phase in PHASES:print(f'{phase}: {sum(t["phase"]==phase for t in selected)}')
        print(f'Total: {len(selected)}')
    else:
        execute(selected,args.output or PROJECT/'outputs/experiments',args.workers,logs=args.logs,audit=args.audit)


if __name__=='__main__':main()
