"""Rebuild paper figures and tables from bundled or newly simulated records."""
import argparse
from pathlib import Path
from wireless_prefill.model import PROJECT
from wireless_prefill.paper import generate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=PROJECT/'reference/runs.json')
    parser.add_argument('--timeline',type=Path)
    parser.add_argument('--output',type=Path,default=PROJECT/'outputs/paper')
    args=parser.parse_args()
    generate(args.results,args.output,args.timeline)


if __name__=='__main__':main()
