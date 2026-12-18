"""Command-line access to the experiments and their analysis."""
import argparse
import json
import os
from pathlib import Path
import sys
from .model import BACKEND_MODULES

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ['online_retail', 'dominicks', 'historicas', 'food_demand', 'uci_weekly']


def catalog():
    return json.loads((ROOT/'configs/catalog.json').read_text())


def check():
    from .datasets import load_cohort
    from .configuration import load_model_config
    errors=[]
    for backend in BACKEND_MODULES:
        try:
            load_model_config(ROOT, backend)
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
    if {d['id'] for d in catalog()['datasets']} != set(DATASETS):
        errors.append('Dataset catalogue and CLI identifiers disagree')
    for name in DATASETS:
        try:
            load_cohort(ROOT,name)
        except (ValueError,OSError) as exc:
            errors.append(str(exc))
    return errors


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    for name in ['list','status','check']:
        sub.add_parser(name)
    prepare=sub.add_parser('prepare',help='Download pinned raw files and construct a validated cohort')
    prepare.add_argument('dataset',choices=DATASETS)
    run=sub.add_parser('run',help='Run/resume the unified native-frequency experiment')
    run.add_argument('dataset',choices=DATASETS)
    run.add_argument('--output',type=Path)
    run.add_argument('--model',choices=list(BACKEND_MODULES),default='chronos2')
    run.add_argument('--phase',choices=['validation','test'],required=True,help='validation: K and strategies, no test forecast; test: needs the frozen global strategy')
    run.add_argument('--selection',type=Path,help='Default: strategy_selection.json of the batch holding <model>/<dataset>')
    select=sub.add_parser('select-strategy',help='Freeze one global strategy from the validated studies of a batch')
    select.add_argument('batch',type=Path)
    select.add_argument('--models',nargs='+',choices=list(BACKEND_MODULES),default=list(BACKEND_MODULES))
    select.add_argument('--datasets',nargs='+',choices=DATASETS,default=DATASETS)
    smoke=sub.add_parser('smoke',help='Verify joint inference and task isolation on a real cluster')
    smoke.add_argument('dataset',choices=DATASETS,nargs='?',default='historicas')
    smoke.add_argument('--model',choices=list(BACKEND_MODULES),default='chronos2')
    smoke.add_argument('--output',type=Path)
    from .workflow import add_arguments
    add_arguments(sub.add_parser('run-all',help='Validate and execute the complete multi-model study'))
    criteria=sub.add_parser('criteria',help='Grouping-criterion extension of a completed study')
    criteria.add_argument('dataset',choices=DATASETS)
    criteria.add_argument('--model',choices=list(BACKEND_MODULES),required=True)
    criteria.add_argument('--reference',type=Path,required=True,help='Completed study directory for this dataset and model')
    criteria.add_argument('--output',type=Path,required=True)
    collect=sub.add_parser('criteria-collect',help='Concatenate completed criteria studies into batch_summary.csv')
    collect.add_argument('batch',type=Path)
    report=sub.add_parser('report',help='Descriptive report of the completed batches: methods, backbones, strategies, grouping')
    report.add_argument('--main',type=Path,default=Path('results/runs/v10/main'))
    report.add_argument('--criteria',type=Path,default=Path('results/runs/v10/criteria'))
    report.add_argument('--output',type=Path,default=Path('results/analysis'))
    context_size=sub.add_parser('context-size-test',help='Evaluate the frozen v10 K grid on test origins')
    context_size.add_argument('--main',type=Path,default=Path('results/runs/v10/main'))
    context_size.add_argument('--output',type=Path,default=Path('results/runs/v10_context_size_test'))
    execution=context_size.add_mutually_exclusive_group()
    execution.add_argument('--dry-run',action='store_true',help='Count additional forecasts without using the GPU')
    execution.add_argument('--worker',choices=list(BACKEND_MODULES),help=argparse.SUPPRESS)
    args=parser.parse_args()
    os.chdir(ROOT)
    if args.action=='run-all':
        from .workflow import execute
        return execute(args, ROOT)
    elif args.action=='criteria':
        import fcntl
        from .grouping_criteria import CriteriaStudy as Extension
        study=Extension(args.dataset,args.reference,args.output,backend=args.model)
        with (study.root/'.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                study.run()
            except BaseException:
                import traceback
                study.status('failed',traceback=traceback.format_exc())
                raise
    elif args.action=='criteria-collect':
        from .grouping_criteria import collect
        table=collect(args.batch)
        print(f'Collected {len(table)} rows from {table.groupby(["dataset","backend"]).ngroups} studies: {args.batch}/batch_summary.csv')
    elif args.action=='report':
        from .report import run_report
        print(f'Report written to {run_report(ROOT,args.main,args.criteria,args.output)}')
    elif args.action=='context-size-test':
        from .context_size_test import run_context_size_test
        run_context_size_test(args.main,args.output,dry_run=args.dry_run,worker=args.worker)
    elif args.action=='prepare':
        from .cohorts import prepare_cohort
        m=prepare_cohort(ROOT,args.dataset)
        print(f"Prepared {args.dataset}: {m['cohort_skus']} products, validation {m['cutoffs']['validation']}, test {m['cutoffs']['test']}.")
    elif args.action=='list':
        for d in catalog()['datasets']:
            print(f'{d["id"]} — {d["title"]}: {d["frequency"]}, {d["cohort_skus"]} evaluated products')
    elif args.action=='status':
        for path in sorted((ROOT/'results/runs').rglob('status.json')):
            print(f'{path.parent.relative_to(ROOT)}: {json.loads(path.read_text())["state"]}')
    elif args.action=='check':
        errors=check()
        if errors:
            print('\n'.join(errors),file=sys.stderr)
            return 1
        print(f'Verified: {len(DATASETS)} processed datasets, {len(BACKEND_MODULES)} model configurations.')
    elif args.action=='smoke':
        from .smoke import run_smoke
        run_smoke(args.dataset,args.model,args.output)
    elif args.action=='select-strategy':
        from .experiment import select_global_strategy
        print('Global strategy:',select_global_strategy(args.batch,[(m,d) for m in args.models for d in args.datasets]))
    elif args.action=='run':
        import fcntl
        from .controlled_study import Study
        study=Study(args.dataset,args.output,backend=args.model)
        with (study.root/'.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                study.run(args.phase,args.selection)
            except BaseException:
                import traceback
                study.status('failed',traceback=traceback.format_exc())
                raise
    return 0
