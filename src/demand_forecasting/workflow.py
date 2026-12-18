"""Sequential, resumable orchestration of the complete frozen-model study."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import time

from .io import atomic_json, sha
from .model import BACKEND_MODULES

ENVIRONMENTS = {'chronos2': '.venv-chronos', 'timesfm3': '.venv-chronos',
                'toto313m': '.venv-toto', 'moirai11': '.venv-moirai'}
DEFAULT_DATASETS = ['historicas', 'dominicks', 'online_retail', 'food_demand', 'uci_weekly']
EXPERIMENT = ('validation', 'selection', 'study')
PREPARED = tuple(DEFAULT_DATASETS)
PROBE = '''import importlib.util, json, sys, torch
from demand_forecasting.configuration import load_model_config
from pathlib import Path
model=sys.argv[1]
package={'chronos2':'chronos','timesfm3':'timesfm','toto313m':'toto2','moirai11':'uni2ts'}[model]
if importlib.util.find_spec(package) is None:
    raise RuntimeError('Missing backend package: '+package+'; run with --install')
cfg=load_model_config(Path.cwd(), model)
if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable; nvidia-smi alone does not verify CUDA initialization')
x=torch.ones(1,device=cfg['device'])+1
torch.cuda.synchronize()
print(json.dumps(dict(model=model,python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
    device=torch.cuda.get_device_name(),memory_free_bytes=torch.cuda.mem_get_info()[0],cuda_operation=float(x[0]))))
'''


@dataclass
class Step:
    name: str
    phase: str
    command: list[str]


def add_arguments(parser):
    parser.add_argument('--after-batch',type=Path,help='Wait for this batch to finish and exit before any GPU checks or studies')
    parser.add_argument('--run-id', help='Unique batch identifier; generated automatically for a fresh run')
    parser.add_argument('--resume', action='store_true', help='Resume the explicitly named batch with unchanged inputs and source')
    parser.add_argument('--install', action='store_true', help='Create environments and install the pinned dependencies')
    parser.add_argument('--dry-run', action='store_true', help='Print the plan without writing files or starting processes')
    parser.add_argument('--check-only', action='store_true', help='Prepare, validate, test and smoke-check; do not start ablations')
    parser.add_argument('--keep-going', action='store_true', help='Continue other studies after a study fails; final exit remains nonzero')
    parser.add_argument('--models', nargs='+', choices=list(BACKEND_MODULES), default=list(BACKEND_MODULES))
    parser.add_argument('--datasets', nargs='+', choices=DEFAULT_DATASETS, default=DEFAULT_DATASETS)


def python_for(root, model):
    return str(root/ENVIRONMENTS[model]/'bin/python')


def command_for(root, model, *arguments):
    return [python_for(root, model), '-m', 'demand_forecasting', *map(str, arguments)]


def build_plan(root, batch, models, datasets, install=False, after_batch=None):
    root, batch = Path(root), Path(batch)
    steps = []
    if after_batch is not None:
        steps.append(Step('wait_for_previous_batch','wait',[sys.executable,'-m','demand_forecasting.wait_for_batch',str(after_batch)]))
    environments = list(dict.fromkeys(ENVIRONMENTS[model] for model in models))
    if install:
        for env in environments:
            interpreter = root/env/'bin/python'
            if not interpreter.exists():
                steps.append(Step(f'create_{env}', 'install', ['uv', 'venv', '--python', '3.12', str(root/env)]))
            lock, cuda = {'.venv-chronos': ('chronos2.lock', 'cu128'), '.venv-toto': ('toto313m.lock', 'cu128'),
                          '.venv-moirai': ('moirai11.lock', 'cu124')}[env]
            steps.append(Step(f'install_{env}', 'install', ['uv', 'pip', 'install', '--python', str(interpreter),
                '-r', str(root/'requirements'/lock), '--extra-index-url', f'https://download.pytorch.org/whl/{cuda}',
                '--index-strategy', 'unsafe-best-match']))
            if env == '.venv-chronos' and 'timesfm3' in models:
                steps.append(Step('install_timesfm3', 'install', ['uv', 'pip', 'install', '--python', str(interpreter),
                    '-r', str(root/'requirements/timesfm3.lock'), '--no-deps']))
            steps.append(Step(f'install_project_{env}', 'install', ['uv', 'pip', 'install', '--python', str(interpreter),
                '-e', str(root), '--no-deps']))
    controller = models[0]
    for env in environments:
        steps.append(Step(f'check_dependencies_{env}', 'preflight',
            ['uv', 'pip', 'check', '--python', str(root/env/'bin/python')]))
    for name in PREPARED:
        if name in datasets:
            steps.append(Step(f'prepare_{name}', 'preflight', command_for(root, controller, 'prepare', name)))
    steps.append(Step('check_data_and_configs', 'preflight', command_for(root, controller, 'check')))
    for model in models:
        steps.append(Step(f'probe_{model}', 'preflight', [python_for(root, model), '-c', PROBE, model]))
    for env in environments:
        steps.append(Step(f'tests_{env}', 'tests', [str(root/env/'bin/python'), '-m', 'pytest', '-q', '-rs',
            '-p', 'no:cacheprovider', '--junitxml', str(batch/'checks'/f'{env}_tests.xml')]))
    for model in models:
        steps.append(Step(f'smoke_{model}', 'smoke', command_for(root, model, 'smoke', 'historicas',
            '--model', model, '--output', batch/'smoke'/model)))
    for model in models:
        for dataset in datasets:
            steps.append(Step(f'validate_{model}_{dataset}', 'validation', command_for(root, model, 'run', dataset,
                '--model', model, '--output', batch/model/dataset, '--phase', 'validation')))
    # No test forecast exists until the strategy is frozen from every validation cell.
    steps.append(Step('select_strategy', 'selection', command_for(root, controller, 'select-strategy', batch,
        '--models', *models, '--datasets', *datasets)))
    for model in models:
        for dataset in datasets:
            steps.append(Step(f'study_{model}_{dataset}', 'study', command_for(root, model, 'run', dataset,
                '--model', model, '--output', batch/model/dataset, '--phase', 'test',
                '--selection', batch/'strategy_selection.json')))
    return steps


def fingerprints(root):
    files = [*(root/'src/demand_forecasting').glob('*.py'), *(root/'tests').glob('*.py'),
        *(root/'configs').glob('*.yaml'), root/'configs/catalog.json', *(root/'requirements').glob('*.lock'),
        root/'pyproject.toml', *(root/'data/processed').glob('v10/*/manifest.json')]
    wrapper = root/'scripts/run_all.sh'
    if wrapper.exists():
        files.append(wrapper)
    return {str(p.relative_to(root)): sha(p) for p in sorted(files)}


def run_step(step, root, batch, events):
    path = batch/'logs'/f'{step.name}.log'
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f'[{step.phase}] {step.name} — {path}', flush=True)
    start, child = time.monotonic(), None
    environment = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    try:
        with path.open('a') as stream:
            stream.write(f'\nInvocation: {datetime.now(timezone.utc).isoformat()}\n')
            stream.flush()
            child = subprocess.Popen(step.command, cwd=root, env=environment, stdout=stream, stderr=subprocess.STDOUT)
            code = child.wait()
    except BaseException:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        raise
    event = dict(step=step.name, phase=step.phase, returncode=code,
        wall_seconds=time.monotonic()-start, log=str(path.relative_to(batch)))
    events.append(event)
    atomic_json(batch/'steps.json', events)
    if code:
        print(f'FAILED {step.name} (exit {code}); inspect {path}', flush=True)
    return code


def write_batch_summary(root, batch, models, datasets):
    import pandas as pd
    from .naming import method_label
    tables, inventory = [], []
    for model in models:
        for dataset in datasets:
            folder = batch/model/dataset
            marker = folder/'status.json'
            state = json.loads(marker.read_text())['state'] if marker.exists() else 'not_started'
            inventory.append(dict(model=model, dataset=dataset, state=state))
            if state == 'complete':
                table = pd.read_csv(folder/'summary.csv')
                table['backend'], table['run_id'] = model, str(folder.relative_to(root))
                table['method_name'] = table.method.map(method_label)
                tables.append(table)
    if tables:
        pd.concat(tables, ignore_index=True).to_csv(batch/'batch_summary.csv', index=False)
    lines = ['# Batch execution status', '',
        'Models, frequencies and seed budgets remain separate. Only completed studies enter batch_summary.csv.', '',
        '| Model | Dataset | State |', '|---|---|---|']
    lines.extend(f"| {r['model']} | {r['dataset']} | {r['state']} |" for r in inventory)
    lines += ['', 'See steps.json for invocation wall times, logs/ for process logs, and each study for clustering, inference, sampling, calibration and evaluation costs. Step timers include nested work and must not be summed with internal study timers.', '']
    (batch/'BATCH_RESULTS.md').write_text('\n'.join(lines))
    return inventory


def execute(args, root):
    root = Path(root).resolve()
    if args.resume and not args.run_id:
        raise ValueError('--resume requires --run-id')
    run_id = args.run_id or datetime.now(timezone.utc).strftime('batch_%Y%m%d_%H%M%S_')+secrets.token_hex(2)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_id):
        raise ValueError('run-id must contain only letters, digits, underscore, dot or hyphen')
    models, datasets = list(dict.fromkeys(args.models)), list(dict.fromkeys(args.datasets))
    batch = root/'results/runs/v10'/run_id
    after_batch = getattr(args,'after_batch',None)
    if args.resume and after_batch is None and (batch/'batch.json').exists():
        saved_after = json.loads((batch/'batch.json').read_text()).get('after_batch')
        after_batch = Path(saved_after) if saved_after else None
    after_batch = Path(after_batch).resolve() if after_batch is not None else None
    if after_batch == batch:
        raise ValueError('A batch cannot wait for itself')
    steps = build_plan(root, batch, models, datasets, args.install, after_batch)
    identity = dict(version=1, run_id=run_id, models=models, datasets=datasets,
        budgets=[1, 3, 5, 10], horizon=4, protocol_version=10, after_batch=str(after_batch) if after_batch else None, fingerprints=fingerprints(root))
    if args.dry_run:
        print(json.dumps(dict(batch=str(batch), identity=identity, steps=[asdict(step) for step in steps
            if not (args.check_only and step.phase in EXPERIMENT)]), indent=2))
        return 0
    if not shutil.which('uv'):
        raise RuntimeError('uv is required to validate/install the pinned environments')
    if not args.install:
        for model in models:
            if not Path(python_for(root, model)).is_file():
                raise FileNotFoundError(f'Missing environment for {model}; rerun with --install')
    if batch.exists() and not args.resume:
        raise FileExistsError(f'Batch already exists: {batch}; choose a new ID or use --resume')
    if args.resume and not (batch/'batch.json').exists():
        raise FileNotFoundError(f'No saved batch to resume: {batch}')
    batch.mkdir(parents=True, exist_ok=True)
    with (batch/'.batch.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = batch/'batch.json'
        if marker.exists() and json.loads(marker.read_text()) != identity:
            raise ValueError('Batch source, configuration, data manifest or selection changed; use a new run-id')
        if not marker.exists():
            atomic_json(marker, identity)
        for source in identity['fingerprints']:
            target = batch/'source'/source
            if target.exists() and sha(target) != identity['fingerprints'][source]:
                raise ValueError('Saved batch source changed')
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(root/source, target)
        atomic_json(batch/'plan.json', [asdict(step) for step in steps])
        events_path = batch/'steps.json'
        events = json.loads(events_path.read_text()) if events_path.exists() else []
        failures, start = [], time.monotonic()
        try:
            for step in steps:
                if args.check_only and step.phase in EXPERIMENT:
                    continue
                atomic_json(batch/'batch_status.json', dict(state='waiting' if step.phase=='wait' else 'running', current_step=step.name,
                    pid=os.getpid(), invocation_wall_seconds=time.monotonic()-start))
                code = run_step(step, root, batch, events)
                if not code and step.phase == 'wait' and fingerprints(root) != identity['fingerprints']:
                    raise ValueError('Source or inputs changed while queued; use a new run-id')
                if not code and step.name in {f'prepare_{name}' for name in PREPARED}:
                    # Supported ingestion steps are the only ones that can add a manifest.
                    key = f"data/processed/v10/{step.name.removeprefix('prepare_')}/manifest.json"
                    if key not in identity['fingerprints']:
                        identity['fingerprints'][key] = sha(root/key)
                        target = batch/'source'/key
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(root/key, target)
                        atomic_json(marker, identity)
                if code:
                    failures.append(step.name)
                    if step.phase != 'study' or not args.keep_going:
                        break
            if not args.check_only:
                inventory = write_batch_summary(root, batch, models, datasets)
                if not failures and any(item['state'] != 'complete' for item in inventory):
                    failures.append('incomplete_study_artifacts')
            state = 'failed' if failures else ('checks_complete' if args.check_only else 'complete')
            atomic_json(batch/'batch_status.json', dict(state=state, failures=failures,
                pid=os.getpid(), invocation_wall_seconds=time.monotonic()-start))
            print(f'Batch {run_id}: {state}. Outputs: {batch}', flush=True)
            return 1 if failures else 0
        except BaseException as exc:
            atomic_json(batch/'batch_status.json', dict(state='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                error=str(exc), pid=os.getpid(), invocation_wall_seconds=time.monotonic()-start))
            raise
