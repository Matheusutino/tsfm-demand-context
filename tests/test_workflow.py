"""Batch ordering, real protocol boundaries and safe fresh/resume orchestration."""
from argparse import Namespace
from pathlib import Path

import pytest

from demand_forecasting.experiment import ROOT
from demand_forecasting.workflow import build_plan, execute


def options(**overrides):
    values = dict(run_id='test_batch', resume=False, install=False, dry_run=True,
        check_only=False, keep_going=False, models=['chronos2', 'timesfm3', 'toto313m', 'moirai11'],
        datasets=['historicas', 'dominicks', 'online_retail', 'food_demand', 'uci_weekly'])
    values.update(overrides)
    return Namespace(**values)


def test_complete_plan_uses_isolated_environments():
    plan = build_plan(ROOT, ROOT/'results/runs/v10/test_batch', options().models, options().datasets)
    studies = [step for step in plan if step.phase == 'study']
    assert len(studies) == 20
    assert all('run' in step.command for step in studies)
    order = [step.phase for step in plan]
    assert order.count('validation') == 20 and order.count('selection') == 1
    assert max(i for i, p in enumerate(order) if p == 'validation') < order.index('selection') < order.index('study')
    assert len([step for step in plan if step.phase == 'tests']) == 3
    assert len([step for step in plan if step.phase == 'smoke']) == 4
    assert max(i for i, step in enumerate(plan) if step.phase == 'smoke') < min(i for i, step in enumerate(plan) if step.phase == 'study')
    for model, environment in [('chronos2', '.venv-chronos'), ('timesfm3', '.venv-chronos'),
                                ('toto313m', '.venv-toto'), ('moirai11', '.venv-moirai')]:
        assert any(model in step.name and environment in step.command[0] for step in studies)


def test_dry_run_is_read_only_and_contains_both_seed_budgets(tmp_path, capsys):
    import json
    run_id='dry_'+tmp_path.name
    destination=ROOT/'results/runs/v10'/run_id
    assert not destination.exists()
    assert execute(options(run_id=run_id), ROOT) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['identity']['budgets'] == [1, 3, 5, 10]
    assert not destination.exists()


def test_resume_requires_explicit_valid_batch_id(tmp_path):
    with pytest.raises(ValueError, match='requires --run-id'):
        execute(options(resume=True, run_id=None), tmp_path)
    with pytest.raises(ValueError, match='run-id'):
        execute(options(run_id='../existing'), tmp_path)


def test_queue_waits_before_gpu_or_installation_steps():
    path = ROOT/'results/runs/v10/test_batch'
    previous = ROOT/'results/runs/v6/previous_batch'
    plan = build_plan(ROOT,path,['chronos2'],['historicas'],install=True,after_batch=previous)
    assert plan[0].phase=='wait'
    assert plan[0].command[-1]==str(previous)


def test_waiter_does_not_proceed_after_unmarked_process_loss(tmp_path,monkeypatch):
    import json
    import demand_forecasting.wait_for_batch as waiter
    (tmp_path/'batch_status.json').write_text(json.dumps(dict(state='running',pid=321)))
    monkeypatch.setattr(waiter,'process_alive',lambda pid:False)
    with pytest.raises(RuntimeError,match='without a terminal'):
        waiter.wait_for_batch(tmp_path,poll_seconds=.001)


def test_waiter_proceeds_only_after_terminal_state_and_exit(tmp_path,monkeypatch):
    import json
    import demand_forecasting.wait_for_batch as waiter
    (tmp_path/'batch_status.json').write_text(json.dumps(dict(state='complete',pid=321)))
    monkeypatch.setattr(waiter,'process_alive',lambda pid:False)
    waiter.wait_for_batch(tmp_path,poll_seconds=.001)
