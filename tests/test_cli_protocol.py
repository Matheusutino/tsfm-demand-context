"""The run command always executes the v10 MAE study."""
from demand_forecasting import cli
from demand_forecasting.controlled_study import Study


def test_run_routes_to_the_single_active_runner(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(Study, 'run', lambda self, phase, selection: seen.append((self.root, phase)))
    monkeypatch.setattr('sys.argv', ['demand-forecast', 'run', 'historicas', '--output', str(tmp_path), '--phase', 'validation'])
    assert cli.main() == 0 and seen == [(tmp_path, 'validation')]
