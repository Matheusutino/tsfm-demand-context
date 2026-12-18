"""Extend standard stage costs with classical and attempted global controls."""
import json

import pandas as pd

from .io import atomic_json
from .timing import export_timings


def export_costs(root):
    table = export_timings(root)
    extra = []
    status = json.loads((root/'global_context.json').read_text())
    for attempt in status['attempts']:
        extra.append(dict(stage='global_context_attempt',artifact='global_context.json',mode=attempt['state'],
            wall_seconds=attempt['wall_seconds'],cpu_seconds=attempt['cpu_seconds'],cutoff=attempt['cutoff'],
            peak_cuda_allocated_bytes=attempt.get('peak_cuda_allocated_bytes'),
            peak_cuda_reserved_bytes=attempt.get('peak_cuda_reserved_bytes')))
    for marker in (root/'forecasts').glob('*/0/0/*/complete.json'):
        meta = json.loads(marker.read_text())
        if meta.get('backend') == 'classical':
            extra.append(dict(stage='classical_forecast',artifact=str(marker.relative_to(root)),mode='computed',
                cutoff=meta['cutoff'],wall_seconds=meta['wall_seconds'],cpu_seconds=meta['cpu_seconds']))
    if extra:
        table = pd.concat([table,pd.DataFrame(extra)],ignore_index=True)
    table.to_csv(root/'stage_timings.csv',index=False)
    costs = json.loads((root/'cost_summary.json').read_text())
    for stage in ['global_context_attempt','classical_forecast']:
        group = table[table.stage==stage]
        if len(group):
            costs['stages'][stage] = dict(records=len(group),wall_seconds=float(group.wall_seconds.sum()),
                cpu_seconds=float(group.cpu_seconds.sum()),measured_wall_records=len(group),measured_cpu_records=len(group))
    for key in ['peak_cuda_allocated_bytes','peak_cuda_reserved_bytes']:
        if table[key].notna().any():
            costs[key] = int(table[key].max())
    costs['global_context_available'] = status['available']
    costs['control_timers_overlap'] = 'classical_forecast and successful global_context_attempt overlap forecast_pipeline; failed attempts are retained'
    atomic_json(root/'cost_summary.json',costs)
    return table
