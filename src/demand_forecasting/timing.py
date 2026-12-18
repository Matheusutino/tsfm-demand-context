"""Export measured costs without attributing historical inference to this run."""
import json
from pathlib import Path

import pandas as pd

from .io import atomic_json


def export_timings(root):
    root = Path(root)
    rows = []
    def add(stage, path, meta, mode="computed", wall_key="wall_seconds", cpu_key="cpu_seconds"):
        rows.append(dict(stage=stage, artifact=str(path.relative_to(root)), mode=mode,
            wall_seconds=meta.get(wall_key), cpu_seconds=meta.get(cpu_key),
            peak_cuda_allocated_bytes=meta.get("peak_cuda_allocated_bytes"),
            peak_cuda_reserved_bytes=meta.get("peak_cuda_reserved_bytes"),
            cutoff=meta.get("cutoff"), seed=meta.get("seed"), k=meta.get("k")))
    for path in sorted((root/"groups").glob("*/*.json")):
        meta = json.loads(path.read_text())
        if "wall_seconds" not in meta and "seconds" in meta:
            meta["wall_seconds"] = meta["seconds"]
        add("clustering", path, meta)
    for path in sorted((root/"forecasts").glob("*/*/*/*/complete.json")):
        meta = json.loads(path.read_text())
        mode = meta.get("mode", "computed")
        if mode != "computed":
            add("forecast_reuse", path, meta, mode)
        else:
            add("forecast_pipeline", path, meta)
            if "inference_wall_seconds" in meta:
                add("inference", path, meta, wall_key="inference_wall_seconds", cpu_key="inference_cpu_seconds")
    for pattern, stage in (("model_load.json", "model_load"), ("*/selection.json", "calibration_inclusive"),
                           ("*/evaluation_complete.json", "evaluation_inclusive"),
                           ("history_preparation.json", "history_preparation")):
        for path in sorted(root.glob(pattern)):
            meta = json.loads(path.read_text())
            add(stage, path, meta)
            if stage == "calibration_inclusive" and "fit_wall_seconds" in meta:
                add("calibration_fit", path, meta, wall_key="fit_wall_seconds", cpu_key="fit_cpu_seconds")
    table = pd.DataFrame(rows, columns=["stage", "artifact", "mode", "wall_seconds", "cpu_seconds",
        "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes", "cutoff", "seed", "k"])
    table.to_csv(root/"stage_timings.csv", index=False)
    stages = {}
    for stage, group in table.groupby("stage"):
        stages[stage] = dict(records=len(group),
            wall_seconds=float(pd.to_numeric(group.wall_seconds).sum()) if group.wall_seconds.notna().any() else None,
            cpu_seconds=float(pd.to_numeric(group.cpu_seconds).sum()) if group.cpu_seconds.notna().any() else None,
            measured_wall_records=int(group.wall_seconds.notna().sum()),
            measured_cpu_records=int(group.cpu_seconds.notna().sum()))
    atomic_json(root/"cost_summary.json", dict(stages=stages,
        peak_cuda_allocated_bytes=int(table.peak_cuda_allocated_bytes.max()) if table.peak_cuda_allocated_bytes.notna().any() else None,
        peak_cuda_reserved_bytes=int(table.peak_cuda_reserved_bytes.max()) if table.peak_cuda_reserved_bytes.notna().any() else None,
        timers_overlap=True, reuse_cost="unknown historical cost; no new inference attributed",
        inference_scope="backend forecast call including quantile export; CUDA synchronized",
        end_to_end_scope="status.json wall_seconds measures this process invocation, including cache access"))
    return table
