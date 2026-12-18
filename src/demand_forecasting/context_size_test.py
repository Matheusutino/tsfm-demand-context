"""Held-out context-size sweep with the protocol-v10 selections frozen."""
import fcntl
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from .controlled_study import Study
from .experiment import ROOT, SEEDS, log
from .io import atomic_json, sha, validate_prediction
from .metrics import metric_summary
from .workflow import DEFAULT_DATASETS, ENVIRONMENTS, command_for


class ContextSizeStudy(Study):
    """Read completed v10 forecasts and write additional candidates to a separate run."""

    def __init__(self, dataset, backend, reference, output):
        super().__init__(dataset, output, backend)
        self.reference = reference
        protocol = json.loads((reference/"protocol.json").read_text())
        selection = json.loads((reference/"cluster_selection.json").read_text())
        strategy = json.loads((reference/"strategy_selection.json").read_text())
        status = json.loads((reference/"status.json").read_text())
        if (protocol["signature"] != self.signature or selection["signature"] != self.signature
                or status["state"] != "complete" or strategy["strategy"] != "all_grouped"):
            raise ValueError(f"Expected a completed all_grouped v10 study at {reference}")
        self.strategy = "all_grouped"
        self.selected_k = selection["K"]

    def reference_forecast(self, method, cutoff, seed=0, k=0):
        return self.reference/"forecasts"/method/str(k)/str(seed)/str(cutoff)

    def compute(self, method, c, seed=0, k=0, rows=None):
        folder = self.reference_forecast(method, c, seed, k)
        marker = folder/"complete.json"
        if marker.is_file():
            meta = json.loads(marker.read_text())
            path = folder/"q50.npy"
            if meta["signature"] != self.signature or meta["sha256"] != sha(path):
                raise ValueError(f"Invalid reference forecast at {folder}")
            return validate_prediction(np.load(path), len(self.y))
        if method in ("individual", "global_context") or k == self.selected_k:
            raise FileNotFoundError(f"Expected a frozen forecast at {folder}")
        return super().compute(method, c, seed, k, rows)

    def planned_forecasts(self, output):
        """Count missing forecasts and verify the frozen baseline is present."""
        pending = 0
        for cutoff in self.cuts["test"]:
            scope = self.scope_for(self.strategy, cutoff)
            for method in ("individual", "global_context"):
                path = self.reference_forecast(method, cutoff)
                if not (path/"complete.json").is_file():
                    raise FileNotFoundError(f"Expected a frozen forecast at {path}")
            for k in self.ks:
                for seed in SEEDS:
                    path = self.reference_forecast(f"softdtw-{scope}", cutoff, seed, k)
                    if not (path/"complete.json").is_file():
                        if k == self.selected_k:
                            raise FileNotFoundError(f"Expected a frozen forecast at {path}")
                        relative = path.relative_to(self.reference)
                        pending += not (output/relative/"complete.json").is_file()
        return pending

    def scores(self, candidates):
        cuts = self.cuts["test"]
        actual = self.targets(cuts)
        individual = np.hstack([self.forecast("individual", c) for c in cuts])
        base = metric_summary(individual, actual)["sku_mae"]
        if base <= 0:
            raise ValueError(f"Relative gain requires positive Individual MAE for {self.name}/{self.backend}")
        rows = []
        for k in candidates:
            log(f"Held-out context size: {self.backend}/{self.name}, K={k}")
            if k == 1:
                forecasts = [self.forecast("global_context", c) for c in cuts]
            else:
                forecasts = [np.stack([self.forecast("softdtw", c, s, k) for s in SEEDS]).mean(axis=0)
                             for c in cuts]
            mae = metric_summary(np.hstack(forecasts), actual)["sku_mae"]
            rows.append(dict(dataset=self.name, backend=self.backend, split="test", strategy=self.strategy, K=k,
                             selected=k == self.selected_k, sku_mae=mae, individual_mae=base,
                             gain=100*(1 - mae/base)))
        return rows


def _run_model(reference, output, model):
    for dataset in DEFAULT_DATASETS:
        cell = output/model/dataset
        study = ContextSizeStudy(dataset, model, reference/model/dataset, cell)
        marker = cell/"context_size_test.json"
        protocol = dict(reference=str(study.reference), signature=study.signature, selected_k=study.selected_k,
                        strategy=study.strategy, split="test", cutoffs=study.cuts["test"], candidates=[1, *study.ks],
                        seeds=SEEDS, test_targets_used_for_selection=False)
        if marker.is_file() and json.loads(marker.read_text())["protocol"] == protocol:
            continue
        if marker.exists():
            raise ValueError(f"Context-size test provenance changed at {marker}")
        study.status("evaluating_context_size")
        # Check the frozen comparisons before spending time on any new K.
        rows = study.scores((1, study.selected_k))
        summary = pd.read_csv(study.reference/"10/summary.csv")
        scores = summary[summary.split == "test"].set_index("method").sku_mae
        for source, value in zip(("individual", "global_context", "h2"),
                                 (rows[0]["individual_mae"], rows[0]["sku_mae"], rows[1]["sku_mae"])):
            if not np.isclose(value, scores[source], rtol=1e-9, atol=0):
                raise ValueError(f"Frozen {source} MAE differs for {model}/{dataset}")
        rows += study.scores(k for k in study.ks if k != study.selected_k)
        atomic_json(marker, dict(protocol=protocol, scores=sorted(rows, key=lambda row: row["K"])))
        study.status("complete", report=str(marker))


def run_context_size_test(reference, output, dry_run=False, worker=None):
    reference, output = (Path(p).resolve() for p in (reference, output))
    if output.is_relative_to(reference) or reference.is_relative_to(output):
        raise ValueError("Use a separate versioned output directory outside the reference batch")
    if worker:
        _run_model(reference, output, worker)
        return

    for model in ENVIRONMENTS:
        pending = 0
        for dataset in DEFAULT_DATASETS:
            frozen = reference/model/dataset
            # Point inspection at the existing directory so that dry-run creates no files.
            study = ContextSizeStudy(dataset, model, frozen, frozen)
            pending += study.planned_forecasts(output/model/dataset)
        print(f"{model}: {pending} additional partition forecasts", flush=True)
    print(f"Output: {output}", flush=True)
    if dry_run:
        return

    from .report import _size_figure

    output.mkdir(parents=True, exist_ok=True)
    with (output/".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for model in ENVIRONMENTS:
            command = command_for(ROOT, model, "context-size-test", "--main", reference, "--output", output,
                                  "--worker", model)
            subprocess.run(command, cwd=ROOT, check=True)
        records = []
        for model in ENVIRONMENTS:
            for dataset in DEFAULT_DATASETS:
                marker = output/model/dataset/"context_size_test.json"
                records.extend(json.loads(marker.read_text())["scores"])
        scores = pd.DataFrame(records)
        pending_csv = output/"gain_by_k_test.csv.tmp"
        scores.to_csv(pending_csv, index=False)
        pending_csv.replace(output/"gain_by_k_test.csv")
        pending_pdf = output/"group_size_test.tmp.pdf"
        _size_figure(pending_pdf, scores, split="test")
        pending_pdf.replace(output/"group_size_test.pdf")
