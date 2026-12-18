"""Grouping-criterion extension of a completed protocol-v10 study.

Two alternative partitions are compared with the existing Soft-DTW partition and its
matched random control. Both are matched to the Soft-DTW partition of the same origin,
seed and K: they keep its exact group capacities and differ only in membership.

* Activity-level grouping (``level_*``): products are ordered by their recent
  activity level, the mean of log1p(demand) over the dataset's activity window
  (Soft-DTW window). Consecutive products in that order fill the Soft-DTW capacities,
  so each group holds products of similar volume and activity, whatever their shape.
* Diverse grouping (``diverse_*``, anti-clustering): products are ordered by their
  Soft-DTW cluster and dealt round-robin over the groups. Each group then mixes as
  many different Soft-DTW clusters as possible; it is the opposite of Soft-DTW.

For each criterion, four conditions mirror the reference strategies: Context (per-seed
metrics), Partition Ensemble (seed-averaged forecast), Global Transfer (one
validation-calibrated weight) and Activity-Weighted Ensemble Transfer (the reference gate
and search grid, refitted on validation for that partition).

The completed reference study is the reference. Its Individual Context forecasts, Soft-DTW
labels, selected K and evaluated reference predictions are read only and checked against
their recorded signatures and hashes. New forecasts, labels, calibrations and metrics
are written to a separate versioned directory. Calibrations are frozen before any
test origin is forecast.
"""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .clustering import isolate_inactive
from .controlled_study import Study as BaseStudy
from .experiment import BUDGETS, ROOT, SEEDS, SEPARATE_GROUPS, Study as CoreStudy, now
from .io import atomic_json, atomic_npy, digest, sha, validate_prediction
from .metrics import metric_summary
from .naming import method_label
from .weights import DECAYS, blend, gate_weights, mae_per_sku

CRITERIA = ("level", "diverse")
VARIANTS = ("context", "ensemble", "global_transfer", "activity_transfer")
NEW_METHODS = [f"{c}_{v}" for c in CRITERIA for v in VARIANTS]
# Evaluated reference predictions reused for comparison (same origins, cohort and targets).
REFERENCE_METHODS = ["individual", "softdtw", "h2", "mix_fixed", "mix_activity", "random_context",
                     "random_ensemble", "random_global_transfer", "random_activity_transfer",
                     "fixed_decay_transfer"]
# Matched counterparts: (criterion variant) -> (Soft-DTW method, matched random method)
COUNTERPARTS = {"context": ("softdtw", "random_context"), "ensemble": ("h2", "random_ensemble"),
                "global_transfer": ("mix_fixed", "random_global_transfer"),
                "activity_transfer": ("mix_activity", "random_activity_transfer")}


def _tiebreak(n, cutoff, seed, k, salt):
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(cutoff), int(k), salt])).random(n)


def activity_level(history, window):
    """Mean log1p demand over the most recent window (strictly before the origin)."""
    recent = np.asarray(history[:, -window:], dtype=np.float64)
    if not np.isfinite(recent).all() or (recent < 0).any():
        raise ValueError("Activity level requires finite nonnegative (imputed) history")
    return np.log1p(recent).mean(axis=1)


def level_labels(reference, score, cutoff, seed, k):
    """Contiguous blocks of the activity-level order, with the reference group capacities."""
    reference = np.asarray(reference)
    capacities = np.bincount(reference)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(cutoff), int(k), 811]))
    group_order = rng.permutation(len(capacities))
    order = np.lexsort((_tiebreak(len(score), cutoff, seed, k, 812), score))
    labels = np.empty(len(score), dtype=reference.dtype)
    start = 0
    for g in group_order:
        labels[order[start:start + capacities[g]]] = g
        start += capacities[g]
    return labels


def diverse_labels(reference, cutoff, seed, k):
    """Anti-clustering: every group receives each reference cluster in proportion to its capacity.

    Products are ordered by reference cluster (random order within a cluster) and each
    is assigned to the group with the largest allocation deficit, cap_g * t / n minus
    the number already assigned. Every prefix of the order, and therefore every
    reference cluster, is spread over the groups as evenly as integer capacities allow.
    """
    reference = np.asarray(reference)
    capacities = np.bincount(reference).astype(float)
    n = len(reference)
    order = np.lexsort((_tiebreak(n, cutoff, seed, k, 813), reference))
    priority = np.random.default_rng(np.random.SeedSequence([int(seed), int(cutoff), int(k), 814])).random(len(capacities))
    assigned = np.zeros(len(capacities))
    labels = np.empty(n, dtype=reference.dtype)
    for t, product in enumerate(order, start=1):
        deficit = capacities * t / n - assigned
        deficit[assigned >= capacities] = -np.inf
        g = int(np.lexsort((priority, -deficit))[0])
        labels[product] = g
        assigned[g] += 1
    return labels


def same_cluster_pair_share(reference, labels):
    """Share of within-group product pairs that share a reference cluster (1 = Soft-DTW itself)."""
    num = den = 0
    for g in np.unique(labels):
        counts = np.bincount(np.asarray(reference)[labels == g])
        size = counts.sum()
        num += float((counts * (counts - 1)).sum())
        den += float(size * (size - 1))
    return num / den if den else float("nan")


class CriteriaStudy(BaseStudy):
    def __init__(self, dataset, reference, output, backend="chronos2"):
        self.reference = Path(reference)
        output = Path(output)
        super().__init__(dataset, output, backend)
        self.reference_signature = self.signature
        protocol = json.loads((self.reference/"protocol.json").read_text())
        status = json.loads((self.reference/"status.json").read_text())
        if protocol["version"] != 10 or protocol["signature"] != self.reference_signature:
            raise ValueError("Reference is not a protocol-v10 study with the same inputs and configuration")
        if status["state"] != "complete":
            raise ValueError("Reference study is not complete")
        self.k = json.loads((self.reference/"cluster_selection.json").read_text())["K"]
        self.strategy = json.loads((self.reference/"strategy_selection.json").read_text())["strategy"]
        self.signature = digest(dict(version=10, extension="grouping_criteria", reference_signature=self.reference_signature,
            criteria=list(CRITERIA), variants=list(VARIANTS), k=self.k, strategy=self.strategy, decays=DECAYS, seeds=SEEDS, budgets=BUDGETS))

    # ---------------------------------------------------------------- provenance
    def prepare(self):
        protocol = dict(version=10, extension="grouping_criteria", signature=self.signature, dataset=self.name,
            backend=self.backend, reference=str(self.reference.resolve().relative_to(ROOT)) if self.reference.resolve().is_relative_to(ROOT) else str(self.reference),
            reference_signature=self.reference_signature, K=self.k, strategy=self.strategy, criteria={
                "level": "capacity-matched contiguous blocks of mean log1p demand over the activity window",
                "diverse": "capacity-matched round-robin deal of products ordered by Soft-DTW cluster (anti-clustering)"},
            variants=list(VARIANTS), seeds=SEEDS, budgets=BUDGETS, decays=DECAYS, cutoffs=self.cuts, window=self.window,
            calibration="validation origins only; Global Transfer weight and activity gate refitted per criterion; frozen before test forecasts",
            reference_methods=REFERENCE_METHODS)
        path = self.root/"criteria_protocol.json"
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError("Criteria protocol changed; use a new output directory")
        atomic_json(path, protocol)
        hashes = {}
        for source in Path(__file__).parent.glob("*.py"):
            key = source.name
            hashes[key] = sha(source)
            target = self.root/"source"/key
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and sha(target) != hashes[key]:
                raise ValueError("Frozen execution source changed")
            if not target.exists():
                target.write_bytes(source.read_bytes())
        atomic_json(self.root/"source_sha256.json", hashes)

    def _reference_npy(self, path, marker, signature_key="signature"):
        meta = json.loads(marker.read_text())
        if meta[signature_key] != self.reference_signature or meta["sha256"] != sha(path):
            raise ValueError(f"Reference artifact changed: {path}")
        return np.load(path)

    # ---------------------------------------------------------------- partitions
    def labels(self, c, seed, k):
        reference_path = self.reference/"groups"/str(c)/f"softdtw_k{k}_{seed}{self.tag()}.npy"
        reference = self._reference_npy(reference_path, reference_path.with_suffix(".json"))
        if self._group_mode not in CRITERIA:
            return reference
        path = self.root/"groups"/str(c)/f"{self._group_mode}_k{k}_{seed}{self.tag()}.npy"
        marker = path.with_suffix(".json")
        if marker.exists():
            meta = json.loads(marker.read_text())
            if meta["signature"] != self.signature or meta["sha256"] != sha(path) or meta["reference_sha256"] != sha(reference_path):
                raise ValueError("Criterion grouping cache changed")
            return np.load(path)
        t0, cpu0 = time.monotonic(), time.process_time()
        active = self.members(c)
        grouped = reference[active]
        if self._group_mode == "level":
            new = level_labels(grouped, activity_level(self.history(c), self.window)[active], c, seed, k)
        else:
            new = diverse_labels(grouped, c, seed, k)
        labels = isolate_inactive(new, active)
        if not np.array_equal(np.bincount(labels), np.bincount(reference)):
            raise RuntimeError("Criterion partition does not match the reference capacities")
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_npy(path, labels)
        atomic_json(marker, dict(signature=self.signature, criterion=self._group_mode, cutoff=c, seed=seed, k=k,
            history_last_index=c-1, sha256=sha(path), reference_sha256=sha(reference_path),
            capacities=np.bincount(labels).tolist(),
            same_softdtw_cluster_pair_share=same_cluster_pair_share(grouped, new),
            random_same_softdtw_cluster_pair_share=same_cluster_pair_share(grouped, np.random.default_rng(seed).permutation(grouped)),
            wall_seconds=time.monotonic()-t0, cpu_seconds=time.process_time()-cpu0))
        return labels

    def forecast(self, method, c, seed=0, k=0):
        criterion = method.removesuffix("_context")
        if method.endswith("_context") and criterion in CRITERIA:
            previous, self._group_mode = self._group_mode, criterion
            try:
                return CoreStudy.forecast(self, method, c, seed, k)
            finally:
                self._group_mode = previous
        if method not in ("individual", "softdtw", "random_context"):
            raise ValueError(f"Criteria study does not forecast {method}")
        return CoreStudy.forecast(self, method, c, seed, k)

    def compute(self, method, c, seed=0, k=0, rows=None):
        """Reference forecasts are read, never recomputed; separate groups are read when the reference has them."""
        folder = self.reference/"forecasts"/method/str(k)/str(seed)/str(c)
        owned = method.split("-")[0] in ("individual", "softdtw", "random_context")
        if owned or (method in SEPARATE_GROUPS and (folder/"complete.json").exists()):
            return validate_prediction(self._reference_npy(folder/"q50.npy", folder/"complete.json"), len(self.y))
        return super().compute(method, c, seed, k, rows)

    def base_control(self, c, budget, kind):
        key = c, budget, kind
        if key not in self._base_predictions:
            method = {"random": "random_context", "temporal": "softdtw"}.get(kind, f"{kind}_context")
            individual = self.forecast("individual", c)
            ensemble = sum(self.forecast(method, c, s, self.k) for s in SEEDS[:budget])/budget
            self._base_predictions[key] = individual, ensemble
        return self._base_predictions[key]

    # ---------------------------------------------------------------- calibration
    def calibrate_criteria(self, budget):
        path = self.root/str(budget)/"criteria_selection.json"
        if path.exists():
            meta = json.loads(path.read_text())
            if meta["signature"] != self.signature:
                raise ValueError("Criteria calibration signature changed")
            return meta
        (self.root/str(budget)).mkdir(parents=True, exist_ok=True)
        t0, cpu0 = time.monotonic(), time.process_time()
        fits = {kind: self.fit_control(budget, "activity", kind, DECAYS) for kind in CRITERIA}
        meta = dict(signature=self.signature, budget=budget, K=self.k, criteria=fits, created=now(),
                    test_targets_used_for_selection=False, wall_seconds=time.monotonic()-t0, cpu_seconds=time.process_time()-cpu0)
        atomic_json(path, meta)
        return meta

    # ---------------------------------------------------------------- evaluation
    def reference_predictions(self, c, budget):
        split = "validation" if c in self.cuts["validation"] else "test"
        folder = self.reference/str(budget)/"runs"/split/str(c)
        return {m: np.load(folder/f"{m}.npy") for m in REFERENCE_METHODS}

    def criteria_predictions(self, c, budget, selection):
        individual = self.forecast("individual", c)
        out = {}
        for kind in CRITERIA:
            stack = np.stack([self.forecast(f"{kind}_context", c, s, self.k) for s in SEEDS[:budget]])
            ensemble = stack.mean(axis=0)
            fit = selection["criteria"][kind]
            x, _ = self.features(c, "activity", fit["parameter"])
            out[f"{kind}_context"] = stack
            out[f"{kind}_ensemble"] = ensemble[None]
            out[f"{kind}_global_transfer"] = blend(individual, ensemble, fit["fixed"]["weight"])[None]
            out[f"{kind}_activity_transfer"] = blend(individual, ensemble, gate_weights(x, fit["fit"]))[None]
        return out

    def evaluate_criteria(self, budget, selection):
        out = self.root/str(budget)
        marker = out/"evaluation_complete.json"
        if marker.exists():
            if json.loads(marker.read_text())["signature"] != self.signature:
                raise ValueError("Criteria evaluation cache changed")
            return
        summary, contrasts, origins = [], [], []
        for split, cuts in self.cuts.items():
            banks = {}
            for c in cuts:
                reference = self.reference_predictions(c, budget)
                if not np.allclose(reference["individual"][0], self.forecast("individual", c)):
                    raise ValueError("Reference Individual predictions disagree with the reference forecasts")
                predictions = {**reference, **self.criteria_predictions(c, budget, selection)}
                actual = self.target(c)
                folder = out/"runs"/split/str(c)
                folder.mkdir(parents=True, exist_ok=True)
                for method, prediction in predictions.items():
                    if not np.isfinite(prediction).all():
                        raise ValueError("Nonfinite evaluated forecasts")
                    banks.setdefault(method, []).append(prediction)
                    if method in NEW_METHODS:
                        atomic_npy(folder/f"{method}.npy", prediction)
                    origins.append(dict(split=split, cutoff=c, budget=budget, method=method, **metric_summary(prediction, actual)))
            actual = self.targets(cuts)
            eligible = np.isfinite(actual).any(axis=1)
            errors = {}
            for method, parts in banks.items():
                prediction = np.concatenate(parts, axis=2)
                errors[method] = np.nanmean(mae_per_sku(prediction, actual)[:, eligible], axis=0)
                summary.append(dict(dataset=self.name, backend=self.backend, split=split, budget=budget, method=method,
                    **metric_summary(prediction, actual), cohort_skus=len(actual), method_name=method_label(method),
                    source="criteria" if method in NEW_METHODS else "reference"))
            for kind in CRITERIA:
                for variant, (softdtw_method, random_method) in COUNTERPARTS.items():
                    for reference in (random_method, softdtw_method, "individual"):
                        treatment = f"{kind}_{variant}"
                        delta = errors[treatment] - errors[reference]
                        denominator = errors[reference].mean()
                        contrasts.append(dict(split=split, budget=budget, treatment=treatment, reference=reference,
                            delta_mae=float(delta.mean()), change_pct=float(100*delta.mean()/denominator) if denominator else None,
                            scored_skus=len(delta),
                            improved_share=float((delta < -1e-12).mean())))
        for name, rows in [("summary", summary), ("contrasts", contrasts), ("per_origin", origins)]:
            pd.DataFrame(rows).to_csv(out/f"{name}.csv", index=False)
        atomic_json(marker, dict(signature=self.signature, created=now(), methods=REFERENCE_METHODS+NEW_METHODS))

    def run(self):
        self.status("preparing")
        self.prepare()
        selections = {b: self.calibrate_criteria(b) for b in BUDGETS}
        freeze = self.root/"calibrations_complete.json"
        hashes = {str(b): sha(self.root/str(b)/"criteria_selection.json") for b in BUDGETS}
        if freeze.exists() and json.loads(freeze.read_text())["selections"] != hashes:
            raise ValueError("Frozen criteria calibrations changed")
        if not freeze.exists():
            atomic_json(freeze, dict(selections=hashes, created=now(), test_targets_used_for_selection=False))
        for budget in BUDGETS:
            self.evaluate_criteria(budget, selections[budget])
        self.status("complete", k=self.k)


def collect(batch):
    """Concatenate per-study summaries into batch_summary.csv (one row per method and cell)."""
    batch = Path(batch)
    frames = [pd.read_csv(p) for p in sorted(batch.glob("*/*/*/summary.csv"))]
    if not frames:
        raise ValueError(f"No completed criteria studies under {batch}")
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(batch/"batch_summary.csv", index=False)
    return table
