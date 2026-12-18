"""Unified native-frequency experiment with validation-only mixture calibration."""
import json, os, time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from .io import sha, atomic_json, atomic_npy, digest, validate_prediction
from .datasets import load_cohort
from .configuration import load_model_config
from .naming import method_label
from .weights import DECAYS, LAMBDAS, blend, fit_fixed, fit_gate, gate_weights, mae_per_sku
SEEDS=[11,29,47,61,73,89,97,103,113,127]
BUDGETS=[1,3,5,10]  # ensemble sizes; 10 is primary, the others are the sensitivity analysis
METHODS=['individual','softdtw','h2','mix_half','mix_fixed','mix_activity']
ROOT=Path(__file__).resolve().parents[2]
def now(): return datetime.now(ZoneInfo('America/Sao_Paulo')).isoformat()
def log(message): print(now(), message, flush=True)
CACHE=ROOT/'results/cache/softdtw'
# Strategy -> (scope of the clustering, whether the products left out get groups of their own).
# First entry wins ties. K is selected under STRATEGIES[0] and shared by all strategies.
TREATMENTS={'inactive_individual':('active',False),'inactive_separate':('active',True),
    'intermittent_individual':('regular',False),'intermittent_separate':('regular',True),'all_grouped':('all',False)}
STRATEGIES=list(TREATMENTS)
ABLATION_DATASETS=('online_retail','dominicks','historicas')  # the others inherit the selected strategy
ADI_THRESHOLD=1.32  # Syntetos, Boylan and Croston (2005); never tuned
REGULAR,INTERMITTENT,INACTIVE,UNDEFINED,NOT_SOLD=0,1,2,-1,-2
UNGROUPED=('individual','global_context')
SEPARATE_GROUPS=('inactive_groups','intermittent_groups')
K_CANDIDATES=[4,8,16,32,64,128]
def calibration_origins(validation, horizon=4):
    """Earlier half for fitting, later origins for selection; origins whose targets cross the border take part in neither."""
    fit = validation[:len(validation)//2]
    selection = [c for c in validation if c >= fit[-1]+horizon]
    if not fit or not selection:
        raise ValueError('Calibration needs at least two validation origins with disjoint targets')
    return fit, selection


def select_global_strategy(batch, cells):
    """One strategy for every dataset and model: lowest mean validation MAE relative to Individual.

    Every (model, ablation dataset) cell weighs the same and all of them must be available.
    Ties go to the first strategy, inactive_individual.
    """
    batch, relative, inputs = Path(batch), {}, {}
    cells = [(m, d) for m, d in cells if d in ABLATION_DATASETS]
    if not cells:
        raise ValueError(f"The strategy is selected on {', '.join(ABLATION_DATASETS)}; none is in this batch")
    for model, dataset in cells:
        path = batch/model/dataset/"strategy_validation.json"
        meta = json.loads(path.read_text())
        relative[f"{model}/{dataset}"] = {s: meta["validation_mae"][s]/meta["individual_mae"] for s in STRATEGIES}
        inputs[f"{model}/{dataset}"] = sha(path)
    mean = {s: float(np.mean([r[s] for r in relative.values()])) for s in STRATEGIES}
    strategy = next(s for s in STRATEGIES if mean[s] <= min(mean.values())+1e-9)
    out, frozen = batch/"strategy_selection.json", dict(strategy=strategy, mean_relative_mae=mean,
        relative_mae=relative, inputs=inputs, test_targets_used_for_selection=False)
    if out.exists():
        saved = json.loads(out.read_text()); saved.pop("created")
        if saved != frozen:
            raise ValueError("Frozen strategy selection changed; use a new batch")
        return strategy
    atomic_json(out, dict(frozen, created=now()))
    return strategy


class Study:
    def __init__(self, dataset, output=None, backend="chronos2"):
        if backend not in ("chronos2", "timesfm3", "toto313m", "moirai11"):
            raise ValueError(f"Unknown forecasting backend: {backend}")
        self.backend=backend
        self.name=dataset
        self.root=Path(output) if output else ROOT/'results/runs/v10'/backend/dataset
        self.root.mkdir(parents=True,exist_ok=True)
        self.data=load_cohort(ROOT,dataset)
        self.y,self.cohort=self.data.y,self.data.cohort
        self.family,self.family_names=self.data.family,self.data.family_names
        self.periods=self.data.periods
        self.cuts=self.data.manifest['cutoffs']
        self.window,self.bin_size=self.data.manifest['window'],self.data.manifest['bin_size']
        self.ks=K_CANDIDATES
        self.cfg=load_model_config(ROOT, backend)
        self.cfg['softdtw']=dict(self.cfg['softdtw'],window_periods=self.window,bin_periods=self.bin_size)
        self.signature=digest(dict(version=10,metric='mae',ks=self.ks,strategies=TREATMENTS,adi_threshold=ADI_THRESHOLD,dataset=dataset,inputs=self.data.manifest['sha256'],cfg=self.cfg,seeds=SEEDS,cuts=self.cuts))
        self.started,self.forecasts=time.monotonic(),0
        self.pipe=None
        self.distances={}
        self.strategy=STRATEGIES[0]
        self.scope='active'
        self.histories={}
        self.history_wall=0.
        self.history_cpu=0.
    def status(self,state,**fields):
        atomic_json(self.root/'status.json',dict(state=state,dataset=self.name,backend=self.backend,pid=os.getpid(),updated=now(),forecasts_processed=self.forecasts,wall_seconds=time.monotonic()-self.started,**fields))
    def history(self, cutoff):
        if cutoff not in self.histories:
            t0, cpu0 = time.monotonic(), time.process_time()
            if self.data.has_missing:
                from .missing import impute_history
                past = self.y[:, :cutoff].copy()
                past[~self.eligible(cutoff)] = 0.  # not sold yet: never forecast, grouped or scored
                self.histories[cutoff] = impute_history(past, cutoff)
            else:
                self.histories[cutoff] = self.y[:, :cutoff]
            self.history_wall += time.monotonic()-t0
            self.history_cpu += time.process_time()-cpu0
            atomic_json(self.root/"history_preparation.json", dict(wall_seconds=self.history_wall,
                cpu_seconds=self.history_cpu, cutoffs=sorted(self.histories)))
        return self.histories[cutoff]
    def eligible(self, cutoff):
        """Products with positive demand before the origin; the others do not exist yet for the experiment."""
        return (np.nan_to_num(self.y[:, :cutoff]) > 0).any(axis=1)
    def target(self, cutoff):
        """Targets of one origin; NaN (never scored or used in calibration) when the product is not eligible."""
        out = self.y[:, cutoff:cutoff+4].copy()
        out[~self.eligible(cutoff)] = np.nan
        return out
    def targets(self, cutoffs):
        return np.hstack([self.target(c) for c in cutoffs])
    def features(self, cutoff, mode, parameter):
        """Gate features of the eligible products (past only); zeros elsewhere, where no target exists."""
        from .controls import control_features
        rows = self.eligible(cutoff)
        x, tau = control_features(self.y[rows], cutoff, mode, parameter)
        full, full_tau = np.zeros((len(rows), x.shape[1])), np.full(len(rows), np.nan)
        full[rows], full_tau[rows] = x, tau
        return full, full_tau
    def category(self, cutoff):
        """ADI category from the Soft-DTW window of raw demand, strictly before the origin.

        ADI = observed periods / periods with positive demand. A window without any
        observation is 0/0: such a product stays clustered and belongs to no category.
        """
        recent = self.y[:, cutoff-self.window:cutoff]
        observed, positive = np.isfinite(recent).sum(axis=1), (np.nan_to_num(recent) > 0).sum(axis=1)
        intermittent = observed >= ADI_THRESHOLD*positive
        category = np.where(observed == 0, UNDEFINED, np.where(positive == 0, INACTIVE,
                            np.where(intermittent, INTERMITTENT, REGULAR)))
        return np.where(self.eligible(cutoff), category, NOT_SOLD)
    def inactive(self, cutoff):
        return self.category(cutoff) == INACTIVE
    def members(self, cutoff):
        """Products that take part in the clustering under the current scope."""
        category = self.category(cutoff)
        left_out = dict(all=(), active=(INACTIVE,), regular=(INTERMITTENT, INACTIVE))[self.scope]
        return ~np.isin(category, left_out+(NOT_SOLD,))
    def left_out(self, cutoff):
        return self.eligible(cutoff) & ~self.members(cutoff)
    def scope_for(self, strategy, cutoff):
        """Clustering scope of a strategy; scopes that leave out the same products share one cache."""
        category, scope = self.category(cutoff), TREATMENTS[strategy][0]
        idle = (INTERMITTENT if scope == 'regular' else INACTIVE)
        return 'active' if scope != 'active' and not (category == idle).any() else scope
    def tag(self):
        return {'active': '', 'regular': '_regular', 'all': '_all'}[self.scope]
    def labels(self, c, seed, k):
        folder = self.root/"groups"/str(c)
        path = folder/f"softdtw_k{k}_{seed}{self.tag()}.npy"
        marker = path.with_suffix(".json")
        if marker.exists():
            meta = json.loads(marker.read_text())
            if meta["signature"] != self.signature or meta["sha256"] != sha(path):
                raise ValueError("Group cache changed")
            return np.load(path)
        from .clustering import cluster, isolate_inactive
        if k > self.members(c).sum():
            raise ValueError(f"K={k} exceeds the {self.members(c).sum()} clustered products at origin {c}")
        km = self.cfg["kmedoids"]
        t0, cpu0 = time.monotonic(), time.process_time()
        g = isolate_inactive(cluster(self.distance(c), k, seed, km["n_init"], km["max_iter"]), self.members(c))
        folder.mkdir(parents=True, exist_ok=True)
        atomic_npy(path, g)
        atomic_json(marker, dict(signature=self.signature, cutoff=c, history_last_index=c-1, k=k, seed=seed,
                    sha256=sha(path), wall_seconds=time.monotonic()-t0, cpu_seconds=time.process_time()-cpu0))
        return g

    def distance(self, c):
        """Soft-DTW matrix of the clustered products; the full matrix is computed once per origin for all backbones."""
        if (c, self.scope) in self.distances:
            return self.distances[c, self.scope]
        sd = self.cfg["softdtw"]
        key = digest(dict(inputs=self.data.manifest["sha256"], cutoff=c, softdtw=sd))
        path = CACHE/self.name/f"{c}_{key[:16]}.npy"
        marker = path.with_suffix(".json")
        if marker.exists():
            meta = json.loads(marker.read_text())
            if meta["key"] != key or meta["sha256"] != sha(path):
                raise ValueError("Soft-DTW matrix cache changed")
            d = np.load(path)
        else:
            from .clustering import distance_matrix, recent_series
            t0 = time.monotonic()
            d = distance_matrix(recent_series(self.history(c), c, self.window, self.bin_size), sd["gamma"])
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_npy(path, d)
            atomic_json(marker, dict(key=key, cutoff=c, history_last_index=c-1, products=len(d), sha256=sha(path),
                        wall_seconds=time.monotonic()-t0))
        members = self.members(c)
        self.distances[c, self.scope] = d if members.all() else d[np.ix_(members, members)]
        return self.distances[c, self.scope]

    def forecast(self, method, c, seed=0, k=0):
        """Forecast of one partition under the current strategy.

        The products inside the scope are clustered; the others are forecast alone
        (`*_individual`) or in random groups of their own (`*_separate`). Both variants of
        a criterion share the forecasts of the clustered products exactly.
        """
        if method in UNGROUPED:
            return self.compute(method, c, seed, k)
        previous, self.scope = self.scope, self.scope_for(self.strategy, c)
        try:
            rows = self.members(c)
            p = self.compute(f"{method}-{self.scope}", c, seed, k, rows=rows)
            left = self.left_out(c)
            if TREATMENTS[self.strategy][1] and left.any():
                separate = "inactive_groups" if self.scope == 'active' else "intermittent_groups"
                p = p.copy()
                p[left] = self.compute(separate, c, seed, k, rows=left)[left]
            return p
        finally:
            self.scope = previous

    def groups_for(self, method, c, seed, k):
        if method == "individual":
            return np.arange(len(self.y))
        if method in SEPARATE_GROUPS:
            from .clustering import separate_groups
            rows, left = self.members(c), self.left_out(c)
            groups = np.zeros(len(self.y), dtype=np.int64)
            groups[left] = separate_groups(int(left.sum()), int(rows.sum()), k, seed, c)
            return groups
        return self.labels(c, seed, k)

    def compute(self, method, c, seed=0, k=0, rows=None):
        """Cached model call for `rows` (default: eligible products); the others keep Individual, or 0 if not eligible."""
        from importlib.metadata import version
        folder = self.root/"forecasts"/method/str(k)/str(seed)/str(c)
        path, marker = folder/"q50.npy", folder/"complete.json"
        if marker.exists():
            meta = json.loads(marker.read_text())
            if meta["signature"] != self.signature or meta["sha256"] != sha(path):
                raise ValueError("Forecast cache changed")
            return validate_prediction(np.load(path), len(self.y))
        self.status("forecasting", method=method, cutoff=c, seed=seed, k=k)
        groups = self.groups_for(method, c, seed, k)
        if rows is None:
            rows = self.eligible(c)
        p = np.zeros((len(self.y), 4)) if method == "individual" else self.forecast("individual", c).copy()
        from .model import forecast, load_pipeline
        from .metrics import q50
        import torch
        if self.pipe is None:
            load0, loadcpu = time.monotonic(), time.process_time()
            self.pipe, model_path = load_pipeline(self.cfg)
            torch.cuda.synchronize()
            atomic_json(self.root/"model_load.json", dict(wall_seconds=time.monotonic()-load0, cpu_seconds=time.process_time()-loadcpu))
            atomic_json(self.root/"environment.json", dict(torch=torch.__version__, cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(0), model_path=str(model_path), model_revision=self.cfg["model_revision"],
                backend=self.backend, source_revision=self.cfg.get("source_revision"),
                gpu_memory_free_bytes=torch.cuda.mem_get_info()[0], gpu_memory_total_bytes=torch.cuda.mem_get_info()[1],
                dtype=self.cfg["dtype"], numpy=np.__version__, pandas=pd.__version__,
                scipy=version("scipy")))
        folder.mkdir(parents=True, exist_ok=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0, cpu0 = time.monotonic(), time.process_time()
        _, diag = forecast(self.pipe, self.history(c)[rows].astype(np.float32), np.unique(groups[rows], return_inverse=True)[1], self.cfg, folder)
        torch.cuda.synchronize()
        inference_wall, inference_cpu = time.monotonic()-t0, time.process_time()-cpu0
        with np.load(folder/"quantiles.npz") as z:
            q = q50(z["quantiles"], z["levels"])
        p[rows] = q
        validate_prediction(p, len(self.y))
        atomic_npy(path, p)
        (folder/"quantiles.npz").unlink()
        self.forecasts += 1
        atomic_json(marker, dict(diag, signature=self.signature, backend=self.backend, method=method, cutoff=c, history_last_index=c-1,
            seed=seed, k=k, sha256=sha(path), inference_wall_seconds=inference_wall, inference_cpu_seconds=inference_cpu, wall_seconds=time.monotonic()-t0, cpu_seconds=time.process_time()-cpu0,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(), peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved()))
        log(f"forecast {method}/K{k}/seed{seed}/origin{c}: {time.monotonic()-t0:.2f}s")
        return p

    def select_k(self):
        path = self.root/"cluster_selection.json"
        if path.exists():
            selected = json.loads(path.read_text())
            if selected["signature"] != self.signature:
                raise ValueError("K selection signature mismatch")
            return selected["K"]
        actual = self.targets(self.cuts["validation"])
        rows = []
        for k in self.ks:
            # The evaluated forecast is the ensemble, so K is selected on the ensemble.
            p = np.hstack([np.mean([self.forecast("softdtw", c, s, k) for s in SEEDS], axis=0) for c in self.cuts["validation"]])
            rows.append(dict(k=k, sku_mae=float(np.nanmean(mae_per_sku(p, actual)))))
            log(f"K validation {k}: {rows[-1]['sku_mae']:.6f}")
        table = pd.DataFrame(rows)
        scores = table.set_index("k").sku_mae
        selected = int(scores[scores <= scores.min()+1e-9].index.min())
        table.to_csv(self.root/"K_validation.csv", index=False)
        atomic_json(path, dict(signature=self.signature, K=selected, validation_by_k=scores.to_dict(),
                              test_targets_used_for_selection=False, created=now()))
        return selected

    def validate_strategies(self):
        """Validation MAE of the Soft-DTW ensemble under each strategy at the selected K (ablation datasets only)."""
        path = self.root/"strategy_validation.json"
        if path.exists():
            meta = json.loads(path.read_text())
            if meta["signature"] != self.signature or meta["K"] != self.k:
                raise ValueError("Strategy validation changed")
            return meta
        cuts = self.cuts["validation"]
        actual = self.targets(cuts)
        score = lambda parts: float(np.nanmean(mae_per_sku(np.hstack(parts), actual)))
        scores, previous = {}, self.strategy
        for strategy in STRATEGIES:
            self.strategy = strategy
            scores[strategy] = score([np.mean([self.forecast("softdtw", c, s, self.k) for s in SEEDS], axis=0) for c in cuts])
            log(f"strategy {strategy}: validation MAE {scores[strategy]:.6f}")
        self.strategy = previous
        meta = dict(signature=self.signature, dataset=self.name, backend=self.backend, K=self.k, validation_mae=scores,
                    individual_mae=score([self.forecast("individual", c) for c in cuts]),
                    test_targets_used_for_selection=False, created=now())
        atomic_json(path, meta)
        return meta

    def selected_strategy(self, selection):
        """Global strategy frozen for the batch; this study's validation must be part of it unchanged."""
        meta = json.loads(Path(selection).read_text())
        mine = f"{self.backend}/{self.name}"
        if self.name in ABLATION_DATASETS and meta["inputs"].get(mine) != sha(self.root/"strategy_validation.json"):
            raise ValueError(f"The strategy selection was not made from the current validation of {mine}")
        atomic_json(self.root/"strategy_selection.json", dict(meta, selection_sha256=sha(Path(selection))))
        return meta["strategy"]

    def base(self, c, budget):
        ind = self.forecast("individual", c)
        joint = sum(self.forecast("softdtw", c, seed, self.k) for seed in SEEDS[:budget])/budget
        return ind, joint

    def blocks(self, cuts, multiplier, base):
        return [(self.features(c, 'activity', multiplier)[0], *base[c], self.target(c)) for c in cuts]

    def calibrate(self, budget):
        out = self.root/str(budget)
        out.mkdir(exist_ok=True)
        path = out/"selection.json"
        if path.exists():
            selected = json.loads(path.read_text())
            if selected["signature"] != self.signature or selected["K"] != self.k:
                raise ValueError("Weight calibration signature mismatch")
            return
        validation = self.cuts["validation"]
        fit_on, select_on = calibration_origins(validation)
        t0, cpu0 = time.monotonic(), time.process_time()
        base = {c: self.base(c, budget) for c in self.cuts["validation"]}
        fit0, fitcpu = time.monotonic(), time.process_time()
        fixed_train = fit_fixed(self.blocks(fit_on, 1., base))
        held = self.targets(select_on)
        fixed_score = float(np.nanmean(mae_per_sku(np.hstack([blend(*base[c], fixed_train["weight"]) for c in select_on]), held)))
        rows = []
        for decay in DECAYS:
            blocks = self.blocks(fit_on, decay, base)
            x = {c: self.features(c, 'activity', decay)[0] for c in select_on}
            for penalty in LAMBDAS:
                self.status("calibrating", budget=budget, decay=decay, penalty=penalty)
                fitted = fit_gate(blocks, penalty)
                p = np.hstack([blend(*base[c], gate_weights(x[c], fitted)) for c in select_on])
                score = float(np.nanmean(mae_per_sku(p, held)))
                rows.append(dict(decay=decay, penalty=penalty, selection_mae=score, fit=fitted))
                log(f"gate {budget}: decay={decay}, lambda={penalty}, selection MAE={score:.6f}")
        best_score = min(row["selection_mae"] for row in rows)
        best = sorted((r for r in rows if r["selection_mae"] <= best_score+1e-9),
                      key=lambda r: (-r["penalty"], r["decay"]))[0]
        blocks = self.blocks(validation, best["decay"], base)
        fixed, fitted = fit_fixed(blocks), fit_gate(blocks, best["penalty"])
        atomic_json(out/"selection_candidates.json", rows)
        pd.DataFrame([{k: v for k, v in row.items() if k != "fit"} for row in rows]).to_csv(out/"selection_grid.csv", index=False)
        atomic_json(path, dict(signature=self.signature, budget=budget, K=self.k, decay=best["decay"],
            penalty=best["penalty"], fit=fitted, fixed=fixed, fixed_train_initial=fixed_train,
            fixed_selection_mae=fixed_score, activity_selection_mae=best["selection_mae"],
            train_origins=fit_on, selection_origins=select_on, refit_origins=validation,
            max_calibration_target_index=validation[-1]+3, test_targets_used_for_selection=False,
            wall_seconds=time.monotonic()-t0, cpu_seconds=time.process_time()-cpu0,
            fit_wall_seconds=time.monotonic()-fit0, fit_cpu_seconds=time.process_time()-fitcpu, created=now()))

    def profiles(self, c):
        if self.data.has_missing:
            from .missing import profiles
            return profiles(self, c)
        past = self.y[:, :c]
        recent = past[:, -self.window:]
        zeros, eligible = (recent == 0).mean(axis=1), self.eligible(c)
        masks = {"inactive": recent.sum(axis=1) == 0, "active": recent.sum(axis=1) > 0,
                 "intermittency_low": zeros < 1/3, "intermittency_medium": (zeros >= 1/3) & (zeros < 2/3),
                 "intermittency_high": zeros >= 2/3}
        history = c-np.where((past > 0).any(axis=1), (past > 0).argmax(axis=1), c)
        for name, values in (("volume", recent.mean(axis=1)), ("history_periods", history)):
            lo, hi = np.quantile(values[eligible], [1/3, 2/3])
            masks.update({name+"_low": values <= lo, name+"_medium": (values > lo) & (values <= hi), name+"_high": values > hi})
        return {name: mask & eligible for name, mask in masks.items()}

    def report(self):
        parts=[]
        lines=['# Forecast transfer experiment','',f'Model: {self.backend}. Dataset: {self.name}. Frequency: {self.data.manifest["frequency"]}. Cohort: {len(self.y)} SKUs.','',f'Frozen K: {self.k}. Validation origins: {self.cuts["validation"]}. Test origins: {self.cuts["test"]}. Horizon: four native periods.','', 'The foundation model remains frozen. Mixture parameters are calibrated on validation only; the complete system includes supervised calibration. Existing test sets may already have been inspected.','']
        for budget in BUDGETS:
            folder=self.root/str(budget)
            if not (folder/'evaluation_complete.json').exists():continue
            table=pd.read_csv(folder/'summary.csv');parts.append(table)
            test=table[table.split=='test'];baseline=float(test[test.method=='softdtw'].sku_mae.iloc[0])
            lines += [f'## {budget} partitions','', '| Method | Mean SKU MAE | RMSE | MSE | MAPE (%) | ForecastBias | Change vs Cluster Context |','|---|---:|---:|---:|---:|---:|---:|']
            for r in test.itertuples():lines.append(f'| {method_label(r.method)} | {r.sku_mae:.6f} | {r.sku_rmse:.6f} | {r.sku_mse:.6f} | {r.sku_mape:.3f} | {r.forecast_bias:+.6f} | {100*(r.sku_mae/baseline-1):+.4f}% |')
            lines.append('')
        if parts:pd.concat(parts).to_csv(self.root/'summary.csv',index=False)
        lines += ['Weekly and monthly MAEs are not directly comparable. Cluster Context averages per-seed metrics; ensembles average predictions before scoring.','']
        if self.data.has_missing:
            lines += ['Unknown demand cells are excluded from labels and activity statistics. Only forecasting/clustering inputs are imputed from history strictly before each origin. Aggregate metrics are observed-record subtotals, not full population demand. A product is inactive only if its whole window is observed and zero; absent records do not establish inactivity.','']
        lines += ['Metric definitions: docs/EVALUATION.md. Costs: stage_timings.csv and cost_summary.json. MAPE excludes zero labels; positive ForecastBias denotes overforecasting.', '']
        if (self.root/'cost_summary.json').exists():
            costs=json.loads((self.root/'cost_summary.json').read_text())
            lines += ['## Computational costs', '', '| Stage | Records | Wall seconds | CPU seconds |', '|---|---:|---:|---:|']
            for stage, values in costs['stages'].items():
                wall=f"{values['wall_seconds']:.3f}" if values['wall_seconds'] is not None else "unmeasured"
                cpu=f"{values['cpu_seconds']:.3f}" if values['cpu_seconds'] is not None else "unmeasured"
                lines.append(f"| {stage} | {values['records']} | {wall} | {cpu} |")
            lines += ['', 'Stage timers can be nested; their sum is not end-to-end runtime. Cached predictions carry no newly measured inference cost.', '']
        (self.root/'RESULTS.md').write_text('\n'.join(lines))
