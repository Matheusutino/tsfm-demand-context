"""Protocol v10 (MAE): complete matched-random, gate, classical and global controls."""
import gc
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .controls import (CONTROL_METHODS, FIXED_TAUS, MEDIAN_WINDOWS, classical_forecast,
                       feature_names, matched_random_labels)
from .experiment import (ABLATION_DATASETS, ADI_THRESHOLD, BUDGETS, INACTIVE, INTERMITTENT, METHODS as CORE_METHODS,
                         REGULAR, ROOT, SEEDS, STRATEGIES, TREATMENTS, UNDEFINED, Study as CoreStudy, calibration_origins, now)
from .io import atomic_json, atomic_npy, digest, sha, validate_prediction
from .metrics import metric_summary
from .weights import DECAYS, LAMBDAS, blend, fit_fixed, fit_gate, gate_weights, mae_per_sku

METHODS = CORE_METHODS + CONTROL_METHODS


class Study(CoreStudy):
    def __init__(self, dataset, output=None, backend='chronos2'):
        output = Path(output) if output else ROOT/'results/runs/v10'/backend/dataset
        if (output/'protocol.json').exists() and json.loads((output/'protocol.json').read_text())['version'] != 10:
            raise ValueError('Protocol v10 requires a new output directory')
        super().__init__(dataset, output, backend)
        self.signature = digest(dict(version=10, base_signature=self.signature, methods=METHODS,
            fixed_taus=FIXED_TAUS, median_windows=MEDIAN_WINDOWS, random_policy='capacity-matched permutation of Soft-DTW labels'))
        self._group_mode = 'temporal'
        self._base_predictions = {}
        self.global_available = False

    def season_length(self):
        # Annual season by default; a manifest may fix a shorter one (short-history cohorts).
        return int(self.data.manifest.get('season_length', 52 if self.data.manifest['frequency']=='weekly' else 12))

    def prepare(self):
        path = self.root/'protocol.json'
        protocol = dict(version=10, signature=self.signature, dataset=self.name, backend=self.backend,
            frequency=self.data.manifest['frequency'], cutoffs=self.cuts, K_candidates=self.ks,
            split=self.data.split, metric='mean SKU MAE', K_policy='validation mean SKU MAE of the ten-partition Soft-DTW ensemble; random K and capacities matched',
            strategies={s:list(t) for s,t in TREATMENTS.items()}, ablation_datasets=list(ABLATION_DATASETS), adi_threshold=ADI_THRESHOLD,
            strategy_policy='one global strategy per batch: lowest mean validation MAE relative to Individual (Soft-DTW ensemble) over the ablation cells; ADI per origin on the raw Soft-DTW window',
            methods=METHODS, seeds=SEEDS, budgets=BUDGETS, config=self.cfg,
            decays=DECAYS, fixed_taus=FIXED_TAUS, median_windows=MEDIAN_WINDOWS, penalties=LAMBDAS,
            classical_season_length=self.season_length(),
            volume_features=['log_mean_volume'], fixed_decay_features=feature_names('fixed_decay'),
            random_transfer_calibration='independently fitted on validation with matched search grid',
            global_policy='all eligible products, full history; no channel splitting; whole-condition exclusion on resource/native-limit failure',
            missing_policy=self.data.manifest.get('missing_policy','complete observed panel'),
            history_imputation=self.data.manifest.get('history_imputation','none'))
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError('Protocol changed; use a new output directory')
        atomic_json(path, protocol)
        hashes = {}
        for source in Path(__file__).parent.glob('*.py'):
            key = str(source.relative_to(ROOT)); hashes[key] = sha(source)
            target = self.root/'source'/key
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and sha(target) != hashes[key]:
                raise ValueError('Frozen execution source changed')
            if not target.exists():
                target.write_bytes(source.read_bytes())
        atomic_json(self.root/'source_sha256.json', hashes)

    def labels(self, c, seed, k):
        if self._group_mode == 'global':
            return np.zeros(len(self.y), dtype=int)
        labels = super().labels(c, seed, k)
        if self._group_mode != 'random':
            return labels
        path = self.root/'groups'/str(c)/f'random_k{k}_{seed}{self.tag()}.npy'
        marker = path.with_suffix('.json')
        reference = self.root/'groups'/str(c)/f'softdtw_k{k}_{seed}{self.tag()}.npy'
        if marker.exists():
            meta = json.loads(marker.read_text())
            if (meta['signature'] != self.signature or meta['sha256'] != sha(path)
                    or meta['reference_sha256'] != sha(reference)):
                raise ValueError('Random grouping cache changed')
            return np.load(path)
        t0, cpu0 = time.monotonic(), time.process_time()
        random = matched_random_labels(labels, c, seed, k, self.members(c))
        atomic_npy(path, random)
        atomic_json(marker, dict(signature=self.signature, cutoff=c, seed=seed, k=k,
            history_last_index=c-1, sha256=sha(path), reference_sha256=sha(reference),
            capacities=np.bincount(labels).tolist(), wall_seconds=time.monotonic()-t0,
            cpu_seconds=time.process_time()-cpu0))
        return random

    def forecast(self, method, c, seed=0, k=0):
        if method in ('seasonal_naive','moving_median'):
            return self.classical(method, c)
        previous = self._group_mode
        self._group_mode = 'random' if method == 'random_context' else ('global' if method == 'global_context' else 'temporal')
        try:
            return super().forecast(method, c, seed, k)
        finally:
            self._group_mode = previous

    def median_window(self):
        """Window with the lowest validation MAE (ties: the shorter one); test data are never read."""
        cuts = self.cuts['validation']
        actual = self.targets(cuts)
        def score(window):
            p = np.hstack([classical_forecast(self.history(c), 'moving_median', 4, 1, window) for c in cuts])
            return float(np.nanmean(mae_per_sku(p, actual)))
        return min(MEDIAN_WINDOWS, key=score)

    def classical(self, method, c):
        folder = self.root/'forecasts'/method/'0/0'/str(c)
        path, marker = folder/'q50.npy', folder/'complete.json'
        if marker.exists():
            meta = json.loads(marker.read_text())
            if meta['signature'] != self.signature or meta['sha256'] != sha(path):
                raise ValueError('Classical forecast cache changed')
            return validate_prediction(np.load(path), len(self.y))
        t0, cpu0 = time.monotonic(), time.process_time()
        prediction = classical_forecast(self.history(c), method, self.cfg['horizon'], self.season_length(),
            self.median_window() if method == 'moving_median' else None)
        folder.mkdir(parents=True, exist_ok=True)
        atomic_npy(path, prediction)
        atomic_json(marker, dict(signature=self.signature, backend='classical', method=method,
            cutoff=c, history_last_index=c-1, sha256=sha(path), mode='computed', neural=False,
            window=self.median_window() if method == 'moving_median' else None,
            wall_seconds=time.monotonic()-t0, cpu_seconds=time.process_time()-cpu0))
        return prediction

    def base_control(self, c, budget, kind):
        key = c, budget, kind
        if key not in self._base_predictions:
            individual = self.forecast('individual', c)
            method = 'random_context' if kind == 'random' else 'softdtw'
            ensemble = sum(self.forecast(method, c, s, self.k) for s in SEEDS[:budget])/budget
            self._base_predictions[key] = individual, ensemble
        return self._base_predictions[key]

    def fit_control(self, budget, mode, kind, parameters):
        validation = self.cuts['validation']
        fit_on, select_on = calibration_origins(validation)
        base = {c:self.base_control(c,budget,kind) for c in validation}
        held = self.targets(select_on)
        t0, cpu0 = time.monotonic(), time.process_time()
        def blocks(cuts, parameter):
            return [(self.features(c,mode,parameter)[0],*base[c],self.target(c)) for c in cuts]
        rows = []
        for parameter in parameters:
            fit_blocks = blocks(fit_on,parameter)
            x = {c:self.features(c,mode,parameter)[0] for c in select_on}
            for penalty in LAMBDAS:
                self.status('calibrating_controls',budget=budget,control=mode,partition=kind,parameter=parameter,penalty=penalty)
                fit = fit_gate(fit_blocks, penalty)
                prediction = np.hstack([blend(*base[c],gate_weights(x[c],fit)) for c in select_on])
                score = float(np.nanmean(mae_per_sku(prediction,held)))
                rows.append(dict(parameter=parameter, penalty=penalty, selection_mae=score, fit=fit))
        best_score = min(r['selection_mae'] for r in rows)
        best = sorted((r for r in rows if r['selection_mae'] <= best_score+1e-9),
            key=lambda r:(-r['penalty'],r['parameter']))[0]
        final_blocks = blocks(validation,best['parameter'])
        fitted = fit_gate(final_blocks,best['penalty'])
        fixed = fit_fixed(final_blocks)
        atomic_json(self.root/str(budget)/f'{kind}_{mode}_candidates.json', rows)
        return dict(mode=mode, base=kind, parameter=best['parameter'], penalty=best['penalty'],
            fit=fitted, fixed=fixed, features=feature_names(mode),
            selection_mae=best['selection_mae'], train_origins=fit_on, selection_origins=select_on,
            refit_origins=validation, test_targets_used_for_selection=False,
            fit_wall_seconds=time.monotonic()-t0, fit_cpu_seconds=time.process_time()-cpu0)

    def calibrate(self, budget):
        super().calibrate(budget)
        path = self.root/str(budget)/'selection.json'
        selection = json.loads(path.read_text())
        if 'controls' in selection:
            return
        t0, cpu0 = time.monotonic(), time.process_time()
        controls = dict(random=self.fit_control(budget,'activity','random',DECAYS),
            volume=self.fit_control(budget,'volume','temporal',[1.]),
            fixed_decay=self.fit_control(budget,'fixed_decay','temporal',FIXED_TAUS))
        selection['controls'] = controls
        selection['wall_seconds'] += time.monotonic()-t0
        selection['cpu_seconds'] += time.process_time()-cpu0
        selection['fit_wall_seconds'] += sum(v['fit_wall_seconds'] for v in controls.values())
        selection['fit_cpu_seconds'] += sum(v['fit_cpu_seconds'] for v in controls.values())
        atomic_json(path, selection)

    def prepare_global(self):
        import torch
        path = self.root/'global_context.json'
        if path.exists():
            meta = json.loads(path.read_text())
            if meta['signature'] != self.signature:
                raise ValueError('Global context signature changed')
            if meta['available']:
                for c in [*self.cuts['validation'],*self.cuts['test']]:
                    folder = self.root/'forecasts/global_context/0/0'/str(c)
                    prediction_meta = json.loads((folder/'complete.json').read_text())
                    if prediction_meta['signature'] != self.signature or prediction_meta['sha256'] != sha(folder/'q50.npy'):
                        raise ValueError('Global forecast cache changed')
            self.global_available = meta['available']
            return
        attempts = []
        available, reason = True, None
        for c in [*self.cuts['validation'],*self.cuts['test']]:
            t0, cpu0 = time.monotonic(), time.process_time()
            attempted = False
            try:
                attempted = True
                self.forecast('global_context',c)
                attempts.append(dict(cutoff=c,state='complete',wall_seconds=time.monotonic()-t0,
                    cpu_seconds=time.process_time()-cpu0))
            except (torch.cuda.OutOfMemoryError, MemoryError, RuntimeError, ValueError) as exc:
                resource = isinstance(exc,(torch.cuda.OutOfMemoryError,MemoryError)) or any(token in str(exc).lower()
                    for token in ['out of memory','implicit truncation','exceeds the native context','maximum sequence length'])
                if not resource:
                    raise
                if torch.cuda.is_initialized() and isinstance(exc,(torch.cuda.OutOfMemoryError,RuntimeError)) and 'out of memory' in str(exc).lower():
                    free, total = torch.cuda.mem_get_info()
                    if total-free-torch.cuda.memory_reserved() > 3e9:
                        # Memory held by other processes: retry later instead of recording a permanent exclusion.
                        raise RuntimeError('GPU shared with other processes during Global Context; resume when memory is free') from exc
                available, reason = False, str(exc)
                attempts.append(dict(cutoff=c,state='unavailable',reason=reason,
                    exception=type(exc).__name__,wall_seconds=time.monotonic()-t0,cpu_seconds=time.process_time()-cpu0,
                    peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if attempted and torch.cuda.is_initialized() else None,
                    peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved() if attempted and torch.cuda.is_initialized() else None))
                break
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        self.global_available = available
        atomic_json(path, dict(signature=self.signature,available=available,reason=reason,attempts=attempts,
            cohort_skus=len(self.y),scope='all eligible products and every origin or no global accuracy score',
            no_subsampling=True,no_independent_sharding=True))

    def predictions(self, c, budget, selection):
        individual = self.forecast('individual',c)
        soft = np.stack([self.forecast('softdtw',c,s,self.k) for s in SEEDS[:budget]])
        random = np.stack([self.forecast('random_context',c,s,self.k) for s in SEEDS[:budget]])
        ensemble, random_ensemble = soft.mean(axis=0), random.mean(axis=0)
        x,_ = self.features(c,'activity',selection['decay'])
        predictions = dict(individual=individual[None],softdtw=soft,h2=ensemble[None],
            mix_half=blend(individual,ensemble,.5)[None],
            mix_fixed=blend(individual,ensemble,selection['fixed']['weight'])[None],
            mix_activity=blend(individual,ensemble,gate_weights(x,selection['fit']))[None],
            random_context=random,random_ensemble=random_ensemble[None],
            random_equal_transfer=blend(individual,random_ensemble,.5)[None],
            random_global_transfer=blend(individual,random_ensemble,selection['controls']['random']['fixed']['weight'])[None])
        folder = self.root/str(budget)/'runs'/('validation' if c in self.cuts['validation'] else 'test')/str(c)
        folder.mkdir(parents=True,exist_ok=True)
        for name, key in [('random_activity_transfer','random'),('volume_transfer','volume'),('fixed_decay_transfer','fixed_decay')]:
            control = selection['controls'][key]
            features,tau = self.features(c,control['mode'],control['parameter'])
            weight = gate_weights(features,control['fit'])
            joint = random_ensemble if key=='random' else ensemble
            predictions[name] = blend(individual,joint,weight)[None]
            pd.DataFrame(dict(sku=self.cohort.sku,weight=weight,tau_periods=tau,
                **{n:features[:,j] for j,n in enumerate(control['features'])})).to_parquet(folder/f'{name}_weights.parquet',index=False)
        for method in ['seasonal_naive','moving_median']:
            predictions[method] = self.forecast(method,c)[None]
        if self.global_available:
            predictions['global_context'] = self.forecast('global_context',c)[None]
        return predictions

    def group_stability(self):
        """Adjusted Rand Index between seeds (same origin) and between consecutive origins (same seed), clustered products only."""
        from itertools import combinations
        from sklearn.metrics import adjusted_rand_score
        cuts, rows = [*self.cuts['validation'],*self.cuts['test']], []
        for mode in ('temporal','random'):
            self._group_mode = mode
            groups, members = {}, {}
            for c in cuts:
                self.scope = self.scope_for(self.strategy,c)
                groups[c], members[c] = [self.labels(c,s,self.k) for s in SEEDS], self.members(c)
            self._group_mode, self.scope = 'temporal', 'active'
            arm = 'softdtw' if mode=='temporal' else 'random'
            for j,c in enumerate(cuts):
                active = members[c]
                ari = [adjusted_rand_score(a[active],b[active]) for a,b in combinations(groups[c],2)]
                sizes = np.bincount(groups[c][0][active])
                row = dict(arm=arm,comparison='seeds',strategy=self.strategy,cutoff=c,K=self.k,clustered=int(active.sum()),left_out=int((self.eligible(c)&~active).sum()),
                    ari_mean=float(np.mean(ari)),ari_min=float(np.min(ari)),ari_max=float(np.max(ari)))
                rows.append(dict(row,min_group=int(sizes.min()),median_group=float(np.median(sizes)),max_group=int(sizes.max())))
                if j:
                    both = active & members[cuts[j-1]]
                    ari = [adjusted_rand_score(a[both],b[both]) for a,b in zip(groups[cuts[j-1]],groups[c])]
                    rows.append(dict(row,comparison='previous_origin',clustered=int(both.sum()),
                        ari_mean=float(np.mean(ari)),ari_min=float(np.min(ari)),ari_max=float(np.max(ari))))
        pd.DataFrame(rows).to_csv(self.root/'group_stability.csv',index=False)

    def adi_categories(self):
        """Products per ADI category and origin; `launch_artifacts` would be regular from the first sale on (reported only)."""
        rows = []
        for split,cuts in self.cuts.items():
            for c in cuts:
                category = self.category(c)
                sold = np.nan_to_num(self.y[:,:c]) > 0
                first = np.where(sold.any(axis=1),sold.argmax(axis=1),c)
                since = np.arange(c-self.window,c) >= first[:,None]
                recent = self.y[:,c-self.window:c]
                observed, positive = (np.isfinite(recent)&since).sum(axis=1), (np.nan_to_num(recent)>0).sum(axis=1)
                launch = (category==INTERMITTENT) & (observed < ADI_THRESHOLD*positive)
                counts = {name:int((category==code).sum()) for name,code in
                    [('regular',REGULAR),('intermittent',INTERMITTENT),('inactive',INACTIVE),('undefined',UNDEFINED)]}
                eligible = int(self.eligible(c).sum())
                rows.append(dict(split=split,cutoff=c,products=eligible,not_sold_yet=len(category)-eligible,**counts,launch_artifacts=int(launch.sum()),
                    **{f'{name}_share':n/eligible for name,n in counts.items()}))
        pd.DataFrame(rows).to_csv(self.root/'adi_categories.csv',index=False)

    def strategy_ablation(self):
        """Ten-partition ensembles under each strategy, over fixed product x origin populations, and group sizes."""
        rows, sizes, selected = [], [], self.strategy
        for split,cuts in self.cuts.items():
            actual = np.vstack([self.target(c) for c in cuts])
            category = np.concatenate([self.category(c) for c in cuts])
            scored = np.isfinite(actual).any(axis=1)
            populations = dict(all=scored,regular=category==REGULAR,
                intermittent=category==INTERMITTENT,inactive=category==INACTIVE)
            individual = np.vstack([self.forecast('individual',c) for c in cuts])
            def score(arm,strategy,p):
                for name,mask in populations.items():
                    mask = mask & scored
                    if not mask.any():
                        continue
                    m, base = metric_summary(p[mask],actual[mask]), metric_summary(individual[mask],actual[mask])
                    rows.append(dict(split=split,arm=arm,strategy=strategy,population=name,K=self.k,selected=strategy==selected,
                        pairs=int(mask.sum()),mae=m['sku_mae'],individual_mae=base['sku_mae'],
                        relative_mae=m['sku_mae']/base['sku_mae'] if base['sku_mae'] else np.nan,   # 0: absolute values only
                        mae_difference=m['sku_mae']-base['sku_mae'],rmse=m['sku_rmse'],bias=m['forecast_bias']))
            score('individual','individual',individual)
            for strategy in STRATEGIES:
                self.strategy = strategy
                for arm,method in [('softdtw','softdtw'),('random','random_context')]:
                    score(arm,strategy,np.vstack([np.mean([self.forecast(method,c,s,self.k) for s in SEEDS],axis=0) for c in cuts]))
                for c in cuts:
                    sizes.extend(dict(split=split,strategy=strategy,cutoff=c,K=self.k,**row) for row in self.group_sizes(c))
        self.strategy = selected
        pd.DataFrame(rows).to_csv(self.root/'strategy_ablation.csv',index=False)
        pd.DataFrame(sizes).to_csv(self.root/'group_sizes.csv',index=False)

    def group_sizes(self, c):
        """Sizes over the ten seeds (identical in both arms by construction)."""
        previous, self.scope = self.scope, self.scope_for(self.strategy,c)
        try:
            rows = self.members(c)
            parts = dict(clustered=[np.bincount(self.labels(c,s,self.k)[rows]) for s in SEEDS])
            left = self.left_out(c)
            if left.any():
                separate = 'inactive_groups' if self.scope=='active' else 'intermittent_groups'
                parts['left_out'] = [np.bincount(self.groups_for(separate,c,s,self.k)[left]) if TREATMENTS[self.strategy][1]
                    else np.ones(int(left.sum()),int) for s in SEEDS]
        finally:
            self.scope = previous
        out = []
        for part,seeds in parts.items():
            size = np.concatenate(seeds)
            q = np.quantile(size,[.25,.5,.75])
            out.append(dict(part=part,products=int(seeds[0].sum()),groups=float(np.mean([len(x) for x in seeds])),min=int(size.min()),
                q25=q[0],median=q[1],mean=float(size.mean()),q75=q[2],max=int(size.max()),singleton_share=float((size==1).mean())))
        return out

    def evaluate(self, budget):
        from .control_evaluation import evaluate
        return evaluate(self,budget)

    def run(self, phase='test', selection=None):
        """`validation` stops before any test forecast; `test` needs the strategy frozen for the batch."""
        self.status('preparing')
        self.prepare()
        self.k = self.select_k()
        if self.name in ABLATION_DATASETS:
            self.validate_strategies()
        if phase == 'validation':
            self.status('validated',k=self.k)
            return
        self.strategy = self.selected_strategy(selection or self.root.parent.parent/'strategy_selection.json')
        for budget in BUDGETS:
            self.calibrate(budget)
        freeze = self.root/'calibrations_complete.json'
        selections = {f'{b}/selection.json':sha(self.root/str(b)/'selection.json') for b in BUDGETS}
        selections |= {name:sha(self.root/name) for name in ('cluster_selection.json','strategy_selection.json')
            if (self.root/name).exists()}
        if freeze.exists() and json.loads(freeze.read_text())['selections'] != selections:
            raise ValueError('Frozen calibrations changed')
        if not freeze.exists():
            atomic_json(freeze,dict(selections=selections,created=now(),test_targets_used_for_selection=False))
        self.prepare_global()
        self.group_stability()
        self.adi_categories()
        if self.name in ABLATION_DATASETS:
            self.strategy_ablation()
        for budget in BUDGETS:
            self.evaluate(budget)
            self.report()
        from .control_costs import export_costs
        export_costs(self.root)
        self.report()
        self.status('complete',report=str(self.root/'RESULTS.md'),k=self.k,strategy=self.strategy,
            global_context_available=self.global_available)

    def report(self):
        super().report()
        path = self.root/'RESULTS.md'
        text = path.read_text()+'\n## Additional controls\n\n'
        text += 'Matched-random partitions retain exact Soft-DTW group capacities at each origin and seed. Random transfer is calibrated independently on validation. Volume-only transfer uses historical log mean volume alone; fixed-decay transfer uses one shared decay selected from [1, 4, 16, 64] native periods. Classical baselines use the common past-only imputation policy.\n\n'
        meta = json.loads((self.root/'global_context.json').read_text())
        text += f"Global Context available across all origins: {meta['available']}. Reason if excluded: {meta['reason']}. No accuracy score is fabricated for unavailable global inference. See global_context.json for attempted costs.\n"
        path.write_text(text)
