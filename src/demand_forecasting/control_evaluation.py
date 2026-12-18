"""Common metrics, matched controls and missing-observation coverage."""
import json
import time

import numpy as np
import pandas as pd

from .experiment import SEEDS, now
from .io import atomic_json, atomic_npy, sha
from .metrics import metric_rows, metric_summary
from .missing import observed_subtotals
from .weights import mae_per_sku


def evaluate(study, budget):
    out = study.root/str(budget)
    freeze = json.loads((study.root/'calibrations_complete.json').read_text())
    for filename, expected in freeze['selections'].items():
        if sha(study.root/filename) != expected:
            raise ValueError('Calibration changed after freeze')
    selection_path = out/'selection.json'
    selection = json.loads(selection_path.read_text())
    marker = out/'evaluation_complete.json'
    if marker.exists():
        meta = json.loads(marker.read_text())
        if meta['selection_sha256'] != sha(selection_path) or meta['signature'] != study.signature or meta['global_context_sha256'] != sha(study.root/'global_context.json'):
            raise ValueError('Evaluation cache changed')
        return
    t0,cpu0 = time.monotonic(),time.process_time()
    summary,origins,seeds,profiles,families,contrasts,coverage = [],[],[],[],[],[],[]
    evaluated_methods = None
    for split,cuts in study.cuts.items():
        banks = {}
        for c in cuts:
            predictions = study.predictions(c,budget,selection)
            if evaluated_methods is None:
                evaluated_methods = list(predictions)
            if set(predictions) != set(evaluated_methods):
                raise ValueError('All methods must use the same origins and cohort')
            actual = study.target(c)
            folder = out/'runs'/split/str(c)
            folder.mkdir(parents=True,exist_ok=True)
            recent = study.y[:,c-study.window:c]
            coverage.append(dict(split=split,cutoff=c,budget=budget,cohort_skus=len(study.y),
                observed_targets=int(np.isfinite(actual).sum()),scored_skus=int(np.isfinite(actual).any(axis=1).sum()),
                total_target_cells=actual.size,inactive_products=int(study.inactive(c).sum()),
                zero_fill_would_mark_inactive=int((np.nansum(recent,axis=1)==0).sum())))
            for method,prediction in predictions.items():
                if not np.isfinite(prediction).all():
                    raise ValueError('Nonfinite evaluated forecasts')
                banks.setdefault(method,[]).append(prediction)
                atomic_npy(folder/f'{method}.npy',prediction)
                origins.append(dict(split=split,cutoff=c,budget=budget,method=method,
                    **metric_summary(prediction,actual)))
        actual = study.targets(cuts)
        eligible = np.isfinite(actual).any(axis=1)
        errors = {}
        masks = study.profiles(cuts[0])
        for method,parts in banks.items():
            prediction = np.concatenate(parts,axis=2)
            per_product = mae_per_sku(prediction,actual)
            errors[method] = np.nanmean(per_product[:,eligible],axis=0)
            scores = per_product[:,eligible].mean(axis=1)
            family_errors,total_errors = [],[]
            for j,p in enumerate(prediction):
                fp,fa,count = observed_subtotals(p,actual,study.family)
                fe = mae_per_sku(fp,fa)
                family_errors.append(fe)
                tp,ta,_ = observed_subtotals(p,actual,np.zeros(len(actual),dtype=int))
                total_errors.append(float(mae_per_sku(tp,ta)[0]))
                if study.data.has_families:
                    for i,(name,score) in enumerate(zip(study.family_names,fe)):
                        families.append(dict(split=split,budget=budget,method=method,run=j,family=name,
                            mae=float(score),observed_cells=int(count[i].sum()),
                            expected_cells=int((study.family==i).sum()*actual.shape[1]),
                            scope='observed_record_subtotal' if np.isnan(actual).any() else 'complete_family'))
            summary.append(dict(dataset=study.name,backend=study.backend,split=split,budget=budget,method=method,
                **metric_summary(prediction,actual),sd_seeds=float(scores.std(ddof=1)) if len(scores)>1 else None,
                family_mae=float(np.nanmean(family_errors)) if study.data.has_families else None,
                total_mae=float(np.mean(total_errors)),cohort_skus=len(actual),
                aggregate_scope='observed_record_subtotal' if np.isnan(actual).any() else 'complete_panel',
                interpretation='temporal_test' if split=='test' else 'in_sample_after_gate_refit'))
            for j,p in enumerate(prediction):
                seeds.append(dict(split=split,budget=budget,method=method,
                    seed=SEEDS[j] if method in ('softdtw','random_context') else None,
                    **metric_rows(p,actual)[0]))
            for name,mask in masks.items():
                if (mask & eligible).any():
                    profiles.append(dict(split=split,budget=budget,method=method,profile=name,
                        n_cohort=int(mask.sum()),**metric_summary(prediction[:,mask],actual[mask])))
        pairs = [(m,'softdtw') for m in errors if m!='softdtw'] + [
            ('softdtw','random_context'),('h2','random_ensemble'),
            ('mix_activity','random_activity_transfer'),('mix_activity','volume_transfer'),
            ('mix_activity','fixed_decay_transfer'),('mix_activity','mix_fixed'),
            ('mix_activity','h2'),('random_activity_transfer','random_global_transfer')]
        for treatment,reference in pairs:
            delta = errors[treatment]-errors[reference]
            denominator = errors[reference].mean()
            contrasts.append(dict(split=split,budget=budget,treatment=treatment,reference=reference,
                delta_mae=float(delta.mean()),change_pct=float(100*delta.mean()/denominator) if denominator else None,
                scored_skus=len(delta),
                improved_share=float((delta < -1e-12).mean())))
        per_sku = pd.DataFrame(dict(sku=study.cohort.sku,observed_targets=np.isfinite(actual).sum(axis=1)))
        for method,error in errors.items():
            values = np.full(len(actual),np.nan);values[eligible] = error
            per_sku[method] = values
        per_sku.to_parquet(out/f'per_sku_{split}.parquet',index=False)
    for name,rows in [('summary',summary),('per_origin',origins),('per_seed',seeds),
        ('profiles',profiles),('families',families),('contrasts',contrasts),('coverage',coverage)]:
        columns = ['split','budget','method','run','family','mae','observed_cells','expected_cells','scope'] if name=='families' else None
        pd.DataFrame(rows,columns=columns).to_csv(out/f'{name}.csv',index=False)
    atomic_json(marker,dict(signature=study.signature,selection_sha256=sha(selection_path),
        evaluated_methods=evaluated_methods,global_context_sha256=sha(study.root/'global_context.json'),global_context_available=study.global_available,
        wall_seconds=time.monotonic()-t0,cpu_seconds=time.process_time()-cpu0,created=now()))
