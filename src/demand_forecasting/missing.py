"""Observed-data policies: never equate an absent record with zero demand."""
import numpy as np

from .io import aggregate


def impute_history(y, cutoff):
    """Past-only input imputation; the original panel and labels remain unchanged."""
    past = np.asarray(y[:, :cutoff], dtype=np.float64)
    if np.isinf(past).any() or (np.nan_to_num(past) < 0).any():
        raise ValueError("Invalid observed history")
    observed = np.isfinite(past)
    if not observed.any(axis=1).all():
        raise ValueError("A product has no observed history before this origin")
    if observed.all():
        return past
    indices = np.maximum.accumulate(np.where(observed, np.arange(cutoff), 0), axis=1)
    filled = np.take_along_axis(past, indices, axis=1)
    first = past[np.arange(len(past)), observed.argmax(axis=1)]
    return np.where(np.isfinite(filled), filled, first[:, None])


def inactive_observed(y, cutoff, window):
    recent = y[:, cutoff-window:cutoff]
    return np.isfinite(recent).all(axis=1) & (recent == 0).all(axis=1)


def masked_activity(y, cutoff, multiplier):
    past = np.asarray(y[:, :cutoff], dtype=np.float64)
    observed = np.isfinite(past)
    counts = observed.sum(axis=1)
    if not (counts > 0).all() or np.isinf(past).any() or (np.nan_to_num(past) < 0).any():
        raise ValueError("Activity features require nonnegative observed history")
    values = np.nan_to_num(past)
    activity = -np.expm1(-values)
    pooled = activity.sum()/observed.sum()
    p = (activity.sum(axis=1)+pooled)/(counts+1)
    tau = multiplier/np.maximum(p, 1e-12)
    age = np.arange(cutoff-1, -1, -1, dtype=float)
    log_weights = np.where(observed, -age[None]/tau[:, None], -np.inf)
    weights = np.exp(log_weights-log_weights.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    frequency = (weights*activity).sum(axis=1)
    historic_frequency = activity.sum(axis=1)/counts
    volume = (weights*values).sum(axis=1)
    historic_volume = values.sum(axis=1)/counts
    features = np.column_stack([frequency, frequency-historic_frequency,
        np.log1p(volume)-np.log1p(historic_volume), np.log1p(historic_volume)])
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite observed-data activity features")
    return features, tau


def observed_subtotals(prediction, actual, family):
    valid = np.isfinite(actual)
    labels = aggregate(np.nan_to_num(actual), family)
    preds = aggregate(np.where(valid, prediction, 0.), family)
    coverage = aggregate(valid.astype(float), family)
    labels[coverage == 0] = np.nan
    return preds, labels, coverage


def profiles(study, cutoff):
    past, eligible = study.y[:, :cutoff], study.eligible(cutoff)
    recent = past[:, -study.window:]
    observed = np.isfinite(recent)
    counts = observed.sum(axis=1)
    zeros = np.divide((recent == 0).sum(axis=1), counts, out=np.full(len(past), np.nan), where=counts > 0)
    volume = np.divide(np.nansum(recent, axis=1), counts, out=np.zeros(len(past)), where=counts > 0)
    masks = {"fully_observed_inactive": study.inactive(cutoff),
        "observed_positive": np.nansum(recent, axis=1) > 0,
        "unknown_entire_recent_window": counts == 0,
        "incomplete_recent_window": counts < study.window,
        "intermittency_low_observed": zeros < 1/3,
        "intermittency_medium_observed": (zeros >= 1/3) & (zeros < 2/3),
        "intermittency_high_observed": zeros >= 2/3}
    history = cutoff-np.isfinite(past).argmax(axis=1)
    for name, values in (("volume_observed", volume), ("history_periods", history)):
        lo, hi = np.quantile(values[eligible], [1/3, 2/3])
        masks.update({name+"_low": values <= lo, name+"_medium": (values > lo) & (values <= hi), name+"_high": values > hi})
    return {name: mask & eligible for name, mask in masks.items()}
