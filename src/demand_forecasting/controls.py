"""Predeclared controls for grouping, calibration and classical forecasting."""
import numpy as np
from .weights import FEATURES, activity_features

FIXED_TAUS = [1., 4., 16., 64.]
CONTROL_METHODS = ['random_context', 'random_ensemble', 'random_equal_transfer',
    'random_global_transfer', 'random_activity_transfer', 'volume_transfer',
    'fixed_decay_transfer', 'seasonal_naive', 'moving_median', 'global_context']
MEDIAN_WINDOWS = [4, 8, 12]


def matched_random_labels(labels, cutoff, seed, k, active):
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.dtype.kind not in 'iu':
        raise ValueError('Expected integer cluster labels')
    # Shuffle clustered products only: group capacities are exact and the others stay alone.
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(cutoff), int(k), 731]))
    out = labels.copy()
    out[active] = rng.permutation(labels[active])
    return out


def control_features(y, cutoff, mode, parameter=1.):
    if mode == 'activity':
        return activity_features(y, cutoff, parameter)
    past = np.asarray(y[:, :cutoff], dtype=np.float64)
    observed = np.isfinite(past)
    count = observed.sum(axis=1)
    if cutoff < 1 or not (count > 0).all() or np.isinf(past).any() or (np.nan_to_num(past) < 0).any():
        raise ValueError('Control features require nonnegative observed past demand')
    values = np.where(observed, past, 0.)
    mean_volume = values.sum(axis=1)/count
    if mode == 'volume':
        return np.log1p(mean_volume)[:, None], np.full(len(past), np.nan)
    if mode != 'fixed_decay' or parameter <= 0:
        raise ValueError('Invalid feature mode or fixed decay')
    activity = -np.expm1(-values)
    age = np.arange(cutoff-1, -1, -1, dtype=float)
    logits = np.where(observed, -age[None]/parameter, -np.inf)
    weights = np.exp(logits-logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    frequency = (weights*activity).sum(axis=1)
    volume = (weights*values).sum(axis=1)
    x = np.column_stack([frequency, frequency-activity.sum(axis=1)/count,
        np.log1p(volume)-np.log1p(mean_volume), np.log1p(mean_volume)])
    return x, np.full(len(past), parameter)


def feature_names(mode):
    return ['log_mean_volume'] if mode == 'volume' else FEATURES


def classical_forecast(history, method, horizon, season_length, window=None):
    history = np.asarray(history, dtype=np.float64)
    if history.ndim != 2 or not history.shape[1] or not np.isfinite(history).all():
        raise ValueError('Classical forecasts require finite, past-only inputs')
    if method == 'seasonal_naive':
        if season_length < 1 or history.shape[1] < season_length:
            raise ValueError('Insufficient past history for the declared season length')
        return history[:, -season_length:][:, np.arange(horizon) % season_length]
    if method == 'moving_median':
        if not window or history.shape[1] < window:
            raise ValueError('Insufficient past history for the moving-median window')
        return np.repeat(np.median(history[:, -window:], axis=1)[:, None], horizon, axis=1)
    raise ValueError(f'Unknown classical baseline: {method}')
