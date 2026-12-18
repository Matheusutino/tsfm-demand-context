"""Continuous activity features and validation-calibrated forecast mixtures."""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
FEATURES = ['weighted_soft_frequency', 'frequency_change', 'relative_volume', 'log_mean_volume']
DECAYS = [0.5,1.0,2.0,4.0]
LAMBDAS = [0.0001,0.001,0.01]
SMOOTHING = 1e-2  # of the Individual validation MAE
def activity_features(y, cutoff, multiplier):
    """Continuous in sales; variable per-SKU decay; history strictly before c.

    a=1-exp(-units) is a smooth sale-occurrence proxy (units are count data).
    p=(sum(a)+pooled_mean(a))/(c+1): one pooled pseudo-period for sparse histories.
    tau=multiplier/p, in native periods. No hard history window or last-sale reset.
    """
    if np.isnan(y[:, :cutoff]).any():
        from .missing import masked_activity
        return masked_activity(y, cutoff, multiplier)
    past = np.asarray(y[:, :cutoff], dtype=np.float64)
    if cutoff < 1 or past.shape[1] != cutoff or np.any(past < 0) or not np.isfinite(past).all():
        raise ValueError("Expected nonnegative, complete observed history")
    a = -np.expm1(-past)
    p = (a.sum(axis=1) + a.mean()) / (cutoff + 1)
    tau = multiplier / np.maximum(p, 1e-12)
    age = np.arange(cutoff-1, -1, -1, dtype=np.float64)
    weights = np.exp(-age[None] / tau[:, None])
    weights /= weights.sum(axis=1, keepdims=True)
    recent_frequency = (weights*a).sum(axis=1)
    recent_volume = (weights*past).sum(axis=1)
    mean_volume = past.mean(axis=1)
    x = np.column_stack([recent_frequency, recent_frequency-a.mean(axis=1),
                         np.log1p(recent_volume)-np.log1p(mean_volume), np.log1p(mean_volume)])
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite activity features")
    return x, tau

def mae_per_sku(p, actual):
    """Per-product MAE over observed targets; no observed target gives NaN."""
    valid = np.isfinite(actual)
    count = valid.sum(axis=-1)
    absolute = np.where(valid, np.abs(p-np.nan_to_num(actual)), 0.).sum(axis=-1)
    return np.divide(absolute, count, out=np.full(absolute.shape, np.nan), where=count > 0)

def blend(individual, cluster, weights):
    w = np.asarray(weights)
    if w.ndim == 1:
        w = w[:, None]
    if np.any(w < 0) or np.any(w > 1):
        raise ValueError("Mixing weights must lie in [0,1]")
    return individual + w*(cluster-individual)

def gate_objective(beta, blocks, penalty, scale):
    """Mean SKU MAE over the observed targets of all origins, with an analytic gradient.

    blocks = (standardized design including intercept, individual, cluster, truth).
    |e| is smoothed as sqrt(e^2 + d^2) - d, because L-BFGS needs a differentiable objective.
    """
    d = SMOOTHING*scale
    count = sum(np.isfinite(b[3]).sum(axis=1) for b in blocks)
    eligible = count > 0
    n = int(eligible.sum())
    if not n:
        raise ValueError("Calibration requires observed labels")
    absolute = np.zeros(len(count))
    grad = np.zeros_like(beta)
    for x, ind, cluster, actual in blocks:
        w = expit(x @ beta)
        error = np.where(np.isfinite(actual), blend(ind, cluster, w)-np.nan_to_num(actual), 0.)
        root = np.sqrt(error**2+d**2)
        absolute += (root-d).sum(axis=1)
        dz = (error/root*(cluster-ind)).sum(axis=1)*w*(1-w)
        grad += x[eligible].T @ (dz[eligible]/(n*count[eligible]*scale))
    value = (absolute[eligible]/count[eligible]).mean()/scale + penalty/2*np.dot(beta[1:], beta[1:])
    grad[1:] += penalty*beta[1:]
    return float(value), grad

def fit_fixed(blocks):
    ind = np.hstack([b[1] for b in blocks])
    cluster = np.hstack([b[2] for b in blocks])
    actual = np.hstack([b[3] for b in blocks])
    if not np.isfinite(actual).any():
        raise ValueError("Calibration requires observed labels")
    objective = lambda w: float(np.nanmean(mae_per_sku(blend(ind, cluster, w), actual)))
    result = minimize_scalar(objective, bounds=(0, 1), method="bounded", options={"xatol": 1e-7})
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"Fixed mix optimizer failed: {result.message}")
    candidates = [(objective(0), 0.0), (objective(1), 1.0), (float(result.fun), float(result.x))]
    score, weight = min(candidates)
    return dict(weight=weight, sku_mae=score, nfev=int(result.nfev))

def design(x, center, spread):
    return np.column_stack([np.ones(len(x)), (x-center)/spread])

def fit_gate(blocks, penalty):
    """Fit a sigmoid gate of any feature width to validation MAE."""
    raw = np.vstack([b[0][np.isfinite(b[3]).any(axis=1)] for b in blocks])  # labelled products only
    if not len(raw):
        raise ValueError("Calibration requires observed labels")
    width = raw.shape[1]
    center, spread = raw.mean(axis=0), np.maximum(raw.std(axis=0), 1e-6)
    scaled = [(design(x, center, spread), ind, cluster, actual) for x, ind, cluster, actual in blocks]
    individual = np.hstack([b[1] for b in blocks])
    actual = np.hstack([b[3] for b in blocks])
    scale = max(float(np.nanmean(mae_per_sku(individual, actual))), 1e-6)
    fixed = fit_fixed(blocks)
    initial = np.zeros(width+1)
    initial[0] = np.log(np.clip(fixed['weight'], 1e-5, 1-1e-5)/np.clip(1-fixed['weight'], 1e-5, 1-1e-5))
    initial[0] = np.clip(initial[0], -12, 12)
    # A neutral start prevents a boundary fixed weight from trapping the sigmoid.
    attempts = [minimize(gate_objective, start, args=(scaled, penalty, scale), jac=True, method='L-BFGS-B',
        bounds=[(-12, 12)]+[(-8, 8)]*width,
        options=dict(maxiter=300, ftol=1e-10, gtol=1e-7)) for start in [initial, np.zeros_like(initial)]]
    valid = [r for r in attempts if r.success and np.isfinite(r.fun)]
    if not valid:
        raise RuntimeError(f'Gate optimizer failed: {[r.message for r in attempts]}')
    result = min(valid, key=lambda r: r.fun)
    return dict(beta=result.x.tolist(), center=center.tolist(), spread=spread.tolist(), penalty=penalty,
        objective=float(result.fun), iterations=int(result.nit), nfev=int(result.nfev),
        optimizer_success=True, message=str(result.message), feature_count=width,
        starts=[dict(success=bool(r.success), objective=float(r.fun), iterations=int(r.nit),
                     message=str(r.message)) for r in attempts])

def gate_weights(x, fitted):
    return expit(design(x, np.array(fitted["center"]), np.array(fitted["spread"])) @ np.array(fitted["beta"]))
